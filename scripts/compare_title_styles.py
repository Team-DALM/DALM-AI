"""AI 순간 제목 지시문 후보 비교: 지금 템플릿 제목 vs configs/prompts/title_candidates/*.yaml.

팀 사진(사람마다 고르게) N장에 후보마다 제목을 만들고, 다른 모델(채점 모델)이 사진과 제목들을 블라인드로 보고 채점한다.

- 사실: 사진에 실제로 보이는 것만 말하는지(없는 사물·장소·시간을 말하면 false)
- 감성: 사진 카드 제목으로서 마음이 가는지 1~5
- 자연스러움: 한국어로 자연스럽고 오글거리지 않는지 1~5
- 최고: 사진마다 가장 좋은 제목 하나

    uv run --env-file .env python scripts/compare_title_styles.py

결과: runs/title-style/ (results.json, summary.json, sheet-*.jpg). 다시 실행하면 이미 만든 제목·채점은 재사용한다.
"""

import argparse
import importlib.util
import json
import os
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont, ImageOps

from dalm_ai.config import REPO_ROOT, load_config
from dalm_ai.model.text import make_title

_spec = importlib.util.spec_from_file_location("ce", REPO_ROOT / "scripts" / "compare_explanations.py")
ce = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ce)

JUDGE_SYSTEM = """당신은 사진 엽서 앱 DALM의 문구 심사위원입니다. 사용자가 하루 한 장 올린 일상 사진에 앱이 짧은 제목을 붙여
사진 카드 위에 한 줄로 보여 줍니다. 같은 사진에 대해 쓴 후보 제목들을 채점하세요.

- fact: 제목이 말하는 장소·사물·시간·빛이 사진에서 실제로 보이면 true. 사진에 없는 것, 사진으로 알 수 없는 사연·감정을
  사실처럼 말하면 false. 은유 자체는 사실 판단에서 빼고, 은유가 가리키는 대상이 사진에 있는지만 봅니다.
- emotion: 사진 카드의 제목으로서 마음이 가는 정도 1~5. 1=건조한 라벨 나열, 3=무난함, 5=사진을 다시 보고 싶어지는 제목.
- natural: 한국어로 자연스러운 정도 1~5. 어색한 조합, 과한 수식, 오글거림, 번역투가 있으면 낮게.
- best: 이 앱에 실제로 보여 주고 싶은 제목 하나의 id.
후보의 순서나 길이에 끌리지 말고 각 제목을 따로 판단하세요."""

JUDGE_SCHEMA = {"type": "object", "properties": {
    "scores": {"type": "array", "items": {"type": "object", "properties": {
        "id": {"type": "string"}, "fact": {"type": "boolean"},
        "emotion": {"type": "integer"}, "natural": {"type": "integer"}},
        "required": ["id", "fact", "emotion", "natural"]}},
    "best": {"type": "string"}}, "required": ["scores", "best"]}


def valid(title: str, check: dict) -> bool:
    t = title.strip()
    return (0 < len(t) <= check["max_chars"] and not any(t.endswith(e) for e in check["banned_endings"])
            and not any(w in t for w in check["banned"]))


def generate(client, model, prompt, part, fill):
    from google.genai import types
    t = time.time()
    r = client.models.generate_content(model=model, contents=[part, prompt["user"].format(**fill)],
                                       config=types.GenerateContentConfig(
        system_instruction=prompt["system"], temperature=0, max_output_tokens=200,
        response_mime_type="application/json", response_schema=prompt["schema"],
        thinking_config=types.ThinkingConfig(thinking_level="minimal")))
    u = r.usage_metadata
    return json.loads(r.text), {"sec": round(time.time() - t, 2), "in": u.prompt_token_count,
                                "out": u.candidates_token_count}


def judge(client, model, part, titles: dict, seed: str):
    from google.genai import types
    items = list(titles.items())
    random.Random(seed).shuffle(items)
    blind = {f"t{i + 1}": (k, s) for i, (k, s) in enumerate(items)}
    text = "후보 제목:\n" + "\n".join(f"- {bid}: {s}" for bid, (_, s) in blind.items())
    r = client.models.generate_content(model=model, contents=[part, text], config=types.GenerateContentConfig(
        system_instruction=JUDGE_SYSTEM, temperature=0, response_mime_type="application/json",
        response_schema=JUDGE_SCHEMA, thinking_config=types.ThinkingConfig(thinking_level="low")))
    out = json.loads(r.text)
    scores = {blind[s["id"]][0]: {k: s[k] for k in ("fact", "emotion", "natural")}
              for s in out["scores"] if s["id"] in blind}
    return {"scores": scores, "best": blind.get(out["best"], (None,))[0]}


def pick_photos(keys, n, seed=0):
    """사람(폴더)마다 고르게 n장."""
    rng = np.random.default_rng(seed)
    by_owner: dict[str, list[str]] = {}
    for k in rng.permutation(keys):
        by_owner.setdefault(k.split("/")[0], []).append(k)
    out, i = [], 0
    while len(out) < n and any(i < len(v) for v in by_owner.values()):
        out += [v[i] for v in by_owner.values() if i < len(v)]
        i += 1
    return out[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos-n", type=int, default=30)
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--judge", default="gemini-3.8-flash")
    ap.add_argument("--candidates", default="configs/prompts/title_candidates")
    ap.add_argument("--features", default="runs/dataset-final4")
    ap.add_argument("--photos", default="data/dataset")
    ap.add_argument("--out", default="runs/title-style")
    args = ap.parse_args()

    from pillow_heif import register_heif_opener
    register_heif_opener()
    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"].strip())
    cfg = load_config(REPO_ROOT / "configs" / "v0.yaml")
    eng, keys = ce.load_engine(cfg, REPO_ROOT / args.features)
    root = REPO_ROOT / args.photos
    paths = {ce.N(str(p.relative_to(root))): p for p in root.rglob("*") if p.is_file()}
    photos = pick_photos([k for k in keys if k in paths], args.photos_n)
    v = eng.vocab

    prompts = {f.stem: yaml.safe_load(f.read_text(encoding="utf-8"))
               for f in sorted((REPO_ROOT / args.candidates).glob("*.yaml"))}
    names = ["template", *prompts]
    label = {"template": "T 템플릿(지금)", **{k: p.get("name", k) for k, p in prompts.items()}}

    out_dir = REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_file = out_dir / "results.json"
    results = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}

    def run(item):
        i, key = item
        labels = eng.store.get(key)["labels"]
        r = results.setdefault(key, {"labels": labels, "gen": {}})
        r["gen"]["template"] = {"title": make_title(key, labels, v), "valid": True}
        fill = {"scene": ", ".join(v.ko(c) for c in labels["scene"]) or "없음",
                "objects": ", ".join(v.ko(c) for c in labels["objects"]) or "없음",
                "mood": ", ".join(v.ko(c) for c in labels["mood"]) or "없음"}
        part = ce.jpeg_part(paths[key])
        for name, p in prompts.items():
            if name not in r["gen"]:
                out, meta = generate(client, args.model, p, part, fill)
                r["gen"][name] = {**out, "meta": meta}
            g = r["gen"][name]
            g["title"] = str(g.get("title", "")).strip()
            g["valid"] = valid(g["title"], p["check"])
        if set(r.get("judge", {}).get("scores", {})) != set(names):
            r["judge"] = judge(client, args.judge, part, {n: r["gen"][n]["title"] for n in names}, seed=key)
        print(f"[{i + 1}] " + " | ".join(f"{n}: {r['gen'][n]['title']}" for n in names), flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, enumerate(photos)))
    cache_file.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")

    rows = [results[k] for k in photos]
    summary = {}
    for name in names:
        gens = [r["gen"][name] for r in rows]
        sc = [r["judge"]["scores"][name] for r in rows]
        titles = [g["title"] for g in gens]
        summary[name] = {
            "name": label[name],
            "check_pass": sum(g["valid"] for g in gens),
            "avg_chars": round(float(np.mean([len(t) for t in titles])), 1),
            "distinct": len(set(titles)),
            "fact_ok": sum(s["fact"] for s in sc),
            "emotion": round(float(np.mean([s["emotion"] for s in sc])), 2),
            "natural": round(float(np.mean([s["natural"] for s in sc])), 2),
            "best": sum(r["judge"]["best"] == name for r in rows),
            "top_repeats": Counter(titles).most_common(2),
        }
        if name != "template":
            summary[name]["avg_sec"] = round(float(np.mean([g["meta"]["sec"] for g in gens])), 2)
            summary[name]["avg_in_tokens"] = round(float(np.mean([g["meta"]["in"] for g in gens])))
    (out_dir / "summary.json").write_text(json.dumps({"photos": len(rows), "generator": args.model,
                                                      "judge": args.judge, "prompts": summary},
                                                     ensure_ascii=False, indent=1), encoding="utf-8")

    # 사람이 볼 비교 시트: 사진 한 장 + 후보 제목(채점: 사실 O/X, 감성, 자연스러움, ★최고)
    font = ImageFont.truetype("/System/Library/Fonts/AppleSDGothicNeo.ttc", 24)
    small = ImageFont.truetype("/System/Library/Fonts/AppleSDGothicNeo.ttc", 18)
    T, W = 260, 1200
    H = max(T + 20, 30 + 42 * len(names))
    colors = [(90, 90, 90), (200, 80, 40), (30, 110, 190), (130, 60, 170), (20, 130, 80), (180, 130, 0)]
    for page in range(0, len(rows), 6):
        chunk = list(zip(photos[page:page + 6], rows[page:page + 6]))
        sheet = Image.new("RGB", (W, H * len(chunk)), "white")
        d = ImageDraw.Draw(sheet)
        for j, (key, r) in enumerate(chunk):
            y = j * H
            with Image.open(paths[key]) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((T, H - 20))
            sheet.paste(im, (10, y + 10))
            d.text((T + 30, y + 8), f"#{page + j + 1}", fill=(150, 150, 150), font=small)
            for n, name in enumerate(names):
                s = r["judge"]["scores"][name]
                mark = f"{'O' if s['fact'] else 'X'} 감{s['emotion']} 자{s['natural']}{' ★' if r['judge']['best'] == name else ''}"
                bad = "" if r["gen"][name]["valid"] else " [검사 실패]"
                d.text((T + 30, y + 34 + 42 * n), f"{label[name].split(' ')[0]}  {r['gen'][name]['title']}{bad}",
                       fill=colors[n % 6], font=font)
                d.text((W - 190, y + 38 + 42 * n), mark, fill=(80, 80, 80), font=small)
            d.line([(0, y + H - 1), (W, y + H - 1)], fill=(220, 220, 220))
        sheet.save(out_dir / f"sheet-{page // 6 + 1}.jpg", quality=85)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
