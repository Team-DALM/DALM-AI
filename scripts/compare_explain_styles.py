"""닮은 이유 문장 지시문(프롬프트) 후보 비교: 지금 지시문(v2) vs configs/prompts/candidates/*.yaml.

compare_explanations.py와 같은 30쌍(팀 사진, 다른 사람, final_score ≥ match_threshold)에 후보마다 문장을 만들고,
다른 모델(채점 모델)이 두 사진과 문장들을 블라인드로 보고 채점한다.

- 사실: 두 사진 모두에 맞는 내용인지(한쪽에만 있거나 없는 것을 말하면 false)
- 감성: 엽서 첫 줄로서 마음이 가는지 1~5
- 자연스러움: 한국어로 자연스럽고 오글거리지 않는지 1~5
- 최고: 쌍마다 가장 좋은 문장 하나

    uv run --env-file .env python scripts/compare_explain_styles.py

결과: runs/explain-style/ (results.json, summary.json, sheet-*.jpg). 다시 실행하면 이미 만든 문장·채점은 재사용한다.
"""

import argparse
import importlib.util
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont, ImageOps

from dalm_ai.config import REPO_ROOT, load_config
from dalm_ai.explain import _valid

_spec = importlib.util.spec_from_file_location("ce", REPO_ROOT / "scripts" / "compare_explanations.py")
ce = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ce)

JUDGE_SYSTEM = """당신은 사진 엽서 앱 DALM의 문구 심사위원입니다. 서로 모르는 두 사람이 찍은 사진 두 장이 '닮았다'고 매칭되면
앱이 두 사람에게 닮은 이유를 한 문장으로 보여 줍니다. 같은 사진 쌍에 대해 쓴 후보 문장들을 채점하세요.

- fact: 문장이 말하는 공통점이 두 사진 모두에서 실제로 보이면 true. 한쪽 사진에만 있거나 어느 사진에도 없는 것,
  사진으로 알 수 없는 사연·감정을 사실처럼 말하면 false. 비유 자체는 사실 판단에서 빼고, 비유가 가리키는 대상이 맞는지만 봅니다.
- emotion: 엽서의 첫 줄로서 마음이 움직이는 정도 1~5. 1=건조한 사실 나열, 3=무난함, 5=사진을 다시 보고 싶어지는 문장.
- natural: 한국어로 자연스러운 정도 1~5. 어색한 조합, 과한 수식, 오글거림, 번역투가 있으면 낮게.
- best: 이 앱에 실제로 보여 주고 싶은 문장 하나의 id.
후보의 순서나 길이에 끌리지 말고 각 문장을 따로 판단하세요."""

JUDGE_SCHEMA = {"type": "object", "properties": {
    "scores": {"type": "array", "items": {"type": "object", "properties": {
        "id": {"type": "string"}, "fact": {"type": "boolean"},
        "emotion": {"type": "integer"}, "natural": {"type": "integer"}},
        "required": ["id", "fact", "emotion", "natural"]}},
    "best": {"type": "string"}}, "required": ["scores", "best"]}


def generate(client, model, prompt, a_part, b_part, fill):
    from google.genai import types
    t = time.time()
    r = client.models.generate_content(model=model, contents=[a_part, b_part, prompt["user"].format(**fill)],
                                       config=types.GenerateContentConfig(
        system_instruction=prompt["system"], temperature=0, max_output_tokens=300,
        response_mime_type="application/json", response_schema=prompt["schema"],
        thinking_config=types.ThinkingConfig(thinking_level="minimal")))
    u = r.usage_metadata
    out = json.loads(r.text)
    return out, {"sec": round(time.time() - t, 2), "in": u.prompt_token_count, "out": u.candidates_token_count}


def judge(client, model, a_part, b_part, sentences: dict, seed: str):
    from google.genai import types
    items = list(sentences.items())
    random.Random(seed).shuffle(items)
    blind = {f"s{i + 1}": (k, s) for i, (k, s) in enumerate(items)}
    text = "후보 문장:\n" + "\n".join(f"- {bid}: {s}" for bid, (_, s) in blind.items())
    r = client.models.generate_content(model=model, contents=[a_part, b_part, text], config=types.GenerateContentConfig(
        system_instruction=JUDGE_SYSTEM, temperature=0, response_mime_type="application/json",
        response_schema=JUDGE_SCHEMA, thinking_config=types.ThinkingConfig(thinking_level="low")))
    out = json.loads(r.text)
    scores = {blind[s["id"]][0]: {k: s[k] for k in ("fact", "emotion", "natural")}
              for s in out["scores"] if s["id"] in blind}
    return {"scores": scores, "best": blind.get(out["best"], (None,))[0]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=30)
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--judge", default="gemini-3.8-flash")
    ap.add_argument("--candidates", default="configs/prompts/candidates")
    ap.add_argument("--features", default="runs/dataset-final4")
    ap.add_argument("--photos", default="data/dataset")
    ap.add_argument("--baseline", default="runs/explain-compare/results.json", help="v2 문장 재사용")
    ap.add_argument("--out", default="runs/explain-style")
    args = ap.parse_args()

    from pillow_heif import register_heif_opener
    register_heif_opener()
    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"].strip())
    cfg = load_config(REPO_ROOT / "configs" / "v0.yaml")
    eng, keys = ce.load_engine(cfg, REPO_ROOT / args.features)
    pairs = ce.pick_pairs(eng, keys, args.pairs, cfg["reranker"]["match_threshold"])
    root = REPO_ROOT / args.photos
    paths = {ce.N(str(p.relative_to(root))): p for p in root.rglob("*") if p.is_file()}

    prompts = {"v2": yaml.safe_load((REPO_ROOT / cfg["explainer"]["prompt"]).read_text(encoding="utf-8"))}
    prompts["v2"]["name"] = "v2 지금"
    for f in sorted((REPO_ROOT / args.candidates).glob("*.yaml")):
        prompts[f.stem] = yaml.safe_load(f.read_text(encoding="utf-8"))
    baseline = json.loads((REPO_ROOT / args.baseline).read_text(encoding="utf-8"))

    out_dir = REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_file = out_dir / "results.json"
    results = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}

    def run_pair(item):
        i, (a, top) = item
        b, factors = top["photo_id"], top["explanation_factors"]
        key = f"{a}|{b}"
        r = results.setdefault(key, {"a": a, "b": b, "final": top["final_score"], "factors": factors,
                                     "template": top["explanation"], "gen": {}})
        fill, _ = ce.common_text(eng, a, b, factors)
        a_part, b_part = ce.jpeg_part(paths[a]), ce.jpeg_part(paths[b])
        if "v2" not in r["gen"] and key in baseline and "vlm2" in baseline[key]:
            r["gen"]["v2"] = {**baseline[key]["vlm2"], "meta": baseline[key]["vlm2_meta"]}
        for name, p in prompts.items():
            if name not in r["gen"]:
                out, meta = generate(client, args.model, p, a_part, b_part, fill)
                r["gen"][name] = {**out, "meta": meta}
            g = r["gen"][name]
            g["sentence"] = str(g.get("sentence", "")).strip()
            g["valid"] = _valid(g["sentence"], p["check"])
        if set(r.get("judge", {}).get("scores", {})) != set(prompts):
            r["judge"] = judge(client, args.judge, a_part, b_part,
                               {n: r["gen"][n]["sentence"] for n in prompts}, seed=key)
        print(f"[{i + 1}] " + " | ".join(f"{n}: {r['gen'][n]['sentence']}" for n in prompts), flush=True)
        return key

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run_pair, enumerate(pairs)))
    cache_file.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")

    rows = [results[f"{a}|{t['photo_id']}"] for a, t in pairs]
    summary = {}
    for name, p in prompts.items():
        gens = [r["gen"][name] for r in rows]
        sc = [r["judge"]["scores"][name] for r in rows]
        summary[name] = {
            "name": p.get("name", name),
            "check_pass": sum(g["valid"] for g in gens),
            "avg_chars": round(float(np.mean([len(g["sentence"]) for g in gens])), 1),
            "fact_ok": sum(s["fact"] for s in sc),
            "emotion": round(float(np.mean([s["emotion"] for s in sc])), 2),
            "natural": round(float(np.mean([s["natural"] for s in sc])), 2),
            "best": sum(r["judge"]["best"] == name for r in rows),
            "avg_sec": round(float(np.mean([g["meta"]["sec"] for g in gens])), 2),
            "avg_in_tokens": round(float(np.mean([g["meta"]["in"] for g in gens]))),
        }
    (out_dir / "summary.json").write_text(json.dumps({"pairs": len(rows), "generator": args.model,
                                                      "judge": args.judge, "prompts": summary},
                                                     ensure_ascii=False, indent=1), encoding="utf-8")

    # 사람이 볼 비교 시트: 쌍마다 사진 두 장 + 후보 문장(채점: 사실 O/X, 감성, 자연스러움, ★최고)
    font = ImageFont.truetype("/System/Library/Fonts/AppleSDGothicNeo.ttc", 22)
    small = ImageFont.truetype("/System/Library/Fonts/AppleSDGothicNeo.ttc", 18)
    T, W = 240, 1600
    H = 60 + 46 * len(prompts)
    colors = [(90, 90, 90), (200, 80, 40), (30, 110, 190), (130, 60, 170), (20, 130, 80), (180, 130, 0)]
    for page in range(0, len(rows), 5):
        chunk = rows[page:page + 5]
        sheet = Image.new("RGB", (W, H * len(chunk)), "white")
        d = ImageDraw.Draw(sheet)
        for j, r in enumerate(chunk):
            y = j * H
            for x, k in [(10, r["a"]), (10 + T + 10, r["b"])]:
                with Image.open(paths[k]) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((T, H - 20))
                sheet.paste(im, (x, y + 10))
            tx = 2 * T + 40
            d.text((tx, y + 14), f"#{page + j + 1}  점수 {r['final']:.2f}   템플릿: {r['template']}",
                   fill=(120, 120, 120), font=small)
            for n, (name, p) in enumerate(prompts.items()):
                s = r["judge"]["scores"][name]
                mark = f"{'O' if s['fact'] else 'X'} 감{s['emotion']} 자{s['natural']}{' ★' if r['judge']['best'] == name else ''}"
                label = p.get("name", name).split(" ")[0]
                bad = "" if r["gen"][name]["valid"] else " [검사 실패]"
                d.text((tx, y + 50 + 46 * n), f"{label}  {r['gen'][name]['sentence']}{bad}", fill=colors[n % 6], font=font)
                d.text((W - 190, y + 54 + 46 * n), mark, fill=(80, 80, 80), font=small)
            d.line([(0, y + H - 1), (W, y + H - 1)], fill=(220, 220, 220))
        sheet.save(out_dir / f"sheet-{page // 5 + 1}.jpg", quality=85)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
