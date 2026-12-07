"""닮은 이유 문장 비교: 템플릿 vs 라벨만 보낸 LLM vs 사진을 보낸 VLM(Gemini).

팀 사진에서 실제로 매칭되는 쌍(다른 사람, final_score ≥ match_threshold)을 골라 세 문장을 만들고,
비용(토큰)·지연·라벨 밖 단어 사용을 기록한다. 사람이 볼 수 있게 사진과 문장을 나란히 붙인 이미지도 만든다.

    uv run --env-file .env python scripts/compare_explanations.py --pairs 30            # 라벨만(사진 전송 없음)
    uv run --env-file .env python scripts/compare_explanations.py --pairs 30 --vlm      # 사진도 전송

입력 특징: inspect_model.py 결과(runs/dataset-final4). 결과: runs/explain-compare/
"""

import argparse
import csv
import io
import json
import os
import time
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from dalm_ai.config import REPO_ROOT, load_config
from dalm_ai.contracts import ELEMENTS
from dalm_ai.model.service import Engine
from dalm_ai.model.store import MemoryFeatureStore

N = lambda s: unicodedata.normalize("NFC", s)
FACTOR_KO = {"scene": "장면", "object_action": "사물", "composition": "구도", "color": "색감", "mood": "분위기"}
PRICE_IN, PRICE_OUT = 0.30, 2.50  # 1M 토큰당 달러(gemini-3.5-flash-lite, 2026-12 가격표)
SCHEMA = {"type": "object", "properties": {"sentence": {"type": "string"},
                                           "used": {"type": "array", "items": {"type": "string"}}},
          "required": ["sentence", "used"]}

LLM_PROMPT = """두 사람이 서로 다른 곳에서 찍은 사진이 '묘하게 닮았다'고 매칭되었습니다.
아래는 AI가 두 사진에서 공통으로 확인한 것입니다. 이 목록에 없는 사물·장소·사람·색은 절대 말하지 마세요.
- 공통 장면: {scene}
- 공통 사물: {objects}
- 공통 분위기: {mood}
- 특히 닮은 요소: {factors}
두 사람에게 보여 줄 한국어 한 문장(40자 이내, 해요체, "두 사진"으로 시작)을 쓰고, 문장에 쓴 공통 요소 단어를 used에 그대로 적으세요."""

VLM_PROMPT = """두 사람이 서로 다른 곳에서 찍은 두 사진이 '묘하게 닮았다'고 매칭되었습니다.
두 사진에 실제로 함께 보이는 것만 근거로 닮은 점을 한국어 한 문장(40자 이내, 해요체, "두 사진"으로 시작)으로 쓰세요.
한쪽 사진에만 있는 것은 절대 말하지 마세요. 참고로 AI 분석이 찾은 공통점은 다음과 같습니다(틀릴 수 있음).
- 공통 장면: {scene} / 공통 사물: {objects} / 공통 분위기: {mood} / 특히 닮은 요소: {factors}
문장에서 언급한 대상·특징을 used에 짧게 적으세요."""


# v2: 해요체·구체성·근거 확인. 각 사진의 근거를 따로 적게 해 한쪽에만 있는 것을 말하지 않게 한다.
VLM_SYSTEM_V2 = """당신은 사진 엽서 앱 DALM의 문구 작성자입니다. 서로 모르는 두 사람이 찍은 사진 두 장이 '묘하게 닮았다'고 매칭되면,
두 사람에게 왜 닮았는지 한 문장으로 알려 줍니다.

규칙
1. 두 사진 모두에 실제로 보이는 공통점 하나를 골라 구체적으로 말합니다. 물건, 장소, 빛, 하늘, 색, 구도 중 가장 눈에 띄는 것.
2. 한쪽 사진에만 있는 것, 사람의 행동·감정·이유, 시간·장소의 추측은 말하지 않습니다. 확실하지 않으면 색감이나 빛처럼 넓게 말합니다.
3. "두 사진 모두"로 시작하고, 해요체("~요")로 끝나는 한 문장, 공백 포함 40자 이내.
4. "분위기를 자아내요", "멋지네요", "묘하게 닮았네요" 같은 뻔한 표현은 쓰지 않습니다.

좋은 예
- 두 사진 모두 비 오는 창가에 컵이 놓여 있어요.
- 두 사진 모두 노을빛이 하늘을 주황색으로 물들였어요.
- 두 사진 모두 전깃줄이 하늘을 가로지르고 있어요.
- 두 사진 모두 둥근 접시가 화면 가운데에 있어요."""

VLM_PROMPT_V2 = """첫 번째 사진과 두 번째 사진입니다. 참고로 다른 AI가 찾은 공통점(틀릴 수 있음): 장면 {scene} / 사물 {objects} / 분위기 {mood} / 닮은 요소 {factors}
evidence_a에 첫 사진에서, evidence_b에 두 번째 사진에서 그 공통점이 보이는 부분을 각각 짧게 적고, sentence에 문장을 쓰세요."""

SCHEMA_V2 = {"type": "object", "properties": {"evidence_a": {"type": "string"}, "evidence_b": {"type": "string"},
                                              "sentence": {"type": "string"}},
             "required": ["evidence_a", "evidence_b", "sentence"]}


def load_engine(cfg, feat_dir: Path):
    z = np.load(feat_dir / "features.npz")
    keys = [N(k) for k in z["keys"]]
    rows = {N(r["key"]): r for r in csv.DictReader(open(feat_dir / "scores.csv", encoding="utf-8"))}
    store = MemoryFeatureStore()
    for i, k in enumerate(keys):
        store.put(k, {"vectors": {e: z[e][i].tolist() for e in ELEMENTS}, "labels": json.loads(rows[k]["labels"]),
                      "people": rows[k].get("people", "True") == "True"})
    return Engine(cfg, backbones=object(), store=store), keys


def pick_pairs(eng, keys, n, thr, seed=0):
    owner = lambda k: k.split("/")[0]
    rng = np.random.default_rng(seed)
    pairs, used = [], set()
    for s in rng.permutation(keys):
        if s in used:
            continue
        c = eng.rerank_candidates({"source_photo_id": s, "candidate_photo_ids": [k for k in keys if owner(k) != owner(s)]})
        top = c["candidates"][0] if c["candidates"] else None
        if top and top["final_score"] >= thr and top["photo_id"] not in used:
            pairs.append((s, top))
            used |= {s, top["photo_id"]}
        if len(pairs) == n:
            break
    return pairs


def common_text(eng, a, b, factors):
    v = eng.vocab
    common = eng.common_labels(eng.store.get(a), eng.store.get(b))
    scene = [v.ko(c) for c in common["scene"]]
    objects = [v.ko(c) for c in common["objects"]]
    mood = [v.ko(c) for c in common["mood"]]
    allowed = set(scene + objects + mood + [FACTOR_KO[f] for f in factors])
    fill = {"scene": ", ".join(scene) or "없음", "objects": ", ".join(objects) or "없음",
            "mood": ", ".join(mood) or "없음", "factors": ", ".join(FACTOR_KO[f] for f in factors)}
    return fill, allowed


def jpeg_part(path: Path, side=768):
    from google.genai import types
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")


def ask(client, model, contents, system=None, schema=SCHEMA):
    from google.genai import types
    t = time.time()
    r = client.models.generate_content(model=model, contents=contents, config=types.GenerateContentConfig(
        temperature=0, max_output_tokens=300, response_mime_type="application/json", response_schema=schema,
        system_instruction=system, thinking_config=types.ThinkingConfig(thinking_level="minimal")))
    u = r.usage_metadata
    out = json.loads(r.text)
    cost = (u.prompt_token_count * PRICE_IN + (u.candidates_token_count or 0) * PRICE_OUT) / 1e6
    return out, {"sec": round(time.time() - t, 2), "in": u.prompt_token_count, "out": u.candidates_token_count,
                 "usd": cost}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=30)
    ap.add_argument("--vlm", action="store_true", help="사진도 보낸다(팀원 동의·유료 등급 확인 후)")
    ap.add_argument("--vlm2", action="store_true", help="개선한 지시문(v2)으로 사진을 보낸다")
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--features", default="runs/dataset-final4")
    ap.add_argument("--photos", default="data/dataset")
    ap.add_argument("--out", default="runs/explain-compare")
    args = ap.parse_args()

    from pillow_heif import register_heif_opener
    register_heif_opener()
    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"].strip())
    cfg = load_config(REPO_ROOT / "configs" / "v0.yaml")
    eng, keys = load_engine(cfg, REPO_ROOT / args.features)
    pairs = pick_pairs(eng, keys, args.pairs, cfg["reranker"]["match_threshold"])
    out_dir = REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    root = REPO_ROOT / args.photos
    paths = {N(str(p.relative_to(root))): p for p in root.rglob("*") if p.is_file()}

    cache_file = out_dir / "results.json"
    results = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    for i, (a, top) in enumerate(pairs):
        b, factors = top["photo_id"], top["explanation_factors"]
        key = f"{a}|{b}"
        r = results.setdefault(key, {"a": a, "b": b, "final": top["final_score"], "factors": factors,
                                     "template": top["explanation"]})
        fill, allowed = common_text(eng, a, b, factors)
        r["allowed"] = sorted(allowed)
        if "llm" not in r:
            o, m = ask(client, args.model, LLM_PROMPT.format(**fill))
            r["llm"], r["llm_meta"] = o, m
            r["llm_outside"] = [w for w in o.get("used", []) if w not in allowed]
        if args.vlm and "vlm" not in r:
            o, m = ask(client, args.model, [jpeg_part(paths[a]), jpeg_part(paths[b]), VLM_PROMPT.format(**fill)])
            r["vlm"], r["vlm_meta"] = o, m
        if args.vlm2 and "vlm2" not in r:
            o, m = ask(client, args.model, [jpeg_part(paths[a]), jpeg_part(paths[b]), VLM_PROMPT_V2.format(**fill)],
                       system=VLM_SYSTEM_V2, schema=SCHEMA_V2)
            r["vlm2"], r["vlm2_meta"] = o, m
        print(f"[{i + 1}/{len(pairs)}] " + " | ".join(
            r[k]["sentence"] for k in ("vlm", "vlm2") if k in r), flush=True)
        cache_file.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")

    # 사람이 볼 비교 시트(쌍마다 사진 두 장 + 세 문장)
    font = ImageFont.truetype("/System/Library/Fonts/AppleSDGothicNeo.ttc", 22)
    T, W, H = 240, 1500, 300
    rows = [results[f"{a}|{t['photo_id']}"] for a, t in pairs]
    for page in range(0, len(rows), 6):
        sheet = Image.new("RGB", (W, H * len(rows[page:page + 6])), "white")
        d = ImageDraw.Draw(sheet)
        for j, r in enumerate(rows[page:page + 6]):
            y = j * H
            for x, k in [(10, r["a"]), (10 + T + 10, r["b"])]:
                with Image.open(paths[k]) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((T, H - 20))
                sheet.paste(im, (x, y + 10))
            tx = 2 * T + 40
            d.text((tx, y + 20), f"#{page + j + 1}  점수 {r['final']:.2f}  닮은 요소 {', '.join(FACTOR_KO[f] for f in r['factors'])}",
                   fill=(110, 110, 110), font=font)
            d.text((tx, y + 70), "템플릿: " + r["template"], fill=(20, 20, 20), font=font)
            d.text((tx, y + 120), "LLM(라벨): " + r["llm"]["sentence"], fill=(30, 60, 180), font=font)
            if "vlm" in r:
                d.text((tx, y + 170), "VLM(사진): " + r["vlm"]["sentence"], fill=(170, 70, 40), font=font)
            if "vlm2" in r:
                d.text((tx, y + 220), "VLM v2: " + r["vlm2"]["sentence"], fill=(20, 120, 60), font=font)
        sheet.save(out_dir / f"sheet-{page // 6 + 1}.jpg", quality=85)

    def summary(kind):
        metas = [r[f"{kind}_meta"] for r in rows if f"{kind}_meta" in r]
        if not metas:
            return None
        return {"n": len(metas), "avg_in": round(np.mean([m["in"] for m in metas])),
                "avg_out": round(np.mean([m["out"] for m in metas])),
                "avg_sec": round(float(np.mean([m["sec"] for m in metas])), 2),
                "p95_sec": round(float(np.percentile([m["sec"] for m in metas], 95)), 2),
                "usd_per_call": round(float(np.mean([m["usd"] for m in metas])), 6),
                "usd_total": round(float(np.sum([m["usd"] for m in metas])), 5)}
    rep = {"pairs": len(rows), "llm": summary("llm"), "vlm": summary("vlm"), "vlm2": summary("vlm2"),
           "llm_outside_words": sum(1 for r in rows if r.get("llm_outside"))}
    (out_dir / "summary.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    main()
