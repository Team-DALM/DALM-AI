"""영어·일본어를 함께 받는 지시문(제목 v2, 매칭 설명 v5)과 한국어만 받던 지시문(제목 v1, 설명 v4)을 같은 사진에서 비교한다.

compare_title_styles.py와 같은 30장, compare_explain_styles.py와 같은 30쌍에, 운영 코드(title._ask, explain._ask,
explain._verify)와 운영 설정(configs/v0.yaml의 모델·최대 출력 토큰·thinking)을 그대로 써서 부른다.

- 한국어 검사 통과율(바꾸기 전·후): 지시문이 길어져 한국어가 템플릿으로 떨어지는 비율이 늘지 않았는지
- 매칭 설명은 사실 확인(explain_verify)까지: 운영에서 VLM 문장으로 나가는 비율
- 영어·일본어 검사 통과율, 호출당 입력·출력 토큰과 응답 시간, 최대 출력 토큰에서 잘린 응답 수
- 사람이 볼 세 언어 샘플 표(runs/translations/samples.md)

    uv run --env-file .env python scripts/compare_translations.py [--no-verify]

결과: runs/translations/ (results.json, summary.json, samples.md). 다시 실행하면 이미 부른 결과는 재사용한다.
"""

import argparse
import copy
import importlib.util
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageOps

from dalm_ai import explain, i18n, title
from dalm_ai.config import REPO_ROOT, load_config

_spec = importlib.util.spec_from_file_location("ce", REPO_ROOT / "scripts" / "compare_explanations.py")
ce = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ce)
_spec = importlib.util.spec_from_file_location("cts", REPO_ROOT / "scripts" / "compare_title_styles.py")
cts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cts)

TITLE_PROMPTS = {"before": "configs/prompts/ai_title_v1.yaml", "after": "configs/prompts/ai_title_v2.yaml"}
EXPLAIN_PROMPTS = {"before": "configs/prompts/explain_match_v4.yaml", "after": "configs/prompts/explain_match_v5.yaml"}


def _open(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def _timed_call(fn, *args, tries=3):
    """네트워크·API 오류(503 등)는 비교 대상이 아니라 다시 부른다. 깨진·잘린 응답(BadReply)은 그대로 기록."""
    for attempt in range(tries):
        t = time.perf_counter()
        try:
            out, usage = fn(*args)
            return {"out": out, "usage": usage, "sec": round(time.perf_counter() - t, 2)}
        except i18n.BadReply as e:
            return {"out": None, "bad": str(e), "sec": round(time.perf_counter() - t, 2)}
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def gen_title(client, cfg, prompt, img, hints):
    c = copy.deepcopy(cfg)
    c["titler"]["prompt"] = prompt
    r = _timed_call(title._ask, client, c, title._jpeg(img, c["titler"]["image_side"]), hints)
    p = title._prompt(c)
    out = r["out"] or {}
    r["ko"] = i18n.one_line(out.get("ko", out.get("title")))
    r["ko_ok"] = title.valid(r["ko"], p["check"])
    for lang, fn in title.TRANSLATION_CHECKS.items():
        if p.get(f"check_{lang}"):
            r[lang] = i18n.one_line(out.get(lang))
            r[f"{lang}_ok"] = fn(r[lang], p[f"check_{lang}"])
    return r


def gen_explain(client, cfg, prompt, images, hints, verify):
    c = copy.deepcopy(cfg)
    c["explainer"]["prompt"] = prompt
    r = _timed_call(explain._ask, client, c, images, hints)
    p = explain._prompt(c)
    out = r["out"] or {}
    r["ko"] = str(out.get("ko", out.get("sentence")) or "").strip()
    r["ko_ok"] = explain._valid(r["ko"], p["check"])
    for lang, fn in explain.TRANSLATION_CHECKS.items():
        if p.get(f"check_{lang}"):
            r[lang] = i18n.one_line(out.get(lang))
            r[f"{lang}_ok"] = fn(r[lang], p[f"check_{lang}"])
    if verify and r["ko_ok"]:
        r["verified"] = explain._verify(client, c, images, r["ko"])
    return r


def _stats(rows: list[dict], timeout_s: float) -> dict:
    ok = [r for r in rows if r.get("usage")]
    ins, outs, secs = ([r["usage"]["in"] for r in ok], [r["usage"]["out"] for r in ok], [r["sec"] for r in rows])
    s = {"n": len(rows), "ko_pass": sum(r["ko_ok"] for r in rows), "bad_reply": sum("bad" in r for r in rows),
         "in_mean": round(float(np.mean(ins))), "out_mean": round(float(np.mean(outs)), 1), "out_max": max(outs),
         "sec_mean": round(float(np.mean(secs)), 2), "sec_p50": round(float(np.median(secs)), 2),
         "sec_p95": round(float(np.percentile(secs, 95)), 2), "over_timeout": sum(x > timeout_s for x in secs)}
    for lang in ("en", "ja"):
        if f"{lang}_ok" in rows[0]:
            s[f"{lang}_pass"] = sum(r[f"{lang}_ok"] for r in rows)
            s[f"{lang}_pass_given_ko"] = sum(r[f"{lang}_ok"] for r in rows if r["ko_ok"])
    if any("verified" in r for r in rows):
        s["vlm_final"] = sum(bool(r.get("verified")) for r in rows)  # 검사·사실 확인을 모두 통과(운영에서 VLM으로 나감)
    return s


def _md(v: str) -> str:
    return (v or "").replace("|", "\\|")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos-n", type=int, default=30)
    ap.add_argument("--pairs", type=int, default=30)
    ap.add_argument("--no-verify", action="store_true", help="매칭 설명 사실 확인을 부르지 않는다")
    ap.add_argument("--features", default="runs/dataset-final4")
    ap.add_argument("--photos", default="data/dataset")
    ap.add_argument("--out", default="runs/translations")
    args = ap.parse_args()
    verify = not args.no_verify

    from google import genai
    from pillow_heif import register_heif_opener
    register_heif_opener()
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"].strip())
    cfg = load_config(REPO_ROOT / "configs" / "v0.yaml")
    eng, keys = ce.load_engine(cfg, REPO_ROOT / args.features)
    v = eng.vocab
    root = REPO_ROOT / args.photos
    paths = {ce.N(str(p.relative_to(root))): p for p in root.rglob("*") if p.is_file()}
    photos = cts.pick_photos([k for k in keys if k in paths], args.photos_n)
    pairs = ce.pick_pairs(eng, keys, args.pairs, cfg["reranker"]["match_threshold"])

    out_dir = REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_file = out_dir / "results.json"
    res = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {"title": {}, "explain": {}}

    def run_title(item):
        i, key = item
        labels = eng.store.get(key)["labels"]
        hints = {k: ", ".join(v.ko(c) for c in labels[k]) or "없음" for k in ("scene", "objects", "mood")}
        r = res["title"].setdefault(key, {})
        img = _open(paths[key])
        for which, prompt in TITLE_PROMPTS.items():  # 전·후를 번갈아 불러 시간대 차이를 줄인다
            if which not in r:
                r[which] = gen_title(client, cfg, prompt, img, hints)
        print(f"[제목 {i + 1}] {r['before']['ko']} → {r['after']['ko']} / {r['after'].get('en')} / {r['after'].get('ja')}",
              flush=True)

    def run_pair(item):
        i, (a, top) = item
        b, factors = top["photo_id"], top["explanation_factors"]
        key = f"{a}|{b}"
        r = res["explain"].setdefault(key, {})
        fill, _ = ce.common_text(eng, a, b, factors)
        images = [explain._jpeg(_open(paths[k]), cfg) for k in (a, b)]
        for which, prompt in EXPLAIN_PROMPTS.items():
            if which not in r or (verify and r[which]["ko_ok"] and "verified" not in r[which]):
                r[which] = gen_explain(client, cfg, prompt, images, fill, verify)
        print(f"[설명 {i + 1}] {r['before']['ko']} → {r['after']['ko']} / {r['after'].get('en')} / {r['after'].get('ja')}",
              flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run_title, enumerate(photos)))
        list(pool.map(run_pair, enumerate(pairs)))
    cache_file.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    t_rows = [res["title"][k] for k in photos]
    e_keys = [f"{a}|{t['photo_id']}" for a, t in pairs]
    e_rows = [res["explain"][k] for k in e_keys]
    summary = {
        "model": cfg["titler"]["model"],
        "max_output_tokens": {"titler": cfg["titler"]["max_output_tokens"],
                              "explainer": cfg["explainer"]["max_output_tokens"]},
        "title": {w: _stats([r[w] for r in t_rows], cfg["titler"]["timeout_s"]) for w in TITLE_PROMPTS},
        "explain": {w: _stats([r[w] for r in e_rows], cfg["explainer"]["timeout_s"]) for w in EXPLAIN_PROMPTS},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    mark = lambda r, k: "" if r.get(f"{k}_ok", True) else " ❌"
    lines = ["## 사진 제목 (v1 → v2)", "", "| # | 사진 | v1 한국어 | v2 한국어 | 영어 | 일본어 |", "| --- | --- | --- | --- | --- | --- |"]
    for i, (k, r) in enumerate(zip(photos, t_rows)):
        b, a = r["before"], r["after"]
        lines.append(f"| {i + 1} | {_md(k)} | {_md(b['ko'])}{mark(b, 'ko')} | {_md(a['ko'])}{mark(a, 'ko')} | "
                     f"{_md(a.get('en'))}{mark(a, 'en')} | {_md(a.get('ja'))}{mark(a, 'ja')} |")
    lines += ["", "## 매칭 설명 (v4 → v5)", "", "| # | v4 한국어 | v5 한국어 | 영어 | 일본어 |", "| --- | --- | --- | --- | --- |"]
    unv = lambda r: " (사실 확인 실패)" if r.get("ko_ok") and r.get("verified") is False else ""
    for i, r in enumerate(e_rows):
        b, a = r["before"], r["after"]
        lines.append(f"| {i + 1} | {_md(b['ko'])}{mark(b, 'ko')}{unv(b)} | {_md(a['ko'])}{mark(a, 'ko')}{unv(a)} | "
                     f"{_md(a.get('en'))}{mark(a, 'en')} | {_md(a.get('ja'))}{mark(a, 'ja')} |")
    (out_dir / "samples.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
