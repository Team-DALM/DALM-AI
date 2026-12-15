"""엽서 번역 평가: 직접 만든 표본(scripts/postcard_samples.yaml)을 운영 코드(translate._ask, translate.clean)와
운영 설정(configs/v0.yaml translator)으로 번역해 원문 언어 판정 정확도, 언어별 검사 통과율, 토큰·응답 시간을 잰다.

    uv run --env-file .env python scripts/eval_postcard_translation.py

결과: runs/postcard-translation/ (results.json, summary.json, samples.md). 다시 실행하면 이미 부른 결과는 재사용한다.
표본은 직접 쓴 글이라 결과 파일에 내용이 들어가도 되지만, 실제 사용자 엽서로 돌리지 않는다.
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml

from dalm_ai import i18n, translate
from dalm_ai.config import REPO_ROOT, load_config


def run_one(client, cfg, s: dict) -> dict:
    t = time.perf_counter()
    try:
        out, usage = translate._ask(client, cfg, s["content"], s.get("sender_locale"))
    except i18n.BadReply as e:
        return {"bad": "max_tokens" if "MAX_TOKENS" in str(e) else "json", "sec": round(time.perf_counter() - t, 2)}
    sec = round(time.perf_counter() - t, 2)
    source = out.get("source_language")
    r = {"sec": sec, "usage": usage, "source": source, "raw": {k: out.get(k) for k in translate.LANGS}}
    if source in translate.LANGS:
        r["translations"] = translate.clean(out, s["content"], source, s["id"], translate._prompt(cfg)["check"]) or {}
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="scripts/postcard_samples.yaml")
    ap.add_argument("--out", default="runs/postcard-translation")
    args = ap.parse_args()

    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"].strip())
    cfg = load_config(REPO_ROOT / "configs" / "v0.yaml")
    samples = yaml.safe_load((REPO_ROOT / args.samples).read_text(encoding="utf-8"))
    out_dir = REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_file = out_dir / "results.json"
    res = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}

    def work(s):
        if s["id"] not in res:
            for attempt in range(3):  # 네트워크·API 오류는 평가 대상이 아니라 다시 부른다
                try:
                    res[s["id"]] = run_one(client, cfg, s)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(2 * (attempt + 1))
        print(s["id"], res[s["id"]].get("source"), flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(work, samples))
    cache_file.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    rows = [(s, res[s["id"]]) for s in samples]
    judged = [(s, r) for s, r in rows if s["expect"] in ("ko", "en", "ja", "unknown")]
    ok = [r for _, r in rows if "usage" in r]
    targets = {lang: [(s, r) for s, r in rows if r.get("source") in translate.LANGS and r["source"] != lang]
               for lang in translate.LANGS}
    summary = {
        "model": cfg["translator"]["model"], "max_output_tokens": cfg["translator"]["max_output_tokens"],
        "timeout_s": cfg["translator"]["timeout_s"], "n": len(rows),
        "source_accuracy": f"{sum(r.get('source') == s['expect'] for s, r in judged)}/{len(judged)}",
        "source_wrong": {s["id"]: r.get("source") for s, r in judged if r.get("source") != s["expect"]},
        "other_language": {s["id"]: r.get("source") for s, r in rows if s["expect"] == "other"},
        "bad_reply": sum("bad" in r for _, r in rows),
        "check_pass": {lang: f"{sum(lang in r['translations'] for _, r in t)}/{len(t)}" for lang, t in targets.items()},
        "dropped": {f"{s['id']}:{lang}": r["raw"].get(lang) for lang, t in targets.items() for s, r in t
                    if lang not in r["translations"]},
        "in_mean": round(float(np.mean([r["usage"]["in"] for r in ok]))),
        "out_mean": round(float(np.mean([r["usage"]["out"] for r in ok])), 1),
        "out_max": max(r["usage"]["out"] for r in ok),
        "sec_mean": round(float(np.mean([r["sec"] for _, r in rows])), 2),
        "sec_p95": round(float(np.percentile([r["sec"] for _, r in rows], 95)), 2),
        "sec_max": max(r["sec"] for _, r in rows),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    md = lambda v: (v or "").replace("|", "\\|").replace("\n", " ⏎ ")
    lines = ["| id | 기대 / 판정 | 원문 | ko | en | ja |", "| --- | --- | --- | --- | --- | --- |"]
    for s, r in rows:
        cells = []
        for lang in translate.LANGS:
            if lang == r.get("source"):
                cells.append("(원문)")
            else:
                v = (r.get("translations") or {}).get(lang)
                cells.append(md(v) if v else f"❌ {md((r.get('raw') or {}).get(lang))}")
        lines.append(f"| {s['id']} | {s['expect']} / {r.get('source') or r.get('bad')} | {md(s['content'])} | "
                     + " | ".join(cells) + " |")
    (out_dir / "samples.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
