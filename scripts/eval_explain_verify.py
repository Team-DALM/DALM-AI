"""매칭 설명 사실 확인(configs/prompts/explain_verify_*.yaml) 평가.

runs/explain-style/results.json의 30쌍 × 후보 문장(채점 모델 gemini-3.8-flash가 사실 여부를 판정해 둔 것)에
사실 확인을 돌려, 채점 모델의 판정과 얼마나 맞는지 본다. 운영 사례(방어회·인형)도 함께 확인한다.

    uv run --env-file .env python scripts/eval_explain_verify.py --model gemini-3.5-flash-lite --thinking minimal

결과: runs/explain-v4/verify-<model>-<thinking>.json
"""

import argparse
import importlib.util
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import yaml

from dalm_ai.config import REPO_ROOT

_spec = importlib.util.spec_from_file_location("ce", REPO_ROOT / "scripts" / "compare_explanations.py")
ce = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ce)

PROD = [("runs/explain-v4/fish.jpg", "runs/explain-v4/plush.jpg", "둥근 접시에 담긴 생선회를 두 사람 모두 마주했어요.", False),
        ("runs/explain-v4/fish.jpg", "runs/explain-v4/plush.jpg", "하얗게 쌓인 물건들을 두 사람 모두 마주했어요.", True)]


def ask(client, model, thinking, prompt, a_part, b_part, sentence):
    from google.genai import types
    t = time.time()
    r = client.models.generate_content(model=model, contents=[a_part, b_part, prompt["user"].format(sentence=sentence)],
                                       config=types.GenerateContentConfig(
        system_instruction=prompt["system"], temperature=0, max_output_tokens=400,
        response_mime_type="application/json", response_schema=prompt["schema"],
        thinking_config=types.ThinkingConfig(thinking_level=thinking)))
    out = json.loads(r.text)
    out["sec"] = round(time.time() - t, 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--thinking", default="minimal")
    ap.add_argument("--prompt", default="configs/prompts/explain_verify_v1.yaml")
    ap.add_argument("--results", default="runs/explain-style/results.json")
    ap.add_argument("--photos", default="data/dataset")
    args = ap.parse_args()

    from google import genai
    from pillow_heif import register_heif_opener
    register_heif_opener()
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"].strip())
    prompt = yaml.safe_load((REPO_ROOT / args.prompt).read_text(encoding="utf-8"))
    results = json.loads((REPO_ROOT / args.results).read_text(encoding="utf-8"))
    root = REPO_ROOT / args.photos
    paths = {ce.N(str(p.relative_to(root))): p for p in root.rglob("*") if p.is_file()}

    jobs = [(paths[r["a"]], paths[r["b"]], g["sentence"], r["judge"]["scores"][n]["fact"], key, n)
            for key, r in results.items() for n, g in r["gen"].items() if n in r["judge"]["scores"]]
    jobs += [(REPO_ROOT / a, REPO_ROOT / b, s, f, "prod", f"prod{i}") for i, (a, b, s, f) in enumerate(PROD)]
    parts = {}

    def part(p):
        if p not in parts:
            parts[p] = ce.jpeg_part(p)
        return parts[p]

    def run(job):
        a, b, s, fact, key, n = job
        out = ask(client, args.model, args.thinking, prompt, part(a), part(b), s)
        return {"pair": key, "cand": n, "sentence": s, "judge_fact": fact, **out, "ok": out["ok_a"] and out["ok_b"]}

    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(run, jobs))

    tp = sum(r["judge_fact"] and r["ok"] for r in rows)
    tn = sum(not r["judge_fact"] and not r["ok"] for r in rows)
    fp = sum(not r["judge_fact"] and r["ok"] for r in rows)
    fn = sum(r["judge_fact"] and not r["ok"] for r in rows)
    summary = {"model": args.model, "thinking": args.thinking, "n": len(rows),
               "caught_false": f"{tn}/{tn + fp}", "rejected_true": f"{fn}/{tp + fn}",
               "avg_sec": round(sum(r["sec"] for r in rows) / len(rows), 2),
               "prod": [(r["sentence"], r["ok"], r["seen_b"]) for r in rows if r["pair"] == "prod"]}
    out = REPO_ROOT / "runs/explain-v4" / f"verify-{args.model}-{args.thinking}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
