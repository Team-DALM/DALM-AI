"""configs/v0.yaml(reranker) + 어휘 → dalm_scoring 설정 dict.

워커는 실행 중에 이 dict로 dalm_scoring.Scorer를 만들고, Backend용 패키지에는 같은 dict를
packages/dalm-scoring/src/dalm_scoring/scoring.json으로 넣는다(scripts/export_scoring.py, 테스트로 동기화 확인).
"""

from dalm_ai.model.store import _major


def vocab_export(vocab) -> dict:
    """설명 문장에 필요한 어휘만: 코드 순서(확률 벡터 위치), 한국어, 조사·활용형, 사람 라벨 여부."""
    cached = getattr(vocab, "_scoring_export", None)
    if cached is not None:
        return cached
    entries = {}
    for code, e in vocab.entry.items():
        out = {"kind": vocab.kind[code], "ko": e["ko"]}
        for k in ("adj", "conj", "pred"):
            if k in e:
                out[k] = e[k]
        if e.get("person"):
            out["person"] = True
        entries[code] = out
    groups = {g: {"ko": e["ko"], "members": list(e["members"]), **({"person": True} if e.get("person") else {})}
              for g, e in vocab.object_groups.items()}
    data = {"object_codes": list(vocab.objects), "mood_codes": list(vocab.moods),
            "entries": entries, "object_groups": groups}
    vocab._scoring_export = data
    return data


def build_config(cfg: dict, vocab) -> dict:
    r, m, enc = cfg["reranker"], cfg["models"]["reranker"], cfg["models"]["encoder"]
    return {
        "model_name": m["name"],
        "model_version": m["version"],
        "encoder": {"name": enc["name"], "major": int(_major(enc["version"])),
                    "dims": dict(cfg["encoder"]["dims"]) if cfg["encoder"].get("dims") else None},
        "weights": dict(r["weights"]),
        "cosine_range": {e: list(v) for e, v in r["cosine_range"].items()},
        "scene_min": r["scene_min"],
        "factor_min_score": r["factor_min_score"],
        "match_threshold": r["match_threshold"],
        "explanation": dict(r["explanation"]),
        "vocab": vocab_export(vocab),
    }
