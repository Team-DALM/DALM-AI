"""한 달 요약(ai.summarize_moments): 한 사용자의 기간 내 사진 라벨을 모아 "나의 시선" 화면 데이터를 만든다.

모델 추론 없이 라벨 집계와 템플릿만 쓰므로 스텁·모델 모드 모두 같은 구현을 쓴다. 같은 입력에는 같은 결과(멱등).
라벨은 Backend가 extract_features 응답에서 저장해 둔 것을 그대로 보낸다(워커의 특징 저장소는 8일이면 만료).
"""

from collections import Counter

from dalm_ai.model.text import Vocab, josa

_vocab_cache: dict[str, Vocab] = {}


def _vocab(cfg: dict) -> Vocab:
    path = cfg["summary"]["vocab"]
    if path not in _vocab_cache:
        _vocab_cache[path] = Vocab(path)
    return _vocab_cache[path]


def _model(cfg: dict) -> dict:
    m = cfg["models"]["summarizer"]
    return {"model_name": m["name"], "model_version": m["version"]}


def _ranked(counter: Counter, kinds: dict, n: int) -> list[str]:
    """많이 나온 순, 같으면 코드 순(결과를 늘 같게)."""
    return [c for c, _ in sorted(counter.items(), key=lambda kv: (-kv[1], kinds.get(kv[0], 9), kv[0]))][:n]


def summarize_moments(payload: dict, cfg: dict) -> dict:
    if "moments" not in payload or not isinstance(payload["moments"], list):
        raise ValueError("필수 필드 누락: ['moments']")
    scfg = cfg["summary"]
    v = _vocab(cfg)
    tpl = v.summary
    moments = payload["moments"]

    places, times, weathers, moods = Counter(), Counter(), Counter(), Counter()
    warm = []
    for m in moments:
        labels = m.get("labels") or {}
        for code in labels.get("scene", []):
            kind = v.kind.get(code)
            {"place": places, "time": times, "weather": weathers}.get(kind, Counter())[code] += 1
        for code in labels.get("mood", []):
            if v.kind.get(code) == "mood":
                moods[code] += 1
        w = (m.get("attributes") or {}).get("warm_light")
        if isinstance(w, (int, float)):
            warm.append(float(w))

    warm_avg = round(sum(warm) / len(warm), 3) if warm else None
    n = scfg["top_n"]

    def items(counter, name_key):
        return [{"code": c, "label": v.entry[c].get(name_key, v.entry[c]["ko"]), "count": counter[c]}
                for c in _ranked(counter, {}, n)]

    out = {
        "summary_id": payload.get("summary_id"),
        "moment_count": len(moments),
        "top_scenes": items(places, "ko"),
        "top_times": items(times, "ko"),
        "top_moods": items(moods, "noun"),
        "warm_light": warm_avg,
    }

    if len(moments) < scfg["min_moments"]:
        return {**out, "status": "NOT_ENOUGH", "headline": tpl["not_enough"], "title": None, "tags": [],
                **_model(cfg)}

    # 해시태그: 장소·시간대·날씨 라벨 중 많이 나온 순. 같은 수면 장소 → 시간대 → 날씨
    kind_order = {c: 0 for c in places} | {c: 1 for c in times} | {c: 2 for c in weathers}
    tags = [v.entry[c].get("tag", v.entry[c]["ko"])
            for c in _ranked(places + times + weathers, kind_order, scfg["max_tags"])]

    # 문장: [빛 구절] [가장 많은 분위기] [가장 많은 장소]을/를
    words = []
    if warm_avg is not None and warm_avg >= scfg["warm_min"]:
        words.append(tpl["light_warm"])
    elif warm_avg is not None and warm_avg <= scfg["cool_max"]:
        words.append(tpl["light_cool"])
    top_mood = _ranked(moods, {}, 1)
    if top_mood:
        words.append(v.entry[top_mood[0]]["ko"])
    top_place = _ranked(places, {}, 1)
    words.append(v.entry[top_place[0]]["ko"] if top_place else tpl["no_place"])
    phrase = josa(" ".join(words), "을", "를")

    return {**out, "status": "OK",
            "headline": tpl["headline"].format(phrase=phrase),
            "title": tpl["title"].format(phrase=phrase),
            "tags": tags, **_model(cfg)}
