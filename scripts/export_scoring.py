"""Backend용 점수 패키지 설정 만들기: configs/v0.yaml → packages/dalm-scoring/src/dalm_scoring/scoring.json

    uv run python scripts/export_scoring.py

reranker 가중치·기준이나 어휘를 바꾸면 다시 실행하고, models.reranker 버전과
packages/dalm-scoring/pyproject.toml의 version을 함께 올린다(테스트가 둘이 같은지 확인한다).
"""

import json

from dalm_ai.config import REPO_ROOT, load_config
from dalm_ai.model.text import Vocab
from dalm_ai.scoring_config import build_config

OUT = REPO_ROOT / "packages" / "dalm-scoring" / "src" / "dalm_scoring" / "scoring.json"


def render() -> str:
    cfg = load_config(REPO_ROOT / "configs" / "v0.yaml")
    return json.dumps(build_config(cfg, Vocab(cfg["encoder"]["vocab"])), ensure_ascii=False, indent=1) + "\n"


if __name__ == "__main__":
    OUT.write_text(render(), encoding="utf-8")
    print(f"{OUT.relative_to(REPO_ROOT)} 저장")
