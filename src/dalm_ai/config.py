"""설정 로딩. 임계값·가중치는 코드가 아닌 configs/*.yaml에 둔다."""

import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "stub.yaml"


def load_config(path: str | os.PathLike | None = None) -> dict:
    path = Path(path or os.environ.get("DALM_CONFIG") or DEFAULT_CONFIG)
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def broker_url() -> str:
    return os.environ.get("DALM_BROKER_URL", "redis://localhost:6379/0")


def result_backend() -> str:
    return os.environ.get("DALM_RESULT_BACKEND", "redis://localhost:6379/1")
