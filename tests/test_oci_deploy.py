"""Exercise the production rollback order without starting real containers."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


DEPLOY = Path(__file__).resolve().parents[1] / "deploy" / "oci" / "deploy.sh"
BLUE = "dalm-sydney-ai-worker-blue"
PREVIOUS = "dalm-sydney-ai-worker-1"
BAD_REV = "b" * 40
GOOD_REV = "a" * 40

DOCKER = r"""
import os
from pathlib import Path
import sys

root = Path(os.environ["HOME"])
state = root / "dalm-sydney/deploy-state"
blue = "dalm-sydney-ai-worker-blue"
previous = "dalm-sydney-ai-worker-1"
bad_revision = "b" * 40
good_revision = "a" * 40
ready = root / "previous-running"
args = sys.argv[3:]
operation, *options = args
slot = options[-1]
with (root / "docker.log").open("a") as log:
    print(operation, slot, file=log)

if operation == "inspect":
    if "image.revision" in options[1]:
        print(bad_revision if slot == blue else good_revision)
    elif "ExitCode" in options[1]:
        print(0)
    else:
        print("true 3" if slot == blue else ("true 0" if ready.exists() else "false 0"))
elif operation == "events":
    if os.environ["RECENT_EXITS"] == "yes":
        print("die\ndie\ndie")
elif operation == "logs":
    if slot == previous and ready.exists() and os.environ["FALLBACK_READY"] == "yes":
        assert options[1] != "10m"
        print('POST /internal/v1/photo-validations/claim "HTTP/1.1 200 OK"')
    if slot == blue and os.environ["ACTIVE_READY"] == "yes":
        print('POST /internal/v1/photo-validations/claim "HTTP/1.1 200 OK"')
elif operation == "stats":
    print('"1MiB / 6GiB"')
elif operation == "start":
    assert slot == previous
    ready.touch()
elif operation == "stop":
    if slot == blue:
        assert ready.exists()
        assert (state / "active").read_text().split() == [previous, blue]
        assert (state / "rejected" / bad_revision).exists()
    else:
        ready.unlink()
else:
    raise AssertionError(args)
"""


@pytest.fixture
def deploy(tmp_path):
    root = tmp_path / "dalm-sydney"
    (root / "worker").mkdir(parents=True)
    state = root / "deploy-state"
    state.mkdir()
    (state / "active").write_text(f"{BLUE} {PREVIOUS}\n")
    commands = tmp_path / "bin"
    commands.mkdir()

    def shim(name, content):
        path = commands / name
        path.write_text(content)
        path.chmod(0o755)

    shim("sudo", f"#!{sys.executable}\n{DOCKER}")
    shim("flock", "#!/bin/sh\nexit 0\n")
    shim("systemctl", "#!/bin/sh\nexit 0\n")
    shim("curl", '#!/bin/sh\ntest "$BACKEND_READY" = yes\n')
    shim("sleep", "#!/bin/sh\nexit 0\n")
    shim("awk", "#!/bin/sh\necho 4096000\n")
    shim("git", f"""#!/bin/sh
case "$1" in
  status|fetch|merge-base) exit 0;;
  rev-parse) printf '%s\\n' {BAD_REV};;
  *) exit 1;;
esac
""")

    def run(*, exits=False, active_ready=False, fallback_ready=True, backend_ready=True):
        env = {
            **os.environ,
            "HOME": str(tmp_path),
            "PATH": f"{commands}{os.pathsep}{os.environ['PATH']}",
            "RECENT_EXITS": "yes" if exits else "no",
            "ACTIVE_READY": "yes" if active_ready else "no",
            "FALLBACK_READY": "yes" if fallback_ready else "no",
            "BACKEND_READY": "yes" if backend_ready else "no",
        }
        result = subprocess.run(["bash", str(DEPLOY)], env=env, capture_output=True, text=True, timeout=30)
        calls = (tmp_path / "docker.log").read_text().splitlines()
        return result, calls, state

    return run


@pytest.mark.parametrize("exits", [False, True])
def test_rolls_back_after_fresh_claim_and_blocks_failed_revision(deploy, exits):
    result, calls, state = deploy(exits=exits, active_ready=exits)
    assert result.returncode == 0, result.stderr
    assert calls.index(f"start {PREVIOUS}") < calls.index(f"logs {PREVIOUS}") < calls.index(f"stop {BLUE}")
    assert (state / "active").read_text().split() == [PREVIOUS, BLUE]
    assert (state / "rejected" / BAD_REV).exists()


def test_keeps_active_worker_when_previous_worker_never_gets_ready(deploy):
    result, calls, state = deploy(fallback_ready=False)
    assert result.returncode != 0
    assert f"start {PREVIOUS}" in calls and f"stop {PREVIOUS}" in calls
    assert f"stop {BLUE}" not in calls
    assert (state / "active").read_text().split() == [BLUE, PREVIOUS]
    assert not (state / "rejected" / BAD_REV).exists()


def test_defers_rollback_during_shared_backend_outage(deploy):
    result, calls, state = deploy(backend_ready=False)
    assert result.returncode != 0
    assert "Deferring slot rollback" in result.stderr
    assert all(not call.startswith(("start ", "stop ")) for call in calls)
    assert (state / "active").read_text().split() == [BLUE, PREVIOUS]


def test_healthy_worker_stays_active(deploy):
    result, calls, _ = deploy(active_ready=True)
    assert result.returncode == 0, result.stderr
    assert all(not call.startswith(("start ", "stop ")) for call in calls)
