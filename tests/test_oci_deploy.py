"""Exercise the production stop-then-start deployment without real containers."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


DEPLOY = Path(__file__).resolve().parents[1] / "deploy" / "oci" / "deploy.sh"
OLD_REV = "a" * 40
NEW_REV = "c" * 40
CURRENT = f"dalm-sydney-ai-worker-green-{'d' * 40}"
LEFTOVER = f"dalm-sydney-ai-worker-blue-{'e' * 40}"
NEW = f"dalm-sydney-ai-worker-{NEW_REV}"

DOCKER = r"""
import json
import os
from pathlib import Path
import sys

root = Path(os.environ["HOME"])
db_path = root / "containers.json"
db = json.loads(db_path.read_text())
args = sys.argv[3:]
with (root / "docker.log").open("a") as log:
    print(" ".join(args), file=log)


def save():
    db_path.write_text(json.dumps(db))


def running(name):
    return db[name]["running"]


op = args[0]
if op == "compose":
    if "run" in args:
        name = args[args.index("--name") + 1]
        assert not any(c["running"] for c in db.values()), "two workers would run at once"
        db[name] = {"running": True, "rev": os.environ["NEW_REV"]}
        save()
elif op == "inspect":
    fmt, name = args[2], args[3]
    if name not in db:
        sys.exit(1)
    if "revision" in fmt:
        print(db[name]["rev"])
    elif "ExitCode" in fmt:
        print(0)
    elif "Image" in fmt:
        print("sha256:old")
    else:
        print(f"{'true' if running(args[3]) else 'false'} 0")
elif op == "container":
    sys.exit(0 if args[-1] in db else 1)
elif op == "image":
    sys.exit(0)
elif op in ("build", "update"):
    sys.stdin.read() if op == "build" else None
elif op == "run":
    pass
elif op == "stop":
    db[args[-1]]["running"] = False
    save()
elif op == "start":
    db[args[-1]]["running"] = True
    save()
elif op == "rm":
    assert not running(args[-1])
    del db[args[-1]]
    save()
elif op == "logs":
    if args[-1] == f"dalm-sydney-ai-worker-{os.environ['NEW_REV']}" and os.environ["NEW_READY"] == "yes":
        print(f"Backend claim ready worker_id={args[-1]}")
else:
    raise AssertionError(args)
"""


@pytest.fixture
def deploy(tmp_path):
    root = tmp_path / "dalm-sydney"
    (root / "worker").mkdir(parents=True)
    state = root / "deploy-state"
    state.mkdir()
    (state / "active").write_text(f"{CURRENT} {LEFTOVER}\n")
    (tmp_path / "containers.json").write_text(json.dumps({
        CURRENT: {"running": True, "rev": OLD_REV},
        LEFTOVER: {"running": False, "rev": "e" * 40},
    }))
    source = tmp_path / "source"
    (source / "configs").mkdir(parents=True)
    (source / "docker-compose.yml").write_text("services: {}\n")
    commands = tmp_path / "bin"
    commands.mkdir()

    def shim(name, content):
        path = commands / name
        path.write_text(content)
        path.chmod(0o755)

    shim("sudo", f"#!{sys.executable}\n{DOCKER}")
    shim("flock", "#!/bin/sh\nexit 0\n")
    shim("systemctl", "#!/bin/sh\nexit 0\n")
    shim("curl", "#!/bin/sh\nexit 0\n")
    shim("sleep", "#!/bin/sh\nexit 0\n")
    shim("python3", '#!/bin/sh\ncat >/dev/null\necho "$CI_RESULT"\n')
    shim("git", f"""#!/bin/sh
case "$1" in
  status|fetch|merge-base|diff) exit 0;;
  rev-parse) echo "$NEW_REV";;
  ls-tree) echo deps;;
  archive) tar -c -C {source} .;;
  *) exit 1;;
esac
""")

    def run(*, new_ready=True, ci="pass", new_rev=NEW_REV):
        env = {
            **os.environ,
            "HOME": str(tmp_path),
            "PATH": f"{commands}{os.pathsep}{os.environ['PATH']}",
            "NEW_READY": "yes" if new_ready else "no",
            "CI_RESULT": ci,
            "NEW_REV": new_rev,
        }
        result = subprocess.run(["bash", str(DEPLOY)], env=env, capture_output=True, text=True, timeout=30)
        log = tmp_path / "docker.log"
        calls = log.read_text().splitlines() if log.exists() else []
        containers = json.loads((tmp_path / "containers.json").read_text())
        return result, calls, state, containers

    return run


def index_of(calls, prefix, contains=""):
    return next(i for i, call in enumerate(calls) if call.startswith(prefix) and contains in call)


def test_stops_current_worker_before_starting_new_one(deploy):
    result, calls, state, containers = deploy()
    assert result.returncode == 0, result.stderr
    started = index_of(calls, "compose", f"--name {NEW}")
    assert index_of(calls, f"stop -t 600 {CURRENT}") < started < index_of(calls, f"rm {CURRENT}")
    assert f"rm {LEFTOVER}" in calls
    assert (state / "active").read_text().split() == [NEW]
    assert set(containers) == {NEW} and containers[NEW]["running"]
    assert not any(call.startswith("stats") for call in calls)


def test_restarts_previous_worker_when_new_one_never_gets_ready(deploy):
    result, calls, state, containers = deploy(new_ready=False)
    assert result.returncode != 0
    assert index_of(calls, f"rm {NEW}") < index_of(calls, f"start {CURRENT}")
    assert containers[CURRENT]["running"] and NEW not in containers
    assert (state / "active").read_text().split() == [CURRENT, LEFTOVER]
    assert (state / "rejected" / NEW_REV).exists()


def test_skips_rejected_revision(deploy):
    _, _, state, _ = deploy(new_ready=False)
    result, calls, _, containers = deploy()
    assert result.returncode == 0
    assert "Skipping previously rejected revision" in result.stdout
    assert containers[CURRENT]["running"]


@pytest.mark.parametrize("kwargs", [{"ci": "wait"}, {"new_rev": OLD_REV}])
def test_leaves_current_worker_running_without_new_passing_revision(deploy, kwargs):
    result, calls, state, containers = deploy(**kwargs)
    assert result.returncode == 0, result.stderr
    assert not any(call.startswith(("stop", "compose")) for call in calls)
    assert containers[CURRENT]["running"]
