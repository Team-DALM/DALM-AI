#!/usr/bin/env bash
set -euo pipefail

root="$HOME/dalm-sydney"
repo="$root/worker"
state="$root/deploy-state"
service=ai-worker
container=dalm-sydney-ai-worker-1
image=dalm-sydney-ai-worker
compose=(sudo -n docker compose -p dalm-sydney -f docker-compose.yml -f "$root/worker-network.yaml")
docker=(sudo -n docker)

mkdir -p "$state"
exec 9>"$root/.worker-deploy.lock"
flock -n 9 || exit 0
cd "$repo"

if [[ -n "$(git status --porcelain)" ]]; then
  echo 'Worker checkout contains uncommitted changes. Deployment skipped.' >&2
  exit 1
fi

git fetch --quiet origin main
target="$(git rev-parse refs/remotes/origin/main)"
old="$(git rev-parse HEAD)"
running_commit="$("${docker[@]}" inspect -f '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$container")"
if [[ "$running_commit" != "$old" ]]; then
  echo 'The running worker revision and its checkout differ.' >&2
  exit 1
fi
if [[ "$target" == "$running_commit" ]]; then
  exit 0
fi
git merge-base --is-ancestor "$old" "$target"
if [[ -f "$state/failed-revision" && "$(cat "$state/failed-revision")" == "$target" ]]; then
  echo "Skipping previously rolled back revision $target."
  exit 0
fi

ci_result="$(python3 - "$target" <<'PY'
import json
import sys
import urllib.parse
import urllib.request

commit = sys.argv[1]
query = urllib.parse.urlencode({"head_sha": commit, "event": "push", "branch": "main", "per_page": 1})
url = "https://api.github.com/repos/Team-DALM/DALM-AI/actions/workflows/ci.yml/runs?" + query
with urllib.request.urlopen(url, timeout=15) as response:
    runs = json.load(response)["workflow_runs"]
print("pass" if runs and runs[0]["head_sha"] == commit and runs[0]["conclusion"] == "success" else "wait")
PY
)"
if [[ "$ci_result" != pass ]]; then
  echo "Waiting for successful main CI for $target."
  exit 0
fi

systemctl is-active --quiet dalm-sydney-tunnel.service
curl -fsS --max-time 10 http://127.0.0.1:18002/ready >/dev/null
"${compose[@]}" config --quiet

archive="$(mktemp -d "$state/build.XXXXXX")"
old_image="$("${docker[@]}" inspect -f '{{.Image}}' "$container")"
branch="$(git symbolic-ref --quiet --short HEAD || true)"
candidate="$image:candidate"
rollback="$image:rollback"
deps=(Dockerfile pyproject.toml uv.lock packages weights)
deps_hash="$(git ls-tree "$target" -- "${deps[@]}" | sha256sum | cut -c1-32)"
base="$image:base-$deps_hash"
switched=0

cleanup() {
  local result=$?
  if (( result != 0 && switched )); then
    echo "Restoring worker revision $old after $target failed." >&2
    printf '%s\n' "$target" > "$state/failed-revision"
    if git checkout --quiet "${branch:-$old}" &&
      "${docker[@]}" image tag "$rollback" "$image" &&
      "${compose[@]}" up -d --no-deps --no-build --pull never --force-recreate "$service"; then
      echo "Rollback container started for $old."
    else
      echo "Automatic rollback failed for $old. Inspect $container." >&2
    fi
  fi
  rm -rf -- "$archive"
}
trap cleanup EXIT

git archive "$target" | tar -x -C "$archive"
if ! "${docker[@]}" image inspect "$base" >/dev/null 2>&1; then
  if git diff --quiet "$old" "$target" -- "${deps[@]}"; then
    "${docker[@]}" image tag "$old_image" "$base"
  else
    "${docker[@]}" build -t "$base" "$archive"
  fi
fi

# The project is installed editable in the base image. Keep the locked
# dependencies and weights, and replace source and configuration as a unit.
"${docker[@]}" build --label "org.opencontainers.image.revision=$target" \
  -t "$candidate" -f - "$archive" <<DOCKERFILE
FROM $base
RUN rm -rf /app/src /app/configs
COPY src /app/src
COPY configs /app/configs
DOCKERFILE
"${docker[@]}" run --rm --network none --entrypoint python "$candidate" \
  -c 'from dalm_ai import http_worker; assert http_worker.__file__.startswith("/app/src/")'
"${docker[@]}" image tag "$old_image" "$rollback"

switched=1
"${compose[@]}" stop -t 60 "$service"
git checkout --quiet --detach "$target"
"${docker[@]}" image tag "$candidate" "$image"
"${compose[@]}" up -d --no-deps --no-build --pull never --force-recreate "$service"

for attempt in {1..84}; do
  if [[ "$("${docker[@]}" inspect -f '{{.State.Running}} {{.RestartCount}}' "$container")" != 'true 0' ]]; then
    echo 'The candidate worker exited or restarted.' >&2
    exit 1
  fi
  logs="$("${docker[@]}" logs --tail 200 "$container" 2>&1)"
  if grep -Fq '시작 worker_id=' <<< "$logs" &&
    grep -Fq '/claim "HTTP/1.1 200 OK"' <<< "$logs"; then
    test "$("${docker[@]}" inspect -f '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$container")" = "$target"
    switched=0
    echo "Deployed verified DALM-AI revision $target."
    exit 0
  fi
  sleep 5
done
echo 'The candidate did not complete model loading and its first successful backend poll.' >&2
exit 1
