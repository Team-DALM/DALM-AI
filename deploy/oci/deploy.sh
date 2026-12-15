#!/usr/bin/env bash
set -euo pipefail

# Replace the AI worker in place: once main CI passes, stop the current worker
# and start the new one. Only one worker runs at a time, so the host never needs
# memory for two models. If the new worker does not become ready, restart the
# stopped worker.

root="$HOME/dalm-sydney"
repo="$root/worker"
state="$root/deploy-state"
service=ai-worker
legacy=dalm-sydney-ai-worker-1
image=dalm-sydney-ai-worker
docker=(sudo -n docker)

mkdir -p "$state"
exec 9>"$root/.worker-deploy.lock"
flock -n 9 || exit 0
cd "$repo"

valid_worker() {
  [[ "$1" == "$legacy" || "$1" =~ ^dalm-sydney-ai-worker-((blue|green)(-[0-9a-f]{40})?|[0-9a-f]{40})$ ]]
}

# The first field is the running worker. Earlier blue-green deployments also
# stored a stopped fallback worker in the second field. It is removed after the
# next successful deployment.
current="$legacy"
leftover=
if [[ -f "$state/active" ]]; then
  read -r current leftover < "$state/active" || true
  if ! valid_worker "$current" || { [[ -n "$leftover" ]] && ! valid_worker "$leftover"; }; then
    echo 'Invalid active worker state.' >&2
    exit 1
  fi
fi

worker_status() {
  "${docker[@]}" inspect -f '{{.State.Running}} {{.RestartCount}}' "$1"
}

revision() {
  "${docker[@]}" inspect -f '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$1"
}

stop_worker() {
  # SIGTERM lets the worker finish or release in-flight jobs. Keep the container for restart.
  "${docker[@]}" stop -t 600 "$1" >/dev/null
  local code
  code="$("${docker[@]}" inspect -f '{{.State.ExitCode}}' "$1")"
  if [[ "$code" != 0 ]]; then
    echo "Worker $1 exited with code $code. Check its logs and pending job leases." >&2
  fi
}

remove_worker() {
  if "${docker[@]}" container inspect "$1" >/dev/null 2>&1; then
    if [[ "$(worker_status "$1")" == 'true '* ]]; then
      stop_worker "$1"
    fi
    "${docker[@]}" rm "$1" >/dev/null
  fi
  rm -rf -- "${state:?}/$1"
}

rejected() {
  [[ -f "$state/rejected/$1" ||
     ( -f "$state/failed-revision" && "$(cat "$state/failed-revision")" == "$1" ) ]]
}

record_active() {
  local pending
  pending="$(mktemp "$state/active.XXXXXX")"
  printf '%s\n' "$1" > "$pending"
  mv -f "$pending" "$state/active"
}

old="$(revision "$current")"
if [[ ! "$old" =~ ^[0-9a-f]{40}$ ]]; then
  echo "Current worker $current has no valid release revision." >&2
  exit 1
fi

if [[ -n "$(git status --porcelain)" ]]; then
  echo 'Worker checkout contains uncommitted changes. Deployment skipped.' >&2
  exit 1
fi
git fetch --quiet origin main
target="$(git rev-parse refs/remotes/origin/main)"
if [[ "$target" == "$old" ]]; then
  exit 0
fi
git merge-base --is-ancestor "$old" "$target"
if rejected "$target"; then
  echo "Skipping previously rejected revision $target."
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

new="dalm-sydney-ai-worker-$target"
archive="$(mktemp -d "$state/build.XXXXXX")"
new_dir="$state/$new"
old_image="$("${docker[@]}" inspect -f '{{.Image}}' "$current")"
candidate="$image:$target"
deps=(Dockerfile pyproject.toml uv.lock packages weights)
deps_hash="$(git ls-tree "$target" -- "${deps[@]}" | sha256sum | cut -c1-32)"
base="$image:base-$deps_hash"
switched=0

cleanup() {
  local result=$?
  if (( result != 0 && switched )); then
    echo "Restoring worker $current ($old) after $target failed." >&2
    mkdir -p "$state/rejected"
    touch "$state/rejected/$target"
    remove_worker "$new" || echo "Could not remove failed worker $new." >&2
    if "${docker[@]}" start "$current" >/dev/null; then
      echo "Restarted previous worker $current."
    else
      echo "Automatic restore failed. Inspect $current." >&2
    fi
  fi
  rm -rf -- "$archive"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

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

# Keep the new worker's configs separate from the live checkout.
# The override mounts them and retains the shared model cache.
remove_worker "$new"
mkdir -p "$new_dir"
cp -a "$archive/configs" "$new_dir/configs"
cat > "$archive/worker.yaml" <<YAML
services:
  ai-worker:
    image: $candidate
    restart: "no"
    volumes:
      - "$new_dir/configs:/app/configs:ro"
YAML
compose=(sudo -n docker compose -p dalm-sydney --project-directory "$repo"
  -f "$archive/docker-compose.yml" -f "$root/worker-network.yaml" -f "$archive/worker.yaml")
"${compose[@]}" config --quiet

switched=1
stop_worker "$current"
"${compose[@]}" run -d --no-deps --pull never --name "$new" \
  -e "DALM_WORKER_ID=$new" "$service" >/dev/null

for attempt in {1..84}; do
  if [[ "$(worker_status "$new")" != 'true 0' ]]; then
    echo "New worker $new exited or restarted." >&2
    exit 1
  fi
  logs="$("${docker[@]}" logs --tail 200 "$new" 2>&1)"
  if grep -Fq "Backend claim ready worker_id=$new" <<< "$logs"; then
    test "$(revision "$new")" = "$target"
    "${docker[@]}" update --restart unless-stopped "$new" >/dev/null
    test "$(worker_status "$new")" = 'true 0'
    record_active "$new"
    switched=0
    remove_worker "$current" || echo "Could not remove previous worker $current." >&2
    if [[ -n "$leftover" && "$leftover" != "$new" ]]; then
      remove_worker "$leftover" || echo "Could not remove old worker $leftover." >&2
    fi
    # Free disk used by the replaced release image. It is still tagged if in use elsewhere.
    "${docker[@]}" image rm "$image:$old" >/dev/null 2>&1 || true
    echo "Deployed verified DALM-AI revision $target in $new."
    exit 0
  fi
  sleep 5
done
echo 'The new worker did not complete model loading and its first successful backend poll.' >&2
exit 1
