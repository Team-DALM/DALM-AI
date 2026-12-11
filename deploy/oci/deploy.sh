#!/usr/bin/env bash
set -euo pipefail

root="$HOME/dalm-sydney"
repo="$root/worker"
state="$root/deploy-state"
service=ai-worker
legacy=dalm-sydney-ai-worker-1
blue=dalm-sydney-ai-worker-blue
green=dalm-sydney-ai-worker-green
image=dalm-sydney-ai-worker
docker=(sudo -n docker)

mkdir -p "$state"
exec 9>"$root/.worker-deploy.lock"
flock -n 9 || exit 0
cd "$repo"

if [[ -n "$(git status --porcelain)" ]]; then
  echo 'Worker checkout contains uncommitted changes. Deployment skipped.' >&2
  exit 1
fi

active="$legacy"
previous=
if [[ -f "$state/active" ]]; then
  read -r active previous < "$state/active"
  case "$active:$previous" in
    "$blue:$legacy"|"$blue:$green"|"$green:$blue") ;;
    *) echo 'Invalid active worker state.' >&2; exit 1 ;;
  esac
fi

worker_status() {
  "${docker[@]}" inspect -f '{{.State.Running}} {{.RestartCount}}' "$1"
}

drain() {
  # Release in-flight jobs before exiting. Keep the stopped container for recovery.
  "${docker[@]}" stop -t 600 "$1" >/dev/null
  local code
  code="$("${docker[@]}" inspect -f '{{.State.ExitCode}}' "$1")"
  if [[ "$code" != 0 ]]; then
    echo "Previous worker $1 exited with code $code. Check its logs and pending job leases." >&2
  fi
}

if [[ "$(worker_status "$active")" != 'true '* ]]; then
  echo "Active worker $active is unavailable. Inspect it before deploying." >&2
  exit 1
fi
if [[ -n "$previous" ]] && [[ "$(worker_status "$previous" 2>/dev/null)" == 'true '* ]]; then
  drain "$previous"
fi

git fetch --quiet origin main
target="$(git rev-parse refs/remotes/origin/main)"
old="$("${docker[@]}" inspect -f '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$active")"
if [[ "$target" == "$old" ]]; then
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
slot="$blue"
if [[ "$active" == "$blue" ]]; then
  slot="$green"
fi
archive="$(mktemp -d "$state/build.XXXXXX")"
slot_dir="$state/$slot"
old_image="$("${docker[@]}" inspect -f '{{.Image}}' "$active")"
candidate="$image:$slot"
deps=(Dockerfile pyproject.toml uv.lock packages weights)
deps_hash="$(git ls-tree "$target" -- "${deps[@]}" | sha256sum | cut -c1-32)"
base="$image:base-$deps_hash"
starting=0
reject=0

cleanup() {
  local result=$?
  if (( result != 0 && starting )) && ! grep -q "^$slot " "$state/active" 2>/dev/null; then
    if (( reject )); then
      printf '%s\n' "$target" > "$state/failed-revision"
    fi
    if [[ "$(worker_status "$slot" 2>/dev/null)" == 'true '* ]]; then
      # The candidate may already have claimed a job.
      drain "$slot" || echo "Could not stop candidate $slot." >&2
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
# Keep the candidate's Compose and config files separate from the live checkout.
# The override mounts the candidate configs and retains the shared model cache.
if "${docker[@]}" container inspect "$slot" >/dev/null 2>&1; then
  if [[ "$(worker_status "$slot")" == 'true '* ]]; then
    drain "$slot"
  fi
  "${docker[@]}" rm "$slot" >/dev/null
fi
mkdir -p "$slot_dir"
rm -rf -- "$slot_dir/configs"
cp -a "$archive/configs" "$slot_dir/configs"

cat > "$archive/slot.yaml" <<YAML
services:
  ai-worker:
    image: $candidate
    restart: "no"
    volumes:
      - "$slot_dir/configs:/app/configs:ro"
YAML
compose=(sudo -n docker compose -p dalm-sydney --project-directory "$repo"
  -f "$archive/docker-compose.yml" -f "$root/worker-network.yaml" -f "$archive/slot.yaml")
"${compose[@]}" config --quiet
# Both models must fit while the candidate is warming up.
used_bytes="$("${docker[@]}" stats --no-stream --format '{{json .MemUsage}}' "$active" | python3 -c '
import json, sys
used = json.load(sys.stdin).split(" / ")[0]
for unit, scale in (("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024), ("B", 1)):
    if used.endswith(unit):
        print(int(float(used[:-len(unit)]) * scale))
        break
')"
available_kib="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
if (( available_kib * 1024 < used_bytes + 1024**3 )); then
  echo 'Insufficient memory to warm a second worker with 1 GiB of host headroom.' >&2
  exit 1
fi

starting=1
"${compose[@]}" run -d --no-deps --pull never --name "$slot" \
  -e "DALM_WORKER_ID=$slot-$target" "$service" >/dev/null

for attempt in {1..84}; do
  if [[ "$(worker_status "$slot")" != 'true 0' ]]; then
    echo "Candidate $slot exited or restarted." >&2
    reject=1
    exit 1
  fi
  logs="$("${docker[@]}" logs --tail 200 "$slot" 2>&1)"
  if grep -Fq "Backend claim ready worker_id=$slot-$target" <<< "$logs"; then
    test "$("${docker[@]}" inspect -f '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$slot")" = "$target"
    "${docker[@]}" update --restart unless-stopped "$slot" >/dev/null
    test "$(worker_status "$slot")" = 'true 0'
    # Commit the promotion before draining so an interrupted deploy can resume.
    printf '%s %s\n' "$slot" "$active" > "$archive/active"
    mv -f "$archive/active" "$state/active"
    drain "$active"
    echo "Deployed verified DALM-AI revision $target in $slot."
    exit 0
  fi
  sleep 5
done
echo 'The candidate did not complete model loading and its first successful backend poll.' >&2
reject=1
exit 1
