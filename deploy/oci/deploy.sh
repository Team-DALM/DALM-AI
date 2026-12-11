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

valid_worker() {
  [[ "$1" == "$legacy" || "$1" =~ ^dalm-sydney-ai-worker-(blue|green)(-[0-9a-f]{40})?$ ]]
}

active="$legacy"
previous=
if [[ -f "$state/active" ]]; then
  read -r active previous < "$state/active"
  if ! valid_worker "$active" || ! valid_worker "$previous" || [[ "$active" == "$previous" ]]; then
    echo 'Invalid active worker state.' >&2
    exit 1
  fi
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

revision() {
  "${docker[@]}" inspect -f '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$1"
}

rejected() {
  [[ -f "$state/rejected/$1" ||
     ( -f "$state/failed-revision" && "$(cat "$state/failed-revision")" == "$1" ) ]]
}

reject_revision() {
  mkdir -p "$state/rejected"
  touch "$state/rejected/$1"
}

record_active() {
  local pending
  pending="$(mktemp "$state/active.XXXXXX")"
  printf '%s %s\n' "$1" "$2" > "$pending"
  mv -f "$pending" "$state/active"
}

backend_ready() {
  systemctl is-active --quiet dalm-sydney-tunnel.service &&
    curl -fsS --max-time 10 http://127.0.0.1:18002/ready >/dev/null
}

has_claim() {
  # Older rollback images log only HTTPX's successful claim response.
  local logs
  logs="$("${docker[@]}" logs --since "$2" "$1" 2>&1)" || return 2
  grep -Eq 'Backend claim ready worker_id=|/claim "HTTP/1[.]1 200 OK"' <<< "$logs"
}

memory_for_overlap() {
  local used_bytes available_kib
  used_bytes="$("${docker[@]}" stats --no-stream --format '{{json .MemUsage}}' "$1" | python3 -c '
import json, sys
used = json.load(sys.stdin).split(" / ")[0]
for unit, scale in (("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024), ("B", 1)):
    if used.endswith(unit):
        print(int(float(used[:-len(unit)]) * scale))
        break
else:
    sys.exit("Unsupported Docker memory usage format")
')" || return 1
  available_kib="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
  if (( available_kib * 1024 < used_bytes + 1024**3 )); then
    echo 'Insufficient memory to warm a second worker with 1 GiB of host headroom.' >&2
    return 1
  fi
}

rollback() {
  local fallback_revision status since result attempt
  echo "Active worker $active is unhealthy: $unhealthy." >&2
  if [[ -z "$previous" ]] || ! fallback_revision="$(revision "$previous" 2>/dev/null)" ||
    [[ ! "$fallback_revision" =~ ^[0-9a-f]{40}$ ]] || rejected "$fallback_revision"; then
    echo 'No eligible previous worker to roll back to.' >&2
    return 1
  fi
  if ! backend_ready; then
    echo 'Shared backend or tunnel is unavailable. Deferring slot rollback.' >&2
    return 1
  fi

  status="$(worker_status "$previous")"
  since="$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)"
  if [[ "$status" != 'true '* ]]; then
    if [[ "$active_status" == 'true '* ]]; then
      memory_for_overlap "$active" || return 1
    fi
    "${docker[@]}" start "$previous" >/dev/null
    status="$(worker_status "$previous")"
  fi
  for ((attempt = 0; attempt < 84; attempt++)); do
    [[ "$status" == 'true '* && "$(worker_status "$previous")" == "$status" ]] || break
    result=0
    has_claim "$previous" "$since" || result=$?
    if (( result == 0 )) && [[ "$(worker_status "$previous")" == "$status" ]]; then
      reject_revision "$old"
      record_active "$previous" "$active"
      drain "$active"
      echo "Rolled back DALM-AI from $old to $fallback_revision in $previous."
      return 0
    fi
    (( result != 2 )) || break
    sleep 5
  done

  echo "Rollback worker $previous did not prove readiness. Leaving $active in place." >&2
  # Release the extra memory after an unsuccessful warmup.
  if [[ "$(worker_status "$previous")" == 'true '* ]]; then
    drain "$previous"
  fi
  return 1
}

old="$(revision "$active")"
if [[ ! "$old" =~ ^[0-9a-f]{40}$ ]]; then
  echo "Active worker $active has no valid release revision." >&2
  exit 1
fi
active_status="$(worker_status "$active")"
unhealthy=
if [[ "$active_status" != 'true '* ]]; then
  unhealthy='container is not running'
else
  recent_exits="$("${docker[@]}" events --since 10m --until "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    --filter "container=$active" --filter event=die --format '{{.Action}}' | wc -l)"
  if (( recent_exits >= 3 )); then
    unhealthy='at least three exits in ten minutes'
  else
    claim_status=0
    has_claim "$active" 10m || claim_status=$?
    if (( claim_status == 2 )); then
      echo "Could not read logs for $active." >&2
      exit 1
    fi
    if (( claim_status == 1 )); then
      unhealthy='no successful backend claim in ten minutes'
    fi
  fi
fi
if [[ -n "$unhealthy" ]]; then
  rollback
  exit
fi

if [[ -n "$previous" ]] && [[ "$(worker_status "$previous" 2>/dev/null)" == 'true '* ]]; then
  drain "$previous"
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

backend_ready
color="$blue"
if [[ "$active" == "$blue"* ]]; then
  color="$green"
fi
# Use a new container name so a failed deployment cannot overwrite the
# last known working container in the inactive slot.
slot="$color-$target"
archive="$(mktemp -d "$state/build.XXXXXX")"
slot_dir="$state/$slot"
old_image="$("${docker[@]}" inspect -f '{{.Image}}' "$active")"
candidate="$image:$color"
deps=(Dockerfile pyproject.toml uv.lock packages weights)
deps_hash="$(git ls-tree "$target" -- "${deps[@]}" | sha256sum | cut -c1-32)"
base="$image:base-$deps_hash"
starting=0
reject=0

cleanup() {
  local result=$?
  if (( result != 0 && starting )) && ! grep -q "^$slot " "$state/active" 2>/dev/null; then
    if (( reject )); then
      reject_revision "$target"
    fi
    if [[ "$(worker_status "$slot" 2>/dev/null)" == 'true '* ]]; then
      # The candidate may already have claimed a job.
      drain "$slot" || echo "Could not stop candidate $slot." >&2
    fi
    if "${docker[@]}" container inspect "$slot" >/dev/null 2>&1; then
      "${docker[@]}" rm "$slot" >/dev/null && rm -rf -- "$slot_dir"
    else
      rm -rf -- "$slot_dir"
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
memory_for_overlap "$active"

starting=1
"${compose[@]}" run -d --no-deps --pull never --name "$slot" \
  -e "DALM_WORKER_ID=$slot" "$service" >/dev/null

for attempt in {1..84}; do
  if [[ "$(worker_status "$slot")" != 'true 0' ]]; then
    echo "Candidate $slot exited or restarted." >&2
    reject=1
    exit 1
  fi
  logs="$("${docker[@]}" logs --tail 200 "$slot" 2>&1)"
  if grep -Fq "Backend claim ready worker_id=$slot" <<< "$logs"; then
    test "$("${docker[@]}" inspect -f '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$slot")" = "$target"
    "${docker[@]}" update --restart unless-stopped "$slot" >/dev/null
    test "$(worker_status "$slot")" = 'true 0'
    # Commit the promotion before draining so an interrupted deploy can resume.
    record_active "$slot" "$active"
    drain "$active"
    if [[ -n "$previous" ]] && "${docker[@]}" container inspect "$previous" >/dev/null 2>&1; then
      if "${docker[@]}" rm "$previous" >/dev/null; then
        rm -rf -- "$state/$previous"
      fi
    fi
    echo "Deployed verified DALM-AI revision $target in $slot."
    exit 0
  fi
  sleep 5
done
echo 'The candidate did not complete model loading and its first successful backend poll.' >&2
reject=1
exit 1
