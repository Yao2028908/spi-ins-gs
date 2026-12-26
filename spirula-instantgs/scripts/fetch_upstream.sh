#!/usr/bin/env bash
# Clone (or refresh) the two upstream repositories under third_party/ at the
# commits pinned in UPSTREAM.lock.
#
#   scripts/fetch_upstream.sh            # clone missing repos, checkout pinned commits
#   scripts/fetch_upstream.sh --update   # fetch origin and re-pin to the latest default-branch commits
#
# Optional GitHub mirror for slow networks:
#   GITHUB_MIRROR=https://ghfast.top/https://github.com scripts/fetch_upstream.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
LOCK="$ROOT/UPSTREAM.lock"
MIRROR="${GITHUB_MIRROR:-}"
UPDATE=0
[ "${1:-}" = "--update" ] && UPDATE=1

repos=(
  "InstantGS|https://github.com/jonggul2/InstantGS.git"
  "spirula-studio|https://github.com/harry7557558/spirula-studio.git"
)

for entry in "${repos[@]}"; do
  name="${entry%%|*}"
  url="${entry#*|}"
  dir="$ROOT/third_party/$name"
  clone_url="${url/https:\/\/github.com/$MIRROR}"
  if [ ! -d "$dir/.git" ]; then
    echo "==> cloning $name"
    git clone --depth 50 "$clone_url" "$dir"
  fi
  if [ "$UPDATE" = "1" ]; then
    echo "==> updating $name to origin default branch"
    git -C "$dir" fetch --depth 50 origin
    git -C "$dir" checkout -q FETCH_HEAD
  else
    pinned="$(awk -v n="$name" '$1 ~ ("/" n "$") {print $3}' "$LOCK")"
    if [ -n "$pinned" ]; then
      echo "==> $name -> $pinned"
      if ! git -C "$dir" cat-file -e "$pinned^{commit}" 2>/dev/null; then
        git -C "$dir" fetch --depth 200 origin "$pinned" || git -C "$dir" fetch origin
      fi
      git -C "$dir" checkout -q "$pinned"
    fi
  fi
  git -C "$dir" log -1 --format="    $name at %H (%cI)"
done

cat <<'EOF'

Next steps (see README.md):
  * build spirula (Vulkan backend, CLI only — SfM lives in the Vulkan build):
      cd third_party/spirula-studio
      bash build_develop.bash -DSS_BACKEND=vulkan -DSS_BUILD_GUI=OFF
  * create the InstantGS env (NVIDIA Ampere+, driver >= 575):
      conda env create -f third_party/InstantGS/environment.yml
  * check everything:
      python -m spgs doctor --python "$(conda run -n instantgs which python)"
EOF