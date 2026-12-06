#!/usr/bin/env bash
# Assemble the replacement extension set ("stack") from the omni.physx build of build-omni.sh.
#
#   make-stack.sh STACK_DIR
#
# STACK_DIR (new) receives exts/<name>/ for the 31 extensions that replace Isaac Sim 5.1's omni.physx 107.3.26 set,
# SHA256SUMS of every file, and SOURCE.txt (tag, patches, toolchain, library hashes). The only change to the built
# files: Isaac Sim 5.1 pins every physics extension with exact = true at 107.3.26, so the versions 107.3.0-oss.N in
# each config/extension.toml are rewritten to 107.3.26.
#
# The GPU library omni.physx.foundation/bin/libPhysXGpu_64.so is taken from the PhysX SDK build (build-physx.sh output,
# physx/bin/linux.x86_64/checked/). build-omni.sh only copies that file, so after a GPU-only change (a new patch that
# touches nothing but the GPU sources) re-running build-physx.sh and this script is enough. If the omni build still
# holds an older copy, the script says so and uses the SDK's.
#
# Environment (optional):
#   WORK_DIR, PHYSX_SRC   as for build-physx.sh
#   PHYSX_STACK           the stack that was built (det2, gpu1 or none; default det2); the checkout must carry exactly
#                         its patches. SOURCE.txt records it and the hashes of its patches.
#   ISAACSIM_PREFIX       a Python environment with isaacsim 5.1.0 installed; if set, check that each extension of
#                         the stack has exactly one 107.3.26 counterpart there
set -euo pipefail

TAG=107.3-omni-and-physx-5.6.1
TAG_COMMIT=09ff24f3279b735e672ff27b155cbf49f6296f4d
EXT_VERSION=107.3.26
# the extensions built from the tag that have a 107.3.26 counterpart in Isaac Sim 5.1.0 (pip, isaacsim[all,extscache])
EXTS="omni.convexdecomposition omni.kit.property.physx omni.kvdb omni.localcache omni.physics omni.physics.physx
omni.physics.stageupdate omni.physics.tensors omni.physx omni.physx.asset_validator omni.physx.bundle omni.physx.camera
omni.physx.cct omni.physx.commands omni.physx.cooking omni.physx.demos omni.physx.fabric omni.physx.foundation
omni.physx.graph omni.physx.pvd omni.physx.supportui omni.physx.telemetry omni.physx.tensors omni.physx.tests
omni.physx.tests.visual omni.physx.ui omni.physx.vehicle omni.usd.metrics.assembler.physics omni.usd.schema.physx
omni.usdphysics omni.usdphysics.ui"

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PATCHES=$(cd "$HERE/../patches" && pwd)
WORK_DIR=$(realpath -m "${WORK_DIR:-$PWD/physx-det-work}")
PHYSX_SRC=$(realpath -m "${PHYSX_SRC:-$WORK_DIR/PhysX}")
S=$(realpath -m "${1:?usage: make-stack.sh STACK_DIR}")
B=$PHYSX_SRC/omni/_build/linux-x86_64/release/extsPhysics
GPU=$PHYSX_SRC/physx/bin/linux.x86_64/checked/libPhysXGpu_64.so
SP=lib/python3.11/site-packages
export GIT_OPTIONAL_LOCKS=0   # read the source checkout without refreshing its index

log() { echo "[make-stack] $(date -u +%FT%TZ) $*"; }
die() { echo "[make-stack] ERROR: $*" >&2; exit 1; }
# shellcheck source=stacks.sh
source "$HERE/stacks.sh"
resolve_stack || die "bad stack selection"

if [[ -e $S ]]; then die "$S exists"; fi
[[ -d $B ]] || die "no $B: run build-omni.sh first"
[[ -f $GPU ]] || die "no $GPU: run build-physx.sh first"
[[ $(git -C "$PHYSX_SRC" rev-parse HEAD) == "$TAG_COMMIT" ]] || die "$PHYSX_SRC is not at $TAG_COMMIT"
check_applied "$PATCHES" "$PHYSX_SRC" "$PHYSX_STACK" || die "set PHYSX_STACK to the stack that was built"
for n in $EXTS; do [[ -d $B/$n ]] || die "extension $n missing in $B"; done
if [[ -n ${ISAACSIM_PREFIX:-} ]]; then
  X=$ISAACSIM_PREFIX/$SP/isaacsim/extscache
  [[ -d $ISAACSIM_PREFIX/$SP/isaacsim-5.1.0.0.dist-info ]] || die "$ISAACSIM_PREFIX has no isaacsim 5.1.0"
  for n in $EXTS; do
    m=( "$X/$n-$EXT_VERSION+"* )
    [[ ${#m[@]} == 1 && -d ${m[0]} ]] || die "need exactly one $n-$EXT_VERSION+* in $X"
  done
  log "every extension has one $EXT_VERSION counterpart in $ISAACSIM_PREFIX"
fi

mkdir -p "$S/exts"
for n in $EXTS; do
  cp -rL "$B/$n" "$S/exts/$n"
  t=$S/exts/$n/config/extension.toml
  [[ -f $t ]] || die "no $t"
  sed -i -E "s/107\.3\.0-oss\.[0-9]+/$EXT_VERSION/g" "$t"
  grep -qE "^version *= *\"$EXT_VERSION\"" "$t" || die "version of $n is not $EXT_VERSION after the rewrite"
done
g=$S/exts/omni.physx.foundation/bin/libPhysXGpu_64.so
[[ -f $g ]] || die "no $g"
if ! cmp -s "$GPU" "$g"; then
  log "the omni build's libPhysXGpu_64.so differs from the SDK build's (built before the last build-physx.sh): using the SDK's"
  rm -f -- "$g"; cp -- "$GPU" "$g"
fi
(cd "$S" && find exts -type f -print0 | sort -z | xargs -0 sha256sum) > "$S/SHA256SUMS"

dirty=$(git -C "$PHYSX_SRC" status --porcelain --untracked-files=no -- physx omni/extensions omni/include | wc -l)
{
  echo "tag: $TAG ($TAG_COMMIT)"
  echo "stack: $PHYSX_STACK"
  echo "created: $(date -u +%FT%TZ)"
  echo "extensions: $(echo $EXTS | wc -w), versions rewritten 107.3.0-oss.N -> $EXT_VERSION"
  echo "modified_source_files: $dirty"
  (cd "$PATCHES" && sha256sum ./build-sm90-only.patch $(stack_patches "$PHYSX_STACK" | sed 's#^#./#')) | sed 's/^/patch_file: /'
  git -C "$PHYSX_SRC" diff "$TAG_COMMIT" -- physx omni/extensions omni/include | sha256sum | sed 's/ .*//; s/^/source_diff_sha256: /'
  grep -h 'GENERATE_ARCH_CODE_LIST' -m1 "$PHYSX_SRC/physx/source/compiler/cmakegpu/CMakeLists.txt" | sed 's/^[[:space:]]*/gpu_architectures: /'
  echo "plugin_sha256: $(sha256sum < "$S/exts/omni.physx/bin/libomni.physx.plugin.so" | cut -c1-64)"
  echo "gpu_library_sha256: $(sha256sum < "$S/exts/omni.physx.foundation/bin/libPhysXGpu_64.so" | cut -c1-64)"
} > "$S/SOURCE.txt"
cat "$S/SOURCE.txt"
log "done: $(wc -l < "$S/SHA256SUMS") files in $S; next: install-det-physx.sh"
