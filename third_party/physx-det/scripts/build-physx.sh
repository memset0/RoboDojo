#!/usr/bin/env bash
# Build the PhysX SDK (all targets, "checked" configuration) from NVIDIA's tag 107.3-omni-and-physx-5.6.1 with the
# source patches of one stack applied (stacks.sh: det2, gpu1 or none). omni.physx links the checked static libraries,
# and the GPU library (libPhysXGpu_64.so) must come from the same build, so build-omni.sh runs after this script. This
# script applies all of the stack's patches, including those for the omni.physx sources (gpu1-03), so that
# build-omni.sh builds from the same patched checkout.
#
#   build-physx.sh                  prepare the source (patches, GPU architectures, preset), then build
#   build-physx.sh --prepare-only   prepare the source only
#
# Environment (all optional):
#   WORK_DIR       scratch for the packman package cache and logs           default: $PWD/physx-det-work
#   PHYSX_SRC      checkout of https://github.com/NVIDIA-Omniverse/PhysX     default: $WORK_DIR/PhysX
#                  (cloned at the tag if missing; an existing checkout must be at the tag commit)
#   CUDA_HOME      CUDA toolkit providing bin/nvcc (tested: 12.8)           default: /usr/local/cuda
#   CUDA_ARCHS     comma-separated SM versions to emit SASS for; PTX is     default: 90
#                  emitted for the last one (e.g. "80,86,89,90")
#   PHYSX_STACK    det2: patches/r0065-deterministic-particles-v2.patch          default: det2
#                  gpu1: det2 + the three gpu1 patches (for cuda:0 physics; see stacks.sh)
#                  none: the unpatched tag (control build; PHYSX_DET_PATCH=0 selects it too)
#   JOBS           parallel make jobs                                        default: nproc
#   PM_PACKAGES_ROOT  packman package cache                                  default: $WORK_DIR/packman-repo
#   CC, CXX        host compilers (tested: gcc 11.4)                         default: gcc, g++
#
# Needs network access the first time (packman downloads a few small build dependencies).
# Output: $PHYSX_SRC/physx/bin/linux.x86_64/checked/ (static libraries and libPhysXGpu_64.so).
set -euo pipefail

TAG=107.3-omni-and-physx-5.6.1
TAG_COMMIT=09ff24f3279b735e672ff27b155cbf49f6296f4d
REPO_URL=https://github.com/NVIDIA-Omniverse/PhysX.git
PRESET=linux-carbonite-gcc
CMAKELISTS_GPU=physx/source/compiler/cmakegpu/CMakeLists.txt

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PATCHES=$(cd "$HERE/../patches" && pwd)
# shellcheck source=stacks.sh
source "$HERE/stacks.sh"
WORK_DIR=$(realpath -m "${WORK_DIR:-$PWD/physx-det-work}")
PHYSX_SRC=$(realpath -m "${PHYSX_SRC:-$WORK_DIR/PhysX}")
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
CUDA_ARCHS=${CUDA_ARCHS:-90}
JOBS=${JOBS:-$(nproc)}
export PM_PACKAGES_ROOT=${PM_PACKAGES_ROOT:-$WORK_DIR/packman-repo}
export CC=${CC:-gcc} CXX=${CXX:-g++}

log() { echo "[build-physx] $(date -u +%FT%TZ) $*"; }
die() { echo "[build-physx] ERROR: $*" >&2; exit 1; }
PREPARE_ONLY=0
case ${1:-} in
  "") ;;
  --prepare-only) PREPARE_ONLY=1 ;;
  *) die "usage: build-physx.sh [--prepare-only]" ;;
esac

# ---- checks -------------------------------------------------------------------------------------------------------
[[ $CUDA_ARCHS =~ ^[0-9]+(,[0-9]+)*$ ]] || die "CUDA_ARCHS must look like 90 or 80,86,90 (got '$CUDA_ARCHS')"
resolve_stack || die "bad stack selection"
if [[ $PREPARE_ONLY == 0 ]]; then
  [[ -x $CUDA_HOME/bin/nvcc ]] || die "no nvcc at $CUDA_HOME/bin/nvcc (set CUDA_HOME)"
  command -v cmake >/dev/null || die "cmake not found on PATH"
  command -v "$CC" >/dev/null && command -v "$CXX" >/dev/null || die "host compilers $CC / $CXX not found"
fi
command -v git >/dev/null || die "git not found"
(cd "$PATCHES" && sha256sum -c --quiet SHA256SUMS) || die "patch files do not match $PATCHES/SHA256SUMS"
mkdir -p "$WORK_DIR/logs"

# ---- source -------------------------------------------------------------------------------------------------------
if [[ ! -e $PHYSX_SRC ]]; then
  git lfs version >/dev/null 2>&1 || log "warning: git-lfs is not installed; LFS data files of the repository will be pointers"
  log "cloning $REPO_URL at $TAG into $PHYSX_SRC"
  git clone --branch "$TAG" --depth 1 "$REPO_URL" "$PHYSX_SRC"
fi
[[ -d $PHYSX_SRC/physx && -d $PHYSX_SRC/omni ]] || die "$PHYSX_SRC is not a PhysX repository checkout (physx/ and omni/ expected)"
head=$(git -C "$PHYSX_SRC" rev-parse HEAD)
[[ $head == "$TAG_COMMIT" ]] || die "$PHYSX_SRC is at $head, expected $TAG_COMMIT ($TAG)"

# source patches of the stack, in order: each is applied once; a re-run finds it applied. The checkout must end up
# carrying exactly the stack's patches (a checkout prepared for another stack is refused).
log "stack $PHYSX_STACK"
while read -r p; do
  [[ -n $p ]] || continue
  if git -C "$PHYSX_SRC" apply --check "$PATCHES/$p" 2>/dev/null; then
    git -C "$PHYSX_SRC" apply "$PATCHES/$p"; log "applied $p"
  elif git -C "$PHYSX_SRC" apply --reverse --check "$PATCHES/$p" 2>/dev/null; then
    log "$p already applied"
  else
    die "$PHYSX_SRC has local changes that conflict with $p"
  fi
done < <(stack_patches "$PHYSX_STACK")
check_applied "$PATCHES" "$PHYSX_SRC" "$PHYSX_STACK" \
  || die "use a fresh checkout of the tag for stack $PHYSX_STACK (or revert the other patches with git apply -R)"

# GPU architectures: reset the file to the tag, then reduce the architecture list. For CUDA_ARCHS=90 this is exactly
# patches/build-sm90-only.patch (the build that was measured).
git -C "$PHYSX_SRC" checkout "$TAG_COMMIT" -- "$CMAKELISTS_GPU"
if [[ $CUDA_ARCHS == 90 ]]; then
  git -C "$PHYSX_SRC" apply "$PATCHES/build-sm90-only.patch"
else
  ptx=${CUDA_ARCHS##*,}
  sed -i -E "/^IF\(PX_GENERATE_GPU_REDUCED_ARCHITECTURES\)/{n;s/GENERATE_ARCH_CODE_LIST\(SASS \"[0-9,]+\" PTX \"[0-9]+\"\)/GENERATE_ARCH_CODE_LIST(SASS \"$CUDA_ARCHS\" PTX \"$ptx\")/}" \
    "$PHYSX_SRC/$CMAKELISTS_GPU"
  grep -q "GENERATE_ARCH_CODE_LIST(SASS \"$CUDA_ARCHS\" PTX \"$ptx\")" "$PHYSX_SRC/$CMAKELISTS_GPU" \
    || die "could not set the GPU architecture list in $CMAKELISTS_GPU"
fi
log "GPU code: SASS $CUDA_ARCHS, PTX ${CUDA_ARCHS##*,}"

# Preset: NVIDIA's linux-carbonite preset (the switches omni.physx is built with) with gcc as the host compiler (the
# tag's linux-carbonite preset expects clang) and the reduced GPU architecture list switched on.
P=$PHYSX_SRC/physx/buildtools/presets/public
sed -e 's/name="linux-carbonite"/name="linux-carbonite-gcc"/' \
    -e 's/comment="Linux clang PhysX SDK general settings for Carbonite"/comment="linux-carbonite switches, gcc host compiler, reduced GPU architectures"/' \
    -e 's/targetPlatform="linux" compiler="clang"/targetPlatform="linux" compiler="gcc"/' \
    -e 's/name="PX_GENERATE_GPU_REDUCED_ARCHITECTURES" value="False"/name="PX_GENERATE_GPU_REDUCED_ARCHITECTURES" value="True"/' \
    -e 's#install/linux-carbonite/PhysX#install/linux-carbonite-gcc/PhysX#' \
    "$P/linux-carbonite.xml" > "$P/$PRESET.xml"
grep -q 'compiler="gcc"' "$P/$PRESET.xml" && grep -q 'REDUCED_ARCHITECTURES" value="True"' "$P/$PRESET.xml" \
  || die "could not derive $PRESET.xml from linux-carbonite.xml"

if [[ $PREPARE_ONLY == 1 ]]; then
  git -C "$PHYSX_SRC" status --short -- physx
  log "source prepared in $PHYSX_SRC (--prepare-only)"
  exit 0
fi

# ---- toolchain --------------------------------------------------------------------------------------------------------
export PATH=$CUDA_HOME/bin:$PATH CUDACXX=$CUDA_HOME/bin/nvcc
# cudaGL.h includes GL/gl.h; take it from the system, or from NVIDIA's opengl-linux packman package
if ! printf '#include <GL/gl.h>\n' | "$CC" -E -x c - >/dev/null 2>&1; then
  log "GL/gl.h not found on the system; pulling NVIDIA's opengl-linux package with packman"
  (cd "$PHYSX_SRC/physx" && bash ./buildtools/packman/packman pull ./dependencies.xml --platform linux-gcc)
  gl=$(ls -d "$PM_PACKAGES_ROOT"/chk/opengl-linux/*/include 2>/dev/null | head -1)
  [[ -n $gl && -f $gl/GL/gl.h ]] || die "no GL/gl.h in the opengl-linux package under $PM_PACKAGES_ROOT"
  export CPATH=$gl${CPATH:+:$CPATH}
fi
log "host $(hostname) nproc $(nproc) jobs $JOBS; $("$CXX" --version | head -1); $("$CUDA_HOME/bin/nvcc" --version | tail -1); $(cmake --version | head -1)"

# ---- generate and build --------------------------------------------------------------------------------------------
gen_log=$WORK_DIR/logs/physx-generate.log
build_log=$WORK_DIR/logs/physx-build-checked.log
log "generating makefiles (preset $PRESET), log $gen_log"
(cd "$PHYSX_SRC/physx" && ./generate_projects.sh "$PRESET") > "$gen_log" 2>&1 || { tail -40 "$gen_log"; die "generate_projects.sh failed"; }
log "building the checked configuration, log $build_log"
make -C "$PHYSX_SRC/physx/compiler/$PRESET-checked" -j"$JOBS" > "$build_log" 2>&1 || { tail -60 "$build_log"; die "make failed"; }

OUT=$PHYSX_SRC/physx/bin/linux.x86_64/checked
[[ -f $OUT/libPhysXGpu_64.so ]] || die "no $OUT/libPhysXGpu_64.so after the build"
git -C "$PHYSX_SRC" diff --stat -- physx | tail -1 | sed 's/^/[build-physx] source changes against the tag:/'
log "libPhysXGpu_64.so sha256 $(sha256sum < "$OUT/libPhysXGpu_64.so" | cut -c1-64)"
log "done; next: build-omni.sh"
