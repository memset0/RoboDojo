#!/usr/bin/env bash
# Build the omni.physx extension set of tag 107.3-omni-and-physx-5.6.1 against the PhysX SDK that build-physx.sh
# built in the same checkout ("--devphysx": the CPU PhysX is linked statically into libomni.physx.plugin.so, and
# omni.physx.foundation receives the GPU library libPhysXGpu_64.so from that build).
#
#   build-omni.sh
#
# Environment (all optional; use the same values as for build-physx.sh):
#   WORK_DIR, PHYSX_SRC, JOBS, PM_PACKAGES_ROOT
#   PHYSX_STACK   the stack build-physx.sh prepared (det2, gpu1 or none; default det2). The checkout must carry
#                 exactly that stack's patches; for gpu1 that includes the omni.physx patch gpu1-03.
#
# Needs network access: packman fetches the Kit SDK and other build dependencies (about 13 GB of package cache), and
# the omni.physx.foundation step pulls the five extensions NVIDIA does not build from source in this repository
# (omni.physx.cooking, omni.physx.telemetry, omni.physics, omni.physics.stageupdate, omni.physics.physx) from the Kit
# extension registry into Kit's user data directory (~/.local/share/ov/data). Those are NVIDIA-licensed binaries:
# build locally, do not redistribute the output.
# Output: $PHYSX_SRC/omni/_build/linux-x86_64/release/extsPhysics/ (next step: make-stack.sh).
set -euo pipefail

TAG_COMMIT=09ff24f3279b735e672ff27b155cbf49f6296f4d
WORK_DIR=$(realpath -m "${WORK_DIR:-$PWD/physx-det-work}")
PHYSX_SRC=$(realpath -m "${PHYSX_SRC:-$WORK_DIR/PhysX}")
JOBS=${JOBS:-$(nproc)}
export PM_PACKAGES_ROOT=${PM_PACKAGES_ROOT:-$WORK_DIR/packman-repo}

log() { echo "[build-omni] $(date -u +%FT%TZ) $*"; }
die() { echo "[build-omni] ERROR: $*" >&2; exit 1; }
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PATCHES=$(cd "$HERE/../patches" && pwd)
# shellcheck source=stacks.sh
source "$HERE/stacks.sh"
resolve_stack || die "bad stack selection"

O=$PHYSX_SRC/omni
GPU=$PHYSX_SRC/physx/bin/linux.x86_64/checked/libPhysXGpu_64.so
[[ -d $O ]] || die "no $O (set PHYSX_SRC to the checkout used by build-physx.sh)"
[[ $(git -C "$PHYSX_SRC" rev-parse HEAD) == "$TAG_COMMIT" ]] || die "$PHYSX_SRC is not at $TAG_COMMIT"
[[ -f $GPU ]] || die "no $GPU: run build-physx.sh first"
check_applied "$PATCHES" "$PHYSX_SRC" "$PHYSX_STACK" || die "set PHYSX_STACK as for build-physx.sh"
log "stack $PHYSX_STACK"
mkdir -p "$WORK_DIR/logs"

# 1. fetch the build dependencies and generate makefiles; --devphysx links _build/target-deps/physx to ../physx
gen_log=$WORK_DIR/logs/omni-generate.log
log "fetch + generate (release, --devphysx), log $gen_log"
(cd "$O" && ./build.sh -r -g --devphysx) > "$gen_log" 2>&1 || { tail -40 "$gen_log"; die "omni generate failed"; }

# 2. compile every extension of the "simulation" group except the tests and omni.physx.foundation, plus the
#    "foundation" project and the schema
M=$O/_compiler/gmake2
[[ -f $M/Makefile ]] || die "no $M/Makefile after generation"
mapfile -t targets < <(grep -E '^simulation:' "$M/Makefile" | cut -d: -f2- | tr ' ' '\n' \
                       | grep -v -e '^$' -e '^omni\.physx\.foundation$' -e 'tests')
((${#targets[@]} > 20)) || die "unexpected target list in $M/Makefile: ${targets[*]}"
build_log=$WORK_DIR/logs/omni-build-release.log
log "compiling foundation omni.usd.schema.physx and ${#targets[@]} extension targets, log $build_log"
make -C "$M" config=release_x86_64 -j"$JOBS" foundation omni.usd.schema.physx "${targets[@]}" > "$build_log" 2>&1 \
  || { tail -60 "$build_log"; die "omni build failed"; }

# 3. omni.physx.foundation: Kit precaches the registry extensions listed above and copies our GPU library in
f_log=$WORK_DIR/logs/omni-build-foundation.log
log "omni.physx.foundation (Kit registry precache), log $f_log"
make -C "$M" config=release_x86_64 omni.physx.foundation > "$f_log" 2>&1 || { tail -40 "$f_log"; die "foundation step failed"; }

E=$O/_build/linux-x86_64/release/extsPhysics
cmp -s "$GPU" "$E/omni.physx.foundation/bin/libPhysXGpu_64.so" \
  || die "omni.physx.foundation/bin/libPhysXGpu_64.so is not the GPU library built by build-physx.sh"
log "libomni.physx.plugin.so sha256 $(sha256sum < "$E/omni.physx/bin/libomni.physx.plugin.so" | cut -c1-64)"
log "libPhysXGpu_64.so       sha256 $(sha256sum < "$E/omni.physx.foundation/bin/libPhysXGpu_64.so" | cut -c1-64)"
log "done; next: make-stack.sh STACK_DIR"
