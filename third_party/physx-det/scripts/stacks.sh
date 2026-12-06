# Sourced by build-physx.sh, build-omni.sh and make-stack.sh: the stacks these scripts build, and which source
# patches a PhysX checkout carries. Select a stack with PHYSX_STACK (default det2).
#
#   det2   patches/r0065-deterministic-particles-v2.patch (GPU library only): deterministic particle contacts and
#          fixed-point particle sums. Use it with RoboDojo's default physics device (cpu).
#   gpu1   det2 plus three patches for Isaac Lab's cuda:0 physics, which runs PhysX with the direct GPU API:
#            gpu1-01-broadphase-direct-api-pose.patch             GPU library
#            gpu1-02-direct-api-host-transform-cache.patch        GPU library
#            gpu1-03-omni-particles-under-suppressed-readback.patch  omni.physx plugin
#          Use it to run every RoboDojo task on cuda:0. It contains det2, so it is a replacement for det2, not an
#          addition to it.
#   none   the unpatched tag (control build). PHYSX_DET_PATCH=0 selects it too.
#
# The patches are applied in the order listed. build-sm90-only.patch is a build setting, not a source patch; it is
# handled separately (CUDA_ARCHS).

STACK_PATCHES_det2="r0065-deterministic-particles-v2.patch"
STACK_PATCHES_gpu1="r0065-deterministic-particles-v2.patch gpu1-01-broadphase-direct-api-pose.patch
gpu1-02-direct-api-host-transform-cache.patch gpu1-03-omni-particles-under-suppressed-readback.patch"
STACK_PATCHES_none=""
# every source patch of any stack
ALL_SOURCE_PATCHES=$STACK_PATCHES_gpu1

# resolve_stack: set PHYSX_STACK from PHYSX_STACK / PHYSX_DET_PATCH and check it; prints nothing
resolve_stack() {
  local legacy=${PHYSX_DET_PATCH:-}
  [[ -z $legacy || $legacy == 0 || $legacy == 1 ]] || { echo "PHYSX_DET_PATCH must be 0 or 1" >&2; return 1; }
  if [[ -z ${PHYSX_STACK:-} ]]; then
    if [[ $legacy == 0 ]]; then PHYSX_STACK=none; else PHYSX_STACK=det2; fi
  elif [[ $legacy == 0 && $PHYSX_STACK != none ]]; then
    echo "PHYSX_DET_PATCH=0 (control build) conflicts with PHYSX_STACK=$PHYSX_STACK" >&2; return 1
  fi
  case $PHYSX_STACK in
    det2|gpu1|none) ;;
    *) echo "PHYSX_STACK must be det2, gpu1 or none (got '$PHYSX_STACK')" >&2; return 1 ;;
  esac
  export PHYSX_STACK
}

# stack_patches NAME: the stack's source patches, one per line, in application order
stack_patches() {
  local v="STACK_PATCHES_$1" p
  [[ -n ${!v+x} ]] || return 1
  for p in ${!v}; do echo "$p"; done
}

# applied_patches PATCH_DIR PHYSX_SRC: the source patches the checkout carries, one per line (a patch counts as
# carried when it reverses cleanly)
applied_patches() {
  local p
  for p in $ALL_SOURCE_PATCHES; do
    if git -C "$2" apply --reverse --check "$1/$p" 2>/dev/null; then echo "$p"; fi
  done
}

# check_applied PATCH_DIR PHYSX_SRC STACK: fail unless the checkout carries exactly the stack's patches
check_applied() {
  local want have
  want=$(stack_patches "$3" | sort)
  have=$(applied_patches "$1" "$2" | sort)
  if [[ $want != "$have" ]]; then
    echo "$2 carries [$(echo $have)], but stack $3 is [$(echo $want)]" >&2
    return 1
  fi
}
