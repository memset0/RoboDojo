#!/usr/bin/env bash
# Put the deterministic omni.physx stack (made by make-stack.sh) into an Isaac Sim 5.1.0 pip installation.
#
#   install-det-physx.sh --stack STACK --env PREFIX        in place, on an environment you own (make a copy first)
#   install-det-physx.sh --stack STACK --sibling SRC DST   create a new environment DST next to SRC; SRC is not written
#   install-det-physx.sh --restore PREFIX                  undo an in-place install
#   install-det-physx.sh --check PREFIX                    start Isaac Sim (needs a GPU) and check what it loads
#
# PREFIX, SRC, DST: a Python environment prefix (conda environment or venv) with isaacsim 5.1.0 installed by pip
# (isaacsim[all,extscache]==5.1.0), i.e. PREFIX/lib/python3.11/site-packages/isaacsim-5.1.0.0.dist-info exists.
#
# What changes: the 31 directories PREFIX/lib/python3.11/site-packages/isaacsim/extscache/<ext>-107.3.26+* are replaced
# by the stack's copies of the same extensions. Nothing else. Bookkeeping goes to PREFIX/.physx-det/ (manifest.json,
# SHA256SUMS of the installed files, and for --env the original directories, which --restore moves back).
#
# --sibling: DST shares SRC's files through hard links, except
#   - the 31 replaced extension directories (new copies from the stack),
#   - Kit's writable directories isaacsim/kit/{data,cache,logs} (copied),
#   - text files that name SRC by absolute path (console-script shebangs, activate scripts, pyvenv.cfg, .pth files,
#     editable-install finders, ...): rewritten to name DST, as new files;
#   - absolute symlinks into SRC: re-pointed to DST.
#   SRC and DST must be on one filesystem. Never hard-link a git-tracked tree: a new hard link changes the shared inode's
#   ctime, which leaves the files stat-dirty in git's index, so every later `git status` / `git diff` in that work tree
#   re-reads (and with git-lfs re-hashes) all of them. --sibling therefore refuses a SRC that lies inside a git work
#   tree or contains a git repository (for example pip's editable `src/` checkouts); use --env on a copy instead.
#
# Rule for all modes: no file is ever written through a hard link. Replaced directories are moved away or unlinked
# first, and every new or rewritten file is a new inode.
set -euo pipefail

SP=lib/python3.11/site-packages
EXTSCACHE=$SP/isaacsim/extscache
ISAAC_DIST=$SP/isaacsim-5.1.0.0.dist-info
EXT_VERSION=107.3.26
KIT_WRITABLE="$SP/isaacsim/kit/data $SP/isaacsim/kit/cache $SP/isaacsim/kit/logs"
META_NAME=.physx-det
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

log() { echo "[install-det-physx] $(date -u +%FT%TZ) $*"; }
die() { echo "[install-det-physx] ERROR: $*" >&2; exit 1; }
usage() { sed -n '2,7p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }

python_for_tools() {   # a Python for small helper steps; never writes bytecode
  if command -v python3 >/dev/null; then echo python3; elif [[ -x $1/bin/python ]]; then echo "$1/bin/python"
  else die "no python3 on PATH"; fi
}

check_isaacsim() {
  [[ -d $1/$ISAAC_DIST ]] || die "$1 is not an Isaac Sim 5.1.0 pip installation ($ISAAC_DIST missing)"
  [[ -d $1/$EXTSCACHE ]] || die "no $EXTSCACHE in $1"
}

check_stack() {
  [[ -f $STACK/SHA256SUMS && -d $STACK/exts ]] || die "$STACK is not a stack made by make-stack.sh"
  log "verifying $STACK against its SHA256SUMS"
  (cd "$STACK" && sha256sum -c --quiet SHA256SUMS) || die "$STACK does not match its SHA256SUMS"
}

# TARGET[<ext>] = path of the extension directory relative to the prefix; exactly one <ext>-107.3.26+* each
declare -A TARGET
find_targets() {
  local p=$1 d n m
  for d in "$STACK"/exts/*; do
    n=${d##*/}
    m=( "$p/$EXTSCACHE/$n-$EXT_VERSION+"* )
    [[ ${#m[@]} == 1 && -d ${m[0]} && ! -L ${m[0]} ]] || die "need exactly one directory $EXTSCACHE/$n-$EXT_VERSION+* in $p, found: ${m[*]}"
    TARGET[$n]=${m[0]#"$p"/}
  done
  [[ -n ${TARGET[omni.physx]:-} && -n ${TARGET[omni.physx.foundation]:-} ]] || die "stack lacks omni.physx or omni.physx.foundation"
}

# refuse any path that is not strictly inside $1 (also through a symlinked parent)
inside() {
  local root=$1 p=$2 parent
  [[ $p == "$root"/* ]] || return 1
  parent=$(realpath -e "$(dirname "$p")") || return 1
  [[ $parent == "$root" || $parent == "$root"/* ]]
}

write_manifest() {   # $1 prefix, $2 mode, $3 source prefix or ""
  local p=$1 meta=$1/$META_NAME n py
  (cd "$p" && for n in $(printf '%s\n' "${!TARGET[@]}" | sort); do find "${TARGET[$n]}" -type f; done | sort \
     | xargs -d '\n' sha256sum) > "$meta/SHA256SUMS"
  local linked
  linked=$(cd "$p" && for n in "${!TARGET[@]}"; do find "${TARGET[$n]}" -type f -links +1; done | wc -l)
  [[ $linked == 0 ]] || die "$linked installed files have more than one link"
  for n in "${!TARGET[@]}"; do
    diff -rq "$STACK/exts/$n" "$p/${TARGET[$n]}" >/dev/null || die "installed $n differs from the stack"
  done
  py=$(python_for_tools "$p")
  MODE=$2 SRC_PREFIX=$3 PREFIX=$p STACK=$STACK PLUGIN=${TARGET[omni.physx]}/bin/libomni.physx.plugin.so \
  GPU=${TARGET[omni.physx.foundation]}/bin/libPhysXGpu_64.so TARGETS=$(for n in "${!TARGET[@]}"; do echo "$n=${TARGET[$n]}"; done) \
  "$py" -I -B - "$meta/manifest.json" <<'EOF'
import datetime, hashlib, json, os, sys
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()
e = os.environ
src_info = os.path.join(e["STACK"], "SOURCE.txt")
m = {
    "mode": e["MODE"],
    "prefix": e["PREFIX"],
    "source_prefix": e["SRC_PREFIX"] or None,
    "stack": e["STACK"],
    "stack_source": open(src_info).read().splitlines() if os.path.exists(src_info) else None,
    "created": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "plugin": e["PLUGIN"],
    "plugin_sha256": sha(os.path.join(e["PREFIX"], e["PLUGIN"])),
    "gpu_library": e["GPU"],
    "gpu_library_sha256": sha(os.path.join(e["PREFIX"], e["GPU"])),
    "extensions": dict(sorted(line.split("=", 1) for line in e["TARGETS"].splitlines())),
}
with open(sys.argv[1], "w") as f:
    json.dump(m, f, indent=2)
    f.write("\n")
print(f"plugin {m['plugin_sha256']}\ngpu_library {m['gpu_library_sha256']}")
EOF
}

# ---- --env: in place ------------------------------------------------------------------------------------------------
install_in_place() {
  local p meta n t
  p=$(realpath -e "$PREFIX")
  meta=$p/$META_NAME
  check_isaacsim "$p"; check_stack
  if [[ -e $meta ]]; then die "$meta exists: the stack is already installed (or a previous attempt stopped); run --restore first"; fi
  find_targets "$p"
  log "installing into $p (in place): ${#TARGET[@]} extension directories"
  mkdir -p "$meta/original"
  for n in $(printf '%s\n' "${!TARGET[@]}" | sort); do
    t=$p/${TARGET[$n]}
    inside "$p" "$t" || die "refusing $t"
    mv -- "$t" "$meta/original/"            # rename: no file is written or copied
    cp -a -- "$STACK/exts/$n" "$t"           # new files
  done
  write_manifest "$p" in-place ""
  log "done. Undo with: $0 --restore $p"
}

restore() {
  local p meta d t n=0
  p=$(realpath -e "$PREFIX"); meta=$p/$META_NAME
  [[ -d $meta/original ]] || die "no $meta/original: nothing to restore (a --sibling install is removed by deleting DST)"
  shopt -s nullglob
  for d in "$meta"/original/*; do
    t=$p/$EXTSCACHE/${d##*/}
    inside "$p" "$t" || die "refusing $t"
    if [[ -e $t ]]; then rm -rf --one-file-system -- "$t"; fi
    mv -- "$d" "$t"; n=$((n + 1))
  done
  shopt -u nullglob
  rmdir "$meta/original"
  rm -f -- "$meta/manifest.json" "$meta/SHA256SUMS"
  rmdir "$meta"
  log "restored $n original extension directories in $p"
}

# ---- --sibling ------------------------------------------------------------------------------------------------------
declare -A COPY ANCESTOR SKIP
mark_ancestors() { local r=$1; while [[ $r == */* ]]; do r=${r%/*}; ANCESTOR[$r]=1; done; }

clone_dir() {   # $1: path relative to SRC ("" = SRC itself)
  local rel=$1 s d e n r
  s=$SRC${rel:+/$rel}; d=$DST${rel:+/$rel}
  mkdir -- "$d"; chmod --reference="$s" -- "$d"
  for e in "$s"/* "$s"/.[!.]* "$s"/..?*; do
    [[ -e $e || -L $e ]] || continue
    n=${e##*/}; r=${rel:+$rel/}$n
    if [[ -n ${SKIP[$r]:-} ]]; then continue
    elif [[ -n ${COPY[$r]:-} ]]; then cp -a -- "$e" "$d/$n"
    elif [[ -n ${ANCESTOR[$r]:-} && -d $e && ! -L $e ]]; then clone_dir "$r"
    else cp -al -- "$e" "$d/$n"; fi
  done
}

install_sibling() {
  local n t g src_re dst_rep f l count=0 relinked=0
  SRC=$(realpath -e "$SRC_IN"); DST=$(realpath -m "$DST_IN")
  check_isaacsim "$SRC"; check_stack
  if [[ -e $DST ]]; then die "$DST exists"; fi
  if [[ $DST == "$SRC" || $DST == "$SRC"/* || $SRC == "$DST"/* ]]; then die "SRC and DST overlap"; fi
  [[ -d $(dirname "$DST") ]] || die "parent of $DST missing"
  [[ $(stat -c %d "$SRC") == $(stat -c %d "$(dirname "$DST")") ]] \
    || die "SRC and DST are on different filesystems (no hard links possible); copy SRC yourself and use --env"
  if [[ -e $SRC/$META_NAME ]]; then die "$SRC already has $META_NAME (it is a deterministic install itself)"; fi
  # never hard-link a git-tracked tree (checked before anything is created)
  if t=$(git -C "$SRC" rev-parse --show-toplevel 2>/dev/null); then
    die "$SRC is inside the git work tree $t: refusing to hard-link git-tracked files; use --env on a copy"
  fi
  g=$(find "$SRC" -xdev \( -type d -name .git -o -type f -name .git -size +0 \) -print -quit)
  [[ -z $g ]] || die "$SRC contains a git repository ($g): refusing to hard-link git-tracked files; use --env on a copy"
  find_targets "$SRC"

  for n in "${!TARGET[@]}"; do SKIP[${TARGET[$n]}]=1; mark_ancestors "${TARGET[$n]}"; done
  for t in $KIT_WRITABLE; do
    if [[ -e $SRC/$t ]]; then COPY[$t]=1; mark_ancestors "$t"; fi
  done

  log "creating $DST from $SRC (hard links, except: ${#TARGET[@]} replaced extension directories, Kit data/cache/logs)"
  shopt -s nullglob
  clone_dir ""
  shopt -u nullglob

  # absolute symlinks into SRC -> the same path under DST
  while IFS= read -r -d '' l; do
    t=$(readlink -- "$l")
    [[ $t == "$SRC" || $t == "$SRC"/* ]] || continue
    inside "$DST" "$l" || die "refusing $l"
    ln -sfn -- "$DST${t#"$SRC"}" "$l"; relinked=$((relinked + 1))
  done < <(find "$DST" -xdev -type l -print0)
  log "re-pointed $relinked absolute symlinks from SRC to DST"

  # text files that name SRC: rewritten as new files (temp file + rename), so SRC's inode is never written
  src_re=$(printf '%s' "$SRC" | sed 's/[][\.*^$#|]/\\&/g')
  dst_rep=$(printf '%s' "$DST" | sed 's/[\&#|]/\\&/g')
  while IFS= read -r -d '' f; do
    inside "$DST" "$f" || die "refusing $f"
    sed "s#${src_re}\([/\"' :;,=]\|\$\)#${dst_rep}\1#g" -- "$f" > "$f.physx-det-tmp"
    chmod --reference="$f" -- "$f.physx-det-tmp"; touch -r "$f" -- "$f.physx-det-tmp"
    mv -f -- "$f.physx-det-tmp" "$f"; count=$((count + 1))
  done < <(grep -rIlZ -F --exclude-dir=extscache --exclude-dir=__pycache__ -- "$SRC" "$DST" 2>/dev/null || true)
  log "rewrote $count text files that named SRC"

  # the stack
  for n in $(printf '%s\n' "${!TARGET[@]}" | sort); do
    t=$DST/${TARGET[$n]}
    if [[ -e $t ]]; then die "unexpected $t"; fi
    inside "$DST" "$t" || die "refusing $t"
    cp -a -- "$STACK/exts/$n" "$t"
  done
  mkdir -- "$DST/$META_NAME"
  write_manifest "$DST" sibling "$SRC"
  log "done: $DST ($(find "$DST" -xdev -type f -links +1 | wc -l) files shared with SRC by hard link)"
}

# ---- --check --------------------------------------------------------------------------------------------------------
check() {
  local p py
  p=$(realpath -e "$PREFIX")
  py=${PYTHON:-$p/bin/python}
  [[ -f $p/$META_NAME/manifest.json ]] || die "no $p/$META_NAME/manifest.json (install first)"
  log "starting Isaac Sim from $p (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset})"
  "$py" "$HERE/selfcheck.py" "$p" "$@"
}

# ---- arguments ------------------------------------------------------------------------------------------------------
STACK=""; MODE=""; PREFIX=""; SRC_IN=""; DST_IN=""
while (($#)); do
  case $1 in
    --stack) STACK=$(realpath -e "${2:?}"); shift 2 ;;
    --env) MODE="env"; PREFIX=${2:?}; shift 2 ;;
    --sibling) MODE=sibling; SRC_IN=${2:?}; DST_IN=${3:?}; shift 3 ;;
    --restore) MODE=restore; PREFIX=${2:?}; shift 2 ;;
    --check) MODE=check; PREFIX=${2:?}; shift 2; break ;;
    -h|--help) usage ;;
    *) die "unknown argument $1 (see --help)" ;;
  esac
done
case $MODE in
  env) [[ -n $STACK ]] || die "--stack STACK is required"; install_in_place ;;
  sibling) [[ -n $STACK ]] || die "--stack STACK is required"; install_sibling ;;
  restore) restore ;;
  check) check "$@" ;;
  *) usage ;;
esac
