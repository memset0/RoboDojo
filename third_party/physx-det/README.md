# Deterministic PhysX for RoboDojo on Isaac Sim 5.1

Replaying the same action sequence in RoboDojo should give the same result. With stock Isaac Sim 5.1 it does for rigid
scenes, but not for liquid or cloth, and not always for articulated scenes on a busy host. This directory holds a source
patch for NVIDIA PhysX 5.6.1 and the scripts to build and install a replacement omni.physx extension set for Isaac Sim
5.1. RoboDojo's eval client also starts PhysX with 0 CPU worker threads (`src/eval_client/physx_threads.py`).

No binaries are included. The omni.physx build pulls NVIDIA-licensed prebuilt Kit extensions, so you build it locally.

| Branch | RoboDojo base |
|---|---|
| `det-physx-f57e163` | `f57e1633ffed59761bc8e568cfe7530c4b33381c` |
| `det-physx-a2bf7a7` | `a2bf7a7e640eea2d9df9e8d8b967c809d079ad13` |

Both bases install Isaac Sim 5.1.0 (`isaacsim[all,extscache]==5.1.0`). Both ship the same omni.physx 107.3.26 binaries:
the same sha256 of `libomni.physx.plugin.so` and `libPhysXGpu_64.so`. So the same stack serves both. The measurements
below were made on `f57e1633`.

## What is nondeterministic in stock Isaac Sim 5.1 + RoboDojo

How we measured: we ran one recorded control sequence twice, each time in a fresh process. After every physics step,
reset and settling included, we hashed the full state: robot joint and link states, every rigid and articulated
object, and the positions and velocities of all garment and fluid particles, with no rounding. Then we compared the two
runs step by step.

| Scene | Example task | Stock Isaac Sim 5.1 |
|---|---|---|
| Rigid | `push_T` (devices `cuda:0` and `cpu`), `pick_from_conveyor_by_image` | identical at every step |
| Liquid (PBD particles) | `pour_liquid_into_cup` | diverges at the first physics step of the task reset, before any action |
| Cloth (PBD particle cloth) | `fold_clothes` | identical until the gripper reaches the garment (about 45 control ticks into the replay), then diverges by up to 0.12 m. In one sequence the official success verdict differed between runs of the same actions |
| Articulated, busy host | `fill_egg_holder` | identical on an idle host. If the CPU is starved during the task reset, the eggs can settle in an alternate state (up to 0.5 mm apart at the end of the reset; seen in 10 of 1,510 starts) |

There are three causes:

1. **Particle–rigid contact order.** PhysX's GPU contact generation takes output slots with `atomicAdd`, so the order of
   the contact list changes from run to run. The sorts that follow are stable, but they key on the particle id alone or
   on the rigid body alone, so equal keys keep their arrival order. The solver then adds floats in a varying order, and
   two-way coupling feeds the rounding difference back into the rigid bodies. The same holds for each particle's
   one-way (static) contact slots. This is the cause for both liquid and cloth.
2. **Float `atomicAdd` in some particle kernels:** cloth aerodynamics (normals, drag and lift impulses), inflatable volume
   normals, and particle deltas of rigid attachments.
3. **PhysX CPU worker threads.** PhysX runs its CPU-side work on 8 worker threads by default. Under CPU load, their
   scheduling can change the result of a step. That is the `fill_egg_holder` case.

## What the fix does

1. **`patches/r0065-deterministic-particles-v2.patch`** changes the GPU library `libPhysXGpu_64.so` only.
   - Contact order. After the stock radix sorts in `PxgParticleSystemCore::sortContacts`, three new kernels put every
     run of equal keys into a canonical order. Each particle's contacts are sorted by (rigid node index, bits of
     normal and separation). Each rigid body's contacts are then re-sorted, stably, from that canonical order. Each
     particle's one-way contact slots are sorted by (normal/separation bits, node index). Contacts that compare equal
     are identical in every field the solver reads, so their relative order cannot change a sum. All later sums then
     run in a fixed order.
   - Fixed-point sums. The float `atomicAdd`s of cause 2 become 64-bit integer adds into a per-particle buffer, which
     is converted back to float once. Integer addition is associative, so the result no longer depends on thread
     order. Scales: 2^32 for normals, 2^40 for position and velocity deltas. A slot that receives a single
     contribution of at least 2^-9 (normals) or 2^-17 (deltas) in magnitude gets the stock float value.
2. **The whole omni.physx stack, rebuilt from public source.** Isaac Sim 5.1 links its CPU PhysX statically into
   `libomni.physx.plugin.so` 107.3.26. That is a later internal NVIDIA revision than any public PhysX tag. A GPU library
   built from public source, including NVIDIA's own build of the tag, stalls on the first GPU step against that plugin:
   the CPU and GPU sides disagree on shared structures and virtual tables. So the GPU library cannot be swapped alone.
   The scripts build the PhysX SDK (`checked` configuration, which omni.physx links) and the omni.physx extensions from
   tag `107.3-omni-and-physx-5.6.1` (`09ff24f3279b735e672ff27b155cbf49f6296f4d`). They then put the 31 resulting
   extensions in place of Isaac Sim's 107.3.26 set. Isaac Sim pins every physics extension `exact = true` at 107.3.26,
   so the versions `107.3.0-oss.N` in the copies' `extension.toml` are rewritten to `107.3.26`. Nothing else in the
   built files changes.
3. **0 PhysX CPU worker threads** in RoboDojo's own launch path (cause 3). `src/eval_client/main.py` adds
   `--/persistent/physics/numThreads=0` to the Kit arguments before `AppLauncher` starts Kit. Isaac Lab selects PhysX's
   own CPU dispatcher, which with 0 threads runs each CPU task on the thread that submits it. This part works with stock
   Isaac Sim too. See [PhysX worker threads](#physx-worker-threads-in-robodojo).

## Measured result

These runs used RoboDojo `f57e1633`, Isaac Sim 5.1.0, NVIDIA H200 GPUs, and a stack built with gcc 11.4 and CUDA 12.8 for
sm_90.

- `pour_liquid_into_cup` (device `cpu`): two fresh processes are bit-identical at all 2,552 hashed steps, including the
  6,072 fluid particles. The same rebuilt stack without the patch diverges at step 0, as stock does.
- `fold_clothes` (device `cuda:0`): bit-identical at all 3,642 hashed steps, including the 9,625 garment particles.
- Each task gave one digest sequence across two machines, two GPUs, and two ways of loading the stack.
- `fill_egg_holder` with the host CPU starved during the reset: with 0 worker threads, 8 of 8 runs settled in the
  majority state. Idle runs were bit-identical to the default 8 threads over all 4,862 steps. We measured no cost
  (replay 44.4 s, against 44.6–47.5 s with 8 threads).

## Limits

- **Not the shipped binaries.** On rigid tasks the rebuilt stack is deterministic, but from some step on it differs from
  Isaac Sim's shipped 107.3.26 in the last bits. Examples: about 1e-12 from control tick 33 of a `push_T` replay on
  `cpu`, and 5e-13 from step 427 on `cuda:0`. The difference then grows as contact dynamics do (T-block velocities up to
  0.19 m/s apart, with the same verdict in our runs). Trajectories recorded on stock Isaac Sim therefore do not replay
  byte-exactly on this stack. Record anew on it if you need exact replay.
- **Rendering.** Liquid isosurface extraction still uses float atomics. Camera images of liquid can differ between
  replays even when the particle state is bit-identical. RTX rendering is not bit-repeatable in general either.
- **Contact overflow.** Which contacts survive is still order-dependent when a particle has more than 12 one-way
  contacts, or when the scene exceeds its `maxContacts`. None of our tests triggered either.
- **Untested sites.** The fixed-point sums for drag and lift, inflatables and rigid attachments are verified only to do
  no harm. RoboDojo's scenes don't use them (garments have drag = lift = 0; there are no inflatables or attachments).
  PBD particles only: FEM soft bodies and deformables are not covered.
- **GPU architecture.** Measured with sm_90 code on H200. For other GPUs, build with `CUDA_ARCHS`. We expect the ordering
  fix to hold on any architecture, but we have not measured it, and results from different GPU models or different
  builds are not expected to equal each other.
- **Worker threads.** Never use 1 PhysX worker thread: under CPU load the task reset hangs. RoboDojo refuses it.
- **Size.** The rebuilt `libomni.physx.plugin.so` keeps full symbols (about 475 MB), so start-up takes a few seconds
  longer.
- Isaac Sim 5.1.0 (omni.physx 107.3.26) only.

## Build

Tested toolchain: Linux x86_64, gcc 11.4, CUDA 12.8 (nvcc 12.8.61), cmake 3.31, git and git-lfs. The build needs about
20 GB of disk (source, build, packman cache) and network access to NVIDIA's packman servers and Kit extension registry.
It took a few minutes per step on 48–64 cores.

```bash
export WORK_DIR=$HOME/physx-det          # packman cache, logs, PhysX checkout (default: ./physx-det-work)
export CUDA_HOME=/usr/local/cuda-12.8
export CUDA_ARCHS=90                     # SASS for these SMs, PTX for the last one, e.g. 80,86,89,90
S=third_party/physx-det/scripts

$S/build-physx.sh                        # clone the tag, apply the patch, build the PhysX SDK (checked)
$S/build-omni.sh                         # build the omni.physx extensions against it
$S/make-stack.sh $WORK_DIR/stack         # assemble the 31 extensions, SHA256SUMS, SOURCE.txt
```

Options:
- `build-physx.sh --prepare-only` applies the patches and writes the preset without building.
- `PHYSX_SRC=<checkout>` uses an existing PhysX checkout; it must be at the tag commit.
- `PHYSX_DET_PATCH=0` builds the unpatched tag, as a control.
- `make-stack.sh` with `ISAACSIM_PREFIX=<env>` checks the stack against your Isaac Sim install.

The PhysX build uses NVIDIA's `linux-carbonite` preset switches with gcc as the host compiler (the tag's preset expects
clang). It also uses the reduced GPU architecture list; for `CUDA_ARCHS=90` that is exactly `patches/build-sm90-only.patch`.

## Install

The installer works on a Python environment prefix (conda environment or venv) that has Isaac Sim 5.1.0 installed by
pip, as `scripts/install.sh` or the `Dockerfile` set up. It replaces the 31 directories
`lib/python3.11/site-packages/isaacsim/extscache/<ext>-107.3.26+*` and nothing else. It records what it did in
`<prefix>/.physx-det/` (`manifest.json`, `SHA256SUMS`).

```bash
I=third_party/physx-det/scripts/install-det-physx.sh

# A. in place, on an environment you own; make a copy first, e.g.
conda create -n RoboDojo-det --clone RoboDojo
$I --stack $WORK_DIR/stack --env "$(conda info --base)/envs/RoboDojo-det"
$I --restore "$(conda info --base)/envs/RoboDojo-det"      # undo; moves the original directories back

# B. a sibling environment that shares the unchanged files with the original through hard links
$I --stack $WORK_DIR/stack --sibling /path/to/env /path/to/env-det

# check: start Isaac Sim from the environment (one GPU) and verify which PhysX libraries it maps
OMNI_KIT_ACCEPT_EULA=YES $I --check /path/to/env-det
```

Rules the installer keeps:
- No file is ever written through a hard link. Replaced directories are moved away (`--env`) or never linked
  (`--sibling`), and every new or rewritten file is a new inode. So a hard-link clone (for example `conda create
  --clone`) never changes its source.
- `--sibling` copies Kit's writable directories (`isaacsim/kit/{data,cache,logs}`). It rewrites text files that name
  the source prefix (script shebangs, `pyvenv.cfg`, `.pth` files, editable-install finders) as new files, and re-points
  absolute symlinks. Source and target must be on one filesystem.
- **`--sibling` refuses to hard-link a git-tracked tree.** It stops before creating anything if the source lies inside a
  git work tree or contains a git repository (for example pip's editable `src/` checkouts). A new hard link changes the
  ctime of the shared inode, which leaves every such file stat-dirty in git's index. Every later `git status` or
  `git diff` in that work tree then re-reads and re-hashes all of them (with git-lfs, the whole LFS store), and
  `git diff` never writes the refreshed index back. Use `--env` on a copy instead.

## PhysX worker threads in RoboDojo

`src/eval_client/main.py` calls `add_physx_thread_kit_args(args_cli)` right before `AppLauncher(args_cli)`. This
appends `--/persistent/physics/numThreads=N` to `--kit_args`. The value then reaches Kit like this:

1. Isaac Lab's `AppLauncher` appends `kit_args` to `sys.argv`.
2. `SimulationApp` passes unknown arguments to Kit.
3. A command-line setting overrides the value stored in Kit's `user.config.json`.
4. omni.physx reads the setting when it creates the first PhysX scene and rebuilds its CPU dispatcher with N threads.

| `ROBODOJO_PHYSX_NUM_THREADS` | Effect |
|---|---|
| unset or empty | `0` (deterministic) |
| `0`, `2`, `3`, … | that number of worker threads |
| `kit` | adds nothing; Kit's own setting applies (stock behaviour, 8 by default) |
| `1`, negative, or not a number | refused: the client exits before starting Kit |

An explicit `--/persistent/physics/numThreads=N` in `--kit_args` takes precedence; 1 is refused there too.

## Files

| File | What |
|---|---|
| `patches/r0065-deterministic-particles-v2.patch` | the determinism patch, against tag `107.3-omni-and-physx-5.6.1`; six files under `physx/source/gpucommon` and `physx/source/gpusimulationcontroller` |
| `patches/build-sm90-only.patch` | build only: SASS and PTX for sm_90 in the reduced architecture list |
| `patches/SHA256SUMS` | the scripts refuse patches that do not match it |
| `scripts/build-physx.sh` | PhysX SDK: clone, patch, preset, `checked` build |
| `scripts/build-omni.sh` | omni.physx extensions against that SDK (`--devphysx`) |
| `scripts/make-stack.sh` | the 31-extension replacement set, with version rewrite and hashes |
| `scripts/install-det-physx.sh` | install in place or as a sibling, restore, check |
| `scripts/selfcheck.py` | what `--check` runs inside Isaac Sim |

Patch hashes (sha256):

```
2413f91a510a0162a8d2a6b6d18ee4dbb817bc002ecb46c5f82f8cb6e8e625e4  r0065-deterministic-particles-v2.patch
2bfa763dedda8a808cf4c82181f06efab2581c9ef8e7e263f0e654162cc8ad7a  build-sm90-only.patch
```

The patch files must stay byte-exact. Keep whitespace fixers (such as the `trailing-whitespace` pre-commit hook) away
from `patches/`.
