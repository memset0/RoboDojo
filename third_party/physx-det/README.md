# Deterministic PhysX for RoboDojo on Isaac Sim 5.1

Replaying the same action sequence in RoboDojo should give the same result. With stock Isaac Sim 5.1 it does for rigid
scenes, but not for liquid or cloth, and not always for articulated scenes on a busy host. This directory holds a source
patch for NVIDIA PhysX 5.6.1 and the scripts to build and install a replacement omni.physx extension set for Isaac Sim
5.1. RoboDojo's eval client also starts PhysX with 0 CPU worker threads (`src/eval_client/physx_threads.py`).

No binaries are included. The omni.physx build pulls NVIDIA-licensed prebuilt Kit extensions, so you build it locally.

Branch `native-gpu-1204` adds **native GPU physics**: every RoboDojo task runs on `cuda:0`, with three more patches to
the same PhysX / omni.physx build (stack `gpu1`) and four RoboDojo commits. See [Native GPU](#native-gpu-cuda0-for-every-task).
One of them keeps articulations awake on every device, which also changes the default `cpu` lane
([Sleeping articulations](#sleeping-articulations)).

## RoboDojo versions

| Branch | RoboDojo base | Stacks it builds |
|---|---|---|
| `det-physx-a2bf7a7` | `a2bf7a7e640eea2d9df9e8d8b967c809d079ad13` (2026-12-04) | `det2` |
| `det-physx-f57e163` | `f57e1633ffed59761bc8e568cfe7530c4b33381c` (before 2026-12-04) | `det2` |
| `native-gpu-1204` | `det-physx-a2bf7a7` plus native GPU (four RoboDojo commits, the `gpu1` patches) | `det2`, `gpu1` |

The two `det-physx-*` branches carry the same files. Everything under `third_party/physx-det/` and
`src/eval_client/physx_threads.py` is byte-identical. `native-gpu-1204` builds `det2` exactly as they do (same patch, same
result) and adds the `gpu1` stack. `src/eval_client/main.py` differs a lot between the two versions, so the 5-line hook sits at a
different line. In both, it runs right after `add_zero_delay_kit_args(args_cli)` and right before
`AppLauncher(args_cli)`.

Both bases install Isaac Sim 5.1.0 (`isaacsim[all,extscache]==5.1.0`, in the `Dockerfile` and `scripts/install.sh`). Both
ship the same omni.physx 107.3.26 binaries: the same sha256 of `libomni.physx.plugin.so` and `libPhysXGpu_64.so`. So the
same stack serves both. The measurements in [Measured result](#measured-result) were made on `f57e1633`. What was
checked on each branch is in [Verified on each branch](#verified-on-each-branch).

To add the fix to another checkout of one of these versions, cherry-pick the branch's commits on top of its base:

```bash
git fetch <remote> det-physx-a2bf7a7
git cherry-pick a2bf7a7e640eea2d9df9e8d8b967c809d079ad13..FETCH_HEAD   # for f57e1633: det-physx-f57e163, f57e1633..FETCH_HEAD
```

On another RoboDojo version, the cherry-pick may conflict in `src/eval_client/main.py`. In that case, keep the 5 lines
directly before `app_launcher = AppLauncher(args_cli)`. The rest of the change consists of new files only.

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

## Verified on each branch

Checked on 2026-12-06 on each branch's own commit, with NVIDIA H200 GPUs, one GPU per process.

- **Stack.** This branch's `make-stack.sh` assembled the 31 extensions from the build used in
  [Measured result](#measured-result) (the patched tag, gcc 11.4, CUDA 12.8, sm_90). `build-physx.sh` and `build-omni.sh`
  were not run again for this check. In the stack, `libomni.physx.plugin.so` has sha256 `1b0581e7…` and
  `libPhysXGpu_64.so` has `2c54677b…`.
- **Install.** `install-det-physx.sh --sibling` made one new environment per branch, from a venv with RoboDojo's
  dependencies and Isaac Sim 5.1.0 installed by pip. The RoboDojo checkout in it was at the branch commit. Then
  `install-det-physx.sh --check` ran `selfcheck.py`.
- **Replay.** An external replay checker ran each recorded control sequence twice, each time in a fresh process. The
  checker is not part of this repository. It starts Isaac Sim through Isaac Lab's `AppLauncher` with its own script,
  not through `src/eval_client/main.py`, and builds the task from the branch's checkout. It hashes the full state after
  every physics step, as described in
  [What is nondeterministic](#what-is-nondeterministic-in-stock-isaac-sim-51--robodojo), with Kit's default of 8 PhysX
  worker threads. The control sequences were recorded on `f57e1633`. On `a2bf7a7e` the same seed and layout place the
  objects slightly differently (the pour bottle starts 2.9 mm from where it was recorded), so there the same actions
  run on a slightly different scene.
- **Sanity scan** of every replay run:
  - no log line matches the PhysX warnings that `src/eval_client/physx_warning_monitor.py` reacts to, or a CUDA error;
  - no NaN or Inf in the recorded state;
  - rigid bodies and robot links stay at or below 10 m/s, and particles at or below 20 m/s;
  - no object goes below z = −0.05 m;
  - the process ends normally.

  Objects that the task reset parks far above the scene (z > 1000 m) fall freely there; they are left out of the speed
  bound.
- **Eval client.** `scripts/eval_policy.sh` (task `fill_egg_holder`, `arx_x5`, policy `DP`) started
  `src/eval_client/main.py` from a checkout of the branch, with the stock Isaac Sim 5.1.0 environment. The hook is pure
  Python and does not depend on the PhysX stack. A wrapper around `main.py`, outside RoboDojo's code:
  - recorded Kit's settings once `AppLauncher` had started Kit, and again when Isaac Lab's `SimulationContext.reset`
    created the PhysX scene;
  - compared the process's threads before and after that reset (PhysX names its workers `PxWorkerNN`, but does not
    apply thread names on Linux);
  - replaced the policy-server client with a stub, and stopped the client at the stub's first call, at the end of the
    first reset. No policy server ran.

| Check | `det-physx-a2bf7a7` (RoboDojo `a2bf7a7e`) | `det-physx-f57e163` (RoboDojo `f57e1633`) |
|---|---|---|
| `bash -n` on the scripts; `py_compile` on `main.py`, `physx_threads.py`, `selfcheck.py`; patch hashes | pass | pass |
| `install-det-physx.sh --sibling`, then `--check` | ok: Isaac Sim maps the rebuilt `libomni.physx.plugin.so` and `libPhysXGpu_64.so`, and nothing from the source environment | ok, same |
| `pour_liquid_into_cup` (seed 1, layout 2, device `cpu`), two runs | identical at all 2,552 steps; success at control tick 171 in both | identical at all 2,552 steps; success at tick 171 in both; the same digest sequence as in [Measured result](#measured-result) |
| `fold_clothes` (seed 1, layout 8, device `cuda:0`), two runs | identical at all 3,642 steps; success at tick 280 in both | identical at all 3,642 steps; success at tick 280 in both; the same digest sequence as in [Measured result](#measured-result) |
| Sanity scan of the 4 replay runs | 4 pass | fold: 2 pass; pour: 2 warn, for a known message only (below) |
| Eval client, default | Kit's `/persistent/physics/numThreads` is 0 from Kit's start through the first reset (842 physics steps), with PhysX's own dispatcher selected (`/physics/physxDispatcher` true); the first `SimulationContext.reset` added no thread | the same 0 and dispatcher through the first reset (842 physics steps); threads not compared |
| Eval client, `ROBODOJO_PHYSX_NUM_THREADS=kit` (control), fresh Kit data directory | 8; the first reset ran (842 physics steps) | 8 through the first reset (842 physics steps); the first `SimulationContext.reset` added 8 threads |
| Eval client, `ROBODOJO_PHYSX_NUM_THREADS=kit`, Kit's `user.config.json` taken from a default run | not run | 0: Kit used the saved value; the first `SimulationContext.reset` added no thread |

Highest speeds in the replay runs: rigid bodies 0.35 m/s, fluid particles 2.0 m/s, garment particles 3.6 m/s, robot
links 1.1 m/s.

Known message: on `f57e1633`, `omni.physicsschema.plugin` logs 2 `[Error]` lines when the pour scene loads. The bottle
asset (`wuliangye`) has a nested rigid body without an xformstack reset. This is a load-time check of the asset, and
stock Isaac Sim logs the same lines on that version. We did not see it on `a2bf7a7e`.

Not verified:
- a build from scratch by `build-physx.sh` and `build-omni.sh` on these branches (the stack came from the earlier build,
  see above). On `native-gpu-1204` the `gpu1` stack was built from scratch; see
  [Verified on `native-gpu-1204`](#verified-on-native-gpu-1204);
- `--env` and `--restore`, conda environments, and the `Dockerfile` (only `--sibling` on a venv);
- the rebuilt stack together with `main.py`: the replay runs used the checker's launcher, and the eval-client runs used
  stock Isaac Sim;
- a full evaluation with a policy server;
- the busy-host `fill_egg_holder` case on these branches (measured on `f57e1633` only, see
  [Measured result](#measured-result));
- GPUs other than H200, and rendering.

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

## Native GPU (`cuda:0` for every task)

Branch `native-gpu-1204`. RoboDojo takes the simulation device from the environment config key `device` (`BaseEnv`,
default `cpu`). On `cuda:0`, stock Isaac Sim 5.1 with RoboDojo 12-04 breaks four kinds of scene. This branch fixes them in
PhysX, omni.physx and RoboDojo, so every task can run on `cuda:0`. The determinism fix stays on: `gpu1` contains `det2`.

### What `cuda:0` changes

On both devices `BaseEnv.setup_physics` calls `overwrite_gpu_setting(1)`, so PhysX dynamics run on the GPU either way.
`cuda:0` adds Fabric, the GPU broadphase and `/physics/suppressReadback`. omni.physx turns suppressed readback with GPU
dynamics into PhysX's direct GPU API (`PxSceneFlag::eENABLE_DIRECT_GPU_API`). Under it, in the 5.6.1 tag:

- the host copies of body transforms are not read back from the GPU;
- contact-report flags are removed from every rigid pair, so contact reports stay empty;
- omni.physx does not fetch particle data (fluid and particle cloth) back to USD;
- a pose write through the direct API marks disabled colliders as updated for the broadphase, which corrupts slot 0
  of the GPU broadphase;
- sleep data is not copied back to the host (`PxgSolverCore::gpuMemDMAbackSolverBodies`, and `PxgContext` skips the
  articulation copy and the post-solve tasks that feed the island manager), so nothing ever falls asleep on `cuda:0`.
  On `cpu` the same solver runs with readback, and articulations fall asleep at PhysX's default threshold: RoboDojo's
  articulated assets author `PhysxArticulationAPI` without a `sleepThreshold`.

### The fixes

| Change | In | What it does |
|---|---|---|
| `gpu1-01` | `libPhysXGpu_64.so` | `setRigidDynamicGlobalPose` marks a shape as updated only if it is a simulation or trigger shape, as `updateTransformCacheAndBoundArrayLaunch` already does. Without it, an arm can miss the table, and a late-spawned object can fall through it |
| `gpu1-02` | `libPhysXGpu_64.so` | `PxgSimulationCore::gpuMemDmaBack` copies the GPU transform cache to the host under the direct GPU API too (about 32 bytes per shape per step). The CPU fallback narrowphase reads that cache. It handles contact modification (the conveyor belt's surface velocity) and every mesh that could not be cooked for GPU collision (seen: the toaster, the egg holder, the conveyor, the grasp basket, organize_table's drawer and mouse mat) |
| `gpu1-03` | `libomni.physx.plugin.so` | `fetchParticles` still downloads particle positions under suppressed readback if `/physics/updateParticlesToUsd` is set (RoboDojo's `FluidObject` sets it), and writes them to USD. Only such scenes pay for one copy of the particles per step |
| RoboDojo `scene_manager` | `env/scene_manager/scene_manager.py` | creates fluid objects on CUDA. The guard that skipped them dates from the initial commit |
| RoboDojo `placement_monitor` (two commits) | `env/scene_manager/placement_monitor.py` | on CUDA, reads item–support and item–finger contacts from `RigidContactView`s. With empty contact reports, organize_table's `is_released_and_supported` could never be true on `cuda:0` (new in 12-04) |
| RoboDojo `articulation` | `env/scene_manager/objects/articulation.py` | sets `physxArticulation:sleepThreshold = 0` on every articulated object when it is constructed, so it never sleeps on either device. It changes nothing on `cuda:0` and aligns `cpu` with it ([Sleeping articulations](#sleeping-articulations)) |

Build the stack with `PHYSX_STACK=gpu1` ([Build](#build)) and install it like `det2`. Use it with 0 PhysX worker threads,
as `det2`. `gpu1` replaces `det2`; it is never installed on top of it.

### Results per task class

Measured on 2026-12-06 on NVIDIA H200 GPUs, sm_90 builds, one episode per task. Each task ran on `cuda:0` (`gpu1` + this
branch) and on `cpu` (stock Isaac Sim 5.1 and RoboDojo 12-04), with the same controls: a recorded episode where one
exists, otherwise a scripted hold. Every run got the sanity scan described in
[Verified on each branch](#verified-on-each-branch), and every run passed it on both devices. No articulation blew up.

| Class | Tasks | Stock `cuda:0` | `gpu1` + this branch on `cuda:0` |
|---|---|---|---|
| Articulation | fill_egg_holder, make_toast, make_toast_random, press_by_number, store_laptop_and_headphones, store_laptop_and_headphones_random, swap_blocks | starts (12-04 reads articulation properties through `_to_numpy`); the egg holder's lid, a CPU-fallback mesh, lags `cpu` by up to 0.77 rad while the gripper pushes it shut | lid within 1e-3 rad of `cpu` except a one-tick snap on `cpu` (largest gap 0.043 rad); in the scripted holds, articulated-object joints within 2.2e-3 rad of `cpu`. Without the `articulation` commit, make_toast's knob differs by 0.065 rad because it sleeps on `cpu` only; with it, by at most 3e-8 rad (below) |
| Conveyor | match_and_pick_from_conveyor, pick_from_conveyor_by_image | objects drop through the belt onto the frame and never move; the grasp basket falls to the floor | the belt carries every object 4.00 mm per control tick (0.1 m/s), as on `cpu`; largest gap to `cpu` 0.54 mm |
| Fluid | pour_by_language, pour_liquid_into_cup, pour_liquid_into_cup_random | no liquid (skipped). Removing only the guard leaves the particles where they fell in USD, and the reset fails its stability check | every particle present (6,072 in pour_liquid_into_cup, 3 × 1,921 in pour_by_language); pour_liquid_into_cup succeeds at control tick 171 on both devices; liquid centroids within 0.3 mm of `cpu` at the end |
| Placement contacts | organize_table | 0 of 100 ticks with a support contact | the same support contacts as `cpu`, tick for tick (100 of 100) |
| Rigid, cloth | push_T, fold_clothes | already worked | bit-identical to `det2` alone (1,942 and 3,642 steps): the three patches change nothing in these episodes |

**Determinism on `cuda:0`.** Two fresh processes with `gpu1`, same controls, full state hashed after every physics step
as in [What is nondeterministic](#what-is-nondeterministic-in-stock-isaac-sim-51--robodojo): bit-identical for
pour_liquid_into_cup (2,552 steps, particles included), fill_egg_holder (4,862), pick_from_conveyor_by_image (2,842),
organize_table (1,842) and make_toast (3,842).

**Reset in place, same layout.** A second reset in the same process on `cuda:0` works for pour_liquid_into_cup (succeeds
at tick 171 again), fill_egg_holder, make_toast, pick_from_conveyor_by_image (every object within 1 µm of the first
pass) and organize_table (its contacts still arrive). Objects that the robot handles end up mm to cm from where they were in the
first pass (the bottle 6.3 mm, a pushed box 12.6 mm, a handled egg 44.5 mm); the others repeat to within µm.

**`cpu` and `cuda:0` are never bit-identical.** The same controls diverge at the first step of the task reset, before
any action:

- the reset puts objects back slightly differently, so they start up to several mm apart (7.3 mm in make_toast), and
  grasping or pushing amplifies that. The likely reason: the saved poses are written through USD and the CPU API on
  `cpu`, and through the direct GPU API on `cuda:0`;
- link poses are read back through different paths (at most 6e-8 m apart);
- without the `articulation` commit, articulations also fall asleep on `cpu` only. This branch removes that cause.

Record and replay on one device.

### Sleeping articulations

On `cuda:0` an articulation never falls asleep ([What `cuda:0` changes](#what-cuda0-changes)). On stock `cpu` it does,
and a joint that settles slowly freezes part-way: make_toast's toaster knob stays at −0.0083 rad with velocity exactly 0
in 95 % of samples on `cpu`, while on `cuda:0` it keeps settling to −0.073 rad. The `articulation` commit gives both
devices the never-asleep behaviour. Measured with stock PhysX on `cpu` against `gpu1` on `cuda:0`, same controls:

- make_toast (seed 0, layout 0, a scripted 300-tick hold): the knob's largest gap between the devices drops from
  0.065 rad to 3e-8 rad over the 300 ticks, and both robots are bit-identical for all 300 ticks. The breads still start
  up to 7.3 mm apart (the reset, above);
- swap_blocks: the spring button's largest gap drops from 8.1e-3 to 7e-6;
- fill_egg_holder: no help where the robot drives the joint. The gripper pushes the lid shut, so the lid follows the
  contact, and the contact starts from eggs that the reset left mm apart. The lid's one-tick transient reaches
  0.165 rad (0.043 rad without the commit); the end state is the same.

On `cuda:0` it changes nothing: make_toast on `gpu1` with and without the commit is bit-identical at every one of
3,842 recorded physics steps.

**It changes the stock `cpu` lane.** On `cpu`, articulated objects that used to freeze while settling now settle
fully, as on `cuda:0`. Episodes with articulated objects (the seven articulation tasks above) that were recorded on
`cpu` before this commit will not replay bit-identically after it. Leave the commit out if the `cpu` lane must stay as
it was.

Not verified for native GPU:
- more than one episode per task (an illegal-address crash reported for make_toast_random did not occur in our run);
- a reset in place to a different layout, and assets spawned while the simulation runs;
- that organize_table's contact views are released: they are not, so a process that resets very many times keeps
  adding views;
- `reset_drive_targets` writes USD drive targets, which the direct GPU API ignores; this did not show in the resets
  above, but a layout change that changes an articulation's drives could carry targets over;
- which of `gpu1-01` and `gpu1-02` changes organize_table and the egg-holder lid (no build with one of them alone);
- the `articulation` commit on `cpu` for press_by_number, make_toast_random and the two store_laptop_and_headphones
  tasks (measured only for make_toast, swap_blocks and fill_egg_holder);
- rendering of liquid on `cuda:0`, GPUs other than H200, RoboDojo `f57e1633`, `src/eval_client/main.py` with `gpu1`,
  and a full evaluation with a policy server.

### Verified on `native-gpu-1204`

Checked on 2026-12-06 on the branch's own files.

- **Build from scratch.** `build-physx.sh`, `build-omni.sh` and `make-stack.sh` with `PHYSX_STACK=gpu1`, in a fresh
  checkout of the tag (gcc 11.4, CUDA 12.8, `CUDA_ARCHS=90`, cmake 3.31), reproduced the stack that the runs above used.
  The patches here differ from the ones that stack was built from in comment wording only.
  - 1,133 of the 1,136 files are byte-identical, `libomni.physx.plugin.so` (`7971db9d…`) included.
  - The other three are the libraries that nvcc builds: `libPhysXGpu_64.so` and the omni.physx.tensors and
    omni.physx.fabric plugins. nvcc embeds the names of its temporary files, `tmpxft_<process id>_…`, so they change with
    every build. The tensors and fabric plugins are identical once those names are masked.
  - `libPhysXGpu_64.so` also records each CUDA source file's modification time and size in its line tables. A second
    build, with the source files' times set to those of the original build tree, gave a library identical to the tested
    one (`4f3fbbe1…`) once the `tmpxft` names are masked.
  - The libraries also embed the absolute source path. A build elsewhere will not reproduce these sha256 values; compare
    behaviour, not hashes.
- **Replay.** push_T (seed 2, layout 5) and pour_liquid_into_cup (seed 1, layout 2) on `cuda:0` with 0 PhysX worker
  threads, the tested `gpu1` stack and this branch's RoboDojo files gave the same state hash at every physics step as the
  runs above (1,942 and 2,552 steps); success at control ticks 110 and 171; sanity scan passed.
- **Replay with the `articulation` commit.** On `cuda:0` with 0 PhysX worker threads and the tested `gpu1` stack, push_T
  (1,942 steps) and make_toast (seed 0, layout 0, the scripted 300-tick hold; 3,842 steps) gave the same state hash at
  every physics step as before the commit. On `cpu` with stock PhysX, make_toast gave the same state hash at every step
  as the measurement in [Sleeping articulations](#sleeping-articulations). The sanity scan passed on all of them.

## Build

Tested toolchain: Linux x86_64, gcc 11.4, CUDA 12.8 (nvcc 12.8.61), cmake 3.31, git and git-lfs. The build needs about
20 GB of disk (source, build, packman cache) and network access to NVIDIA's packman servers and Kit extension registry.
It took a few minutes per step on 48–64 cores.

```bash
export WORK_DIR=$HOME/physx-det          # packman cache, logs, PhysX checkout (default: ./physx-det-work)
export CUDA_HOME=/usr/local/cuda-12.8
export CUDA_ARCHS=90                     # SASS for these SMs, PTX for the last one, e.g. 80,86,89,90
S=third_party/physx-det/scripts

$S/build-physx.sh                        # clone the tag, apply the stack's patches, build the PhysX SDK (checked)
$S/build-omni.sh                         # build the omni.physx extensions against it
$S/make-stack.sh $WORK_DIR/stack         # assemble the 31 extensions, SHA256SUMS, SOURCE.txt
```

Options:
- `build-physx.sh --prepare-only` applies the patches and writes the preset without building.
- `PHYSX_SRC=<checkout>` uses an existing PhysX checkout; it must be at the tag commit.
- `PHYSX_STACK` selects the stack (default `det2`); set it to the same value for all three scripts. `det2` applies the
  determinism patch. `gpu1` (branch `native-gpu-1204`) applies it and the three `gpu1-*` patches, in that order; use it to
  run every task on `cuda:0` ([Native GPU](#native-gpu-cuda0-for-every-task)). `none` builds the unpatched tag, as a
  control; `PHYSX_DET_PATCH=0` still selects it.
- A checkout must carry exactly the selected stack's patches. Use a fresh checkout of the tag per stack: the scripts
  stop if the checkout carries another stack's patches.
- `make-stack.sh` with `ISAACSIM_PREFIX=<env>` checks the stack against your Isaac Sim install.
- After a patch change that touches only the GPU sources, re-run `build-physx.sh` and `make-stack.sh`. `make-stack.sh`
  takes `libPhysXGpu_64.so` from the SDK build, so `build-omni.sh` need not run again.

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

Both RoboDojo versions pin the same Isaac Lab (`afca7b09`). Its `AppLauncher` removes the `kit_args` from `sys.argv`
again once Kit is up. The client's in-process restart (`os.execv` with `sys.argv`) therefore starts `main.py` with the
original command line, and the hook runs again. The hook covers RoboDojo's eval client only. A program that starts Isaac
Sim some other way must pass `--/persistent/physics/numThreads=0` itself.

| `ROBODOJO_PHYSX_NUM_THREADS` | Effect |
|---|---|
| unset or empty | `0` (deterministic) |
| `0`, `2`, `3`, … | that number of worker threads |
| `kit` | adds nothing; Kit's own setting applies: 8 by default, or a value an earlier run saved (see below) |
| `1`, negative, or not a number | refused: the client exits before starting Kit |

An explicit `--/persistent/physics/numThreads=N` in `--kit_args` takes precedence; 1 is refused there too.

Kit saves `/persistent/` settings in `user.config.json` in its data directory (`data/Kit/Isaac-Sim/5.1/` under Kit's
portable root, if one is set). It saves a value given on the command line too, so after a run of the eval client
that file holds `numThreads` 0. A later Isaac Sim start that reads the same file and does not pass the argument also
gets 0. We checked this for the eval client with `ROBODOJO_PHYSX_NUM_THREADS=kit`; see
[Verified on each branch](#verified-on-each-branch). To get 8 worker threads again, set `ROBODOJO_PHYSX_NUM_THREADS=8`
(Kit then saves 8), or remove `numThreads` from that file.

## Files

| File | What |
|---|---|
| `patches/r0065-deterministic-particles-v2.patch` | the determinism patch, against tag `107.3-omni-and-physx-5.6.1`; six files under `physx/source/gpucommon` and `physx/source/gpusimulationcontroller` |
| `patches/gpu1-01-broadphase-direct-api-pose.patch` | stack `gpu1`, GPU library: `setRigidDynamicGlobalPose` flags only broadphase shapes as updated |
| `patches/gpu1-02-direct-api-host-transform-cache.patch` | stack `gpu1`, GPU library: copy the GPU transform cache to the host under the direct GPU API too |
| `patches/gpu1-03-omni-particles-under-suppressed-readback.patch` | stack `gpu1`, `libomni.physx.plugin.so`: fetch particle sets to USD under suppressed readback |
| `patches/build-sm90-only.patch` | build only: SASS and PTX for sm_90 in the reduced architecture list |
| `patches/SHA256SUMS` | the scripts refuse patches that do not match it |
| `scripts/stacks.sh` | the stacks (`det2`, `gpu1`, `none`) and their patches; sourced by the build scripts |
| `scripts/build-physx.sh` | PhysX SDK: clone, patch, preset, `checked` build |
| `scripts/build-omni.sh` | omni.physx extensions against that SDK (`--devphysx`) |
| `scripts/make-stack.sh` | the 31-extension replacement set, with version rewrite and hashes; the GPU library comes from the SDK build |
| `scripts/install-det-physx.sh` | install in place or as a sibling, restore, check |
| `scripts/selfcheck.py` | what `--check` runs inside Isaac Sim |

Patch hashes (sha256):

```
2413f91a510a0162a8d2a6b6d18ee4dbb817bc002ecb46c5f82f8cb6e8e625e4  r0065-deterministic-particles-v2.patch
0b690f7719f4c9b01f92bd745c241e5ba1ce7142dbbf88c85a6b5d7669e892f0  gpu1-01-broadphase-direct-api-pose.patch
09600de7b8dec0344be3bb8b5fde03f51e0d1aec60b9401be2dc88ea7be196e9  gpu1-02-direct-api-host-transform-cache.patch
1ca9da0445cfb29bfa8b96b84128235bcff19dd4f16b428758563b0855964b37  gpu1-03-omni-particles-under-suppressed-readback.patch
2bfa763dedda8a808cf4c82181f06efab2581c9ef8e7e263f0e654162cc8ad7a  build-sm90-only.patch
```

The patch files must stay byte-exact. Keep whitespace fixers (such as the `trailing-whitespace` pre-commit hook) away
from `patches/`.
