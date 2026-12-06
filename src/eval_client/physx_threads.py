"""Number of PhysX CPU worker threads for the eval client.

PhysX runs its CPU-side work (all of the CPU pipeline, and the CPU part of every step on the GPU pipeline) on a pool of
worker threads, 8 by default (Kit setting ``/persistent/physics/numThreads``). Under CPU load, the order in which those
threads run can change the result of a step: on a busy host ``fill_egg_holder`` can reset into a different settled
state than on an idle one. With 0 worker threads PhysX runs each CPU task on the thread that submits it (Isaac Lab
selects PhysX's own CPU dispatcher), so the result no longer depends on scheduling. In our measurements on an idle
host the states were bit-identical to those with the default 8 threads, and no slowdown was measurable. Never use 1:
under CPU load the task reset can hang.

``ROBODOJO_PHYSX_NUM_THREADS`` overrides the default 0: a non-negative integer other than 1, or ``kit`` to keep Kit's
own setting. An explicit ``--/persistent/physics/numThreads=N`` in ``--kit_args`` takes precedence over both.
See ``third_party/physx-det/README.md``.
"""

from __future__ import annotations

import os

ENV_VAR = "ROBODOJO_PHYSX_NUM_THREADS"
SETTING = "/persistent/physics/numThreads"
DEFAULT_NUM_THREADS = 0


def _checked(value: str, source: str) -> int:
    try:
        n = int(value)
    except ValueError:
        n = -1
    if n < 0:
        raise SystemExit(f"[physx] {source}: expected a non-negative integer (0 = deterministic), or 'kit'")
    if n == 1:
        raise SystemExit(f"[physx] {source}: 1 PhysX worker thread can hang the task reset under load; use 0 or >= 2")
    return n


def add_physx_thread_kit_args(args) -> None:
    """Append ``--/persistent/physics/numThreads=N`` to an ``AppLauncher`` argparse namespace.

    Must run before ``AppLauncher(args)``: PhysX reads the setting when it creates its first scene.
    """
    current = getattr(args, "kit_args", None) or ""
    explicit = [a for a in current.split() if a.startswith(f"--{SETTING}=")]
    if explicit:
        for arg in explicit:
            _checked(arg.split("=", 1)[1], arg)
        print(f"[physx] PhysX CPU worker threads from --kit_args: {explicit[-1]}")
        return
    raw = os.environ.get(ENV_VAR, "").strip()
    if raw.lower() == "kit":
        print(f"[physx] {ENV_VAR}=kit: PhysX CPU worker threads left to Kit's setting")
        return
    n = _checked(raw, f"{ENV_VAR}={raw}") if raw else DEFAULT_NUM_THREADS
    args.kit_args = f"{current} --{SETTING}={n}".strip()
    print(f"[physx] PhysX CPU worker threads: {n} (override with {ENV_VAR})")
