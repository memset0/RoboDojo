"""Start Isaac Sim from a Python environment, step a small GPU-dynamics scene, and check which PhysX libraries the
process maps.

    PREFIX/bin/python selfcheck.py PREFIX [--json OUT] [--expect-plugin SHA256] [--expect-gpu SHA256]

The expected sha256 values default to PREFIX/.physx-det/manifest.json (written by install-det-physx.sh). The check
passes when
  - libomni.physx.plugin.so and libPhysXGpu_64.so are each mapped once, from inside PREFIX, with the expected sha256;
  - no other library whose name contains "physx" is mapped from outside PREFIX;
  - for a --sibling install, no file is mapped and no Python module is loaded from the source environment;
  - Kit starts and the GPU-dynamics scene steps without an error.
Kit runs with a temporary --portable-root, so the check writes nothing into PREFIX. It needs one visible GPU and an
accepted Isaac Sim EULA (OMNI_KIT_ACCEPT_EULA=YES), as any headless Isaac Sim run does. Exit code 0 = pass.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time

ap = argparse.ArgumentParser()
ap.add_argument("prefix")
ap.add_argument("--json", help="write the full result here")
ap.add_argument("--expect-plugin", help="sha256 of libomni.physx.plugin.so (default: from the manifest)")
ap.add_argument("--expect-gpu", help="sha256 of libPhysXGpu_64.so (default: from the manifest)")
ap.add_argument("--source-prefix", help="environment nothing may be loaded from (default: from the manifest)")
opts = ap.parse_args()
sys.argv = sys.argv[:1]  # SimulationApp passes unknown command-line arguments on to Kit

root = os.path.realpath(opts.prefix)
manifest_path = os.path.join(root, ".physx-det", "manifest.json")
manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {}
expect = {
    "libomni.physx.plugin.so": opts.expect_plugin or manifest.get("plugin_sha256"),
    "libPhysXGpu_64.so": opts.expect_gpu or manifest.get("gpu_library_sha256"),
}
source_prefix = opts.source_prefix or manifest.get("source_prefix")
source_prefix = os.path.realpath(source_prefix) if source_prefix else None
portable_root = tempfile.mkdtemp(prefix="physx-det-selfcheck-")
t0 = time.time()
result = {"prefix": root, "python": sys.executable, "sys_prefix": sys.prefix, "host": os.uname().nodename,
          "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "expected_sha256": expect, "ok": False}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def mapped_files():
    files = set()
    with open("/proc/self/maps") as f:
        for line in f:
            parts = line.split(None, 5)
            if len(parts) == 6 and parts[5].startswith("/"):
                files.add(parts[5].strip())
    return files


def inside(path, base):
    return os.path.realpath(path).startswith(base.rstrip("/") + "/")


try:
    from isaacsim import SimulationApp

    sys.argv += ["--portable-root", portable_root]
    app = SimulationApp({"headless": True})
    import carb.settings
    import omni.physx
    import omni.usd
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    scene = UsdPhysics.Scene.Define(stage, "/physicsScene")
    api = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    api.CreateEnableGPUDynamicsAttr(True)
    api.CreateBroadphaseTypeAttr("GPU")
    cube = UsdGeom.Cube.Define(stage, "/cube")
    cube.AddTranslateOp().Set(Gf.Vec3d(0, 0, 1))
    UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    physx = omni.physx.get_physx_interface()
    physx.start_simulation()
    for i in range(10):
        physx.update_simulation(1.0 / 60.0, i / 60.0)
    result["steps"] = 10
    result["physics_num_threads"] = carb.settings.get_settings().get("/persistent/physics/numThreads")
except Exception:  # report, never hide; the library check below still runs
    import traceback

    result["error"] = traceback.format_exc()

try:
    files = mapped_files()
    libs = {}
    for path in sorted(files):
        name = os.path.basename(path)
        if ".so" in name and ("physx" in name.lower() or "omni.physics" in name):
            libs[path] = {"name": name, "sha256": sha256(path), "inside_prefix": inside(path, root)}
    result["mapped_physx_libraries"] = libs
    checks = {}
    for name, want in expect.items():
        hits = [(p, i) for p, i in libs.items() if i["name"] == name]
        if not want:
            checks[name] = "no expected sha256 (no manifest; pass --expect-plugin / --expect-gpu)"
        elif len(hits) != 1:
            checks[name] = f"mapped {len(hits)} times"
        elif not hits[0][1]["inside_prefix"] or hits[0][1]["sha256"] != want:
            checks[name] = f"mismatch: {hits[0][0]} sha256 {hits[0][1]['sha256']}"
        else:
            checks[name] = "ok"
    result["checks"] = checks
    result["physx_libraries_outside_prefix"] = [p for p, i in libs.items() if not i["inside_prefix"]]
    if source_prefix:
        result["mapped_from_source_prefix"] = sorted(p for p in files if inside(p, source_prefix))
        result["modules_from_source_prefix"] = sorted(
            n for n, m in list(sys.modules.items()) if inside(str(getattr(m, "__file__", "") or "/"), source_prefix)
        )
    result["ok"] = (
        all(v == "ok" for v in checks.values())
        and not result["physx_libraries_outside_prefix"]
        and not result.get("mapped_from_source_prefix")
        and not result.get("modules_from_source_prefix")
        and "error" not in result
    )
except Exception:
    import traceback

    result["check_error"] = traceback.format_exc()

result["wall_s"] = round(time.time() - t0, 1)
shutil.rmtree(portable_root, ignore_errors=True)
if opts.json:
    with open(opts.json, "w") as f:
        json.dump(result, f, indent=2)
keys = ("ok", "checks", "physx_libraries_outside_prefix", "mapped_from_source_prefix", "modules_from_source_prefix",
        "steps", "physics_num_threads", "error", "check_error", "wall_s")
print(json.dumps({k: result[k] for k in keys if k in result}, indent=1))
sys.stdout.flush()
os._exit(0 if result["ok"] else 1)  # skip Kit shutdown
