"""Place the prepared environment roots before assets or physics handles are initialized."""
from math import isfinite


def place_layout_roots(scene, origins):
    from pxr import Gf

    points = [list(row) for row in origins]
    if len(points) != len(scene.env_prim_paths) or any(
        len(p) != 3 or any(type(v) not in (int, float) or not isfinite(v) for v in p) for p in points
    ):
        raise ValueError("layout_origins_m must give one finite XYZ position per environment")
    # IsaacLab has already created the environment Xforms for heterogeneous cloning.
    # Its second clone call uses this cloner instance's cached positions and orientations.
    cloner = scene.cloner
    cloner.get_clone_transforms(len(points))
    cloner._positions = points
    for path, xyz in zip(scene.env_prim_paths, points, strict=True):
        prim = scene.stage.GetPrimAtPath(path)
        if prim.IsValid():
            attribute = prim.GetAttribute("xformOp:translate")
            if attribute.IsValid():
                attribute.Set(Gf.Vec3d(*xyz))
    if scene._default_env_origins is not None:
        actual = scene._default_env_origins
        actual.copy_(actual.new_tensor(points))
