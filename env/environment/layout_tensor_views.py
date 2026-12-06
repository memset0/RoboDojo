"""Tensor views for layout-isolated PhysX scenes in a shared Kit stage."""

from fnmatch import fnmatchcase
from inspect import signature

import torch


class ArticulationBatch:
    """The IsaacLab robot batch, with one equal-topology articulation per PxScene."""

    def __init__(self, views):
        self.views = tuple(views)
        if any(v.count != 1 for v in self.views):
            raise ValueError("expected one articulation per robot per layout")
        types = [v.shared_metatype for v in self.views]
        for field in ("dof_names", "link_names"):
            if any(getattr(t, field) != getattr(types[0], field) for t in types[1:]):
                raise ValueError("incompatible articulation topology")
        self.count = len(views)
        # IsaacLab uses this attribute for a null check at asset initialization.
        self._backend = self

    @property
    def shared_metatype(self):
        return self.views[0].shared_metatype

    def get_metatype(self, index):
        return self.views[index].get_metatype(0)

    def check(self):
        return all(v.check() for v in self.views)

    def __getattr__(self, name):
        if name in ("prim_paths", "link_paths", "dof_paths"):
            return [row for view in self.views for row in getattr(view, name)]
        if name.startswith("max_") or name in ("is_homogeneous", "jacobian_shape", "mass_matrix_shape",
                                               "generalized_mass_matrix_shape"):
            return getattr(self.views[0], name)
        if name.startswith("get_"):
            def read(*args, **kwargs):
                rows = [getattr(view, name)(*args, **kwargs) for view in self.views]
                return torch.cat(rows, dim=0)
            return read
        if not name.startswith(("set_", "apply_")):
            raise AttributeError(name)
        api = signature(getattr(self.views[0], name))

        def write(*args, **kwargs):
            bound = api.bind(*args, **kwargs)
            bound.apply_defaults()
            ids = bound.arguments["indices"].reshape(-1)
            selected = ids.tolist()
            if any(i < 0 or i >= self.count for i in selected) or len(set(selected)) != len(selected):
                raise IndexError("invalid or repeated layout row")
            for key, value in bound.arguments.items():
                if key != "indices" and torch.is_tensor(value) and value.shape[0] != self.count:
                    raise ValueError(f"{name} expects a full row per articulation for {key}")
            local = ids.new_zeros(1)
            for i in selected:
                row = {}
                for key, value in bound.arguments.items():
                    if key == "indices":
                        row[key] = local
                    elif torch.is_tensor(value):
                        row[key] = value[i:i + 1]
                    else:
                        row[key] = value
                getattr(self.views[i], name)(**row)
        return write


class LayoutTensorViews:
    """Route IsaacLab's world-space robot wildcard and exact actor paths by environment root."""

    def __init__(self, stage, stage_view, roots, paths):
        import omni.physics.tensors as tensors
        from pxr import UsdUtils

        self.base = stage_view
        self.roots = tuple(roots)
        stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        self.views = []
        for path in paths:
            view = tensors.create_simulation_view("torch", stage_id, scene_path=str(path))
            if view.device_ordinal < 0:
                raise RuntimeError("a layout scene has no Direct GPU tensor backend")
            view.set_subspace_roots("/")
            self.views.append(view)
        self.serving = False
        self.dirty_kinematics = set()

    def _parts(self, pattern):
        expressions = [pattern] if isinstance(pattern, str) else list(pattern)
        parts = {}
        for expr in expressions:
            for i, root in enumerate(self.roots):
                tokens = expr.strip("/").split("/")
                root_tokens = root.strip("/").split("/")
                n = len(root_tokens)
                if len(tokens) <= n or not all(fnmatchcase(x, y) for x, y in zip(root_tokens, tokens)):
                    continue
                parts.setdefault(i, []).append(root + "/" + "/".join(tokens[n:]))
        if not parts:
            raise ValueError(f"no layout owns {pattern!r}")
        return parts

    def create_articulation_view(self, pattern):
        parts = self._parts(pattern)
        views = [self.views[i].create_articulation_view(patterns) for i, patterns in sorted(parts.items())]
        if len(views) == 1:
            return views[0]
        return ArticulationBatch(views)

    def create_rigid_body_view(self, pattern):
        parts = self._parts(pattern)
        if len(parts) != 1:
            raise ValueError("a rigid body view must belong to one layout")
        (i, paths), = parts.items()
        return self.views[i].create_rigid_body_view(paths)

    def create_rigid_contact_view(self, pattern, filter_patterns=(), max_contact_data_count=0):
        parts = self._parts(pattern)
        if len(parts) != 1:
            raise ValueError("a contact view must belong to one layout")
        i, = parts
        return self.views[i].create_rigid_contact_view(pattern, filter_patterns, max_contact_data_count)

    def update_articulations_kinematic(self):
        indices = sorted(self.dirty_kinematics) if self.serving else range(len(self.views))
        for i in indices:
            self.views[i].update_articulations_kinematic()
        self.dirty_kinematics.clear()

    def invalidate(self):
        for view in self.views:
            view.invalidate()
        self.base.invalidate()

    def __getattr__(self, name):
        if name.startswith("create_") or name == "step":
            raise AttributeError(f"unsupported scene-local operation {name}")
        return getattr(self.base, name)

