"""Request-driven PhysX scenes for independently timed rigid RoboDojo layouts."""

import threading

from pxr import PhysicsSchemaTools, PhysxSchema, Usd, UsdPhysics


class LayoutSessions:
    """Own local physics clocks on the Kit thread. Shared startup ends at open()."""

    def __init__(self, stage, roots, dt, simulation, monitor=None):
        from omni.physx import get_physx_simulation_interface

        (original,) = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)]
        self.stage = stage
        self.roots = tuple(roots)
        self.dt = dt
        self.monitor = monitor
        self.tensor_views = None
        self.callback = None
        self.robots = {}
        self.simulation = simulation
        self.time_origin = None
        self.thread = threading.get_ident()
        self.interface = get_physx_simulation_interface()
        self.paths = [original.GetPath()]
        for root in self.roots[1:]:
            scene = UsdPhysics.Scene.Define(stage, root + "/LayoutPhysics").GetPrim()
            PhysxSchema.PhysxSceneAPI.Apply(scene)
            for attr in original.GetAuthoredAttributes():
                value = attr.Get()
                if value is not None and attr.GetName().startswith(("physics:", "physxScene:")):
                    scene.CreateAttribute(attr.GetName(), attr.GetTypeName()).Set(value)
            self.paths.append(scene.GetPath())
        self.handles = [PhysicsSchemaTools.sdfPathToInt(str(path)) for path in self.paths]
        self.ticks = [0] * len(roots)
        self.serving = False
        self.failed = False
        self.bind()
        from isaacsim.core.simulation_manager import IsaacEvents, SimulationManager

        self.callback = SimulationManager.register_callback(
            self._connect_views, IsaacEvents.SIMULATION_VIEW_CREATED, order=-100
        )

    def _connect_views(self, event):
        from isaacsim.core.simulation_manager import SimulationManager
        from env.environment.layout_tensor_views import LayoutTensorViews

        root_view = SimulationManager.get_physics_sim_view()
        self.tensor_views = LayoutTensorViews(self.stage, root_view, self.roots, self.paths)
        # Isaac Sim 5.1 stores the task's active tensor view here. All robot and
        # scene asset initialization in this Kit instance uses the same manager.
        SimulationManager._physics_sim_view = self.tensor_views

    def close(self):
        from isaacsim.core.simulation_manager import SimulationManager

        if self.callback is not None:
            SimulationManager.deregister_callback(self.callback)
            self.callback = None
        if self.tensor_views is not None and SimulationManager.get_physics_sim_view() is self.tensor_views:
            SimulationManager._physics_sim_view = self.tensor_views.base
        self.robots.clear()
        self.serving = False

    def bind(self):
        """Assign actors, robot links and static collision before solver initialization."""
        if self.serving:
            raise RuntimeError("cannot change scene ownership after opening sessions")
        for root, path in zip(self.roots, self.paths):
            for prim in Usd.PrimRange(self.stage.GetPrimAtPath(root)):
                for api in (UsdPhysics.RigidBodyAPI, UsdPhysics.CollisionAPI):
                    if prim.HasAPI(api):
                        rel = api(prim).GetSimulationOwnerRel()
                        if rel.GetTargets() != [path]:
                            rel.SetTargets([path])

    def open(self):
        if self.serving:
            raise RuntimeError("sessions are already open")
        if threading.get_ident() != self.thread:
            raise RuntimeError("open layout sessions on the owning Kit thread")
        self.time_origin = float(self.simulation.current_time)
        if self.tensor_views is None:
            raise RuntimeError("scene-local CUDA tensor views were not initialized")
        for i, root in enumerate(self.roots):
            for prim in self.stage.GetPrimAtPath(root).GetChildren():
                if not prim.GetName().startswith("robot"):
                    continue
                path = str(prim.GetPath())
                roots = [p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
                if len(roots) != 1:
                    raise RuntimeError(f"expected one articulation root under {path}")
                view = self.tensor_views.views[i].create_articulation_view(str(roots[0].GetPath()))
                if view.count != 1:
                    raise RuntimeError(f"missing GPU articulation under {path}")
                self.robots[i, prim.GetName()] = view
        self.tensor_views.serving = True
        self.serving = True

    def _check(self, slot):
        if threading.get_ident() != self.thread:
            raise RuntimeError("submit layout requests on the owning Kit thread")
        if not self.serving or self.failed:
            raise RuntimeError("layout sessions are unavailable")
        if type(slot) is not int or not 0 <= slot < len(self.roots):
            raise ValueError("invalid layout slot")

    def advance(self, slot, steps):
        self._check(slot)
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer")
        try:
            for _ in range(steps):
                if self.monitor is not None:
                    self.monitor.capture_pre_step((slot,))
                self.interface.simulate_scene(
                    self.handles[slot], self.dt, self.time_origin + self.ticks[slot] * self.dt
                )
                self.interface.fetch_results_scene(self.handles[slot])
                if self.monitor is not None:
                    self.monitor.finish_layout_step(slot)
                self.ticks[slot] += 1
                self.tensor_views.dirty_kinematics.add(slot)
        except Exception:
            self.failed = True
            raise
        return self.ticks[slot]

    def control_step(self, slot, robot_manager, meta_control):
        """Apply one native RoboDojo control to the X5s in a single layout, in physics-step units."""
        from isaaclab.actuators import ImplicitActuator
        from env.robot_manager.control_manager import MetaControl
        import torch

        self._check(slot)
        if not isinstance(meta_control, MetaControl):
            raise TypeError("expected one RoboDojo MetaControl")
        robots = {}
        for (i, name), view in self.robots.items():
            if i != slot:
                continue
            asset = robot_manager.scene[name]
            if any(type(a) is not ImplicitActuator for a in asset.actuators.values()):
                raise NotImplementedError("an explicit actuator needs its own layout-local state")
            if asset.instantaneous_wrench_composer.active or asset.permanent_wrench_composer.active:
                raise NotImplementedError("external wrenches require a scoped force command")
            robots[name] = asset, view
        if not robots:
            raise RuntimeError("no robot articulations are attached to the layout")
        commands = [None] * len(self.roots)
        commands[slot] = meta_control
        try:
            robot_manager.control_robot(commands)
            for asset, view in robots.values():
                # IsaacLab's ImplicitActuator returns these commands unmodified.
                # Keep RoboDojo's gripper conversion and mimic targets, then write the one selected row.
                rows = slice(slot, slot + 1)
                positions = asset.data.joint_pos_target[rows].contiguous()
                indices = torch.zeros(1, device=positions.device, dtype=torch.int32)
                view.set_dof_actuation_forces(asset.data.joint_effort_target[rows].contiguous(), indices)
                view.set_dof_position_targets(positions, indices)
                view.set_dof_velocity_targets(asset.data.joint_vel_target[rows].contiguous(), indices)
            return self.advance(slot, 1)
        except Exception:
            self.failed = True
            raise

    def joint_action(self, slot, robot, joint, target_rad, steps):
        """Set one X5 revolute drive, then advance only its owning slot."""
        self._check(slot)
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer")
        import math
        import torch

        view = self.robots[slot, robot]
        names = list(view.shared_metatype.dof_names)
        if joint not in names or not math.isfinite(target_rad):
            raise ValueError("unknown joint or nonfinite target")
        j = names.index(joint)
        lower, upper = view.get_dof_limits()[0, j].tolist()
        if lower <= upper and not lower <= target_rad <= upper:
            raise ValueError("joint target outside the articulation limits")
        try:
            targets = view.get_dof_position_targets().clone()
            targets[0, j] = target_rad
            view.set_dof_position_targets(targets, torch.zeros(1, device=targets.device, dtype=torch.int32))
            return self.advance(slot, steps)
        except Exception:
            self.failed = True
            raise
