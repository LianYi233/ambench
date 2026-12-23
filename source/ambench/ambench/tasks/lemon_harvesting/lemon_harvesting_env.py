# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

import copy
import logging
import math
import os
from collections.abc import Sequence
from itertools import product

import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import RigidObject
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.sim.utils import bind_physics_material
from pxr import PhysxSchema, Usd, UsdPhysics, UsdShade

from ambench.evaluation.lemon_delivery import update_lemon_delivery, update_pickup_evidence
from ambench.evaluation.object_geometry import rigid_body_geometry_bounds
from ambench.evaluation.stable_grasp import update_stable_grasp
from ambench.lemon_contact_model import resolve_lemon_contact_model
from ambench.tasks.base.base_env import BaseEnv

from .lemon_harvesting_env_cfg import LemonHarvestingEnvDefaultCfg


class LemonHarvesting(BaseEnv):
    """Lemon harvesting environment."""

    cfg: LemonHarvestingEnvDefaultCfg

    def __init__(self, cfg: LemonHarvestingEnvDefaultCfg, render_mode: str | None = None, **kwargs):
        """Initialize task-local buffers derived from config values."""
        if cfg.lemon_success_mode not in {"legacy", "released_in_bin"}:
            raise ValueError(f"Unknown lemon_success_mode: {cfg.lemon_success_mode!r}")
        if not math.isfinite(cfg.delivery_confirm_s) or cfg.delivery_confirm_s <= 0.0:
            raise ValueError("delivery_confirm_s must be positive and finite.")
        for name in ("release_force_threshold_n", "delivery_wall_margin_m", "delivery_geometry_tolerance_m"):
            value = getattr(cfg, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be non-negative and finite.")
        contact_model = resolve_lemon_contact_model(os.environ)
        cfg.lemon_contact_model = contact_model.mode
        cfg.lemon_contact_stiffness = contact_model.stiffness
        cfg.lemon_contact_damping = contact_model.damping
        self._enable_gripper_contacts = os.environ.get("AMBENCH_GRIPPER_CONTACTS", "0") == "1"
        if cfg.lemon_success_mode == "released_in_bin" and not self._enable_gripper_contacts:
            raise ValueError("released_in_bin success requires measured contacts: set AMBENCH_GRIPPER_CONTACTS=1.")
        if self._enable_gripper_contacts:
            if cfg.robot_profile.robot.robot_id != "fa_hexa":
                raise ValueError("AMBENCH_GRIPPER_CONTACTS currently supports the FA-Hexa lemon task only.")
            # Do not change the shared robot profile or any actuator settings.
            cfg.robot_profile = copy.deepcopy(cfg.robot_profile)
            cfg.robot_profile.robot.asset.spawn.activate_contact_sensors = True
        super().__init__(cfg, render_mode, **kwargs)

        # Per-env wall-local lime attachment offsets; the reset event overwrites active rows.
        n_limes = int(self.cfg.max_limes_in_scene)
        self._lime_wall_local_pos = torch.zeros(self.num_envs, n_limes, 3, device=self.device, dtype=torch.float32)

        # Cache container goal-region bounds.
        container_size_x, container_size_y, container_size_z = self.cfg.container_size
        self._container_goal_region_min_offset = torch.tensor(
            (-0.5 * container_size_x, -0.5 * container_size_y, 0.0),
            device=self.device,
            dtype=torch.float32,
        )
        self._container_goal_region_max_offset = torch.tensor(
            (0.5 * container_size_x, 0.5 * container_size_y, container_size_z),
            device=self.device,
            dtype=torch.float32,
        )
        self._lemon_grasp_anchor_active = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._lemon_grasped_and_detached = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._lemon_anchor_pos_w = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float32)
        self._gripper_anchor_pos_w = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float32)
        self._lemon_pickup_verified = torch.zeros_like(self._lemon_grasped_and_detached)
        self._lemon_delivery_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        # N observed samples span (N - 1) intervals, including the first valid sample.
        self._delivery_required_steps = math.ceil(self.cfg.delivery_confirm_s / self.dt) + 1
        if self.cfg.lemon_success_mode == "released_in_bin":
            self._configure_delivery_geometry()

        # Keep the original AM-Bench protocol unless strict evaluation is requested.
        self._strict_success = os.environ.get("AMBENCH_STRICT_SUCCESS", "0") == "1"
        min_grasp_time_s = float(os.environ.get("AMBENCH_STABLE_GRASP_S", "0.3")) if self._strict_success else 0.3
        if not math.isfinite(min_grasp_time_s) or min_grasp_time_s <= 0:
            raise ValueError("AMBENCH_STABLE_GRASP_S must be a positive, finite duration in seconds.")
        self._stable_grasp_required_steps = math.ceil(min_grasp_time_s / self.dt)
        self._lemon_stable_grasp_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._lemon_stable_grasp_reference = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float32)
        if self._strict_success:
            logging.getLogger(__name__).info(
                "Strict lemon success: stable grasp >= %.3fs (%d environment steps); local drift <= 0.02m",
                min_grasp_time_s,
                self._stable_grasp_required_steps,
            )

    def _configure_delivery_geometry(self) -> None:
        """Resolve actual loaded geometry once; keep it independent of nominal asset dimensions."""
        container_body = self.container.root_physx_view.prim_paths[0]
        lemon_body = self.lemon_object.root_physx_view.prim_paths[0]
        container_min, container_max = rigid_body_geometry_bounds(
            self.scene.stage,
            container_body,
            self.container.data.root_pos_w[0].detach().cpu().tolist(),
            self.container.data.root_quat_w[0].detach().cpu().tolist(),
        )
        lemon_min, lemon_max = rigid_body_geometry_bounds(
            self.scene.stage,
            lemon_body,
            self.lemon_object.data.root_pos_w[0].detach().cpu().tolist(),
            self.lemon_object.data.root_quat_w[0].detach().cpu().tolist(),
        )
        goal_min, goal_max = container_min.copy(), container_max.copy()
        goal_min[:2] += self.cfg.delivery_wall_margin_m
        goal_max[:2] -= self.cfg.delivery_wall_margin_m
        if (goal_max <= goal_min).any():
            raise ValueError("delivery_wall_margin_m leaves no container interior.")
        # Do not inset the bottom: its true floor thickness is asset-specific.
        # The geometry center must be inside the walls and above the floor;
        # the conservative fruit upper bound must be below the rim.
        self._delivery_goal_min = torch.as_tensor(goal_min, dtype=torch.float32, device=self.device)
        self._delivery_goal_max = torch.as_tensor(goal_max, dtype=torch.float32, device=self.device)
        corners = [
            [(lemon_max if selector else lemon_min)[axis] for axis, selector in enumerate(selectors)]
            for selectors in product((0, 1), repeat=3)
        ]
        self._lemon_geometry_corners = torch.tensor(corners, dtype=torch.float32, device=self.device)
        self.cfg.delivery_geometry = {
            "source": "loaded_usd_body_bounds",
            "frame": "physical_rigid_body_frame_m",
            "containment": "geometry_center_inside_walls_above_floor_and_upper_bound_below_rim",
            "container_body_path": container_body,
            "lemon_body_path": lemon_body,
            "container_outer_min_m": container_min.tolist(),
            "container_outer_max_m": container_max.tolist(),
            "container_goal_min_m": goal_min.tolist(),
            "container_goal_max_m": goal_max.tolist(),
            "lemon_body_min_m": lemon_min.tolist(),
            "lemon_body_max_m": lemon_max.tolist(),
            "wall_margin_xy_m": self.cfg.delivery_wall_margin_m,
            "geometry_tolerance_m": self.cfg.delivery_geometry_tolerance_m,
        }
        logging.getLogger(__name__).info(
            "Measured lemon delivery: confirm %.3fs, each target-finger force <= %.4fN, geometry=%s",
            self.cfg.delivery_confirm_s,
            self.cfg.release_force_threshold_n,
            self.cfg.delivery_geometry,
        )

    def _setup_scene(self):
        super()._setup_scene()

        self.wall = RigidObject(self.cfg.wall_cfg)
        self.scene.rigid_objects["wall"] = self.wall

        self.lemon_object = RigidObject(self.cfg.lemon_object_cfg)
        self.scene.rigid_objects["lemon_object"] = self.lemon_object
        # Resolve original USD material before creating any optional override.
        self._configure_lemon_contact_material()

        self.lime_objects = [RigidObject(cfg) for cfg in self.cfg.lime_object_cfgs]
        for i, lime_obj in enumerate(self.lime_objects, start=1):
            self.scene.rigid_objects[f"lime_object_{i:02d}"] = lime_obj

        self.table_object = RigidObject(self.cfg.table_object_cfg)
        self.scene.rigid_objects["table"] = self.table_object

        self.container = RigidObject(self.cfg.container_object_cfg)
        self.scene.rigid_objects["container"] = self.container

        if self._enable_gripper_contacts:
            self._setup_gripper_contacts()

    def _configure_lemon_contact_material(self) -> None:
        """Preserve original friction and restitution, changing only contact compliance."""
        stage = self.scene.stage
        mode = self.cfg.lemon_contact_model
        override = mode != "rigid"
        self.cfg.lemon_contact_materials = []
        for env_index, env_path in enumerate(self.scene.env_prim_paths):
            body = stage.GetPrimAtPath(env_path + "/lemon/lemon_01")
            if not body.IsValid():
                if not override:
                    return  # The original rigid mode does not require this USD layout.
                raise RuntimeError("Cannot resolve lemon rigid body for compliant contact material.")
            colliders = [
                prim
                for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies())
                if prim.HasAPI(UsdPhysics.CollisionAPI)
            ]
            if not colliders:
                if not override:
                    return
                raise RuntimeError(f"No collision prims found under {body.GetPath()}.")
            # A visual-only all-purpose USD material does not define physics friction.
            source_materials = {}
            for collider in colliders:
                material, _ = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial("physics")
                prim = material.GetPrim() if material else None
                if prim is not None and prim.HasAPI(UsdPhysics.MaterialAPI):
                    source_path = str(prim.GetPath())
                else:
                    source_path = "<scene_default>"
                    prim = None
                source_materials.setdefault(source_path, (prim, []))[1].append(collider)

            for material_index, (source_path, (source, targets)) in enumerate(source_materials.items()):
                path = f"{env_path}/lemon/ContactPhysicsMaterial_{material_index:02d}"
                if source is None:
                    material_cfg = copy.deepcopy(self.cfg.sim.physics_material)
                    stiffness = material_cfg.compliant_contact_stiffness
                    damping = material_cfg.compliant_contact_damping
                    physical = {
                        "static_friction": material_cfg.static_friction,
                        "dynamic_friction": material_cfg.dynamic_friction,
                        "restitution": material_cfg.restitution,
                        "friction_combine_mode": material_cfg.friction_combine_mode,
                        "restitution_combine_mode": material_cfg.restitution_combine_mode,
                    }
                    if override:
                        material_cfg.compliant_contact_stiffness = self.cfg.lemon_contact_stiffness
                        material_cfg.compliant_contact_damping = self.cfg.lemon_contact_damping
                        target_material = material_cfg.func(path, material_cfg)
                else:
                    usd_api = UsdPhysics.MaterialAPI(source)
                    physx_api = PhysxSchema.PhysxMaterialAPI(source)
                    stiffness = physx_api.GetCompliantContactStiffnessAttr().Get()
                    damping = physx_api.GetCompliantContactDampingAttr().Get()
                    physical = {
                        "static_friction": usd_api.GetStaticFrictionAttr().Get(),
                        "dynamic_friction": usd_api.GetDynamicFrictionAttr().Get(),
                        "restitution": usd_api.GetRestitutionAttr().Get(),
                        "friction_combine_mode": physx_api.GetFrictionCombineModeAttr().Get() or "average",
                        "restitution_combine_mode": physx_api.GetRestitutionCombineModeAttr().Get() or "average",
                    }
                    if override:
                        target_material = UsdShade.Material.Define(stage, path).GetPrim()
                        UsdPhysics.MaterialAPI.Apply(target_material)
                        target_api = PhysxSchema.PhysxMaterialAPI.Apply(target_material)
                        # Copy the composed physical attributes, including any extra
                        # PhysX material parameters, rather than the visual material.
                        for attr in source.GetAttributes():
                            name = attr.GetName()
                            if name.startswith(("physics:", "physxMaterial:")):
                                value = attr.Get()
                                if value is not None:
                                    target_attr = target_material.CreateAttribute(name, attr.GetTypeName())
                                    if not target_attr.Set(value):
                                        raise RuntimeError(f"Failed to copy material attribute {name}")
                        target_api.CreateCompliantContactStiffnessAttr().Set(self.cfg.lemon_contact_stiffness)
                        target_api.CreateCompliantContactDampingAttr().Set(self.cfg.lemon_contact_damping)

                if override:
                    # All colliders with one original material can use the same
                    # nested bind (also works for the usual single-collider asset).
                    if len(source_materials) == 1:
                        bind_physics_material(str(body.GetPath()), path, stage=stage)
                    else:
                        for collider in targets:
                            bind_physics_material(str(collider.GetPath()), path, stage=stage)
                    for collider in targets:
                        material, _ = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial("physics")
                        if not material or str(material.GetPath()) != path:
                            raise RuntimeError(f"Contact material was not bound to {collider.GetPath()}.")
                    target_api = PhysxSchema.PhysxMaterialAPI(target_material)
                    stiffness = target_api.GetCompliantContactStiffnessAttr().Get()
                    damping = target_api.GetCompliantContactDampingAttr().Get()
                    if not math.isclose(stiffness, self.cfg.lemon_contact_stiffness, rel_tol=1e-5, abs_tol=1e-6):
                        raise RuntimeError(f"Unexpected contact stiffness: {stiffness}")
                    if not math.isclose(damping, self.cfg.lemon_contact_damping, rel_tol=1e-5, abs_tol=1e-6):
                        raise RuntimeError(f"Unexpected contact damping: {damping}")
                if env_index == 0:
                    record = {
                        "source_material": source_path,
                        "colliders": [str(prim.GetPath()) for prim in targets],
                        **physical,
                        "stiffness": stiffness,
                        "damping": damping,
                    }
                    self.cfg.lemon_contact_materials.append(record)
                    logging.getLogger(__name__).warning("Lemon contact model=%s material=%s", mode, record)

    def _setup_gripper_contacts(self) -> None:
        """Resolve the actual USD rigid bodies and register one filtered sensor per finger."""
        stage = self.scene.stage
        template = "/World/envs/env_0"
        robot_root = stage.GetPrimAtPath(template + "/Robot")
        lemon_body = stage.GetPrimAtPath(template + "/lemon/lemon_01")
        if not robot_root.IsValid() or not lemon_body.IsValid() or not lemon_body.HasAPI(UsdPhysics.RigidBodyAPI):
            raise RuntimeError("Cannot resolve FA-Hexa robot or lemon rigid body for contact sensing.")
        filter_path = "/World/envs/env_.*/lemon/lemon_01"
        for side, body_name in (("left", "manipulation_lfinger_link"), ("right", "manipulation_rfinger_link")):
            matches = [
                prim.GetPath().pathString
                for prim in Usd.PrimRange(robot_root)
                if prim.GetName() == body_name and prim.HasAPI(UsdPhysics.RigidBodyAPI)
            ]
            if len(matches) != 1:
                raise RuntimeError(f"Expected one rigid body for {body_name}, found {matches}")
            sensor_path = matches[0].replace(template, "/World/envs/env_.*", 1)
            sensor = ContactSensor(
                ContactSensorCfg(
                    prim_path=sensor_path,
                    update_period=0.0,
                    history_length=0,
                    debug_vis=False,
                    filter_prim_paths_expr=[filter_path],
                )
            )
            self.scene.sensors[f"gripper_contact_{side}"] = sensor
            logging.getLogger(__name__).warning("Gripper contact sensor %s: %s -> %s", side, sensor_path, filter_path)

    def _read_gripper_contacts(self) -> dict[str, torch.Tensor]:
        """Return per-env normal-force vectors (N) and finger joint telemetry."""
        filtered, net = [], []
        for side in ("left", "right"):
            data = self.scene.sensors[f"gripper_contact_{side}"].data
            matrix = data.force_matrix_w
            if matrix is None or matrix.shape != (self.num_envs, 1, 1, 3):
                raise RuntimeError(f"Unexpected {side} lemon contact matrix shape: {getattr(matrix, 'shape', None)}")
            filtered.append(matrix[:, 0, 0, :])
            net.append(data.net_forces_w[:, 0, :])
        force = torch.stack(filtered, dim=1)
        return {
            "gripper_contact_force_w": force.flatten(1),
            "gripper_contact_force_n": torch.linalg.vector_norm(force, dim=-1),
            "gripper_net_force_w": torch.stack(net, dim=1).flatten(1),
            "gripper_joint_pos": self.robot.data.joint_pos[:, self.gripper_joint_ids],
            "gripper_joint_vel": self.robot.data.joint_vel[:, self.gripper_joint_ids],
        }

    def _get_success(self) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return lemon-delivery success and subtask criteria."""
        if self.cfg.lemon_success_mode == "released_in_bin":
            return self._get_measured_delivery_success()
        in_goal_region = self._is_lemon_in_container()
        gripper_width = self.robot.data.joint_pos[:, self.gripper_joint_ids].sum(dim=1)
        gripper_open = gripper_width > self.cfg.gripper_open_threshold
        lemon_delivered_released = in_goal_region & gripper_open
        grasped_and_detached = self._update_lemon_grasped_and_detached()
        success = grasped_and_detached & lemon_delivered_released if self._strict_success else lemon_delivered_released
        return success, {
            "lemon_grasped_and_detached": grasped_and_detached,
            "lemon_delivered_released": lemon_delivered_released,
        }

    def _get_measured_delivery_success(self) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Check physical delivery and snapshot terminal evidence before auto-reset."""
        lemon_pos = self.lemon_object.data.root_pos_w
        container_pos = self.container.data.root_pos_w
        lemon_quat = self.lemon_object.data.root_quat_w
        container_quat = self.container.data.root_quat_w
        lemon_norm = torch.linalg.vector_norm(lemon_quat, dim=-1, keepdim=True)
        container_norm = torch.linalg.vector_norm(container_quat, dim=-1, keepdim=True)
        pose_valid = (
            torch.isfinite(lemon_pos).all(dim=-1)
            & torch.isfinite(container_pos).all(dim=-1)
            & torch.isfinite(lemon_quat).all(dim=-1)
            & torch.isfinite(container_quat).all(dim=-1)
            & torch.isfinite(lemon_norm[:, 0])
            & torch.isfinite(container_norm[:, 0])
            & (lemon_norm[:, 0] > 1.0e-8)
            & (container_norm[:, 0] > 1.0e-8)
        )
        lemon_quat = lemon_quat / lemon_norm.clamp_min(1.0e-8)
        container_quat = container_quat / container_norm.clamp_min(1.0e-8)
        lemon_corners_w = lemon_pos[:, None, :] + math_utils.quat_apply(
            lemon_quat[:, None, :].expand(-1, 8, -1),
            self._lemon_geometry_corners[None, :, :].expand(self.num_envs, -1, -1),
        )
        corners_container = math_utils.quat_apply_inverse(
            container_quat[:, None, :].expand(-1, 8, -1), lemon_corners_w - container_pos[:, None, :]
        )
        lemon_min, lemon_max = corners_container.amin(dim=1), corners_container.amax(dim=1)
        contact_forces = self._read_gripper_contacts()["gripper_contact_force_n"]
        self._lemon_delivery_steps, in_bin, released, confirmed = update_lemon_delivery(
            lemon_min,
            lemon_max,
            contact_forces,
            self._lemon_delivery_steps,
            self._delivery_goal_min,
            self._delivery_goal_max,
            pose_valid,
            pickup_verified=self._lemon_pickup_verified,
            required_steps=self._delivery_required_steps,
            release_force_threshold_n=self.cfg.release_force_threshold_n,
            geometry_tolerance_m=self.cfg.delivery_geometry_tolerance_m,
        )
        grasped = self._update_lemon_grasped_and_detached()
        # A pickup can only qualify later delivery samples, never the current sample.
        self._lemon_pickup_verified = update_pickup_evidence(
            self._lemon_pickup_verified, grasped, pose_valid, in_bin, contact_forces, self.cfg.release_force_threshold_n
        )
        diagnostics = {
            "simulation_time_s": self.episode_length_buf * self.dt,
            "lemon_pos_w": lemon_pos,
            "container_pos_w": container_pos,
            "lemon_quat_w": lemon_quat,
            "container_quat_w": container_quat,
            "lemon_pos_container": math_utils.quat_apply_inverse(container_quat, lemon_pos - container_pos),
            "lemon_center_w": lemon_corners_w.mean(dim=1),
            "lemon_center_container": (lemon_min + lemon_max) * 0.5,
            "lemon_min_container": lemon_min,
            "lemon_max_container": lemon_max,
            "container_goal_min_m": self._delivery_goal_min[None, :].expand(self.num_envs, -1),
            "container_goal_max_m": self._delivery_goal_max[None, :].expand(self.num_envs, -1),
            "pose_valid": pose_valid,
            "lemon_in_bin": in_bin,
            "lemon_released": released,
            "pickup_verified": self._lemon_pickup_verified,
            "delivery_candidate": self._lemon_pickup_verified & in_bin & released,
            "delivery_confirm_elapsed_s": (self._lemon_delivery_steps - 1).clamp_min(0) * self.dt,
            "delivery_confirmed": confirmed,
            "gripper_contact_force_n": contact_forces,
            "gripper_width_m": self.robot.data.joint_pos[:, self.gripper_joint_ids].sum(dim=1),
            "lemon_grasped_and_detached": grasped,
        }
        # Evaluate on every physical step before auto-reset. Keep the unmodified
        # v2 flag as a counterfactual diagnostic, even on accidental bin entries.
        check = getattr(self, "controlled_delivery_check", None)
        if check is not None:
            if self.num_envs != 1:
                raise ValueError("Controlled delivery requires a single environment.")
            confirmed = confirmed & bool(check(diagnostics))
            diagnostics["controlled_delivery_confirmed"] = confirmed
        self.extras["task_diagnostics"] = {key: value.detach().clone() for key, value in diagnostics.items()}
        return confirmed, {
            "lemon_grasped_and_detached": grasped,
            "lemon_delivered_released": confirmed,
        }

    def _is_lemon_in_container(self) -> torch.Tensor:
        lemon_pos = self.lemon_object.data.root_pos_w
        container_pos = self.container.data.root_pos_w
        goal_region_min = container_pos + self._container_goal_region_min_offset
        goal_region_max = container_pos + self._container_goal_region_max_offset
        return ((lemon_pos >= goal_region_min) & (lemon_pos <= goal_region_max)).all(dim=1)

    def _update_lemon_grasped_and_detached(self) -> torch.Tensor:
        lemon_pos = self.lemon_object.data.root_pos_w
        ee_state = self.robot.data.body_link_state_w[:, self.ee_link_idx, :]
        gripper_tip_pos = self.robot_io.compute_tool_tip_pos_w(ee_state)
        gripper_width = self.robot.data.joint_pos[:, self.gripper_joint_ids].sum(dim=1)

        gripper_closed = gripper_width < self.cfg.gripper_closed_threshold
        lemon_near_gripper = torch.norm(lemon_pos - gripper_tip_pos, dim=-1) < self.cfg.grasp_distance_threshold
        can_anchor = gripper_closed & lemon_near_gripper & (~self._lemon_grasped_and_detached)

        new_anchor = can_anchor & (~self._lemon_grasp_anchor_active)
        self._lemon_anchor_pos_w[new_anchor] = lemon_pos[new_anchor]
        self._gripper_anchor_pos_w[new_anchor] = gripper_tip_pos[new_anchor]
        self._lemon_grasp_anchor_active |= new_anchor

        lost_anchor = self._lemon_grasp_anchor_active & (~can_anchor) & (~self._lemon_grasped_and_detached)
        self._lemon_grasp_anchor_active[lost_anchor] = False

        lemon_delta = lemon_pos - self._lemon_anchor_pos_w
        gripper_delta = gripper_tip_pos - self._gripper_anchor_pos_w
        lemon_distance = torch.norm(lemon_delta, dim=-1)
        gripper_distance = torch.norm(gripper_delta, dim=-1)
        cosine = torch.sum(lemon_delta * gripper_delta, dim=-1) / (lemon_distance * gripper_distance).clamp_min(1.0e-6)
        moved_together = (
            self._lemon_grasp_anchor_active
            & gripper_closed
            & lemon_near_gripper
            & (lemon_distance >= self.cfg.carry_distance_threshold)
            & (gripper_distance >= self.cfg.carry_distance_threshold)
            & (cosine >= self.cfg.grasp_direction_cosine_threshold)
        )
        if self._strict_success:
            # Count only after the original grasp/motion evidence is present.
            # A gripper-local reference avoids treating normal wrist rotation as slip.
            relative_pos = math_utils.quat_apply_inverse(ee_state[:, 3:7], lemon_pos - gripper_tip_pos)
            self._lemon_stable_grasp_steps, self._lemon_stable_grasp_reference = update_stable_grasp(
                moved_together,
                relative_pos,
                self._lemon_stable_grasp_steps,
                self._lemon_stable_grasp_reference,
            )
            # Latch confirmation for this rollout, including after intentional release.
            self._lemon_grasped_and_detached |= self._lemon_stable_grasp_steps >= self._stable_grasp_required_steps
        else:
            self._lemon_grasped_and_detached |= moved_together
        return self._lemon_grasped_and_detached

    def _get_observations(self) -> dict:
        """Compute per-environment policy observations."""
        ee_state = self.robot.data.body_link_state_w[:, self.ee_link_idx, :]
        base_state = self.robot.data.body_link_state_w[:, self.base_link_idx, :]
        lemon_pos = self.lemon_object.data.root_pos_w
        container_pos = self.container.data.root_pos_w

        ee_pos = ee_state[:, 0:3]
        ee_quat = ee_state[:, 3:7]
        ee_lin_vel = ee_state[:, 7:10]
        ee_ang_vel = ee_state[:, 10:13]
        base_pos = base_state[:, 0:3]
        base_quat = base_state[:, 3:7]
        base_lin_vel = base_state[:, 7:10]
        base_ang_vel = base_state[:, 10:13]
        gripper_widths = self.robot.data.joint_pos[:, self.gripper_joint_ids].sum(dim=1)

        if self.robot_io.has_arm:
            arm_joint_pos = self.robot.data.joint_pos[:, self.arm_joint_ids]
            arm_joint_vel = self.robot.data.joint_vel[:, self.arm_joint_ids]
        else:
            arm_joint_pos = None
            arm_joint_vel = None

        # Convert task assets into the environment-local frame.
        env_origins = self.scene.env_origins
        ee_pos = ee_pos - env_origins
        base_pos = base_pos - env_origins
        lemon_pos = lemon_pos - env_origins
        container_pos = container_pos - env_origins

        contact_obs = self._read_gripper_contacts() if self._enable_gripper_contacts else {}
        obs_list = []
        for env_idx in range(self.num_envs):
            env_obs = {
                "ee_pos": ee_pos[env_idx],
                "ee_quat": ee_quat[env_idx],
                "ee_lin_vel": ee_lin_vel[env_idx],
                "ee_ang_vel": ee_ang_vel[env_idx],
                "base_pos": base_pos[env_idx],
                "base_quat": base_quat[env_idx],
                "base_lin_vel": base_lin_vel[env_idx],
                "base_ang_vel": base_ang_vel[env_idx],
                "gripper_width": gripper_widths[env_idx].unsqueeze(0),
                "lemon_pos": lemon_pos[env_idx],
                "container_pos": container_pos[env_idx],
            }
            if arm_joint_pos is not None:
                env_obs["arm_joint_pos"] = arm_joint_pos[env_idx]
            if arm_joint_vel is not None:
                env_obs["arm_joint_vel"] = arm_joint_vel[env_idx]

            # Snapshot the live sensor buffers before subsequent simulator steps.
            env_obs.update({key: value[env_idx].clone() for key, value in contact_obs.items()})
            obs_list.append(env_obs)

        return {"policy": obs_list}

    def _get_rewards(self) -> torch.Tensor:
        """Use sparse task completion only."""
        return torch.zeros((self.num_envs,), device=self.device)

    def begin_validated_rollout(self) -> None:
        """Start accounting in the held scene without respawning or moving any asset."""
        if self.battery is None or self.cfg.evaluation_protocol != "energy_budget":
            raise RuntimeError("A validated rollout requires the energy-budget protocol.")
        self._reset_lemon_history(self.robot._ALL_INDICES, self.lemon_object.data.root_pos_w)
        self.episode_length_buf.zero_()
        self.battery.reset()

    def _reset_lemon_history(self, env_ids: torch.Tensor, lemon_pos: torch.Tensor) -> None:
        self._lemon_grasp_anchor_active[env_ids] = False
        self._lemon_grasped_and_detached[env_ids] = False
        self._lemon_anchor_pos_w[env_ids] = lemon_pos
        self._gripper_anchor_pos_w[env_ids] = 0.0
        self._lemon_stable_grasp_steps[env_ids] = 0
        self._lemon_stable_grasp_reference[env_ids] = 0.0
        self._lemon_pickup_verified[env_ids] = False
        self._lemon_delivery_steps[env_ids] = 0

    def _reset_idx(self, env_ids: Sequence[int] | torch.Tensor | None):
        """Reset task assets while preserving event-randomized wall attachments."""
        super()._reset_idx(env_ids)

        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES
        elif not isinstance(env_ids, torch.Tensor):
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

        num_env = env_ids.numel()
        env_origins = self.scene.env_origins[env_ids]
        zero_velocity = torch.zeros((num_env, 6), device=self.device, dtype=torch.float32)

        # Restore the lemon pose from the wall-local fixed-joint attachment sampled during reset.
        wall_pos_base = torch.as_tensor(self.cfg.wall_position, device=self.device, dtype=torch.float32)
        wall_quat_base = torch.as_tensor(self.cfg.wall_rotation, device=self.device, dtype=torch.float32)
        wall_pos = wall_pos_base.view(1, 3) + env_origins
        wall_quat = wall_quat_base.view(1, 4).repeat(num_env, 1)
        lemon_wall_local_pos = torch.zeros((num_env, 3), device=self.device, dtype=torch.float32)
        for row, env_index in enumerate(env_ids.tolist()):
            joint_prim = self.sim.stage.GetPrimAtPath(f"/World/envs/env_{env_index}/lemon_wall_fixed_joint")
            if not joint_prim.IsValid():
                raise RuntimeError(f"Missing fixed joint 'lemon_wall_fixed_joint' under '/World/envs/env_{env_index}'.")

            joint = UsdPhysics.FixedJoint(joint_prim)
            joint_local_pos = joint.GetLocalPos1Attr().Get()
            lemon_wall_local_pos[row] = torch.tensor(
                [float(joint_local_pos[0]), float(joint_local_pos[1]), float(joint_local_pos[2])],
                device=self.device,
                dtype=torch.float32,
            )
        lemon_pose = torch.cat([wall_pos - math_utils.quat_apply(wall_quat, lemon_wall_local_pos), wall_quat], dim=-1)
        self.lemon_object.write_root_pose_to_sim(lemon_pose, env_ids)
        self.lemon_object.write_root_velocity_to_sim(zero_velocity, env_ids)
        self._reset_lemon_history(env_ids, lemon_pose[:, :3])

        # Restore kinematic limes from the wall-local buffer written by the reset event.
        lime_wall_local_pos = self._lime_wall_local_pos[env_ids]
        for lime_index, lime_obj in enumerate(self.lime_objects):
            local_pos = lime_wall_local_pos[:, lime_index, :]
            pose = torch.cat([wall_pos - math_utils.quat_apply(wall_quat, local_pos), wall_quat], dim=-1)
            lime_obj.write_root_pose_to_sim(pose, env_ids)
            lime_obj.write_root_velocity_to_sim(zero_velocity, env_ids)

        # Static task assets return to their default root state every reset.
        for asset in (self.container, self.table_object):
            default_root_state = asset.data.default_root_state[env_ids].clone()
            default_root_state[:, :3] += env_origins
            asset.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
            asset.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
