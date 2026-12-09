"""Single-fruit branch task. No wall and no reset-time joint reauthoring.

The fruit and stem body frames are aligned before PhysX is started. For
this first prototype a broken attachment is never reused: the launcher
creates a fresh process for each scene/trial. This makes the old ambiguous
reset/joint-recreation failure mode testable rather than hiding it.
"""
from __future__ import annotations
import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject,RigidObjectCfg
from isaaclab.sensors import Camera,ContactSensor,ContactSensorCfg
from pxr import Gf,Usd,UsdGeom,UsdPhysics

from ambench.branch_scene_geometry import branch_layout,PART_NAMES
from ambench.tasks.base.base_env import BaseEnv
from ambench.tasks.lemon_harvesting.lemon_harvesting_env import LemonHarvesting
from .branch_harvesting_env_cfg import BranchHarvestingEnvCfg


def _check(ok,message):
    if not ok:
        raise RuntimeError(message)


def _matrix_array(matrix,n):
    return np.array([[float(matrix[i][j]) for j in range(n)] for i in range(n)])


def _rigid_frame(matrix):
    t=Gf.Transform(matrix)
    scale=np.asarray(list(t.GetScale()),dtype=float)
    _check(np.max(abs(scale-1.))<1e-4,
           f"Scaled rigid body frame cannot be used for metric joint anchors: {scale}")
    rigid=Gf.Matrix4d(1.)
    rigid.SetRotate(t.GetRotation())
    rigid.SetTranslateOnly(t.GetTranslation())
    return rigid


def _align_fruit_before_play(stage,wrapper,body,desired_pos):
    """Move the reference wrapper without changing the asset's internal mesh.

    USD row-vector convention: wrapper_world * old_body_frame^-1 *
    desired_body_frame. The resulting local transform is written before
    physics creation. Verify the actual child rigid prim, not the wrapper.
    """
    cache=UsdGeom.XformCache(Usd.TimeCode.Default())
    old_body=_rigid_frame(cache.GetLocalToWorldTransform(body))
    old_wrapper=cache.GetLocalToWorldTransform(wrapper)
    parent_world=cache.GetLocalToWorldTransform(wrapper.GetParent())
    desired=Gf.Matrix4d(1.)
    desired.SetTranslate(Gf.Vec3d(*map(float,desired_pos)))
    local=old_wrapper*old_body.GetInverse()*desired*parent_world.GetInverse()
    UsdGeom.Xformable(wrapper).MakeMatrixXform().Set(local)
    current=_rigid_frame(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(body))
    err=np.max(abs(_matrix_array(current,4)-_matrix_array(desired,4)))
    _check(err<1e-5,f"Could not align the authored lemon rigid-body pose before simulation: {err}")


def _cylinder_asset(part):
    return RigidObjectCfg(
        prim_path="/World/envs/env_.*/"+part["name"],
        spawn=sim_utils.CylinderCfg(
            radius=part["radius_m"],height=part["length_m"],axis="Z",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                rigid_body_enabled=True,kinematic_enabled=True,disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=.1),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(part["color"]),roughness=.85),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.,dynamic_friction=1.,restitution=0.),
            activate_contact_sensors=True),
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(part["center_m"]),rot=tuple(part["quat_wxyz"])))


class BranchHarvesting(LemonHarvesting):
    """Prototype for the CBAG X-Z study; intentionally not a vectorized trainer."""
    cfg: BranchHarvestingEnvCfg

    def __init__(self,cfg:BranchHarvestingEnvCfg,render_mode=None,**kwargs):
        _check(cfg.scene.num_envs==1,"Branch prototype requires a single fresh environment")
        cfg.configure_branch()
        cfg.events=None
        cfg.max_limes_in_scene=0
        cfg.lime_object_cfgs=[]
        self._branch_reset_done=False
        self.branch_layout=branch_layout(cfg.branch_fruit_root,cfg.branch_stem_length_m)
        super().__init__(cfg,render_mode,**kwargs)

    def _setup_scene(self):
        # Reuse the task-independent robot/camera/ground setup, never the wall.
        BaseEnv._setup_scene(self)
        self.branch_objects={}
        for part in self.branch_layout["parts"]:
            obj=RigidObject(_cylinder_asset(part))
            self.branch_objects[part["name"]]=obj
            self.scene.rigid_objects[part["name"]]=obj
        self.lemon_object=RigidObject(self.cfg.lemon_object_cfg)
        self.scene.rigid_objects["lemon_object"]=self.lemon_object
        self._configure_lemon_contact_material()
        self.lime_objects=[]
        self.table_object=RigidObject(self.cfg.table_object_cfg)
        self.scene.rigid_objects["table"]=self.table_object
        self.container=RigidObject(self.cfg.container_object_cfg)
        self.scene.rigid_objects["container"]=self.container
        self.branch_camera=None
        if self.cfg.branch_camera_cfg is not None:
            self.branch_camera=Camera(self.cfg.branch_camera_cfg)
            self.scene.sensors["branch_camera"]=self.branch_camera
        self._define_attachment()
        if self._enable_gripper_contacts:
            self._setup_gripper_contacts()
            self._setup_branch_contacts()

    def _define_attachment(self):
        stage=self.scene.stage
        env_path="/World/envs/env_0"
        _check(abs(float(UsdGeom.GetStageMetersPerUnit(stage))-1.)<1e-8,"Expected metre stage")
        _check(not stage.GetPrimAtPath(env_path+"/Wall").IsValid(),"Unexpected wall collider")
        wrapper=stage.GetPrimAtPath(env_path+"/lemon")
        fruit=stage.GetPrimAtPath(env_path+"/lemon/lemon_01")
        stem=stage.GetPrimAtPath(env_path+"/Peduncle")
        _check(all(p.IsValid() for p in (wrapper,fruit,stem)),"Cannot resolve fruit or stem prim")
        _check(fruit.HasAPI(UsdPhysics.RigidBodyAPI) and stem.HasAPI(UsdPhysics.RigidBodyAPI),
               "Attachment endpoints must be real rigid bodies")
        _align_fruit_before_play(stage,wrapper,fruit,self.branch_layout["fruit_root_m"])
        cache=UsdGeom.XformCache(Usd.TimeCode.Default())
        stem_frame=_rigid_frame(cache.GetLocalToWorldTransform(stem))
        fruit_frame=_rigid_frame(cache.GetLocalToWorldTransform(fruit))
        anchor=Gf.Vec3d(*self.branch_layout["anchor_world_m"])
        local0=stem_frame.GetInverse().Transform(anchor)
        local1=fruit_frame.GetInverse().Transform(anchor)
        for name,local in (("stem_anchor_local_m",local0),("fruit_anchor_local_m",local1)):
            _check(np.max(abs(np.asarray(list(local))-self.branch_layout[name]))<1e-5,
                   f"Authored {name} differs from metric scene design: {local}")
        err=float((stem_frame.Transform(local0)-fruit_frame.Transform(local1)).GetLength())
        _check(err<1e-6,f"Initial joint anchor mismatch: {err} m")
        # Both stem and fruit have identity world orientation; local frames are
        # aligned and the constraint will be created when simulation starts.
        _check(np.max(abs(_matrix_array(stem_frame.ExtractRotationMatrix(),3)-np.eye(3)))<1e-5,
               "Unexpected stem orientation")
        joint=UsdPhysics.FixedJoint.Define(stage,env_path+"/FruitPeduncleJoint")
        joint.CreateBody0Rel().SetTargets([stem.GetPath()])
        joint.CreateBody1Rel().SetTargets([fruit.GetPath()])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*map(float,local0)))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(*map(float,local1)))
        joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.,Gf.Vec3f(0.,0.,0.)))
        joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.,Gf.Vec3f(0.,0.,0.)))
        joint.CreateBreakForceAttr().Set(self.branch_layout["break_force_N"])
        joint.CreateBreakTorqueAttr().Set(self.branch_layout["break_torque_Nm"])
        joint.CreateCollisionEnabledAttr().Set(False)
        self.attachment_metadata={"joint_path":str(joint.GetPath()),"stem_body":str(stem.GetPath()),
              "fruit_body":str(fruit.GetPath()),"anchor_error_before_play_m":err,
              "stem_local_anchor_m":list(map(float,local0)),"fruit_local_anchor_m":list(map(float,local1))}
        print("[BRANCH JOINT]",self.attachment_metadata,flush=True)

    def _setup_branch_contacts(self):
        """One-to-many filtered force sensor per branch body, against robot only."""
        stage=self.scene.stage
        robot=stage.GetPrimAtPath("/World/envs/env_0/Robot")
        paths=[str(p.GetPath()).replace("/World/envs/env_0","/World/envs/env_.*",1)
               for p in Usd.PrimRange(robot) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        _check(bool(paths),"No robot rigid bodies found for branch collision filtering")
        self.branch_contact_filters=paths
        for name in PART_NAMES:
            self.scene.sensors["branch_contact_"+name]=ContactSensor(ContactSensorCfg(
                prim_path="/World/envs/env_.*/"+name,update_period=0.,history_length=0,
                debug_vis=False,filter_prim_paths_expr=paths))
        print("[BRANCH CONTACT FILTERS]",len(paths),"robot bodies",flush=True)

    def branch_collision_forces(self):
        """Sum magnitudes of filtered per-body resultant normal forces (N).

        This diagnostic does not include the fixed-joint wrench, and does not
        claim per-contact-point force or all collision pairs in the world.
        """
        out={}
        for name in PART_NAMES:
            m=self.scene.sensors["branch_contact_"+name].data.force_matrix_w
            _check(m is not None and m.ndim==4 and m.shape[0]==1 and m.shape[1]==1
                   and m.shape[2]>0 and m.shape[-1]==3,f"Bad branch contact matrix {name}: {getattr(m,'shape',None)}")
            out[name]=float(torch.linalg.vector_norm(m[0,0],dim=-1).sum().item())
        return out

    def _reset_idx(self,env_ids):
        _check(not self._branch_reset_done,"Branch prototype cannot reuse a broken joint; start a fresh process")
        _check(env_ids is None or len(env_ids)==1,"Single-environment prototype")
        self._branch_reset_done=True
        # No reset event edits the stage or reconstructs the joint.
        BaseEnv._reset_idx(self,env_ids)
        ids=self.robot._ALL_INDICES
        for name,obj in self.branch_objects.items():
            state=obj.data.default_root_state[ids].clone()
            state[:,:3]+=self.scene.env_origins[ids]
            obj.write_root_pose_to_sim(state[:,:7],ids)
            obj.write_root_velocity_to_sim(torch.zeros_like(state[:,7:]),ids)
        pose=torch.tensor([list(self.branch_layout["fruit_root_m"])+[1.,0.,0.,0.]],
                          dtype=torch.float32,device=self.device)
        pose[:,:3]+=self.scene.env_origins[ids]
        self.lemon_object.write_root_pose_to_sim(pose,ids)
        self.lemon_object.write_root_velocity_to_sim(torch.zeros((1,6),device=self.device),ids)
        self._lemon_grasp_anchor_active[ids]=False
        self._lemon_grasped_and_detached[ids]=False
        self._lemon_anchor_pos_w[ids]=pose[:,:3]
        self._gripper_anchor_pos_w[ids]=0.
        self._lemon_stable_grasp_steps[ids]=0
        self._lemon_stable_grasp_reference[ids]=0.
        for obj in (self.container,self.table_object):
            state=obj.data.default_root_state[ids].clone()
            state[:,:3]+=self.scene.env_origins[ids]
            obj.write_root_pose_to_sim(state[:,:7],ids)
            obj.write_root_velocity_to_sim(state[:,7:],ids)
