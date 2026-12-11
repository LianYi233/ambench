#!/usr/bin/env python3
"""One fresh X-Z BranchHarvesting response trial with labelled three-view video."""
from __future__ import annotations
import argparse
import os
import sys
import traceback
from pathlib import Path
from isaaclab.app import AppLauncher

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--plan",type=Path,required=True)
parser.add_argument("--case",required=True)
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
os.environ.update({"AMBENCH_LEMON_CONTACT_MODEL":"compliant",
                   "AMBENCH_LEMON_CONTACT_STIFFNESS":"5000","AMBENCH_LEMON_CONTACT_DAMPING":"10",
                   "AMBENCH_GRIPPER_CONTACTS":"1","AMBENCH_STRICT_SUCCESS":"1","AMBENCH_STABLE_GRASP_S":"0.3"})
args.enable_cameras=True
app=AppLauncher(args).app

import copy,csv,json,math
import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg
from isaaclab_tasks.utils import parse_env_cfg
from ambench.tasks.branch_harvesting.branch_harvesting_env import BranchHarvesting
from ambench.controllers.control_pipeline import ActionMode,ManipulatorDirectPipeline
from ambench.controllers.controller_cfg import ControllerOutput
from ambench.utils.camera_utils import compute_camera_quat_from_lookat
from ambench.branch_scene_geometry import FRUIT_BBOX_MIN_M,FRUIT_BBOX_MAX_M,PART_NAMES
from branch_xz_plan import PROTOCOL,check_plan,CAMERAS,outcome_tag,video_paths
from branch_xz_features import CLOSE_STEPS,force_features,collision_hit
from plan import ARM,ArmFK,URDF,DT,CONTACT_N,require,samples,digest,write_json

TASK="BranchHarvesting-Am-FAHexa-Abs-PID-Direct-v0"


class ProbePipeline(ManipulatorDirectPipeline):
    def process(self,actions):
        if not self.env.robot.is_fixed_base:return super().process(actions)
        zero=torch.zeros((self.env.num_envs,3),device=self.env.device)
        return self._command(ControllerOutput(force_b=zero,torque_b=zero),
                             self.env.robot_io.compute_gripper_targets(actions[:,-1]),actions[:,7:11])


class ProbeEnv(BranchHarvesting):
    def _get_success(self):
        success,criteria=super()._get_success()
        return torch.zeros_like(success),criteria


def make_camera(name,pos,target,height,width,focal):
    return CameraCfg(prim_path="/World/envs/env_.*/"+name,update_period=0.,
             height=height,width=width,data_types=["rgb"],
             spawn=sim_utils.PinholeCameraCfg(focal_length=focal,focus_distance=400.,
                     horizontal_aperture=20.955,clipping_range=(.01,100.)),
             offset=CameraCfg.OffsetCfg(pos=tuple(pos),
                     rot=compute_camera_quat_from_lookat(tuple(pos),tuple(target)),convention="ros"))


def create_env(case):
    cfg=parse_env_cfg(TASK,device=args.device,num_envs=1)
    cfg.robot_profile=copy.deepcopy(cfg.robot_profile)
    robot=cfg.robot_profile.robot
    robot.asset.spawn.articulation_props.fix_root_link=case["base_mode"]=="fixed"
    robot.asset.init_state.pos=tuple(case["base"])
    robot.asset.init_state.rot=(1.,0.,0.,0.)
    robot.asset.init_state.joint_pos.update(dict(zip(ARM,case["q0"])))
    robot.asset.init_state.joint_pos.update({"arm_lfinger_joint":.045,"arm_rfinger_joint":.045})
    if robot.multirotor.propeller_viz is not None:robot.multirotor.propeller_viz.enabled=False
    cfg.robot_profile.base_camera=None
    require(cfg.robot_profile.ee_camera is not None,"Missing wrist camera")
    f=np.asarray(case["fruit_root_m"])
    cfg.scene_camera_cfg=make_camera("scene_camera",(.70,-2.90,1.35),(1.55,0.,.85),720,1280,20.)
    cfg.branch_camera_cfg=make_camera("branch_camera",f+[-.18,-.48,.13],f+[.025,0.,.075],720,960,25.)
    cfg.num_rerenders_on_reset=1
    cfg.sim.render_interval=4*cfg.decimation
    cfg.robot_profile.control.class_type=ProbePipeline
    cfg.robot_profile.control.action_mode=ActionMode.ABSOLUTE_BASE_JOINTS
    cfg.robot_profile.control.ik=None
    cfg.action_space=12
    cfg.episode_length_s=30
    cfg.enable_saturation=True
    cfg.enable_aerodynamic_effects=False
    cfg.enable_wind_effect=False
    cfg.enable_action_noise=False
    cfg.enable_observation_noise=False
    cfg.action_noise_model=None
    cfg.observation_noise_model=None
    cfg.branch_fruit_root=tuple(case["fruit_root_m"])
    cfg.branch_stem_length_m=case["stem_length_m"]
    cfg.seed=case["seed"]
    env=ProbeEnv(cfg=cfg)
    require(bool(env.robot.is_fixed_base)==(case["base_mode"]=="fixed"),"Incorrect root topology")
    require(abs(env.dt-DT)<1e-7 and tuple(env.cfg.robot_profile.robot.arm_joint_names)==ARM,"Wrong dt/arm")
    require(env._strict_success and env._enable_gripper_contacts,"Strict/contact protocol inactive")
    return env


def array(value):
    return value.detach().cpu().numpy().astype(float)


def ang_deg(q1, q2):
    a = np.asarray(q1)/np.linalg.norm(q1)
    b = np.asarray(q2)/np.linalg.norm(q2)
    return math.degrees(2*math.acos(float(np.clip(abs(np.dot(a,b)),0,1))))


def put(row, name, value):
    for i,x in enumerate(np.asarray(value).ravel()):
        row[f"{name}_{i}"] = float(x)


def read_state(env, fk, q, base_ref, phase, t, grip, info):
    b = array(env.robot.data.body_link_state_w[0,env.base_link_idx])
    ee = array(env.robot.data.body_link_state_w[0,env.ee_link_idx])
    ee_tip = array(env.robot_io.compute_tool_tip_pos_w(
        env.robot.data.body_link_state_w[:,env.ee_link_idx])[0])
    p,r = fk.fk(q)
    p = p + base_ref
    wxyz = r.as_quat()[[3,0,1,2]]
    q_actual = array(env.robot.data.joint_pos[0,env.arm_joint_ids])
    lemon = array(env.lemon_object.data.root_pos_w[0])
    contacts = env._read_gripper_contacts()
    force = array(contacts["gripper_contact_force_n"][0])
    net = array(contacts["gripper_net_force_w"][0])
    output = env.control_output
    motors = None if output is None or output.motor_thrusts is None else array(output.motor_thrusts[0])
    limit = float(env.cfg.robot_profile.robot.multirotor.actuator.thrust_limits[1])
    row = {
        "t_s":t, "phase":phase, "gripper_cmd":grip,
        "base_pos_error_m":float(np.linalg.norm(b[:3]-base_ref)),
        "base_angle_error_deg":ang_deg(b[3:7],[1,0,0,0]),
        "ee_pos_error_m":float(np.linalg.norm(ee[:3]-p)),
        "ee_angle_error_deg":ang_deg(ee[3:7],wxyz),
        "joint_rmse_rad":float(np.sqrt(np.mean((q_actual-q)**2))),
        "tip_fruit_distance_m":float(np.linalg.norm(ee_tip-lemon)),
        "force_L_N":float(force[0]),"force_R_N":float(force[1]),
        "gripper_width_m":float(array(env.robot.data.joint_pos[0,env.gripper_joint_ids]).sum()),
        "motor_max_fraction":None if motors is None else float(np.max(motors)/limit),
        "motor_upper_sat_fraction":None if motors is None else float(np.mean(motors>=0.99*limit)),
        "motor_lower_sat_fraction":None if motors is None else float(np.mean(motors<=0.01*limit)),
        "valid_grasp":int(bool(info["success_criteria"]["lemon_grasped_and_detached"][0])),
    }
    for key,value in (("base_pos",b[:3]),("base_quat",b[3:7]),("base_lin_vel",b[7:10]),
                      ("base_ang_vel",b[10:13]),("ee_pos",ee[:3]),("ee_quat",ee[3:7]),
                      ("ee_ref_pos",p),("ee_ref_quat",wxyz),("tip_pos",ee_tip),
                      ("fruit_pos",lemon),("q_ref",q),("q_actual",q_actual),
                      ("net_contact",net),("base_ref",base_ref)):
        put(row,key,value)
    for i in range(6):
        row[f"motor_N_{i}"] = None if motors is None else float(motors[i])
    for k,v in row.items():
        if isinstance(v,(float,int)):
            require(math.isfinite(v), f"Nonfinite telemetry: {k}")
    return row


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))



from scipy.spatial.transform import Rotation
from grip_geometry import GripGeometry,FINGER_NAMES,JOINT_NAMES
from grip_control import CenterCorrection,contact_quality,accept


def collision_bounds(stage,body):
    """Measure the composed collision geometry in the actual rigid-link frame.

    For mesh colliders transform the real mesh vertices directly. This avoids
    an oversized rotated bounding box and stale/missing authored extents.
    Other collider types retain the USD relative-bound fallback.
    """
    from pxr import Gf,Usd,UsdGeom,UsdPhysics
    require(body.IsValid(),"Invalid rigid body")
    time=Usd.TimeCode.Default()
    xforms=UsdGeom.XformCache(time)
    body_inv=xforms.GetLocalToWorldTransform(body).GetInverse()
    scale=float(UsdGeom.GetStageMetersPerUnit(stage))
    require(np.isfinite(scale) and scale>0,"Invalid USD stage units")
    bounds=[];colliders=[]
    for prim in Usd.PrimRange(body,Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        colliders.append(str(prim.GetPath()))
        print("[COLLIDER]",prim.GetPath(),"type=",prim.GetTypeName(),
              "meters_per_unit=",scale,flush=True)
        if prim.IsA(UsdGeom.Mesh):
            points=UsdGeom.Mesh(prim).GetPointsAttr().Get(time)
            require(points is not None and len(points)>0,
                    f"No mesh vertices: {prim.GetPath()}")
            transform=xforms.GetLocalToWorldTransform(prim)*body_inv
            vertices=np.asarray([list(transform.Transform(Gf.Vec3d(float(v[0]),float(v[1]),float(v[2]))))
                                 for v in points],dtype=float)*scale
            require(np.isfinite(vertices).all(),f"Nonfinite geometry: {prim.GetPath()}")
            b=np.stack((vertices.min(axis=0),vertices.max(axis=0)))
        else:
            cache=UsdGeom.BBoxCache(time,
                  [UsdGeom.Tokens.default_,UsdGeom.Tokens.proxy,UsdGeom.Tokens.render,UsdGeom.Tokens.guide],
                  useExtentsHint=False)
            aligned=cache.ComputeRelativeBound(prim,body).ComputeAlignedRange()
            require(not aligned.IsEmpty(),f"Empty collider bounds: {prim.GetPath()}")
            b=np.asarray([list(aligned.GetMin()),list(aligned.GetMax())],dtype=float)*scale
        print("[COLLIDER BOUNDS m]",prim.GetPath(),b.tolist(),flush=True)
        bounds.append(b)
    require(bool(bounds),f"No collision geometry under {body.GetPath()}; found {colliders}")
    return np.array([np.min([b[0] for b in bounds],axis=0),np.max([b[1] for b in bounds],axis=0)])


def geometry_check(env,geom):
    from pxr import Usd,UsdPhysics
    stage=env.scene.stage
    root=stage.GetPrimAtPath("/World/envs/env_0/Robot")
    names=list(env.robot.body_names)
    print("[GEOMETRY START] robot body names:",names,flush=True)
    indices=[];metadata=[]
    for i,name in enumerate(FINGER_NAMES):
        require(names.count(name)==1,f"Cannot resolve actual rigid link {name}")
        indices.append(names.index(name))
        matches=[p for p in Usd.PrimRange(root) if p.GetName()==name and p.HasAPI(UsdPhysics.RigidBodyAPI)]
        require(len(matches)==1,f"Cannot resolve USD rigid link {name}")
        bounds=collision_bounds(stage,matches[0])
        print("[FINGER GEOMETRY]",name,"USD",bounds.tolist(),"URDF",geom.bounds[i].tolist(),flush=True)
        require(np.max(abs(bounds-geom.bounds[i]))<.006,
                f"USD/URDF finger collision geometry mismatch {name}: {bounds} vs {geom.bounds[i]}")
        metadata.append({"link":name,"usd_collision_bounds_local_m":bounds.tolist(),
                         "pad_local_m":geom.local[i].tolist()})
    fruit=stage.GetPrimAtPath("/World/envs/env_0/lemon/lemon_01")
    require(fruit.IsValid(),"Missing lemon rigid body")
    print("[FRUIT GEOMETRY START]",fruit.GetPath(),flush=True)
    fb=collision_bounds(stage,fruit)
    require(np.isfinite(fb).all() and np.all(fb[1]>fb[0]),"Invalid fruit geometry")
    return indices,fb.mean(axis=0),{"fingers":metadata,"fruit_collision_bounds_local_m":fb.tolist(),
                                    "fruit_bbox_center_local_m":fb.mean(axis=0).tolist(),
                                    "nominal_center_offset_m":geom.offset.tolist()}


def enrich(env,fk,geom,fingers,fruit_offset,row,q,q_cmd,base,shift,attempt,correction):
    ee=array(env.robot.data.body_link_state_w[0,env.ee_link_idx])
    R=Rotation.from_quat(ee[3:7][[1,2,3,0]])
    st=array(env.robot.data.body_link_state_w[0,fingers])
    pads,center=geom.actual(st)
    fruit=array(env.lemon_object.data.root_pos_w[0])
    fruit_q=array(env.lemon_object.data.root_quat_w[0])
    FR=Rotation.from_quat(fruit_q[[1,2,3,0]])
    fruit_center=fruit+FR.apply(fruit_offset)
    p,r=geom.nominal(fk,q);p+=base
    pos_ref=r.as_quat()[[3,0,1,2]]
    contacts=env._read_gripper_contacts()
    force=array(contacts["gripper_contact_force_w"][0]).reshape(2,3)
    q_actual=array(env.robot.data.joint_pos[0,env.arm_joint_ids])
    for key,val in (("pad_left",pads[0]),("pad_right",pads[1]),("grip_center",center),
                    ("grip_center_ref",p),("fruit_bbox_center",fruit_center),("fruit_quat",fruit_q),
                    ("fruit_relative_center",R.inv().apply(fruit_center-center)),
                    ("fruit_relative_quat",(R.inv()*FR).as_quat()),
                    ("filtered_force_L_w",force[0]),("filtered_force_R_w",force[1]),("q_cmd",q_cmd)):
        put(row,key,val)
    row.update({"attempt":attempt,"retry_shift_mm":shift,
        "grip_center_error_mm":float(1000*np.linalg.norm(center-p)),
        "grip_center_z_error_mm":float(1000*(center-p)[2]),
        "grip_center_fruit_z_mm":float(1000*(center-fruit_center)[2]),
        "grip_center_fruit_dist_mm":float(1000*np.linalg.norm(center-fruit_center)),
        "grip_pose_error_deg":ang_deg(ee[3:7],pos_ref),
        "force_balance":float(min(row["force_L_N"],row["force_R_N"])/max(row["force_L_N"],row["force_R_N"],1e-9)),
        "pad_gap_mm":float(1000*np.linalg.norm(pads[1]-pads[0])),
        "joint_command_rmse_rad":float(np.sqrt(np.mean((q_actual-q_cmd)**2))),
        "correction_norm_rad":float(np.linalg.norm(q_cmd-q)),
        "correction_limited":int(bool(correction and correction.limited))})
    return row


def vec(row,key,n=3):
    return np.array([row[f"{key}_{i}"] for i in range(n)])


def save_rows(path,rows):
    if not rows:return
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(path)



FPS=30
SKIP=4


class Videos:
    def __init__(self,folder,case):
        import imageio.v2 as imageio
        from PIL import Image,ImageDraw,ImageFont
        self.Image=Image;self.Draw=ImageDraw;self.font=ImageFont.load_default()
        self.case=case;self.writers={};self.count=0
        try:
            for name in CAMERAS:
                self.writers[name]=imageio.get_writer(str(folder/(name+".mp4")),fps=FPS,
                    codec="libx264",pixelformat="yuv420p",macro_block_size=16)
        except BaseException:
            self.close();raise

    def add(self,env,t,phase,fruit,forces=(0.,0.),anchor=0.,branch_force=0.):
        from ambench.recording.utils import capture_camera_frames
        frames=capture_camera_frames(env,0,list(CAMERAS),data_types=("rgb",))
        for name,w in self.writers.items():
            require(name in frames,f"Missing RGB stream {name}")
            rgb=np.asarray(frames[name])
            require(rgb.ndim==3 and rgb.shape[-1]==3 and rgb.dtype==np.uint8,"Bad RGB frame")
            im=self.Image.fromarray(rgb);d=self.Draw.Draw(im)
            lines=[f"XZ | {self.case['level']} x={self.case['depth_error_mm']:+d} z={self.case['height_from_bbox_center_mm']:+d} mm s{self.case['seed']}",
                   f"t={t:.3f}s {phase} | fruit z={fruit[2]:.3f}m",
                   f"L/R={forces[0]:.2f}/{forces[1]:.2f} N | anchor={anchor*1000:.1f}mm",
                   f"Robot-branch contact sum {branch_force:.2f} N"]
            d.rectangle((0,0,im.width,58),fill=(12,17,22))
            for i,line in enumerate(lines):d.text((5,3+13*i),line,fill="white",font=self.font)
            w.append_data(np.ascontiguousarray(im))
        self.count+=1

    def close(self):
        for w in self.writers.values():w.close()
        self.writers.clear()


def anchor_state(env):
    stem=env.branch_objects["Peduncle"]
    sp=array(stem.data.root_pos_w[0]);sq=array(stem.data.root_quat_w[0])
    fp=array(env.lemon_object.data.root_pos_w[0]);fq=array(env.lemon_object.data.root_quat_w[0])
    sa=sp+Rotation.from_quat(sq[[1,2,3,0]]).apply(env.attachment_metadata["stem_local_anchor_m"])
    fa=fp+Rotation.from_quat(fq[[1,2,3,0]]).apply(env.attachment_metadata["fruit_local_anchor_m"])
    return sa,fa,float(np.linalg.norm(sa-fa))


def run_case(env,fk,geom,case,folder,plan_sha,plan):
    fingers,fruit_offset,geo=geometry_check(env,geom)
    bounds=np.asarray(geo["fruit_collision_bounds_local_m"])
    require(np.max(abs(bounds-np.array([FRUIT_BBOX_MIN_M,FRUIT_BBOX_MAX_M])))<.001,
            f"Lemon asset geometry differs from the previously measured model: {bounds}")
    geo.update({"layout":env.branch_layout,"attachment":env.attachment_metadata,
                "robot_contact_filters":env.branch_contact_filters,
                "scene_has_wall":False})
    write_json(folder/"geometry.json",geo)
    base=np.asarray(case["base"]);q0=np.asarray(case["q0"])
    target=np.asarray(case["fruit_root_m"])
    env.reset(seed=case["seed"])
    b=array(env.robot.data.body_link_state_w[0,env.base_link_idx])
    q_actual=array(env.robot.data.joint_pos[0,env.arm_joint_ids])
    ee=array(env.robot.data.body_link_state_w[0,env.ee_link_idx])
    p,r=fk.fk(q0)
    require(np.linalg.norm(b[:3]-base)<.005 and ang_deg(b[3:7],[1,0,0,0])<1,"Robot reset mismatch")
    require(np.max(abs(q_actual-q0))<.005,"Initial arm mismatch")
    require(np.linalg.norm(ee[:3]-(base+p))<.01 and ang_deg(ee[3:7],r.as_quat()[[3,0,1,2]])<3,
            "URDF/USD frame mismatch")
    require(tuple(env.cfg.robot_profile.robot.gripper.joint_names)==JOINT_NAMES,"Wrong finger joint order")
    actual_pads,_=geom.actual(array(env.robot.data.body_link_state_w[0,fingers]))
    width_j=array(env.robot.data.joint_pos[0,env.gripper_joint_ids])
    local=geom.joint_origin+geom.local+geom.joint_axis*width_j[:,None]
    require(np.max(np.linalg.norm(actual_pads-(ee[:3]+Rotation.from_quat(ee[3:7][[1,2,3,0]]).apply(local)),axis=1))<.003,
            "Measured finger pose mismatch")
    limits=array(env.robot.data.soft_joint_pos_limits[0,env.arm_joint_ids])
    for seg in case["segments"]:
        knots=np.array(seg["knots"])
        require(np.all(knots>=limits[:,0]-1e-5) and np.all(knots<=limits[:,1]+1e-5),"Sim soft limits violated")
    correction=CenterCorrection(fk,geom,limits[:,0],limits[:,1],q0,"center_pose") if case["base_mode"]=="floating" else None
    fruit0=array(env.lemon_object.data.root_pos_w[0]);sa,fa,anchor0=anchor_state(env)
    guard=plan["settle_guard"]
    collision_guard=plan["collision_guard"]
    consecutive=0;collision_event=None
    valid_init=(np.linalg.norm(fruit0-target)<.003 and anchor0<.003
                and ang_deg(array(env.lemon_object.data.root_quat_w[0]),[1.,0.,0.,0.])<1.)
    part_init={name:array(obj.data.root_pos_w[0]) for name,obj in env.branch_objects.items()}
    for part in case["layout"]["parts"]:
        require(np.linalg.norm(part_init[part["name"]]-part["center_m"])<.001,"Branch body reset mismatch")
    rows=[];status="VALID" if valid_init else "INVALID_INIT"
    reason="ok" if valid_init else "reset_pose_or_anchor_mismatch"
    vid=Videos(folder,case)
    try:
        vid.add(env,0.,"reset",fruit0,anchor=anchor0)
        for i,(phase,q,grip) in enumerate(samples(case["segments"]),1):
            # Even a bad reset gets one diagnostic step and a trace, but no
            # motion or grasp is attempted. All valid scenes use the full path.
            require(app.is_running(),"Simulator stopped")
            if status=="INVALID_INIT" and phase!="settle":break
            if correction:
                b=array(env.robot.data.body_link_state_w[0,env.base_link_idx])
                q_cmd=correction.command(q,base,b[:3],b[3:7],phase)
            else:q_cmd=q
            action=torch.tensor(np.r_[base,[1,0,0,0],q_cmd,grip],dtype=torch.float32,device=env.device).unsqueeze(0)
            _,_,terminated,truncated,info=env.step(action)
            require(not bool(terminated[0]) and not bool(truncated[0]),"Unexpected autoreset")
            row=read_state(env,fk,q,base,phase,i*DT,grip,info)
            row=enrich(env,fk,geom,fingers,fruit_offset,row,q,q_cmd,base,0,0,correction)
            sa,fa,sep=anchor_state(env)
            put(row,"stem_anchor_w",sa);put(row,"fruit_anchor_w",fa)
            branch=env.branch_collision_forces()
            for name,v in branch.items():row["contact_robot_"+name+"_N"]=v
            branch_force=float(sum(branch.values()))
            fruit=vec(row,"fruit_pos")
            row.update({"anchor_separation_m":sep,
                 "branch_robot_force_sum_N":branch_force,
                 "branch_max_position_drift_m":max(float(np.linalg.norm(array(obj.data.root_pos_w[0])-part_init[name]))
                                                  for name,obj in env.branch_objects.items()),
                 "grip_center_fruit_x_mm":float(1000*(row["grip_center_0"]-row["fruit_bbox_center_0"])),
                 "fruit_root_displacement_m":float(np.linalg.norm(fruit-target))})
            require(all(np.isfinite(row[k]) for k in ("anchor_separation_m","branch_robot_force_sum_N",
                         "branch_max_position_drift_m","grip_center_fruit_x_mm")),"Invalid branch telemetry")
            rows.append(row)
            if phase=="settle" and (row["fruit_root_displacement_m"]>guard["fruit_displacement_m"]
                                     or sep>guard["anchor_separation_m"]
                                     or branch_force>guard["branch_robot_contact_N"]
                                     or max(row["force_L_N"],row["force_R_N"])>CONTACT_N):
                status="INVALID_INIT";reason="settle_displacement_or_collision"
            if phase!="settle" and status=="VALID":
                consecutive,hit=collision_hit(branch_force,consecutive,collision_guard)
                if hit:
                    status="COLLISION_ABORT"
                    collision_event={"t_s":i*DT,"phase":phase,"reason":hit,
                                     "branch_force_sum_N":branch_force,"consecutive_steps":consecutive}
                    print("[COLLISION ABORT]",case["id"],collision_event,flush=True)
            if i%SKIP==0 or status!="VALID":
                vid.add(env,i*DT,phase,fruit,(row["force_L_N"],row["force_R_N"]),sep,branch_force)
            if status!="VALID":break
    finally:
        vid.close()
    require(bool(rows),"Empty trajectory")
    save_rows(folder/"trajectory.csv",rows)
    require(max(r["branch_max_position_drift_m"] for r in rows)<.001,"Kinematic fixture moved")
    for name in CAMERAS:
        f=folder/(name+".mp4")
        require(f.is_file() and f.stat().st_size>0,f"Missing video {f}")
    meta={k:v for k,v in case.items() if k not in ("segments","q0")}
    result={**meta,"protocol":PROTOCOL,"plan_sha256":plan_sha,"status":status,
            "initialization_reason":reason,"reset_fruit_error_m":float(np.linalg.norm(fruit0-target)),
            "reset_anchor_separation_m":anchor0,"frames_per_camera":vid.count,
            "elapsed_s":rows[-1]["t_s"],
            "max_settle_fruit_displacement_m":max(r["fruit_root_displacement_m"] for r in rows if r["phase"]=="settle"),
            "max_settle_anchor_separation_m":max(r["anchor_separation_m"] for r in rows if r["phase"]=="settle"),
            "max_branch_robot_force_sum_N":max(r["branch_robot_force_sum_N"] for r in rows),
            "max_branch_position_drift_m":max(r["branch_max_position_drift_m"] for r in rows),
            "branch_contact_step_count":sum(r["branch_robot_force_sum_N"]>CONTACT_N for r in rows),
            "final_anchor_separation_m":rows[-1]["anchor_separation_m"],
            "attachment_separation_proxy":any(r["anchor_separation_m"]>.02 for r in rows),
            "joint_break_event_observed":None,
            "peak_force_L_N":max(r["force_L_N"] for r in rows),
            "peak_force_R_N":max(r["force_R_N"] for r in rows),
            "max_base_pos_error_m":max(r["base_pos_error_m"] for r in rows),
            "max_base_angle_error_deg":max(r["base_angle_error_deg"] for r in rows),
            "sim_fixed_base":bool(env.robot.is_fixed_base),
            "diagnostic_note":"Anchor separation is a detachment proxy, not a direct joint-break event. Filtered robot/branch contact is a sum of magnitudes of per-filter resultant normal forces."}
    align_rows=[r for r in rows if r["phase"]=="align"]
    close=[r for r in rows if r["phase"]=="close"]
    pull=[r for r in rows if r["phase"]=="pull"]
    retain=[r for r in rows if r["phase"]=="retain"]
    closure_complete=len(close)==CLOSE_STEPS
    pull_complete=len(pull)==round(1.5/DT) and len(retain)==round(1./DT)
    complete=status=="VALID"
    require(not complete or (closure_complete and pull_complete),"Valid trial did not execute full scan")
    valid=any(r["valid_grasp"] for r in rows)
    final_bilateral=bool(len(retain)>=round(.3/DT) and all(
        min(r["force_L_N"],r["force_R_N"])>CONTACT_N for r in retain[-round(.3/DT):]))
    pullback=float(1000*(target[0]-rows[-1]["fruit_pos_0"]))
    retained=bool(complete and valid and final_bilateral and pullback>=20.
                  and rows[-1]["anchor_separation_m"]>.02)
    # Aborts count as task noncompletion for the protocol, but the
    # unexecuted physical pull outcome is unknown, not a negative label.
    align=align_rows[-1] if len(align_rows)==round(.1/DT) else None
    motors=[r["motor_max_fraction"] for r in rows if r["motor_max_fraction"] is not None]
    max_rel_translation=None;max_rel_rotation=None
    bilateral=[r for r in close+pull+retain if min(r["force_L_N"],r["force_R_N"])>CONTACT_N]
    if bilateral:
        p0=vec(bilateral[0],"fruit_relative_center")
        R0=Rotation.from_quat(vec(bilateral[0],"fruit_relative_quat",4))
        max_rel_translation=max(float(1000*np.linalg.norm(vec(r,"fruit_relative_center")-p0)) for r in bilateral)
        max_rel_rotation=max(float(np.degrees((R0.inv()*Rotation.from_quat(vec(r,"fruit_relative_quat",4))).magnitude())) for r in bilateral)
    result.update({"valid_grasp":bool(valid) if status!="INVALID_INIT" else None,
                   "retained_grasp":retained if status!="INVALID_INIT" else None,
                   "physical_retention_label":retained if complete else None,
                   "closure_complete":closure_complete,"pull_complete":pull_complete,
                   "collision_abort":status=="COLLISION_ABORT","collision_event":collision_event,
                   "final_bilateral":final_bilateral if complete else None,
                   "final_fruit_pullback_mm":pullback,
                   "first_contact_quality":contact_quality(close) if closure_complete else None,
                   "observable_closure_features":force_features(close) if closure_complete else None,
                   "max_relative_translation_mm_during_bilateral":max_rel_translation,
                   "max_relative_rotation_deg_during_bilateral":max_rel_rotation,
                   "max_motor_fraction":max(motors) if motors else None,
                   "motor_upper_sat_steps":sum((r["motor_upper_sat_fraction"] or 0)>0 for r in rows),
                   "first_close_center_fruit_x_mm":None if align is None else align["grip_center_fruit_x_mm"],
                   "first_close_center_fruit_z_mm":None if align is None else align["grip_center_fruit_z_mm"],
                   "first_close_center_error_mm":None if align is None else align["grip_center_error_mm"],
                   "first_close_pose_error_deg":None if align is None else align["grip_pose_error_deg"],
                   "preclosure_anchor_separation_m":None if align is None else align["anchor_separation_m"],
                   "peak_peduncle_robot_force_N":max(r["contact_robot_Peduncle_N"] for r in rows),
                   "peak_main_branch_robot_force_N":max(r["contact_robot_BranchMain_N"] for r in rows),
                   "peak_lateral_branch_robot_force_N":max(r["contact_robot_BranchLateral_N"] for r in rows)})
    result["video_tag"]=outcome_tag(status,result["retained_grasp"])
    result["video_files"]=video_paths(case["id"],status,result["retained_grasp"])
    # Each camera writer has closed before publication. Move, don't duplicate,
    # full videos into user-friendly outcome directories. On a crashed case
    # without summary, its own stale labelled files are removed before rerun.
    root=folder.parent.parent
    for name,relative in result["video_files"].items():
        dst=root/relative
        dst.parent.mkdir(parents=True,exist_ok=True)
        (folder/(name+".mp4")).replace(dst)
        require(dst.is_file() and dst.stat().st_size>0,f"Missing labelled video {dst}")
    write_json(folder/"summary.json",result)
    print("[XZ RESULT]",case["id"],status,result["video_tag"],
          "grasp=",result["valid_grasp"],"retained=",result["retained_grasp"],
          "anchor_sep_m=",result["final_anchor_separation_m"],
          "branch_contact_N=",result["max_branch_robot_force_sum_N"],flush=True)


def main():
    plan=check_plan(args.plan)
    case=next((c for c in plan["cases"] if c["id"]==args.case),None)
    require(case is not None,"Unknown case")
    folder=args.plan.parent/"trials"/case["id"]
    folder.mkdir(parents=True,exist_ok=True)
    env=None
    try:
        require(not (folder/"summary.json").exists(),"Refusing to overwrite completed trial")
        (folder/"failure.txt").unlink(missing_ok=True)
        root=args.plan.parent
        # Remove only the exact filenames belonging to this uncompleted case.
        for status,retained in (("VALID",True),("VALID",False),("COLLISION_ABORT",False),("INVALID_INIT",None)):
            for relative in video_paths(case["id"],status,retained).values():
                (root/relative).unlink(missing_ok=True)
        for name in CAMERAS:(folder/(name+".mp4")).unlink(missing_ok=True)
        print("[XZ ENV CREATE]",case["id"],flush=True)
        env=create_env(case)
        print("[BRANCH ENV READY]",case["id"],flush=True)
        fk=ArmFK();geom=GripGeometry()
        with torch.inference_mode():run_case(env,fk,geom,case,folder,digest(args.plan),plan)
    except BaseException:
        detail=traceback.format_exc()
        print("[FATAL BRANCH]",detail,file=sys.stderr,flush=True)
        (folder/"failure.txt").write_text(detail)
        raise
    finally:
        if env is not None:env.close()


if __name__=="__main__":
    try:main()
    except BaseException:
        folder=args.plan.parent/"trials"/args.case
        folder.mkdir(parents=True,exist_ok=True)
        if not (folder/"failure.txt").exists():
            detail=traceback.format_exc()
            print("[FATAL BRANCH]",detail,file=sys.stderr,flush=True)
            (folder/"failure.txt").write_text(detail)
        raise
    finally:app.close()
