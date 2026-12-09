#!/usr/bin/env python3
"""Run CBAG response calibration and belief-guided grasp evaluation."""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--plan", type=Path, required=True)
parser.add_argument("--group",required=True,choices=[a+"-"+b for a in ("near","far")
    for b in ("center_probe","center_pose","center_retry","center_frozen","center_agent")])
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
os.environ.update({"AMBENCH_LEMON_CONTACT_MODEL": "compliant",
                   "AMBENCH_LEMON_CONTACT_STIFFNESS": "5000",
                   "AMBENCH_LEMON_CONTACT_DAMPING": "10",
                   "AMBENCH_GRIPPER_CONTACTS": "1",
                   "AMBENCH_STRICT_SUCCESS": "1",
                   "AMBENCH_STABLE_GRASP_S": "0.3"})
args.enable_cameras = False
app = AppLauncher(args).app

# Import simulator-dependent packages only after AppLauncher.
import copy
import csv
import json
import math
import numpy as np
import torch
from isaaclab_tasks.utils import parse_env_cfg
from ambench.controllers.control_pipeline import ActionMode, ManipulatorDirectPipeline
from ambench.controllers.controller_cfg import ControllerOutput
from ambench.tasks.lemon_harvesting.lemon_harvesting_env import LemonHarvesting
from ambench.tasks.lemon_harvesting.lemon_harvesting_events import randomize_wall_fruit_attachments
import ambench.tasks  # noqa: F401
from plan import (ARM, ArmFK, URDF, DT, FRUIT_X, FRUIT_Z, REACH_M,
                  REACH_DEG, CONTACT_N, digest, require, samples, write_json)

TASK = "LemonHarvesting-Am-FAHexa-Abs-PID-Direct-v0"


def deterministic_fruit(env, env_ids, pos_range, min_sep_yz, break_force, break_torque):
    z = getattr(env, "probe_fruit_z", FRUIT_Z)
    randomize_wall_fruit_attachments(env, env_ids,
        pos_range={"x": (FRUIT_X, FRUIT_X), "y": (0.0,0.0), "z": (z,z)},
        min_sep_yz=min_sep_yz, break_force=break_force, break_torque=break_torque)


class ProbePipeline(ManipulatorDirectPipeline):
    """Same joint position drives; floating PID versus physical fixed support."""
    def process(self, actions):
        if not self.env.robot.is_fixed_base:
            return super().process(actions)
        # A genuine physical fixed root supplies support. No artificial flight force,
        # torque, or pose overwrite is applied to this baseline.
        zero = torch.zeros((self.env.num_envs,3), device=self.env.device)
        return self._command(ControllerOutput(force_b=zero, torque_b=zero),
                             self.env.robot_io.compute_gripper_targets(actions[:, -1]),
                             actions[:, 7:11])


class ProbeEnv(LemonHarvesting):
    """Keep full AM-Bench grasp criteria but do not terminate on delivery."""
    def _get_success(self):
        success, criteria = super()._get_success()
        return torch.zeros_like(success), criteria


def array(value):
    return value.detach().cpu().numpy().astype(float)


def ang_deg(q1, q2):
    a = np.asarray(q1)/np.linalg.norm(q1)
    b = np.asarray(q2)/np.linalg.norm(q2)
    return math.degrees(2*math.acos(float(np.clip(abs(np.dot(a,b)),0,1))))


def create_env(case):
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=1)
    cfg.robot_profile = copy.deepcopy(cfg.robot_profile)
    robot = cfg.robot_profile.robot
    robot.asset.spawn.articulation_props.fix_root_link = case["base_mode"] == "fixed"
    robot.asset.init_state.pos = tuple(case["base"])
    robot.asset.init_state.rot = (1.0,0.0,0.0,0.0)
    robot.asset.init_state.joint_pos.update(dict(zip(ARM,case["q0"])))
    robot.asset.init_state.joint_pos.update({"arm_lfinger_joint":0.045,"arm_rfinger_joint":0.045})
    if robot.multirotor.propeller_viz is not None:
        robot.multirotor.propeller_viz.enabled = False
    cfg.robot_profile.ee_camera = None
    cfg.robot_profile.base_camera = None
    cfg.scene_camera_cfg = None
    cfg.robot_profile.control.class_type = ProbePipeline
    cfg.robot_profile.control.action_mode = ActionMode.ABSOLUTE_BASE_JOINTS
    cfg.robot_profile.control.ik = None
    cfg.action_space = 12
    cfg.episode_length_s = 30
    cfg.enable_saturation = True
    cfg.enable_aerodynamic_effects = False
    cfg.enable_wind_effect = False
    cfg.enable_action_noise = False
    cfg.enable_observation_noise = False
    cfg.action_noise_model = None
    cfg.observation_noise_model = None
    cfg.max_limes_in_scene = 0
    cfg.lime_object_cfgs = []
    cfg.events.randomize_lemon_lime_on_wall.func = deterministic_fruit
    cfg.seed = case["seed"]
    env = ProbeEnv(cfg=cfg)
    require(bool(env.robot.is_fixed_base) == (case["base_mode"] == "fixed"),
            "PhysX root topology does not match requested fixed/floating condition")
    require(abs(env.dt-DT)<1e-7, f"Wrong timestep {env.dt}")
    require(tuple(env.cfg.robot_profile.robot.arm_joint_names)==ARM, "Wrong arm order")
    require(env._strict_success and env._enable_gripper_contacts, "Strict/contact protocol inactive")
    return env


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
from agent_plan import PROTOCOL,check_plan
from agent_policy import CBAGSupervisor,Observation
from correction_v3 import VerticalCorrection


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


def run_case(env,fk,geom,fingers,fruit_offset,case,folder,plan_sha,gate,response_model):
    folder.mkdir(parents=True,exist_ok=True)
    summary=folder/"summary.json"
    if summary.exists():
        old=json.loads(summary.read_text())
        require(old["plan_sha256"]==plan_sha and old["id"]==case["id"],"Result identity mismatch")
        if old["status"]=="VALID":require((folder/"trajectory.csv").is_file(),"Missing trajectory")
        print("[SKIP]",case["id"],flush=True);return
    base=np.array(case["base"]);q0=np.array(case["q0"])
    target=np.array([FRUIT_X,0,case["fruit_z"]])
    limits=array(env.robot.data.soft_joint_pos_limits[0,env.arm_joint_ids])
    all_segments=[case["segments"],*case["pulls"].values(),*case["aborts"].values(),
                  list(case["shift_paths"].values())]
    for end in case["retry_ends"].values():all_segments.extend((end["arrive"],end["depart"]))
    for segs in all_segments:
        for seg in segs:
            knots=np.array(seg["knots"])
            require(np.all(knots>=limits[:,0]-1e-5) and np.all(knots<=limits[:,1]+1e-5),"Sim soft limits violated")
    mode=case["control_mode"]
    init_attempts=[]
    # Keep reset guard separate from task outcomes; same rule for every mode.
    for reset_try in range(3):
        env.probe_fruit_z=case["fruit_z"]
        env.reset(seed=case["seed"])
        b=array(env.robot.data.body_link_state_w[0,env.base_link_idx])
        q_actual=array(env.robot.data.joint_pos[0,env.arm_joint_ids])
        initial_fruit=array(env.lemon_object.data.root_pos_w[0])
        ee=array(env.robot.data.body_link_state_w[0,env.ee_link_idx])
        p,r=fk.fk(q0)
        require(np.linalg.norm(b[:3]-base)<.005 and ang_deg(b[3:7],[1,0,0,0])<1,"Robot reset mismatch")
        require(np.max(abs(q_actual-q0))<.005,"Initial arm mismatch")
        require(np.linalg.norm(ee[:3]-(base+p))<.01 and ang_deg(ee[3:7],r.as_quat()[[3,0,1,2]])<3,"URDF/USD frame mismatch")
        st=array(env.robot.data.body_link_state_w[0,fingers])
        actual_pads,actual_center=geom.actual(st)
        # Independent runtime check of the measured pad reference using the
        # two prismatic joint positions and the actual ee link transform.
        width_j=array(env.robot.data.joint_pos[0,env.gripper_joint_ids])
        R=Rotation.from_quat(ee[3:7][[1,2,3,0]])
        local=geom.joint_origin+geom.local+geom.joint_axis*width_j[:,None]
        expected_pads=ee[:3]+R.apply(local)
        require(np.max(np.linalg.norm(actual_pads-expected_pads,axis=1))<.003,
                f"Actual finger geometry frame mismatch {actual_pads} vs {expected_pads}")
        if mode=="dynamic_z":
            correction=VerticalCorrection(fk,limits[:,0],limits[:,1],q0,"dynamic")
        elif mode.startswith("center"):
            correction=CenterCorrection(fk,geom,limits[:,0],limits[:,1],q0,
                                         "center_z" if mode=="center_z" else "center_pose")
        else:correction=None
        rows=[];clock=0;shift=0;attempt=0

        def execute(segs,guard=False):
            nonlocal clock
            out=[]
            for phase,q,grip in samples(segs):
                require(app.is_running(),"Simulator stopped")
                q_cmd=q
                if correction:
                    b=array(env.robot.data.body_link_state_w[0,env.base_link_idx])
                    q_cmd=correction.command(q,base,b[:3],b[3:7],phase)
                action=torch.tensor(np.r_[base,[1,0,0,0],q_cmd,grip],dtype=torch.float32,
                                    device=env.device).unsqueeze(0)
                _,_,terminated,truncated,info=env.step(action)
                require(not bool(terminated[0]) and not bool(truncated[0]),"Unexpected autoreset")
                clock+=1
                row=read_state(env,fk,q,base,phase,clock*DT,grip,info)
                row=enrich(env,fk,geom,fingers,fruit_offset,row,q,q_cmd,base,shift,attempt,correction)
                rows.append(row);out.append(row)
                if guard and (np.linalg.norm(vec(row,"fruit_pos")-target)>.02 or
                              max(row["force_L_N"],row["force_R_N"])>CONTACT_N):
                    return out,False
            return out,True
        if np.linalg.norm(initial_fruit-target)>=.003:
            good=False;why="reset_pose_mismatch"
        else:
            _,good=execute(case["segments"][:1],guard=True)
            why="settle_displacement_or_contact" if not good else "ok"
        init_attempts.append({"attempt":reset_try+1,"status":why,
                              "reset_error_m":float(np.linalg.norm(initial_fruit-target)),
                              "last_time_s":clock*DT,"last_fruit_pos_m":vec(rows[-1],"fruit_pos").tolist() if rows else initial_fruit.tolist()})
        if good:break
        save_rows(folder/f"invalid_init_{reset_try+1}.csv",rows)
        print("[INIT REJECT]",case["id"],init_attempts[-1],flush=True)
    meta={k:v for k,v in case.items() if k not in ("q0","segments","retry_ends","shift_paths","pulls","aborts")}
    meta.update({"protocol":PROTOCOL,"plan_sha256":plan_sha,"init_attempts":init_attempts,
                 "sim_fixed_base":bool(env.robot.is_fixed_base)})
    if not good:
        write_json(summary,{**meta,"status":"INVALID_INIT"})
        print("[INVALID_INIT]",case["id"],flush=True);return

    # The first grasp remains the original scripted nominal reference.
    # Supervisor owns only the recovery phases; flight PID stays active.
    close_rows,_=execute(case["segments"][1:])
    first_align=[r for r in close_rows if r["phase"]=="align"][-1]
    center0=float(first_align["grip_center_2"])
    gates=[];decisions=[]
    agent=CBAGSupervisor(response_model,gate,
          "active" if mode=="center_agent" else "frozen") if mode in ("center_agent","center_frozen") else None

    def assess(batch):
        quality=contact_quality([r for r in batch if r["phase"]=="close"])
        align=[r for r in batch if r["phase"]=="align"][-1]
        measured=float(align["grip_center_2"])
        q={"attempt":attempt,"shift_mm":shift,"quality":quality,"accepted":accept(quality,gate),
           "t_s":clock*DT,"measured_center_shift_mm":1000*(measured-center0),
           "center_fruit_z_mm":align["grip_center_fruit_z_mm"]}
        gates.append(q)
        if agent is not None:
            # IMPORTANT: send only measured relative center motion and contact
            # telemetry. Never send diagnostic fruit geometry or scenario bias.
            agent.observe(Observation(int(shift),q["measured_center_shift_mm"],dict(quality)))

    def regrasp(next_shift):
        nonlocal shift,attempt
        prev=shift;shift=int(next_shift);attempt+=1
        path=case["shift_paths"][f"{prev}:{shift}"]
        segs=[*case["retry_ends"][str(prev)]["depart"],path,*case["retry_ends"][str(shift)]["arrive"]]
        batch,_=execute(segs)
        assess(batch)

    assess(close_rows)
    if mode=="center_probe":
        # Calibration intervention is unconditional; even zero-shift repeats
        # the same open/retreat/approach/close sequence. No gate-based abort.
        decisions.append({"state":"ASSESS","action":"PROBE","shift_mm":case["forced_shift_mm"],
                          "reason":"offline_forced_response_scan","attempt":0})
        regrasp(case["forced_shift_mm"])
        pull_executed=True
        decisions.append({"state":"ASSESS","action":"PULL","reason":"forced_response_label","attempt":attempt})
    elif mode=="center_pose":
        pull_executed=True
        decisions.append({"state":"ASSESS","action":"PULL","reason":"ungated_baseline","attempt":0})
    elif mode=="center_retry":
        for next_shift in case["retry_schedule_mm"]:
            if gates[-1]["accepted"]:break
            decisions.append({"state":"ASSESS","action":"PROBE","shift_mm":next_shift,
                              "reason":"fixed_12mm_schedule","attempt":attempt})
            regrasp(next_shift)
        pull_executed=bool(gates[-1]["accepted"])
        decisions.append({"state":"ASSESS","action":"PULL" if pull_executed else "ABORT",
                          "reason":"shared_frozen_gate","attempt":attempt})
    else:
        require(agent is not None,"Unknown agent mode")
        while True:
            feasible=[s for s in case["candidate_shifts_mm"] if f"{shift}:{s}" in case["shift_paths"]]
            decision=agent.decide(feasible);decisions.append(decision)
            print("[CBAG DECISION]",case["method_label"],case["id"],decision["action"],decision.get("shift_mm"),
                  "entropy=",decision["belief_entropy_nats"],flush=True)
            if decision["action"]!="PROBE":
                pull_executed=decision["action"]=="PULL";break
            regrasp(decision["shift_mm"])
    execute(case["pulls"][str(shift)] if pull_executed else case["aborts"][str(shift)])
    if case["base_mode"]=="fixed":
        require(max(r["base_pos_error_m"] for r in rows)<.002 and
                max(r["base_angle_error_deg"] for r in rows)<.5,"Fixed root moved")
    valid=any(r["valid_grasp"] for r in rows)
    final=rows[-round(.3/DT):]
    final_bilateral=all(min(r["force_L_N"],r["force_R_N"])>CONTACT_N for r in final)
    final_pullback=float(1000*(target[0]-rows[-1]["fruit_pos_0"]))
    retained=bool(valid and pull_executed and final_bilateral and final_pullback>=20.)
    align=[r for r in rows if r["phase"]=="align"][-1]
    post=[r for r in rows if r["attempt"]==attempt and r["phase"] in ("close","pull","retain","abort_hold")]
    bilateral=[r for r in post if min(r["force_L_N"],r["force_R_N"])>CONTACT_N]
    if bilateral:
        anchor=vec(bilateral[0],"fruit_relative_center")
        R0=Rotation.from_quat(vec(bilateral[0],"fruit_relative_quat",4))
        drift=max(float(1000*np.linalg.norm(vec(r,"fruit_relative_center")-anchor)) for r in bilateral)
        rotation=max(float(np.degrees((R0.inv()*Rotation.from_quat(vec(r,"fruit_relative_quat",4))).magnitude())) for r in bilateral)
    else:drift=rotation=None
    result={**meta,"status":"VALID","valid_grasp":bool(valid),
            "retained_grasp":retained,"pull_executed":bool(pull_executed),
            "first_contact_quality":gates[0]["quality"],"last_contact_quality":gates[-1]["quality"],
            "attempts":gates,"supervisor_decisions":decisions,"retry_count":attempt,"final_shift_mm":shift,
            "first_close_center_error_mm":first_align["grip_center_error_mm"],
            "first_close_abs_center_z_mm":abs(first_align["grip_center_z_error_mm"]),
            "first_close_center_fruit_z_mm":first_align["grip_center_fruit_z_mm"],
            "first_close_pose_error_deg":first_align["grip_pose_error_deg"],
            "last_close_center_error_mm":align["grip_center_error_mm"],
            "last_close_center_fruit_z_mm":align["grip_center_fruit_z_mm"],
            "bilateral_established":bool(bilateral),"final_bilateral":bool(final_bilateral),
            "final_fruit_pullback_mm":final_pullback,
            "max_relative_translation_mm_during_final_bilateral":drift,
            "max_relative_rotation_deg_during_final_bilateral":rotation,
            "elapsed_s":clock*DT,
            "peak_force_L_N":max(r["force_L_N"] for r in rows),
            "peak_force_R_N":max(r["force_R_N"] for r in rows)}
    save_rows(folder/"trajectory.csv",rows)
    write_json(summary,result)
    print("[RESULT]",case["id"],f"grasp={valid} retained={retained} retries={attempt}",
          f"gate={gates[-1]['accepted']} shift={shift}",flush=True)


def record_failure():
    """Flush the actual Python error before Isaac's cleanup can exit the process."""
    detail=traceback.format_exc()
    print("[FATAL GRIP RUN]",args.group,detail,file=sys.stderr,flush=True)
    try:
        logdir=args.plan.parent/"logs"
        logdir.mkdir(parents=True,exist_ok=True)
        (logdir/(args.group+"-failure.txt")).write_text(detail)
    except Exception as e:
        print("[FAILURE LOG ERROR]",repr(e),file=sys.stderr,flush=True)


def main():
    logdir=args.plan.parent/"logs"
    logdir.mkdir(parents=True,exist_ok=True)
    marker=logdir/(args.group+"-complete.json")
    marker.unlink(missing_ok=True)
    (logdir/(args.group+"-failure.txt")).unlink(missing_ok=True)
    env=None
    try:
        plan=check_plan(json.loads(args.plan.read_text()))
        cases=[c for c in plan["cases"] if c["group"]==args.group]
        require(bool(cases),"Empty group")
        require(all(c["base"]==cases[0]["base"] and c["q0"]==cases[0]["q0"]
                    and c["base_mode"]==cases[0]["base_mode"] for c in cases),"Mixed initial configuration")
        fk=ArmFK();geom=GripGeometry()
        require(plan["geometry"]==geom.meta,"Finger mesh changed")
        plan_sha=digest(args.plan)
        print("[ENV CREATE]",args.group,"cases=",len(cases),flush=True)
        env=create_env(cases[0])
        print("[ENV READY] checking gripper joint names",flush=True)
        require(tuple(env.cfg.robot_profile.robot.gripper.joint_names)==JOINT_NAMES,"Unexpected gripper joint order")
        fingers,fruit_offset,geo=geometry_check(env,geom)
        write_json(logdir/(args.group+"-geometry.json"),geo)
        print("[GEOMETRY]",geo,flush=True)
        with torch.inference_mode():
            for c in cases:
                print("[CASE START]",c["id"],flush=True)
                run_case(env,fk,geom,fingers,fruit_offset,c,args.plan.parent/"trials"/c["id"],plan_sha,plan["gate"],plan["response_model"])
        # Save before closing the simulator. The shell verifies both this
        # marker and every summary, even when Kit exits with status zero.
        write_json(marker,{"group":args.group,"plan_sha256":plan_sha,"case_count":len(cases)})
        print("[GROUP COMPLETE]",args.group,len(cases),flush=True)
    except BaseException:
        record_failure()
        raise
    finally:
        if env is not None:
            env.close()


if __name__=="__main__":
    try:
        main()
    except BaseException:
        # Handles cleanup exceptions too; main records the primary error.
        failure=args.plan.parent/"logs"/(args.group+"-failure.txt")
        if not failure.exists():record_failure()
        raise
    finally:
        app.close()
