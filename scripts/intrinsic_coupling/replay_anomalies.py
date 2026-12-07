#!/usr/bin/env python3
"""Diagnostic rerender of archived v3 anomaly cases; original runner is unchanged."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--plan", type=Path, required=True)
parser.add_argument("--group",required=True,choices=[a+"-"+b for a in ("near","far") for b in ("fixed","floating")])
parser.add_argument("--out",type=Path,required=True)
parser.add_argument("--history",action="store_true",help="Replay original group prefix, not just selected cases")
parser.add_argument("--scene-only",action="store_true",help="Disable wrist camera")
parser.add_argument("--case",action="append",default=[],help="Optional specific archived case ID(s), within this group")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
os.environ.update({"AMBENCH_LEMON_CONTACT_MODEL": "compliant",
                   "AMBENCH_LEMON_CONTACT_STIFFNESS": "5000",
                   "AMBENCH_LEMON_CONTACT_DAMPING": "10",
                   "AMBENCH_GRIPPER_CONTACTS": "1",
                   "AMBENCH_STRICT_SUCCESS": "1",
                   "AMBENCH_STABLE_GRASP_S": "0.3"})
args.enable_cameras = True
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
    from isaaclab.sensors import CameraCfg
    import isaaclab.sim as sim_utils
    from ambench.utils.camera_utils import compute_camera_quat_from_lookat
    if args.scene_only:
        cfg.robot_profile.ee_camera = None
    else:
        require(cfg.robot_profile.ee_camera is not None,"Original task lacks wrist camera; use --scene-only")
    cfg.robot_profile.base_camera = None
    camera_pos=(0.7,-2.9,1.35)
    target=(1.5,0.0,0.80)
    cfg.scene_camera_cfg = CameraCfg(
        prim_path="/World/envs/env_.*/scene_camera",update_period=0.0,
        height=960,width=1280,data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=20.0,focus_distance=400.0,
                horizontal_aperture=20.955,clipping_range=(0.01,100.0)),
        offset=CameraCfg.OffsetCfg(pos=camera_pos,
            rot=compute_camera_quat_from_lookat(camera_pos,target),convention="ros"))
    # Match the established AM-Bench camera recording recipe. No extra physics steps.
    if hasattr(cfg,"num_rerenders_on_reset"):
        cfg.num_rerenders_on_reset=1
    cfg.sim.render_interval=cfg.decimation*4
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


def summarize(rows, case, start_fruit):
    active = [r for r in rows if r["phase"]!="settle"]
    settled = [r for r in rows if r["phase"]=="settle"][-1]
    close = [r for r in rows if r["phase"]=="align"]
    both = [min(r["force_L_N"],r["force_R_N"])>CONTACT_N for r in active]
    streak = longest = 0
    for flag in both:
        streak = streak+1 if flag else 0
        longest = max(streak,longest)
    motors = [r for r in active if r["motor_max_fraction"] is not None]
    result = {k:v for k,v in case.items() if k not in ("segments","q0")}
    result.update({
        "frames":len(rows),
        "settle_base_error_m":settled["base_pos_error_m"],
        "base_pos_peak_m":max(r["base_pos_error_m"] for r in active),
        "base_pos_rms_m":rms([r["base_pos_error_m"] for r in active]),
        "base_angle_peak_deg":max(r["base_angle_error_deg"] for r in active),
        "base_angle_rms_deg":rms([r["base_angle_error_deg"] for r in active]),
        "ee_pos_rms_m":rms([r["ee_pos_error_m"] for r in active]),
        "joint_tracking_rms_rad":rms([r["joint_rmse_rad"] for r in active]),
        "motor_peak_fraction":max((r["motor_max_fraction"] for r in motors),default=None),
        "upper_saturation_fraction":float(np.mean([r["motor_upper_sat_fraction"] for r in motors])) if motors else None,
        "lower_saturation_fraction":float(np.mean([r["motor_lower_sat_fraction"] for r in motors])) if motors else None,
        "peak_force_L_N":max(r["force_L_N"] for r in active),
        "peak_force_R_N":max(r["force_R_N"] for r in active),
        "longest_bilateral_s":longest*DT,
        "min_tip_fruit_distance_m":min(r["tip_fruit_distance_m"] for r in active),
        "max_fruit_displacement_m":max(float(np.linalg.norm(
            np.array([r[f"fruit_pos_{i}"] for i in range(3)])-start_fruit)) for r in active),
        "valid_grasp":any(r["valid_grasp"] for r in rows),
    })
    if close:
        last = close[-1]
        reached = last["ee_pos_error_m"]<=REACH_M and last["ee_angle_error_deg"]<=REACH_DEG
        result.update({"close_pos_error_m":last["ee_pos_error_m"],
                       "close_angle_error_deg":last["ee_angle_error_deg"],
                       "reach_at_close":bool(reached),
                       "reach_during_align":any(r["ee_pos_error_m"]<=REACH_M and
                                               r["ee_angle_error_deg"]<=REACH_DEG for r in close)})
    return result



# Targets were identified from the user's original fine-wide trial_summary.csv.
ANOMALIES=(
    "g3-near-fixed-slow-z-34-s6101",
    "g3-near-fixed-slow-z-42-s6101",
    "g3-near-fixed-fast-z+16-s6101",
    "g3-far-fixed-slow-z-24-s6100",
    "g3-far-fixed-fast-z-36-s6100",
)
FPS=30
SKIP=4


def read_archive(case):
    folder=args.plan.parent/"trials"/case["id"]
    summary=json.loads((folder/"summary.json").read_text())
    require(summary["id"]==case["id"] and summary["plan_sha256"]==digest(args.plan),
            f"Archived result identity mismatch: {folder}")
    with (folder/"trajectory.csv").open(newline="") as f:
        original=list(csv.DictReader(f))
    require(bool(original),"Empty archived trajectory")
    # Convert only the fields consumed by the diagnostic functions.
    keys=("t_s","fruit_pos_0","fruit_pos_1","fruit_pos_2","tip_pos_0","tip_pos_1","tip_pos_2",
          "force_L_N","force_R_N","gripper_width_m","tip_fruit_distance_m")
    rows=[{"phase":r["phase"],**{k:float(r[k]) for k in keys}} for r in original]
    require(all(abs(r["t_s"]-(i+1)*DT)<1e-6 for i,r in enumerate(rows)),"Archived timestamps mismatch")
    return summary,rows


def first_event(rows,predicate):
    for r in rows:
        if predicate(r):
            return {"t_s":float(r["t_s"]),"phase":r["phase"],
                    "fruit_z_m":float(r["fruit_pos_2"]),"force_L_N":float(r["force_L_N"]),
                    "force_R_N":float(r["force_R_N"])}
    return None


def event_summary(rows,case):
    target=np.array([FRUIT_X,0.0,case["fruit_z"]])
    pre=[r for r in rows if r["phase"] in ("reset","settle","prepare","approach","align")]
    require(bool(pre),"Missing preclosure frames")
    def disp(r):
        return float(np.linalg.norm(np.array([r[f"fruit_pos_{i}"] for i in range(3)])-target))
    return {
        "first_preclosure_displacement_gt20mm":first_event(pre,lambda r:disp(r)>.02),
        "first_preclosure_drop_gt100mm":first_event(pre,lambda r:r["fruit_pos_2"]<target[2]-.10),
        "first_detected_finger_contact":first_event(rows,lambda r:max(r["force_L_N"],r["force_R_N"])>CONTACT_N),
        "first_detected_bilateral_contact":first_event(rows,lambda r:min(r["force_L_N"],r["force_R_N"])>CONTACT_N),
        "max_preclosure_displacement_m":max(disp(r) for r in pre),
        "min_preclosure_fruit_z_m":min(r["fruit_pos_2"] for r in pre),
        "last_preclosure_fruit_z_m":pre[-1]["fruit_pos_2"],
    }


class VideoCapture:
    """Stream actual Isaac camera RGB frames, with timestamp and telemetry overlay."""
    def __init__(self,folder,case,original):
        import imageio.v2 as imageio
        from PIL import Image,ImageDraw,ImageFont
        self.image=Image
        self.draw=ImageDraw
        self.font=ImageFont
        self.folder=folder
        self.case=case
        self.original=original
        self.writers={}
        self.count=0
        names=("scene_camera",) if args.scene_only else ("scene_camera","ee_camera")
        self.names=names
        try:
            for name in names:
                self.writers[name]=imageio.get_writer(
                    str(folder/(name+".mp4")),fps=FPS,codec="libx264",
                    pixelformat="yuv420p",macro_block_size=16)
        except Exception:
            self.close()
            raise

    def add(self,env,t,phase,fruit_z,force_l=0.,force_r=0.):
        from ambench.recording.utils import capture_camera_frames
        frames=capture_camera_frames(env,0,list(self.names),data_types=("rgb",))
        index=round(t/DT)-1
        old_z=self.case["fruit_z"] if index<0 else self.original[min(index,len(self.original)-1)]["fruit_pos_2"]
        for name,w in self.writers.items():
            require(name in frames,f"No RGB from {name}")
            rgb=np.asarray(frames[name])
            require(rgb.ndim==3 and rgb.shape[2]==3 and rgb.dtype==np.uint8,f"Unexpected frame {rgb.shape}/{rgb.dtype}")
            im=self.image.fromarray(rgb)
            d=self.draw.Draw(im)
            font=self.font.load_default()
            # Four short lines fit both scene and 384px wrist views.
            lines=(f"REPLAY | {self.case['level']} {self.case['base_mode']} {self.case['speed']}",
                   f"z={self.case['offset_mm']:+g} mm seed={self.case['seed']}  t={t:.3f}s {phase}",
                   f"fruit z: replay {fruit_z:.3f} m | original {old_z:.3f} m",
                   f"finger force L/R {force_l:.2f} / {force_r:.2f} N")
            d.rectangle((0,0,im.width,58),fill=(12,17,22))
            for i,line in enumerate(lines):
                d.text((5,3+13*i),line,fill="white",font=font)
            w.append_data(np.ascontiguousarray(im))
        self.count+=1

    def close(self):
        for w in self.writers.values():
            w.close()
        self.writers.clear()


def plot_comparison(folder,original,replay,case):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True,constrained_layout=True)
    for rows,name,ls in ((original,"archived (no camera)","--"),(replay,"camera replay","-")):
        t=[r["t_s"] for r in rows]
        axes[0].plot(t,[r["fruit_pos_2"] for r in rows],ls,label=name)
        axes[1].plot(t,[1000*r["tip_fruit_distance_m"] for r in rows],ls,label=name)
        axes[2].plot(t,[min(r["force_L_N"],r["force_R_N"]) for r in rows],ls,label=name)
    for a,lab in zip(axes,("Fruit height (m)","Tip-fruit distance (mm)","Min finger force (N)")):
        a.set_ylabel(lab);a.grid(alpha=.2)
        elapsed=0.
        for seg in case["segments"]:
            end=elapsed+seg["duration_s"]
            if seg["phase"] in ("settle","close"):
                a.axvspan(elapsed,end,alpha=.10,color="gray" if seg["phase"]=="settle" else "orange")
            elapsed=end
    axes[0].legend();axes[-1].set_xlabel("Simulation time (s)")
    fig.suptitle(case["id"]+" | gray: settle; orange: close")
    fig.savefig(folder/"archived_vs_replay.png",dpi=160);plt.close(fig)


def run_diagnostic(env,fk,case,record):
    # Keep the same reset and command sequence as run.py. Historical prefix
    # runs use the same simulator process but save no videos or trajectories.
    if record:
        archived,original=read_archive(case)
        folder=args.out/case["id"]
        require(not folder.exists(),f"Replay output already exists: {folder}; choose a new --out")
        folder.mkdir(parents=True)
        video=VideoCapture(folder,case,original)
    else:
        video=None
    try:
        env.probe_fruit_z=case["fruit_z"]
        env.reset(seed=case["seed"])
        base=np.asarray(case["base"])
        q0=np.asarray(case["q0"])
        initial=array(env.robot.data.body_link_state_w[0,env.base_link_idx])
        actual_q=array(env.robot.data.joint_pos[0,env.arm_joint_ids])
        fruit=array(env.lemon_object.data.root_pos_w[0])
        target=np.array([FRUIT_X,0,case["fruit_z"]])
        reset_error=float(np.linalg.norm(fruit-target))
        if record:
            video.add(env,0.0,"reset",float(fruit[2]))
        require(np.linalg.norm(initial[:3]-base)<0.005 and ang_deg(initial[3:7],[1,0,0,0])<1,
                "Root reset mismatch")
        require(np.max(abs(actual_q-q0))<0.005,"Initial arm joints mismatch")
        # For selected diagnostic videos only, don't hide a bad fruit reset.
        if reset_error>=.003:
            print("[RESET FRUIT MISMATCH]",case["id"],fruit, target,flush=True)
            require(record,"Historical prefix reset failed; replay cannot reproduce original history")
        actual_ee=array(env.robot.data.body_link_state_w[0,env.ee_link_idx])
        p,r=fk.fk(q0)
        require(np.linalg.norm(actual_ee[:3]-(base+p))<.01 and
                ang_deg(actual_ee[3:7],r.as_quat()[[3,0,1,2]])<3,"URDF/USD frame mismatch")
        limits=array(env.robot.data.soft_joint_pos_limits[0,env.arm_joint_ids])
        for seg in case["segments"]:
            knots=np.array(seg["knots"])
            require(np.all(knots>=limits[:,0]-1e-5) and np.all(knots<=limits[:,1]+1e-5),
                    "Simulator joint limits violate planned path")
        reset_row={"t_s":0.0,"phase":"reset","force_L_N":0.0,"force_R_N":0.0}
        put(reset_row,"fruit_pos",fruit)
        rows=[]
        for i,(phase,q,grip) in enumerate(samples(case["segments"]),1):
            require(app.is_running(),"Simulator stopped")
            action=torch.tensor(np.r_[base,[1,0,0,0],q,grip],
                                dtype=torch.float32,device=env.device).unsqueeze(0)
            _,_,terminated,truncated,info=env.step(action)
            require(not bool(terminated[0]) and not bool(truncated[0]),f"Unexpected autoreset {i}")
            # Read the same telemetry even for prefix trials.
            row=read_state(env,fk,q,base,phase,i*DT,grip,info)
            rows.append(row)
            if record and i%SKIP==0:
                video.add(env,i*DT,phase,row["fruit_pos_2"],row["force_L_N"],row["force_R_N"])
        if case["base_mode"]=="fixed":
            require(max(r["base_pos_error_m"] for r in rows)<.002 and
                    max(r["base_angle_error_deg"] for r in rows)<.5,"Fixed support is not rigid")
        replay_valid=any(r["valid_grasp"] for r in rows)
        if not record:
            print("[PREFIX]",case["id"],"grasp=",replay_valid,flush=True)
            return
        require(len(rows)==len(original),"Archived/replay length mismatch")
        video.close()
        for name in video.names:
            p=folder/(name+".mp4")
            require(p.is_file() and p.stat().st_size>0,f"Missing video {p}")
        with (folder/"replay_trajectory.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        orig_ev=event_summary(original,case)
        replay_ev=event_summary([reset_row]+rows,case)
        result={
            "id":case["id"],"protocol":"anomaly-camera-replay-v1",
            "archive_plan_sha256":digest(args.plan),
            "replay_mode":"history" if args.history else "isolated",
            "rendering_enabled":True,"fps":FPS,"frames_per_camera":video.count,
            "archive_valid_grasp":archived["valid_grasp"],"replay_valid_grasp":replay_valid,
            "archive_preclosure_fruit_displacement_m":archived["preclosure_fruit_displacement_m"],
            "replay_reset_fruit_error_m":reset_error,
            "archived_events":orig_ev,"replay_events":replay_ev,
            "large_preclosure_drop_reproduced":bool(
                orig_ev["first_preclosure_drop_gt100mm"] is not None and
                replay_ev["first_preclosure_drop_gt100mm"] is not None),
            "note":"Archived reset t=0 not recorded; first archived timestep is 1/120s. Reset contact forces in replay overlay are placeholders before first physics step. Video is new camera replay, not original recording.",
        }
        write_json(folder/"diagnosis.json",result)
        plot_comparison(folder,original,rows,case)
        print("[REPLAY]",json.dumps(result),flush=True)
    finally:
        if video is not None:
            video.close()


def main():
    from flight_plan import source_hashes
    plan=json.loads(args.plan.read_text())
    require(plan["protocol"]=="flight-grasp-error-v3" and plan["stage"]=="fine-wide",
            "Expected original fine-wide v3 plan")
    require(plan["urdf_sha256"]==digest(URDF) and plan["source_sha256"]==source_hashes(),
            "Original v3 sources or URDF differ; restore the locked experiment code")
    group=[c for c in plan["cases"] if c["group"]==args.group]
    require(bool(group),"Group absent from archive")
    available={c["id"] for c in group}
    requested=set(args.case) if args.case else {i if args.group.endswith("-fixed")
             else i.replace("-fixed-","-floating-") for i in ANOMALIES
             if i.startswith("g3-"+args.group.split("-")[0]+"-fixed-")}
    require(bool(requested) and requested<=available,f"Unknown case(s): {requested-available}")
    # Original order (not alphabetical IDs) is important for diagnosing stale
    # broken joints or reset state after preceding episodes.
    last=max(i for i,c in enumerate(group) if c["id"] in requested)
    run=group[:last+1] if args.history else [c for c in group if c["id"] in requested]
    require(all(c["base"]==group[0]["base"] and c["q0"]==group[0]["q0"] and
                c["base_mode"]==group[0]["base_mode"] for c in run),"Mixed reset configuration")
    args.out.mkdir(parents=True,exist_ok=True)
    print("[REPLAY PLAN]",args.group,"episodes",len(run),"videos",len(requested),
          "mode","history" if args.history else "isolated",flush=True)
    fk=ArmFK()
    env=create_env(group[0])
    try:
        with torch.inference_mode():
            for c in run:
                run_diagnostic(env,fk,c,c["id"] in requested)
    finally:
        env.close()


if __name__=="__main__":
    try:
        main()
    finally:
        app.close()
