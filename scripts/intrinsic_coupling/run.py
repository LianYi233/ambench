#!/usr/bin/env python3
"""Run one group of the preplanned intrinsic-coupling experiment in Isaac Sim."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--plan", type=Path, required=True)
parser.add_argument("--group", required=True, choices=["motion"] + [
    a+"-"+b for a in ("near","mid","far") for b in ("fixed","floating","compensated","static","dynamic")])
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


def run_case(env, fk, case, folder, plan_sha, protocol="intrinsic-coupling-v1"):
    folder.mkdir(parents=True,exist_ok=True)
    summary = folder/"summary.json"
    if summary.exists():
        old = json.loads(summary.read_text())
        require(old["plan_sha256"]==plan_sha and old["id"]==case["id"]
                and (folder/"trajectory.csv").is_file(), "Existing result identity mismatch")
        print("[SKIP]",case["id"],flush=True)
        return
    env.probe_fruit_z = case["fruit_z"]
    env.reset(seed=case["seed"])
    base = np.asarray(case["base"])
    q0 = np.asarray(case["q0"])
    initial = array(env.robot.data.body_link_state_w[0,env.base_link_idx])
    actual_q = array(env.robot.data.joint_pos[0,env.arm_joint_ids])
    fruit = array(env.lemon_object.data.root_pos_w[0])
    require(np.linalg.norm(initial[:3]-base)<0.005 and ang_deg(initial[3:7],[1,0,0,0])<1,
            f"Root reset mismatch: {initial[:7]} vs {base}")
    require(np.max(abs(actual_q-q0))<0.005, "Initial arm joints mismatch")
    require(np.linalg.norm(fruit-[FRUIT_X,0,case["fruit_z"]])<0.003,
            f"Fruit reset mismatch: {fruit}")
    actual_ee = array(env.robot.data.body_link_state_w[0,env.ee_link_idx])
    p,r = fk.fk(q0)
    require(np.linalg.norm(actual_ee[:3]-(base+p))<0.01 and
            ang_deg(actual_ee[3:7],r.as_quat()[[3,0,1,2]])<3,
            f"URDF/USD frame mismatch: actual {actual_ee[:7]}, expected {base+p}")
    limits = array(env.robot.data.soft_joint_pos_limits[0,env.arm_joint_ids])
    for s in case["segments"]:
        knots=np.array(s["knots"])
        require(np.all(knots>=limits[:,0]-1e-5) and np.all(knots<=limits[:,1]+1e-5),
                f"Simulator joint limits violate planned path: {s['phase']}")
    rows = []
    compensation = None
    if case.get("control_mode") == "compensated":
        require(protocol == "graspability-v2" and case["base_mode"] == "floating",
                "Compensation must be a v2 floating-base intervention")
        from compensate import BaseCompensator
        compensation = BaseCompensator(fk, limits[:,0], limits[:,1], q0)
    if protocol == "flight-grasp-error-v3":
        mode = case["control_mode"]
        require(mode in ("fixed","floating","static","dynamic"), "Unknown v3 control mode")
        require(case["base_mode"] == ("fixed" if mode=="fixed" else "floating"),
                "Wrong v3 base topology")
        if mode in ("static","dynamic"):
            from correction_v3 import VerticalCorrection
            compensation = VerticalCorrection(fk, limits[:,0], limits[:,1], q0, mode)
    for i,(phase,q,grip) in enumerate(samples(case["segments"]),1):
        require(app.is_running(), "Simulator stopped")
        # Public ABSOLUTE_BASE_JOINTS representation: base xyz, wxyz, 4 arm joints, grip.
        q_cmd = q
        if compensation is not None:
            b = array(env.robot.data.body_link_state_w[0,env.base_link_idx])
            q_cmd = compensation.command(q, base, b[:3], b[3:7], phase)
        action = torch.tensor(np.r_[base,[1,0,0,0],q_cmd,grip],
                              dtype=torch.float32,device=env.device).unsqueeze(0)
        _,_,terminated,truncated,info=env.step(action)
        require(not bool(terminated[0]) and not bool(truncated[0]),
                f"Unexpected autoreset at step {i}")
        row = read_state(env,fk,q,base,phase,i*DT,grip,info)
        if protocol in ("graspability-v2","flight-grasp-error-v3"):
            put(row, "q_cmd", q_cmd)
            row["correction_norm_rad"] = float(np.linalg.norm(q_cmd-q))
        if protocol == "flight-grasp-error-v3":
            p_cmd,_ = fk.fk(q_cmd)
            p_ref,_ = fk.fk(q)
            row["requested_correction_mm"] = float(compensation.requested_mm if compensation else 0.0)
            row["applied_command_z_mm"] = float(1000*(p_cmd[2]-p_ref[2]))
            row["command_limited"] = int(bool(compensation and compensation.limited))
            row["actual_joint_tracking_rmse_rad"] = float(np.sqrt(np.mean(
                (array(env.robot.data.joint_pos[0,env.arm_joint_ids])-q_cmd)**2)))
        rows.append(row)
    result = summarize(rows,case,fruit)
    if protocol in ("graspability-v2","flight-grasp-error-v3"):
        from grasp_metrics import extra_metrics
        result.update(extra_metrics(rows,case,fk))
    if protocol == "flight-grasp-error-v3":
        from metrics_v3 import v3_metrics
        result.update(v3_metrics(rows,case,fk))
    if case["base_mode"]=="fixed":
        require(max(r["base_pos_error_m"] for r in rows)<0.002 and
                max(r["base_angle_error_deg"] for r in rows)<0.5,
                "Fixed-base support is not rigid; result invalid")
    if case["experiment"]=="motion":
        require(max(result["peak_force_L_N"],result["peak_force_R_N"])<CONTACT_N,
                "Motion-only case touched the lemon")
    # A failed grasp is a valid trial, never filtered by outcome.
    temp = folder/"trajectory.csv.tmp"
    with temp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(folder/"trajectory.csv")
    result.update({"plan_sha256":plan_sha, "protocol":protocol,
                   "sim_fixed_base":bool(env.robot.is_fixed_base)})
    write_json(summary,result)
    print("[RESULT]",case["id"],
          f"base_peak={100*result['base_pos_peak_m']:.3f}cm",
          f"angle_peak={result['base_angle_peak_deg']:.3f}deg",
          f"reach={result.get('reach_at_close')}",f"grasp={result['valid_grasp']}",flush=True)


def main():
    plan = json.loads(args.plan.read_text())
    require(plan["protocol"] in ("intrinsic-coupling-v1","graspability-v2","flight-grasp-error-v3") and
            plan["urdf_sha256"]==digest(URDF),"Plan/URDF identity mismatch")
    if plan["protocol"] == "flight-grasp-error-v3":
        from flight_plan import source_hashes
        require(plan["source_sha256"]==source_hashes(),
                "V3 source differs from locked plan; use matching code/new output root")
    cases=[c for c in plan["cases"] if c["group"]==args.group]
    require(bool(cases),"Empty group")
    require(all(c["base"]==cases[0]["base"] and
                c["base_mode"]==cases[0]["base_mode"] and
                np.max(abs(np.array(c["q0"])-cases[0]["q0"]))<1e-4 for c in cases),
            "Group must share one initial configuration")
    fk=ArmFK()
    sha=digest(args.plan)
    env=create_env(cases[0])
    try:
        with torch.inference_mode():
            for case in cases:
                run_case(env,fk,case,args.plan.parent/"trials"/case["id"],sha,plan["protocol"])
    finally:
        env.close()


if __name__=="__main__":
    try:
        main()
    finally:
        app.close()
