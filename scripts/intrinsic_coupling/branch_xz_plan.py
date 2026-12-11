#!/usr/bin/env python3
"""Locked 196-trial X-Z response scan in the validated rigid branch scene."""
import argparse
import json
from pathlib import Path
from collections import Counter
import numpy as np
from plan import (ROOT,URDF,ArmFK,DISTANCES,FRUIT_X,FRUIT_Z,BASE_Z,GRASP_X_OFFSET,GRASP_Z_OFFSET,
                  APPROACH_M,PULL_M,DT,segment,validate_segments,digest,require,write_json)
from branch_plan import (source_hashes as smoke_hashes,check_plan as check_smoke,
                         CAMERAS,NOMINAL_H_MM)
from grip_plan import hashes as v4_hashes
from ambench.branch_scene_geometry import branch_layout,FRUIT_CENTER_M,STEM_LENGTH_M

PROTOCOL="branch-xz-response-v1"
LEVELS=("near","far")
SEEDS=(7700,7701)
X_MM=tuple(range(-60,1,10))
Z_MM=tuple(range(-45,46,15))
N_CASES=len(LEVELS)*len(SEEDS)*len(X_MM)*len(Z_MM)
# Simulation-only protection, not a calibrated biological or hardware limit.
COLLISION_GUARD={"instant_force_N":10.0,"sustained_force_N":5.0,"sustained_steps":6}
SETTLE_GUARD={"fruit_displacement_m":.005,"anchor_separation_m":.005,"branch_robot_contact_N":.1}
STATUSES=("VALID","INVALID_INIT","COLLISION_ABORT")


def source_hashes():
    paths=("branch_xz_plan.py","branch_xz_run.py","branch_xz_analyze.py",
           "branch_xz_launch.sh","branch_xz_features.py","test_branch_xz.py")
    return {p:digest(Path(__file__).parent/p) for p in paths}


def fruit_layout(seed):
    rng=np.random.default_rng(seed)
    return np.array([FRUIT_X+rng.uniform(-.035,.035),0.,FRUIT_Z+rng.uniform(-.025,.025)])


def case_id(level,seed,dx,h):
    return f"branchxz-{level}-x{int(dx):+d}mm-z{int(h):+d}mm-s{seed}"


def expected_keys():
    return {(l,s,x,z) for l in LEVELS for s in SEEDS for x in X_MM for z in Z_MM}


def key(c):
    return c["level"],c["seed"],c["depth_error_mm"],c["height_from_bbox_center_mm"]


def make_case(fk,level,seed,dx,h):
    fruit=fruit_layout(seed)
    base=np.array([FRUIT_X-DISTANCES[level],0.,BASE_Z])
    start=np.array([DISTANCES[level]-GRASP_X_OFFSET-APPROACH_M,0.,
                    FRUIT_Z+GRASP_Z_OFFSET-BASE_Z])
    q0=fk.ik(start)
    target=fruit-base+np.array([-GRASP_X_OFFSET+dx/1000,0.,FRUIT_CENTER_M[2]+h/1000])
    pre=target-[APPROACH_M,0.,0.]
    pull=target-[PULL_M,0.,0.]
    q_pre=fk.path(start,pre,q0)
    q_g=fk.path(pre,target,q_pre[-1])
    q_pull=fk.path(target,pull,q_g[-1])
    segs=[segment("settle",q0,2.,1),segment("prepare",q_pre,1.,1),
          segment("approach",q_g,1.5,1),segment("align",q_g[-1],.1,1),
          segment("close",q_g[-1],.6,-1),segment("pull",q_pull,1.5,-1),
          segment("retain",q_pull[-1],1.,-1)]
    vmax=validate_segments(fk,q0,segs)
    return {"id":case_id(level,seed,dx,h),"level":level,"kind":"xz_response","base_mode":"floating",
            "seed":seed,"base":base.tolist(),"fruit_root_m":fruit.tolist(),
            "stem_length_m":STEM_LENGTH_M,"depth_error_mm":int(dx),
            "height_from_bbox_center_mm":int(h),"q0":q0.tolist(),"segments":segs,
            "nominal_target_ee_world_m":(base+target).tolist(),
            "planned_max_joint_speed_rad_s":vmax,"layout":branch_layout(fruit,STEM_LENGTH_M)}


def build():
    fk=ArmFK();cases=[]
    # The scene layout is paired between near/far. Randomize run order once;
    # every case starts a fresh Isaac process, never a reused broken joint.
    keys=sorted(expected_keys())
    rng=np.random.default_rng(917)
    for i in rng.permutation(len(keys)):
        l,s,x,z=keys[i]
        try:cases.append(make_case(fk,l,s,x,z))
        except Exception as e:
            raise RuntimeError(f"Infeasible planned grid cell {l}/{s}/{x}/{z}; not a task failure") from e
        if len(cases)%28==0 or len(cases)==len(keys):
            print("[PLAN PROGRESS]",len(cases),"/",len(keys),flush=True)
    return cases


def identity():
    return {"protocol":PROTOCOL,"stage":"response","urdf_sha256":digest(URDF),
            "smoke_source_sha256":smoke_hashes(),"v4_source_sha256":v4_hashes(),
            "source_sha256":source_hashes(),"dt":DT,"camera_names":list(CAMERAS),
            "video_fps":30,"video_step_skip":4,"expected_cases":N_CASES,
            "levels":list(LEVELS),"seeds":list(SEEDS),"x_mm":list(X_MM),"z_mm":list(Z_MM),
            "fruit_layouts":{str(s):fruit_layout(s).tolist() for s in SEEDS},
            "contact":{"stiffness":5000,"damping":10,"stable_s":.3},
            "settle_guard":SETTLE_GUARD,"collision_guard":COLLISION_GUARD,
            "nominal_h_mm":NOMINAL_H_MM,
            "depth_reference":"offset from original nominal EE x target (fruit_root_x - 0.17 m)",
            "height_reference":"nominal grip center z relative to fruit collision-bbox center",
            "control_mode":"center_pose","approach_s":1.5,
            "retention_label":"strict grasp + final 0.3s bilateral + >=20mm pullback + >20mm final anchor separation",
            "video_label":"true/false for completed task under scan protocol; false_collision_abort for protection; invalid_init separate"}


def validate_smoke(path):
    p=check_smoke(path)
    r=json.loads((path.parent/"branch_smoke_summary.json").read_text())
    require(r["ready_for_next_scene_stage"] is True and r["n"]==14
            and r["hold_passed"]==2 and r["nominal_retained"]==4
            and not r["invalid_initializations"] and not r["nominal_robot_branch_contact_cases"],
            "Branch smoke must be validated first")
    require({c["id"] for c in p["cases"]}=={c["id"] for c in r["cases"]}
            and all(c["plan_sha256"]==digest(path) for c in r["cases"]),"Smoke result identity mismatch")
    return {"smoke_plan_sha256":digest(path),
            "smoke_summary_sha256":digest(path.parent/"branch_smoke_summary.json")}


def check_plan(path):
    p=json.loads(Path(path).read_text())
    require(all(p.get(k)==v for k,v in identity().items()),"X-Z plan/source mismatch; preserve old output and use a new root")
    require(isinstance(p.get("smoke_plan_sha256"),str) and isinstance(p.get("smoke_summary_sha256"),str),"Missing smoke provenance")
    cs=p["cases"]
    require(len(cs)==N_CASES and len({c["id"] for c in cs})==N_CASES
            and {key(c) for c in cs}==expected_keys(),"Incomplete or duplicate grid")
    for c in cs:
        l,s,x,z=key(c)
        require(c["id"]==case_id(l,s,x,z) and c["kind"]=="xz_response" and c["base_mode"]=="floating",
                "Unexpected trial identity")
        require(c["fruit_root_m"]==fruit_layout(s).tolist()
                and c["layout"]==branch_layout(c["fruit_root_m"],c["stem_length_m"])
                and c["stem_length_m"]==STEM_LENGTH_M,"Unexpected scene geometry")
        require(c["base"]==[FRUIT_X-DISTANCES[l],0.,BASE_Z],"Base reference changed")
    return p


def outcome_tag(status,retained):
    if status=="INVALID_INIT":return "invalid_init"
    if status=="COLLISION_ABORT":return "false_collision_abort"
    require(status=="VALID" and isinstance(retained,bool),"Invalid outcome for filename")
    return "true" if retained else "false"


def video_paths(case_id,status,retained,cameras=CAMERAS):
    tag=outcome_tag(status,retained)
    bucket="invalid_init" if tag=="invalid_init" else "true" if tag=="true" else "false"
    return {name:f"videos/{bucket}/{case_id}_{tag}_{name}.mp4" for name in cameras}


def verify_case(path,cid,plan=None):
    p=check_plan(path) if plan is None else plan
    root=Path(path).parent
    c=next((c for c in p["cases"] if c["id"]==cid),None)
    require(c is not None,"Unknown case")
    folder=root/"trials"/cid;failure=folder/"failure.txt";summary=folder/"summary.json"
    require(not failure.exists(),f"Case failed: {failure.read_text() if failure.exists() else ''}")
    require(summary.is_file(),f"Missing summary for {cid}; inspect logs/{cid}.log")
    r=json.loads(summary.read_text())
    require(r["protocol"]==PROTOCOL and r["plan_sha256"]==digest(path) and r["id"]==cid
            and r["status"] in STATUSES and key(r)==key(c),"Trial identity mismatch")
    require(r["fruit_root_m"]==c["fruit_root_m"] and r["base"]==c["base"],"Result layout mismatch")
    require(r["video_files"]==video_paths(cid,r["status"],r["retained_grasp"],p["camera_names"]),
            "Video label/path mismatch")
    if r["status"]=="VALID":
        require(isinstance(r["retained_grasp"],bool) and r["physical_retention_label"]==r["retained_grasp"]
                and r["closure_complete"] and r["pull_complete"],"Valid trial incomplete")
    else:
        require(r["physical_retention_label"] is None,"Invalid/aborted trial has a physical outcome label")
    for f in [folder/"trajectory.csv",folder/"geometry.json",*[root/v for v in r["video_files"].values()]]:
        require(f.is_file() and f.stat().st_size>0,f"Missing output {f}")
    print("[XZ CASE VERIFIED]",cid,r["status"],r["video_tag"],flush=True)
    return r


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--smoke-plan",type=Path)
    ap.add_argument("--verify-case")
    a=ap.parse_args();path=a.out/"plan.json"
    if a.verify_case:verify_case(path,a.verify_case);return
    if path.exists():
        p=check_plan(path)
        if a.smoke_plan:
            require(all(p[k]==v for k,v in validate_smoke(a.smoke_plan).items()),"Smoke provenance changed")
        print("[PLAN EXISTS]",path);return
    require(a.smoke_plan is not None,"Validated smoke plan required")
    p={**identity(),**validate_smoke(a.smoke_plan),"cases":build()}
    write_json(path,p);check_plan(path)
    print("[XZ PLAN OK]",N_CASES,"fresh-scene trials; four layout/distance strata",flush=True)


if __name__=="__main__":main()
