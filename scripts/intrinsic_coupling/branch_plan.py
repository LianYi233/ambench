#!/usr/bin/env python3
"""Offline smoke plan for the new branch scene, not a CBAG efficacy test."""
import argparse
import json
from pathlib import Path
import numpy as np
from plan import ROOT,URDF,ArmFK,DISTANCES,FRUIT_X,FRUIT_Z,BASE_Z,GRASP_X_OFFSET,GRASP_Z_OFFSET,APPROACH_M,PULL_M,DT,segment,validate_segments,digest,require,write_json
from grip_plan import hashes as v4_hashes
from ambench.branch_scene_geometry import branch_layout,FRUIT_CENTER_M,STEM_LENGTH_M

PROTOCOL="branch-harvesting-scene-v1"
LAYOUTS={"near":{"fruit":[1.88,0.,1.27],"seed":7600},
         "far":{"fruit":[1.96,0.,1.33],"seed":7601}}
NOMINAL_H_MM=1000*(GRASP_Z_OFFSET-FRUIT_CENTER_M[2])
CAMERAS=("scene_camera","branch_camera","ee_camera")
N_CASES=14


def source_hashes():
    paths=[
        "scripts/intrinsic_coupling/branch_plan.py",
        "scripts/intrinsic_coupling/branch_run.py",
        "scripts/intrinsic_coupling/branch_analyze.py",
        "scripts/intrinsic_coupling/branch_launch.sh",
        "source/ambench/ambench/branch_scene_geometry.py",
        "source/ambench/ambench/tasks/branch_harvesting/__init__.py",
        "source/ambench/ambench/tasks/branch_harvesting/branch_harvesting_env.py",
        "source/ambench/ambench/tasks/branch_harvesting/branch_harvesting_env_cfg.py",
        "source/ambench/ambench/tasks/lemon_harvesting/lemon_harvesting_env.py",
        "source/ambench/ambench/tasks/lemon_harvesting/lemon_harvesting_env_cfg.py",
        "source/ambench/ambench/tasks/base/base_env.py",
        "source/ambench/ambench/assets/objects/lemon.usd",
        "source/ambench/ambench/assets/robots/urdf/meshes/hexa_scorpion/v2_gripper_long_fingertip.stl",
    ]
    return {p:digest(ROOT/p) for p in paths}


def make_case(fk,level,kind,base_mode,dx,h):
    l=LAYOUTS[level];fruit=np.array(l["fruit"])
    base=np.array([FRUIT_X-DISTANCES[level],0.,BASE_Z])
    start=np.array([DISTANCES[level]-GRASP_X_OFFSET-APPROACH_M,0.,FRUIT_Z+GRASP_Z_OFFSET-BASE_Z])
    q0=fk.ik(start)
    target=fruit-base+np.array([-GRASP_X_OFFSET+dx/1000,0.,FRUIT_CENTER_M[2]+h/1000])
    if kind=="hold":
        segs=[segment("settle",q0,4.,1)]
    else:
        pre=target-[APPROACH_M,0.,0.]
        pull=target-[PULL_M,0.,0.]
        q_pre=fk.path(start,pre,q0);q_g=fk.path(pre,target,q_pre[-1]);q_pull=fk.path(target,pull,q_g[-1])
        segs=[segment("settle",q0,2.,1),segment("prepare",q_pre,1.,1),
              segment("approach",q_g,1.5,1),segment("align",q_g[-1],.1,1),
              segment("close",q_g[-1],.6,-1),segment("pull",q_pull,1.5,-1),
              segment("retain",q_pull[-1],1.,-1)]
    vmax=validate_segments(fk,q0,segs)
    return {"id":f"branch-{level}-{kind}-{base_mode}","level":level,"kind":kind,"base_mode":base_mode,
            "seed":l["seed"],"base":base.tolist(),"fruit_root_m":fruit.tolist(),"stem_length_m":STEM_LENGTH_M,
            "depth_error_mm":float(dx),"height_from_bbox_center_mm":float(h),"q0":q0.tolist(),"segments":segs,
            "nominal_target_ee_world_m":(base+target).tolist() if kind!="hold" else None,
            "planned_max_joint_speed_rad_s":vmax,"layout":branch_layout(fruit,STEM_LENGTH_M)}


def build():
    fk=ArmFK();cases=[]
    for level in LAYOUTS:
        specs=[("hold","floating",0.,NOMINAL_H_MM),
               ("nominal","fixed",0.,NOMINAL_H_MM),("nominal","floating",0.,NOMINAL_H_MM),
               ("shallow","floating",-60.,NOMINAL_H_MM),
               ("low","floating",0.,-44.),("high","floating",0.,44.),
               ("joint_xz","floating",-45.,-34. if level=="near" else 34.)]
        for kind,mode,dx,h in specs:
            cases.append(make_case(fk,level,kind,mode,dx,h))
    require(len(cases)==N_CASES and len({c["id"] for c in cases})==N_CASES,"Bad smoke case count")
    return cases


def identity():
    return {"protocol":PROTOCOL,"stage":"smoke","urdf_sha256":digest(URDF),
            "source_sha256":source_hashes(),"v4_source_sha256":v4_hashes(),
            "dt":DT,"camera_names":list(CAMERAS),"video_fps":30,"video_step_skip":4,
            "contact":{"stiffness":5000,"damping":10,"stable_s":.3},
            "settle_guard":{"fruit_displacement_m":.005,"anchor_separation_m":.005,"branch_robot_contact_N":.1},
            "nominal_h_mm":NOMINAL_H_MM,"expected_cases":N_CASES}


def check_plan(path):
    p=json.loads(Path(path).read_text())
    require(all(p.get(k)==v for k,v in identity().items()),"Branch plan/source mismatch; use fresh output root")
    require(len(p["cases"])==N_CASES and len({c["id"] for c in p["cases"]})==N_CASES,"Bad plan")
    for c in p["cases"]:
        require(c["layout"]==branch_layout(c["fruit_root_m"],c["stem_length_m"]),"Branch geometry mismatch")
    return p


def verify_case(path,case_id):
    p=check_plan(path);root=Path(path).parent
    c=next((c for c in p["cases"] if c["id"]==case_id),None)
    require(c is not None,"Unknown case")
    folder=root/"trials"/case_id;failure=folder/"failure.txt";summary=folder/"summary.json"
    require(not failure.exists(),f"Case failed: {failure.read_text() if failure.exists() else ''}")
    require(summary.is_file(),f"Missing summary for {case_id}")
    r=json.loads(summary.read_text())
    require(r["protocol"]==PROTOCOL and r["plan_sha256"]==digest(path) and r["id"]==case_id
            and r["status"] in ("VALID","INVALID_INIT"),"Trial identity mismatch")
    for name in ("trajectory.csv","geometry.json",*[s+".mp4" for s in p["camera_names"]]):
        f=folder/name
        require(f.is_file() and f.stat().st_size>0,f"Missing output {f}")
    print("[BRANCH CASE VERIFIED]",case_id,r["status"],flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--verify-case")
    a=ap.parse_args();path=a.out/"plan.json"
    if a.verify_case:verify_case(path,a.verify_case);return
    if path.exists():
        check_plan(path);print("[PLAN EXISTS]",path);return
    p={**identity(),"cases":build()};write_json(path,p)
    print("[BRANCH PLAN OK]",N_CASES,"trials; checked URDF paths; 2 layouts")


if __name__=="__main__":main()
