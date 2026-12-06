#!/usr/bin/env python3
"""Two-stage paired graspability scan, with fixed-only boundary selection."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from plan import (ArmFK, URDF, DT, DISTANCES, FRUIT_X, BASE_Z, FRUIT_Z,
                  GRASP_X_OFFSET, GRASP_Z_OFFSET, APPROACH_M, PULL_M,
                  REACH_M, REACH_DEG, CONTACT_N, segment, validate_segments,
                  digest, require, write_json)

PROTOCOL="graspability-v2"
OFFSETS=(-60,-40,-20,-10,0,10,20,40,60)  # mm along vertical, in common planar workspace
SPEEDS={"slow":1.5,"fast":0.6}
ALIGN_S=0.1
PILOT_SEED=3000
CONFIRM_SEED=4000
SMOKE_SEED=5000


def read_complete(path):
    path=Path(path)
    p=json.loads(path.read_text())
    require(p["protocol"]==PROTOCOL and p["urdf_sha256"]==digest(URDF), "Wrong protocol/URDF")
    sha=digest(path)
    rows=[]
    missing=[]
    for c in p["cases"]:
        f=path.parent/"trials"/c["id"]/"summary.json"
        if not f.is_file():
            missing.append(c["id"]); continue
        r=json.loads(f.read_text())
        require(r["id"]==c["id"] and r["plan_sha256"]==sha and
                r["protocol"]==PROTOCOL and (f.parent/"trajectory.csv").is_file(),
                f"Trial identity mismatch: {f}")
        for k in ("seed","level","speed","offset_mm","control_mode","base_mode","fruit_z"):
            require(r[k]==c[k],f"Trial field mismatch: {k}")
        rows.append(r)
    require(not missing,f"Missing {len(missing)} trials: {missing[:5]}")
    return p,rows


def select_boundaries(pilot_path):
    p,rows=read_complete(pilot_path)
    require(p["stage"]=="pilot", "Confirmation requires complete pilot, not smoke")
    cells=[]
    for level in DISTANCES:
        for speed in SPEEDS:
            fixed={off:[r for r in rows if r["level"]==level and r["speed"]==speed and
                        r["offset_mm"]==off and r["control_mode"]=="fixed"] for off in OFFSETS}
            require(all(len(v)==p["n"] for v in fixed.values()), "Pilot fixed coverage incomplete")
            rates={k:float(np.mean([r["valid_grasp"] for r in v])) for k,v in fixed.items()}
            require(rates[0]>=0.5,f"Nominal fixed baseline below 50%: {level}/{speed}; calibrate both groups")
            for sign in (-1,1):
                previous=0
                selected=None
                # First drop to <=50% in a signed outward sweep. Confirm at the
                # interval midpoint; never inspect floating results to choose it.
                for magnitude in sorted(set(abs(o) for o in OFFSETS if o)):
                    off=sign*magnitude
                    if rates[off]<=0.5:
                        selected=(previous+off)/2
                        break
                    previous=off
                censored=selected is None
                if censored:
                    selected=float(previous)
                cells.append({"level":level,"speed":speed,"side":sign,
                              "offset_mm":selected,"boundary_censored":censored,
                              "pilot_fixed_rates":{str(k):v for k,v in rates.items()}})
    return cells


def make_cases(stage,n,selection):
    fk=ArmFK()
    cases=[]
    levels=["far"] if stage=="smoke" else list(DISTANCES)
    seed={"smoke":SMOKE_SEED,"pilot":PILOT_SEED,"confirm":CONFIRM_SEED}[stage]
    modes=["fixed","floating"] if stage=="pilot" else ["fixed","floating","compensated"]
    for level in levels:
        d=DISTANCES[level]
        base=np.array([FRUIT_X-d,0,BASE_Z])
        start=np.array([d-GRASP_X_OFFSET-APPROACH_M,0,FRUIT_Z+GRASP_Z_OFFSET-BASE_Z])
        q0=fk.ik(start)
        for speed,T in SPEEDS.items():
            if stage=="smoke":
                offsets=(-40,0,40)
            elif stage=="pilot":
                offsets=OFFSETS
            else:
                offsets=sorted([0]+[c["offset_mm"] for c in selection if
                                     c["level"]==level and c["speed"]==speed])
            for off in offsets:
                for s in range(seed,seed+n):
                    z=float(FRUIT_Z+np.random.default_rng(s).uniform(-0.02,0.02))
                    target=np.array([d-GRASP_X_OFFSET,0,z+GRASP_Z_OFFSET+off/1000-BASE_Z])
                    pre=target-np.array([APPROACH_M,0,0])
                    pull=target-np.array([PULL_M,0,0])
                    q_pre=fk.path(start,pre,q0)
                    q_grasp=fk.path(pre,target,q_pre[-1])
                    q_pull=fk.path(target,pull,q_grasp[-1])
                    seg=[segment("settle",q0,2,1),
                         segment("prepare",q_pre,1,1),
                         segment("approach",q_grasp,T,1),
                         segment("align",q_grasp[-1],ALIGN_S,1),
                         segment("close",q_grasp[-1],0.6,-1),
                         segment("pull",q_pull,1.5,-1),
                         segment("retain",q_pull[-1],1,-1)]
                    try:
                        vmax=validate_segments(fk,q0,seg)
                    except Exception as e:
                        raise RuntimeError(f"Invalid common reference {level}/{speed}/{off}/{s}; do not count as grasp failure") from e
                    for mode in modes:
                        group=level+"-"+mode
                        cases.append({"id":f"g2-{group}-{speed}-z{off:+g}-s{s}",
                            "experiment":"grasp","group":group,"level":level,
                            "speed":speed,"approach_s":T,"align_s":ALIGN_S,
                            "offset_mm":float(off),"seed":s,
                            "base_mode":"fixed" if mode=="fixed" else "floating",
                            "control_mode":mode,"base":base.tolist(),"fruit_z":z,
                            "q0":q0.tolist(),"segments":seg,"distance_m":d,
                            "grasp_link_target_w":(base+target).tolist(),
                            "planned_max_joint_speed_rad_s":vmax})
        # Mix speed/offset order within each group; same seed-based order across modes.
    rng=np.random.default_rng(913)
    order=rng.permutation(len(cases))
    # Use common sort key to avoid different treatment order within matched groups.
    keys=sorted({(c["level"],c["speed"],c["offset_mm"],c["seed"]) for c in cases})
    ranks={keys[i]:int(j) for j,i in enumerate(rng.permutation(len(keys)))}
    cases.sort(key=lambda c:(c["group"],ranks[(c["level"],c["speed"],c["offset_mm"],c["seed"])]))
    require(len({c["id"] for c in cases})==len(cases),"Duplicate ID")
    return cases


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=("smoke","pilot","confirm"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--n",type=int,required=True)
    p.add_argument("--pilot-plan",type=Path)
    a=p.parse_args()
    require(a.n>0,"Positive seed count required")
    require(a.stage!="confirm" or a.pilot_plan is not None,"Confirmation needs pilot plan")
    require(a.stage=="confirm" or a.pilot_plan is None,"Unexpected pilot plan")
    selection=select_boundaries(a.pilot_plan) if a.stage=="confirm" else []
    pilot_sha=digest(a.pilot_plan) if a.pilot_plan else None
    path=a.out/"plan.json"
    identity={"protocol":PROTOCOL,"stage":a.stage,"n":a.n,"urdf_sha256":digest(URDF),
              "pilot_sha256":pilot_sha,"selection":selection,
              "dt":DT,"reach_position_m":REACH_M,"reach_orientation_deg":REACH_DEG,
              "contact_diagnostic_N":CONTACT_N,"align_s":ALIGN_S,
              "contact":{"stiffness":5000,"damping":10,"stable_s":0.3}}
    if path.exists():
        old=json.loads(path.read_text())
        require(all(old.get(k)==v for k,v in identity.items()),"Existing plan mismatch; use a new output directory")
        print("[PLAN EXISTS]",path);return
    cases=make_cases(a.stage,a.n,selection)
    write_json(path,{**identity,"cases":cases})
    print(f"[PLAN OK] {len(cases)} trials; stage={a.stage}; all common IK trajectories checked")
    if selection:
        for c in selection:
            print("[FIXED-ONLY BOUNDARY]",c["level"],c["speed"],c["offset_mm"],
                  "CENSORED" if c["boundary_censored"] else "BRACKETED")


if __name__=="__main__":
    main()
