#!/usr/bin/env python3
"""Fine boundary scan and independent four-way correction test."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from plan import (ArmFK, URDF, DT, DISTANCES, FRUIT_X, BASE_Z, FRUIT_Z,
                  GRASP_X_OFFSET, GRASP_Z_OFFSET, APPROACH_M, PULL_M,
                  REACH_M, REACH_DEG, CONTACT_N, segment, validate_segments,
                  digest, require, write_json)
from correction_v3 import STATIC_MM, MAX_CORRECTION_MM, MAX_DELTA_RAD, MAX_DELTA_RATE, DAMPING, ORI_WEIGHT, FILTER_ALPHA

PROTOCOL="flight-grasp-error-v3"
LEVELS=("near","far")
SPEEDS={"slow":1.5,"fast":0.6}
MODES=("fixed","floating","static","dynamic")
FINE_OFFSETS=tuple(range(-46,-33,2))+(0,)+tuple(range(12,25,2))
WIDE_OFFSETS=tuple(sorted(set(FINE_OFFSETS+(-60,-54,-50,-48,-32,-30,-28,-24,-20,-10,4,8,10,26,28,32,36,40,60))))
SEEDS={"smoke":(6000,),"fine":tuple(range(6100,6103)),
       "fine-wide":tuple(range(6100,6103)),"confirm":tuple(range(6200,6210))}
ALIGN_S=0.1


def source_hashes():
    root=Path(__file__).parent
    return {name:digest(root/name) for name in
            ("plan.py","run.py","grasp_metrics.py","grasp_analyze.py","correction_v3.py","metrics_v3.py","flight_plan.py","flight_analyze.py")}


def read_complete(path):
    path=Path(path)
    p=json.loads(path.read_text())
    require(p["protocol"]==PROTOCOL and p["urdf_sha256"]==digest(URDF),"Wrong protocol/URDF")
    require(p["source_sha256"]==source_hashes(),"V3 source differs from locked plan")
    sha=digest(path)
    rows=[];missing=[]
    for c in p["cases"]:
        f=path.parent/"trials"/c["id"]/"summary.json"
        if not f.is_file():
            missing.append(c["id"]);continue
        r=json.loads(f.read_text())
        require(r["id"]==c["id"] and r["plan_sha256"]==sha and
                r["protocol"]==PROTOCOL and (f.parent/"trajectory.csv").is_file(),
                f"Trial identity mismatch: {f}")
        for k in ("seed","level","speed","offset_mm","control_mode","base_mode","fruit_z","base"):
            require(r[k]==c[k],f"Trial field mismatch: {k}")
        require(r["sim_fixed_base"]==(c["base_mode"]=="fixed"),"Wrong simulated root topology")
        rows.append(r)
    require(not missing,f"Missing {len(missing)} trials: {missing[:8]}")
    return p,rows


def crossing(rates,side):
    """First crossing from zero at 50%; report disconnected outer islands."""
    require(0 in rates,"No zero anchor")
    if rates[0]<=0.5:
        return {"status":"nominal_below_threshold","estimate_mm":None,
                "bracket_mm":None,"nonmonotonic":True}
    points=[0]+sorted([x for x in rates if x*side>0],key=abs)
    previous=0
    for i,x in enumerate(points[1:],1):
        if rates[x]<=0.5:
            a,b=rates[previous],rates[x]
            z=previous+(x-previous)*(0.5-a)/(b-a)
            return {"status":"bracketed","estimate_mm":float(z),
                    "bracket_mm":[float(previous),float(x)],
                    "resolution_mm":float(abs(x-previous)),
                    "nonmonotonic":any(rates[y]>0.5 for y in points[i+1:])}
        previous=x
    return {"status":"censored","estimate_mm":None,"bracket_mm":None,
            "outer_sample_mm":float(previous),"nonmonotonic":False}


def estimate_intervals(rows):
    grouped=defaultdict(lambda:defaultdict(list))
    for r in rows:
        grouped[(r["level"],r["speed"],r["control_mode"])][r["offset_mm"]].append(r["valid_grasp"])
    output=[]
    for (level,speed,mode),cells in sorted(grouped.items()):
        rates={off:float(np.mean(v)) for off,v in cells.items()}
        lo,hi=crossing(rates,-1),crossing(rates,1)
        valid=(lo["status"]==hi["status"]=="bracketed" and not lo["nonmonotonic"] and not hi["nonmonotonic"])
        width=hi["estimate_mm"]-lo["estimate_mm"] if valid else None
        center=(hi["estimate_mm"]+lo["estimate_mm"])/2 if valid else None
        output.append({"level":level,"speed":speed,"control_mode":mode,
                       "lower":lo,"upper":hi,"width_mm":width,"center_mm":center,
                       "rates":{str(k):v for k,v in sorted(rates.items())}})
    return output


def select_boundaries(fine_path):
    p,rows=read_complete(fine_path)
    require(p["stage"] in ("fine","fine-wide"),"Confirmation requires fine scan")
    # Never use floating results for selecting confirmatory conditions.
    intervals=estimate_intervals([r for r in rows if r["control_mode"]=="fixed"])
    require(len(intervals)==len(LEVELS)*len(SPEEDS),"Missing fixed strata")
    selection=[]
    for r in intervals:
        for name,side in (("lower",-1),("upper",1)):
            b=r[name]
            require(b["status"]=="bracketed",
                    f"Unbracketed fixed boundary {r['level']}/{r['speed']}/{name}: {b}. Run fine-wide; if still unbracketed, report censoring.")
            require(not b["nonmonotonic"],
                    f"Disconnected fixed success region {r['level']}/{r['speed']}/{name}: inspect full curve before confirmation")
            require(b["resolution_mm"]<=4,
                    f"Coarse fixed boundary {r['level']}/{r['speed']}/{name}: {b}. Run fine-wide before confirmation.")
            # Choose midpoint of fixed 50% crossing bracket (not the floating
            # discrepancy point). Keep both signs, even if compensation hurts.
            off=float(np.mean(b["bracket_mm"]))
            require(off*side>0,"Invalid signed boundary")
            selection.append({"level":r["level"],"speed":r["speed"],"side":side,
                              "offset_mm":off,"fixed_boundary":b})
    return selection


def build_cases(stage,selection):
    fk=ArmFK()
    cases=[]
    levels=("far",) if stage=="smoke" else LEVELS
    modes=("fixed","floating") if stage.startswith("fine") else MODES
    for level in levels:
        d=DISTANCES[level]
        base=np.array([FRUIT_X-d,0,BASE_Z])
        start=np.array([d-GRASP_X_OFFSET-APPROACH_M,0,FRUIT_Z+GRASP_Z_OFFSET-BASE_Z])
        q0=fk.ik(start)
        for speed,T in SPEEDS.items():
            if stage=="smoke":
                offsets=(-42,0,20)
            elif stage.startswith("fine"):
                offsets=FINE_OFFSETS if stage=="fine" else WIDE_OFFSETS
            else:
                offsets=sorted([0]+[c["offset_mm"] for c in selection if
                                    c["level"]==level and c["speed"]==speed])
                require(len(offsets)==3 and offsets[0]<0<offsets[-1],"Missing signed boundary")
            for off in offsets:
                for s in SEEDS[stage]:
                    z=float(FRUIT_Z+np.random.default_rng(s).uniform(-0.02,0.02))
                    target=np.array([d-GRASP_X_OFFSET,0,z+GRASP_Z_OFFSET+off/1000-BASE_Z])
                    pre=target-np.array([APPROACH_M,0,0])
                    pull=target-np.array([PULL_M,0,0])
                    try:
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
                        vmax=validate_segments(fk,q0,seg)
                    except Exception as e:
                        raise RuntimeError(f"Invalid common reference {level}/{speed}/{off}/{s}; not a grasp failure") from e
                    for mode in modes:
                        group=level+"-"+mode
                        cases.append({"id":f"g3-{group}-{speed}-z{off:+g}-s{s}",
                            "experiment":"grasp","group":group,"level":level,
                            "speed":speed,"approach_s":T,"align_s":ALIGN_S,
                            "offset_mm":float(off),"seed":s,
                            "base_mode":"fixed" if mode=="fixed" else "floating",
                            "control_mode":mode,"base":base.tolist(),"fruit_z":z,
                            "q0":q0.tolist(),"segments":seg,"distance_m":d,
                            "grasp_link_target_w":(base+target).tolist(),
                            "planned_max_joint_speed_rad_s":vmax})
    rng=np.random.default_rng(913)
    keys=sorted({(c["level"],c["speed"],c["offset_mm"],c["seed"]) for c in cases})
    ranks={keys[i]:j for j,i in enumerate(rng.permutation(len(keys)))}
    cases.sort(key=lambda c:(c["group"],ranks[(c["level"],c["speed"],c["offset_mm"],c["seed"])]))
    expected=24 if stage=="smoke" else 480 if stage=="confirm" else 8*len(SEEDS[stage])*(len(FINE_OFFSETS) if stage=="fine" else len(WIDE_OFFSETS))
    require(len(cases)==expected and len({c["id"] for c in cases})==expected,"Trial count/identity mismatch")
    return cases


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=tuple(SEEDS),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--fine-plan",type=Path)
    a=p.parse_args()
    require((a.stage=="confirm")==bool(a.fine_plan),"Confirm requires a fine plan; others do not")
    selection=select_boundaries(a.fine_plan) if a.fine_plan else []
    identity={"protocol":PROTOCOL,"stage":a.stage,"seeds":list(SEEDS[a.stage]),
              "urdf_sha256":digest(URDF),"source_sha256":source_hashes(),
              "fine_plan_sha256":digest(a.fine_plan) if a.fine_plan else None,
              "selection":selection,"dt":DT,"align_s":ALIGN_S,
              "reach_position_m":REACH_M,"reach_orientation_deg":REACH_DEG,
              "contact_diagnostic_N":CONTACT_N,
              "contact":{"stiffness":5000,"damping":10,"stable_s":0.3},
              "correction":{"static_mm":STATIC_MM,"max_correction_mm":MAX_CORRECTION_MM,
                "max_delta_rad":MAX_DELTA_RAD,"max_delta_rate":MAX_DELTA_RATE,
                "damping":DAMPING,"orientation_weight":ORI_WEIGHT,"filter_alpha":FILTER_ALPHA}}
    path=a.out/"plan.json"
    if path.exists():
        old=json.loads(path.read_text())
        require(all(old.get(k)==v for k,v in identity.items()),"Existing plan differs; use a new output root")
        print("[PLAN EXISTS]",path);return
    cases=build_cases(a.stage,selection)
    write_json(path,{**identity,"cases":cases})
    print(f"[PLAN OK] {len(cases)} trials: {a.stage}; all common IK paths checked",flush=True)
    for r in selection:
        print("[LOCKED FIXED BOUNDARY]",r["level"],r["speed"],r["offset_mm"],r["fixed_boundary"])


if __name__=="__main__":
    main()
