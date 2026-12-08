#!/usr/bin/env python3
"""E2: independent boundary contact validation, preserving the v4 calibration."""
import argparse
import json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from plan import ArmFK,URDF,CONTACT_N,digest,require,write_json
from grip_plan import PROTOCOL,LEVELS,SPEEDS,SEEDS as V4_SEEDS,hashes,selection,make_reference
from grip_geometry import GripGeometry
from grip_control import PROVISIONAL_GATE,retry_schedule
from grip_analyze import load

STAGE="boundary"
MODES=("center_pose","center_repeat","center_retry")
SEEDS=(7300,7301)
N_PAIRS=24
N_CASES=72


def boundary_hashes():
    here=Path(__file__).parent
    return {name:digest(here/name) for name in
            ("grip_boundary_plan.py","grip_boundary_analyze.py","grip_boundary_launch.sh")}


def key(c):
    return c["level"],c["speed"],float(c["offset_mm"]),int(c["seed"])


def checked_calibration(v3_plan,calibration):
    """Recompute the previously frozen threshold for identity checks only.
    Never use boundary outcomes to adjust thresholds.
    """
    sel=selection(v3_plan)
    cal=json.loads(calibration.read_text())
    cp=calibration.parent/"plan.json"
    p,rows=load(cp)
    require(p["stage"]=="calibrate" and p["seeds"]==list(V4_SEEDS["calibrate"])
            and p["v3_plan_sha256"]==digest(v3_plan)
            and p["selection"]==sel and len(rows)==20,"Wrong archived calibration plan")
    require(cal["protocol"]==PROTOCOL and cal["source_sha256"]==hashes()
            and cal["v3_plan_sha256"]==digest(v3_plan)
            and cal["calibration_plan_sha256"]==digest(cp)
            and cal["seeds"]==p["seeds"],"Calibration identity mismatch")
    require(all(r["control_mode"]=="center_pose" and r["offset_mm"]==0 for r in rows),
            "Calibration must use nominal center_pose only")
    eligible=[r for r in rows if r["status"]=="VALID" and r["retained_grasp"]]
    counts=Counter((r["level"],r["speed"]) for r in eligible)
    require(len(eligible)>=12 and len(counts)==4 and min(counts.values())>=3,
            "Insufficient independent nominal calibration")
    require(cal["eligible_count"]==len(eligible)
            and set(cal["eligible_ids"])=={r["id"] for r in eligible},"Calibration sample mismatch")
    q={k:float(np.quantile([r["first_contact_quality"][k] for r in eligible],.1))
       for k in PROVISIONAL_GATE}
    gate={"min_force_N":max(CONTACT_N,.75*q["min_force_N"]),
          "balance":max(.15,.75*q["balance"]),
          "bilateral_fraction":max(.6,min(.95,q["bilateral_fraction"]-.1)),
          "width_m":max(.004,.5*q["width_m"])}
    require(set(cal["gate"])==set(gate) and all(np.isclose(cal["gate"][k],v,rtol=0,atol=1e-10)
            for k,v in gate.items()),"Frozen threshold differs from archived calibration")
    geom=GripGeometry()
    require(p["geometry"]==geom.meta and np.allclose(p["center_offset_m"],geom.offset,atol=1e-12),
            "Calibration geometry changed")
    # Copy frozen v4 settings, not the nominal smoke gate. Same protocol and
    # source_sha256 are intentionally retained for the unchanged grip_run.py.
    return {**{k:v for k,v in p.items() if k!="cases"},
            "stage":STAGE,"seeds":list(SEEDS),"gate":cal["gate"],
            "calibration_sha256":digest(calibration),"calibration_plan_sha256":digest(cp),
            "boundary_source_sha256":boundary_hashes(),"expected_modes":list(MODES),
            "expected_pairs":N_PAIRS,"expected_cases":N_CASES}


def build(selected):
    require(not set(SEEDS).intersection(s for ss in V4_SEEDS.values() for s in ss),
            "Boundary seeds must be disjoint from v4 smoke, calibration and formal")
    fk=ArmFK()
    cases=[]
    for level in LEVELS:
        for speed in SPEEDS:
            for off in selected[level+"/"+speed]:
                for seed in SEEDS:
                    try:
                        ref=make_reference(fk,level,speed,off,seed)
                    except Exception as e:
                        raise RuntimeError(f"Invalid common retry path {level}/{speed}/{off}/{seed}") from e
                    for mode in MODES:
                        cases.append({"id":f"g4b-{level}-{mode}-{speed}-z{off:+g}-s{seed}",
                            "group":level+"-"+mode,"level":level,"speed":speed,
                            "offset_mm":float(off),"seed":seed,"experiment":"grasp",
                            "control_mode":mode,"base_mode":"floating",
                            "retry_schedule_mm":[] if mode=="center_pose" else retry_schedule(mode,seed),
                            **ref})
    keys=sorted({key(c) for c in cases})
    rng=np.random.default_rng(915)
    ranks={keys[i]:j for j,i in enumerate(rng.permutation(len(keys)))}
    cases.sort(key=lambda c:(c["group"],ranks[key(c)]))
    return cases


def check_plan(p):
    require(p["protocol"]==PROTOCOL and p["stage"]==STAGE
            and p["source_sha256"]==hashes() and p["boundary_source_sha256"]==boundary_hashes()
            and p["urdf_sha256"]==digest(URDF),"Boundary plan/source mismatch")
    require(p["seeds"]==list(SEEDS) and p["expected_modes"]==list(MODES)
            and p["expected_pairs"]==N_PAIRS and p["expected_cases"]==N_CASES,
            "Boundary protocol mismatch")
    cases=p["cases"]
    require(len(cases)==N_CASES and len({c["id"] for c in cases})==N_CASES,"Wrong case count/duplicate ID")
    groups=defaultdict(dict)
    for c in cases:
        require(c["base_mode"]=="floating" and c["control_mode"] in MODES
                and c["group"]==c["level"]+"-"+c["control_mode"],"Wrong treatment")
        expected=[] if c["control_mode"]=="center_pose" else retry_schedule(c["control_mode"],c["seed"])
        require(c["retry_schedule_mm"]==expected,"Wrong retry schedule")
        m=groups[key(c)]
        require(c["control_mode"] not in m,"Duplicate matched mode")
        m[c["control_mode"]]=c
    expected_keys={(l,s,float(o),seed) for l in LEVELS for s in SPEEDS
                   for o in p["selection"][l+"/"+s] for seed in SEEDS}
    require(len(groups)==N_PAIRS and set(groups)==expected_keys,"Incomplete or unexpected matched conditions")
    for m in groups.values():
        require(set(m)==set(MODES),"Missing paired mode")
        ref=m["center_pose"]
        for c in m.values():
            for name in ("base","q0","fruit_z","segments","transitions","pulls","aborts"):
                require(c[name]==ref[name],f"Unmatched reference {c['id']}: {name}")
    return p


def verify_group(plan_path,group):
    p=check_plan(json.loads(plan_path.read_text()))
    sha=digest(plan_path);root=plan_path.parent
    cases=[c for c in p["cases"] if c["group"]==group]
    require(bool(cases),"Unknown group")
    failure=root/"logs"/(group+"-failure.txt")
    require(not failure.exists(),f"Simulation failed: {failure.read_text() if failure.exists() else ''}")
    marker=root/"logs"/(group+"-complete.json")
    require(marker.is_file(),f"Group incomplete: {group}. Inspect {root/'logs'/(group+'.log')}")
    m=json.loads(marker.read_text())
    require(m.get("group")==group and m.get("plan_sha256")==sha and m.get("case_count")==len(cases),
            "Completion marker mismatch")
    for c in cases:
        folder=root/"trials"/c["id"]
        f=folder/"summary.json"
        require(f.is_file(),f"Missing trial {c['id']}")
        r=json.loads(f.read_text())
        require(r.get("id")==c["id"] and r.get("plan_sha256")==sha and
                r.get("status") in ("VALID","INVALID_INIT"),f"Bad result {f}")
        if r["status"]=="VALID":
            require((folder/"trajectory.csv").is_file(),f"Missing trajectory {f}")
    print("[GROUP VERIFIED]",group,len(cases),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--v3-plan",type=Path)
    p.add_argument("--calibration",type=Path)
    p.add_argument("--verify-group")
    a=p.parse_args()
    path=a.out/"plan.json"
    if a.verify_group:
        verify_group(path,a.verify_group);return
    require(a.v3_plan is not None and a.calibration is not None,"Archived v3 plan and calibration required")
    identity=checked_calibration(a.v3_plan,a.calibration)
    if path.exists():
        old=json.loads(path.read_text())
        require(all(old.get(k)==v for k,v in identity.items()),"Existing boundary plan mismatch; use a new root")
        check_plan(old)
        print("[PLAN EXISTS]",path)
    else:
        cases=build(identity["selection"])
        p=check_plan({**identity,"cases":cases})
        write_json(path,p)
        print("[PLAN OK]",len(cases),"trials; 24 matched triplets; all references checked")
    print("[FROZEN GATE]",json.dumps(identity["gate"]))
    print("[HELD-OUT SEEDS]",SEEDS)
    print("[BOUNDARY OFFSETS]",identity["selection"])


if __name__=="__main__":main()
