#!/usr/bin/env python3
"""CBAG: separate forced-response and held-out belief-guided grasp plans."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from plan import (ArmFK,URDF,DT,DISTANCES,FRUIT_X,BASE_Z,FRUIT_Z,GRASP_X_OFFSET,
                  GRASP_Z_OFFSET,APPROACH_M,PULL_M,segment,validate_segments,digest,require,write_json)
from grip_plan import hashes,LEVELS,SPEEDS
from grip_boundary_plan import checked_calibration,boundary_hashes
from grip_control import retry_schedule
from agent_policy import GRID_MM,MODEL_VERSION,METHOD_NAME,METHOD_ACRONYM,method_label

PROTOCOL="active-grasp-agent-v1"
SEEDS={"response":(7400,7401),"pilot":(7500,7501)}
MODES=("center_pose","center_retry","center_frozen","center_agent")
COUNTS={"response":48,"pilot":96}


def agent_hashes():
    here=Path(__file__).parent
    return {f:digest(here/f) for f in ("agent_policy.py","agent_plan.py","agent_run.py",
                                      "agent_analyze.py","agent_launch.sh")}


def key(c):
    return c["level"],c["speed"],float(c["offset_mm"]),int(c["seed"])


def make_reference(fk,level,speed,off,seed,grid,edges):
    """Same nominal v4 approach and correction; cache compact safe retry paths."""
    d=DISTANCES[level];T=SPEEDS[speed]
    base=np.array([FRUIT_X-d,0,BASE_Z])
    start=np.array([d-GRASP_X_OFFSET-APPROACH_M,0,FRUIT_Z+GRASP_Z_OFFSET-BASE_Z])
    q0=fk.ik(start)
    z=float(FRUIT_Z+np.random.default_rng(seed).uniform(-.02,.02))
    target=np.array([d-GRASP_X_OFFSET,0,z+GRASP_Z_OFFSET+off/1000-BASE_Z])
    pre=target-np.array([APPROACH_M,0,0])
    q_pre=fk.path(start,pre,q0)
    q_at={0:q_pre[-1]}
    # IK on a regular 6 mm lattice, from zero outward. The intermediate
    # points make a vertical shift trajectory, not an arbitrary joint jump.
    for sign in (-1,1):
        last=q_at[0]
        maximum=max([0]+[abs(s) for s in grid if s*sign>0])
        for distance in range(6,maximum+1,6):
            s=sign*distance
            last=fk.ik(pre+[0,0,s/1000],last)
            q_at[s]=last
    ends={};pulls={};aborts={}
    vmax=0.
    for s in grid:
        a=pre+np.array([0,0,s/1000]);b=target+np.array([0,0,s/1000])
        q_g=fk.path(a,b,q_at[s])
        require(np.max(abs(q_g[0]-q_at[s]))<1e-4,"Retry pregrasp IK discontinuity")
        q_at[s]=q_g[0]
        q_pull=fk.path(b,b-[PULL_M,0,0],q_g[-1])
        close=[segment("align",q_g[-1],.1,1),segment("close",q_g[-1],.6,-1)]
        arrive=[segment("retry_approach",q_g,T,1),*close]
        depart=[segment("retry_open",q_g[-1],.4,1),segment("retry_retreat",q_g[::-1],.8,1)]
        pulls[str(s)]=[segment("pull",q_pull,1.5,-1),segment("retain",q_pull[-1],1,-1)]
        aborts[str(s)]=[segment("abort_hold",q_g[-1],1,-1)]
        vmax=max(vmax,validate_segments(fk,q_g[0],arrive+pulls[str(s)]),
                 validate_segments(fk,q_g[-1],depart))
        ends[str(s)]={"arrive":arrive,"depart":depart}
    first=[segment("settle",q0,2,1),segment("prepare",q_pre,1,1),
           {**ends["0"]["arrive"][0],"phase":"approach"},*ends["0"]["arrive"][1:]]
    vmax=max(vmax,validate_segments(fk,q0,first+pulls["0"]))
    shifts={}
    for a,b in edges:
        if a==b:knots=[q_at[a]]
        else:
            step=6 if b>a else -6
            knots=[q_at[s] for s in range(a,b+step,step)]
        seg=segment("retry_shift",knots,.6,1)
        # Every candidate transition must meet the same existing FK, speed and
        # continuity constraints before it may be selected.
        vmax=max(vmax,validate_segments(fk,q_at[a],[seg]))
        require(np.max(abs(np.asarray(seg["knots"][-1])-np.asarray(ends[str(b)]["arrive"][0]["knots"][0])))<1e-4,
                "Shift/approach discontinuity")
        shifts[f"{a}:{b}"]=seg
    return {"base":base.tolist(),"fruit_z":z,"q0":q0.tolist(),"segments":first,
            "retry_ends":ends,"shift_paths":shifts,"pulls":pulls,"aborts":aborts,
            "candidate_shifts_mm":list(grid),
            "planned_max_joint_speed_rad_s":vmax,"grasp_link_target_w":(base+target).tolist()}


def build(stage,selected):
    fk=ArmFK();cases=[]
    for l in LEVELS:
        for s in SPEEDS:
            for off in selected[l+"/"+s]:
                if stage=="response" and off==0:continue
                for seed in SEEDS[stage]:
                    if stage=="response":
                        grid=(0,12,24,36) if off<0 else (-12,0)
                        variants=[("center_probe",a) for a in grid]
                        edges=[(0,a) for a in grid]
                    else:
                        grid=GRID_MM
                        variants=[(m,None) for m in MODES]
                        edges=[(a,b) for a in grid for b in grid if a!=b]
                    try:
                        ref=make_reference(fk,l,s,off,seed,grid,edges)
                    except Exception as e:
                        raise RuntimeError(f"Infeasible candidate lattice {l}/{s}/{off}/{seed}: {e}") from e
                    for mode,forced in variants:
                        suffix=f"-shift{forced:+d}" if forced is not None else ""
                        cases.append({"id":f"ag-{stage}-{l}-{mode}-{s}-z{off:+g}-s{seed}"+suffix,
                              "group":l+"-"+mode,"experiment":"grasp","level":l,"speed":s,"offset_mm":off,
                              "seed":seed,"base_mode":"floating","control_mode":mode,"method_label":method_label(mode),
                              "forced_shift_mm":forced,
                              "retry_schedule_mm":retry_schedule("center_retry",seed) if mode=="center_retry" else [],
                              **ref})
    rng=np.random.default_rng(916)
    ks=sorted({key(c) for c in cases});rank={ks[i]:j for j,i in enumerate(rng.permutation(len(ks)))}
    cases.sort(key=lambda c:(c["group"],rank[key(c)],c["id"]))
    require(len(cases)==COUNTS[stage] and len({c["id"] for c in cases})==len(cases),"Case count mismatch")
    return cases


def check_plan(p):
    stage=p["stage"]
    require(p["method_name"]==METHOD_NAME and p["method_acronym"]==METHOD_ACRONYM,"Method naming mismatch")
    require(p["protocol"]==PROTOCOL and stage in SEEDS and p["source_sha256"]==hashes()
            and p["boundary_source_sha256"]==boundary_hashes() and p["agent_source_sha256"]==agent_hashes()
            and p["urdf_sha256"]==digest(URDF),"Agent plan/source mismatch")
    expected_modes=["center_probe"] if stage=="response" else list(MODES)
    require(p["seeds"]==list(SEEDS[stage]) and len(p["cases"])==COUNTS[stage]
            and p["expected_cases"]==COUNTS[stage] and p["expected_modes"]==expected_modes
            and p["expected_condition_count"]==(16 if stage=="response" else 24), "Stage identity mismatch")
    require(len({c["id"] for c in p["cases"]})==len(p["cases"]),"Duplicate trial IDs")
    grouped=defaultdict(list)
    for c in p["cases"]:
        require(c["seed"] in SEEDS[stage] and c["base_mode"]=="floating"
                and c["control_mode"] in expected_modes and c["group"]==c["level"]+"-"+c["control_mode"],"Wrong scene/group")
        require(c["method_label"]==method_label(c["control_mode"]),"Method label mismatch")
        grouped[key(c)].append(c)
    expected={(l,s,float(o),seed) for l in LEVELS for s in SPEEDS for o in p["selection"][l+"/"+s]
              if stage=="pilot" or o!=0 for seed in SEEDS[stage]}
    require(set(grouped)==expected,"Unexpected scene/reference conditions")
    for k,cs in grouped.items():
        if stage=="response":
            expected_shifts={0,12,24,36} if k[2]<0 else {0,-12}
            require(len(cs)==len(expected_shifts) and {c["forced_shift_mm"] for c in cs}==expected_shifts
                    and all(c["control_mode"]=="center_probe" for c in cs),"Incomplete response scan")
        else:
            require(len(cs)==len(MODES) and {c["control_mode"] for c in cs}==set(MODES),"Incomplete pilot pairing")
            require(all(tuple(c["candidate_shifts_mm"])==GRID_MM for c in cs),"Unequal candidate set")
            for c in cs:
                expected=retry_schedule("center_retry",c["seed"]) if c["control_mode"]=="center_retry" else []
                require(c["retry_schedule_mm"]==expected,"Fixed schedule mismatch")
        for c in cs[1:]:
            for f in ("base","q0","fruit_z","segments","retry_ends","shift_paths","pulls","aborts"):
                require(c[f]==cs[0][f],f"Unmatched reference {c['id']}: {f}")
    if stage=="pilot":
        require(p["response_model"]["version"]==MODEL_VERSION and
                p["response_model"]["seeds"]==list(SEEDS["response"]),"Wrong response model")
        require(p["response_model"]["gate"]==p["gate"] and
                p["response_model"]["calibration_sha256"]==p["calibration_sha256"],"Response calibration mismatch")
    return p


def verify_group(path,group):
    p=check_plan(json.loads(path.read_text()));sha=digest(path);root=path.parent
    cs=[c for c in p["cases"] if c["group"]==group]
    require(bool(cs),"Unknown group")
    fail=root/"logs"/(group+"-failure.txt")
    require(not fail.exists(),fail.read_text() if fail.exists() else "")
    marker=root/"logs"/(group+"-complete.json")
    require(marker.is_file(),f"Missing completion marker: inspect {root/'logs'/(group+'.log')}")
    m=json.loads(marker.read_text())
    require(m=={"group":group,"plan_sha256":sha,"case_count":len(cs)},"Group identity mismatch")
    for c in cs:
        folder=root/"trials"/c["id"];f=folder/"summary.json"
        require(f.is_file(),f"Missing trial {c['id']}")
        r=json.loads(f.read_text())
        require(r["id"]==c["id"] and r["plan_sha256"]==sha and r["protocol"]==PROTOCOL
                and r["status"] in ("VALID","INVALID_INIT"),f"Bad trial {f}")
        if r["status"]=="VALID":require((folder/"trajectory.csv").is_file(),"Missing trajectory")
    print("[GROUP VERIFIED]",group,len(cs),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--stage",choices=tuple(SEEDS))
    p.add_argument("--v3-plan",type=Path)
    p.add_argument("--calibration",type=Path)
    p.add_argument("--response-model",type=Path)
    p.add_argument("--verify-group")
    a=p.parse_args();path=a.out/"plan.json"
    if a.verify_group:
        verify_group(path,a.verify_group);return
    require(a.stage and a.v3_plan and a.calibration,"Stage, v3 plan and calibration required")
    old=checked_calibration(a.v3_plan,a.calibration)
    require((a.stage=="pilot")==bool(a.response_model),"Pilot requires independent response data")
    # Remove boundary-only metadata before constructing the new stage identity.
    old.pop("expected_pairs",None)
    identity={**old,"protocol":PROTOCOL,"stage":a.stage,"seeds":list(SEEDS[a.stage]),
              "method_name":METHOD_NAME,"method_acronym":METHOD_ACRONYM,
              "agent_source_sha256":agent_hashes(),"response_model":None,"response_model_sha256":None,
              "expected_cases":COUNTS[a.stage],"expected_condition_count":16 if a.stage=="response" else 24,
              "expected_modes":["center_probe"] if a.stage=="response" else list(MODES)}
    if a.response_model:
        model=json.loads(a.response_model.read_text())
        rp=a.response_model.parent/"plan.json"
        require(model["response_plan_sha256"]==digest(rp) and
                model["agent_source_sha256"]==agent_hashes(),"Response plan/model mismatch")
        response_plan=check_plan(json.loads(rp.read_text()))
        require(response_plan["stage"]=="response" and model["gate"]==identity["gate"]
                and model["calibration_sha256"]==identity["calibration_sha256"]
                and model["selection"]==identity["selection"],"Response model not from this calibration")
        planned={c["id"]:c for c in response_plan["cases"]}
        require(len(model["samples"])>=40 and len({r["id"] for r in model["samples"]})==len(model["samples"]),
                "Invalid response model sample count")
        response_sha=digest(rp)
        for sample in model["samples"]:
            c=planned.get(sample["id"]);require(c is not None,"Response sample not planned")
            f=rp.parent/"trials"/c["id"]/"summary.json"
            r=json.loads(f.read_text())
            require(r["status"]=="VALID" and r["plan_sha256"]==response_sha
                    and r["protocol"]==PROTOCOL and r["pull_executed"] and r["retry_count"]==1,
                    "Response model sample identity mismatch")
            expected={"id":r["id"],"center_fruit_z_mm":r["last_close_center_fruit_z_mm"],
                      "quality":r["last_contact_quality"],"accepted":r["attempts"][-1]["accepted"],
                      "retained":r["retained_grasp"]}
            require(sample==expected,"Model sample differs from archived forced-pull result")
        identity.update({"response_model":model,"response_model_sha256":digest(a.response_model)})
    if path.exists():
        existing=json.loads(path.read_text())
        require(all(existing.get(k)==v for k,v in identity.items()),"Existing plan differs; use new directory")
        check_plan(existing);print("[PLAN EXISTS]",path);return
    plan={**identity,"cases":build(a.stage,identity["selection"])}
    check_plan(plan);write_json(path,plan)
    print("[CBAG PLAN OK]",len(plan["cases"]),"trials",a.stage,"seeds",SEEDS[a.stage],flush=True)


if __name__=="__main__":main()
