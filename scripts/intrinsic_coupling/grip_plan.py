#!/usr/bin/env python3
"""Lock v4 common trajectories and an independent contact-quality calibration."""
import argparse
import json
from pathlib import Path
import numpy as np
from plan import (ArmFK,URDF,DT,DISTANCES,FRUIT_X,BASE_Z,FRUIT_Z,
                  GRASP_X_OFFSET,GRASP_Z_OFFSET,APPROACH_M,PULL_M,
                  segment,validate_segments,require,digest,write_json)
from flight_plan import source_hashes as v3_hashes
from grip_geometry import GripGeometry
from grip_control import RETRY_MM,MAX_RETRIES,WINDOW_S,PROVISIONAL_GATE,retry_schedule

PROTOCOL="grip-center-feedback-v4"
MODES=("fixed","floating","dynamic_z","center_z","center_pose","center_repeat","center_retry")
LEVELS=("near","far")
SPEEDS={"slow":1.5,"fast":.6}
SEEDS={"smoke":(7000,),"calibrate":tuple(range(7100,7105)),"formal":tuple(range(7200,7210))}


def hashes():
    here=Path(__file__).parent
    return {**{"v3/"+k:v for k,v in v3_hashes().items()},
            **{k:digest(here/k) for k in ("grip_geometry.py","grip_control.py","grip_plan.py",
                                      "grip_run.py","grip_analyze.py","grip_launch.sh")}}


def selection(path):
    p=json.loads(Path(path).read_text())
    require(p["protocol"]=="flight-grasp-error-v3" and p["stage"]=="confirm" and
            p["urdf_sha256"]==digest(URDF) and p["source_sha256"]==v3_hashes(),"Wrong archived v3 confirm plan")
    result={}
    for l in LEVELS:
        for s in SPEEDS:
            offsets=sorted({float(c["offset_mm"]) for c in p["cases"]
                            if c["level"]==l and c["speed"]==s and c["control_mode"]=="fixed"})
            require(len(offsets)==3 and offsets[0]<0==offsets[1]<offsets[2],
                    f"Unexpected v3 boundary selection {l}/{s}: {offsets}")
            result[l+"/"+s]=offsets
    return result


def make_reference(fk,level,speed,off,seed):
    d=DISTANCES[level];T=SPEEDS[speed]
    base=np.array([FRUIT_X-d,0,BASE_Z])
    start=np.array([d-GRASP_X_OFFSET-APPROACH_M,0,FRUIT_Z+GRASP_Z_OFFSET-BASE_Z])
    q0=fk.ik(start)
    z=float(FRUIT_Z+np.random.default_rng(seed).uniform(-.02,.02))
    target=np.array([d-GRASP_X_OFFSET,0,z+GRASP_Z_OFFSET+off/1000-BASE_Z])
    targets={}
    for shift in (0,RETRY_MM,-RETRY_MM):
        g=target+np.array([0,0,shift/1000])
        pre=g-np.array([APPROACH_M,0,0])
        q_pre=fk.path(start,pre,q0)
        q_g=fk.path(pre,g,q_pre[-1])
        q_pull=fk.path(g,g-np.array([PULL_M,0,0]),q_g[-1])
        targets[str(shift)]={"pre":pre,"g":g,"q_pre":q_pre,"q_g":q_g,
                            "close":[segment("align",q_g[-1],.1,1),segment("close",q_g[-1],.6,-1)],
                            "pull":[segment("pull",q_pull,1.5,-1),segment("retain",q_pull[-1],1,-1)],
                            "abort":[segment("abort_hold",q_g[-1],1,-1)]}
    zero=targets["0"]
    first=[segment("settle",q0,2,1),segment("prepare",zero["q_pre"],1,1),
           segment("approach",zero["q_g"],T,1),*zero["close"]]
    vmax=validate_segments(fk,q0,first+zero["pull"])
    transitions={}
    for src,dst in ((0,0),(0,RETRY_MM),(0,-RETRY_MM),(RETRY_MM,-RETRY_MM),(-RETRY_MM,RETRY_MM)):
        a,b=targets[str(src)],targets[str(dst)]
        q_shift=fk.path(a["pre"],b["pre"],a["q_g"][0])
        # Match retry timing exactly; release and back out before moving vertically.
        seg=[segment("retry_open",a["q_g"][-1],.4,1),
             segment("retry_retreat",a["q_g"][::-1],.8,1),
             segment("retry_shift",q_shift,.6,1),
             segment("retry_approach",b["q_g"],T,1),*b["close"]]
        vmax=max(vmax,validate_segments(fk,a["q_g"][-1],seg+b["pull"]))
        transitions[f"{src}:{dst}"]=seg
    return {"base":base.tolist(),"fruit_z":z,"q0":q0.tolist(),
            "segments":first,"transitions":transitions,
            "pulls":{k:v["pull"] for k,v in targets.items()},
            "aborts":{k:v["abort"] for k,v in targets.items()},
            "grasp_link_target_w":(base+target).tolist(),"planned_max_joint_speed_rad_s":vmax}


def build(stage,selected):
    fk=ArmFK();cases=[]
    levels=("far",) if stage=="smoke" else LEVELS
    speeds=("slow",) if stage=="smoke" else tuple(SPEEDS)
    modes=("center_pose",) if stage=="calibrate" else MODES
    for l in levels:
        for s in speeds:
            offsets=[0.] if stage=="calibrate" else selected[l+"/"+s]
            for off in offsets:
                for seed in SEEDS[stage]:
                    try:ref=make_reference(fk,l,s,off,seed)
                    except Exception as e:
                        raise RuntimeError(f"Invalid shared path {l}/{s}/{off}/{seed}; not a grasp failure") from e
                    for mode in modes:
                        cases.append({"id":f"g4-{l}-{mode}-{s}-z{off:+g}-s{seed}",
                              "group":l+"-"+mode,"level":l,"speed":s,"offset_mm":off,"seed":seed,
                              "experiment":"grasp","control_mode":mode,
                              "base_mode":"fixed" if mode=="fixed" else "floating",
                              "retry_schedule_mm":retry_schedule(mode,seed) if mode in ("center_repeat","center_retry") else [],
                              **ref})
    rng=np.random.default_rng(914)
    keys=sorted({(c["level"],c["speed"],c["offset_mm"],c["seed"]) for c in cases})
    ranks={keys[i]:j for j,i in enumerate(rng.permutation(len(keys)))}
    cases.sort(key=lambda c:(c["group"],ranks[(c["level"],c["speed"],c["offset_mm"],c["seed"])]))
    require(len(cases)=={"smoke":21,"calibrate":20,"formal":840}[stage],"Unexpected trial count")
    return cases


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=tuple(SEEDS),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--v3-plan",type=Path,required=True)
    p.add_argument("--calibration",type=Path)
    a=p.parse_args()
    sel=selection(a.v3_plan)
    require((a.stage=="formal")==bool(a.calibration),"Formal requires independent calibration")
    gate=PROVISIONAL_GATE
    if a.calibration:
        cal=json.loads(a.calibration.read_text())
        require(cal["protocol"]==PROTOCOL and cal["source_sha256"]==hashes() and
                cal["v3_plan_sha256"]==digest(a.v3_plan),"Calibration identity mismatch")
        require(cal["eligible_count"]>=12 and cal["seeds"]==list(SEEDS["calibrate"]),"Insufficient independent calibration")
        gate=cal["gate"]
        require(set(gate)==set(PROVISIONAL_GATE),"Unexpected contact gate")
    geom=GripGeometry()
    identity={"protocol":PROTOCOL,"stage":a.stage,"seeds":list(SEEDS[a.stage]),"source_sha256":hashes(),
              "urdf_sha256":digest(URDF),"v3_plan_sha256":digest(a.v3_plan),"selection":sel,
              "geometry":geom.meta,"center_offset_m":geom.offset.tolist(),
              "gate":gate,"calibration_sha256":digest(a.calibration) if a.calibration else None,
              "window_s":WINDOW_S,"retry_mm":RETRY_MM,"max_retries":MAX_RETRIES,
              "contact":{"stiffness":5000,"damping":10,"stable_s":.3},
              "settle_guard":{"fruit_displacement_m":.02,"finger_contact_N":.1,"max_attempts":3}}
    path=a.out/"plan.json"
    if path.exists():
        old=json.loads(path.read_text())
        require(all(old.get(k)==v for k,v in identity.items()),"Existing plan differs; use new output directory")
        print("[PLAN EXISTS]",path);return
    cases=build(a.stage,sel)
    write_json(path,{**identity,"cases":cases})
    print(f"[PLAN OK] {len(cases)} trials; grip center {geom.offset.tolist()}; all retry paths validated")


if __name__=="__main__":main()
