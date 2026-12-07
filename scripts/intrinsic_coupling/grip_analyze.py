#!/usr/bin/env python3
"""Calibrate on nominal independent seeds, then report matched held-out effects."""
import argparse
import json
from pathlib import Path
from collections import defaultdict,Counter
import itertools
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plan import require,digest,write_json,CONTACT_N
from grip_plan import PROTOCOL,MODES,hashes,SEEDS
from grip_control import PROVISIONAL_GATE
from grasp_analyze import csv_write


def load(plan_path):
    p=json.loads(plan_path.read_text())
    require(p["protocol"]==PROTOCOL and p["source_sha256"]==hashes(),"Plan/source mismatch")
    rows=[]
    plan_sha=digest(plan_path)
    for c in p["cases"]:
        f=plan_path.parent/"trials"/c["id"]/"summary.json"
        require(f.is_file(),f"Missing trial {c['id']}")
        r=json.loads(f.read_text())
        require(r["id"]==c["id"] and r["plan_sha256"]==plan_sha,"Trial identity mismatch")
        for k in ("level","speed","offset_mm","seed","control_mode","base_mode","fruit_z"):
            require(r[k]==c[k],f"Mismatched trial {k}")
        if r["status"]=="VALID":require((f.parent/"trajectory.csv").is_file(),"Missing trace")
        rows.append(r)
    return p,rows


def calibration(plan,rows,out,sha):
    eligible=[r for r in rows if r["status"]=="VALID" and r["retained_grasp"]]
    counts=Counter((r["level"],r["speed"]) for r in eligible)
    require(len(eligible)>=12 and len(counts)==4 and min(counts.values())>=3,
            f"Too few nominal retained grasps for calibration: {counts}. Inspect geometry/nominal condition.")
    q={k:float(np.quantile([r["first_contact_quality"][k] for r in eligible],.1)) for k in PROVISIONAL_GATE}
    gate={"min_force_N":max(CONTACT_N,.75*q["min_force_N"]),
          "balance":max(.15,.75*q["balance"]),
          "bilateral_fraction":max(.6,min(.95,q["bilateral_fraction"]-.1)),
          "width_m":max(.004,.5*q["width_m"])}
    result={"protocol":PROTOCOL,"source_sha256":hashes(),"v3_plan_sha256":plan["v3_plan_sha256"],
            "calibration_plan_sha256":sha,"seeds":plan["seeds"],
            "eligible_count":len(eligible),"eligible_ids":[r["id"] for r in eligible],
            "eligible_strata":{l+"/"+s:n for (l,s),n in counts.items()},
            "q10":q,"gate":gate,"rule":"lower-tail nominal successful-retained closure telemetry; frozen before formal"}
    write_json(out/"contact_calibration.json",result)
    print("[CALIBRATION]",json.dumps(result,indent=2))


def aggregate(rows):
    result=[]
    for m in MODES:
        rr=[r for r in rows if r["control_mode"]==m]
        if not rr:continue
        n=len(rr)
        d={"mode":m,"n":n,"strict_grasp_count":sum(r["valid_grasp"] for r in rr),
           "retained_count":sum(r["retained_grasp"] for r in rr),
           "strict_grasp_rate":float(np.mean([r["valid_grasp"] for r in rr])),
           "retained_rate":float(np.mean([r["retained_grasp"] for r in rr])),
           "first_bilateral_fraction":float(np.mean([r["first_contact_quality"]["bilateral_fraction"] for r in rr])),
           "first_min_force_N":float(np.mean([r["first_contact_quality"]["min_force_N"] for r in rr])),
           "last_min_force_N":float(np.mean([r["last_contact_quality"]["min_force_N"] for r in rr])),
           "first_balance":float(np.mean([r["first_contact_quality"]["balance"] for r in rr])),
           "last_balance":float(np.mean([r["last_contact_quality"]["balance"] for r in rr])),
           "first_center_error_mm":float(np.mean([r["first_close_center_error_mm"] for r in rr])),
           "first_abs_center_z_mm":float(np.mean([r["first_close_abs_center_z_mm"] for r in rr])),
           "first_pose_error_deg":float(np.mean([r["first_close_pose_error_deg"] for r in rr])),
           "first_abs_center_fruit_z_mm":float(np.mean([abs(r["first_close_center_fruit_z_mm"]) for r in rr])),
           "last_abs_center_fruit_z_mm":float(np.mean([abs(r["last_close_center_fruit_z_mm"]) for r in rr])),
           "retry_rate":float(np.mean([r["retry_count"]>0 for r in rr])),
           "mean_retries":float(np.mean([r["retry_count"] for r in rr])),
           "retry_retained_count":sum(r["retained_grasp"] for r in rr if r["retry_count"]>0),
           "first_gate_accept_count":sum(r["attempts"][0]["accepted"] for r in rr),
           "last_gate_accept_count":sum(r["attempts"][-1]["accepted"] for r in rr),
           "abort_count":sum(not r["pull_executed"] for r in rr),
           "mean_elapsed_s":float(np.mean([r["elapsed_s"] for r in rr]))}
        result.append(d)
    return result


def comparison(pairs,a,b,metric,scale=1.):
    blocks=defaultdict(list);discord=Counter()
    for m in pairs:
        x,y=m[a][metric],m[b][metric]
        blocks[m[a]["seed"]].append(scale*(float(x)-float(y)))
        if metric=="retained_grasp":discord[(bool(x),bool(y))]+=1
    if not blocks:return None
    d=np.array([np.mean(v) for v in blocks.values()])
    rng=np.random.default_rng(42)
    boot=d[rng.integers(len(d),size=(10000,len(d)))].mean(axis=1)
    p=None
    if len(d)<=16:
        signs=np.array(list(itertools.product((-1,1),repeat=len(d))))
        p=float(np.mean(abs(signs@d/len(d))>=abs(d.mean())-1e-12))
    result={"a":a,"b":b,"metric":metric,"difference":float(d.mean()),
            "seed_blocks":len(d),"pairs":len(pairs),"bootstrap95":[float(x) for x in np.quantile(boot,[.025,.975])],
            "sign_flip_p_two_sided":p,"note":"Equal seed-block weight; exploratory if any paired exclusions imbalance conditions."}
    if metric=="retained_grasp":
        result.update({"a_only":discord[(True,False)],"b_only":discord[(False,True)],
                       "both_success":discord[(True,True)],"both_failed":discord[(False,False)]})
    return result


def plots(summary,valid,out):
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    names=[r["mode"] for r in summary]
    for ax,key,scale,label in zip(axes.flat,
        ("first_abs_center_z_mm","first_pose_error_deg","retained_rate","mean_retries"),
        (1,1,100,1),("Absolute grip-center z tracking error (mm)","Pose error (deg)",
                      "Retained strict grasp (%)","Mean additional attempts")):
        vals=[r[key]*scale for r in summary]
        ax.bar(range(len(names)),vals)
        ax.set_xticks(range(len(names)),names,rotation=30,ha="right")
        ax.set_ylabel(label);ax.grid(axis="y",alpha=.2)
        for i,v in enumerate(vals):ax.text(i,v,f"{v:.2f}",ha="center",va="bottom",fontsize=8)
        if scale==100:ax.set_ylim(0,110)
    for ext in ("png","pdf"):fig.savefig(out/f"grip_center_overview.{ext}",dpi=200)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for m in MODES:
        rr=[r for r in valid if r["control_mode"]==m]
        if not rr:continue
        axes[0].scatter([r["first_close_center_fruit_z_mm"] for r in rr],
                        [r["first_contact_quality"]["min_force_N"] for r in rr],s=12,alpha=.4,label=m)
        axes[1].scatter([r["last_close_center_fruit_z_mm"] for r in rr],
                        [r["last_contact_quality"]["balance"] for r in rr],s=12,alpha=.4,label=m)
    axes[0].set_ylabel("Median simultaneous min finger force (N)")
    axes[1].set_ylabel("Median simultaneous force balance")
    for a in axes:a.set_xlabel("Grip center vs fruit collision-box center z (mm)");a.grid(alpha=.2);a.legend(fontsize=7)
    fig.savefig(out/"grip_contact_relation.png",dpi=200);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",type=Path,required=True)
    a=p.parse_args();plan,rows=load(a.plan);out=a.plan.parent
    csv_write(out/"trial_summary.csv",rows)
    if plan["stage"]=="calibrate":
        calibration(plan,rows,out,digest(a.plan));return
    groups=defaultdict(dict)
    for r in rows:
        key=(r["level"],r["speed"],r["offset_mm"],r["seed"])
        require(r["control_mode"] not in groups[key],"Duplicate paired mode")
        groups[key][r["control_mode"]]=r
    invalid=[];pairs=[]
    for key,m in sorted(groups.items()):
        require(set(m)==set(MODES),"Missing paired mode")
        if any(r["status"]!="VALID" for r in m.values()):
            invalid.append({"key":list(key),"invalid_modes":[k for k,v in m.items() if v["status"]!="VALID"]});continue
        pairs.append(m)
    require(bool(pairs),"All pairs invalid; inspect initialization")
    valid=[r for m in pairs for r in m.values()]
    csv_write(out/"excluded_pairs.csv",invalid)
    summary=aggregate(valid);csv_write(out/"mode_summary.csv",summary)
    pair_csv=[]
    for m in pairs:
        f=m["fixed"];record={k:f[k] for k in ("level","speed","offset_mm","seed")}
        for name,r in m.items():
            for key in ("valid_grasp","retained_grasp","retry_count","final_shift_mm","pull_executed",
                        "first_close_center_error_mm","first_close_abs_center_z_mm","first_close_pose_error_deg"):
                record[name+"_"+key]=r[key]
        pair_csv.append(record)
    csv_write(out/"paired_summary.csv",pair_csv)
    comparisons={}
    for name,a_mode,b_mode,metric,scale in (
          ("center_point","center_z","dynamic_z","first_close_abs_center_z_mm",1.),
          ("center_pose","center_pose","center_z","first_close_center_error_mm",1.),
          ("retry_spatial_primary","center_retry","center_repeat","retained_grasp",100.),
          ("retry_vs_no_retry","center_retry","center_pose","retained_grasp",100.),
          ("same_height_retry","center_repeat","center_pose","retained_grasp",100.)):
        comparisons[name]=comparison(pairs,a_mode,b_mode,metric,scale)
    by_sign={}
    for sign,label in ((-1,"negative"),(0,"nominal"),(1,"positive")):
        sub=[m for m in pairs if np.sign(m["fixed"]["offset_mm"])==sign]
        by_sign[label]={"n_pairs":len(sub),"modes":aggregate([r for m in sub for r in m.values()]),
            "retry_vs_repeat":comparison(sub,"center_retry","center_repeat","retained_grasp",100.)}
    cells=[]
    for key in sorted({(r["level"],r["speed"],r["offset_mm"]) for r in valid}):
        rr=[r for r in valid if (r["level"],r["speed"],r["offset_mm"])==key]
        cells.extend({"level":key[0],"speed":key[1],"offset_mm":key[2],**d} for d in aggregate(rr))
    csv_write(out/"cell_summary.csv",cells)
    result={"protocol":PROTOCOL,"stage":plan["stage"],"gate":plan["gate"],
            "total_attempted_cases":len(rows),"complete_valid_pairs":len(pairs),
            "excluded_pairs":invalid,"initialization_rejections":sum(sum(x["status"]!="ok" for x in r["init_attempts"]) for r in rows),
            "modes":summary,"cells":cells,"by_bias_sign":by_sign,"paired_contrasts":comparisons,
            "interpretation":"Primary success: original latched strict grasp AND final bilateral hold AND >=20 mm final pullback AND pull executed. Original strict grasp is also reported. Geometry is a pad/bounding-box proxy, not observed contact locations. Calibration/smoke are not held-out efficacy evidence."}
    write_json(out/"grip_center_summary.json",result)
    plots(summary,valid,out)
    for r in summary:print("[MODE]",json.dumps(r))
    print("[PRIMARY]",json.dumps(comparisons["retry_spatial_primary"]))
    print("[DONE]",out)


if __name__=="__main__":main()
