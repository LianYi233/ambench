#!/usr/bin/env python3
"""Response map and label audit; never treat collision abort as physical failure."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plan import DT,CONTACT_N,digest,require,write_json
from grasp_analyze import csv_write
from branch_xz_plan import (PROTOCOL,LEVELS,SEEDS,X_MM,Z_MM,check_plan,verify_case,key)
from branch_xz_features import CLOSE_STEPS,force_features


def mean(rows,fn):
    values=[fn(r) for r in rows]
    values=[float(v) for v in values if v is not None]
    return float(np.mean(values)) if values else None


def fraction(n,d):
    return float(n/d) if d else None


def aggregate(rr):
    valid=[r for r in rr if r["status"]=="VALID"]
    usable=[r for r in rr if r["status"]!="INVALID_INIT"]
    complete_close=[r for r in usable if r["closure_complete"]]
    abort=[r for r in rr if r["status"]=="COLLISION_ABORT"]
    success=sum(r["retained_grasp"] is True for r in valid)
    return {"n_planned":len(rr),"n_completed":len(valid),"n_invalid_init":len(rr)-len(usable),
            "n_collision_abort":len(abort),"n_success":success,
            "retained_rate_completed":fraction(success,len(valid)),
            "protocol_success_rate":fraction(success,len(usable)),
            "collision_rate":fraction(sum(r["max_branch_robot_force_sum_N"]>CONTACT_N for r in usable),len(usable)),
            "collision_abort_rate":fraction(len(abort),len(usable)),
            "target_min_force_N":mean(complete_close,lambda r:r["first_contact_quality"]["min_force_N"]),
            "target_balance":mean(complete_close,lambda r:r["first_contact_quality"]["balance"]),
            "net_min_force_N":mean(complete_close,lambda r:r["observable_closure_features"]["net_min_force_median_N"]),
            "net_balance":mean(complete_close,lambda r:r["observable_closure_features"]["net_balance_median"]),
            "peak_branch_force_N":mean(usable,lambda r:r["max_branch_robot_force_sum_N"]),
            "actual_grip_x_mm":mean(usable,lambda r:r["first_close_center_fruit_x_mm"]),
            "actual_grip_z_mm":mean(usable,lambda r:r["first_close_center_fruit_z_mm"]),
            "base_angle_peak_deg":mean(usable,lambda r:r["max_base_angle_error_deg"]),
            "motor_peak_fraction":mean(usable,lambda r:r["max_motor_fraction"]),
            "relative_rotation_deg":mean(valid,lambda r:r["max_relative_rotation_deg_during_bilateral"])}


def audit_trace(root,r):
    path=root/"trials"/r["id"]/"trajectory.csv"
    with path.open(newline="") as f:
        trace=list(csv.DictReader(f))
    require(bool(trace),"Empty trace")
    require(all(abs(float(row["t_s"])-(i+1)*DT)<1e-6 for i,row in enumerate(trace)),
            f"Trace clock mismatch {r['id']}")
    close=[t for t in trace if t["phase"]=="close"]
    require(r["closure_complete"]==(len(close)==CLOSE_STEPS),"Closure identity mismatch")
    if r["closure_complete"]:
        q=force_features(close)
        require(q==r["observable_closure_features"],"Observation feature replay mismatch")
    return trace


def plots(out,cells,level):
    # Rows ordered low to high and shown with origin=lower. NaN cells are
    # unmeasured/undefined, not zero force or zero success.
    metrics=[("target_min_force_N","Fruit-only min force (N)",None,None,"viridis"),
             ("target_balance","Fruit-only force balance",0,1,"viridis"),
             ("net_min_force_N","Total min force (N)",None,None,"viridis"),
             ("collision_rate","Robot-branch contact rate",0,1,"magma"),
             ("retained_rate_completed","Retained | completed",0,1,"viridis"),
             ("protocol_success_rate","Retained | valid init",0,1,"viridis")]
    fig,axes=plt.subplots(2,3,figsize=(14,8),constrained_layout=True)
    for ax,(field,title,vmin,vmax,cmap) in zip(axes.flat,metrics):
        mat=np.full((len(Z_MM),len(X_MM)),np.nan)
        for r in cells:
            if r["level"]!=level or r[field] is None:continue
            mat[Z_MM.index(r["height_from_bbox_center_mm"]),X_MM.index(r["depth_error_mm"])]=r[field]
        im=ax.imshow(mat,origin="lower",aspect="auto",cmap=cmap,vmin=vmin,vmax=vmax)
        ax.set_xticks(range(len(X_MM)),X_MM)
        ax.set_yticks(range(len(Z_MM)),Z_MM)
        ax.set_xlabel("Nominal approach depth error (mm)")
        ax.set_ylabel("Grip height vs fruit bbox center (mm)")
        ax.set_title(title)
        for i,j in np.ndindex(mat.shape):
            if np.isfinite(mat[i,j]):
                v=mat[i,j]
                ax.text(j,i,f"{v:.2f}",ha="center",va="center",fontsize=7,
                        color="white",bbox={"facecolor":"black","alpha":.22,"pad":1,"edgecolor":"none"})
            else:ax.text(j,i,"NA",ha="center",va="center",fontsize=7)
        fig.colorbar(im,ax=ax,shrink=.8)
    fig.suptitle(f"Branch X-Z response | {level} | NA = undefined")
    fig.savefig(out/f"xz_response_{level}.png",dpi=200)
    fig.savefig(out/f"xz_response_{level}.pdf")
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan",type=Path,required=True)
    a=ap.parse_args()
    p=check_plan(a.plan);out=a.plan.parent
    rows=[];samples=[];collision_samples=[];video_index=[]
    for c in p["cases"]:
        r=verify_case(a.plan,c["id"],plan=p)
        audit_trace(out,r);rows.append(r)
        info={k:r[k] for k in ("id","seed","level","depth_error_mm","height_from_bbox_center_mm","status")}
        video_index.append({**info,"retained_grasp":r["retained_grasp"],"video_tag":r["video_tag"],**r["video_files"]})
        if r["status"]=="INVALID_INIT":continue
        collision_samples.append({**info,"branch_contact":r["max_branch_robot_force_sum_N"]>CONTACT_N,
                    "collision_abort":r["collision_abort"],"max_branch_force_N":r["max_branch_robot_force_sum_N"],
                    "collision_event":r["collision_event"]})
        if r["closure_complete"]:
            samples.append({**info,"latent_label_x_mm":r["first_close_center_fruit_x_mm"],
                      "latent_label_z_mm":r["first_close_center_fruit_z_mm"],
                      "observable_features":r["observable_closure_features"],
                      "fruit_only_quality_diagnostic":r["first_contact_quality"],
                      "retained_label":r["physical_retention_label"],
                      "protocol_success":r["retained_grasp"],
                      "collision_abort":r["collision_abort"],
                      "branch_contact":r["max_branch_robot_force_sum_N"]>CONTACT_N,
                      "trace_relative_path":f"trials/{r['id']}/trajectory.csv"})
    csv_write(out/"trial_summary.csv",rows)
    csv_write(out/"video_index.csv",video_index)
    cells=[]
    for level in ("all",*LEVELS):
        for x in X_MM:
            for z in Z_MM:
                rr=[r for r in rows if (level=="all" or r["level"]==level)
                    and r["depth_error_mm"]==x and r["height_from_bbox_center_mm"]==z]
                cells.append({"level":level,"depth_error_mm":x,"height_from_bbox_center_mm":z,**aggregate(rr)})
        plots(out,cells,level)
    csv_write(out/"xz_cells.csv",cells)
    labelled=[r for r in samples if r["retained_label"] is not None]
    dataset={"protocol":PROTOCOL,"plan_sha256":digest(a.plan),"seeds":list(SEEDS),
             "samples":samples,"collision_labels":collision_samples,
             "note":"Offline geometry labels and object-filtered force are supervision/diagnostic only. Online inputs must use only observable_features or the causal total-contact/proprioceptive trace. Aborted physical outcomes are null. No CBAG-2D model has been fitted yet."}
    write_json(out/"response_dataset.json",dataset)
    summary={"protocol":PROTOCOL,"plan_sha256":digest(a.plan),"overall":aggregate(rows),
             "by_level":{l:aggregate([r for r in rows if r["level"]==l]) for l in LEVELS},
             "by_seed":{str(s):aggregate([r for r in rows if r["seed"]==s]) for s in SEEDS},
             "complete_closure_samples":len(samples),"physical_outcome_labelled_samples":len(labelled),
             "has_both_physical_outcomes":len({r["retained_label"] for r in labelled})==2,
             "invalid_init_ids":[r["id"] for r in rows if r["status"]=="INVALID_INIT"],
             "collision_abort_ids":[r["id"] for r in rows if r["status"]=="COLLISION_ABORT"],
             "video_counts":{tag:sum(r["video_tag"]==tag for r in rows)*len(p["camera_names"])
                             for tag in ("true","false","false_collision_abort","invalid_init")},
             "note":"196 calibration trials, not held-out CBAG efficacy. Physical retention rate excludes protected aborts; protocol rate counts them as noncompletion and excludes invalid initialization. No data-dependent filtering of completed failures."}
    write_json(out/"xz_response_summary.json",summary)
    print("[XZ RESPONSE]",json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":main()
