#!/usr/bin/env python3
"""E2 diagnostics: first-grasp gate validity and actual paired regrasp outcomes."""
import argparse
import csv
import json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plan import require,write_json
from grip_analyze import load,aggregate
from grasp_analyze import csv_write
from grip_control import accept,PROVISIONAL_GATE
from grip_boundary_plan import MODES,SEEDS,check_plan,key,N_PAIRS


def ratio(a,b):
    return a/b if b else None


def bias(r):
    return "negative" if r["offset_mm"]<0 else "positive" if r["offset_mm"]>0 else "nominal"


def gate_category(r):
    """Only use unconditional center_pose outcomes as the target label."""
    require(r["control_mode"]=="center_pose" and r["pull_executed"] and r["retry_count"]==0,
            "Gate classification needs ungated first-grasp pull")
    passed=bool(r["attempts"][0]["accepted"]);success=bool(r["retained_grasp"])
    return ("TP" if success else "FP") if passed else ("FN" if success else "TN")


def confusion(rows):
    c=Counter(gate_category(r) for r in rows)
    tp,fp,fn,tn=(c[k] for k in ("TP","FP","FN","TN"))
    return {"n":len(rows),"TP":tp,"FP":fp,"FN":fn,"TN":tn,
            "failure_detection_rate":ratio(tn,tn+fp),
            "success_acceptance_rate":ratio(tp,tp+fn),
            "false_rejection_rate":ratio(fn,tp+fn),
            "false_acceptance_rate":ratio(fp,tn+fp),
            "pass_precision":ratio(tp,tp+fp),"accuracy":ratio(tp+tn,len(rows))}


def transitions(pairs,a,b):
    """Treatment a minus b on the same scene/reference, descriptive only."""
    c=Counter((bool(m[a]["retained_grasp"]),bool(m[b]["retained_grasp"])) for m in pairs)
    n=len(pairs)
    return {"a":a,"b":b,"n_pairs":n,"a_only":c[True,False],
            "b_only":c[False,True],"both_success":c[True,True],"both_failed":c[False,False],
            "difference_pp":100*(c[True,False]-c[False,True])/n if n else None}


def intervention(pairs,mode):
    n=len(pairs);rows=[m[mode] for m in pairs]
    attempted=[r for r in rows if r["retry_count"]>0]
    counts=Counter()
    for m in pairs:
        base=m["center_pose"];r=m[mode]
        s0=bool(base["retained_grasp"]);s1=bool(r["retained_grasp"])
        counts["recovered"]+=int(not s0 and s1)
        counts["lost"]+=int(s0 and not s1)
        counts["recovered_with_retry"]+=int(not s0 and s1 and r["retry_count"]>0)
        counts["lost_with_retry"]+=int(s0 and not s1 and r["retry_count"]>0)
        counts["baseline_success_rejected_then_retried"]+=int(s0 and not r["attempts"][0]["accepted"] and r["retry_count"]>0)
        counts["first_gate_disagreement_with_pose"]+=int(r["attempts"][0]["accepted"]!=base["attempts"][0]["accepted"])
    return {"n":n,"triggered":len(attempted),
            "retained_after_retry":sum(r["retained_grasp"] for r in attempted),
            "retained_after_retry_rate":ratio(sum(r["retained_grasp"] for r in attempted),len(attempted)),
            "retry_1_count":sum(r["retry_count"]==1 for r in rows),
            "retry_2_count":sum(r["retry_count"]==2 for r in rows),
            "abort_count":sum(not r["pull_executed"] for r in rows),
            **{k:counts[k] for k in ("recovered","lost","recovered_with_retry","lost_with_retry",
                                    "baseline_success_rejected_then_retried","first_gate_disagreement_with_pose")}}


def validate_attempts(r,c,gate):
    require(r["status"]=="VALID","Cannot validate an invalid initialization")
    attempts=r["attempts"]
    require(len(attempts)==r["retry_count"]+1 and len(attempts)<=3,"Bad attempt count")
    schedule=[0]+c["retry_schedule_mm"]
    require(len(attempts)<=len(schedule),"Too many attempts for mode")
    for i,a in enumerate(attempts):
        require(a["attempt"]==i and a["shift_mm"]==schedule[i],"Retry order mismatch")
        require(bool(a["accepted"])==accept(a["quality"],gate),"Logged gate does not match frozen threshold")
        if i<len(attempts)-1:
            require(not a["accepted"],"Retry after an accepted contact")
    if c["control_mode"]=="center_pose":
        require(len(attempts)==1 and r["pull_executed"],"Ungated control changed")
    else:
        require(bool(r["pull_executed"])==bool(attempts[-1]["accepted"]),"Gate/pull mismatch")
        if not attempts[-1]["accepted"]:
            require(len(attempts)==len(schedule),"Rejected contact without exhausting retry budget")
    require(r["final_shift_mm"]==attempts[-1]["shift_mm"],"Final shift mismatch")
    require(not r["retained_grasp"] or (r["valid_grasp"] and r["pull_executed"] and r["final_bilateral"]),
            "Inconsistent retained outcome")


def attempt_rows(r,c,gate,folder):
    """Read every attempt's measured geometry at the final preclosure frame."""
    validate_attempts(r,c,gate)
    with (folder/"trajectory.csv").open(newline="") as f:
        align={}
        for row in csv.DictReader(f):
            if row["phase"]=="align":
                align[int(row["attempt"])]=row
    require(set(align)==set(range(len(r["attempts"]))),"Missing preclosure align frame")
    out=[]
    for a in r["attempts"]:
        row=align[a["attempt"]]
        q=a["quality"]
        require(float(row["retry_shift_mm"])==a["shift_mm"],"Trajectory/attempt shift mismatch")
        out.append({"id":r["id"],"level":r["level"],"speed":r["speed"],
                    "offset_mm":r["offset_mm"],"seed":r["seed"],"mode":r["control_mode"],
                    "attempt":a["attempt"],"shift_mm":a["shift_mm"],"t_s":a["t_s"],
                    "accepted":a["accepted"],**q,
                    "rejected_by":";".join(k for k in PROVISIONAL_GATE if q[k]<gate[k]),
                    "center_fruit_z_mm":float(row["grip_center_fruit_z_mm"]),
                    "center_tracking_error_mm":float(row["grip_center_error_mm"]),
                    "pose_error_deg":float(row["grip_pose_error_deg"]),
                    "is_final_attempt":a["attempt"]==r["retry_count"],
                    "trial_retained":r["retained_grasp"],"pull_executed":r["pull_executed"]})
    return out


def summarize(pairs):
    base=[m["center_pose"] for m in pairs]
    rows=[r for m in pairs for r in m.values()]
    return {"n_pairs":len(pairs),"gate_confusion":confusion(base),"modes":aggregate(rows),
            "retry":{mode:intervention(pairs,mode) for mode in MODES[1:]},
            "contrasts":{"retry_minus_repeat":transitions(pairs,"center_retry","center_repeat"),
                         "retry_minus_pose":transitions(pairs,"center_retry","center_pose"),
                         "repeat_minus_pose":transitions(pairs,"center_repeat","center_pose")}}


def make_figures(out,pairs,summary,attempts,gate):
    fig,axes=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
    c=summary["gate_confusion"]
    mat=np.array([[c["TP"],c["FN"]],[c["FP"],c["TN"]]])
    axes[0].imshow(mat,cmap="Blues",vmin=0,vmax=max(1,mat.max()))
    axes[0].set_xticks([0,1],["Pass","Reject"])
    axes[0].set_yticks([0,1],["Retained","Failed"])
    for (i,j),v in np.ndenumerate(mat):
        axes[0].text(j,i,str(v),ha="center",va="center",color="white" if v>mat.max()/2 else "black")
    axes[0].set_title("Gate vs unconditional pull")
    x=np.arange(3);w=.25
    for j,mode in enumerate(MODES):
        rates=[]
        for sign in ("negative","nominal","positive"):
            rr=[m[mode] for m in pairs if bias(m[mode])==sign]
            rates.append(100*np.mean([r["retained_grasp"] for r in rr]) if rr else np.nan)
        axes[1].bar(x+(j-1)*w,rates,w,label=mode.replace("center_",""))
    axes[1].set_xticks(x,["Negative","Zero","Positive"])
    axes[1].set_ylabel("Retained grasp (%)");axes[1].set_ylim(0,110)
    axes[1].set_title("Signed boundary outcomes");axes[1].legend(fontsize=8)
    for j,mode in enumerate(MODES[1:]):
        d=summary["retry"][mode]
        axes[2].bar(j-w,d["triggered"],w,label="Triggered" if j==0 else None)
        axes[2].bar(j,d["recovered"],w,label="Recovered vs pose" if j==0 else None)
        axes[2].bar(j+w,d["lost"],w,label="Lost vs pose" if j==0 else None)
    axes[2].set_xticks([0,1],["Repeat","Retry"])
    axes[2].set_title("Paired changes");axes[2].set_ylabel("Trial count");axes[2].legend(fontsize=8)
    for ax in axes[1:]:ax.grid(axis="y",alpha=.2)
    for ext in ("png","pdf"):fig.savefig(out/f"boundary_overview.{ext}",dpi=220)
    plt.close(fig)

    # Gate quality is interpreted only against the no-retry outcome.
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for success,label,mark in ((True,"Retained","o"),(False,"Failed","x")):
        rr=[m["center_pose"] for m in pairs if m["center_pose"]["retained_grasp"]==success]
        axes[0].scatter([r["first_contact_quality"]["min_force_N"] for r in rr],
                        [r["first_contact_quality"]["balance"] for r in rr],marker=mark,label=label)
        axes[1].scatter([r["first_close_center_fruit_z_mm"] for r in rr],
                        [r["first_contact_quality"]["min_force_N"] for r in rr],marker=mark,label=label)
    axes[0].axvline(gate["min_force_N"],ls="--",color="gray")
    axes[0].axhline(gate["balance"],ls="--",color="gray")
    axes[0].set_xlabel("Simultaneous min force median (N)");axes[0].set_ylabel("Median force balance")
    axes[1].axhline(gate["min_force_N"],ls="--",color="gray")
    axes[1].set_xlabel("Grip-center relative height (mm)");axes[1].set_ylabel("Simultaneous min force median (N)")
    for ax in axes:ax.grid(alpha=.2);ax.legend()
    fig.savefig(out/"boundary_gate_quality.png",dpi=220);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    allowed={m["center_pose"]["id"] for m in pairs}
    valid_ids={r["id"] for m in pairs for r in m.values()}
    for ax,mode in zip(axes,MODES[1:]):
        grouped=defaultdict(list)
        for a in attempts:
            if a["mode"]==mode and a["id"] in valid_ids:grouped[a["id"]].append(a)
        for rr in grouped.values():
            if len(rr)<=1:continue
            rr=sorted(rr,key=lambda a:a["attempt"])
            ax.plot([r["attempt"] for r in rr],[r["min_force_N"] for r in rr],
                    marker="o",alpha=.55,ls="-" if rr[-1]["trial_retained"] else "--")
        ax.axhline(gate["min_force_N"],ls=":",color="gray",label="Gate force threshold")
        ax.set_xticks([0,1,2]);ax.set_xlabel("Attempt index");ax.set_ylabel("Min force median (N)")
        ax.set_title(mode);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(out/"boundary_retry_attempts.png",dpi=220);plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan",type=Path,required=True)
    a=ap.parse_args()
    p=check_plan(json.loads(a.plan.read_text()))
    _,rows=load(a.plan);out=a.plan.parent;gate=p["gate"]
    cases={c["id"]:c for c in p["cases"]}
    groups=defaultdict(dict);attempts=[]
    for r in rows:
        groups[key(r)][r["control_mode"]]=r
        if r["status"]=="VALID":
            attempts.extend(attempt_rows(r,cases[r["id"]],gate,out/"trials"/r["id"]))
        else:
            require(r["status"]=="INVALID_INIT","Unexpected trial status")
    pairs=[];excluded=[]
    for k,m in sorted(groups.items()):
        require(set(m)==set(MODES),"Incomplete matched triplet")
        if any(r["status"]!="VALID" for r in m.values()):
            excluded.append({"key":list(k),"invalid_modes":[name for name,r in m.items() if r["status"]!="VALID"]})
        else:pairs.append(m)
    require(len(pairs)+len(excluded)==N_PAIRS,"Wrong matched count")
    require(bool(pairs),"All matched conditions invalid")
    csv_write(out/"trial_summary.csv",rows)
    csv_write(out/"attempt_summary.csv",attempts)
    csv_write(out/"excluded_pairs.csv",excluded)
    summary=summarize(pairs)
    by_sign={sign:summarize([m for m in pairs if bias(m["center_pose"])==sign])
             for sign in ("negative","nominal","positive")}
    by_seed={str(seed):summarize([m for m in pairs if m["center_pose"]["seed"]==seed])
             for seed in SEEDS}
    pair_csv=[];gate_csv=[]
    for m in pairs:
        base=m["center_pose"]
        r={k:base[k] for k in ("level","speed","offset_mm","seed")}
        r["bias_sign"]=bias(base)
        r["pose_gate_category"]=gate_category(base)
        for mode,t in m.items():
            for k in ("valid_grasp","retained_grasp","retry_count","final_shift_mm","pull_executed","elapsed_s",
                      "first_close_center_fruit_z_mm","last_close_center_fruit_z_mm"):
                r[mode+"_"+k]=t[k]
            r[mode+"_first_gate"]=t["attempts"][0]["accepted"]
            r[mode+"_last_gate"]=t["attempts"][-1]["accepted"]
        pair_csv.append(r)
        gate_csv.append({**{k:base[k] for k in ("id","level","speed","offset_mm","seed","retained_grasp")},
                         **base["first_contact_quality"],"gate_category":gate_category(base),
                         "accepted":base["attempts"][0]["accepted"],
                         "rejected_by":";".join(k for k in gate if base["first_contact_quality"][k]<gate[k])})
    csv_write(out/"paired_summary.csv",pair_csv)
    csv_write(out/"gate_diagnosis.csv",gate_csv)
    csv_write(out/"mode_summary.csv",summary["modes"])
    # Gate accuracy can also be read from all valid ungated cases, including
    # ones excluded from paired comparisons due to another mode's init failure.
    all_pose=[r for r in rows if r["status"]=="VALID" and r["control_mode"]=="center_pose"]
    result={"stage":p["stage"],"seeds":p["seeds"],"n_planned":len(rows),
            "complete_valid_pairs":len(pairs),"excluded_pairs":excluded,
            "initialization_rejections":sum(sum(x["status"]!="ok" for x in r["init_attempts"]) for r in rows),
            "frozen_gate":gate,"calibration_sha256":p["calibration_sha256"],
            "all_valid_pose_gate_confusion":confusion(all_pose),
            "all_valid_mode_summary":aggregate([r for r in rows if r["status"]=="VALID"]),
            **summary,"by_bias_sign":by_sign,"by_seed":by_seed,
            "interpretation":"Descriptive held-out boundary pilot: two independent height seeds, not 72 independent samples. Gate classification uses unconditional pose pull only; retry outcomes are policy-dependent. Recovery/loss are paired outcome changes, not counterfactual labels for each individual retry. Thresholds not refitted."}
    write_json(out/"boundary_summary.json",result)
    make_figures(out,pairs,summary,attempts,gate)
    print("[GATE]",json.dumps(summary["gate_confusion"]))
    for d in summary["modes"]:print("[MODE]",json.dumps(d))
    for mode,d in summary["retry"].items():print("[RETRY]",mode,json.dumps(d))
    print("[PRIMARY]",json.dumps(summary["contrasts"]["retry_minus_repeat"]))
    print("[DONE]",out)


if __name__=="__main__":main()
