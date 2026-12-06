#!/usr/bin/env python3
"""Measured fine boundaries and four-way matched correction results."""
from __future__ import annotations
import argparse
from pathlib import Path
from collections import Counter,defaultdict
import itertools
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plan import require,write_json
from flight_plan import (read_complete,estimate_intervals,LEVELS,SPEEDS,MODES,source_hashes)
from grasp_analyze import csv_write,stats,contrast

COLORS={"fixed":"#3975a8","floating":"#c77735","static":"#8570a8","dynamic":"#258776"}


def pair_rows(rows,stage):
    groups=defaultdict(dict)
    for r in rows:
        key=(r["level"],r["speed"],r["offset_mm"],r["seed"])
        require(r["control_mode"] not in groups[key],"Duplicate paired trial")
        groups[key][r["control_mode"]]=r
    modes=MODES[:2] if stage.startswith("fine") else MODES
    pairs=[]
    for (level,speed,off,seed),m in sorted(groups.items()):
        require(set(m)==set(modes),"Missing paired mode")
        f=m["fixed"]
        require(all(r["base"]==f["base"] and r["fruit_z"]==f["fruit_z"] for r in m.values()),"Unpaired scene")
        row={"level":level,"speed":speed,"offset_mm":off,"seed":seed}
        for mode,r in m.items():
            for key in ("valid_grasp","tracking_z_error_mm","close_abs_tracking_z_mm",
                        "close_pos_error_m","nominal_z_error_mm","base_induced_z_error_mm",
                        "close_requested_correction_mm","close_applied_command_z_mm",
                        "bilateral_established","retained_bilateral_final_0p3s","failure_stage",
                        "drop_after_contact_proxy","pull_vertical_tracking_rmse_mm"):
                row[mode+"_"+key]=r[key]
            row[mode+"_disagrees_with_fixed"]=int(bool(r["valid_grasp"])!=bool(f["valid_grasp"]))
        pairs.append(row)
    return pairs


def blocked_diff(pairs,a,b,key,scale=1.0):
    """A minus B; seed block resampling and exact sign-flips, descriptive for scan."""
    blocks=defaultdict(list)
    for r in pairs:
        blocks[r["seed"]].append(scale*(float(r[a+"_"+key])-float(r[b+"_"+key])))
    require(blocks and len({len(v) for v in blocks.values()})==1,"Unbalanced contrast")
    d=np.array([np.mean(blocks[s]) for s in sorted(blocks)])
    rng=np.random.default_rng(42)
    boot=d[rng.integers(0,len(d),(10000,len(d)))].mean(axis=1)
    p=None
    if len(d)<=16:
        signs=np.array(list(itertools.product((-1,1),repeat=len(d))))
        p=float(np.mean(np.abs(signs@d/len(d))>=abs(d.mean())-1e-12))
    return {"a":a,"b":b,"metric":key,"mean_a_minus_b":float(d.mean()),
            "seed_blocks":len(d),"matched_conditions":len(pairs),
            "bootstrap95":[float(v) for v in np.quantile(boot,[.025,.975])],
            "sign_flip_p_two_sided":p}


def intervals_report(rows,out):
    iv=estimate_intervals(rows)
    lookup={(x["level"],x["speed"],x["control_mode"]):x for x in iv}
    differences=[]
    for l in LEVELS:
        for s in SPEEDS:
            f=lookup[l,s,"fixed"];b=lookup[l,s,"floating"]
            d={"level":l,"speed":s}
            for key in ("center_mm","width_mm"):
                d["floating_minus_fixed_"+key]=None if f[key] is None or b[key] is None else b[key]-f[key]
            for key in ("lower","upper"):
                x,y=f[key]["estimate_mm"],b[key]["estimate_mm"]
                d["floating_minus_fixed_"+key+"_mm"]=None if x is None or y is None else y-x
            differences.append(d)
    csv_write(out/"boundary_intervals.csv",iv)
    csv_write(out/"boundary_shift.csv",differences)
    return iv,differences


def mode_summary(rows,pairs):
    summary=[]
    for mode in MODES:
        rr=[r for r in rows if r["control_mode"]==mode]
        if not rr:continue
        summary.append({"control_mode":mode,"n":len(rr),
            "valid_grasp_count":sum(r["valid_grasp"] for r in rr),
            "valid_grasp_rate":float(np.mean([r["valid_grasp"] for r in rr])),
            "preclosure_abs_z_error_mm":float(np.mean([r["close_abs_tracking_z_mm"] for r in rr])),
            "preclosure_signed_z_error_mm":float(np.mean([r["tracking_z_error_mm"] for r in rr])),
            "preclosure_3d_error_mm":float(1000*np.mean([r["close_pos_error_m"] for r in rr])),
            "bilateral_rate":float(np.mean([r["bilateral_established"] for r in rr])),
            "final_bilateral_rate":float(np.mean([r["retained_bilateral_final_0p3s"] for r in rr])),
            "pull_z_rmse_mm":float(np.mean([r["pull_vertical_tracking_rmse_mm"] for r in rr])),
            "mismatch_with_fixed_rate":float(np.mean([r[mode+"_disagrees_with_fixed"] for r in pairs])),
            "mean_requested_correction_mm":float(np.mean([r["close_requested_correction_mm"] for r in rr])),
            "mean_applied_command_z_mm":float(np.mean([r["close_applied_command_z_mm"] for r in rr])),
            "limited_fraction":float(np.mean([r["active_correction_limited_fraction"] for r in rr])),
            "failure_stages":dict(Counter(r["failure_stage"] for r in rr))})
    return summary


def figure(fig,path):
    for ext in ("png","pdf"):
        fig.savefig(path.with_suffix("."+ext),dpi=240,bbox_inches="tight")
    plt.close(fig)


def plot_curves(cells,out,stage):
    levels=[l for l in LEVELS if any(r["level"]==l for r in cells)]
    fig,axes=plt.subplots(len(levels),2,figsize=(11,3.6*len(levels)),sharey=True,
                         squeeze=False,constrained_layout=True)
    for i,l in enumerate(levels):
        for j,s in enumerate(SPEEDS):
            ax=axes[i,j]
            for mode in MODES:
                rr=sorted([r for r in cells if r["level"]==l and r["speed"]==s and r["control_mode"]==mode],
                          key=lambda r:r["offset_mm"])
                if not rr:continue
                ax.plot([r["offset_mm"] for r in rr],[100*r["grasp_rate"] for r in rr],
                        color=COLORS[mode],marker="o",ms=4,ls="-" if stage.startswith("fine") else "none",
                        label=mode)
            ax.axhline(50,color="gray",ls=":",lw=.8)
            ax.axvline(0,color="gray",ls=":",lw=.8)
            ax.set_title(f"{l.capitalize()} / {s}")
            ax.set_xlabel("Commanded vertical bias (mm)");ax.set_ylim(-4,104);ax.grid(alpha=.18)
            if j==0:ax.set_ylabel("Valid grasp (%)")
    axes[0,0].legend(ncol=2)
    figure(fig,out/"boundary_curves" if stage.startswith("fine") else out/"correction_grasp_rates")


def plot_intervals(iv,out):
    fig,ax=plt.subplots(figsize=(8,4.2),constrained_layout=True)
    labels=[(l,s) for l in LEVELS for s in SPEEDS]
    for i,(l,s) in enumerate(labels):
        for mode,dy in (("fixed",-.12),("floating",.12)):
            r=next(x for x in iv if (x["level"],x["speed"],x["control_mode"])==(l,s,mode))
            if r["width_mm"] is None:
                ax.text(0,i+dy,"unresolved: see curves",fontsize=8,color=COLORS[mode]);continue
            lo,hi=r["lower"]["estimate_mm"],r["upper"]["estimate_mm"]
            ax.plot([lo,hi],[i+dy,i+dy],color=COLORS[mode],lw=6,solid_capstyle="round",
                    label=mode if i==0 else None)
            ax.plot(r["center_mm"],i+dy,"|",ms=12,color="white",mew=1.5)
            for b in (r["lower"],r["upper"]):
                a,z=sorted(b["bracket_mm"])
                ax.plot([a,z],[i+dy,i+dy],color="black",lw=.9,alpha=.65)
    ax.axvline(0,color="gray",ls=":")
    ax.set_yticks(range(len(labels)),[f"{l} / {s}" for l,s in labels])
    ax.set_xlabel("50% success boundary (mm); markers: interpolated center")
    ax.grid(axis="x",alpha=.2);ax.legend()
    figure(fig,out/"boundary_intervals")


def plot_correction(rows,summary,out):
    fig,axes=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
    modes=[r["control_mode"] for r in summary]
    for ax,key,scale,label in zip(axes,
        ("preclosure_abs_z_error_mm","valid_grasp_rate","mismatch_with_fixed_rate"),
        (1,100,100),("Absolute pre-closure z error (mm)","Valid grasp (%)","Outcome mismatch vs fixed (%)")):
        vals=[r[key]*scale for r in summary]
        ax.bar(range(len(modes)),vals,color=[COLORS[m] for m in modes],alpha=.88)
        ax.set_xticks(range(len(modes)),modes,rotation=25,ha="right")
        ax.set_ylabel(label);ax.grid(axis="y",alpha=.2)
        for i,v in enumerate(vals):ax.text(i,v,f"{v:.2f}",ha="center",va="bottom",fontsize=9)
        if scale==100:ax.set_ylim(0,110)
    figure(fig,out/"correction_overview")
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for mode in modes:
        rr=[r for r in rows if r["control_mode"]==mode]
        axes[0].scatter([r["base_induced_z_error_mm"] for r in rr],[r["tracking_z_error_mm"] for r in rr],
                        color=COLORS[mode],s=12,alpha=.45,label=mode)
        axes[1].scatter([r["close_requested_correction_mm"] for r in rr],[r["close_applied_command_z_mm"] for r in rr],
                        color=COLORS[mode],s=12,alpha=.45,label=mode)
    for ax in axes:ax.grid(alpha=.2);ax.legend()
    axes[0].set_xlabel("Base-induced z error (mm)");axes[0].set_ylabel("Actual reference z error (mm)")
    axes[1].set_xlabel("Requested correction (mm)");axes[1].set_ylabel("Applied command z shift (mm)")
    figure(fig,out/"correction_mechanism")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",type=Path,required=True)
    a=p.parse_args()
    plan,rows=read_complete(a.plan)
    out=a.plan.parent
    stage=plan["stage"]
    pairs=pair_rows(rows,stage)
    cells=stats(rows)
    summary=mode_summary(rows,pairs)
    csv_write(out/"trial_summary.csv",rows);csv_write(out/"cell_summary.csv",cells)
    csv_write(out/"paired_summary.csv",pairs);csv_write(out/"mode_summary.csv",summary)
    result={"stage":stage,"n":len(rows),"seeds":plan["seeds"],"selection":plan["selection"],
            "modes":summary,"cells":cells,"contrasts":{}}
    for sign,name in ((-1,"negative"),(0,"nominal"),(1,"positive")):
        sub=[r for r in pairs if np.sign(r["offset_mm"])==sign]
        subrows=[r for r in rows if np.sign(r["offset_mm"])==sign]
        rec={"mode_summary":mode_summary(subrows,sub),"fixed_minus_floating":contrast(sub,"fixed","floating")}
        if stage in ("smoke","confirm"):
            rec["dynamic_minus_static_success"]=contrast(sub,"dynamic","static")
            rec["dynamic_minus_floating_success"]=contrast(sub,"dynamic","floating")
        result["contrasts"][name]=rec
    if stage.startswith("fine"):
        iv,diff=intervals_report(rows,out)
        result["boundary_intervals"]=iv;result["boundary_shift"]=diff
        plot_intervals(iv,out)
        for r in iv:
            if r["width_mm"] is None or any(r[k].get("resolution_mm",999)>4 for k in ("lower","upper")):
                print("[BOUNDARY WARNING]",r["level"],r["speed"],r["control_mode"],r["lower"],r["upper"])
    else:
        challenge=[r for r in pairs if r["offset_mm"]!=0]
        # Primary endpoint: accuracy relative to the identical biased reference,
        # not distance to the unbiased ideal and not maximization of success on
        # selectively sampled boundaries.
        result["primary_dynamic_minus_static_abs_z_mm"]=blocked_diff(pairs,"dynamic","static","close_abs_tracking_z_mm")
        result["dynamic_minus_static_outcome_mismatch_pp"]=blocked_diff(challenge,"dynamic","static","disagrees_with_fixed",100)
        result["dynamic_minus_static_grasp_rate"]=contrast(pairs,"dynamic","static")
        result["dynamic_minus_floating_grasp_rate"]=contrast(pairs,"dynamic","floating")
        result["static_minus_floating_grasp_rate"]=contrast(pairs,"static","floating")
        result["dynamic_minus_floating_abs_z_mm"]=blocked_diff(pairs,"dynamic","floating","close_abs_tracking_z_mm")
        result["static_minus_floating_abs_z_mm"]=blocked_diff(pairs,"static","floating","close_abs_tracking_z_mm")
        plot_correction(rows,summary,out)
    result["interpretation"]="Fine and smoke are descriptive; only confirm uses independent held-out seeds. Signed boundaries and fixed-outcome agreement must be interpreted separately from overall grasp rate."
    write_json(out/"flight_grasp_summary.json",result)
    plot_curves(cells,out,stage)
    for r in summary:print("[MODE]",json.dumps(r))
    if stage.startswith("fine"):
        for r in result["boundary_shift"]:print("[BOUNDARY SHIFT]",json.dumps(r))
    else:
        print("[PRIMARY]",json.dumps(result["primary_dynamic_minus_static_abs_z_mm"]))
    print("[DONE]",out)


if __name__=="__main__":
    main()
