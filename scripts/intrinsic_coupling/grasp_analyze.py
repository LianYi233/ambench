#!/usr/bin/env python3
"""Paired, measured graspability slices, seed-cluster uncertainty and mechanism diagnostics."""
import argparse
import csv
import itertools
import json
from pathlib import Path
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from grasp_plan import read_complete, SPEEDS
from plan import DISTANCES, require, write_json


def csv_write(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def mean(rr,k):
    v=[r[k] for r in rr if r.get(k) is not None]
    return float(np.mean(v)) if v else None


def cell_key(r):
    return r["level"],r["speed"],r["offset_mm"]


def stats(rows):
    groups=defaultdict(list)
    for r in rows:groups[(*cell_key(r),r["control_mode"])].append(r)
    out=[]
    for (level,speed,off,mode),rr in sorted(groups.items()):
        n=len(rr)
        g=sum(r["valid_grasp"] for r in rr)
        reach=sum(r["reach_at_close"] for r in rr)
        joint=sum(r["reach_at_close"] and r["valid_grasp"] for r in rr)
        out.append({"level":level,"speed":speed,"offset_mm":off,"control_mode":mode,"n":n,
            "grasped":g,"grasp_rate":g/n,"ref_reach_rate":reach/n,
            "grasp_given_ref_reach":joint/reach if reach else None,
            "nominal_reach_rate":mean(rr,"reach_nominal_at_close"),
            **{k:mean(rr,k) for k in ("close_pos_error_m","nominal_z_error_mm",
                "tracking_z_error_mm","base_induced_z_error_mm","arm_component_z_error_mm",
                "fk_residual_m","base_angle_peak_deg","motor_peak_fraction",
                "post_close_bilateral_longest_s","retained_bilateral_final_0p3s")},
            "failure_contact_counts":dict(Counter(r["contact_diagnosis"] for r in rr if not r["valid_grasp"]))})
    return out


def paired(rows):
    groups=defaultdict(dict)
    for r in rows:
        k=(*cell_key(r),r["seed"])
        require(r["control_mode"] not in groups[k],"Duplicate paired mode")
        groups[k][r["control_mode"]]=r
    out=[]
    for (level,speed,off,seed),m in sorted(groups.items()):
        require("fixed" in m and "floating" in m,"Missing paired mode")
        f,b=m["fixed"],m["floating"]
        require(all(x["base"]==f["base"] and x["fruit_z"]==f["fruit_z"] for x in m.values()),"Unpaired scene")
        record={"level":level,"speed":speed,"offset_mm":off,"seed":seed}
        for mode,r in m.items():
            for key in ("valid_grasp","nominal_z_error_mm","tracking_z_error_mm",
                        "close_pos_error_m","base_induced_z_error_mm",
                        "retained_bilateral_final_0p3s","contact_diagnosis"):
                record[mode+"_"+key]=r[key]
        out.append(record)
    return out


def contrast(rows,a,b):
    # Each seed sees several deterministic conditions. Do not count those
    # conditions as independent observations. Equal weight to each seed.
    v=defaultdict(list);discord=Counter()
    for r in rows:
        x=int(r[a+"_valid_grasp"]);y=int(r[b+"_valid_grasp"])
        v[r["seed"]].append(x-y);discord[(x,y)]+=1
    require(bool(v) and len({len(x) for x in v.values()})==1,"Unbalanced paired contrast")
    d=np.array([np.mean(v[s]) for s in sorted(v)])
    rng=np.random.default_rng(42)
    boot=d[rng.integers(0,len(d),size=(10000,len(d)))].mean(axis=1)
    # Exact sign-flip test over seed blocks (exchangeability assumption);
    # not a trial-level McNemar test on correlated conditions.
    p=None
    if len(d)<=16:
        observed=abs(d.mean())
        signs=np.array(list(itertools.product((-1,1),repeat=len(d))))
        p=float(np.mean(abs(signs@d/len(d))>=observed-1e-12))
    return {"contrast":a+" minus "+b,"n_pairs":len(rows),"n_seed_clusters":len(d),
            "difference_pp":float(100*d.mean()),
            "bootstrap95_pp":[float(x) for x in np.quantile(100*boot,[.025,.975])],
            "sign_flip_p_two_sided":p,
            "a_only":discord[(1,0)],"b_only":discord[(0,1)],
            "both_success":discord[(1,1)],"both_failed":discord[(0,0)]}


def plot_rates(cells,out,stage):
    levels=[l for l in DISTANCES if any(r["level"]==l for r in cells)]
    fig,ax=plt.subplots(len(levels),len(SPEEDS),figsize=(10,3*len(levels)),
                        sharey=True,squeeze=False,constrained_layout=True)
    for i,level in enumerate(levels):
        for j,speed in enumerate(SPEEDS):
            a=ax[i,j]
            for mode,mark in (("fixed","o"),("floating","s"),("compensated","^")):
                rr=sorted([r for r in cells if r["level"]==level and r["speed"]==speed and
                           r["control_mode"]==mode],key=lambda r:r["offset_mm"])
                if not rr:continue
                a.plot([r["offset_mm"] for r in rr],[100*r["grasp_rate"] for r in rr],
                       marker=mark,linestyle="-" if stage=="pilot" else "none",label=mode)
            a.set_title(f"{level} / {speed}");a.axvline(0,color="gray",ls=":",lw=1)
            a.set_ylim(-4,104);a.grid(alpha=.2);a.set_xlabel("Commanded vertical bias (mm)")
            if j==0:a.set_ylabel("Valid grasp (%)")
    ax[0,0].legend()
    for ext in ("png","pdf"):fig.savefig(out/f"graspability_curves.{ext}",dpi=230)
    plt.close(fig)


def plot_maps(cells,out):
    if not cells:return
    strata=[(l,s) for l in DISTANCES for s in SPEEDS]
    strata=[x for x in strata if any((r["level"],r["speed"])==x for r in cells)]
    offsets=sorted({r["offset_mm"] for r in cells})
    lookup={(*cell_key(r),r["control_mode"]):r["grasp_rate"] for r in cells}
    m=np.array([[[lookup.get((l,s,o,mode),np.nan) for o in offsets] for l,s in strata]
                for mode in ("fixed","floating")])
    mats=[m[0],m[1],m[1]-m[0]]
    fig,axes=plt.subplots(3,1,figsize=(10,8),constrained_layout=True)
    for a,mat,title,cm,lo,hi in zip(axes,mats,("Fixed","Floating","Floating minus fixed"),
                                  ("viridis","viridis","RdBu"),(0,0,-1),(1,1,1)):
        im=a.imshow(100*mat,vmin=100*lo,vmax=100*hi,cmap=cm,aspect="auto")
        a.set_xticks(range(len(offsets)),[f"{o:g}" for o in offsets])
        a.set_yticks(range(len(strata)),[l+" / "+s for l,s in strata])
        a.set_title(title);a.set_xlabel("Commanded vertical bias (mm)")
        for i,j in np.ndindex(mat.shape):
            if np.isfinite(mat[i,j]):
                a.text(j,i,f"{100*mat[i,j]:.0f}",ha="center",va="center",
                       fontsize=8,color="white" if abs(mat[i,j])>.55 else "black")
        fig.colorbar(im,ax=a,label="Percentage points" if lo<0 else "Success (%)")
    for ext in ("png","pdf"):fig.savefig(out/f"graspability_map.{ext}",dpi=230)
    plt.close(fig)


def plot_mechanism(rows,out):
    modes=[m for m in ("fixed","floating","compensated") if any(r["control_mode"]==m for r in rows)]
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for mode in modes:
        rr=[r for r in rows if r["control_mode"]==mode]
        good=[r for r in rr if r["valid_grasp"]]
        bad=[r for r in rr if not r["valid_grasp"]]
        for sub,marker in ((good,"o"),(bad,"x")):
            if sub:
                axes[0].scatter([r["offset_mm"] for r in sub],[r["nominal_z_error_mm"] for r in sub],
                    marker=marker,s=13,alpha=.45,label=mode if marker=="o" else None)
        axes[1].scatter([r["base_induced_z_error_mm"] for r in rr],[r["tracking_z_error_mm"] for r in rr],
                        s=13,alpha=.45,label=mode)
    axes[0].set_xlabel("Commanded vertical bias (mm)");axes[0].set_ylabel("Actual nominal-target vertical error (mm)")
    axes[1].set_xlabel("Kinematic base-induced vertical error (mm)");axes[1].set_ylabel("Measured reference tracking error (mm)")
    for a in axes:a.grid(alpha=.2);a.legend()
    fig.savefig(out/"graspability_mechanism.png",dpi=230);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",type=Path,required=True)
    a=p.parse_args()
    plan,rows=read_complete(a.plan)
    out=a.plan.parent
    cells=stats(rows);pairs=paired(rows)
    csv_write(out/"graspability_trials.csv",rows)
    csv_write(out/"graspability_cells.csv",cells)
    csv_write(out/"graspability_paired.csv",pairs)
    # Confirmatory endpoint: balanced mixture of prespecified nonzero
    # boundary points. Zero-offset controls are reported separately.
    challenge=[r for r in pairs if r["offset_mm"]!=0]
    nominal=[r for r in pairs if r["offset_mm"]==0]
    result={"stage":plan["stage"],"n":len(rows),"selection":plan["selection"],"cells":cells,
            "challenge":contrast(challenge,"fixed","floating"),
            "nominal":contrast(nominal,"fixed","floating"),
            "interpretation":"Only independent confirm stage is confirmatory; pilot and smoke are descriptive."}
    if any(r["control_mode"]=="compensated" for r in rows):
        result["compensation_challenge"]=contrast(challenge,"compensated","floating")
        result["compensation_nominal"]=contrast(nominal,"compensated","floating")
    # Sampled 1-D tolerance score, not a claimed 2-D workspace area.
    if plan["stage"]=="pilot":
        slices=[]
        for l in DISTANCES:
            for s in SPEEDS:
                for mode in ("fixed","floating"):
                    rr=sorted([r for r in cells if r["level"]==l and r["speed"]==s and r["control_mode"]==mode],key=lambda r:r["offset_mm"])
                    trap=getattr(np,"trapezoid",None) or np.trapz
                    area=float(trap([r["grasp_rate"] for r in rr],[r["offset_mm"] for r in rr]))
                    slices.append({"level":l,"speed":s,"control_mode":mode,"integrated_success_width_mm":area})
        result["pilot_tolerance_slices"]=slices
        csv_write(out/"pilot_tolerance_slices.csv",slices)
        plot_maps(cells,out)
    write_json(out/"graspability_summary.json",result)
    plot_rates(cells,out,plan["stage"]);plot_mechanism(rows,out)
    for k in ("challenge","nominal","compensation_challenge","compensation_nominal"):
        if k in result:print(k,json.dumps(result[k],indent=2))
    print("[DONE]",out)


if __name__=="__main__":
    main()
