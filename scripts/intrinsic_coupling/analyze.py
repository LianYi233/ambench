#!/usr/bin/env python3
"""Aggregate complete, paired results; produce publication-friendly figures."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plan import digest, require, write_json

LEVELS = ["near","mid","far"]


def csv_write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def mean(rows,key):
    return float(np.mean([r[key] for r in rows]))


def group_stats(rows):
    vals = []
    for group in sorted({r["group"] for r in rows}):
        members = [r for r in rows if r["group"]==group]
        if group=="motion":
            for level,speed in sorted({(r["level"],r["speed"]) for r in members}):
                rr=[r for r in members if (r["level"],r["speed"])==(level,speed)]
                vals.append({"group":group,"level":level,"speed":speed,"n":len(rr),
                             **{k:mean(rr,k) for k in ("base_pos_peak_m","base_angle_peak_deg",
                                  "base_pos_rms_m","ee_pos_rms_m","motor_peak_fraction",
                                  "upper_saturation_fraction","joint_tracking_rms_rad")}})
        else:
            rr=members
            reach=sum(r["reach_at_close"] for r in rr)
            grasp=sum(r["valid_grasp"] for r in rr)
            both=sum(r["reach_at_close"] and r["valid_grasp"] for r in rr)
            vals.append({"group":group,"level":rr[0]["level"],"base_mode":rr[0]["base_mode"],
                         "n":len(rr),"reached":reach,"grasped":grasp,"reach_and_grasp":both,
                         "reach_rate":reach/len(rr),"grasp_rate":grasp/len(rr),
                         "grasp_given_reach":both/reach if reach else None,
                         **{k:mean(rr,k) for k in ("close_pos_error_m","close_angle_error_deg",
                                "ee_pos_rms_m","base_pos_peak_m","base_angle_peak_deg",
                                "longest_bilateral_s","min_tip_fruit_distance_m")}})
    return vals


def save_motion(rows,out):
    hold=[r for r in rows if r["level"]=="hold"]
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
    metrics=[("base_pos_peak_m",100,"Peak base error (cm)"),
             ("base_angle_peak_deg",1,"Peak attitude error (deg)"),
             ("motor_peak_fraction",100,"Peak rotor utilization (%)")]
    for ax,(key,scale,label) in zip(axes,metrics):
        ax.axhline(mean(hold,key)*scale,ls="--",color="gray",label="Hold")
        for speed,mark in (("slow","o"),("fast","s")):
            rr=[[r[key]*scale for r in rows if r["level"]==level and r["speed"]==speed]
                for level in LEVELS]
            y=[np.mean(v) for v in rr]
            ax.plot(LEVELS,y,marker=mark,label=speed.capitalize())
            for i,v in enumerate(rr):
                ax.scatter([i]*len(v),v,alpha=.35,s=14)
        ax.set_xlabel("Arm extension"); ax.set_ylabel(label); ax.grid(alpha=.2)
    axes[0].legend()
    fig.savefig(out/"motion_summary.png",dpi=250)
    fig.savefig(out/"motion_summary.pdf")
    plt.close(fig)


def save_grasp(rows,out):
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
    for ax,key,scale,label in zip(axes,
        ("reach_rate","grasp_rate","close_pos_error_m"),(100,100,100),
        ("Reach at closure (%)","Valid grasp (%)","Pre-closure EE error (cm)")):
        for mode,offset in (("fixed",-.18),("floating",.18)):
            rr=[next(r for r in rows if r["group"]==level+"-"+mode) for level in LEVELS]
            ax.bar(np.arange(3)+offset,[r[key]*scale for r in rr],.34,label=mode.capitalize())
        ax.set_xticks(range(3),LEVELS); ax.set_xlabel("Base-to-fruit distance")
        ax.set_ylabel(label); ax.grid(axis="y",alpha=.2)
        if key.endswith("rate"): ax.set_ylim(0,105)
    axes[0].legend()
    fig.savefig(out/"grasp_summary.png",dpi=250)
    fig.savefig(out/"grasp_summary.pdf")
    plt.close(fig)


def save_pair_trace(out,rows):
    # Prespecified first seed in the far group, not the most favorable trial.
    rr=[r for r in rows if r["group"] in ("far-fixed","far-floating")]
    seed=min(r["seed"] for r in rr)
    fig,axes=plt.subplots(3,1,figsize=(7,7),sharex=True,constrained_layout=True)
    for r in rr:
        if r["seed"]!=seed: continue
        path=out/"trials"/r["id"]/"trajectory.csv"
        with path.open() as f: data=list(csv.DictReader(f))
        t=np.array([float(x["t_s"]) for x in data])
        for ax,key,scale in zip(axes,("base_pos_error_m","ee_pos_error_m","force_L_N"),(100,100,1)):
            ax.plot(t,[float(x[key])*scale for x in data],label=r["base_mode"])
        axes[2].plot(t,[float(x["force_R_N"]) for x in data],ls="--",label=r["base_mode"]+" right")
    for ax,label in zip(axes,("Base error (cm)","EE error (cm)","Finger contact (N)")):
        ax.set_ylabel(label); ax.grid(alpha=.2); ax.legend()
        ax.axvline(5.0,ls=":",color="gray") # close phase starts after 2+1+1.5+.5 s
    axes[-1].set_xlabel("Time (s)")
    fig.savefig(out/"paired_far_first_seed.png",dpi=250)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",required=True,type=Path)
    a=p.parse_args()
    plan=json.loads(a.plan.read_text())
    out=a.plan.parent
    sha=digest(a.plan)
    rows=[]
    missing=[]
    for c in plan["cases"]:
        path=out/"trials"/c["id"]/"summary.json"
        if not path.is_file(): missing.append(c["id"]); continue
        r=json.loads(path.read_text())
        require(r["plan_sha256"]==sha and r["id"]==c["id"] and
                (path.parent/"trajectory.csv").is_file(),f"Mismatched trial {path}")
        rows.append(r)
    require(not missing,f"Missing {len(missing)} trials: {missing[:8]}")
    gs=group_stats(rows)
    csv_write(out/"trial_summary.csv",rows)
    csv_write(out/"group_summary.csv",gs)
    paired=[]
    for level in LEVELS:
        ff={r["seed"]:r for r in rows if r["group"]==level+"-fixed"}
        fl={r["seed"]:r for r in rows if r["group"]==level+"-floating"}
        require(set(ff)==set(fl),"Unpaired seeds")
        for seed in sorted(ff):
            x,y=ff[seed],fl[seed]
            require(x["base"]==y["base"] and x["fruit_z"]==y["fruit_z"],"Scene mismatch")
            paired.append({"level":level,"seed":seed,"fixed_reach":x["reach_at_close"],
                           "floating_reach":y["reach_at_close"],"fixed_grasp":x["valid_grasp"],
                           "floating_grasp":y["valid_grasp"],
                           "floating_minus_fixed_close_error_m":y["close_pos_error_m"]-x["close_pos_error_m"]})
    csv_write(out/"grasp_paired.csv",paired)
    write_json(out/"summary.json",{"protocol":plan["protocol"],"n":len(rows),"groups":gs,"paired":paired})
    save_motion([r for r in rows if r["experiment"]=="motion"],out)
    save_grasp([r for r in gs if r["group"]!="motion"],out)
    save_pair_trace(out,rows)
    for r in gs:
        if r["group"]=="motion":
            print(f"MOTION {r['level']:>4} {r['speed']:>4}: peak base {100*r['base_pos_peak_m']:.3f} cm, "
                  f"attitude {r['base_angle_peak_deg']:.3f} deg, rotor {100*r['motor_peak_fraction']:.1f}%")
        else:
            print(f"GRASP {r['group']:>12}: reach {r['reached']}/{r['n']}, grasp {r['grasped']}/{r['n']}, "
                  f"both {r['reach_and_grasp']}/{r['reached']} reached, "
                  f"close error {100*r['close_pos_error_m']:.3f} cm")
    print("[DONE]",out)


if __name__=="__main__":
    main()
