#!/usr/bin/env python3
"""CBAG forced-pull response calibration and held-out policy comparison."""
import argparse
import csv
import json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plan import require,digest,write_json
from grip_control import accept,PROVISIONAL_GATE
from grasp_analyze import csv_write
from agent_plan import PROTOCOL,SEEDS,MODES,check_plan,key,agent_hashes
from agent_policy import MODEL_VERSION,CBAGSupervisor,Observation,METHOD_NAME,METHOD_ACRONYM,method_label
from grip_boundary_analyze import confusion,transitions


def load(path):
    p=check_plan(json.loads(path.read_text()));sha=digest(path)
    rows=[]
    for c in p["cases"]:
        folder=path.parent/"trials"/c["id"];f=folder/"summary.json"
        require(f.is_file(),f"Missing trial {c['id']}")
        r=json.loads(f.read_text())
        require(r["id"]==c["id"] and r["protocol"]==PROTOCOL and r["plan_sha256"]==sha,
                f"Trial identity mismatch {c['id']}")
        for field in ("level","speed","offset_mm","seed","control_mode","fruit_z","forced_shift_mm","method_label"):
            require(c[field]==r[field],f"Trial field mismatch: {field}")
        require(r["status"] in ("VALID","INVALID_INIT"),"Unknown status")
        if r["status"]=="VALID":
            require((folder/"trajectory.csv").is_file(),"Missing trajectory")
            attempts=r["attempts"]
            require(len(attempts)==1+r["retry_count"] and len(attempts)<=3,"Wrong number of attempts")
            require(all(a["attempt"]==i and bool(a["accepted"])==accept(a["quality"],p["gate"])
                        for i,a in enumerate(attempts)),"Gate/attempt mismatch")
            require(attempts[0]["shift_mm"]==0 and r["final_shift_mm"]==attempts[-1]["shift_mm"],
                    "Shift mismatch")
            if c["control_mode"]=="center_probe":
                require(r["retry_count"]==1 and r["final_shift_mm"]==c["forced_shift_mm"]
                        and r["pull_executed"],"Forced response must pull after one matched retry")
            elif c["control_mode"]=="center_pose":
                require(r["retry_count"]==0 and r["pull_executed"],"No-retry control changed")
            else:
                require(bool(r["pull_executed"])==bool(attempts[-1]["accepted"]),
                        "Gate/authority mismatch")
                require(not any(a["accepted"] for a in attempts[:-1]),"Probe after accepted contact")
                if c["control_mode"]=="center_retry":
                    require([a["shift_mm"] for a in attempts[1:]]==c["retry_schedule_mm"][:r["retry_count"]],
                            "Fixed baseline schedule changed")
                else:
                    ag=CBAGSupervisor(p["response_model"],p["gate"],
                        "active" if c["control_mode"]=="center_agent" else "frozen")
                    decisions=r["supervisor_decisions"]
                    require(len(decisions)==len(attempts),"Missing agent decisions")
                    for i,a in enumerate(attempts):
                        ag.observe(Observation(int(a["shift_mm"]),a["measured_center_shift_mm"],a["quality"]))
                        feasible=[s for s in c["candidate_shifts_mm"] if f"{a['shift_mm']}:{s}" in c["shift_paths"]]
                        computed=ag.decide(feasible)
                        require(computed["action"]==decisions[i]["action"] and
                                computed.get("shift_mm")==decisions[i].get("shift_mm"),"Decision replay mismatch")
                        if i+1<len(attempts):
                            require(computed["action"]=="PROBE" and computed["shift_mm"]==attempts[i+1]["shift_mm"],
                                    "Executed probe differs from decision")
                        else:
                            require(computed["action"]==("PULL" if r["pull_executed"] else "ABORT"),
                                    "Final decision mismatch")
        rows.append(r)
    return p,rows


def scan(path,p,rows):
    out=path.parent
    grouped=defaultdict(list)
    for r in rows:grouped[key(r)].append(r)
    # Keep the within-condition intervention design paired. Report failures
    # due to initialization; never discard task failures or rejected gates.
    excluded=[list(k) for k,rr in grouped.items() if any(r["status"]!="VALID" for r in rr)]
    usable=[r for k,rr in grouped.items() if list(k) not in excluded for r in rr]
    cells=[]
    for sign,shifts in ((-1,(0,12,24,36)),(1,(0,-12))):
        for shift in shifts:
            rr=[r for r in usable if np.sign(r["offset_mm"])==sign and r["final_shift_mm"]==shift]
            if not rr:continue
            cells.append({"bias_sign":sign,"shift_mm":shift,"n":len(rr),
                "retained":sum(r["retained_grasp"] for r in rr),
                "gate_accepted":sum(r["attempts"][-1]["accepted"] for r in rr),
                "reject_but_retained":sum(not r["attempts"][-1]["accepted"] and r["retained_grasp"] for r in rr),
                "pass_but_failed":sum(r["attempts"][-1]["accepted"] and not r["retained_grasp"] for r in rr),
                "min_force_N":float(np.mean([r["last_contact_quality"]["min_force_N"] for r in rr])),
                "balance":float(np.mean([r["last_contact_quality"]["balance"] for r in rr])),
                "actual_center_z_mm":float(np.mean([r["last_close_center_fruit_z_mm"] for r in rr]))})
    csv_write(out/"response_cells.csv",cells)
    samples=[{"id":r["id"],"center_fruit_z_mm":r["last_close_center_fruit_z_mm"],
              "quality":r["last_contact_quality"],"accepted":r["attempts"][-1]["accepted"],
              "retained":r["retained_grasp"]} for r in usable]
    model_ready=(len(samples)>=40 and len({r["retained"] for r in samples})==2
                 and len(cells)==6 and all(r["n"]>=6 for r in cells))
    result={"method_name":METHOD_NAME,"method_acronym":METHOD_ACRONYM,"stage":"response","planned":len(rows),"valid_paired_trials":len(usable),
            "excluded_conditions":excluded,"cells":cells,"model_ready":model_ready,
            "initialization_rejections":sum(sum(x["status"]!="ok" for x in r["init_attempts"]) for r in rows),
            "note":"Sign-directed interventions are diagnostic, not an online recovery policy. Model is fit only from final forced-pull response samples; ground-truth height used offline only."}
    write_json(out/"response_summary.json",result)
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for sign,label in ((-1,"Negative bias"),(1,"Positive bias")):
        c=sorted([r for r in cells if r["bias_sign"]==sign],key=lambda r:r["shift_mm"])
        if c:
            axes[0].plot([r["shift_mm"] for r in c],[r["min_force_N"] for r in c],marker="o",label=label)
            axes[1].plot([r["shift_mm"] for r in c],[100*r["retained"]/r["n"] for r in c],marker="o",label=label)
    axes[0].axhline(p["gate"]["min_force_N"],ls="--",color="gray",label="Frozen gate")
    for ax in axes:ax.set_xlabel("Forced regrasp offset (mm)");ax.grid(alpha=.2);ax.legend()
    axes[0].set_ylabel("Median min finger force (N)")
    axes[1].set_ylabel("Retained grasp (%)");axes[1].set_ylim(0,105)
    fig.savefig(out/"response_curves.png",dpi=200);plt.close(fig)
    print("[RESPONSE]",json.dumps(result),flush=True)
    require(model_ready,"Insufficient valid response coverage; inspect response_summary.json, do not start pilot")
    model={"version":MODEL_VERSION,"method_name":METHOD_NAME,"method_acronym":METHOD_ACRONYM,"seeds":list(SEEDS["response"]),"samples":samples,
           "selection":p["selection"],"gate":p["gate"],"calibration_sha256":p["calibration_sha256"],
           "response_plan_sha256":digest(path),"agent_source_sha256":agent_hashes()}
    write_json(out/"response_model.json",model)
    print("[MODEL READY]",len(samples),"forced final grasp samples",flush=True)


def pilot(path,p,rows):
    out=path.parent;groups=defaultdict(dict)
    for r in rows:groups[key(r)][r["control_mode"]]=r
    excluded=[];pairs=[]
    for k,m in sorted(groups.items()):
        require(set(m)==set(MODES),"Incomplete policy pairing")
        if any(r["status"]!="VALID" for r in m.values()):excluded.append(list(k))
        else:pairs.append(m)
    require(bool(pairs),"No valid matched conditions")
    def describe(pp):
        return [{"mode":m,"method_label":method_label(m),"n":len(pp),"retained":sum(t[m]["retained_grasp"] for t in pp),
                 "rate":float(np.mean([t[m]["retained_grasp"] for t in pp])) if pp else None,
                 "triggered":sum(t[m]["retry_count"]>0 for t in pp),
                 "mean_retries":float(np.mean([t[m]["retry_count"] for t in pp])) if pp else None,
                 "mean_elapsed_s":float(np.mean([t[m]["elapsed_s"] for t in pp])) if pp else None,
                 "abort":sum(not t[m]["pull_executed"] for t in pp),
                 "recovered_vs_pose":sum(t[m]["retained_grasp"] and not t["center_pose"]["retained_grasp"] for t in pp),
                 "lost_vs_pose":sum(not t[m]["retained_grasp"] and t["center_pose"]["retained_grasp"] for t in pp)}
                 for m in MODES]
    summary=describe(pairs)
    signs={label:describe([m for m in pairs if np.sign(m["center_pose"]["offset_mm"])==s])
           for s,label in ((-1,"negative"),(0,"nominal"),(1,"positive"))}
    changes={b:transitions(pairs,"center_agent",b) for b in MODES[:-1]}
    result={"method_name":METHOD_NAME,"method_acronym":METHOD_ACRONYM,"stage":"pilot","planned":len(rows),"complete_pairs":len(pairs),"excluded":excluded,
            "gate_confusion_ungated":confusion([m["center_pose"] for m in pairs]),
            "modes":summary,"by_sign":signs,"paired_agent_contrasts":changes,
            "by_seed":{str(seed):describe([m for m in pairs if m["center_pose"]["seed"]==seed]) for seed in p["seeds"]},
            "initialization_rejections":sum(sum(x["status"]!="ok" for x in r["init_attempts"]) for r in rows),
            "note":"Two seed blocks, descriptive pilot. Active vs frozen is the primary contrast for updated contact history. Both use identical calibration, candidates, attempt limits and gate."}
    write_json(out/"agent_pilot_summary.json",result)
    csv_write(out/"mode_summary.csv",summary)
    attempts=[];pair_rows=[]
    for m in pairs:
        row={k:m["center_pose"][k] for k in ("level","speed","offset_mm","seed")}
        for name,r in m.items():
            for f in ("retained_grasp","retry_count","final_shift_mm","elapsed_s","pull_executed"):
                row[name+"_"+f]=r[f]
            for a,d in zip(r["attempts"],r["supervisor_decisions"]):
                attempts.append({"id":r["id"],"mode":name,"method_label":method_label(name),"offset_mm":r["offset_mm"],"seed":r["seed"],
                        **{k:a[k] for k in ("attempt","shift_mm","accepted","measured_center_shift_mm","center_fruit_z_mm")},
                        **a["quality"],"next_action":d["action"],"next_shift_mm":d.get("shift_mm"),
                        "belief_entropy_nats":d.get("belief_entropy_nats"),"trial_retained":r["retained_grasp"]})
        pair_rows.append(row)
    csv_write(out/"paired_summary.csv",pair_rows);csv_write(out/"attempt_summary.csv",attempts)
    fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True)
    x=np.arange(3);w=.2
    for j,name in enumerate(MODES):
        vals=[next(d for d in signs[s] if d["mode"]==name)["rate"] for s in ("negative","nominal","positive")]
        ax.bar(x+(j-1.5)*w,[100*v if v is not None else np.nan for v in vals],w,label=method_label(name))
    ax.set_xticks(x,["Negative","Nominal","Positive"]);ax.set_ylabel("Retained grasp (%)")
    ax.set_ylim(0,110);ax.legend(fontsize=8);ax.grid(axis="y",alpha=.2)
    fig.savefig(out/"agent_pilot_by_bias.png",dpi=200);plt.close(fig)
    print("[CBAG PILOT]",json.dumps(result),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--plan",type=Path,required=True)
    a=ap.parse_args();p,rows=load(a.plan)
    csv_write(a.plan.parent/"trial_summary.csv",rows)
    if p["stage"]=="response":scan(a.plan,p,rows)
    else:pilot(a.plan,p,rows)


if __name__=="__main__":main()
