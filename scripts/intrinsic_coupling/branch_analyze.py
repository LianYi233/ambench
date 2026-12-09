#!/usr/bin/env python3
"""Summarize the 14 scene-validation cases. No algorithm efficacy claim."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from plan import require,digest,write_json
from branch_plan import check_plan,verify_case,PROTOCOL
from grasp_analyze import csv_write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",type=Path,required=True)
    a=p.parse_args();plan=check_plan(a.plan);out=a.plan.parent;rows=[]
    for c in plan["cases"]:
        verify_case(a.plan,c["id"])
        r=json.loads((out/"trials"/c["id"]/"summary.json").read_text())
        for k in ("level","kind","base_mode","fruit_root_m","seed","depth_error_mm","height_from_bbox_center_mm"):
            require(c[k]==r[k],f"Trial field mismatch {c['id']}: {k}")
        rows.append(r)
    csv_write(out/"scene_trials.csv",rows)
    nominal=[r for r in rows if r["kind"]=="nominal"]
    holds=[r for r in rows if r["kind"]=="hold"]
    bad=[r["id"] for r in rows if r["status"]!="VALID"]
    nominal_collisions=[r["id"] for r in nominal if r["max_branch_robot_force_sum_N"]>.1]
    # Gate for the next development step, not for selecting scientific data.
    # Require all nominal trials and hold controls to work with no detected
    # robot-branch contacts, and no invalid init in the 14-case smoke set.
    ready=(not bad and all(r["hold_ok"] for r in holds) and
           all(r["retained_grasp"] for r in nominal) and not nominal_collisions)
    summary={"protocol":PROTOCOL,"n":len(rows),"invalid_initializations":bad,
             "hold_passed":sum(r["hold_ok"] is True for r in holds),"hold_total":len(holds),
             "nominal_retained":sum(r["retained_grasp"] is True for r in nominal),
             "nominal_total":len(nominal),"nominal_robot_branch_contact_cases":nominal_collisions,
             "ready_for_next_scene_stage":bool(ready),"cases":rows,
             "note":"Smoke is not a generalization test. Branch/stem are rigid kinematic cylinders; anchor separation is a geometry proxy for detachment. Difficult cases are retained regardless of grasp outcome."}
    write_json(out/"branch_smoke_summary.json",summary)
    print("[BRANCH SMOKE]",json.dumps({k:v for k,v in summary.items() if k!="cases"},indent=2))
    for r in rows:
        print(r["id"],r["status"],"retained",r["retained_grasp"],"branch N",round(r["max_branch_robot_force_sum_N"],3),
              "anchor m",round(r["final_anchor_separation_m"],4))
    if not ready:print("[REVIEW REQUIRED] Inspect videos and failure/geometry diagnostics before 2D response collection.")


if __name__=="__main__":main()
