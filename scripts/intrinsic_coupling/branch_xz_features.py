"""Causal pre-pull telemetry for future CBAG-2D calibration.

Filtered fruit/branch force is simulator-labelled diagnostic evidence.
Only total per-finger normal-force resultants, width and robot state enter
the observation feature dictionary. No fruit coordinates, identity,
success, future pull rows or privileged branch-force channels enter it.
"""
import numpy as np
from plan import DT,CONTACT_N,require

CLOSE_STEPS=round(.6/DT)
TAIL_STEPS=round(.15/DT)


def number(row,k):
    v=float(row[k])
    require(np.isfinite(v),f"Nonfinite {k}")
    return v


def normal_force(rows):
    v=np.array([[number(r,f"net_contact_{i}") for i in range(6)] for r in rows]).reshape(-1,2,3)
    return np.linalg.norm(v,axis=-1)


def force_features(rows):
    """Full closure + trailing 0.15 s; total contact resultant magnitudes."""
    require(len(rows)==CLOSE_STEPS and all(r["phase"]=="close" for r in rows),"Incomplete closure")
    f=normal_force(rows);tail=f[-TAIL_STEPS:]
    mn=tail.min(axis=1);mx=tail.max(axis=1)
    w=np.array([number(r,"gripper_width_m") for r in rows])
    present=f>CONTACT_N
    first=[]
    for j in range(2):
        ids=np.flatnonzero(present[:,j])
        first.append(float(ids[0]*DT) if len(ids) else None)
    return {"net_min_force_median_N":float(np.median(mn)),
            "net_balance_median":float(np.median(mn/np.maximum(mx,1e-9))),
            "net_bilateral_fraction":float(np.mean(mn>CONTACT_N)),
            "width_tail_median_m":float(np.median(w[-TAIL_STEPS:])),
            "width_tail_change_m":float(w[-1]-w[-TAIL_STEPS]),
            "net_peak_left_N":float(f[:,0].max()),"net_peak_right_N":float(f[:,1].max()),
            "net_contact_fraction_left":float(present[:,0].mean()),
            "net_contact_fraction_right":float(present[:,1].mean()),
            "first_contact_left_s":first[0],"first_contact_right_s":first[1],
            "closure_base_pos_peak_m":max(number(r,"base_pos_error_m") for r in rows),
            "closure_base_angle_peak_deg":max(number(r,"base_angle_error_deg") for r in rows),
            "closure_base_linear_speed_peak_mps":max(float(np.linalg.norm([number(r,f"base_lin_vel_{i}") for i in range(3)])) for r in rows),
            "closure_base_angular_speed_peak_radps":max(float(np.linalg.norm([number(r,f"base_ang_vel_{i}") for i in range(3)])) for r in rows)}


def collision_hit(force,consecutive,guard):
    """One-step update, using branch-to-robot simulator filters only."""
    require(np.isfinite(force) and force>=0,"Invalid collision telemetry")
    n=consecutive+1 if force>=guard["sustained_force_N"] else 0
    if force>=guard["instant_force_N"]:return n,"instant_force_limit"
    if n>=guard["sustained_steps"]:return n,"sustained_force_limit"
    return n,None
