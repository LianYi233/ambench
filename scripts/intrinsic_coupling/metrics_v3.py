"""V3 grasp diagnostics; original strict success is unchanged."""
import numpy as np
from plan import CONTACT_N, DT, FRUIT_X
from grasp_metrics import vec


def v3_metrics(rows,case,fk):
    pre=[r for r in rows if r["phase"]=="align"][-1]
    active=[r for r in rows if r["phase"]!="settle"]
    after=[r for r in rows if r["phase"] in ("close","pull","retain")]
    pull=[r for r in rows if r["phase"] in ("pull","retain")]
    flags=np.array([min(r["force_L_N"],r["force_R_N"])>CONTACT_N for r in after])
    any_contact=any(max(r["force_L_N"],r["force_R_N"])>CONTACT_N for r in after)
    start=np.array([FRUIT_X,0,case["fruit_z"]])
    fruit=np.array([vec(r,"fruit_pos") for r in after])
    ee=np.array([vec(r,"ee_pos") for r in after])
    final=fruit[-1]
    # Only descriptive proxies, not a measurement of joint breakage.
    lost_contact=bool(flags.any() and not flags[-round(0.3/DT):].any())
    drop_after_contact=bool(lost_contact and
        np.min(fruit[np.flatnonzero(flags)[0]:,2]) < start[2]-0.10)
    valid=any(bool(r["valid_grasp"]) for r in rows)
    return {
        "close_requested_correction_mm":pre["requested_correction_mm"],
        "close_applied_command_z_mm":pre["applied_command_z_mm"],
        "close_abs_tracking_z_mm":abs(1000*(pre["ee_pos_2"]-pre["ee_ref_pos_2"])),
        "active_correction_limited_fraction":float(np.mean([r["command_limited"] for r in active])),
        "actual_joint_tracking_rms_rad":float(np.sqrt(np.mean([r["actual_joint_tracking_rmse_rad"]**2 for r in active]))),
        "any_contact_after_close":bool(any_contact),
        "bilateral_established":bool(flags.any()),
        "lost_bilateral_before_end":lost_contact,
        "drop_after_contact_proxy":drop_after_contact,
        "final_fruit_dx_mm":float(1000*(final[0]-start[0])),
        "final_fruit_dz_mm":float(1000*(final[2]-start[2])),
        "max_fruit_pullback_mm":float(1000*np.max(start[0]-fruit[:,0])),
        "pull_vertical_tracking_rmse_mm":float(1000*np.sqrt(np.mean([(r["ee_pos_2"]-r["ee_ref_pos_2"])**2 for r in pull]))),
        "first_bilateral_time_s":float(after[np.flatnonzero(flags)[0]]["t_s"]) if flags.any() else None,
        "last_bilateral_time_s":float(after[np.flatnonzero(flags)[-1]]["t_s"]) if flags.any() else None,
        "failure_stage":"SUCCESS" if valid else (
            "NO_CONTACT" if not any_contact else "NO_BILATERAL" if not flags.any()
            else "DROP_PROXY" if drop_after_contact else "OTHER_POST_CONTACT"),
    }
