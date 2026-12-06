"""Extra v2 diagnostic metrics; keep the original strict grasp label."""
import numpy as np
from scipy.spatial.transform import Rotation
from plan import DT, CONTACT_N, REACH_M, REACH_DEG, GRASP_X_OFFSET, GRASP_Z_OFFSET, FRUIT_X


def vec(row,name,n=3):
    return np.array([row[f"{name}_{i}"] for i in range(n)])


def extra_metrics(rows,case,fk):
    before = [r for r in rows if r["phase"]=="align"][-1]
    ideal = np.array([FRUIT_X-GRASP_X_OFFSET,0,case["fruit_z"]+GRASP_Z_OFFSET])
    ee = vec(before,"ee_pos")
    ref = vec(before,"ee_ref_pos")
    fruit = vec(before,"fruit_pos")
    actual_error = ee-ideal
    tracking_error = ee-ref
    # Separate intended grasp-pose bias, base-induced tracking error and
    # joint-motion component. Kinematic decomposition is at the same instant.
    p_ref,_ = fk.fk(vec(before,"q_ref",4))
    p_actual,_ = fk.fk(vec(before,"q_actual",4))
    R = Rotation.from_quat(vec(before,"base_quat",4)[[1,2,3,0]])
    base_error = vec(before,"base_pos")-vec(before,"base_ref")+R.apply(p_ref)-p_ref
    arm_error = R.apply(p_actual-p_ref)
    residual = tracking_error-base_error-arm_error
    active = [r for r in rows if r["phase"]!="settle"]
    after = [r for r in rows if r["phase"] in ("close","pull","retain")]
    end = [r for r in rows if r["phase"]=="retain"][-round(0.3/DT):]
    lc = np.array([r["force_L_N"]>CONTACT_N for r in after])
    rc = np.array([r["force_R_N"]>CONTACT_N for r in after])
    both = lc&rc
    longest = streak = 0
    for flag in both:
        streak=streak+1 if flag else 0
        longest=max(streak,longest)
    kind = ("NO_CONTACT" if not (lc|rc).any() else
            "NO_BILATERAL_CONTACT" if not both.any() else
            "SHORT_BILATERAL_CONTACT" if longest*DT<0.3-1e-8 else "SUSTAINED_CONTACT")
    return {
        "reach_nominal_at_close":bool(np.linalg.norm(actual_error)<=REACH_M and
                                      before["ee_angle_error_deg"]<=REACH_DEG),
        "nominal_pos_error_m":float(np.linalg.norm(actual_error)),
        "nominal_z_error_mm":float(1000*actual_error[2]),
        "tracking_z_error_mm":float(1000*tracking_error[2]),
        "fruit_relative_z_error_mm":float(1000*(ee[2]-fruit[2]-GRASP_Z_OFFSET)),
        "preclosure_fruit_displacement_m":float(np.linalg.norm(fruit-[FRUIT_X,0,case["fruit_z"]])),
        "base_induced_error_m":float(np.linalg.norm(base_error)),
        "base_induced_z_error_mm":float(1000*base_error[2]),
        "arm_component_z_error_mm":float(1000*arm_error[2]),
        "fk_residual_m":float(np.linalg.norm(residual)),
        "contact_diagnosis":kind,
        "post_close_bilateral_longest_s":longest*DT,
        "retained_bilateral_final_0p3s":bool(end and all(min(r["force_L_N"],r["force_R_N"])>CONTACT_N for r in end)),
        "peak_correction_rad":max(r["correction_norm_rad"] for r in active),
    }
