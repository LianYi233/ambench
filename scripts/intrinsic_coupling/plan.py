#!/usr/bin/env python3
"""Offline URDF-only planning for the two intrinsic-coupling experiments."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
URDF = ROOT / "source/ambench/ambench/assets/robots/urdf/hexa_scorpion.urdf"
ARM = ("arm_link1_pitch_joint", "arm_link2_pitch_joint",
       "arm_link3_pitch_joint", "arm_link4_roll_joint")
DT = 1 / 120
DISTANCES = {"near": 0.65, "mid": 0.82, "far": 0.99}
FRUIT_X = 1.92
BASE_Z = 1.0
FRUIT_Z = 1.30
GRASP_X_OFFSET = 0.17
GRASP_Z_OFFSET = 0.035
APPROACH_M = 0.12
PULL_M = 0.15
REACH_M = 0.02
REACH_DEG = 5.0
CONTACT_N = 0.1
MAX_SPEED = 4.5  # below FA-Hexa's 5 rad/s actuator limit


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class ArmFK:
    """Read the actual base_link -> ee_link URDF chain; no floating-base IK."""
    def __init__(self, path=URDF):
        root = ET.parse(path).getroot()
        joints = {j.find("child").attrib["link"]: j for j in root.findall("joint")}
        chain, child = [], "ee_link"
        while child != "base_link":
            j = joints[child]
            child = j.find("parent").attrib["link"]
            chain.append(j)
        self.chain = []
        lower, upper, names = [], [], []
        for j in reversed(chain):
            origin = j.find("origin")
            attrs = {} if origin is None else origin.attrib
            xyz = np.fromstring(attrs.get("xyz", "0 0 0"), sep=" ")
            rpy = np.fromstring(attrs.get("rpy", "0 0 0"), sep=" ")
            rot = Rotation.from_euler("xyz", rpy)
            typ = j.attrib["type"]
            require(typ in ("fixed", "revolute"), f"Unexpected joint type: {typ}")
            idx, axis = None, None
            if typ == "revolute":
                idx = len(names)
                names.append(j.attrib["name"])
                axis = np.fromstring(j.find("axis").attrib["xyz"], sep=" ")
                axis /= np.linalg.norm(axis)
                lim = j.find("limit").attrib
                lower.append(float(lim["lower"]))
                upper.append(float(lim["upper"]))
            self.chain.append((xyz, rot, idx, axis))
        require(tuple(names) == ARM, f"Unexpected arm chain {names}")
        self.lo = np.asarray(lower) + 1e-5
        self.hi = np.asarray(upper) - 1e-5

    def fk(self, q):
        p, r = np.zeros(3), Rotation.identity()
        for xyz, rot, idx, axis in self.chain:
            p += r.apply(xyz)
            r = r * rot
            if idx is not None:
                r = r * Rotation.from_rotvec(axis * q[idx])
        return p, r

    def ik(self, target, previous=None):
        target = np.asarray(target, dtype=float)

        def residual(q):
            p, r = self.fk(q)
            return np.r_[p - target, 0.25 * r.as_rotvec()]

        starts = ([] if previous is None else [previous]) + [
            [1, 1.5, 0.5, 0], [0.5, 1, 0.5, 0], [1.6, 2, 0.4, 0]]
        for start in starts:
            q = least_squares(residual, np.clip(start, self.lo, self.hi),
                              bounds=(self.lo, self.hi), max_nfev=120,
                              ftol=1e-11, xtol=1e-11, gtol=1e-11).x
            p, r = self.fk(q)
            if np.linalg.norm(p-target) < 0.001 and r.magnitude() < 0.01:
                return q
        raise RuntimeError(f"Common fixed-base IK infeasible: {target.tolist()}")

    def path(self, start, goal, previous=None):
        qs = []
        for p in np.linspace(start, goal, 17):
            qs.append(self.ik(p, qs[-1] if qs else previous))
        return np.asarray(qs)


def segment(name, q, duration, gripper):
    return {"phase": name, "duration_s": duration,
            "knots": np.asarray(q, dtype=float).reshape(-1, 4).tolist(),
            "gripper": float(gripper)}


def samples(segments, dt=DT):
    """Yield identical joint targets for both base conditions, minimum-jerk progress."""
    for s in segments:
        q = np.asarray(s["knots"], dtype=float)
        n = round(s["duration_s"]/dt)
        require(n > 0 and abs(n*dt-s["duration_s"]) < 1e-6, "Noninteger phase duration")
        for i in range(1, n+1):
            u = i/n
            w = u**3*(10 + u*(-15 + 6*u))
            target = np.array([np.interp(w, np.linspace(0,1,len(q)), q[:,j])
                               for j in range(4)])
            yield s["phase"], target, s["gripper"]


def validate_segments(fk, q0, segments):
    """Check interpolated commands as well as IK knots; never skip an infeasible seed."""
    last = np.asarray(q0)
    max_speed = 0.0
    for s in segments:
        q = np.asarray(s["knots"])
        require(np.max(abs(q[0]-last)) < 1e-4, f"Joint discontinuity at {s['phase']}")
        require(np.all(q >= fk.lo-1e-8) and np.all(q <= fk.hi+1e-8), "Joint limit")
        p0,_ = fk.fk(q[0])
        p1,_ = fk.fk(q[-1])
        for i, (_, curr, _) in enumerate(samples([s])):
            max_speed = max(max_speed, float(np.max(abs(curr-last))/DT))
            last = curr
            u = (i+1)/round(s["duration_s"]/DT)
            w = u**3*(10+u*(-15+6*u))
            p,r = fk.fk(curr)
            require(np.linalg.norm(p-(p0+w*(p1-p0))) < 0.003 and r.magnitude() < 0.02,
                    f"Interpolated Cartesian path invalid at {s['phase']}")
    require(max_speed <= MAX_SPEED, f"Planned speed {max_speed:.3f} exceeds limit")
    return max_speed


def motion_cases(fk, n, seed):
    base = [0.0, 0.0, BASE_Z]
    start = np.array([0.30, 0.0, FRUIT_Z-BASE_Z+GRASP_Z_OFFSET])
    q0 = fk.ik(start)
    cases = []
    for level, x in (("hold", 0.30), ("near", 0.45), ("mid", 0.65), ("far", 0.80)):
        q = fk.path(start, [x, 0.0, start[2]], q0)
        speeds = (("hold", 2.0),) if level == "hold" else (("slow", 2.0), ("fast", 0.8))
        for speed, duration in speeds:
            seg = [segment("settle", q0, 2.0, 1),
                   segment("motion", q, duration, 1),
                   segment("hold", q[-1], 4.0-duration, 1)]
            vmax = validate_segments(fk, q0, seg)
            for s in range(seed, seed+n):
                cases.append({"id": f"motion-{level}-{speed}-{s}", "experiment": "motion",
                              "group": "motion", "base_mode": "floating", "level": level,
                              "speed": speed, "seed": s, "base": base,
                              "fruit_z": FRUIT_Z, "q0": q0.tolist(), "segments": seg,
                              "nominal_extension_m": x, "planned_max_joint_speed_rad_s": vmax})
    return cases


def grasp_cases(fk, n, seed):
    cases = []
    for level, distance in DISTANCES.items():
        base = np.array([FRUIT_X-distance, 0.0, BASE_Z])
        nominal = np.array([distance-GRASP_X_OFFSET-APPROACH_M, 0,
                            FRUIT_Z+GRASP_Z_OFFSET-BASE_Z])
        q0 = fk.ik(nominal)
        for s in range(seed, seed+n):
            # Deliberately paired, small target-height variation within the common workspace.
            z = float(FRUIT_Z + np.random.default_rng(s).uniform(-0.02, 0.02))
            target = np.array([distance-GRASP_X_OFFSET, 0.0, z+GRASP_Z_OFFSET-BASE_Z])
            pre = target - np.array([APPROACH_M, 0, 0])
            pull = target - np.array([PULL_M, 0, 0])
            q_pre = fk.path(nominal, pre, q0)
            q_grasp = fk.path(pre, target, q_pre[-1])
            q_pull = fk.path(target, pull, q_grasp[-1])
            seg = [segment("settle", q0, 2.0, 1),
                   segment("prepare", q_pre, 1.0, 1),
                   segment("approach", q_grasp, 1.5, 1),
                   segment("align", q_grasp[-1], 0.5, 1),
                   segment("close", q_grasp[-1], 0.6, -1),
                   segment("pull", q_pull, 1.5, -1),
                   segment("retain", q_pull[-1], 1.0, -1)]
            vmax = validate_segments(fk, q0, seg)
            for mode in ("fixed", "floating"):
                group = level+"-"+mode
                cases.append({"id": f"grasp-{group}-{s}", "experiment": "grasp",
                              "group": group, "base_mode": mode, "level": level, "seed": s,
                              "base": base.tolist(), "fruit_z": z, "q0": q0.tolist(),
                              "segments": seg, "distance_m": distance,
                              "grasp_link_target_w": (base+target).tolist(),
                              "planned_max_joint_speed_rad_s": vmax})
    return cases


def make_plan(n_motion, n_grasp, seed):
    require(n_motion > 0 and n_grasp > 0, "Positive repeat counts required")
    fk = ArmFK()
    cases = motion_cases(fk, n_motion, seed) + grasp_cases(fk, n_grasp, seed)
    require(len({c["id"] for c in cases}) == len(cases), "Duplicate case ID")
    return {"protocol": "intrinsic-coupling-v1", "urdf_sha256": digest(URDF),
            "dt": DT, "n_motion": n_motion, "n_grasp": n_grasp, "seed": seed,
            "reach_position_m": REACH_M, "reach_orientation_deg": REACH_DEG,
            "contact_diagnostic_N": CONTACT_N,
            "contact": {"stiffness": 5000, "damping": 10, "stable_s": 0.3},
            "cases": cases}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-motion", type=int, default=5)
    p.add_argument("--n-grasp", type=int, default=10)
    p.add_argument("--seed", type=int, default=2000)
    a = p.parse_args()
    path = a.out / "plan.json"
    if path.exists():
        old = json.loads(path.read_text())
        require(old["protocol"] == "intrinsic-coupling-v1" and
                old["urdf_sha256"] == digest(URDF) and
                (old["n_motion"],old["n_grasp"],old["seed"]) ==
                (a.n_motion,a.n_grasp,a.seed), "Existing plan differs; use a new output directory")
        print("[PLAN EXISTS]", path)
        return
    plan = make_plan(a.n_motion, a.n_grasp, a.seed)
    write_json(path, plan)
    print(f"[PLAN OK] {len(plan['cases'])} trials; all IK paths and command speeds validated")
    print(path)


if __name__ == "__main__":
    main()
