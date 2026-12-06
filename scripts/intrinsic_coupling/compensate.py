"""Measured-base-pose feedforward correction for the same nominal arm trajectory.

No fruit pose, contact oracle, success flag, or candidate offset is used.
This is one-way arm compensation, not a whole-body optimization controller.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from plan import DT, MAX_SPEED


class BaseCompensator:
    def __init__(self, fk, lower, upper, q0):
        self.fk = fk
        self.lo = np.maximum(fk.lo, np.asarray(lower))
        self.hi = np.minimum(fk.hi, np.asarray(upper))
        self.prev = np.asarray(q0, dtype=float).copy()
        self.delta = np.zeros(4)

    def command(self, q, base_ref, base_pos, base_wxyz, phase):
        q = np.asarray(q, dtype=float)
        if phase == "settle":
            self.prev = q.copy()
            self.delta[:] = 0
            return q
        # World reference is identical across groups, including any deliberately
        # biased grasp target. Correct only measured departure of the base.
        R = Rotation.from_quat(np.asarray(base_wxyz)[[1,2,3,0]])
        p_ref, r_ref = self.fk.fk(q)
        desired_p = R.inv().apply(np.asarray(base_ref)+p_ref-base_pos)
        desired_r = R.inv()*r_ref
        weight = 0.25
        e = np.r_[desired_p-p_ref, weight*(desired_r*r_ref.inv()).as_rotvec()]
        J = np.zeros((6,4))
        eps = 1e-4
        for j in range(4):
            qp = q.copy()
            qp[j] += eps
            p,r = self.fk.fk(qp)
            J[:,j] = np.r_[(p-p_ref)/eps, weight*(r*r_ref.inv()).as_rotvec()/eps]
        # Damped least squares, bounded joint correction and rate.
        raw = np.linalg.solve(J.T@J+0.03**2*np.eye(4), J.T@e)
        raw = np.clip(raw,-0.15,0.15)
        wanted = self.delta+np.clip(0.25*(raw-self.delta),-1.0*DT,1.0*DT)
        cmd = np.clip(q+wanted,self.lo,self.hi)
        cmd = np.clip(cmd,self.prev-MAX_SPEED*DT,self.prev+MAX_SPEED*DT)
        self.delta = cmd-q
        self.prev = cmd.copy()
        return cmd
