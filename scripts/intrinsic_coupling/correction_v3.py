"""Matched vertical static and measured-base-pose correction.

No fruit state, future observations, contact, or grasp outcome is used.
Both modes use the same local task-space correction, DLS mapping, damping,
joint limits, magnitude limit, rate limit and filtering.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from plan import DT, MAX_SPEED, require

STATIC_MM = 3.6  # fixed from v2 observations, never fitted on v3 evaluation
MAX_CORRECTION_MM = 25.0
MAX_DELTA_RAD = 0.15
MAX_DELTA_RATE = 1.0
DAMPING = 0.03
ORI_WEIGHT = 0.25
FILTER_ALPHA = 0.25


class VerticalCorrection:
    def __init__(self, fk, lower, upper, q0, mode):
        require(mode in ("static","dynamic"), "Invalid correction mode")
        self.fk, self.mode = fk,mode
        self.lo=np.maximum(fk.lo,np.asarray(lower))
        self.hi=np.minimum(fk.hi,np.asarray(upper))
        self.prev=np.asarray(q0,dtype=float).copy()
        self.delta=np.zeros(4)
        self.requested_mm=0.0
        self.limited=False

    def command(self,q,base_ref,base_pos,base_wxyz,phase):
        q=np.asarray(q,dtype=float)
        self.limited=False
        if phase=="settle":
            self.prev=q.copy()
            self.delta[:]=0
            self.requested_mm=0.0
            return q
        p,r=self.fk.fk(q)
        if self.mode=="static":
            desired_mm=STATIC_MM
        else:
            R=Rotation.from_quat(np.asarray(base_wxyz)[[1,2,3,0]])
            base_term=np.asarray(base_pos)-np.asarray(base_ref)+R.apply(p)-p
            desired_mm=-1000*float(base_term[2])
        self.requested_mm=float(np.clip(desired_mm,-MAX_CORRECTION_MM,MAX_CORRECTION_MM))
        self.limited=abs(desired_mm-self.requested_mm)>1e-9
        # Use the identical nominal-frame vertical correction in both modes.
        # Preserve nominal x/y and orientation as far as the 4-DOF arm permits.
        e=np.array([0,0,self.requested_mm/1000,0,0,0])
        J=np.zeros((6,4))
        eps=1e-4
        for j in range(4):
            qp=q.copy();qp[j]+=eps
            pp,rr=self.fk.fk(qp)
            J[:,j]=np.r_[(pp-p)/eps,ORI_WEIGHT*(rr*r.inv()).as_rotvec()/eps]
        unconstrained=np.linalg.solve(J.T@J+DAMPING**2*np.eye(4),J.T@e)
        raw=np.clip(unconstrained,-MAX_DELTA_RAD,MAX_DELTA_RAD)
        self.limited |= bool(np.any(abs(raw-unconstrained)>1e-9))
        step=FILTER_ALPHA*(raw-self.delta)
        bounded=np.clip(step,-MAX_DELTA_RATE*DT,MAX_DELTA_RATE*DT)
        self.limited |= bool(np.any(abs(bounded-step)>1e-9))
        target=q+self.delta+bounded
        # Intersect limits, not successive clipping that could violate a bound.
        lo=np.maximum.reduce([self.lo,self.prev-MAX_SPEED*DT,q-MAX_DELTA_RAD])
        hi=np.minimum.reduce([self.hi,self.prev+MAX_SPEED*DT,q+MAX_DELTA_RAD])
        require(np.all(lo<=hi+1e-10),"Empty feasible correction interval")
        cmd=np.clip(target,lo,hi)
        require(np.isfinite(cmd).all(),"Nonfinite corrected command")
        self.limited |= bool(np.any(abs(target-cmd)>1e-9))
        self.delta=cmd-q
        self.prev=cmd.copy()
        return cmd
