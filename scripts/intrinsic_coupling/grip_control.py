"""Geometry-center compensation and bounded feedback-driven retry gate."""
import numpy as np
from scipy.spatial.transform import Rotation
from plan import DT,MAX_SPEED,CONTACT_N,require
from correction_v3 import (MAX_CORRECTION_MM,MAX_DELTA_RAD,MAX_DELTA_RATE,DAMPING,ORI_WEIGHT,FILTER_ALPHA)

WINDOW_S=.15
RETRY_MM=12
MAX_RETRIES=2
PROVISIONAL_GATE={"min_force_N":.2,"balance":.25,"bilateral_fraction":.8,"width_m":.006}


class CenterCorrection:
    def __init__(self,fk,geom,lower,upper,q0,mode):
        require(mode in ("center_z","center_pose"),"Unknown center correction")
        self.fk,self.geom,self.mode=fk,geom,mode
        self.lo=np.maximum(fk.lo,lower);self.hi=np.minimum(fk.hi,upper)
        self.prev=np.asarray(q0,dtype=float).copy()
        self.delta=np.zeros(4)
        self.limited=False
        self.requested=np.zeros(3)

    def command(self,q,base_ref,base_pos,base_wxyz,phase):
        q=np.asarray(q,dtype=float)
        self.limited=False
        if phase=="settle":
            self.prev=q.copy();self.delta[:]=0;self.requested[:]=0
            return q
        p,r=self.geom.nominal(self.fk,q)
        R=Rotation.from_quat(np.asarray(base_wxyz)[[1,2,3,0]])
        if self.mode=="center_z":
            dz=-(np.asarray(base_pos)-np.asarray(base_ref)+R.apply(p)-p)[2]
            dp=np.array([0.,0.,dz]);dr=np.zeros(3)
        else:
            dp=R.inv().apply(np.asarray(base_ref)+p-base_pos)-p
            dr=(R.inv()*r*r.inv()).as_rotvec()
        max_p=MAX_CORRECTION_MM/1000
        self.requested=dp.copy()
        dp=dp*min(1.,max_p/max(np.linalg.norm(dp),1e-12))
        dr=dr*min(1.,.10/max(np.linalg.norm(dr),1e-12))
        self.limited=bool(np.linalg.norm(self.requested-dp)>1e-10)
        e=np.r_[dp,ORI_WEIGHT*dr]
        J=np.zeros((6,4));eps=1e-4
        for j in range(4):
            qp=q.copy();qp[j]+=eps
            pp,rr=self.geom.nominal(self.fk,qp)
            J[:,j]=np.r_[(pp-p)/eps,ORI_WEIGHT*(rr*r.inv()).as_rotvec()/eps]
        raw0=np.linalg.solve(J.T@J+DAMPING**2*np.eye(4),J.T@e)
        raw=np.clip(raw0,-MAX_DELTA_RAD,MAX_DELTA_RAD)
        self.limited|=bool(np.any(abs(raw-raw0)>1e-9))
        step=FILTER_ALPHA*(raw-self.delta)
        bounded=np.clip(step,-MAX_DELTA_RATE*DT,MAX_DELTA_RATE*DT)
        self.limited|=bool(np.any(abs(bounded-step)>1e-9))
        target=q+self.delta+bounded
        lo=np.maximum.reduce([self.lo,self.prev-MAX_SPEED*DT,q-MAX_DELTA_RAD])
        hi=np.minimum.reduce([self.hi,self.prev+MAX_SPEED*DT,q+MAX_DELTA_RAD])
        require(np.all(lo<=hi+1e-10),"Empty feasible correction interval")
        cmd=np.clip(target,lo,hi)
        require(np.isfinite(cmd).all(),"Nonfinite correction")
        self.limited|=bool(np.any(abs(target-cmd)>1e-9))
        self.delta=cmd-q;self.prev=cmd.copy()
        return cmd


def contact_quality(rows):
    # Only simultaneous finger force magnitudes and measured gripper width.
    # Never use simulator fruit pose, success label or a privileged contact normal.
    n=round(WINDOW_S/DT)
    require(len(rows)>=n,"Incomplete closure window")
    rr=rows[-n:]
    f=np.array([[r["force_L_N"],r["force_R_N"]] for r in rr])
    mn=f.min(axis=1);mx=f.max(axis=1)
    return {"min_force_N":float(np.median(mn)),
            "balance":float(np.median(mn/np.maximum(mx,1e-9))),
            "bilateral_fraction":float(np.mean(mn>CONTACT_N)),
            "width_m":float(np.median([r["gripper_width_m"] for r in rr]))}


def accept(quality,gate):
    return all(quality[k]>=gate[k] for k in PROVISIONAL_GATE)


def retry_schedule(mode,seed):
    require(mode in ("center_repeat","center_retry"),"No retry in this mode")
    if mode=="center_repeat":return [0,0]
    # Force magnitude does not identify vertical direction. Counterbalance
    # the order of two preplanned heights by the held-out scene seed.
    sign=1 if seed%2==0 else -1
    return [sign*RETRY_MM,-sign*RETRY_MM]
