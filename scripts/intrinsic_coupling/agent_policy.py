"""CBAG: Contact Belief-Guided Aerial Grasping.

Bayesian inference over latent relative grip height and interaction-informed
probe selection for a floating-base, two-finger aerial manipulator.
No simulator, camera, object pose, scenario bias, seed, or success label enters
online decisions. The response model is learned offline from forced pulls.
See ACTIVE_GRASP_AGENT.md for scope, related work and attribution.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

FEATURES=("min_force_N","balance","bilateral_fraction","width_m")
GRID_MM=tuple(range(-36,37,6))
HYPOTHESES_MM=np.arange(-48.,49.,2.)
MAX_RETRIES=2
BANDWIDTH_MM=8.
MODEL_VERSION="height-response-kernel-v1"
METHOD_NAME="Contact Belief-Guided Aerial Grasping"
METHOD_ACRONYM="CBAG"
MODE_LABELS={
    "center_probe":"Forced-response probe",
    "center_pose":"Center-Pose",
    "center_retry":"Center-Retry",
    "center_frozen":"CBAG-Frozen",
    "center_agent":"CBAG",
}


def method_label(mode):
    return MODE_LABELS[mode]


def features(q):
    x=np.array([np.log1p(q["min_force_N"]),q["balance"],q["bilateral_fraction"],q["width_m"]/.05])
    if not np.isfinite(x).all() or np.any(x<0):
        raise ValueError("Invalid contact telemetry")
    return x


def entropy(p,axis=-1):
    p=np.asarray(p)
    return -np.sum(p*np.log(np.maximum(p,1e-15)),axis=axis)


class ResponseModel:
    """Local empirical observation likelihood and outcome probability proxy.

    Height labels are available ONLY during offline simulation calibration.
    At runtime h is latent. Sparse observations and extrapolation are
    deliberately represented by broad likelihoods and shrinkage to priors.
    """
    def __init__(self,data):
        if data["version"]!=MODEL_VERSION:
            raise ValueError("Unsupported response model")
        rows=data["samples"]
        self.z=np.array([r["center_fruit_z_mm"] for r in rows],dtype=float)
        self.x=np.array([features(r["quality"]) for r in rows])
        self.y=np.array([bool(r["retained"]) and bool(r["accepted"]) for r in rows],dtype=float)
        self.retained=np.array([r["retained"] for r in rows],dtype=float)
        self.categories=np.array([2 if r["accepted"] else 1 if r["quality"]["bilateral_fraction"]>=.8 else 0
                                  for r in rows],dtype=int)
        if len(rows)<12 or not np.isfinite(self.z).all():
            raise ValueError("Insufficient or invalid calibration")
        self.floor=np.array([.18,.18,.20,.12])**2

    def predict(self,height):
        h=np.asarray(height,dtype=float)
        d=h[...,None]-self.z
        ds=np.min(abs(d),axis=-1)
        logw=-.5*(d/BANDWIDTH_MM)**2
        w=np.exp(logw-logw.max(axis=-1,keepdims=True))
        w/=w.sum(axis=-1,keepdims=True)
        mean=w@self.x
        var=np.maximum(w@(self.x**2)-mean**2,0.)+self.floor
        # Far outside the empirical support, do not treat nearest-sample
        # extrapolation as reliable. The information term remains bounded.
        rho=np.exp(-.5*(ds/10.)**2)
        broad_mean=np.array([.35,.40,.40,.45])
        broad_var=np.array([.5,.35,.35,.5])**2
        mean0=mean
        mean=rho[...,None]*mean+(1-rho[...,None])*broad_mean
        var=rho[...,None]*var+(1-rho[...,None])*broad_var+rho[...,None]*(1-rho[...,None])*(mean0-broad_mean)**2
        # Smoothed local empirical probabilities, NOT calibrated probabilities.
        effective=np.minimum(8.,1./np.sum(w*w,axis=-1))
        def probability(labels):
            local=(effective*(w@labels)+.5)/(effective+1.)
            return rho*local+(1-rho)*.15
        p=probability(self.y)
        p_retained=probability(self.retained)
        cats=np.stack([w@(self.categories==j).astype(float) for j in range(3)],axis=-1)
        cats=(effective[...,None]*cats+.25)/(effective[...,None]+.75)
        cats=rho[...,None]*cats+(1-rho[...,None])/3.
        return mean,var,p,p_retained,cats


@dataclass(frozen=True)
class Observation:
    commanded_shift_mm: int
    measured_shift_mm: float  # relative to the first measured world grip center
    quality: dict


class CBAGSupervisor:
    """Contact-belief inference and bounded action selection within one grasp.

    Both active and frozen variants use the same first measurement. Frozen
    ranks the actions once. Active updates after each new interaction.
    The gate is deliberately shared with the existing v4 methods: no change
    to threshold or low-level correction is attributed to active selection.
    """
    def __init__(self,model,gate,variant="active"):
        if variant not in ("active","frozen"):
            raise ValueError("Unknown supervisor variant")
        self.model=ResponseModel(model)
        self.gate={k:float(gate[k]) for k in FEATURES}
        self.variant=variant
        self.h=HYPOTHESES_MM.copy()
        self.belief=np.ones(len(self.h))/len(self.h)
        self.history=[]
        self.frozen_rank=None

    def observe(self,obs:Observation):
        if obs.commanded_shift_mm not in GRID_MM or not np.isfinite(obs.measured_shift_mm):
            raise ValueError("Invalid probe shift")
        if any(o.commanded_shift_mm==obs.commanded_shift_mm for o in self.history):
            raise ValueError("Repeated candidate in active search")
        self.history.append(obs)
        if self.variant=="frozen" and len(self.history)>1:
            return
        mean,var,_,_,_=self.model.predict(self.h+obs.measured_shift_mm)
        x=features(obs.quality)
        # Temper the independent-feature likelihood because the force,
        # balance and width are correlated and calibration is small.
        ll=-.25*np.sum((x-mean)**2/var+np.log(var),axis=-1)
        logp=np.log(np.maximum(self.belief,1e-15))+ll
        p=np.exp(logp-logp.max())
        self.belief=p/p.sum()

    def rank(self,candidates):
        visited={o.commanded_shift_mm for o in self.history}
        c=np.array(sorted(set(candidates)-visited),dtype=float)
        if not len(c):
            return []
        # Correct for the measured grip-center tracking residual. This is
        # observable proprioception, not the actual fruit center.
        last=self.history[-1]
        error=last.measured_shift_mm-last.commanded_shift_mm
        expected_shift=c+error
        _,_,p,pr,cats=self.model.predict(self.h[None,:]+expected_shift[:,None])
        pass_success=p@self.belief
        success=pr@self.belief
        marginal=np.einsum("h,ahk->ak",self.belief,cats)
        ig=np.maximum(0.,entropy(marginal)-entropy(cats)@self.belief)
        cost=abs(c-last.commanded_shift_mm)/72.
        utility=pass_success+.20*ig/np.log(3.)-.05*cost
        result=[{"shift_mm":int(z),"utility":float(u),"pass_retained_proxy":float(p0),
                 "retained_proxy":float(p1),"information_nats":float(i),"travel_cost":float(t)}
                for z,u,p0,p1,i,t in zip(c,utility,pass_success,success,ig,cost)]
        return sorted(result,key=lambda r:(-r["utility"],abs(r["shift_mm"]),r["shift_mm"]))

    def decide(self,candidates=GRID_MM):
        if not self.history:
            raise RuntimeError("A completed closure is required")
        last=self.history[-1]
        passed=all(last.quality[k]>=self.gate[k] for k in FEATURES)
        report={"state":"ASSESS","attempt":len(self.history)-1,
                "history_count":len(self.history),"belief_entropy_nats":float(entropy(self.belief)),
                "height_mean_mm":float(self.belief@self.h),
                "height_map_mm":float(self.h[np.argmax(self.belief)]),
                "hypotheses_mm":self.h.tolist(),"belief":self.belief.tolist(),
                "gate_pass":bool(passed),"variant":self.variant,
                "method_label":method_label("center_agent" if self.variant=="active" else "center_frozen")}
        if passed:
            return {**report,"action":"PULL","reason":"shared_frozen_gate_pass"}
        if len(self.history)-1>=MAX_RETRIES:
            return {**report,"action":"ABORT","reason":"retry_budget_exhausted"}
        if self.variant=="frozen":
            if self.frozen_rank is None:
                self.frozen_rank=self.rank(candidates)
            visited={o.commanded_shift_mm for o in self.history}
            ranked=[r for r in self.frozen_rank if r["shift_mm"] in candidates and r["shift_mm"] not in visited]
        else:
            ranked=self.rank(candidates)
        if not ranked:
            return {**report,"action":"ABORT","reason":"no_feasible_unvisited_candidate"}
        return {**report,"action":"PROBE","shift_mm":ranked[0]["shift_mm"],
                "ranking":ranked,"reason":"initial_ranking" if self.variant=="frozen" else "updated_belief_utility"}


# Compatibility for callers of the initial experimental implementation.
ActiveGraspSupervisor = CBAGSupervisor
