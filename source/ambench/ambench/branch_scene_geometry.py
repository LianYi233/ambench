"""Parametric rigid local branch fixture for the first BranchHarvesting scene.

All lengths are in metres. This is a controlled geometry, not a botanical
or calibrated branch/stem material model. The existing lemon collider's
local bounds were measured in the v4 USD geometry audit; the new runner
checks them again at runtime before recording a trial.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial.transform import Rotation

FRUIT_BBOX_MIN_M=(-0.03808565065,-0.02480375767,0.00112389133)
FRUIT_BBOX_MAX_M=(0.03807544336,0.02477442846,0.05179984123)
FRUIT_CENTER_M=tuple((np.asarray(FRUIT_BBOX_MIN_M)+FRUIT_BBOX_MAX_M)/2)
FRUIT_TOP_M=FRUIT_BBOX_MAX_M[2]
STEM_LENGTH_M=.050
STEM_RADIUS_M=.0035
BREAK_FORCE_N=10.
BREAK_TORQUE_NM=10.
PART_NAMES=("BranchMain","BranchLateral","Peduncle")


def _cylinder(name,a,b,radius,color):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    d=b-a;height=float(np.linalg.norm(d))
    if not np.isfinite(np.r_[a,b,radius]).all() or height<=0 or radius<=0:
        raise ValueError("Invalid branch cylinder")
    q=Rotation.align_vectors([d/height],[[0.,0.,1.]])[0].as_quat()[[3,0,1,2]]
    return {"name":name,"start_m":a.tolist(),"end_m":b.tolist(),
            "center_m":((a+b)/2).tolist(),"radius_m":float(radius),"length_m":height,
            "quat_wxyz":q.tolist(),"color":list(color)}


def branch_layout(fruit_root,stem_length_m=STEM_LENGTH_M):
    """The stem extends upward from the lemon's measured upper bbox surface.

    The main trunk segment sits behind and to one side of the fruit, while
    the side branch connects its upper junction to the top of the stalk.
    The three cylinders are separate stationary kinematic collision bodies.
    Their geometry translates with the specified fruit root.
    """
    f=np.asarray(fruit_root,dtype=float)
    if f.shape!=(3,) or not np.isfinite(f).all() or f[2]<.30:
        raise ValueError("Invalid fruit root")
    if not .025<=stem_length_m<=.10:
        raise ValueError("Prototype stem length must be in [0.025, 0.10] m")
    a=f+np.array([0.,0.,FRUIT_TOP_M])
    b=a+np.array([0.,0.,stem_length_m])
    parts=[
        _cylinder("BranchMain",f+[.24,.14,-.18],f+[.24,.14,.38],.035,(.30,.15,.075)),
        _cylinder("BranchLateral",f+[.24,.14,.24],b,.014,(.38,.21,.10)),
        _cylinder("Peduncle",a,b,STEM_RADIUS_M,(.28,.43,.09)),
    ]
    return {"fruit_root_m":f.tolist(),"fruit_bbox_center_local_m":list(FRUIT_CENTER_M),
            "anchor_world_m":a.tolist(),"stem_length_m":float(stem_length_m),
            "stem_anchor_local_m":[0.,0.,-stem_length_m/2],
            "fruit_anchor_local_m":[0.,0.,FRUIT_TOP_M],
            "break_force_N":BREAK_FORCE_N,"break_torque_Nm":BREAK_TORQUE_NM,
            "parts":parts}
