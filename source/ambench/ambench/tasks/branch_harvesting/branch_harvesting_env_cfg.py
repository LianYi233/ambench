"""Independent branch scene configuration, reusing only the lemon assets and robot."""
from __future__ import annotations
import copy
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from ambench.tasks.lemon_harvesting.lemon_harvesting_env_cfg import LemonHarvestingEnvFAHexaAbsPIDCfg
from ambench.branch_scene_geometry import STEM_LENGTH_M,branch_layout


@configclass
class BranchHarvestingEnvCfg(LemonHarvestingEnvFAHexaAbsPIDCfg):
    """Rigid branch + breakable peduncle, one fresh scene per episode."""
    branch_fruit_root: tuple[float,float,float]=(1.92,0.,1.30)
    branch_stem_length_m: float=STEM_LENGTH_M
    branch_camera_cfg: CameraCfg | None=None
    max_limes_in_scene: int=0
    events=None

    def __post_init__(self):
        # The parent FA-Hexa config modifies IK; do not mutate shared profiles.
        self.robot_profile=copy.deepcopy(self.robot_profile)
        super().__post_init__()
        self.events=None
        self.lime_object_cfgs=[]
        self.configure_branch()

    def configure_branch(self):
        branch_layout(self.branch_fruit_root,self.branch_stem_length_m)
        self.lemon_object_cfg=copy.deepcopy(self.lemon_object_cfg)
        self.lemon_object_cfg.init_state.pos=tuple(self.branch_fruit_root)
        self.lemon_object_cfg.init_state.rot=(1.,0.,0.,0.)
        self.lemon_object_cfg.init_state.lin_vel=(0.,0.,0.)
        self.lemon_object_cfg.init_state.ang_vel=(0.,0.,0.)
