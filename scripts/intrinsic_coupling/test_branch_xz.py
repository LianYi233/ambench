#!/usr/bin/env python3
"""Offline checks; full 196-path planning is performed by the launcher."""
import unittest
import numpy as np
from plan import ArmFK,MAX_SPEED
from branch_xz_plan import (N_CASES,expected_keys,case_id,fruit_layout,make_case,video_paths,COLLISION_GUARD)
from branch_xz_features import CLOSE_STEPS,force_features,collision_hit


class XZTests(unittest.TestCase):
    def test_grid_and_scene(self):
        self.assertEqual(N_CASES,196)
        self.assertEqual(len(expected_keys()),196)
        self.assertFalse(np.allclose(fruit_layout(7700),fruit_layout(7701)))
        self.assertEqual(fruit_layout(7700)[1],0.)
        self.assertEqual(case_id("near",7700,0,0),"branchxz-near-x+0mm-z+0mm-s7700")

    def test_video_names(self):
        cid=case_id("near",7700,-60,45)
        for status,result,expected in (("VALID",True,"true"),("VALID",False,"false"),
                 ("COLLISION_ABORT",False,"false_collision_abort"),("INVALID_INIT",None,"invalid_init")):
            paths=video_paths(cid,status,result)
            self.assertEqual(len(paths),3)
            self.assertTrue(all(f"{cid}_{expected}_" in p for p in paths.values()))

    def test_guard(self):
        n=0
        for i in range(5):
            n,hit=collision_hit(5.1,n,COLLISION_GUARD)
            self.assertIsNone(hit)
        n,hit=collision_hit(5.1,n,COLLISION_GUARD)
        self.assertEqual(hit,"sustained_force_limit")
        self.assertEqual(collision_hit(0.,n,COLLISION_GUARD),(0,None))
        self.assertEqual(collision_hit(10.,0,COLLISION_GUARD)[1],"instant_force_limit")

    def test_observation_not_privileged(self):
        row={"phase":"close","gripper_width_m":.03,"base_pos_error_m":.001,
             "base_angle_error_deg":.1,**{f"net_contact_{i}":v for i,v in enumerate((0,2,0,0,-1,0))},
             **{f"base_lin_vel_{i}":0. for i in range(3)},**{f"base_ang_vel_{i}":0. for i in range(3)}}
        rows=[dict(row) for i in range(CLOSE_STEPS)]
        q=force_features(rows)
        self.assertAlmostEqual(q["net_min_force_median_N"],1.)
        self.assertAlmostEqual(q["net_balance_median"],.5)
        for r in rows:r.update({"force_L_N":123.,"force_R_N":456.,"fruit_pos_0":3.,
                                "branch_robot_force_sum_N":7.,"valid_grasp":1})
        self.assertEqual(q,force_features(rows))

    def test_corner_paths(self):
        fk=ArmFK()
        for level,seed,x,z in (("near",7700,-60,-45),("near",7701,0,45),
                                ("far",7700,0,45),("far",7701,-60,-45)):
            c=make_case(fk,level,seed,x,z)
            self.assertLessEqual(c["planned_max_joint_speed_rad_s"],MAX_SPEED)


if __name__=="__main__":unittest.main()
