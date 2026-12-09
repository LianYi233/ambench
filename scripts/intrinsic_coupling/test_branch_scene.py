#!/usr/bin/env python3
"""Pure geometry and URDF checks, without Isaac Sim."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from ambench.branch_scene_geometry import branch_layout,FRUIT_TOP_M,STEM_LENGTH_M
from branch_plan import build,N_CASES,NOMINAL_H_MM
from plan import MAX_SPEED


class BranchTests(unittest.TestCase):
    def test_geometry(self):
        f=np.array([1.92,0.,1.30])
        g=branch_layout(f)
        parts={p["name"]:p for p in g["parts"]}
        for part in parts.values():
            q=np.array(part["quat_wxyz"])[[1,2,3,0]]
            d=Rotation.from_quat(q).apply([0.,0.,part["length_m"]])
            np.testing.assert_allclose(d,np.array(part["end_m"])-part["start_m"],atol=1e-10)
        np.testing.assert_allclose(np.array(parts["Peduncle"]["center_m"])+g["stem_anchor_local_m"],g["anchor_world_m"],atol=1e-10)
        np.testing.assert_allclose(f+g["fruit_anchor_local_m"],g["anchor_world_m"],atol=1e-10)
        np.testing.assert_allclose(parts["BranchLateral"]["end_m"],parts["Peduncle"]["end_m"],atol=1e-10)
        self.assertAlmostEqual(parts["Peduncle"]["length_m"],STEM_LENGTH_M)

    def test_plan(self):
        cases=build()
        self.assertEqual(len(cases),N_CASES)
        self.assertTrue(all(c["planned_max_joint_speed_rad_s"]<=MAX_SPEED for c in cases))
        for level in ("near","far"):
            nominal=[c for c in cases if c["level"]==level and c["kind"]=="nominal"]
            self.assertEqual(len(nominal),2)
            self.assertEqual(nominal[0]["segments"],nominal[1]["segments"])
            self.assertAlmostEqual(nominal[0]["height_from_bbox_center_mm"],NOMINAL_H_MM)


if __name__=="__main__":unittest.main()
