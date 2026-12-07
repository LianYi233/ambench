#!/usr/bin/env python3
"""Offline v4 checks; no simulator."""
import unittest
import numpy as np
from plan import ArmFK,DT,MAX_SPEED
from grip_geometry import GripGeometry
from grip_control import CenterCorrection,contact_quality,accept,PROVISIONAL_GATE,retry_schedule
from grip_plan import make_reference


class GripTests(unittest.TestCase):
    def test_geometry(self):
        g=GripGeometry()
        np.testing.assert_allclose(g.offset,[.1465,0,0],atol=.0004)
        st=np.array([[.08,-.03,0,1,0,0,0],[.08,.03,0,1,0,0,0]])
        _,center=g.actual(st)
        np.testing.assert_allclose(center,g.offset,atol=.0004)

    def test_center_correction(self):
        fk=ArmFK();g=GripGeometry();q=fk.ik([.65,0,.335])
        base=np.array([0.,0.,1.])
        ctrl=CenterCorrection(fk,g,fk.lo,fk.hi,q,"center_pose")
        prev=q.copy()
        for _ in range(120):
            cmd=ctrl.command(q,base,base+[0,0,-.006],[1,0,0,0],"align")
            self.assertTrue(np.all(abs(cmd-prev)<=MAX_SPEED*DT+1e-9))
            prev=cmd
        self.assertGreater(g.nominal(fk,cmd)[0][2]-g.nominal(fk,q)[0][2],.003)
        self.assertLess(abs(g.nominal(fk,cmd)[0][2]-g.nominal(fk,q)[0][2]-.006),.003)

    def test_gate(self):
        n=round(.15/DT)
        good=[{"force_L_N":1.5,"force_R_N":1.5,"gripper_width_m":.03}]*n
        weak=[{"force_L_N":1.5,"force_R_N":.05,"gripper_width_m":.03}]*n
        self.assertTrue(accept(contact_quality(good),PROVISIONAL_GATE))
        self.assertFalse(accept(contact_quality(weak),PROVISIONAL_GATE))
        self.assertEqual(retry_schedule("center_repeat",7200),[0,0])
        self.assertEqual(retry_schedule("center_retry",7200),[12,-12])
        self.assertEqual(retry_schedule("center_retry",7201),[-12,12])

    def test_retry_path(self):
        fk=ArmFK()
        for level,speed,off in (("far","fast",-43),("near","slow",19)):
            ref=make_reference(fk,level,speed,off,7000)
            self.assertEqual(len(ref["transitions"]),5)
            self.assertLessEqual(ref["planned_max_joint_speed_rad_s"],MAX_SPEED)


if __name__=="__main__":unittest.main()
