#!/usr/bin/env python3
"""Offline checks for v3 planning/statistics/correction, no Isaac Sim."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from plan import ArmFK, DT, MAX_SPEED
from flight_plan import FINE_OFFSETS, crossing, build_cases, estimate_intervals
from correction_v3 import VerticalCorrection, STATIC_MM


class V3Tests(unittest.TestCase):
    def test_offsets(self):
        self.assertEqual(len(FINE_OFFSETS),15)
        self.assertEqual(len(set(FINE_OFFSETS)),15)

    def test_crossing(self):
        self.assertAlmostEqual(crossing({0:1,-40:1,-42:0},-1)["estimate_mm"],-41)
        self.assertTrue(crossing({0:1,12:1,14:0,16:1},1)["nonmonotonic"])
        self.assertEqual(crossing({0:1,12:1,14:1},1)["status"],"censored")
        self.assertEqual(crossing({0:0.5,12:1},1)["status"],"nominal_below_threshold")

    def test_equal_operator(self):
        fk=ArmFK()
        q=fk.ik([.7,0,.335])
        base=np.array([0.,0.,1.])
        actual=base+[0.,0.,-STATIC_MM/1000]
        a=VerticalCorrection(fk,fk.lo,fk.hi,q,"static")
        b=VerticalCorrection(fk,fk.lo,fk.hi,q,"dynamic")
        last=q.copy()
        for _ in range(120):
            qa=a.command(q,base,actual,[1,0,0,0],"align")
            qb=b.command(q,base,actual,[1,0,0,0],"align")
            np.testing.assert_allclose(qa,qb,atol=1e-9)
            self.assertTrue(np.all(np.abs(qa-last)<=MAX_SPEED*DT+1e-9))
            last=qa
        self.assertGreater(fk.fk(qa)[0][2]-fk.fk(q)[0][2],.002)
        c=VerticalCorrection(fk,fk.lo,fk.hi,q,"dynamic")
        np.testing.assert_allclose(c.command(q,base,base,[1,0,0,0],"align"),q,atol=1e-9)
        R=Rotation.from_euler("y",0.01)
        quat=R.as_quat()[[3,0,1,2]]
        for _ in range(120):
            qc=c.command(q,base,base,quat,"align")
        target=fk.fk(q)[0]
        self.assertLess(abs((R.apply(fk.fk(qc)[0])-target)[2]),abs((R.apply(target)-target)[2]))

    def test_smoke_plan(self):
        cases=build_cases("smoke",[])
        self.assertEqual(len(cases),24)
        for k in {(c["speed"],c["offset_mm"],c["seed"]) for c in cases}:
            group=[c for c in cases if (c["speed"],c["offset_mm"],c["seed"])==k]
            self.assertEqual(len(group),4)
            self.assertTrue(all(c["segments"]==group[0]["segments"] for c in group))


if __name__=="__main__":
    unittest.main()
