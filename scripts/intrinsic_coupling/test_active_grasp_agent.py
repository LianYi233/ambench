#!/usr/bin/env python3
"""Offline synthetic checks; not evidence of simulator performance."""
import unittest
import numpy as np
from agent_policy import (MODEL_VERSION,GRID_MM,ResponseModel,CBAGSupervisor,Observation,
                          METHOD_ACRONYM,method_label,ActiveGraspSupervisor)
from grip_control import PROVISIONAL_GATE
from agent_plan import make_reference
from plan import ArmFK,MAX_SPEED


def q(f,b=0.8,bilat=1.,w=.04):
    return {"min_force_N":f,"balance":b,"bilateral_fraction":bilat,"width_m":w}


def synthetic_model():
    samples=[]
    for z in range(-36,37,6):
        for i in range(2):
            f=2.3*np.exp(-((z-8)/19)**2)
            samples.append({"center_fruit_z_mm":z,"quality":q(float(f)),
                            "accepted":bool(f>1.),"retained":bool(f>1.)})
    return {"version":MODEL_VERSION,"samples":samples}


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.model=synthetic_model()
        self.gate={**PROVISIONAL_GATE,"min_force_N":1.6}

    def test_method_naming(self):
        self.assertEqual(METHOD_ACRONYM,"CBAG")
        self.assertEqual(method_label("center_agent"),"CBAG")
        self.assertEqual(method_label("center_frozen"),"CBAG-Frozen")
        self.assertIs(ActiveGraspSupervisor,CBAGSupervisor)

    def test_predict_shapes_and_finite(self):
        mean,var,p,pr,cats=ResponseModel(self.model).predict(np.array([[-100.,0.,100.]]))
        self.assertEqual(mean.shape,(1,3,4))
        self.assertTrue(np.isfinite(mean).all() and np.all(var>0))
        np.testing.assert_allclose(cats.sum(axis=-1),1.)
        self.assertTrue(np.all((p>=0)&(p<=1)) and np.all((pr>=0)&(pr<=1)))

    def test_gate_pass_and_budget(self):
        a=CBAGSupervisor(self.model,self.gate)
        a.observe(Observation(0,0.,q(2.0)))
        self.assertEqual(a.decide()["action"],"PULL")
        a=CBAGSupervisor(self.model,self.gate)
        a.observe(Observation(0,0.,q(.1)))
        d=a.decide()
        self.assertEqual(d["action"],"PROBE");self.assertNotEqual(d["shift_mm"],0)
        a.observe(Observation(d["shift_mm"],float(d["shift_mm"]),q(.2)))
        e=a.decide()
        self.assertNotIn(e["shift_mm"],(0,d["shift_mm"]))
        a.observe(Observation(e["shift_mm"],float(e["shift_mm"]),q(.3)))
        self.assertEqual(a.decide()["action"],"ABORT")

    def test_frozen_vs_updated_belief(self):
        a=CBAGSupervisor(self.model,self.gate,"active")
        b=CBAGSupervisor(self.model,self.gate,"frozen")
        obs=Observation(0,0.,q(.2))
        for ag in (a,b):ag.observe(obs)
        first=a.decide();self.assertEqual(first["shift_mm"],b.decide()["shift_mm"])
        old=a.belief.copy()
        obs=Observation(first["shift_mm"],float(first["shift_mm"]),q(.8))
        for ag in (a,b):ag.observe(obs)
        np.testing.assert_allclose(b.belief,old)
        self.assertGreater(np.max(abs(a.belief-old)),1e-5)
        self.assertAlmostEqual(a.belief.sum(),1.)
        self.assertNotIn(a.decide()["shift_mm"],(0,first["shift_mm"]))

    def test_planned_paths(self):
        fk=ArmFK()
        ref=make_reference(fk,"far","slow",-43,7400,(0,12,24,36),[(0,0),(0,12),(0,24),(0,36)])
        self.assertEqual(set(ref["shift_paths"]),{"0:0","0:12","0:24","0:36"})
        self.assertLessEqual(ref["planned_max_joint_speed_rad_s"],MAX_SPEED)


if __name__=="__main__":unittest.main()
