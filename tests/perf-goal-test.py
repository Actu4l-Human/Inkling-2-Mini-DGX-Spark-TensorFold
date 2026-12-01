#!/usr/bin/env python3
"""Offline tests for the fixed-workload throughput gate."""
import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import perf_goal as G

def arm(profile,instance,wall):
    return {"profile":profile,"path":instance+".json","config":{"reps":len(wall)},
            "deployment":{"instance_id":instance,"revision":"r","patch_hash":"p","image_id":"i","tool_hash":"t"},
            "report":{},
            "settings":{"geometry":{"context":"262144"},"hardware":{"gpu_driver":"GB10, test"},
                        "tuning":{"TENSORFOLD_PREFILL_TOKENS":"4096"},"depth_cap":"0","trace":False,"shared_costs":"1",
                        "adaptive":"0","calibration_active":False,"memory_reserve_gib":"12"},
            "cell":{"wall_tps_repetitions":wall,"requests":8*len(wall),"ttft_median_s":11,
                    "ttft_p95_s":13,"decode_min":23,"answers_per_min_median":12,"completion_tokens_median":2000,
                    "reasoning_tokens_median":250}}

class Goal(unittest.TestCase):
    def arms(self,one=200):
        return [arm("p72-ref","a1",[179,181,180]),arm("p72-200","b1",[201,203,one]),
                arm("p72-200","b2",[202,204,205]),arm("p72-ref","a2",[181,179,180])]
    @patch.object(G.R,"compare",return_value={"comparisons":[{"comparable":True,"both_completed_and_budget_compliant":True,
                                                               "output_token_hashes_match":False}]})
    def test_minimum_not_peak(self,_):
        r=G.evaluate(self.arms(199),"confirm",200)
        self.assertEqual(r["status"],"BELOW_TARGET")
        self.assertEqual(r["candidate"]["minimum_wall_tps"],199)
        self.assertGreater(r["candidate"]["median_wall_tps"],200)
        r=G.evaluate(self.arms(),"confirm",200)
        self.assertEqual(r["status"],"PERFORMANCE_PASS")
        self.assertEqual(r["candidate"]["repetitions"],6)
        self.assertFalse(r["sampled_token_hashes_match_baseline"])

    @patch.object(G.R,"compare",return_value={"comparisons":[{"comparable":True,"both_completed_and_budget_compliant":True,
                                                               "output_token_hashes_match":True}]})
    def test_provenance(self,_):
        a=self.arms()
        a[2]["settings"]["tuning"]["TENSORFOLD_PREFILL_TOKENS"]="8192"
        with self.assertRaises(ValueError):G.evaluate(a,"confirm")
        a=self.arms()
        a[2]["deployment"]["image_id"]="other"
        with self.assertRaises(ValueError):G.evaluate(a,"confirm")
        a=self.arms()
        a[2]["deployment"]["instance_id"]="b1"
        with self.assertRaises(ValueError):G.evaluate(a,"confirm")

    @patch.object(G.R,"compare",return_value={"comparisons":[{"comparable":False,"both_completed_and_budget_compliant":True,
                                                               "output_token_hashes_match":True}]})
    def test_mismatched_workload(self,_):
        with self.assertRaises(ValueError):G.evaluate(self.arms(),"confirm")

    @patch.object(G.R,"compare",return_value={"comparisons":[{"comparable":True,"both_completed_and_budget_compliant":True,
                                                               "output_token_hashes_match":True}]})
    def test_screen_never_qualifies(self,_):
        r=G.evaluate(self.arms()[:2],"screen")
        self.assertEqual(r["status"],"SCREEN_ONLY")
        self.assertEqual(r["ranked"][0]["profile"],"p72-200")

if __name__=="__main__":unittest.main()
