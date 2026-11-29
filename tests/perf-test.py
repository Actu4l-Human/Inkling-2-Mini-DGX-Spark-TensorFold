#!/usr/bin/env python3
"""Offline perf telemetry, comparability and calibration tests."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import perf_report as R
import perf_calibrate as C

class PerfTest(unittest.TestCase):
    def test_depth_counts(self):
        rows=[{"drafted":3,"accepted":2,"offered_by_depth":[2,1],"accepted_by_depth":[2,0]},
              {"drafted":3,"accepted":1,"offered_by_depth":[3],"accepted_by_depth":[1]},
              {"drafted":3,"accepted":4,"offered_by_depth":[3],"accepted_by_depth":[4]}]
        result=R.depth_metrics(rows)
        self.assertEqual(result["requests_with_valid_depth_metrics"],2)
        self.assertEqual(result["depths"][0]["offered"],5)
        self.assertEqual(result["depths"][0]["accepted"],3)

    def test_matched_comparison(self):
        row={"pad":0,"request":0,"seed":4,"prompt_sha256":"same","prompt_tokens":40,"token_sha":"same",
             "decode_tps_reported":10,"drafted":4,"accepted":2,"answer_chars":5,
             "finish":"stop","thinking_budget":8,"reasoning_tokens":2,"completion_tokens":15}
        def report(r):
            return {"config":{"model":"m","tokens":16,"cache_mode":"replay"},"matrix":[
                {"pad":0,"streams":1,"cache_mode":"replay","median_wall_tps":9,"median_cache_ratio":.1,
                 "runs":[{"requests":[r]}]}]}
        a=report(row);b=report(dict(row,decode_tps_reported=12))
        cell=R.compare(a,b)["comparisons"][0]
        self.assertTrue(cell["comparable"])
        self.assertAlmostEqual(cell["decode_median_pct"],20)
        self.assertFalse(R.compare(a,report(dict(row,prompt_sha256=None)))["comparisons"][0]["comparable"])

    def test_calibration_filters(self):
        log="\n".join(["verify rows=8 streams=4 wide=true ms=50.0"]*10+
                      ["inkperf hold drafter=dflash2 streams=1 depth=7 min_pos=20 max_pos=80 ms=4.0"]*10+
                      ["inkperf hold drafter=dflash2 streams=4 depth=7 min_pos=20 max_pos=80 ms=5.0"]*10+
                      ["inkperf graph calls=256 hits=200 misses=56 evictions=2"])
        r=C.parse(log)
        self.assertEqual(r["env_candidates"]["TF_INKLING2_PERF_VERIFY_MS"],"8:50.0000")
        self.assertIn("TF_INKLING2_PERF_DFLASH_HOLD_MS",r["env_candidates"])
        self.assertNotIn("TF_INKLING2_PERF_DSPARK_HOLD_MS",r["env_candidates"])
        self.assertEqual(r["graphs"][0]["hit_ratio"],200/256)
        self.assertFalse(C.parse(log,max_pos=10,verify_streams=8)["env_candidates"])

if __name__=="__main__":unittest.main()
