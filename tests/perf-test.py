#!/usr/bin/env python3
"""Offline perf telemetry, comparability and calibration tests."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import perf_report as R
import perf_calibrate as C
import perf_kv_geometry as K
import perf_kernels as G
import perf_v3_calibrate as V
import perf_p2_report as P2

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

    def test_fp8_scale_page_geometry(self):
        short=K.geometry(4096)
        self.assertEqual(short["positions_per_page"],{"bf16":8192,"fp8_codes":16384,"fp32_scales":524288})
        self.assertEqual(short["fp8_separate_page_bytes_per_slot"],2*short["bf16_page_bytes_per_slot"])
        long=K.geometry(278528)
        self.assertLess(long["fp8_separate_page_bytes_per_slot"],long["bf16_page_bytes_per_slot"])

    def test_kernel_windows(self):
        log=("[kprof] 100 launches, 10.0 ms in kernels\n"
             "[kprof]  7.00 ms 70.0% 70 calls 100.00 us/call moe\n"
             "[kprof]  3.00 ms 30.0% 30 calls 100.00 us/call attention\n"
             "[kprof] 200 launches, 20.0 ms in kernels\n"
             "[kprof] 12.00 ms 60.0% 60 calls 200.00 us/call moe\n"
             "[kprof]  8.00 ms 40.0% 40 calls 200.00 us/call attention\n"
             "[kprof] 300 launches, 99.0 ms in kernels\n")
        r=G.analyze(log,skip=1)
        self.assertEqual(r["windows_used"],1)
        self.assertEqual(r["kernels"][0]["kernel"],"moe")
        self.assertEqual(r["kernels"][0]["calls"],60)
        self.assertAlmostEqual(r["kernels"][0]["share"],.6)

    def test_context_curve_coverage(self):
        lines=[]
        for rows in (40,48,64):
            lines += [f"inkperf verify streams=8 rows={rows} min_pos=12000 max_pos=12500 sum_pos=98000 sampled=true ms=140.0"]*10
        lines += ["inkperf verify streams=8 rows=40 min_pos=100 max_pos=12000 sum_pos=48000 sampled=true ms=1.0"]*10
        result=C.parse("\n".join(lines),verify_streams=8)
        self.assertEqual(len(result["contextual_verify"]),3)
        self.assertEqual(result["env_candidates"]["TF_INKLING2_PERF_CONTEXT_MS"],
                         "8:16384:1:40:140.0000,8:16384:1:48:140.0000,8:16384:1:64:140.0000")
        self.assertNotIn("TF_INKLING2_PERF_CONTEXT_MS",C.parse("\n".join(lines[:10]))["env_candidates"])
        self.assertEqual(result["context_coverage"][0]["widths"],[40,48,64])
        self.assertFalse(result["context_coverage"][0]["base_width_measured"])

    def test_context_policy_diagnostics(self):
        log="inkperf context_policy streams=8 min_pos=12000 max_pos=12500 sampled=true min_rows=8 max_rows=64 first=39 last=48 covered=false selected=true strict=false"
        log2=log.replace("selected=true strict=false","selected=false strict=true")
        rows=C.parse(log+"\n"+log2)["context_policy"]
        self.assertEqual(len(rows),2)
        self.assertEqual(rows[0]["selected_outside_anchors"],1)
        self.assertEqual(rows[1]["selected"],0)

    def test_commit_efficiency(self):
        r=R.committed_efficiency([{"completion_tokens":12,"rounds":3,"drafted":10,"accepted":7,"gpu_seconds":2.4},
                                 {"completion_tokens":5,"rounds":None,"drafted":2,"accepted":1}])
        self.assertEqual(r["efficiency_requests"],1)
        self.assertEqual(r["committed_tokens_per_reported_round"],4)
        self.assertEqual(r["rejected_per_committed_token"],.25)
        self.assertAlmostEqual(r["gpu_seconds_per_reported_token"],.2)
        self.assertIsNone(R.committed_efficiency([])["committed_tokens_per_reported_round"])

    def test_calibration_identity_controls(self):
        e={"TF_INKLING2_PROMPT_ATTN_FA2":"1","TF_INKLING2_PERF_TRACE":"1",
           "TENSORFOLD_PREFILL_POLICY":"fcfs","TENSORFOLD_PREFILL_TOKENS":"4096","TENSORFOLD_API_KEY":"secret"}
        self.assertEqual(V.signature(e),{"TF_INKLING2_PROMPT_ATTN_FA2":"1","TENSORFOLD_PREFILL_POLICY":"fcfs","TENSORFOLD_PREFILL_TOKENS":"4096"})
        self.assertNotEqual(V.signature(e),V.signature(dict(e,TENSORFOLD_PREFILL_TOKENS="2048")))
        key="TF_INKLING2_PERF_CONTEXT_MS"
        self.assertEqual(V.candidate_values({"env_candidates":{key:"8:16384:1:40:140.0000"}},"context"),{key:"8:16384:1:40:140.0000"})
        with self.assertRaises(ValueError):
            V.candidate_values({"env_candidates":{key:"8:16384:1:40:140;echo hi"}},"context")
        with self.assertRaises(ValueError):
            V.candidate_values({"env_candidates":{}},"holds")

    def test_compact_scale_geometry_and_shadow_log(self):
        g=K.geometry(294912)
        self.assertEqual(g["packed_scale_reserved_bytes"],1152*(2**20))
        self.assertEqual(g["packed_scale_bytes_by_first_n_active_slots"][1],160*(2**20))
        self.assertEqual(g["packed_scale_bytes_by_first_n_active_slots"][-1],g["packed_scale_reserved_bytes"])
        r=P2.summarize("inkperf scale_pages kind=acquire slot=0 mapped=167772160 reserved=1207959552 ms=10.5\n"
                       "inkperf scale_pages kind=release slot=0 mapped=0 reserved=1207959552 ms=2.0\n"
                       "dflash2 bv stats (keyed): windows=500 drafts/w=4.000 kept/w=2.000 bv_sim_kept/w=2.100 E_bv/w=2.100 E_chain/w=2.000 row_match keyed=0.5000 best=0.5200")
        self.assertEqual(r["scale_peak_mapped_bytes"],167772160)
        self.assertEqual(r["scale_last_mapped_bytes"],0)
        self.assertEqual(r["shadow_windows_last"]["windows"],500)

    def test_phase_label(self):
        text="inkperf kprof phase=verify\n[kprof] 10 launches, 1.0 ms in kernels\n[kprof] 1.0 ms 100.0% 10 calls 100.00 us/call target"
        self.assertEqual(G.analyze(text,skip=0)["phase"],"verify")
        self.assertEqual(G.analyze(text+"\ninkperf kprof phase=prefill",skip=0)["phase"],"mixed")

if __name__=="__main__":unittest.main()
