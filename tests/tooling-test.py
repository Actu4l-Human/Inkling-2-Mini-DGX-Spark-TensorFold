#!/usr/bin/env python3
"""CPU-only checks; no network, server, Docker or generated-code execution."""
import argparse
import ast
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"tools"),str(ROOT/"scripts")]
import bench_agents as B
import agent_checks as A
import codecheck
import needle
import client
import checkpoint_cache
import validate
import stress_agents as S
import validation_policy as P
import validation_identity as I

class ToolingTest(unittest.TestCase):
    def setUp(self):
        # An exported production validation profile must not alter fixtures.
        clean={k:v for k,v in os.environ.items() if not k.startswith("VALIDATION_") and k!="CODECHECK_IMAGE"}
        env=patch.dict(os.environ,clean,clear=True)
        env.start()
        self.addCleanup(env.stop)

    def test_syntax(self):
        for path in list((ROOT/"tools").glob("*.py"))+list((ROOT/"scripts").glob("*.py")):
            ast.parse(path.read_text(),filename=str(path))
    def test_benchmark_metrics(self):
        row={"completion_tokens":100,"reasoning_tokens":20,"answer_chars":4,"finish":"stop",
             "ttft_s":.2,"decode_tps_reported":80,"drafted":20,"accepted":10}
        result=B.summarize([row,row],2)
        self.assertEqual(result["aggregate_wall_tps"],100)
        self.assertEqual(result["reasoning_tokens"],40)
        self.assertEqual(result["visible_answers"],2)
        self.assertEqual(result["normal_stops"],2)
        self.assertEqual(B.effort_value(".54"),.54)
        with self.assertRaises(Exception): B.effort_value("1")
    def test_png(self):
        img=A.png_halves()
        self.assertEqual(img[:8],b"\x89PNG\r\n\x1a\n")
        self.assertIn(b"IDAT",img)
    def test_needle(self):
        r=client.Reply()
        r.content="warm-library-4557"
        r.reasoning="found it"
        r.finish_reason="stop"
        r.usage={"prompt_tokens":32000,"completion_tokens":73,"completion_tokens_details":{"reasoning_tokens":60}}
        with patch.object(needle,"build",return_value=("prompt","warm-library-4557",4,True)),patch.object(client,"chat",return_value=r):
            result=needle.run_case(32000)
        self.assertTrue(result["found"])
        self.assertEqual(result["reasoning_tokens"],60)
    def test_code_extract_not_execute(self):
        text="\x60\x60\x60python\ndef f(): return 1\n\x60\x60\x60"
        self.assertEqual(codecheck.extract_code(text),"def f(): return 1")
    def test_cache_advice_does_not_modify(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"weight.safetensors"; p.write_bytes(b"checkpoint")
            with patch.dict(os.environ,{"RECLAIM_CHECKPOINT_CACHE":"1"}):
                checkpoint_cache.evict(p)
            self.assertEqual(p.read_bytes(),b"checkpoint")
    def test_report_status(self):
        self.assertEqual(validate.overall({"a":{"status":"PASS"}}),"PASS")
        self.assertEqual(validate.overall({"a":{"status":"PASS"},"b":{"status":"SKIP"}}),"PARTIAL")
        self.assertEqual(validate.overall({"a":{"status":"UNCHECKED"}}),"UNCHECKED")
        self.assertEqual(validate.overall({"a":{"status":"FAIL"},"b":{"status":"PASS"}}),"FAIL")
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"report.json"
            B.atomic_json(p,{"status":"PASS"})
            self.assertEqual(json.loads(p.read_text())["status"],"PASS")

    @staticmethod
    def row(**overrides):
        row={"prompt_tokens":12000,"cached_tokens":14,"completion_tokens":1500,
             "reasoning_tokens":1024,"answer_chars":100,"finish":"stop","ttft_s":.2,
             "decode_tps_reported":80,"drafted":20,"accepted":10,"thinking_budget":1024,
             "max_tokens":8192,"pad":12000}
        row.update(overrides)
        return row

    @staticmethod
    def args(**overrides):
        args={k:None for k in (*validate.OPTIONS,*validate.SKIPS)}
        args.update(profile=None,only=None)
        args.update(overrides)
        return types.SimpleNamespace(**args)

    def test_strict_budget_and_completion(self):
        criteria=validate.criteria(validate.make_plan(self.args())[0]["options"])
        good=B.summarize([self.row(),self.row()],2)
        self.assertEqual(P.assess_batch(good,2,criteria,"cold",expected_budget=1024),[])
        for fields in ({"reasoning_tokens":1025},{"reasoning_tokens":None},{"thinking_budget":0},
                       {"finish":"length"},{"answer_chars":0},{"cached_tokens":None},
                       {"cached_tokens":11999},{"completion_tokens":8193},{"finish":"tool_calls"}):
            with self.subTest(fields=fields):
                batch=B.summarize([self.row(),self.row(**fields)],2)
                self.assertTrue(P.assess_batch(batch,2,criteria,"cold",expected_budget=1024))
        permissive=dict(criteria,min_visible=.5,min_completed=.5)
        batch=B.summarize([self.row(),self.row(finish="length")],2)
        self.assertFalse(P.assess_batch(batch,2,permissive,"cold",expected_budget=1024))
        batch=B.summarize([self.row(),self.row(reasoning_tokens=None)],2)
        self.assertTrue(P.assess_batch(batch,2,permissive,"cold",expected_budget=1024))
        warm=B.summarize([self.row(cached_tokens=11999)],1)
        self.assertFalse(P.assess_batch(warm,1,criteria,"warm"))
        self.assertTrue(P.assess_batch(good,2,criteria,"warm"))
        self.assertTrue(P.assess_batch(good,2,dict(criteria,min_tps=1000000),"cold"))
        self.assertTrue(P.assess_batch(good,2,dict(criteria,max_ttft_p95=.1),"cold"))

    def test_matrix_completeness(self):
        criteria=validate.criteria(validate.make_plan(self.args())[0]["options"])
        config={"streams":[1,2],"pads":[12000],"cache_mode":"cold","reps":1,
                "thinking_budget":1024,"tokens":8192}
        matrix=[{"streams":1,"pad":12000,"cache_mode":"cold","runs":[B.summarize([self.row()],1)]}]
        result=P.assess_matrix(matrix,config,criteria)
        self.assertEqual(result["status"],"FAIL")
        self.assertIn("missing matrix cell",str(result["violations"]))
        matrix.append({"streams":2,"pad":12000,"cache_mode":"cold","runs":[B.summarize([self.row(),self.row()],1)]})
        self.assertEqual(P.assess_matrix(matrix,config,criteria)["status"],"PASS")

    def test_cold_warm_paired_prompts(self):
        calls=[]
        def fake(jobs,timeout=1800,prime_tokens=None):
            calls.append(([j["prompt"] for j in jobs],prime_tokens,[j["seed"] for j in jobs]))
            rows=[self.row(**{k:v for k,v in j.items() if k!="prompt"},cached_tokens=14 if len(calls)%2 else 11999)
                  for j in jobs]
            return B.summarize(rows,1)
        with patch.object(client,"calibrate",return_value=(4.,True)),patch.object(B,"run_jobs",side_effect=fake):
            matrix=B.run_matrix([2],[20],2,8192,.2,1024,1,cache_mode="both")
        self.assertEqual(len(calls),4)
        self.assertEqual(calls[0],calls[1])
        self.assertEqual(calls[2],calls[3])
        self.assertNotEqual(calls[0][0],calls[2][0])
        self.assertEqual([m["cache_mode"] for m in matrix],["cold","warm"])
        self.assertEqual(len(matrix[1]["runs"]),2)
        self.assertIn("prime",matrix[1]["runs"][0])
        calls.clear()
        with patch.object(client,"calibrate",return_value=(4.,True)),patch.object(B,"run_jobs",side_effect=fake):
            B.run_matrix([1],[20],1,8192,.2,1024,1,cache_mode="warm")
        self.assertEqual([x[1] for x in calls],[64,None])
        self.assertEqual(calls[0][0],calls[1][0])

    def test_v3_sampling_jobs(self):
        jobs=B.make_jobs(2,0,8192,.2,1024,1,top_k=20)
        self.assertEqual([j["top_k"] for j in jobs],[20,20])
        self.assertEqual(B.make_jobs(1,0,8192,.2,1024,1)[0]["top_k"],0)
        with self.assertRaises(ValueError):
            B.run_matrix([1],[0],1,8192,.2,1024,1,top_k=-1)

    def test_mixed_job_coverage(self):
        with patch.object(client,"calibrate",return_value=(4.,True)):
            jobs=S.make_jobs(8,[0,20,40,60],[128,512,1024,2048],["high",.2,.4,.6],8192,1,0)
        self.assertEqual({j["pad"] for j in jobs},{0,20,40,60})
        self.assertEqual({j["thinking_budget"] for j in jobs},{128,512,1024,2048})
        scored=[j for j in jobs if "expected" in j]
        self.assertEqual(len(scored),6)
        self.assertEqual(len({j["expected"] for j in scored}),6)
        for j in scored:
            self.assertIn(j["expected"],j["prompt"])
        rows=[self.row(**{k:v for k,v in j.items() if k!="prompt"},reasoning_tokens=j["thinking_budget"],
                       completion_tokens=j["thinking_budget"]+100,correct=True) for j in jobs]
        c=validate.criteria(validate.make_plan(self.args())[0]["options"])
        config={"streams":8,"pads":[0,20,40,60],"budgets":[128,512,1024,2048],"tokens":8192,"reps":1}
        result={"runs":[B.summarize(rows,1)],"cap_reached":8}
        self.assertEqual(P.assess_mixed(result,config,c)["status"],"PASS")
        rows[2]["correct"]=False
        self.assertEqual(P.assess_mixed(result,config,c)["status"],"FAIL")

    def test_plan_defaults_and_resume(self):
        with patch.dict(os.environ,{},clear=True),patch.object(I,"local_image_id",return_value="sha256:fake"):
            plan,names=validate.make_plan(self.args(only=["agent_throughput"]))
            self.assertEqual(plan["profile"],"full")
            self.assertEqual(names,["agent_throughput"])
            self.assertEqual(plan["options"]["tokens"],8192)
            self.assertEqual(plan["options"]["thinking_budget"],1024)
            self.assertEqual(plan["options"]["min_completed"],1)
            prior={"plan":plan,"checks":{"health":{"status":"PASS"},"agent_throughput":{"status":"FAIL"},
                                        "exact_short":{"status":"PASS"}}}
            same,_=validate.make_plan(self.args(),prior)
            self.assertEqual(plan,same)
            with self.assertRaises(ValueError):
                validate.make_plan(self.args(tokens="4096"),prior)
            with self.assertRaises(ValueError):
                validate.make_plan(self.args(thinking_budget="0"))
            self.assertEqual(validate.select_checks(plan,prior,["agent_throughput"],True),
                             ["health","agent_throughput"])
            selected=validate.select_checks(plan,prior,[],True)
            self.assertNotIn("exact_short",selected)
            self.assertIn("agent_throughput",selected)
            self.assertIn("mixed_agents",selected)
            self.assertEqual(validate.overall({"health":{"status":"PASS"}},plan["required_checks"]),"PARTIAL")
            with patch.dict(os.environ,{"VALIDATION_MIN_COMPLETED":"0.95"}):
                changed,_=validate.make_plan(self.args(only=["agent_throughput"]))
                self.assertNotEqual(I.digest(changed),I.digest(plan))
                self.assertEqual(changed["options"]["min_completed"],.95)

    def test_local_identity_and_resume(self):
        info={"source":"local-container","revision":"r","patch_hash":"p","image_id":"i",
              "instance_id":"a","api_url":"http://127.0.0.1:8888","model":"m","tool_hash":"t"}
        I.assert_resume(info,dict(info))
        with self.assertRaises(ValueError):
            I.assert_resume(info,dict(info,instance_id="b"))
        with self.assertRaises(ValueError):
            I.assert_resume(info,dict(info,source="unverified"))
        fixture=["abc","2026-11-28T00:00:00Z",True,"sha256:"+"a"*64,
                 "/usr/local/bin/nvidia_entrypoint.sh",
                 ["tensorfold-native","serve","/models/ink","--name","m","--port","8888"],"host",[]]
        with patch.object(I,"local_docker",return_value=True),patch.object(I,"docker",
                side_effect=["\n".join(json.dumps(v) for v in fixture),"123456789abc"]):
            local=I.local_instance("http://127.0.0.1:8888","m","inkling2-mini-tf")
        self.assertEqual(local["source"],"local-container")
        self.assertEqual(local["patch_hash"],"123456789abc")
        self.assertIsNone(I.local_instance("http://192.168.0.1:8888","m","inkling2-mini-tf"))

    def test_selective_report_then_retry(self):
        identity={"source":"local-container","revision":"r","patch_hash":"p","image_id":"i",
                  "instance_id":"session","api_url":client.API_URL,"model":"m","tool_hash":"t"}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{},clear=True), \
             patch.object(I,"local_image_id",return_value="sha256:fake"), \
             patch.object(I,"identity",return_value=identity),patch.object(client,"model_id",return_value="m"):
            path=Path(tmp)/"report.json"
            a=self.args(only=["agent_throughput"],resume=False,retry_failed=False,overwrite=False,
                        container_name="c",revision=None,patch_hash=None,image_id=None,
                        tool_hash=None,deployment_id=None,baseline=None)
            parser=argparse.ArgumentParser()
            functions={"health":(lambda:{"status":"PASS","health":{"max_batch_size":8}},False),
                       "agent_throughput":(lambda:{"status":"FAIL","reason":"truncated"},False)}
            with patch.object(validate,"check_functions",return_value=functions):
                self.assertEqual(validate.run_locked(a,parser,path),client.FAIL)
            prior=json.loads(path.read_text())
            self.assertEqual(prior["status"],"FAIL")
            self.assertIn("mixed_agents",prior["not_run"])
            a.resume=True; a.retry_failed=True
            functions["agent_throughput"]=(lambda:{"status":"PASS"},False)
            with patch.object(validate,"check_functions",return_value=functions):
                self.assertEqual(validate.run_locked(a,parser,path),client.PASS)
            after=json.loads(path.read_text())
            self.assertEqual(after["status"],"PARTIAL")
            self.assertEqual(after["selection_status"],"PASS")
            self.assertEqual(after["history"]["agent_throughput"][0]["status"],"FAIL")
            saved=path.read_bytes()
            a.tokens="4096"
            with self.assertRaises(SystemExit):
                validate.run_locked(a,parser,path)
            self.assertEqual(saved,path.read_bytes())

if __name__=="__main__":
    unittest.main()
