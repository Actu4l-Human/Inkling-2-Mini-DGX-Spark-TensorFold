#!/usr/bin/env python3
"""CPU-only checks; no network, server, Docker or generated-code execution."""
import ast
import json
import os
from pathlib import Path
import sys
import tempfile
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

class ToolingTest(unittest.TestCase):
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

if __name__=="__main__":
    unittest.main()
