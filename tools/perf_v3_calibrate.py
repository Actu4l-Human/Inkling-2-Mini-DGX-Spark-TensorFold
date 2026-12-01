#!/usr/bin/env python3
"""Provenance-bound v3 timing campaigns. Explicit review/apply, never eval."""
import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
from pathlib import Path
import perf_calibrate as C
import bench_agents as B
import validation_identity as I

OVERRIDES = {
    "TF_INKLING2_PERF_CONTEXT_MS",
    "TF_INKLING2_PERF_DFLASH_HOLD_MS",
    "TF_INKLING2_PERF_DSPARK_HOLD_MS",
}
# Intentional differences between a timing probe and its consumer. Everything
# else in the listed tuning namespaces must match, including scheduler knobs.
IGNORE = OVERRIDES | {
    "TF_INKLING2_PERF_VERIFY_MS", "TF_INKLING2_PERF_ADAPTIVE",
    "TF_INKLING2_PERF_LEARN_ROWS", "TF_INKLING2_PERF_SHARED_DEPTH",
    "TF_INKLING2_PERF_TRACE", "TF_INKLING2_VERIFY_TRACE",
    "TF_INKLING2_PERF_CONTEXT_STRICT", "TF_INKLING2_PERF_CONTEXT_TRACE",
    "TF_INKLING2_PAGES_TRACE",
}
TUNING = re.compile(r"^(TF_INKLING2_|TF_QMMF_|TF_CK8_|TF_NVFP4_|TF_REASONING_|TF_TOOL_CALL_|TENSORFOLD_PREFILL_)")
# Never save the complete Docker environment, API keys or request text.
def tuning(env):
    return {k: v for k, v in sorted(env.items()) if TUNING.match(k) and
            k not in IGNORE and not re.search(r"(?:^|_)(?:API_KEY|ACCESS_TOKEN|AUTH_TOKEN|BEARER_TOKEN|SECRET|PASSWORD|TOKEN|KEY)$", k, re.I)}

# PREFILL_TOKENS is an ordinary numeric tuning value, not a credential.
def signature(env):
    result = tuning(env)
    if env.get("TENSORFOLD_PREFILL_TOKENS") is not None:
        result["TENSORFOLD_PREFILL_TOKENS"] = env["TENSORFOLD_PREFILL_TOKENS"]
    if result.get("TENSORFOLD_PREFILL_POLICY") == "stock":
        result.pop("TENSORFOLD_PREFILL_POLICY")
    return result

def hardware():
    try:
        gpu = subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version","--format=csv,noheader"],
                                      text=True,timeout=10).strip()
    except (OSError,subprocess.SubprocessError):
        gpu = "unverified"
    return {"arch": platform.machine(), "gpu_driver": gpu}

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def capture(a):
    raw = I.docker("inspect","--type","container","--format",
                   "{{json .Id}}\n{{json .Image}}\n{{json .Args}}\n{{json .Config.Env}}",a.container)
    if not raw:
        raise ValueError("cannot inspect local performance container")
    cid, image, argv, entries = map(json.loads, raw.splitlines())
    # The raw env is retained only in process memory; save the allowlisted
    # settings, including diagnostic/override markers separately.
    env = dict(x.split("=",1) for x in entries if "=" in x)
    geometry = {k: I.flag(argv,flag) for k,flag in
                (("context","--context"),("parallel","--parallel"),("kv","--kv-cache"),("name","--name"),
                 ("prompt_cache_gib","--prompt-cache-gib"),("max_tokens","--max-tokens"),("drafter","--drafter"))}
    out = {"schema":1,"profile":a.profile,"container_id":cid,"image_id":image,
           "geometry":geometry,"hardware":hardware(),"tuning":signature(env),
           "depth_cap":env.get("TF_INKLING2_PERF_SHARED_DEPTH","0"),
           "trace":env.get("TF_INKLING2_PERF_TRACE") == "1",
           "shared_costs":env.get("TF_INKLING2_SHARED_COSTS"),
           "adaptive":env.get("TF_INKLING2_PERF_ADAPTIVE"),
           "memory_reserve_gib":env.get("TENSORFOLD_MEMORY_RESERVE_GIB"),
           "calibration_active":any(env.get(k) for k in OVERRIDES | {"TF_INKLING2_PERF_VERIFY_MS"}),
           "calibration_sha256":I.digest({k:env[k] for k in sorted(OVERRIDES | {"TF_INKLING2_PERF_VERIFY_MS"}) if env.get(k)})}
    B.atomic_json(a.output,out)

def trace_input(path):
    p = Path(path)
    if p.suffix != ".log":
        raise ValueError("trace input must be the runner's .log")
    report = read_json(p.with_suffix(".json"))
    settings = read_json(p.with_suffix(".settings.json"))
    cfg = report["config"]
    dep = cfg["deployment"]
    if not settings["profile"].startswith("trace-v3-fcfs") or not settings["trace"]:
        raise ValueError("requires trace-v3-fcfs diagnostic profiles")
    if settings["calibration_active"] or settings["shared_costs"] != "1":
        raise ValueError("trace already uses calibration or lacks shared pricing")
    if (cfg["profile_label"] != settings["profile"] or dep["source"] != "local-container" or
        dep["container_id"] != settings["container_id"] or dep["image_id"] != settings["image_id"] or
        not re.fullmatch(r"[0-9a-f]{12,64}",dep["patch_hash"]) or
        not re.fullmatch(r"[0-9a-f]{40}",dep["revision"])):
        raise ValueError("trace/report/container provenance mismatch")
    identity = {k:dep[k] for k in ("revision","patch_hash","image_id")}
    identity.update({k:settings[k] for k in ("geometry","hardware","tuning")})
    identity["sampling"] = {k:cfg[k] for k in ("temperature","top_k","workload","effort","thinking_budget")}
    if identity["hardware"]["gpu_driver"] == "unverified":
        raise ValueError("GPU/driver identity unavailable")
    raw = p.read_bytes()
    return identity, {"path":str(p),"sha256":hashlib.sha256(raw).hexdigest(),
                      "depth_cap":settings["depth_cap"],"instance_id":dep["instance_id"]}, raw.decode(errors="replace")

def fit(paths, min_samples=8, discard=2, max_pos=None, verify_streams=None):
    identity=None; sources=[]; logs=[]; seen=set()
    for path in paths:
        ident, source, log = trace_input(path)
        if identity is not None and ident != identity:
            raise ValueError("incompatible engine/model/hardware/sampling/tuning traces; fit separately")
        if source["instance_id"] in seen or any(s["sha256"] == source["sha256"] for s in sources):
            raise ValueError("duplicate trace instance or log")
        seen.add(source["instance_id"]); identity=ident; sources.append(source); logs.append(log)
    if not sources:
        raise ValueError("at least one trace required")
    # Fit only observed timings; never invent anchors. The legacy global width
    # curve is diagnostic because it pools context. Use strict contextual
    # coverage or independently reviewed child hold curves for consumption.
    result=C.parse("\n".join(logs),min_samples,discard,verify_streams,max_pos)
    result["schema"]=1; result["identity"]=identity; result["sources"]=sources
    result["review_required"]=True
    return result

def candidate_values(report, mode):
    candidates=report["env_candidates"]
    keys=({"TF_INKLING2_PERF_CONTEXT_MS"} if mode=="context" else
          {"TF_INKLING2_PERF_DFLASH_HOLD_MS","TF_INKLING2_PERF_DSPARK_HOLD_MS"})
    if not keys <= candidates.keys():
        raise ValueError("insufficient context/child hold coverage; gather more traces")
    out={}
    for key in sorted(keys):
        value=candidates[key]
        # Strict grammar before shell export. Engine performs range validation.
        count=5 if key.endswith("CONTEXT_MS") else 3
        if not isinstance(value,str) or not value or any(
                len(item.split(":"))!=count or not re.fullmatch(r"\d+(?::\d+)+:\d+(?:\.\d+)?",item)
                for item in value.split(",")):
            raise ValueError("malformed calibration data")
        out[key]=value
    return out

def load(a):
    report=read_json(a.report)
    if report.get("schema") != 1 or report.get("review_required") is not True or not report.get("sources"):
        raise ValueError("invalid calibration report")
    identity=report["identity"]
    if identity["patch_hash"] != a.patch_hash or identity["revision"] != a.revision:
        raise ValueError("calibration engine/checkpoint differs from requested deployment")
    if a.image_id and identity["image_id"] != a.image_id:
        raise ValueError("calibration image differs from installed image")
    if identity["hardware"] != hardware():
        raise ValueError("calibration hardware/driver differs")
    if identity["tuning"] != signature(os.environ):
        raise ValueError("calibration tuning fingerprint differs; trace this exact kernel/KV/scheduler setup")
    geometry=identity["geometry"]
    if any(geometry[k] != os.environ.get(e) for k,e in
           (("context","CONTEXT"),("parallel","PARALLEL"),("kv","KV_DTYPE"))):
        raise ValueError("calibration context/parallel/KV geometry differs")
    for key,value in candidate_values(report,a.mode).items():
        print(key+"="+value)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    c=sub.add_parser("capture"); c.add_argument("--container",required=True); c.add_argument("--profile",required=True); c.add_argument("--output",required=True)
    f=sub.add_parser("fit"); f.add_argument("logs",nargs="+"); f.add_argument("--output",required=True)
    f.add_argument("--min-samples",type=int,default=8); f.add_argument("--discard",type=int,default=2)
    f.add_argument("--max-pos",type=int); f.add_argument("--verify-streams",type=int)
    l=sub.add_parser("load"); l.add_argument("report"); l.add_argument("--mode",choices=["context","holds"],required=True)
    l.add_argument("--patch-hash",required=True); l.add_argument("--revision",required=True); l.add_argument("--image-id")
    a=p.parse_args()
    try:
        if a.command=="capture": capture(a)
        elif a.command=="load": load(a)
        else:
            if a.min_samples<1 or a.discard<0 or (a.max_pos is not None and a.max_pos<1) or (a.verify_streams is not None and not 1<=a.verify_streams<=16):
                p.error("invalid coverage criteria")
            result=fit(a.logs,a.min_samples,a.discard,a.max_pos,a.verify_streams)
            B.atomic_json(a.output,result)
            print(json.dumps({"sources":len(result["sources"]),"context_coverage":result["context_coverage"],
                              "holds":result["holds"],"candidate_keys":sorted(result["env_candidates"])},indent=2))
            return 0 if result["env_candidates"] else 3
    except (OSError,ValueError,TypeError,KeyError) as e:
        p.exit(2,"calibration: "+str(e)+"\n")
    return 0

if __name__=="__main__": raise SystemExit(main())
