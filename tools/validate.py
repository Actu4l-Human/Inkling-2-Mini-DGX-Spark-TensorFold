#!/usr/bin/env python3
"""Versioned live qualification: selective checks, resumable reports, strict capped agent gates."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

sys.dont_write_bytecode=True
import client
import bench_agents as B
import needle
import agent_checks as A
import codecheck
import reasoning_sweep
import stress_agents as S
import validation_identity as I
import validation_policy as P

HERE=Path(__file__).resolve().parent
SCHEMA=2
QUICK=("health","exact_short","exact_dspark_3k","prompt_reuse","needle_32k",
       "budget_short","budget_long","vision","strict_json","tool_calls")
FULL=QUICK+("exact_dspark_24k","needle_200k","agent_throughput","mixed_agents","reasoning_sweep","code_correctness")
VALID_STATUSES=("PASS","FAIL","ERROR","UNCHECKED","SKIP","RUNNING","INTERRUPTED")

# Explicit CLI values override VALIDATION_* variables, then defaults. Resume
# uses the original plan, refusing a supplied change instead of merging stale passes.
OPTIONS={
    "streams": ("1,2,4,8",B.positive_list),
    "pads": ("0,12000",lambda x:B.positive_list(x,True)),
    "reps": ("2",int),
    "tokens": ("8192",int),
    "effort": ("0.2",B.effort_value),
    "thinking_budget": ("1024",int),
    "seed": ("1234",int),
    "cache_mode": ("cold",str),
    "timeout": ("1800",int),
    "mixed_streams": ("8",int),
    "mixed_pads": ("0,3000,12000,24000",lambda x:B.positive_list(x,True)),
    "mixed_budgets": ("128,512,1024,2048",B.positive_list),
    "mixed_efforts": ("high,0.2,0.4,0.6",lambda x:[B.effort_value(s) for s in x.split(",")]),
    "mixed_reps": ("2",int),
    "mixed_tokens": ("8192",int),
    "mixed_seed": ("37001",int),
    "min_visible": ("1",P.rate),
    "min_completed": ("1",P.rate),
    "min_mixed_accuracy": ("1",P.rate),
    "cold_max_ratio": ("0.10",P.rate),
    "warm_min_ratio": ("0.90",P.rate),
    "cache_min_pad": ("2048",int),
    "min_tps": ("0",P.nonnegative),
    "max_ttft_p95": ("0",P.nonnegative),
    "code_image": ("python:3.12-alpine",str),
}
SKIPS=("skip_vision","skip_code","skip_budget")


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def subprocess_check(name,args,timeout=3600):
    proc=subprocess.run([sys.executable,str(HERE/name),*args],capture_output=True,text=True,timeout=timeout)
    print(proc.stdout,end="",flush=True)
    if proc.stderr:
        print(proc.stderr,end="",file=sys.stderr,flush=True)
    return {"status":{0:"PASS",1:"FAIL",2:"ERROR",3:"UNCHECKED"}.get(proc.returncode,"ERROR"),
            "exit":proc.returncode,"stdout":proc.stdout[-16000:],"stderr":proc.stderr[-4000:]}


def retrieval(size):
    row=needle.run_case(size)
    return {"status":"PASS" if row["found"] else "FAIL","result":row}


def health():
    h=client.get_json("/health")
    m=client.get_json("/v1/models")
    ok=h.get("status")=="ok" and any(x.get("id")==client.model_id() for x in m.get("data",[]))
    return {"status":"PASS" if ok else "FAIL","health":h,"models":m}


def overall(checks,required=None):
    statuses=[checks.get(k,{}).get("status","NOT_RUN") for k in (required if required is not None else checks)]
    if any(s in ("FAIL","ERROR") for s in statuses):
        return "FAIL"
    if any(s=="UNCHECKED" for s in statuses):
        return "UNCHECKED"
    if statuses and all(s=="PASS" for s in statuses):
        return "PASS"
    return "PARTIAL" if statuses else "UNCHECKED"


def only_names(values):
    names=[s.strip() for v in values or [] for s in v.split(",") if s.strip()]
    if values and not names:
        raise ValueError("--only needs at least one check")
    unknown=set(names)-set(FULL)
    if unknown:
        raise ValueError("unknown checks: "+", ".join(sorted(unknown)))
    return names


def unique(values):
    return list(dict.fromkeys(values))


def make_plan(args,previous=None):
    old=(previous or {}).get("plan") or {}
    names=only_names(args.only)
    profile=args.profile or old.get("profile") or ("full" if any(n not in QUICK for n in names) else "quick")
    checks=list(FULL if profile=="full" else QUICK)
    if set(names)-set(checks):
        raise ValueError("selected full-only check requires --profile full")
    opts={}
    for key,(default,parser) in OPTIONS.items():
        raw=getattr(args,key)
        if raw is None:
            if key in old.get("options",{}):
                opts[key]=old["options"][key]
                continue
            raw=os.getenv("VALIDATION_"+key.upper())
            if raw is None:
                raw=os.getenv("CODECHECK_IMAGE",default) if key=="code_image" else default
        try:
            opts[key]=parser(raw)
        except (ValueError,TypeError,argparse.ArgumentTypeError) as exc:
            raise ValueError(f"invalid --{key.replace('_','-')}: {exc}") from None
    for key in SKIPS:
        value=getattr(args,key)
        opts[key]=old.get("options",{}).get(key,False) if value is None else value
    for k in ("streams","pads","mixed_pads","mixed_budgets","mixed_efforts"):
        opts[k]=unique(opts[k])
    if (min(opts["reps"],opts["tokens"],opts["timeout"],opts["mixed_reps"],opts["mixed_tokens"])<1 or
            not 0<opts["thinking_budget"]<opts["tokens"] or max(opts["streams"])>16 or
            not 3<=opts["mixed_streams"]<=16):
        raise ValueError("qualification needs positive repetitions/timeout, 1..16 streams, 3..16 mixed streams and 0 < cap < output")
    if opts["cache_mode"] not in ("cold","warm","both"):
        raise ValueError("qualification cache mode is cold, warm or both; replay is standalone diagnostic only")
    if not 1<=opts["cache_min_pad"] or opts["cold_max_ratio"]>=opts["warm_min_ratio"]:
        raise ValueError("cache minimum pad must be positive; cold maximum must be less than warm minimum")
    if (len(opts["mixed_pads"])<2 or len(opts["mixed_budgets"])<2 or
            max(len(opts["mixed_pads"]),len(opts["mixed_budgets"]))>opts["mixed_streams"] or
            max(opts["mixed_budgets"])>=opts["mixed_tokens"]):
        raise ValueError("mixed stress needs multiple distinct contexts/caps fitting in one batch and caps below output")
    if not opts["code_image"] or opts["code_image"].startswith("-"):
        raise ValueError("invalid local code sandbox image")
    code_image_id=I.local_image_id(opts["code_image"]) if profile=="full" and not opts["skip_code"] else None
    plan={"schema_version":SCHEMA,"profile":profile,"options":opts,"required_checks":checks,"code_image_id":code_image_id}
    if previous and old!=plan:
        raise ValueError("validation plan/criteria or sandbox image changed; use a new report, not --resume")
    return plan,names


def criteria(o):
    return {k:o[k] for k in ("min_visible","min_completed","min_mixed_accuracy","cold_max_ratio",
                             "warm_min_ratio","cache_min_pad","min_tps","max_ttft_p95")}


def throughput(o):
    config={k:o[k] for k in ("streams","pads","reps","tokens","effort","thinking_budget","seed","cache_mode","timeout")}
    config["temperature"]=.6
    config["draft"]=True
    config["workload"]="code"
    matrix=B.run_matrix(o["streams"],o["pads"],o["reps"],o["tokens"],o["effort"],o["thinking_budget"],o["seed"],
                        cache_mode=o["cache_mode"],timeout=o["timeout"])
    return P.assess_matrix(matrix,config,criteria(o))


def mixed(o):
    config={k.removeprefix("mixed_"):o[k] for k in ("mixed_streams","mixed_pads","mixed_budgets","mixed_efforts",
                                                     "mixed_reps","mixed_tokens","mixed_seed")}
    config["timeout"]=o["timeout"]
    return P.assess_mixed(S.run(**config),config,criteria(o))


def check_functions(plan):
    o=plan["options"]
    return {
        "health":(health,False),
        "exact_short":(lambda:subprocess_check("exact.py",["--max-tokens","512"]),False),
        "exact_dspark_3k":(lambda:subprocess_check("exact.py",["--pad","3k","--max-tokens","512"]),False),
        "prompt_reuse":(lambda:subprocess_check("prompt_reuse.py",["12000","3","--other"]),False),
        "needle_32k":(lambda:retrieval(32000),False),
        "budget_short":(lambda:A.check_budget(0),o["skip_budget"]),
        "budget_long":(lambda:A.check_budget(3000),o["skip_budget"]),
        "vision":(A.check_vision,o["skip_vision"]),
        "strict_json":(lambda:A.check_structure(0 if o["skip_budget"] else 64),False),
        "tool_calls":(lambda:A.check_tool(0 if o["skip_budget"] else 64),False),
        "exact_dspark_24k":(lambda:subprocess_check("exact.py",["--pad","24k","--max-tokens","512"]),False),
        "needle_200k":(lambda:retrieval(200000),False),
        "agent_throughput":(lambda:throughput(o),False),
        "mixed_agents":(lambda:mixed(o),False),
        "reasoning_sweep":(lambda:reasoning_sweep.run((.2,.4,.54,.6),(1234,4321,2026)),False),
        "code_correctness":(lambda:codecheck.run((.2,.4),(1234,4321),plan["code_image_id"] or o["code_image"]),o["skip_code"]),
    }


def select_checks(plan,previous,names,retry_failed=False):
    required=plan["required_checks"]
    old=(previous or {}).get("checks",{})
    selected=[]
    for name in required:
        if name=="health":
            continue
        if names and name not in names:
            continue
        status=old.get(name,{}).get("status","NOT_RUN")
        if retry_failed and status=="PASS":
            continue
        if previous and not retry_failed and not names and status not in ("NOT_RUN","RUNNING","INTERRUPTED"):
            continue
        selected.append(name)
    # A live health check always runs, even on a targeted retry.
    return ["health",*selected]


def compare(before,after):
    result={}
    for name,row in after["checks"].items():
        old=(before.get("checks") or {}).get(name)
        if not old:
            continue
        entry={"previous_status":old.get("status"),"status":row.get("status"),
               "previous_wall_s":old.get("wall_s"),"wall_s":row.get("wall_s")}
        if name=="agent_throughput":
            comparable=(old.get("config") is not None and old.get("config")==row.get("config") and
                        old.get("criteria")==row.get("criteria"))
            entry["same_benchmark_config_and_criteria"]=comparable
            entry["cells"]=[]
            if comparable:
                prior={(c["pad"],c["streams"],c.get("cache_mode")):c for c in old.get("matrix",[])}
                for c in row.get("matrix",[]):
                    key=(c["pad"],c["streams"],c.get("cache_mode"))
                    if key in prior:
                        b=prior[key]
                        entry["cells"].append({"pad":key[0],"streams":key[1],"cache_mode":key[2],
                            "previous_wall_tps":b["median_wall_tps"],"wall_tps":c["median_wall_tps"],
                            "previous_ttft_s":b["median_ttft_s"],"ttft_s":c["median_ttft_s"],
                            "previous_cache_ratio":b.get("median_cache_ratio"),"cache_ratio":c.get("median_cache_ratio"),
                            "previous_completed":b.get("completed_answers"),"completed":c.get("completed_answers")})
        result[name]=entry
    return result


def save(report,path):
    report["updated_at"]=now()
    report["not_run"]=[n for n in report["plan"]["required_checks"] if n not in report["checks"]]
    B.atomic_json(path,report)


def finish_code(status):
    return client.PASS if status=="PASS" else client.FAIL if status=="FAIL" else client.UNCHECKED


def run_locked(args,p,path):
    resume=args.resume or args.retry_failed
    previous=None
    if resume:
        if not path.is_file():
            p.error("--resume requires an existing --output report")
        try:
            previous=json.loads(path.read_text())
        except (OSError,ValueError) as exc:
            p.error("cannot read report: "+str(exc))
        if previous.get("schema_version")!=SCHEMA:
            p.error("legacy reports are comparison baselines only; create a new schema-2 report")
    elif path.exists() and not args.overwrite:
        p.error("report exists; use --resume, --retry-failed, --overwrite (archives old report), or a new --output")

    try:
        plan,names=make_plan(args,previous)
        previous_identity=(previous or {}).get("identity",{})
        # For a local resume, recover originally supplied release labels, but
        # discover and compare the actual container anew. Remote attestations
        # must be explicitly supplied each time.
        local_resume=previous_identity.get("source")=="local-container"
        identity=I.identity(client.API_URL,client.model_id(),args.container_name,
                            args.revision or (previous_identity.get("revision") if local_resume else None),
                            args.patch_hash or (previous_identity.get("patch_hash") if local_resume else None),
                            args.image_id or (previous_identity.get("image_id") if local_resume else None),
                            args.tool_hash,args.deployment_id)
        if previous:
            I.assert_resume(previous_identity,identity)
            if previous.get("plan_hash")!=I.digest(plan):
                raise ValueError("previous report plan hash is inconsistent")
    except (ValueError,client.ApiError) as exc:
        p.error(str(exc))

    selected=select_checks(plan,previous,names,args.retry_failed)
    if previous:
        report=previous
    else:
        if path.exists():
            archive=path.with_name(path.name+"."+uuid.uuid4().hex[:12]+".bak.json")
            os.replace(path,archive)
            print("Archived previous report: "+str(archive),flush=True)
        report={"schema_version":SCHEMA,"timestamp":now(),"profile":plan["profile"],
                **{k:identity[k] for k in ("revision","patch_hash","image_id","tool_hash")},
                "identity":identity,"plan":plan,"plan_hash":I.digest(plan),"checks":{},"history":{}}
    report["selected_checks"]=selected
    report["selection_status"]="IN_PROGRESS"
    report["status"]="IN_PROGRESS"
    save(report,path)
    functions=check_functions(plan)
    for name in selected:
        fn,skip=functions[name]
        prior=report["checks"].get(name)
        if prior is not None:
            # Retain prior failed or passing evidence; don't silently replace it.
            report.setdefault("history",{}).setdefault(name,[]).append(prior)
        if skip:
            report["checks"][name]={"status":"SKIP","why":"explicit operator skip","timestamp":now()}
            save(report,path)
            continue
        report["checks"][name]={"status":"RUNNING","timestamp":now()}
        save(report,path)
        print("\n=== "+name+" ===",flush=True)
        start=time.monotonic()
        try:
            if name in ("agent_throughput","mixed_agents"):
                # Do not certify advertised slot concurrency that a smaller
                # server can only queue. The benchmark does not prove overlap
                # beyond the actual request scheduling.
                slots=report["checks"]["health"].get("health",{}).get("max_batch_size")
                need=max(plan["options"]["streams"]) if name=="agent_throughput" else plan["options"]["mixed_streams"]
                if type(slots) is not int or slots<need:
                    raise ValueError(f"server max_batch_size {slots!r} cannot verify {need} slots")
            row=fn()
            if row.get("status") not in VALID_STATUSES:
                raise ValueError("invalid check status")
        except KeyboardInterrupt:
            report["checks"][name]={"status":"INTERRUPTED","timestamp":now(),"wall_s":time.monotonic()-start}
            report["status"]="INTERRUPTED"
            report["selection_status"]="INTERRUPTED"
            save(report,path)
            print("Interrupted; resume with --resume --retry-failed",flush=True)
            return 130
        except Exception as exc:
            row={"status":"ERROR","why":(type(exc).__name__+": "+str(exc))[:1000]}
        row["wall_s"]=time.monotonic()-start
        row["timestamp"]=now()
        report["checks"][name]=row
        print(name+": "+row["status"],flush=True)
        save(report,path)
        if name=="health" and row["status"]!="PASS":
            break

    # Verify the same container/session and code are still being tested at the end.
    # Remote identities are explicit operator attestations, not independently verified.
    if identity["source"]=="local-container":
        try:
            current=I.identity(client.API_URL,client.model_id(),args.container_name,
                               identity["revision"],identity["patch_hash"],identity["image_id"],identity["tool_hash"])
            I.assert_resume(identity,current)
        except ValueError as exc:
            report["checks"]["health"].update(status="ERROR",why=str(exc))
    report["status"]=overall(report["checks"],plan["required_checks"])
    report["selection_status"]=overall(report["checks"],selected)
    if args.baseline:
        try:
            report["comparison"]=compare(json.loads(Path(args.baseline).read_text()),report)
        except (OSError,ValueError,TypeError) as exc:
            report["baseline_error"]=str(exc)
    save(report,path)
    print(f"\n{report['status']} (selected: {report['selection_status']}): {path}",flush=True)
    # Targeted commands can succeed without claiming full-profile qualification.
    return finish_code(report["selection_status"] if names else report["status"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",choices=["quick","full"])
    p.add_argument("--output",default="validation/report.json")
    p.add_argument("--only",action="append",help="comma-separated checks; repeatable")
    p.add_argument("--resume",action="store_true",help="continue unfinished checks, or rerun --only")
    p.add_argument("--retry-failed",action="store_true",help="resume and run non-passing/missing checks")
    p.add_argument("--overwrite",action="store_true",help="archive an existing report and start a new one")
    p.add_argument("--list-checks",action="store_true")
    p.add_argument("--print-plan-hash",action="store_true",help="print effective plan fingerprint without inference")
    p.add_argument("--revision")
    p.add_argument("--patch-hash")
    p.add_argument("--image-id")
    p.add_argument("--tool-hash")
    p.add_argument("--container-name",default=os.getenv("CONTAINER_NAME","inkling2-mini-tf"))
    p.add_argument("--deployment-id",help="operator-attested remote deployment identity; requires release metadata")
    p.add_argument("--baseline")
    for key in SKIPS:
        p.add_argument("--"+key.replace("_","-"),action="store_true",default=None)
    for key,(default,_) in OPTIONS.items():
        p.add_argument("--"+key.replace("_","-"),default=None,
                       help=f"VALIDATION_{key.upper()} or default {default}")
    a=p.parse_args()
    if a.list_checks:
        print("quick: "+", ".join(QUICK)+"\nfull additions: "+", ".join(FULL[len(QUICK):]))
        return client.PASS
    if a.overwrite and (a.resume or a.retry_failed):
        p.error("--overwrite conflicts with resume/retry")
    if a.print_plan_hash:
        if a.resume or a.retry_failed or a.only:
            p.error("--print-plan-hash requires a whole new profile")
        try:
            plan,_=make_plan(a)
        except ValueError as exc:
            p.error(str(exc))
        print(I.digest(plan))
        return client.PASS
    path=Path(a.output)
    if a.baseline and Path(a.baseline).resolve()==path.resolve():
        p.error("--baseline and --output must be different files")
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_name(path.name+".lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            p.error("another validator is writing this report")
        return run_locked(a,p,path)


if __name__=="__main__":
    client.run(main)
