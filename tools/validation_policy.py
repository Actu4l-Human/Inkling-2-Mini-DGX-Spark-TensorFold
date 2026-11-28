#!/usr/bin/env python3
"""Qualification gates. Configurable performance/quality thresholds, mandatory budget and telemetry invariants."""
import math
import bench_agents as B


def rate(text):
    value=float(text)
    if not 0<=value<=1:
        raise ValueError("rate must be in [0,1]")
    return value


def nonnegative(text):
    value=float(text)
    if not math.isfinite(value) or value<0:
        raise ValueError("expected a finite nonnegative value")
    return value


def assess_batch(batch,streams,criteria,mode,*,expected_budget=None):
    """Apply gates per repetition, not just an aggregate that could hide a failing cell."""
    rows=batch.get("requests") or []
    issues=[]
    if len(rows)!=streams or not rows:
        return ["request count differs from expected stream count"]
    count=len(rows)
    visible=sum(type(r.get("answer_chars")) is int and r["answer_chars"]>0 for r in rows)
    complete=sum(type(r.get("answer_chars")) is int and r["answer_chars"]>0 and r.get("finish")=="stop" for r in rows)
    if visible/count < criteria["min_visible"]:
        issues.append(f"visible-answer rate {visible}/{count} below {criteria['min_visible']}")
    if complete/count < criteria["min_completed"]:
        issues.append(f"normal text completion rate {complete}/{count} below {criteria['min_completed']}")
    # Budget compliance is never relaxed by the completion-rate threshold.
    for i,r in enumerate(rows):
        cap=r.get("thinking_budget")
        if type(cap) is not int or cap<=0 or (expected_budget is not None and cap!=expected_budget):
            issues.append(f"request {i}: missing or unexpected positive thinking budget")
        elif B.budget_state(r)!="within":
            issues.append(f"request {i}: {B.budget_state(r)} reasoning budget (used {r.get('reasoning_tokens')}, cap {cap})")
        if r.get("finish") not in ("stop","length"):
            issues.append(f"request {i}: unexpected finish {r.get('finish')!r}")
        if type(r.get("completion_tokens")) is not int or not 0<r["completion_tokens"]<=r.get("max_tokens",0):
            issues.append(f"request {i}: missing/invalid completion usage")
        elif type(r.get("reasoning_tokens")) is int and r["reasoning_tokens"]>r["completion_tokens"]:
            issues.append(f"request {i}: reasoning usage exceeds total completion usage")
        prompt=r.get("prompt_tokens")
        if type(prompt) is not int or prompt<=0 or prompt<.9*r.get("pad",0):
            issues.append(f"request {i}: missing or unexpectedly short prompt usage")
        if r.get("pad",0)>=criteria["cache_min_pad"] and mode in ("cold","warm"):
            ratio=B.cache_ratio(r)
            if ratio is None:
                issues.append(f"request {i}: missing cache metrics")
            elif mode=="cold" and ratio>criteria["cold_max_ratio"]:
                issues.append(f"request {i}: cold cache ratio {ratio:.4f} exceeds {criteria['cold_max_ratio']}")
            elif mode=="warm" and ratio<criteria["warm_min_ratio"]:
                issues.append(f"request {i}: warm cache ratio {ratio:.4f} below {criteria['warm_min_ratio']}")
    minimum=criteria["min_tps"]
    if minimum and (batch.get("aggregate_wall_tps") is None or batch["aggregate_wall_tps"]<minimum):
        issues.append(f"wall TPS {batch.get('aggregate_wall_tps')} below {minimum}")
    maximum=criteria["max_ttft_p95"]
    if maximum and (any(r.get("ttft_s") is None for r in rows) or batch.get("ttft_p95_s") is None or
                    batch["ttft_p95_s"]>maximum):
        issues.append(f"TTFT p95 missing or exceeds {maximum}s")
    return issues


def summary(batches):
    rows=[r for b in batches for r in b["requests"]]
    return {
        "requests":len(rows),
        "visible_answers":sum(r["answer_chars"]>0 for r in rows),
        "completed_answers":sum(r["answer_chars"]>0 and r["finish"]=="stop" for r in rows),
        "truncated":sum(r["finish"]=="length" for r in rows),
        "budget_violations":sum(B.budget_state(r)=="violation" for r in rows),
        "missing_reasoning_metrics":sum(B.budget_state(r)=="missing" for r in rows),
        "uncapped_requests":sum(B.budget_state(r)=="uncapped" for r in rows),
    }


def assess_matrix(matrix,config,criteria):
    modes=("cold","warm") if config["cache_mode"]=="both" else (config["cache_mode"],)
    expected={(s,p,m) for s in config["streams"] for p in config["pads"] for m in modes}
    seen=set()
    violations=[]
    all_batches=[]
    for cell in matrix:
        key=(cell["streams"],cell["pad"],cell["cache_mode"])
        if key in seen or key not in expected:
            violations.append({"cell":list(key),"issues":["unexpected or duplicate matrix cell"]})
        seen.add(key)
        if len(cell["runs"])!=config["reps"]:
            violations.append({"cell":list(key),"issues":["missing repetitions"]})
        for i,batch in enumerate(cell["runs"]):
            all_batches.append(batch)
            issues=assess_batch(batch,cell["streams"],criteria,cell["cache_mode"],expected_budget=config["thinking_budget"])
            for r in batch.get("requests",[]):
                if r.get("max_tokens")!=config["tokens"] or r.get("pad")!=cell["pad"]:
                    issues.append("request does not match the planned context/output budget")
            if issues:
                violations.append({"cell":list(key),"repetition":i,"issues":issues})
    for missing in sorted(expected-seen):
        violations.append({"cell":list(missing),"issues":["missing matrix cell"]})
    return {"status":"FAIL" if violations else "PASS","violations":violations,
            "summary":summary(all_batches),"config":config,"criteria":criteria,"matrix":matrix}


def assess_mixed(result,config,criteria):
    failures=[]
    batches=result["runs"]
    if len(batches)!=config["reps"]:
        failures.append({"issues":["missing mixed repetitions"]})
    for i,batch in enumerate(batches):
        issues=assess_batch(batch,config["streams"],criteria,"cold")
        rows=batch["requests"]
        if {r.get("pad") for r in rows}!=set(config["pads"]) or {r.get("thinking_budget") for r in rows}!=set(config["budgets"]):
            issues.append("batch did not exercise every configured context and cap")
        if any(r.get("max_tokens")!=config["tokens"] for r in rows):
            issues.append("mixed request output budget differs from plan")
        scored=[r for r in rows if "expected" in r]
        if not scored or sum(r.get("correct") is True for r in scored)/len(scored)<criteria["min_mixed_accuracy"]:
            issues.append("objective mixed retrieval accuracy below threshold or not measured")
        if issues:
            failures.append({"repetition":i,"issues":issues})
    reached=sum(type(r.get("thinking_budget")) is int and r["thinking_budget"]>0 and
                r.get("reasoning_tokens")==r["thinking_budget"] for b in batches for r in b["requests"])
    status="FAIL" if failures else "PASS" if reached>0 else "UNCHECKED"
    return dict(result,status=status,violations=failures,summary=summary(batches),config=config,criteria=criteria,
                cap_reached=reached,coverage_note=None if reached else "No mixed request reached its cap; enforcement boundary not exercised.")
