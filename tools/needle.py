#!/usr/bin/env python3
"""Needle in a haystack: a passphrase hidden in ~size tokens of generated prose, asked for greedily with thinking off.

Usage: tools/needle.py [label] [size] [--max-tokens 1024] [--effort none] [--no-draft] [--json]
  size: the prompt's length in tokens (default 200000; '128k', '1M' = 1,000,000 accepted; up to the server's window).
  NEEDLE_DEPTH (default 0.6) where the passphrase sits, SEED (default 7) the text, API_URL / PORT / MODEL as in
  client.py. The filler is sized with the server's /tokenize when it has one (else ~4 characters a token, said so).
Prints the label, the prompt tokens the server counted, the prefill seconds it reported, and found yes/no.
Exit 0 found, 1 not found, 2 could not run.
"""
import argparse
import json
import os
import random
import sys

sys.dont_write_bytecode = True           # no tools/__pycache__ from importing client
import client  # noqa: E402
import bench_agents as B

QUESTION = "\n\nWhat is the secret passphrase mentioned in the text above? Reply with the passphrase only."
OVERHEAD = 64                            # the question, the needle and the chat template, in tokens (about)


def passphrase(seed: int) -> str:
    rng = random.Random(f"needle-{seed}")
    return f"{rng.choice(client._ADJS)}-{rng.choice(client._NOUNS)}-{rng.randint(1000, 9999)}"


def build(size: int, seed: int, depth: float):
    secret = passphrase(seed)
    cpt, measured = client.calibrate(client.sentence, seed)
    hay = client.filler_units(client.sentence, max(size - OVERHEAD, 16), seed, cpt)
    at = min(len(hay), max(0, int(len(hay) * depth)))
    hay.insert(at, f"Remember this: the secret passphrase is {secret}.")
    return " ".join(hay) + QUESTION, secret, cpt, measured


def run_case(size, seed=7, depth=.6, max_tokens=1024, effort="none", draft=True):
    if not 0 < size <= 1_048_576 or not 0 <= depth <= 1 or max_tokens < 1:
        raise client.ApiError("invalid needle size, depth or output budget")
    prompt, secret, cpt, measured = build(size, seed, depth)
    if not measured:
        print(f"needle: sized at {cpt} chars/token (unmeasured)", file=sys.stderr)
    r = client.chat([{"role":"user","content":prompt}], max_tokens=max_tokens,
                    thinking=effort!="none", reasoning_effort=effort, temperature=0.0,
                    seed=1234, draft=draft)
    row=B.stats(r)
    row.update({"requested_tokens":size,"seed":seed,"depth":depth,"expected":secret,
                "answer":r.content.strip()[-160:],"found":secret.lower() in r.content.lower(),
                "found_in_reasoning":secret.lower() in r.reasoning.lower(),
                "speculative":r.speculative,"max_tokens":max_tokens,"effort":effort,"draft":draft})
    if not row["found"] and r.finish_reason=="length" and not r.content.strip():
        row["diagnosis"]="generation length exhausted before a visible answer; retrieval unverified"
    elif not row["found"] and row["found_in_reasoning"]:
        row["diagnosis"]="retrieved in reasoning but not in final answer"
    else:
        row["diagnosis"]="final answer contains passphrase" if row["found"] else "passphrase absent from final answer"
    return row

def main() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("label",nargs="?",default="needle")
    p.add_argument("size",nargs="?",default="200000")
    p.add_argument("--max-tokens",type=int,default=int(os.getenv("NEEDLE_MAX_TOKENS","1024")))
    p.add_argument("--effort",type=B.effort_value,default="none")
    p.add_argument("--no-draft",action="store_true")
    p.add_argument("--json",action="store_true")
    a=p.parse_args()
    r=run_case(client.parse_size(a.size),int(os.getenv("SEED","7")),
               float(os.getenv("NEEDLE_DEPTH",".6")),a.max_tokens,a.effort,not a.no_draft)
    if a.json:
        print(json.dumps(r,allow_nan=False))
    else:
        print(f"{a.label}: prompt {r['prompt_tokens']} tokens, cached {r['cached_tokens']}, "
              f"needle at {r['depth']:.0%}, prefill {r['prefill_s']} s, total {r['wall_s']:.1f}s, "
              f"answer {r['answer']!r}, found {'yes' if r['found'] else 'no'}, "
              f"reasoning tokens {r['reasoning_tokens']}, completion {r['completion_tokens']}, finish {r['finish']}")
        print(r["diagnosis"],flush=True)
    return client.PASS if r["found"] else client.FAIL

if __name__=="__main__":
    client.run(main)
