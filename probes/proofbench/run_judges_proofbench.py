#!/usr/bin/env python3
"""Independent replication: the paper's three cheap judges, run on ProofBench.

Mirrors ../../code/run_judges.py exactly where it matters:
  * same judge prompt (../../prompt/judge_gt.md), same {problem, ground_truth,
    candidate} substitution, same <points>N out of 7</points> parser
  * same three judges / reasoning configs:
        openai/gpt-oss-120b        reasoning effort "xhigh"
        deepseek/deepseek-v4-flash default reasoning (no reasoning field)
        google/gemma-4-31b-it      reasoning effort "high"
  * direct OpenRouter HTTP (no litellm), max_tokens=32768, timeout=600
  * NO seed parameter (a seed perturbs OpenRouter provider routing)
  * exact usage.cost from the response, flat $/M fallback

Differences from the reference runner, all deliberate:
  * dataset is ProofBench (HuggingFace wenjiema02/ProofBench, MIT), train split,
    435 instances, instead of IMO-GradingBench
  * ProofBench ships a `marking_scheme` per problem; it is NOT passed to the judge
    (the paper withholds marking schemes; the judge sees problem + reference
    solution + candidate proof only)
  * the served provider is recorded per call (OpenRouter `provider` field)
  * a call whose score fails to parse is retried (up to 2 retries) rather than
    recorded as None on the first try; scores are never fabricated
  * global cost cap, aborts the whole run at $15

Usage:
    python run_judges_proofbench.py --smoke        # 2 instances x 3 judges
    python run_judges_proofbench.py                # full 435 x 3
    python run_judges_proofbench.py --judge gpt-oss-120b --limit 20
"""
import argparse
import concurrent.futures
import json
import os
import re
import statistics as st
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent                      # repository root
PROMPT_PATH = REPO_ROOT / "prompt" / "judge_gt.md"
DATA = HERE / "data" / "proofbench_instances.jsonl"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

load_dotenv(REPO_ROOT / ".env")  # OPENROUTER_API_KEY, or set it in the environment
KEY = os.getenv("OPENROUTER_API_KEY")

URL = "https://openrouter.ai/api/v1/chat/completions"
MAX_TOKENS = 32768          # preserved from the reference runner
TIMEOUT = 600               # preserved
WORKERS_PER_MODEL = 50
GLOBAL_COST_CAP = 15.0      # hard abort
PROMPT = PROMPT_PATH.read_text()

CONFIGS = [
    {"judge_id": "gpt-oss-120b", "model": "openai/gpt-oss-120b",
     "reasoning_config": "xhigh", "reasoning": {"effort": "xhigh"}, "flat_per_M": 0.15},
    {"judge_id": "deepseek-v4-flash", "model": "deepseek/deepseek-v4-flash",
     "reasoning_config": "default", "reasoning": None, "flat_per_M": 0.28},
    {"judge_id": "gemma-4-31b-it", "model": "google/gemma-4-31b-it",
     "reasoning_config": "high", "reasoning": {"effort": "high"}, "flat_per_M": 0.38},
]

_print_lock = threading.Lock()
_cost_lock = threading.Lock()
_cost = {"spent": 0.0, "aborted": False}


def log(msg):
    with _print_lock:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def add_cost(c):
    with _cost_lock:
        _cost["spent"] += c
        if _cost["spent"] >= GLOBAL_COST_CAP and not _cost["aborted"]:
            _cost["aborted"] = True
            log(f"!!! GLOBAL COST CAP HIT ${_cost['spent']:.2f} — aborting remaining calls !!!")
        return _cost["spent"]


def parse_score(text):
    """Identical to the reference runner's parser."""
    if not text:
        return None
    m = re.search(r"<points>\s*(\d+)\s*out of 7\s*</points>", text, re.I)
    if m:
        v = int(m.group(1))
        return v if 0 <= v <= 7 else None
    m = re.search(r"\b([0-7])\s*(?:/\s*7|out of 7)", text, re.I)
    return int(m.group(1)) if m else None


def build_prompt(rec):
    """Judge sees problem + reference solution + candidate proof. No marking scheme."""
    return (PROMPT.replace("{problem}", rec["problem"])
                  .replace("{ground_truth}", rec["reference_solution"])
                  .replace("{candidate}", rec["model_solution"]))


def call_once(cfg, prompt):
    body = {"model": cfg["model"], "messages": [{"role": "user", "content": prompt}],
            "max_tokens": MAX_TOKENS}
    if cfg["reasoning"]:
        body["reasoning"] = cfg["reasoning"]
    r = requests.post(URL, headers={"Authorization": f"Bearer {KEY}",
                                    "Content-Type": "application/json"},
                      json=body, timeout=TIMEOUT)
    d = r.json()
    if r.status_code != 200 or "error" in d:
        msg = str(d.get("error", d))
        if "insufficient" in msg.lower() or "credit" in msg.lower():
            raise RuntimeError(f"NON-RETRYABLE: {msg}")
        raise ValueError(f"HTTP {r.status_code}: {msg[:200]}")
    ch = d["choices"][0]
    u = d.get("usage", {}) or {}
    cd = u.get("completion_tokens_details", {}) or {}
    msg = ch["message"]
    # reasoning-only replies: fall back to the reasoning channel (see repo memory)
    content = msg.get("content") or msg.get("reasoning") or msg.get("reasoning_content") or ""
    tot = u.get("total_tokens", 0) or 0
    cost = u.get("cost")
    if not cost:
        cost = round(cfg["flat_per_M"] * tot / 1e6, 6)
    usage = {"prompt_tokens": u.get("prompt_tokens", 0),
             "completion_tokens": u.get("completion_tokens", 0),
             "reasoning_tokens": cd.get("reasoning_tokens", 0),
             "total_tokens": tot, "cost": cost,
             "finish_reason": ch.get("finish_reason"),
             "provider": d.get("provider"), "served_model": d.get("model"),
             "generation_id": d.get("id")}
    return content, usage


def grade(cfg, rec, retries=2, backoff=4.0):
    """Up to retries+1 attempts. An unparseable score counts as a failed attempt."""
    prompt = build_prompt(rec)
    attempts, spent, last_err, last_content, last_usage = 0, 0.0, None, None, None
    for attempt in range(retries + 1):
        if _cost["aborted"]:
            return {"score": None, "error": "global cost cap", "cost": 0.0, "attempts": attempts}
        attempts += 1
        try:
            content, u = call_once(cfg, prompt)
            spent += u["cost"]
            add_cost(u["cost"])
            score = parse_score(content)
            last_content, last_usage = content, u
            if score is not None:
                return {"score": score, "verdict": content, "usage": u, "cost": spent,
                        "provider": u["provider"], "finish_reason": u["finish_reason"],
                        "attempts": attempts}
            last_err = f"unparseable (finish_reason={u['finish_reason']}, len={len(content)})"
        except RuntimeError:
            raise
        except Exception as e:
            last_err = str(e)
        if attempt < retries:
            time.sleep(backoff * (2 ** attempt))
    return {"score": None, "error": last_err, "cost": spent, "attempts": attempts,
            "verdict": last_content, "usage": last_usage,
            "provider": (last_usage or {}).get("provider"),
            "finish_reason": (last_usage or {}).get("finish_reason")}


def quick_stats(results):
    valid = [r for r in results if r.get("score") is not None]
    if not valid:
        return {"n": len(results), "n_valid": 0}
    h = [r["expert_rating"] for r in valid]
    j = [r["score"] for r in valid]
    agree = sum(1 for a, b in zip(h, j) if (a >= 6) == (b >= 6)) / len(valid)
    return {"n": len(results), "n_valid": len(valid),
            "pass_agree_at_6": round(agree, 4),
            "mean_judge": round(st.mean(j), 3), "mean_expert": round(st.mean(h), 3),
            "cost_usd": round(sum(r.get("cost", 0) for r in results), 4)}


def run_config(cfg, sample, ts, tag_suffix=""):
    jid = cfg["judge_id"]
    tag = f"{jid}@{cfg['reasoning_config']}"
    out_path = RESULTS / f"raw_{jid}_{cfg['reasoning_config']}{tag_suffix}_{ts}.json"
    partial = out_path.with_name(out_path.stem + "_partial.json")

    def worker(rec):
        base = {k: rec[k] for k in ("instance_id", "problem_id", "generator", "contest",
                                    "contest_year", "expert_rating")}
        try:
            out = grade(cfg, rec)
        except RuntimeError as e:
            out = {"score": None, "error": str(e), "cost": 0.0, "attempts": 1}
        base.update(out)
        return base

    results, t0, last = [], time.time(), 0
    log(f"START {tag}: {len(sample)} instances, {WORKERS_PER_MODEL} workers")
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS_PER_MODEL) as ex:
        futs = [ex.submit(worker, r) for r in sample]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
            if len(results) - last >= 50:
                last = len(results)
                s = quick_stats(results)
                log(f"  [{tag}] {len(results)}/{len(sample)} valid={s.get('n_valid')} "
                    f"agree={s.get('pass_agree_at_6')} ${s.get('cost_usd')} "
                    f"(global ${_cost['spent']:.2f})")
                json.dump({"is_partial": True, "n_done": len(results), "results": results},
                          open(partial, "w"), ensure_ascii=False)

    el = round(time.time() - t0, 1)
    s = quick_stats(results)
    providers = dict(Counter(r.get("provider") for r in results))
    n_trunc = sum(1 for r in results if r.get("finish_reason") == "length")
    n_retried = sum(1 for r in results if r.get("attempts", 1) > 1)
    final = {"experiment": "proofbench_replication", "dataset": "ProofBench/train",
             "judge_id": jid, "model": cfg["model"],
             "reasoning_config": cfg["reasoning_config"], "reasoning": cfg["reasoning"],
             "max_tokens": MAX_TOKENS, "n": len(sample), "n_done": len(results),
             "wall_clock_s": el, "total_cost_usd": round(sum(r.get("cost", 0) for r in results), 4),
             "n_truncated": n_trunc, "n_retried": n_retried, "providers": providers,
             "stats": s, "date": datetime.now(timezone.utc).isoformat(), "results": results}
    json.dump(final, open(out_path, "w"), indent=2, ensure_ascii=False)
    if partial.exists():
        partial.unlink()
    log(f"DONE {tag}: valid={s.get('n_valid')}/{len(sample)} trunc={n_trunc} retried={n_retried} "
        f"wall={el}s cost=${final['total_cost_usd']} agree={s.get('pass_agree_at_6')} "
        f"providers={providers} -> {out_path.name}")
    return jid, final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="2 instances per judge")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--judge", default=None, help="run a single judge_id")
    args = ap.parse_args()

    assert KEY, "OPENROUTER_API_KEY missing"
    sample = [json.loads(l) for l in open(DATA)]
    if args.smoke:
        # one clear pass (7) and one clear fail (0) so parsed scores are checkable
        hi = next(r for r in sample if r["expert_rating"] == 7)
        lo = next(r for r in sample if r["expert_rating"] == 0)
        sample = [hi, lo]
    elif args.limit:
        sample = sample[:args.limit]

    cfgs = [c for c in CONFIGS if args.judge in (None, c["judge_id"])]
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    log(f"ProofBench replication | n={len(sample)} | judges={[c['judge_id'] for c in cfgs]} "
        f"| expert pass base rate {sum(r['expert_rating'] >= 6 for r in sample)}/{len(sample)}")

    summary = {}
    suffix = "_smoke" if args.smoke else ""
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(cfgs)) as ex:
        for jid, final in ex.map(lambda c: run_config(c, sample, ts, suffix), cfgs):
            summary[jid] = final

    log("=" * 70)
    log(f"ALL DONE — total cost ${_cost['spent']:.4f}")
    for jid, f in summary.items():
        s = f["stats"]
        log(f"  {jid:20s} valid={s.get('n_valid')}/{f['n']} agree={s.get('pass_agree_at_6')} "
            f"cost=${f['total_cost_usd']}")
    if args.smoke:
        log("\nSMOKE DETAIL (expect high score for expert 7, low for expert 0):")
        for jid, f in summary.items():
            for r in f["results"]:
                log(f"  {jid:20s} expert={r['expert_rating']} judge={r['score']} "
                    f"provider={r.get('provider')} attempts={r.get('attempts')} "
                    f"err={r.get('error')}")


if __name__ == "__main__":
    main()
