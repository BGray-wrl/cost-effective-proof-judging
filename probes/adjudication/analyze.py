#!/usr/bin/env python3
"""Join the codex grades onto the sampled disagreements and emit adjudication.jsonl + summary.json."""
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent

sample = json.load(open(HERE / "sample40.json"))
raw = json.load(open(HERE / "codex_raw.json"))
allmap = json.load(open(HERE / "disagreements_all.json"))
by_id = {r["rec_id"]: r for r in raw["results"]}

lines, failures = [], []
for rec in sample:
    gid = rec["grading_id"]
    r = by_id.get(gid)
    cscore = r["codex_score"] if r else None
    if cscore is None:
        failures.append({"grading_id": gid, "set": rec["set"],
                         "attempts": (r or {}).get("attempts")})
        continue
    cpass = cscore >= 6
    judges_pass = rec["judges_pass"]
    human_pass = rec["human_pass"]
    assert judges_pass != human_pass
    lines.append({
        "grading_id": gid,
        "set": rec["set"],
        "problem_id": rec["problem_id"],
        "problem_source": rec["problem_source"],
        "human_score": rec["human_score"],
        "human_pass": human_pass,
        "gpt_oss_120b_score": rec["gpt_oss_120b_score"],
        "deepseek_v4_flash_score": rec["deepseek_v4_flash_score"],
        "gemma_4_31b_score": rec["gemma_4_31b_score"],
        "judges_pass": judges_pass,
        "codex_model": f"{raw['model']} (reasoning={raw['reasoning_effort']}, {raw['cli']})",
        "codex_score": cscore,
        "codex_pass": cpass,
        "sides_with": "judges" if cpass == judges_pass else "human",
        "codex_justification": r["codex_text"],
    })

with open(HERE / "adjudication.jsonl", "w") as f:
    for L in lines:
        f.write(json.dumps(L) + "\n")


def block(rows):
    n = len(rows)
    j = sum(1 for r in rows if r["sides_with"] == "judges")
    return {"n_graded": n, "sides_with_judges": j, "sides_with_human": n - j,
            "frac_sides_with_judges": round(j / n, 4) if n else None,
            "codex_score_hist": dict(sorted(Counter(r["codex_score"] for r in rows).items())),
            "codex_pass_rate": round(sum(r["codex_pass"] for r in rows) / n, 4) if n else None}


fps = [r for r in lines if r["set"] == "FP"]
fns = [r for r in lines if r["set"] == "FN"]

summary = {
    "probe": "blind adjudication of cheap-consensus vs human disagreements",
    "model": raw["model"],
    "reasoning_effort": raw["reasoning_effort"],
    "cli": raw["cli"],
    "invocation": raw["invocation"],
    "prompt_template": "prompt/judge_gt.md (paper's ground-truth judge prompt) + a "
                       "no-tool-use preamble",
    "started_utc": raw["started_utc"],
    "finished_utc": raw["finished_utc"],
    "population": {
        "n_benchmark": allmap["n_full"],
        "n_valid_for_rule": allmap["n_valid"],
        "confusion_all_three_pass_vs_human": {"tp": allmap["tp"], "fp": allmap["fp"],
                                              "tn": allmap["tn"], "fn": allmap["fn"]},
        "n_disagreements": allmap["fp"] + allmap["fn"],
    },
    "sampling": {"seed": 0, "method": "random.Random(0).sample over sorted gid lists",
                 "n_fp_sampled": sum(1 for r in sample if r["set"] == "FP"),
                 "n_fn_sampled": sum(1 for r in sample if r["set"] == "FN")},
    "false_positives": block(fps),
    "false_negatives": block(fns),
    "combined": block(lines),
    "failures": failures,
    "n_failures": len(failures),
}
json.dump(summary, open(HERE / "summary.json", "w"), indent=2)

print(json.dumps({k: summary[k] for k in
                  ["false_positives", "false_negatives", "combined", "n_failures"]}, indent=2))
print("\nFP human-score breakdown of codex passes:")
for r in fps:
    print(f"  {r['grading_id']} human={r['human_score']} codex={r['codex_score']} "
          f"sides_with={r['sides_with']}")
print("\nFN detail:")
for r in fns:
    print(f"  {r['grading_id']} human={r['human_score']} "
          f"cheap=({r['gpt_oss_120b_score']},{r['deepseek_v4_flash_score']},{r['gemma_4_31b_score']}) "
          f"codex={r['codex_score']} sides_with={r['sides_with']}")
