#!/usr/bin/env python3
"""Build the all-three-pass vs human disagreement set and draw the 40-instance sample.

Reproduces the full-1000 score map and the unanimous ("all-three-pass") rule exactly as
code/extras_mathai.py constructs them.

Writes:
  disagreements_all.json   every FP/FN instance with the four scores
  sample40.json            the seed-0 sample (25 FP + 15 FN) with problem/solution/response text
"""
import csv, json, os, random
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent / "data"                      # repository data/
# IMO-GradingBench is not redistributed: obtain it yourself (Luong et al., 2025)
GB = Path(os.environ.get("GRADINGBENCH", HERE.parent.parent / "gradingbench.csv"))
csv.field_size_limit(10**7)

CHEAP_COLS = {"GPT-OSS-120B": "gpt_oss_120b_xhigh_score",
              "DeepSeek-V4-Flash": "deepseek_v4_flash_default_score",
              "Gemma-4-31B": "gemma_4_31b_it_high_score"}


def _num(x):
    return float(x) if x not in (None, "") else None


def json_scores(path):
    d = json.load(open(path)); sc = {}; hu = {}
    for r in d["results"]:
        sc[r["grading_id"]] = r["score"]
        hu[r["grading_id"]] = r.get("human_points", r.get("human"))
    return sc, hu


rows = list(csv.DictReader(open(DATA / "consensus_analysis.csv", newline="")))

full = {n: {} for n in CHEAP_COLS}
human_full = {}
for r in rows:
    g = r["grading_id"]; human_full[g] = int(float(r["human_score"]))
    for name, col in CHEAP_COLS.items():
        full[name][g] = _num(r[col])
for name, fn in [("GPT-OSS-120B", "remaining600_gpt-oss-120b.json"),
                 ("DeepSeek-V4-Flash", "remaining600_deepseek-v4-flash.json"),
                 ("Gemma-4-31B", "remaining600_gemma-4-31b-it.json")]:
    sc, hu = json_scores(DATA / fn)
    for g, s in sc.items():
        full[name][g] = s; human_full.setdefault(g, hu[g])
full_gids = list(human_full)
print(f"full benchmark instances: {len(full_gids)}")

# all-three-pass = unanimous(): requires all three members valid
d_, o_, g_ = full["DeepSeek-V4-Flash"], full["GPT-OSS-120B"], full["Gemma-4-31B"]
members = [d_, o_, g_]
consensus = {}
for gid in full_gids:
    vals = [m.get(gid) for m in members]
    consensus[gid] = None if any(v is None for v in vals) else (6.0 if all(v >= 6 for v in vals) else 0.0)

n_invalid = sum(1 for v in consensus.values() if v is None)
tp = fp = tn = fn = 0
fps, fns = [], []
for gid in full_gids:
    s = consensus[gid]
    if s is None:
        continue
    hp = human_full[gid] >= 6
    jp = s >= 6
    if jp and hp: tp += 1
    elif jp and not hp:
        fp += 1; fps.append(gid)
    elif (not jp) and (not hp): tn += 1
    else:
        fn += 1; fns.append(gid)

print(f"n_valid={tp+fp+tn+fn}  invalid(dropped)={n_invalid}")
print(f"TP={tp} FP={fp} TN={tn} FN={fn}  total disagreements={fp+fn}")

fps.sort(); fns.sort()


def rec(gid, which):
    return dict(grading_id=gid, set=which, human_score=human_full[gid],
                gpt_oss_120b_score=o_.get(gid), deepseek_v4_flash_score=d_.get(gid),
                gemma_4_31b_score=g_.get(gid),
                judges_pass=bool(consensus[gid] >= 6), human_pass=bool(human_full[gid] >= 6))


allmap = {"n_full": len(full_gids), "n_valid": tp + fp + tn + fn, "n_invalid": n_invalid,
          "tp": tp, "fp": fp, "tn": tn, "fn": fn,
          "false_positives": [rec(g, "FP") for g in fps],
          "false_negatives": [rec(g, "FN") for g in fns]}
json.dump(allmap, open(HERE / "disagreements_all.json", "w"), indent=2)

# ------------------------------------------------------------------ sample
rng = random.Random(0)
n_fp = min(25, len(fps))
n_fn = min(15, len(fns))
samp_fp = sorted(rng.sample(fps, n_fp))
samp_fn = sorted(rng.sample(fns, n_fn))
print(f"sampled {len(samp_fp)} FP + {len(samp_fn)} FN = {len(samp_fp)+len(samp_fn)}")

gb = {r["Grading ID"]: r for r in csv.DictReader(open(GB, newline=""))}
missing = [g for g in samp_fp + samp_fn if g not in gb]
if missing:
    raise SystemExit(f"missing from gradingbench.csv: {missing}")

out = []
for gid, which in [(g, "FP") for g in samp_fp] + [(g, "FN") for g in samp_fn]:
    r = rec(gid, which)
    row = gb[gid]
    r.update(problem=row["Problem"], reference_solution=row["Solution"],
             candidate=row["Response"], gb_points=int(row["Points"]),
             problem_id=row["Problem ID"], problem_source=row["Problem Source"])
    assert r["gb_points"] == r["human_score"], (gid, r["gb_points"], r["human_score"])
    out.append(r)
json.dump(out, open(HERE / "sample40.json", "w"), indent=2)
print(f"wrote {HERE/'sample40.json'}")
