#!/usr/bin/env python3
"""Camera-ready robustness checks requested by the MATH-AI 2026 reviewers.

  C1  signed calibration bias on the prior (selection) sample alone
  C2  paired differences vs each frontier baseline, problem-cluster bootstrap
      (validation spans few problems, so instance resampling is optimistic)
  C3  same paired comparison using each cheap system's 4-run mean
      (orig + rep1-3) instead of the single original run
  C4  full benchmark: all-three-pass vs DeepSeek-V4-Flash and vs majority,
      paired, instance and problem-cluster bootstrap
  C5  Gemini 3.1 Pro at default reasoning as a cheaper frontier reference

Reuses the loaders/metrics in extras_mathai.py. Standard library only.
"""
import csv, io, json, random, runpy, contextlib, statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()):
    X = runpy.run_path(str(HERE / "extras_mathai.py"))
DATA, OUT, SEED, BOOT, DELTA = X["DATA"], X["OUT"], X["SEED"], X["BOOT"], X["DELTA"]
rows, val, human_val, val_sc = X["rows"], X["val"], X["human_val"], X["val_sc"]
majority, unanimous = X["majority"], X["unanimous"]
full, human_full = X["full"], X["human_full"]

# problem id for every grading id
prob = {r["grading_id"]: r["problem_id"] for r in rows}
for fn in DATA.glob("remaining600_*.json"):
    for r in json.load(open(fn))["results"]:
        prob[r["grading_id"]] = r["problem_id"]
assert len(prob) == 1000, len(prob)

def paired_boot(a, b, gids, cluster, B=BOOT, seed=SEED):
    """a, b: dict gid -> correctness in [0,1]. Returns diff, 95% and 90% CIs."""
    gids = [g for g in gids if g in a and g in b]
    diff = sum(a[g] - b[g] for g in gids) / len(gids)
    if cluster:
        groups = defaultdict(list)
        for g in gids: groups[prob[g]].append(g)
        units = list(groups.values())
    else:
        units = [[g] for g in gids]
    random.seed(seed); ds = []
    for _ in range(B):
        s = n = 0
        for _k in range(len(units)):
            u = units[random.randrange(len(units))]
            s += sum(a[g] - b[g] for g in u); n += len(u)
        ds.append(s / n)
    ds.sort()
    q = lambda p: ds[int(p * B)]
    return diff, (q(.025), q(.975)), (q(.05), q(.95)), len(gids)

def correct(scores, human):
    return {g: int((s >= 6) == (human[g] >= 6)) for g, s in scores.items() if s is not None}

def line(label, res):
    d, c95, c90, n = res
    ni = c90[0] > -DELTA
    return (f"{label:44s} n={n:4d} diff={d:+.3f} 95%[{c95[0]:+.3f},{c95[1]:+.3f}] "
            f"90%[{c90[0]:+.3f},{c90[1]:+.3f}] non-inf@{DELTA}={'Y' if ni else 'n'}")

out = []
def emit(s=""):
    print(s); out.append(s)

# ------------------------------------------------------------------ C1
emit("===== C1  Signed bias (judge - human), prior sample only (trio selection data) =====")
prior = [r for r in rows if r["sample"] == "prior"]
for name, col in X["CHEAP_COLS"].items():
    e = [float(r[col]) - float(r["human_score"]) for r in prior if r[col] not in ("", None)]
    emit(f"{name:20s} n={len(e)} mean signed error={st.mean(e):+.3f}")

# ------------------------------------------------------------------ C2
val_gids = list(human_val)
emit(f"\n===== C2  Paired vs frontier, validation original run; problems in validation: "
     f"{len({prob[g] for g in val_gids})} =====")
trio_val = majority([val_sc[n] for n in X["CHEAP_COLS"]], val_gids)
systems = {**{n: val_sc[n] for n in X["CHEAP_COLS"]}, "Cheap consensus (trio)": trio_val}
for ref_name in ["Claude Opus 4.7", "Gemini 3.1 Pro"]:
    ref = correct(val_sc[ref_name], human_val)
    emit(f"-- reference {ref_name}")
    for name, sc in systems.items():
        a = correct(sc, human_val)
        emit(line(f"{name} [instance]", paired_boot(a, ref, val_gids, False)))
        emit(line(f"{name} [problem-cluster]", paired_boot(a, ref, val_gids, True)))

# ------------------------------------------------------------------ C3
emit("\n===== C3  Paired vs frontier using 4-run mean correctness (orig+rep1-3) =====")
MS = DATA / "multi_seed"
rep_files = {"GPT-OSS-120B": "judge_gpt-oss-120b_xhigh_rep{}_20260526_021655.json",
             "DeepSeek-V4-Flash": "judge_deepseek-v4-flash_default_rep{}_20260526_021655.json",
             "Gemma-4-31B": "judge_gemma-4-31b-it_high_rep{}_20260526_021655.json"}
runs = {n: [val_sc[n]] for n in rep_files}
for n, pat in rep_files.items():
    for k in (1, 2, 3):
        runs[n].append({r["grading_id"]: r["score"] for r in json.load(open(MS / pat.format(k)))["results"]})
trio_runs = [majority([runs[n][k] for n in rep_files], val_gids) for k in range(4)]
runs["Cheap consensus (trio)"] = trio_runs
runs["All-three-pass"] = [unanimous([runs[n][k] for n in rep_files], val_gids) for k in range(4)]

def mean_correct(run_list):
    out = {}
    for g in val_gids:
        c = [int((r[g] >= 6) == (human_val[g] >= 6)) for r in run_list if r.get(g) is not None]
        if c: out[g] = sum(c) / len(c)
    return out

for ref_name in ["Claude Opus 4.7", "Gemini 3.1 Pro"]:
    ref = correct(val_sc[ref_name], human_val)
    emit(f"-- reference {ref_name}")
    for name, rl in runs.items():
        a = mean_correct(rl)
        emit(line(f"{name} 4-run mean [instance]", paired_boot(a, ref, val_gids, False)))
        emit(line(f"{name} 4-run mean [problem-cluster]", paired_boot(a, ref, val_gids, True)))

# ------------------------------------------------------------------ C4
emit("\n===== C4  Full benchmark (n=1000), paired =====")
fg = list(human_full)
g_, o_, d_ = full["Gemma-4-31B"], full["GPT-OSS-120B"], full["DeepSeek-V4-Flash"]
a3 = correct(unanimous([d_, o_, g_], fg), human_full)
mj = correct(majority([g_, o_, d_], fg), human_full)
for lbl, b in [("All-three-pass - DeepSeek", correct(d_, human_full)),
               ("All-three-pass - GPT-OSS", correct(o_, human_full)),
               ("All-three-pass - Gemma", correct(g_, human_full)),
               ("All-three-pass - Majority", mj)]:
    emit(line(f"{lbl} [instance]", paired_boot(a3, b, fg, False)))
    emit(line(f"{lbl} [problem-cluster]", paired_boot(a3, b, fg, True)))
emit(line("Majority - DeepSeek [problem-cluster]", paired_boot(mj, correct(d_, human_full), fg, True)))

# ------------------------------------------------------------------ C5
emit("\n===== C5  Gemini 3.1 Pro at default reasoning (validation, Table 1 row) =====")
gd = X["col_scores"](val, "gemini_3_1_pro_score")
m = X["confusion"](gd, human_val); lo, hi = X["boot_ci"](gd, human_val, B=2000)
emit(f"agree={m['agree']:.3f} [{lo:.3f},{hi:.3f}] kappa={m['kappa']:.3f} F1={m['f1']:.3f} "
     f"rho={X['rho_of'](gd, human_val):.3f} cost=$7.07/200")
ref = correct(gd, human_val)
for name, sc in systems.items():
    emit(line(f"{name} vs Gemini-default [instance]", paired_boot(correct(sc, human_val), ref, val_gids, False)))
    emit(line(f"{name} vs Gemini-default [problem-cluster]", paired_boot(correct(sc, human_val), ref, val_gids, True)))
for name, rl in runs.items():
    emit(line(f"{name} 4-run vs Gemini-default [problem-cluster]", paired_boot(mean_correct(rl), ref, val_gids, True)))

(OUT / "camera_ready_checks.txt").write_text("\n".join(out) + "\n")
