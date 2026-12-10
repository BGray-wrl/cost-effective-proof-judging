#!/usr/bin/env python3
"""Extended metrics for the MATH-AI @ NeurIPS 2026 version of the paper.

Adds, on top of compute_metrics.py (which reproduces the ICML-era tables):
  M1  validation table with Cohen's kappa + a fail-everything baseline row,
      and a consensus Spearman rho via the median member score
  M2  full-benchmark table with kappa, baseline row, and consensus rho
      (min member score for unanimous rules, median for majority)
  M3  paired bootstrap differences vs Claude Opus 4.7 on validation, with
      90%/95% CIs and a non-inferiority / TOST reading at margin delta=0.05
  M4  the pre-registered held-out remaining-600 consensus table

Only the Python standard library is required. Bootstrap CIs use a fixed seed;
point estimates are exact.

    python extras_mathai.py
"""
import csv, json, math, random, statistics as st
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
OUT = Path(__file__).resolve().parent.parent / "results" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
csv.field_size_limit(10**7)

DELTA = 0.05          # non-inferiority / equivalence margin (pass-agreement points)
BOOT = 10_000         # paired bootstrap resamples
SEED = 0

COST = {"GPT-OSS-120B": 0.32, "DeepSeek-V4-Flash": 0.70, "Gemma-4-31B": 0.71,
        "Cheap consensus (trio)": 1.73, "Claude Opus 4.7": 32.45,
        "Gemini 3.1 Pro": 28.61}

CHEAP_COLS = {"GPT-OSS-120B": "gpt_oss_120b_xhigh_score",
              "DeepSeek-V4-Flash": "deepseek_v4_flash_default_score",
              "Gemma-4-31B": "gemma_4_31b_it_high_score"}

# ---------------------------------------------------------------- loaders
def _num(x):
    return float(x) if x not in (None, "") else None

def json_scores(path):
    d = json.load(open(path)); sc = {}; hu = {}
    for r in d["results"]:
        sc[r["grading_id"]] = r["score"]
        hu[r["grading_id"]] = r.get("human_points", r.get("human"))
    return sc, hu

rows = list(csv.DictReader(open(DATA / "consensus_analysis.csv", newline="")))
val = [r for r in rows if r["sample"] == "validation"]
human_val = {r["grading_id"]: int(float(r["human_score"])) for r in val}

def col_scores(rowset, col):
    return {r["grading_id"]: _num(r[col]) for r in rowset}

val_sc = {name: col_scores(val, col) for name, col in CHEAP_COLS.items()}
val_sc["Claude Opus 4.7"] = col_scores(val, "claude_opus_4_7_score")
val_sc["Gemini 3.1 Pro"], _ = json_scores(DATA / "gemini_high_validation.json")

# full benchmark (400 from the csv + remaining 600 from the run JSONs)
full = {n: {} for n in CHEAP_COLS}
human_full = {}
for r in rows:
    g = r["grading_id"]; human_full[g] = int(float(r["human_score"]))
    for name, col in CHEAP_COLS.items():
        full[name][g] = _num(r[col])
rem_gids = set()
for name, fn in [("GPT-OSS-120B", "remaining600_gpt-oss-120b.json"),
                 ("DeepSeek-V4-Flash", "remaining600_deepseek-v4-flash.json"),
                 ("Gemma-4-31B", "remaining600_gemma-4-31b-it.json")]:
    sc, hu = json_scores(DATA / fn)
    for g, s in sc.items():
        full[name][g] = s; human_full.setdefault(g, hu[g]); rem_gids.add(g)
full_gids = list(human_full)
rem_gids = sorted(rem_gids)

# ---------------------------------------------------------------- metrics
def avg_rank(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i]); ranks = [0.0] * len(vals); i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0 + 1
        i = j + 1
    return ranks

def pearson(xs, ys):
    if len(xs) < 2: return float("nan")
    mx, my = st.mean(xs), st.mean(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = math.sqrt(sum((a - mx) ** 2 for a in xs)); dy = math.sqrt(sum((b - my) ** 2 for b in ys))
    return num / (dx * dy) if dx and dy else float("nan")

def spearman(js, hs):
    return pearson(avg_rank(js), avg_rank(hs))

def confusion(scores, human, gids=None):
    gids = gids if gids is not None else scores.keys()
    tp = fp = tn = fn = 0
    for g in gids:
        s = scores.get(g)
        if s is None: continue
        hp = human[g] >= 6; jp = s >= 6
        tp += jp and hp; fp += jp and not hp; tn += (not jp) and (not hp); fn += (not jp) and hp
    n = tp + fp + tn + fn
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec else float("nan")
    po = (tp + tn) / n if n else float("nan")
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / n**2 if n else float("nan")
    kappa = (po - pe) / (1 - pe) if n and pe < 1 else float("nan")
    return dict(n=n, agree=po, prec=prec, rec=rec, f1=f1, kappa=kappa,
                tp=tp, fp=fp, tn=tn, fn=fn)

def boot_ci(scores, human, gids=None, B=2000, seed=SEED):
    gids = list(gids) if gids is not None else list(scores)
    valid = [g for g in gids if scores.get(g) is not None]
    n = len(valid); random.seed(seed); ags = []
    for _ in range(B):
        idx = [valid[random.randrange(n)] for _ in range(n)]
        c = sum(1 for g in idx if (scores[g] >= 6) == (human[g] >= 6))
        ags.append(c / n)
    ags.sort()
    return ags[int(.025 * B)], ags[int(.975 * B)]

def majority(members, gids):
    out = {}
    for g in gids:
        vals = [m[g] for m in members if m.get(g) is not None]
        out[g] = (6.0 if sum(v >= 6 for v in vals) * 2 > len(vals) else 0.0) if vals else None
    return out

def unanimous(members, gids):
    out = {}
    for g in gids:
        vals = [m[g] for m in members if m.get(g) is not None]
        if len(vals) < len(members): out[g] = None
        else: out[g] = 6.0 if all(v >= 6 for v in vals) else 0.0
    return out

def member_stat(members, gids, stat):
    """Ordinal consensus score: stat over member scores (min for unanimous
    rules, median for majority) on instances where all members are valid."""
    out = {}
    for g in gids:
        vals = [m.get(g) for m in members]
        out[g] = stat(vals) if all(v is not None for v in vals) else None
    return out

def rho_of(scores, human):
    pairs = [(s, human[g]) for g, s in scores.items() if s is not None]
    return spearman([p[0] for p in pairs], [p[1] for p in pairs])

def fmt(x, d=3):
    return "—" if x is None or (isinstance(x, float) and x != x) else f"{x:.{d}f}"

# =============================================================== M1
print("\n===== M1  Validation (n=200): kappa + fail-everything baseline =====")
trio_members = [val_sc["Gemma-4-31B"], val_sc["GPT-OSS-120B"], val_sc["DeepSeek-V4-Flash"]]
trio_val = majority(trio_members, list(human_val))
trio_val_median = member_stat(trio_members, list(human_val), st.median)
fail_all_val = {g: 0.0 for g in human_val}

m1 = [("GPT-OSS-120B", "xhigh", val_sc["GPT-OSS-120B"], None),
      ("DeepSeek-V4-Flash", "default", val_sc["DeepSeek-V4-Flash"], None),
      ("Cheap consensus (trio)", "—", trio_val, trio_val_median),
      ("Claude Opus 4.7", "adaptive", val_sc["Claude Opus 4.7"], None),
      ("Gemini 3.1 Pro", "high", val_sc["Gemini 3.1 Pro"], None),
      ("Gemma-4-31B", "high", val_sc["Gemma-4-31B"], None),
      ("Fail-everything baseline", "—", fail_all_val, None)]
rows_out = [["judge", "reasoning", "n", "pass_agree", "ci_lo", "ci_hi", "kappa", "f1",
             "spearman_rho", "cost_per_200"]]
for name, reason, sc, ordinal in m1:
    m = confusion(sc, human_val); lo, hi = boot_ci(sc, human_val, B=2000)
    rho = rho_of(ordinal, human_val) if ordinal is not None else \
          (float("nan") if name == "Fail-everything baseline" else rho_of(sc, human_val))
    cost = COST.get(name, 0.0)
    print(f"{name:26s} {reason:8s} agree={m['agree']:.3f} [{lo:.3f},{hi:.3f}] "
          f"kappa={fmt(m['kappa'])} F1={fmt(m['f1'])} rho={fmt(rho)} ${cost:.2f}")
    rows_out.append([name, reason, m["n"], f"{m['agree']:.3f}", f"{lo:.3f}", f"{hi:.3f}",
                     fmt(m["kappa"]), fmt(m["f1"]), fmt(rho), f"{cost:.2f}"])
csv.writer(open(OUT / "mathai_table1_validation.csv", "w", newline="")).writerows(rows_out)

# =============================================================== M2
print("\n===== M2  Full benchmark (n=1000): kappa + baseline + consensus rho =====")
g_, o_, d_ = full["Gemma-4-31B"], full["GPT-OSS-120B"], full["DeepSeek-V4-Flash"]
fail_all_full = {g: 0.0 for g in human_full}
m2 = [("DeepSeek-V4-Flash", d_, None),
      ("GPT-OSS-120B", o_, None),
      ("Gemma-4-31B", g_, None),
      ("DeepSeek + GPT-OSS", unanimous([d_, o_], full_gids), member_stat([d_, o_], full_gids, min)),
      ("DeepSeek + Gemma", unanimous([d_, g_], full_gids), member_stat([d_, g_], full_gids, min)),
      ("GPT-OSS + Gemma", unanimous([o_, g_], full_gids), member_stat([o_, g_], full_gids, min)),
      ("Majority vote (trio)", majority([g_, o_, d_], full_gids), member_stat([g_, o_, d_], full_gids, st.median)),
      ("All-three-pass", unanimous([d_, o_, g_], full_gids), member_stat([d_, o_, g_], full_gids, min)),
      ("Fail-everything baseline", fail_all_full, None)]
rows_out = [["system", "n", "pass_agree", "ci_lo", "ci_hi", "kappa", "precision", "recall",
             "f1", "spearman_rho"]]
for name, sc, ordinal in m2:
    m = confusion(sc, human_full); lo, hi = boot_ci(sc, human_full, B=2000)
    rho = rho_of(ordinal, human_full) if ordinal is not None else \
          (float("nan") if name == "Fail-everything baseline" else rho_of(sc, human_full))
    print(f"{name:26s} n={m['n']:4d} agree={m['agree']:.3f} [{lo:.3f},{hi:.3f}] "
          f"kappa={fmt(m['kappa'])} prec={fmt(m['prec'])} rec={fmt(m['rec'])} "
          f"F1={fmt(m['f1'])} rho={fmt(rho)}")
    rows_out.append([name, m["n"], f"{m['agree']:.3f}", f"{lo:.3f}", f"{hi:.3f}", fmt(m["kappa"]),
                     fmt(m["prec"]), fmt(m["rec"]), fmt(m["f1"]), fmt(rho)])
csv.writer(open(OUT / "mathai_table2_full1000.csv", "w", newline="")).writerows(rows_out)

# =============================================================== M3
print("\n===== M3  Paired differences vs each frontier baseline (validation) =====")
print(f"(paired bootstrap, B={BOOT}; margin delta={DELTA}; non-inferior if the "
      f"90% CI lower bound > -delta; TOST-equivalent if the 90% CI is inside +/-delta)")
rows_out = [["reference", "system", "n_shared", "diff", "ci95_lo", "ci95_hi",
             "ci90_lo", "ci90_hi", "non_inferior_at_005", "tost_equivalent_at_005"]]
for ref_name in ["Claude Opus 4.7", "Gemini 3.1 Pro"]:
    ref = val_sc[ref_name]
    print(f"\n-- reference: {ref_name} --")
    for name in ["GPT-OSS-120B", "DeepSeek-V4-Flash", "Gemma-4-31B",
                 "Cheap consensus (trio)", "Claude Opus 4.7", "Gemini 3.1 Pro"]:
        if name == ref_name:
            continue
        sc = trio_val if name == "Cheap consensus (trio)" else val_sc[name]
        shared = [g for g in human_val if sc.get(g) is not None and ref.get(g) is not None]
        n = len(shared)
        a = [int((sc[g] >= 6) == (human_val[g] >= 6)) for g in shared]
        b = [int((ref[g] >= 6) == (human_val[g] >= 6)) for g in shared]
        diff = (sum(a) - sum(b)) / n
        random.seed(SEED); ds = []
        for _ in range(BOOT):
            s = 0
            for _k in range(n):
                i = random.randrange(n); s += a[i] - b[i]
            ds.append(s / n)
        ds.sort()
        lo95, hi95 = ds[int(.025 * BOOT)], ds[int(.975 * BOOT)]
        lo90, hi90 = ds[int(.05 * BOOT)], ds[int(.95 * BOOT)]
        noninf = lo90 > -DELTA
        tost = lo90 > -DELTA and hi90 < DELTA
        print(f"{name:26s} n={n:3d} diff={diff:+.3f} 95%[{lo95:+.3f},{hi95:+.3f}] "
              f"90%[{lo90:+.3f},{hi90:+.3f}] non-inf={'Y' if noninf else 'n'} "
              f"TOST-equiv={'Y' if tost else 'n'}")
        rows_out.append([ref_name, name, n, f"{diff:+.3f}", f"{lo95:+.3f}", f"{hi95:+.3f}",
                         f"{lo90:+.3f}", f"{hi90:+.3f}", noninf, tost])
csv.writer(open(OUT / "mathai_paired_vs_frontier.csv", "w", newline="")).writerows(rows_out)

# =============================================================== M4
print("\n===== M4  Pre-registered held-out remaining 600 =====")
base = sum(1 for g in rem_gids if human_full[g] >= 6)
print(f"(n=600 instances untouched during rule exploration; human pass base rate {base}/600)")
m4 = [("DeepSeek-V4-Flash", d_, None),
      ("GPT-OSS-120B", o_, None),
      ("Gemma-4-31B", g_, None),
      ("DeepSeek + GPT-OSS", unanimous([d_, o_], rem_gids), member_stat([d_, o_], rem_gids, min)),
      ("DeepSeek + Gemma", unanimous([d_, g_], rem_gids), member_stat([d_, g_], rem_gids, min)),
      ("GPT-OSS + Gemma", unanimous([o_, g_], rem_gids), member_stat([o_, g_], rem_gids, min)),
      ("Majority vote (trio)", majority([g_, o_, d_], rem_gids), member_stat([g_, o_, d_], rem_gids, st.median)),
      ("All-three-pass", unanimous([d_, o_, g_], rem_gids), member_stat([d_, o_, g_], rem_gids, min)),
      ("Fail-everything baseline", {g: 0.0 for g in rem_gids}, None)]
rows_out = [["system", "n", "pass_agree", "kappa", "precision", "recall", "f1"]]
for name, sc, _ord in m4:
    m = confusion(sc, human_full, rem_gids)
    print(f"{name:26s} n={m['n']:3d} agree={m['agree']:.3f} kappa={fmt(m['kappa'])} "
          f"prec={fmt(m['prec'])} rec={fmt(m['rec'])} F1={fmt(m['f1'])}")
    rows_out.append([name, m["n"], f"{m['agree']:.3f}", fmt(m["kappa"]), fmt(m["prec"]),
                     fmt(m["rec"]), fmt(m["f1"])])
csv.writer(open(OUT / "mathai_preregistered_600.csv", "w", newline="")).writerows(rows_out)

print(f"\nWrote 4 CSVs to {OUT}")
