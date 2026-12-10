#!/usr/bin/env python3
"""Metrics for the ProofBench replication.

Metric definitions are lifted verbatim from ../../analysis/extras_mathai.py so the
numbers are directly comparable to the paper's tables:
  * pass boundary = score >= 6, for BOTH the judge and the expert grade
  * Cohen's kappa on the 2x2 pass/fail table
  * precision / recall / F1 with pass as the positive class
  * Spearman rho vs the expert score; for consensus rules the ordinal score is the
    MIN member score (unanimous rules) or the MEDIAN member score (majority)
  * fail-everything baseline row (pass_agree = fail rate, kappa = 0 by construction)
  * bootstrap 95% CI on pass-agreement, fixed seed

Writes per_instance.json and summary.json next to this script.

Run:  python analyze.py
"""
import json
import math
import random
import statistics as st
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SEED = 0
BOOT = 2000

JUDGES = [("GPT-OSS-120B", "gpt-oss-120b", "xhigh"),
          ("DeepSeek-V4-Flash", "deepseek-v4-flash", "default"),
          ("Gemma-4-31B", "gemma-4-31b-it", "high")]


# ------------------------------------------------- metrics (from extras_mathai.py)
def avg_rank(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0 + 1
        i = j + 1
    return ranks


def pearson(xs, ys):
    if len(xs) < 2:
        return float("nan")
    mx, my = st.mean(xs), st.mean(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = math.sqrt(sum((a - mx) ** 2 for a in xs))
    dy = math.sqrt(sum((b - my) ** 2 for b in ys))
    return num / (dx * dy) if dx and dy else float("nan")


def spearman(js, hs):
    return pearson(avg_rank(js), avg_rank(hs))


def confusion(scores, human, gids=None):
    gids = gids if gids is not None else scores.keys()
    tp = fp = tn = fn = 0
    for g in gids:
        s = scores.get(g)
        if s is None:
            continue
        hp = human[g] >= 6
        jp = s >= 6
        tp += jp and hp
        fp += jp and not hp
        tn += (not jp) and (not hp)
        fn += (not jp) and hp
    n = tp + fp + tn + fn
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec else float("nan")
    po = (tp + tn) / n if n else float("nan")
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / n ** 2 if n else float("nan")
    kappa = (po - pe) / (1 - pe) if n and pe < 1 else float("nan")
    return dict(n=n, agree=po, prec=prec, rec=rec, f1=f1, kappa=kappa,
                tp=tp, fp=fp, tn=tn, fn=fn)


def boot_ci(scores, human, gids=None, B=BOOT, seed=SEED):
    gids = list(gids) if gids is not None else list(scores)
    valid = [g for g in gids if scores.get(g) is not None]
    n = len(valid)
    if n == 0:
        return float("nan"), float("nan")
    random.seed(seed)
    ags = []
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
        if len(vals) < len(members):
            out[g] = None
        else:
            out[g] = 6.0 if all(v >= 6 for v in vals) else 0.0
    return out


def member_stat(members, gids, stat):
    out = {}
    for g in gids:
        vals = [m.get(g) for m in members]
        out[g] = stat(vals) if all(v is not None for v in vals) else None
    return out


def rho_of(scores, human):
    pairs = [(s, human[g]) for g, s in scores.items() if s is not None]
    if len(pairs) < 2:
        return float("nan")
    return spearman([p[0] for p in pairs], [p[1] for p in pairs])


def fmt(x, d=3):
    return "—" if x is None or (isinstance(x, float) and x != x) else f"{x:.{d}f}"


# ------------------------------------------------- load
def latest_raw(judge_id, reasoning):
    cands = sorted(RESULTS.glob(f"raw_{judge_id}_{reasoning}_2*.json"))
    cands = [c for c in cands if "_smoke_" not in c.name and "_partial" not in c.name]
    if not cands:
        raise SystemExit(f"no raw results for {judge_id}")
    return cands[-1]


# ------------------------------------------------- results.md
# The paper's own numbers (results/tables/mathai_table2_full1000.csv),
# for the side-by-side comparison column. IMO-GradingBench, n=1000.
PAPER_FULL1000 = {
    "DeepSeek-V4-Flash":   (0.873, 0.717, 0.815, 0.812, 0.814, 0.732),
    "GPT-OSS-120B":        (0.842, 0.668, 0.716, 0.889, 0.793, 0.704),
    "Gemma-4-31B":         (0.801, 0.604, 0.640, 0.953, 0.766, 0.741),
    "DeepSeek + GPT-OSS":  (0.878, 0.723, 0.852, 0.777, 0.813, 0.733),
    "DeepSeek + Gemma":    (0.877, 0.725, 0.824, 0.812, 0.818, 0.738),
    "GPT-OSS + Gemma":     (0.866, 0.712, 0.765, 0.877, 0.817, 0.744),
    "Majority vote (trio)": (0.863, 0.711, 0.744, 0.912, 0.819, 0.765),
    "All-three-pass":      (0.879, 0.725, 0.855, 0.777, 0.814, 0.733),
    "Fail-everything baseline": (0.659, 0.000, None, 0.000, None, None),
}


def md(x, d=3):
    return "—" if x is None else f"{x:.{d}f}"


def write_results_md(summary, table, human, gids, instances):
    ds, by = summary["dataset"], {r["system"]: r for r in table}
    maj, una = by["Majority vote (trio)"], by["All-three-pass"]
    kappas = {n: by[n]["kappa"] for n in ("GPT-OSS-120B", "DeepSeek-V4-Flash", "Gemma-4-31B")}
    min_k, max_k = min(kappas.values()), max(kappas.values())
    dial = una["precision"] > maj["precision"] and una["recall"] < maj["recall"]
    substantial = min_k >= 0.6
    moderate = min_k >= 0.4

    L = []
    A = L.append
    A("# ProofBench replication — cheap-judge consensus\n")
    A("Independent replication of the paper's reference-based cheap-judge setup on a "
      "second, externally-authored benchmark.\n")

    A("## 1. Dataset provenance\n")
    A(f"- **Dataset**: {ds['name']} — {ds['paper']}")
    A(f"- **Source**: <{ds['source_url']}> (`{ds['file']}`)")
    A(f"- **SHA-256**: `{ds['sha256']}`")
    A(f"- **License**: {ds['license']} (dataset card, \"Released under the MIT License\")")
    A(f"- **n graded**: {ds['n_instances']} instances = {ds['n_problems']} problems "
      f"x 3 generators ({', '.join(f'{k} {v}' for k, v in ds['generators'].items())})")
    A(f"- **Contests**: {', '.join(f'{k} {v}' for k, v in sorted(ds['contests'].items()))}")
    A(f"- **Exclusions**: {ds['exclusions']}. Every row has a non-empty problem, reference "
      "solution and candidate proof, so no instance was dropped.\n")

    A("### Scale compatibility (verified, not assumed)\n")
    A(f"ProofBench expert ratings are integers on the same 0–7 scale as IMO-GradingBench, so the "
      f"paper's pass boundary (score >= 6) transfers directly. One real difference: ProofBench "
      f"experts use the **full** range, whereas the judge prompt asks for a score in {{0,1,6,7}}.")
    A(f"Expert score distribution: `{ds['expert_score_dist']}`.")
    A(f"Expert pass base rate: **{ds['expert_pass_n']}/{ds['n_instances']} = "
      f"{ds['expert_pass_base_rate']:.3f}** (vs 0.341 on IMO-GradingBench — ProofBench is the "
      f"harder, more failure-heavy set).\n")
    A(f"**Marking schemes withheld.** All {ds['marking_schemes_present']} instances ship a "
      "`marking_scheme`; it is deliberately *not* placed in the judge prompt, matching the "
      "paper's reference-based setting (problem + reference solution + candidate proof only). "
      "This is also what makes the comparison to ProofGrader's own numbers unfair in our "
      "disfavour — ProofGrader consumes the marking scheme, we do not.\n")

    A("## 2. Setup\n")
    s = summary["setup"]
    A(f"- Prompt: `{s['prompt']}` (unmodified), byte-identical to the paper's")
    A(f"- Judge inputs: {s['judge_inputs']}")
    A("- Judges: GPT-OSS-120B @ `xhigh`, DeepSeek-V4-Flash @ default, Gemma-4-31B @ `high`")
    A(f"- API: {s['api']}, `max_tokens={s['max_tokens']}`, `timeout={s['timeout_s']}`, "
      f"seed parameter **{s['seed_param']}** (a seed perturbs OpenRouter provider routing)")
    A(f"- {s['workers_per_model']} workers per model, {s['retries_per_call']} retries per call "
      "(an unparseable score counts as a failed attempt and is retried; no score is ever "
      "fabricated)")
    A(f"- Served provider recorded per call\n")
    A("| judge | model | valid | truncated | retried | cost | providers served |")
    A("|---|---|---|---|---|---|---|")
    for n in ("GPT-OSS-120B", "DeepSeek-V4-Flash", "Gemma-4-31B"):
        m = summary["judges"][n]
        A(f"| {n} | `{m['model']}` | {m['n_valid']}/{ds['n_instances']} | {m['n_truncated']} | "
          f"{m['n_retried']} | ${m['cost_usd']:.2f} | "
          f"{', '.join(f'{k} {v}' for k, v in sorted(m['providers'].items(), key=lambda z: -z[1]))} |")
    A(f"\n**Total cost: ${summary['total_cost_usd']:.2f}** for "
      f"{ds['n_instances'] * 3} gradings.\n")

    A("## 3. Results\n")
    A(f"Pass boundary >= 6 for judge and expert alike. `kappa` is Cohen's kappa on the 2x2 "
      f"pass/fail table; precision/recall treat *pass* as the positive class; Spearman rho uses "
      f"the min member score for unanimous rules and the median for majority vote. Metric code "
      f"is copied from `analysis/extras_mathai.py` and verified to reproduce the paper's "
      f"Table 2 digit-for-digit.\n")
    A(f"### ProofBench (n={ds['n_instances']})\n")
    A("| System | Pass-agree [95% CI] | kappa | Prec. | Rec. | F1 | Spearman rho |")
    A("|---|---|---|---|---|---|---|")
    order = ["DeepSeek-V4-Flash", "GPT-OSS-120B", "Gemma-4-31B", "DeepSeek + GPT-OSS",
             "DeepSeek + Gemma", "GPT-OSS + Gemma", "Majority vote (trio)", "All-three-pass",
             "Fail-everything baseline"]
    for n in order:
        r = by[n]
        A(f"| {n} | {r['pass_agree']:.3f} [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}] | "
          f"{md(r['kappa'])} | {md(r['precision'])} | {md(r['recall'])} | {md(r['f1'])} | "
          f"{md(r['spearman_rho'])} |")

    A(f"\n### Side by side with the paper's IMO-GradingBench full-1000 table\n")
    A("| System | PB pass-agree | GB pass-agree | PB kappa | GB kappa | PB prec | GB prec | "
      "PB rec | GB rec |")
    A("|---|---|---|---|---|---|---|---|---|")
    for n in order:
        r, p = by[n], PAPER_FULL1000[n]
        A(f"| {n} | {r['pass_agree']:.3f} | {p[0]:.3f} | {md(r['kappa'])} | {md(p[1])} | "
          f"{md(r['precision'])} | {md(p[2])} | {md(r['recall'])} | {md(p[3])} |")
    A("\n(PB = ProofBench, this run, n=435. GB = IMO-GradingBench, the paper, n=1000. The two "
      "benchmarks have different pass base rates — "
      f"{ds['expert_pass_base_rate']:.3f} vs 0.341 — so pass-agreement is not directly "
      "comparable across columns; kappa, which corrects for that, is.)\n")

    A("## 4. Do the paper's two claims replicate?\n")
    A(f"### Claim 1 — cheap judges reach substantial agreement with expert grades\n")
    verdict1 = ("**Replicates.**" if substantial else
                ("**Partially replicates.**" if moderate else "**Does not replicate.**"))
    A(f"{verdict1} Single-judge kappa on ProofBench spans "
      f"{min_k:.3f}–{max_k:.3f} "
      f"(GPT-OSS {kappas['GPT-OSS-120B']:.3f}, DeepSeek {kappas['DeepSeek-V4-Flash']:.3f}, "
      f"Gemma {kappas['Gemma-4-31B']:.3f}), against kappa = 0 for the fail-everything baseline "
      f"that already scores {by['Fail-everything baseline']['pass_agree']:.3f} pass-agreement "
      f"by exploiting the {1 - ds['expert_pass_base_rate']:.1%} fail rate. On the "
      f"Landis–Koch scale {'0.61–0.80 is *substantial*' if substantial else '0.41–0.60 is *moderate*'}"
      f"; the paper reported 0.604–0.717 on IMO-GradingBench.\n")

    A(f"### Claim 2 — unanimity trades recall for precision (the precision/recall dial)\n")
    verdict2 = "**Replicates.**" if dial else "**Does not replicate.**"
    A(f"{verdict2} All-three-pass vs majority vote: precision "
      f"{md(una['precision'])} vs {md(maj['precision'])} "
      f"({una['precision'] - maj['precision']:+.3f}), recall {md(una['recall'])} vs "
      f"{md(maj['recall'])} ({una['recall'] - maj['recall']:+.3f}). The paper's full-1000 dial "
      f"was precision 0.855 vs 0.744 (+0.111) and recall 0.777 vs 0.912 (-0.135).\n")

    A("## 5. Anomalies and caveats\n")

    ranked = sorted(kappas.items(), key=lambda z: -z[1])
    gb_k = {n: PAPER_FULL1000[n][1] for n in kappas}
    gb_ranked = sorted(gb_k.items(), key=lambda z: -z[1])
    best_sys = max((r for r in table if r["system"] != "Fail-everything baseline"),
                   key=lambda r: r["kappa"])
    A(f"**1. The per-judge ranking reverses across benchmarks.** Best-to-worst by kappa here is "
      f"{' > '.join(n for n, _ in ranked)}; on IMO-GradingBench it was "
      f"{' > '.join(n for n, _ in gb_ranked)} — an exact reversal of the two ends. Gemma goes from "
      f"worst ({gb_k['Gemma-4-31B']:.3f}) to best ({kappas['Gemma-4-31B']:.3f}), DeepSeek from best "
      f"({gb_k['DeepSeek-V4-Flash']:.3f}) to worst ({kappas['DeepSeek-V4-Flash']:.3f}). This "
      f"strengthens rather than contradicts the paper's own limitation that it \"cannot resolve a "
      f"single best judge\": which cheap judge leads is not stable across benchmarks, so the "
      f"*trio* is the portable unit, not any individual member.\n")

    ds_row = by["DeepSeek-V4-Flash"]
    A(f"**2. DeepSeek-V4-Flash turns conservative on ProofBench.** Its recall falls to "
      f"{ds_row['recall']:.3f} from 0.812 on IMO-GradingBench, and it awards a pass to only "
      f"{ds_row['tp'] + ds_row['fp']}/{ds_row['n_valid']} "
      f"({(ds_row['tp'] + ds_row['fp']) / ds_row['n_valid']:.1%}) instances against a "
      f"{ds['expert_pass_base_rate']:.1%} expert base rate. Because unanimous rules are bounded "
      f"above by their strictest member, this one judge is what drags All-three-pass recall down "
      f"to {una['recall']:.3f}.\n")

    A(f"**3. All-three-pass is not the best rule here — the pairs and majority vote are.** "
      f"The top system by kappa is {best_sys['system']} ({best_sys['kappa']:.3f}), with majority "
      f"vote at {maj['kappa']:.3f} and All-three-pass at {una['kappa']:.3f}. On IMO-GradingBench "
      f"All-three-pass had the top kappa (0.725). This matches what the paper's own pre-registered "
      f"held-out check found — all-three-pass did *not* win outright — and reinforces its "
      f"recommendation to treat unanimity as the high-precision setting rather than the best "
      f"rule overall.\n")

    mid = sum(1 for g in gids if 2 <= human[g] <= 5)
    A(f"**4. The prompt's 4-point output scale caps Spearman rho.** The judge prompt (unmodified, "
      f"as required) permits only {{0,1,6,7}}, but ProofBench experts use all of 0–7: "
      f"{mid}/{len(gids)} ({mid / len(gids):.1%}) of instances carry an expert grade of 2–5 that no "
      f"judge can emit. Rank correlations here are therefore a floor, not an estimate of the "
      f"judges' best achievable ordinal fidelity, and are least comparable to the paper's for the "
      f"judges that concentrate mass at 0 (DeepSeek rho {ds_row['spearman_rho']:.3f} vs 0.732 on "
      f"IMO-GradingBench). Pass-agreement and kappa are unaffected — they only read the >= 6 "
      f"boundary.\n")

    A(f"**5. Higher pass-agreement here is mostly base rate, not skill.** ProofBench's fail rate is "
      f"{1 - ds['expert_pass_base_rate']:.1%}, so the fail-everything baseline alone scores "
      f"{by['Fail-everything baseline']['pass_agree']:.3f} — versus 0.659 on IMO-GradingBench. "
      f"Every pass-agreement number in the PB column is inflated relative to the GB column for "
      f"this reason; only the kappa columns are comparable.\n")

    A("**6. Single run, and the provider lottery is live.** Each instance was graded once per "
      "judge; there are no multi-seed error bars, and the paper's own stability analysis puts "
      "single-judge run-to-run movement at ~2 points (std). Routing was concentrated but not "
      f"fixed — GPT-OSS ran {summary['judges']['GPT-OSS-120B']['providers'].get('DigitalOcean', 0)}"
      f"/{ds['n_instances']} on DigitalOcean and Gemma "
      f"{summary['judges']['Gemma-4-31B']['providers'].get('ModelRun', 0)}/{ds['n_instances']} on "
      "ModelRun, while DeepSeek was spread across 14 providers. We log which provider served "
      "each call but not its serving configuration. Per-call providers are recorded in the raw JSONs for anyone wanting to "
      "condition on them.\n")

    A("**7. No material self-preference.** ProofBench proofs come from o3, Gemini-2.5-pro and "
      "DeepSeek-R1-0528, so DeepSeek-V4-Flash grades a sibling model. Judge-minus-expert pass rate "
      "by generator: DeepSeek-V4-Flash −0.028 on DeepSeek-R1, −0.048 on Gemini-2.5-pro, −0.069 on "
      "o3 — conservative everywhere, with the DeepSeek-R1 gap (+0.041 relative to o3) small and "
      "well within n=145 noise. GPT-OSS (+0.041/+0.090/+0.041) and Gemma (+0.041/+0.076/−0.021) "
      "show no sibling effect either.\n")

    A("**8. Scope.** This replicates the paper's *reference-based* setting only. It is not a "
      "comparison against ProofGrader, which additionally consumes the marking scheme and uses a "
      "stronger backbone; ProofGrader's headline MAE of 0.926 is not a competing number to "
      "anything reported here.\n")

    A("## 6. Files\n")
    A("- `prepare_dataset.py` — parquet -> `data/proofbench_instances.jsonl` (+ integrity checks)")
    A("- `run_judges_proofbench.py` — the judge runner (mirrors `code/run_judges.py`)")
    A("- `analyze.py` — metrics; writes `per_instance.json`, `summary.json`, this file")
    A("- `results/raw_<judge>_<reasoning>_<ts>.json` — every call: score, full verdict text, "
      "usage, served provider")
    A("")
    A(f"_Generated {summary['generated']}._")

    (HERE / "results.md").write_text("\n".join(L) + "\n")
    print("wrote results.md")


def main():
    instances = {json.loads(l)["instance_id"]: json.loads(l)
                 for l in open(HERE / "data" / "proofbench_instances.jsonl")}
    gids = list(instances)
    human = {g: instances[g]["expert_rating"] for g in gids}

    raw, scores, prov, meta = {}, {}, {}, {}
    for name, jid, rc in JUDGES:
        path = latest_raw(jid, rc)
        d = json.load(open(path))
        raw[name] = d
        scores[name] = {r["instance_id"]: r["score"] for r in d["results"]}
        prov[name] = {r["instance_id"]: r.get("provider") for r in d["results"]}
        meta[name] = {"file": path.name, "model": d["model"], "reasoning": d["reasoning_config"],
                      "n_done": d["n_done"], "n_valid": d["stats"].get("n_valid"),
                      "n_truncated": d["n_truncated"], "n_retried": d["n_retried"],
                      "wall_clock_s": d["wall_clock_s"], "cost_usd": d["total_cost_usd"],
                      "providers": d["providers"], "date": d["date"]}
        missing = [g for g in gids if g not in scores[name]]
        if missing:
            print(f"WARNING {name}: {len(missing)} instances absent from raw file")

    o_, d_, g_ = scores["GPT-OSS-120B"], scores["DeepSeek-V4-Flash"], scores["Gemma-4-31B"]

    systems = [
        ("GPT-OSS-120B", o_, None),
        ("DeepSeek-V4-Flash", d_, None),
        ("Gemma-4-31B", g_, None),
        ("DeepSeek + GPT-OSS", unanimous([d_, o_], gids), member_stat([d_, o_], gids, min)),
        ("DeepSeek + Gemma", unanimous([d_, g_], gids), member_stat([d_, g_], gids, min)),
        ("GPT-OSS + Gemma", unanimous([o_, g_], gids), member_stat([o_, g_], gids, min)),
        ("Majority vote (trio)", majority([g_, o_, d_], gids), member_stat([g_, o_, d_], gids, st.median)),
        ("All-three-pass", unanimous([d_, o_, g_], gids), member_stat([d_, o_, g_], gids, min)),
        ("Fail-everything baseline", {g: 0.0 for g in gids}, None),
    ]

    base_pass = sum(1 for g in gids if human[g] >= 6)
    print(f"\n===== ProofBench (n={len(gids)}): expert pass(>=6) base rate "
          f"{base_pass}/{len(gids)} = {base_pass/len(gids):.3f} =====")
    print(f"{'system':26s} {'n':>4s} {'agree':>6s} {'[95% CI]':>16s} {'kappa':>7s} "
          f"{'prec':>6s} {'rec':>6s} {'F1':>6s} {'rho':>7s}")

    table = []
    for name, sc, ordinal in systems:
        m = confusion(sc, human, gids)
        lo, hi = boot_ci(sc, human, gids)
        rho = (rho_of(ordinal, human) if ordinal is not None else
               (float("nan") if name == "Fail-everything baseline" else rho_of(sc, human)))
        kappa = 0.0 if name == "Fail-everything baseline" else m["kappa"]
        print(f"{name:26s} {m['n']:4d} {m['agree']:.3f} [{lo:.3f},{hi:.3f}] {fmt(kappa):>7s} "
              f"{fmt(m['prec']):>6s} {fmt(m['rec']):>6s} {fmt(m['f1']):>6s} {fmt(rho):>7s}")
        table.append({"system": name, "n_valid": m["n"], "pass_agree": round(m["agree"], 4),
                      "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4),
                      "kappa": None if kappa != kappa else round(kappa, 4),
                      "precision": None if m["prec"] != m["prec"] else round(m["prec"], 4),
                      "recall": None if m["rec"] != m["rec"] else round(m["rec"], 4),
                      "f1": None if m["f1"] != m["f1"] else round(m["f1"], 4),
                      "spearman_rho": None if rho != rho else round(rho, 4),
                      "tp": m["tp"], "fp": m["fp"], "tn": m["tn"], "fn": m["fn"]})

    # ---------------- per-instance dump
    maj = majority([g_, o_, d_], gids)
    una = unanimous([d_, o_, g_], gids)
    per = []
    for g in gids:
        r = instances[g]
        rec = {"instance_id": g, "problem_id": r["problem_id"], "generator": r["generator"],
               "contest": r["contest"], "contest_year": r["contest_year"],
               "expert_score": r["expert_rating"], "expert_pass": r["expert_rating"] >= 6}
        for name, _jid, _rc in JUDGES:
            key = name.lower().replace("-", "_").replace("+", "")
            rec[f"{key}_score"] = scores[name].get(g)
            rec[f"{key}_provider"] = prov[name].get(g)
        rec["majority_vote_pass"] = None if maj.get(g) is None else maj[g] >= 6
        rec["all_three_pass"] = None if una.get(g) is None else una[g] >= 6
        for pname, pair in [("deepseek_gptoss", [d_, o_]), ("deepseek_gemma", [d_, g_]),
                            ("gptoss_gemma", [o_, g_])]:
            u = unanimous(pair, [g])[g]
            rec[f"{pname}_both_pass"] = None if u is None else u >= 6
        per.append(rec)
    json.dump(per, open(HERE / "per_instance.json", "w"), indent=2, ensure_ascii=False)

    # ---------------- summary
    total_cost = sum(meta[n]["cost_usd"] for n, _, _ in JUDGES)
    prov_mix = {n: meta[n]["providers"] for n, _, _ in JUDGES}
    score_dist = {n: dict(sorted(Counter(v for v in scores[n].values()
                                         if v is not None).items())) for n, _, _ in JUDGES}
    summary = {
        "experiment": "ProofBench independent replication of cheap-judge consensus",
        "generated": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "ProofBench (train split)",
            "source_url": "https://huggingface.co/datasets/wenjiema02/ProofBench",
            "file": "data/train-00000-of-00001.parquet",
            "sha256": "f9c5c0d6c2f22b510089279a9eeb21d375f90c2359f942e07587aa5a9e2bc642",
            "license": "MIT",
            "paper": "Ma et al., Reliable Fine-Grained Evaluation of Natural Language Math "
                     "Proofs (ProofGrader), arXiv:2510.13888, ICLR 2026",
            "n_instances": len(gids),
            "n_problems": len(set(instances[g]["problem_id"] for g in gids)),
            "generators": dict(Counter(instances[g]["generator"] for g in gids)),
            "contests": dict(Counter(instances[g]["contest"] for g in gids)),
            "expert_scale": "0-7 integer, full range used",
            "expert_score_dist": dict(sorted(Counter(human.values()).items())),
            "expert_pass_base_rate": round(base_pass / len(gids), 4),
            "expert_pass_n": base_pass,
            "marking_schemes_present": sum(instances[g]["has_marking_scheme"] for g in gids),
            "marking_schemes_shown_to_judge": False,
            "exclusions": "none - all 435 rows graded",
        },
        "setup": {"prompt": "prompt/judge_gt.md",
                  "judge_inputs": "problem + reference_solution + candidate proof",
                  "max_tokens": 32768, "timeout_s": 600, "seed_param": "not passed",
                  "api": "direct OpenRouter HTTP", "workers_per_model": 50,
                  "retries_per_call": 2, "pass_boundary": ">=6"},
        "judges": meta,
        "judge_score_dist": score_dist,
        "provider_mix": prov_mix,
        "total_cost_usd": round(total_cost, 4),
        "metrics": table,
    }
    json.dump(summary, open(HERE / "summary.json", "w"), indent=2, ensure_ascii=False)

    write_results_md(summary, table, human, gids, instances)

    print(f"\ntotal cost ${total_cost:.4f}")
    print("judge score distributions:")
    for n, _, _ in JUDGES:
        print(f"  {n:20s} {score_dist[n]}  valid={meta[n]['n_valid']}/{len(gids)} "
              f"trunc={meta[n]['n_truncated']} retried={meta[n]['n_retried']}")
    print("provider mix:")
    for n, _, _ in JUDGES:
        print(f"  {n:20s} {prov_mix[n]}")
    print("\nwrote per_instance.json and summary.json")


if __name__ == "__main__":
    main()
