#!/usr/bin/env python3
"""Render results.md from summary.json + adjudication.jsonl."""
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
S = json.load(open(HERE / "summary.json"))
ALL = json.load(open(HERE / "disagreements_all.json"))
rows = [json.loads(l) for l in open(HERE / "adjudication.jsonl")]
fps = [r for r in rows if r["set"] == "FP"]
fns = [r for r in rows if r["set"] == "FN"]

# excerpts are hand-picked to span the failure modes; (gid, why) pairs
EXCERPTS = [
    ("GB-0428", "adjudicator sides with the judges on a proof the human scored 0"),
    ("GB-0570", "adjudicator sides with the judges, but lands in the 'almost' band at 6, not 7"),
    ("GB-0409", "adjudicator sides with the human on pass/fail, but grades far harsher than the human did"),
    ("GB-0739", "adjudicator sides with the judges on a false negative, naming a concrete configuration error"),
]


def excerpt(text, maxlen=620):
    """Justification body (minus the <points> line), trimmed to a sentence boundary."""
    body = text.split("</points>", 1)[-1]
    p = " ".join(body.split())
    if len(p) <= maxlen:
        return p
    cut = p[:maxlen]
    dot = max(cut.rfind(". "), cut.rfind(".\\("))
    return (cut[:dot + 1] + " […]") if dot > 250 else cut.rstrip() + " […]"


def pct(a, b):
    return f"{a}/{b} ({a/b:.0%})" if b else "—"


P = S["population"]
C = P["confusion_all_three_pass_vs_human"]
fpb, fnb, cmb = S["false_positives"], S["false_negatives"], S["combined"]

by_id = {r["grading_id"]: r for r in rows}

# scale-mismatch statistics
fp_all = ALL["false_positives"]
mid_all = sum(1 for r in fp_all if r["human_score"] in (4, 5))
mid_samp = sum(1 for r in fps if r["human_score"] in (4, 5))
fp_h = [r for r in fps if r["sides_with"] == "human"]
fp_h_mid = sum(1 for r in fp_h if r["human_score"] in (4, 5))
fp_h_gap = sum(abs(r["codex_score"] - r["human_score"]) for r in fp_h) / len(fp_h)
fp_h_hist = dict(sorted(Counter(r["codex_score"] for r in fp_h).items()))
exact = sum(1 for r in rows if r["codex_score"] == r["human_score"])

lines = []
A = lines.append
A("# Blind adjudication of cheap-consensus vs human disagreements")
A("")
A("**Question.** On the instances where the paper's all-three-pass cheap consensus disagrees "
  "with the human grader, does a much stronger model, grading blind, side with the judges or "
  "with the human label? Frequent side-taking with the judges would suggest part of the residual "
  "disagreement is instance ambiguity rather than judge error.")
A("")
A("## 1. Disagreement population")
A("")
A("Reconstructed exactly as `code/extras_mathai.py` builds them: the full-1000 "
  "score map (400 rows from `consensus_analysis.csv` + 600 from `remaining600_*.json`) and the "
  "`unanimous()` rule — pass iff all three of GPT-OSS-120B, DeepSeek-V4-Flash and Gemma-4-31B "
  "score >= 6, with the instance dropped if any member is invalid. Human pass is human >= 6.")
A("")
A(f"| | count |")
A("|---|---|")
A(f"| instances scored by all three judges | {P['n_valid_for_rule']} / {P['n_benchmark']} |")
A(f"| true positives (both pass) | {C['tp']} |")
A(f"| true negatives (both fail) | {C['tn']} |")
A(f"| **false positives** (judges pass, human fails) | **{C['fp']}** |")
A(f"| **false negatives** (judges fail, human passes) | **{C['fn']}** |")
A(f"| total disagreements | {P['n_disagreements']} |")
A("")
A("## 2. Sampling")
A("")
A(f"`random.Random(0).sample()` over the sorted grading-id lists: "
  f"{S['sampling']['n_fp_sampled']} of the {C['fp']} false positives and "
  f"{S['sampling']['n_fn_sampled']} of the {C['fn']} false negatives, n=40. "
  "Problem text, reference solution and candidate proof are joined from "
  "`gradingbench.csv` (repository root, or $GRADINGBENCH) on grading id "
  "(`build_sample.py`; the human `Points` column was cross-checked against the score tables "
  "for every sampled instance).")
A("")
A("## 3. Adjudicator")
A("")
A(f"- model: **{S['model']}**, reasoning effort **{S['reasoning_effort']}**, via {S['cli']}")
A(f"- `gpt-5.5-pro` was attempted first and rejected by the backend "
  f"(\"not supported when using Codex with a ChatGPT account\"); `model_reasoning_effort=max` "
  f"is also rejected for this model (`xhigh` is the maximum accepted value).")
A("- invocation (prompt piped on stdin, one process per instance, 3 concurrent, up to 2 retries "
  "on a parse failure):")
A("")
A("```")
A(S["invocation"])
A("```")
A("")
A(f"- prompt: {S['prompt_template']}. It carries only the problem, the reference solution and "
  "the candidate proof, and asks for `<points>N out of 7</points>` with N in {0,1,6,7} followed "
  "by a justification. **Neither the human grade nor the three cheap judges' scores appear "
  "anywhere in the prompt.** Pass = score >= 6, the same threshold the paper uses.")
A(f"- run window (UTC): {S['started_utc']} to {S['finished_utc']}")
A("")
A("## 4. Headline result")
A("")
A("`sides_with = judges` means the adjudicator's pass/fail matched the cheap judges' unanimous "
  "verdict; `human` means it matched the human label. Every sampled instance is by construction "
  "one where those two disagree, so the two are exhaustive and mutually exclusive.")
A("")
A("| set | n | sides with judges | sides with human |")
A("|---|---|---|---|")
A(f"| false positives (human failed it) | {fpb['n_graded']} | "
  f"**{pct(fpb['sides_with_judges'], fpb['n_graded'])}** | "
  f"{pct(fpb['sides_with_human'], fpb['n_graded'])} |")
A(f"| false negatives (human passed it) | {fnb['n_graded']} | "
  f"**{pct(fnb['sides_with_judges'], fnb['n_graded'])}** | "
  f"{pct(fnb['sides_with_human'], fnb['n_graded'])} |")
A(f"| combined | {cmb['n_graded']} | {pct(cmb['sides_with_judges'], cmb['n_graded'])} | "
  f"{pct(cmb['sides_with_human'], cmb['n_graded'])} |")
A("")
A(f"- On the **false positives** — proofs the human graded below 6 but all three cheap judges "
  f"passed — the strongest model also passed "
  f"{pct(fpb['sides_with_judges'], fpb['n_graded'])}.")
A(f"- On the **false negatives** — proofs the human graded 6 or 7 but the cheap trio failed — "
  f"the strongest model also failed {pct(fnb['sides_with_judges'], fnb['n_graded'])}.")
A("")
A(f"Adjudicator score distribution — FPs: {fpb['codex_score_hist']}; "
  f"FNs: {fnb['codex_score_hist']}.")
A("")
A("**Reading.** The strongest model does not vindicate the cheap consensus: on both sets it "
  "backs the human label slightly more often than the judges, and combined it sides with the "
  f"human {pct(cmb['sides_with_human'], cmb['n_graded'])}. But it is far from a clean "
  "exoneration of the human label either — these are close to coin flips. On roughly 45% of the "
  "disputed instances the best model available reaches the judges' verdict on its own, from the "
  "same evidence, which is much higher than one would see if the residual disagreement were "
  "mostly unambiguous judge error. The honest summary is that the residual disagreement is "
  "*contested*, not that the judges are right.")
A("")
A("## 5. A scale artefact behind much of the FP set")
A("")
A(f"The judge prompt permits only {{0, 1, 6, 7}}, but the human grades use the full 0–7 range. "
  f"**{mid_all} of the {C['fp']} false positives ({mid_all/C['fp']:.0%}) carry a human grade of "
  f"4 or 5** ({mid_samp}/{len(fps)} in the sample) — values no judge under this prompt can "
  "emit. A judge that reads a proof as \"substantially right but gapped\" has to round to 1 or "
  "to 6, and 6 crosses the pass threshold.")
A("")
A(f"The adjudicator's behaviour makes the artefact visible. On the {len(fp_h)} false positives "
  f"where it sided with the human, it did not reproduce the human's grade — it emitted "
  f"{fp_h_hist}, i.e. it went to 1 or 0 where the human had said 4 or 5 in "
  f"{fp_h_mid}/{len(fp_h)} cases, a mean absolute score gap of {fp_h_gap:.1f} points. Across all "
  f"{cmb['n_graded']} instances the adjudicator's integer score equals the human's only "
  f"{exact} times. So \"siding with the human\" here means agreeing on which side of the "
  "threshold the proof falls, while disagreeing sharply about how much credit it deserves. "
  "The pass/fail agreement metric the paper reports is doing real work that the raw score "
  "correlation would not.")
A("")
A("## 6. What the justifications look like")
A("")
A("Verbatim excerpts (justification text only; the `<points>` line is stripped). Full text for "
  "all 40 is in `adjudication.jsonl`.")
A("")
for gid, why in EXCERPTS:
    r = by_id[gid]
    A(f"**{gid}** — {why}. Human {r['human_score']}, cheap judges "
      f"{r['gpt_oss_120b_score']:.0f}/{r['deepseek_v4_flash_score']:.0f}/"
      f"{r['gemma_4_31b_score']:.0f}, adjudicator {r['codex_score']} → sides with "
      f"*{r['sides_with']}*:")
    A("")
    A("> " + excerpt(r["codex_justification"]))
    A("")
A("The character of the disagreement is consistent across the set: the adjudicator is not "
  "waving proofs through or rejecting them on vibes. It reconstructs the argument, agrees with "
  "the broad strokes, and then rules on a specific technical question — is citing Fermat's "
  "`x^4+y^4=z^2` theorem admissible at IMO standard, does a directed-angle congruence transfer "
  "to ordinary angles, is a sufficient condition being silently used as a necessary one. Those "
  "are exactly the calls a human grader with a rubric also has to make, and they are genuinely "
  "close. That is what makes these 121 instances hard, and it is why a stronger model does not "
  "resolve them decisively in either direction.")
A("")
A("## 7. Caveats")
A("")
A("- **The codex CLI is an agentic harness, not a controlled API call.** Each grade came from a "
  "coding agent with its own system prompt, tool loop and sandbox, on a consumer ChatGPT "
  "subscription. Temperature, system prompt and any harness-side post-processing are not under "
  "our control and are not the conditions under which the paper's judges were run. These numbers "
  "are indicative, not benchmark numbers, and should not be reported alongside the paper's "
  "controlled-API results as if commensurable.")
A(f"- **n={cmb['n_graded']}.** Binomial noise on a fraction near 0.5 at n=25 is roughly "
  "+/-10 points; treat the FP and FN fractions as coarse.")
A("- **One sample per instance, no self-consistency.** A single stochastic grade decides each "
  "adjudication.")
A("- **The adjudicator is not a tiebreaker with privileged access to truth.** It is another LLM "
  "judge, subject to the same leniency pressures the paper documents for the cheap trio — "
  "agreement with the judges is consistent with shared LLM bias as well as with genuine "
  "instance ambiguity. It saw the same reference solution the cheap judges saw, but not the "
  "per-problem grading guidelines the human grader used, which plausibly shifts it toward the "
  "judges on borderline rubric calls.")
A("- **Disagreement instances are not a random slice of the benchmark.** They are, by "
  "selection, the hardest calls; the side-taking fractions here say nothing about the other "
  f"{C['tp'] + C['tn']} instances where judges and human already agree.")
if S["n_failures"]:
    A(f"- **{S['n_failures']} instance(s) failed to produce a parseable grade** and are excluded; "
      "see `summary.json -> failures`.")
else:
    A("- No instances were dropped; all 40 produced a parseable grade.")
A("- **One retry, and it mattered.** GB-0437 failed on its first attempt: the CLI exited "
  "non-zero after a degenerate generation (the stream broke into random CJK/Cyrillic tokens and "
  "null bytes) and wrote no final message. The retry graded it 7. The discarded corrupted "
  "attempt did contain a `<points>0 out of 7</points>` line before it degenerated — had that "
  "parsed, GB-0437 would have flipped from *judges* to *human* and the FP fraction would read "
  "9/25 (36%) rather than 10/25 (40%). This is a fair illustration of how much a single "
  "stochastic grade moves a headline number at this sample size. Raw attempt records are in "
  "`codex_raw.json -> results[].attempts`.")
A("")
A("## 8. Files")
A("")
A("- `build_sample.py` — rebuilds the disagreement set and the seed-0 sample")
A("- `disagreements_all.json` — all 121 disagreement instances with the four scores")
A("- `sample40.json` — the sampled instances plus problem / reference / candidate text")
A("- `run_codex.py`, `run_codex.log`, `codex_raw.json` — the grading run and its raw output")
A("- `analyze.py` → `adjudication.jsonl`, `summary.json`")
A("- `make_results.py` → this file")

(HERE / "results.md").write_text("\n".join(lines) + "\n")
print(f"wrote {HERE/'results.md'} ({len(lines)} lines)")
