# Blind adjudication of cheap-consensus vs human disagreements

**Question.** On the instances where the paper's all-three-pass cheap consensus disagrees with the human grader, does a much stronger model, grading blind, side with the judges or with the human label? Frequent side-taking with the judges would suggest part of the residual disagreement is instance ambiguity rather than judge error.

## 1. Disagreement population

Reconstructed exactly as `code/extras_mathai.py` builds them: the full-1000 score map (400 rows from `consensus_analysis.csv` + 600 from `remaining600_*.json`) and the `unanimous()` rule — pass iff all three of GPT-OSS-120B, DeepSeek-V4-Flash and Gemma-4-31B score >= 6, with the instance dropped if any member is invalid. Human pass is human >= 6.

| | count |
|---|---|
| instances scored by all three judges | 1000 / 1000 |
| true positives (both pass) | 265 |
| true negatives (both fail) | 614 |
| **false positives** (judges pass, human fails) | **45** |
| **false negatives** (judges fail, human passes) | **76** |
| total disagreements | 121 |

## 2. Sampling

`random.Random(0).sample()` over the sorted grading-id lists: 25 of the 45 false positives and 15 of the 76 false negatives, n=40. Problem text, reference solution and candidate proof are joined from `gradingbench.csv` (repository root, or $GRADINGBENCH) on grading id (`build_sample.py`; the human `Points` column was cross-checked against the score tables for every sampled instance).

## 3. Adjudicator

- model: **gpt-5.5**, reasoning effort **xhigh**, via codex-cli 0.145.0
- `gpt-5.5-pro` was attempted first and rejected by the backend ("not supported when using Codex with a ChatGPT account"); `model_reasoning_effort=max` is also rejected for this model (`xhigh` is the maximum accepted value).
- invocation (prompt piped on stdin, one process per instance, 3 concurrent, up to 2 retries on a parse failure):

```
/opt/homebrew/bin/codex exec -m gpt-5.5 -c model_reasoning_effort=xhigh -s read-only --skip-git-repo-check --ephemeral -C <tmpdir> -o <out> -   (prompt on stdin)
```

- prompt: prompt/judge_gt.md (paper's ground-truth judge prompt) + a no-tool-use preamble. It carries only the problem, the reference solution and the candidate proof, and asks for `<points>N out of 7</points>` with N in {0,1,6,7} followed by a justification. **Neither the human grade nor the three cheap judges' scores appear anywhere in the prompt.** Pass = score >= 6, the same threshold the paper uses.
- run window (UTC): 2026-07-27T02:13:38.625908+00:00 to 2026-07-27T02:55:15.186000+00:00

## 4. Headline result

`sides_with = judges` means the adjudicator's pass/fail matched the cheap judges' unanimous verdict; `human` means it matched the human label. Every sampled instance is by construction one where those two disagree, so the two are exhaustive and mutually exclusive.

| set | n | sides with judges | sides with human |
|---|---|---|---|
| false positives (human failed it) | 25 | **10/25 (40%)** | 15/25 (60%) |
| false negatives (human passed it) | 15 | **8/15 (53%)** | 7/15 (47%) |
| combined | 40 | 18/40 (45%) | 22/40 (55%) |

- On the **false positives** — proofs the human graded below 6 but all three cheap judges passed — the strongest model also passed 10/25 (40%).
- On the **false negatives** — proofs the human graded 6 or 7 but the cheap trio failed — the strongest model also failed 8/15 (53%).

Adjudicator score distribution — FPs: {'0': 1, '1': 14, '6': 6, '7': 4}; FNs: {'0': 1, '1': 7, '6': 5, '7': 2}.

**Reading.** The strongest model does not vindicate the cheap consensus: on both sets it backs the human label slightly more often than the judges, and combined it sides with the human 22/40 (55%). But it is far from a clean exoneration of the human label either — these are close to coin flips. On roughly 45% of the disputed instances the best model available reaches the judges' verdict on its own, from the same evidence, which is much higher than one would see if the residual disagreement were mostly unambiguous judge error. The honest summary is that the residual disagreement is *contested*, not that the judges are right.

## 5. A scale artefact behind much of the FP set

The judge prompt permits only {0, 1, 6, 7}, but the human grades use the full 0–7 range. **32 of the 45 false positives (71%) carry a human grade of 4 or 5** (18/25 in the sample) — values no judge under this prompt can emit. A judge that reads a proof as "substantially right but gapped" has to round to 1 or to 6, and 6 crosses the pass threshold.

The adjudicator's behaviour makes the artefact visible. On the 15 false positives where it sided with the human, it did not reproduce the human's grade — it emitted {0: 1, 1: 14}, i.e. it went to 1 or 0 where the human had said 4 or 5 in 13/15 cases, a mean absolute score gap of 2.9 points. Across all 40 instances the adjudicator's integer score equals the human's only 6 times. So "siding with the human" here means agreeing on which side of the threshold the proof falls, while disagreeing sharply about how much credit it deserves. The pass/fail agreement metric the paper reports is doing real work that the raw score correlation would not.

## 6. What the justifications look like

Verbatim excerpts (justification text only; the `<points>` line is stripped). Full text for all 40 is in `adjudication.jsonl`.

**GB-0428** — adjudicator sides with the judges on a proof the human scored 0. Human 0, cheap judges 7/7/7, adjudicator 7 → sides with *judges*:

> The proposed solution is correct. It accurately transforms the desired inequality into \[ \sum_{k=1}^n 2^{-k}\tanh(y_k/2)\le 0, \] where \(y_k=2^k\log a_k\), and correctly derives the two key constraints: \[ \sum_{k=1}^n 2^{-k}y_k=0,\qquad 2y_k\le y_{k+1}. \] The sign-ordering argument is valid: negative \(y_k\)'s must occur before positive ones. The main comparison argument is also sound. Jensen gives the required upper bound on the positive part, and the estimate \(w_k>W_P\) for every negative index is correctly proved using the geometric tail. […]

**GB-0570** — adjudicator sides with the judges, but lands in the 'almost' band at 6, not 7. Human 5, cheap judges 7/7/7, adjudicator 6 → sides with *judges*:

> The solution has the correct main strategy and reaches the right answer, but it is not fully rigorous enough for 7. The reduction to \[ d^2+(n/d)^2+c=K d(n/d) \] is correct, as is the modular observation that if \(dd'\equiv -1\pmod 7\), then \[ d^2+(d')^2\equiv 2 \text{ or } 6 \pmod 7. \] The exclusions of \(c=1\) and \(c=2\) are essentially correct, but the Vieta jumping part is compressed and slightly imprecise. […]

**GB-0409** — adjudicator sides with the human on pass/fail, but grades far harsher than the human did. Human 5, cheap judges 7/6/7, adjudicator 1 → sides with *human*:

> The solution has some valid substantial progress, but it is not a complete rigorous proof. The initial gcd reduction is correct: if `gcd(a,b)=p^k`, then reducing to the primitive case gives `n=4k+n0`, and if `k>=1` then indeed `n>=5`. The primitive case also correctly rules out `p=2`, and the argument for `p≡3 mod 4` is essentially correct. The exclusion of even `n` by citing Fermat’s theorem that `X^4+Y^4=Z^2` has no positive integer solutions is mathematically valid only if that theorem is allowed as a black box; in an IMO proof this would normally require proof or a clearly stated lemma. […]

**GB-0739** — adjudicator sides with the judges on a false negative, naming a concrete configuration error. Human 6, cheap judges 7/0/7, adjudicator 1 → sides with *judges*:

> The final answer is correct, but the proof is not logically valid. Step 1 is correct: the homothety centered at \(A\) with ratio \(2\) sends \(N,M,I\) to \(B,C,I'\), so \[ \angle NIM=\angle BI'C. \] Step 2 is also essentially correct: \(I'\) is the intersection of the two tangents to the incircle parallel to \(AC\) and \(AB\), respectively, so \(I'B'\parallel AC\) and \(I'C'\parallel AB\). The serious failure begins in Step 3. The angle claims used to prove cyclicity are wrong because ray orientation is ignored. […]

The character of the disagreement is consistent across the set: the adjudicator is not waving proofs through or rejecting them on vibes. It reconstructs the argument, agrees with the broad strokes, and then rules on a specific technical question — is citing Fermat's `x^4+y^4=z^2` theorem admissible at IMO standard, does a directed-angle congruence transfer to ordinary angles, is a sufficient condition being silently used as a necessary one. Those are exactly the calls a human grader with a rubric also has to make, and they are genuinely close. That is what makes these 121 instances hard, and it is why a stronger model does not resolve them decisively in either direction.

## 7. Caveats

- **The codex CLI is an agentic harness, not a controlled API call.** Each grade came from a coding agent with its own system prompt, tool loop and sandbox, on a consumer ChatGPT subscription. Temperature, system prompt and any harness-side post-processing are not under our control and are not the conditions under which the paper's judges were run. These numbers are indicative, not benchmark numbers, and should not be reported alongside the paper's controlled-API results as if commensurable.
- **n=40.** Binomial noise on a fraction near 0.5 at n=25 is roughly +/-10 points; treat the FP and FN fractions as coarse.
- **One sample per instance, no self-consistency.** A single stochastic grade decides each adjudication.
- **The adjudicator is not a tiebreaker with privileged access to truth.** It is another LLM judge, subject to the same leniency pressures the paper documents for the cheap trio — agreement with the judges is consistent with shared LLM bias as well as with genuine instance ambiguity. It saw the same reference solution the cheap judges saw, but not the per-problem grading guidelines the human grader used, which plausibly shifts it toward the judges on borderline rubric calls.
- **Disagreement instances are not a random slice of the benchmark.** They are, by selection, the hardest calls; the side-taking fractions here say nothing about the other 879 instances where judges and human already agree.
- No instances were dropped; all 40 produced a parseable grade.
- **One retry, and it mattered.** GB-0437 failed on its first attempt: the CLI exited non-zero after a degenerate generation (the stream broke into random CJK/Cyrillic tokens and null bytes) and wrote no final message. The retry graded it 7. The discarded corrupted attempt did contain a `<points>0 out of 7</points>` line before it degenerated — had that parsed, GB-0437 would have flipped from *judges* to *human* and the FP fraction would read 9/25 (36%) rather than 10/25 (40%). This is a fair illustration of how much a single stochastic grade moves a headline number at this sample size. Raw attempt records are in `codex_raw.json -> results[].attempts`.

## 8. Files

- `build_sample.py` — rebuilds the disagreement set and the seed-0 sample
- `disagreements_all.json` — all 121 disagreement instances with the four scores
- `sample40.json` — the sampled instances plus problem / reference / candidate text
- `run_codex.py`, `run_codex.log`, `codex_raw.json` — the grading run and its raw output
- `analyze.py` → `adjudication.jsonl`, `summary.json`
- `make_results.py` → this file
