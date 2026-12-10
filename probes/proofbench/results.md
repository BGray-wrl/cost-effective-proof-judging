# ProofBench replication — cheap-judge consensus

Independent replication of the paper's reference-based cheap-judge setup on a second, externally-authored benchmark.

## 1. Dataset provenance

- **Dataset**: ProofBench (train split) — Ma et al., Reliable Fine-Grained Evaluation of Natural Language Math Proofs (ProofGrader), arXiv:2510.13888, ICLR 2026
- **Source**: <https://huggingface.co/datasets/wenjiema02/ProofBench> (`data/train-00000-of-00001.parquet`)
- **SHA-256**: `f9c5c0d6c2f22b510089279a9eeb21d375f90c2359f942e07587aa5a9e2bc642`
- **License**: MIT (dataset card, "Released under the MIT License")
- **n graded**: 435 instances = 145 problems x 3 generators (OpenAI-o3 145, Gemini-2.5-pro 145, DeepSeek-R1-0528 145)
- **Contests**: APMO 60, EGMO 69, IMO 72, PUTNAM 108, TST 54, USAMO 72
- **Exclusions**: none - all 435 rows graded. Every row has a non-empty problem, reference solution and candidate proof, so no instance was dropped.

### Scale compatibility (verified, not assumed)

ProofBench expert ratings are integers on the same 0–7 scale as IMO-GradingBench, so the paper's pass boundary (score >= 6) transfers directly. One real difference: ProofBench experts use the **full** range, whereas the judge prompt asks for a score in {0,1,6,7}.
Expert score distribution: `{0: 157, 1: 62, 2: 62, 3: 31, 4: 20, 5: 9, 6: 16, 7: 78}`.
Expert pass base rate: **94/435 = 0.216** (vs 0.341 on IMO-GradingBench — ProofBench is the harder, more failure-heavy set).

**Marking schemes withheld.** All 435 instances ship a `marking_scheme`; it is deliberately *not* placed in the judge prompt, matching the paper's reference-based setting (problem + reference solution + candidate proof only). This is also what makes the comparison to ProofGrader's own numbers unfair in our disfavour — ProofGrader consumes the marking scheme, we do not.

## 2. Setup

- Prompt: `prompt/judge_gt.md` (unmodified), byte-identical to the paper's
- Judge inputs: problem + reference_solution + candidate proof
- Judges: GPT-OSS-120B @ `xhigh`, DeepSeek-V4-Flash @ default, Gemma-4-31B @ `high`
- API: direct OpenRouter HTTP, `max_tokens=32768`, `timeout=600`, seed parameter **not passed** (a seed perturbs OpenRouter provider routing)
- 50 workers per model, 2 retries per call (an unparseable score counts as a failed attempt and is retried; no score is ever fabricated)
- Served provider recorded per call

| judge | model | valid | truncated | retried | cost | providers served |
|---|---|---|---|---|---|---|
| GPT-OSS-120B | `openai/gpt-oss-120b` | 435/435 | 0 | 4 | $0.53 | DigitalOcean 387, CoreWeave 17, DeepInfra 16, Google 5, Mancer 2 4, Amazon Bedrock 2, BaseTen 2, Mara 1, Groq 1 |
| DeepSeek-V4-Flash | `deepseek/deepseek-v4-flash` | 435/435 | 0 | 2 | $0.62 | DeepInfra 150, GMICloud 120, AtlasCloud 35, StreamLake 26, SiliconFlow 20, Novita 16, Morph 15, Cloudflare 11, Alibaba 11, Parasail 10, CoreWeave 8, Venice 7, AkashML 4, Fireworks 2 |
| Gemma-4-31B | `google/gemma-4-31b-it` | 435/435 | 0 | 5 | $1.59 | ModelRun 322, CoreWeave 33, SiliconFlow 18, Crusoe 16, Friendli 15, Morph 13, Parasail 6, Phala 4, Together 4, Chutes 3, SambaNova 1 |

**Total cost: $2.74** for 1305 gradings.

## 3. Results

Pass boundary >= 6 for judge and expert alike. `kappa` is Cohen's kappa on the 2x2 pass/fail table; precision/recall treat *pass* as the positive class; Spearman rho uses the min member score for unanimous rules and the median for majority vote. Metric code is copied from `analysis/extras_mathai.py` and verified to reproduce the paper's Table 2 digit-for-digit.

### ProofBench (n=435)

| System | Pass-agree [95% CI] | kappa | Prec. | Rec. | F1 | Spearman rho |
|---|---|---|---|---|---|---|
| DeepSeek-V4-Flash | 0.878 [0.848, 0.908] | 0.609 | 0.781 | 0.606 | 0.683 | 0.520 |
| GPT-OSS-120B | 0.883 [0.853, 0.913] | 0.684 | 0.681 | 0.862 | 0.761 | 0.746 |
| Gemma-4-31B | 0.903 [0.876, 0.929] | 0.730 | 0.741 | 0.851 | 0.792 | 0.701 |
| DeepSeek + GPT-OSS | 0.887 [0.858, 0.915] | 0.626 | 0.846 | 0.585 | 0.692 | 0.556 |
| DeepSeek + Gemma | 0.897 [0.869, 0.924] | 0.656 | 0.877 | 0.606 | 0.717 | 0.546 |
| GPT-OSS + Gemma | 0.917 [0.890, 0.943] | 0.754 | 0.815 | 0.798 | 0.806 | 0.742 |
| Majority vote (trio) | 0.913 [0.885, 0.938] | 0.746 | 0.786 | 0.819 | 0.802 | 0.736 |
| All-three-pass | 0.894 [0.864, 0.922] | 0.644 | 0.887 | 0.585 | 0.705 | 0.561 |
| Fail-everything baseline | 0.784 [0.747, 0.823] | 0.000 | — | 0.000 | — | — |

### Side by side with the paper's IMO-GradingBench full-1000 table

| System | PB pass-agree | GB pass-agree | PB kappa | GB kappa | PB prec | GB prec | PB rec | GB rec |
|---|---|---|---|---|---|---|---|---|
| DeepSeek-V4-Flash | 0.878 | 0.873 | 0.609 | 0.717 | 0.781 | 0.815 | 0.606 | 0.812 |
| GPT-OSS-120B | 0.883 | 0.842 | 0.684 | 0.668 | 0.681 | 0.716 | 0.862 | 0.889 |
| Gemma-4-31B | 0.903 | 0.801 | 0.730 | 0.604 | 0.741 | 0.640 | 0.851 | 0.953 |
| DeepSeek + GPT-OSS | 0.887 | 0.878 | 0.626 | 0.723 | 0.846 | 0.852 | 0.585 | 0.777 |
| DeepSeek + Gemma | 0.897 | 0.877 | 0.656 | 0.725 | 0.877 | 0.824 | 0.606 | 0.812 |
| GPT-OSS + Gemma | 0.917 | 0.866 | 0.754 | 0.712 | 0.815 | 0.765 | 0.798 | 0.877 |
| Majority vote (trio) | 0.913 | 0.863 | 0.746 | 0.711 | 0.786 | 0.744 | 0.819 | 0.912 |
| All-three-pass | 0.894 | 0.879 | 0.644 | 0.725 | 0.887 | 0.855 | 0.585 | 0.777 |
| Fail-everything baseline | 0.784 | 0.659 | 0.000 | 0.000 | — | — | 0.000 | 0.000 |

(PB = ProofBench, this run, n=435. GB = IMO-GradingBench, the paper, n=1000. The two benchmarks have different pass base rates — 0.216 vs 0.341 — so pass-agreement is not directly comparable across columns; kappa, which corrects for that, is.)

## 4. Do the paper's two claims replicate?

### Claim 1 — cheap judges reach substantial agreement with expert grades

**Replicates.** Single-judge kappa on ProofBench spans 0.609–0.730 (GPT-OSS 0.684, DeepSeek 0.609, Gemma 0.730), against kappa = 0 for the fail-everything baseline that already scores 0.784 pass-agreement by exploiting the 78.4% fail rate. On the Landis–Koch scale 0.61–0.80 is *substantial*; the paper reported 0.604–0.717 on IMO-GradingBench.

### Claim 2 — unanimity trades recall for precision (the precision/recall dial)

**Replicates.** All-three-pass vs majority vote: precision 0.887 vs 0.786 (+0.101), recall 0.585 vs 0.819 (-0.234). The paper's full-1000 dial was precision 0.855 vs 0.744 (+0.111) and recall 0.777 vs 0.912 (-0.135).

## 5. Anomalies and caveats

**1. The per-judge ranking reverses across benchmarks.** Best-to-worst by kappa here is Gemma-4-31B > GPT-OSS-120B > DeepSeek-V4-Flash; on IMO-GradingBench it was DeepSeek-V4-Flash > GPT-OSS-120B > Gemma-4-31B — an exact reversal of the two ends. Gemma goes from worst (0.604) to best (0.730), DeepSeek from best (0.717) to worst (0.609). This strengthens rather than contradicts the paper's own limitation that it "cannot resolve a single best judge": which cheap judge leads is not stable across benchmarks, so the *trio* is the portable unit, not any individual member.

**2. DeepSeek-V4-Flash turns conservative on ProofBench.** Its recall falls to 0.606 from 0.812 on IMO-GradingBench, and it awards a pass to only 73/435 (16.8%) instances against a 21.6% expert base rate. Because unanimous rules are bounded above by their strictest member, this one judge is what drags All-three-pass recall down to 0.585.

**3. All-three-pass is not the best rule here — the pairs and majority vote are.** The top system by kappa is GPT-OSS + Gemma (0.754), with majority vote at 0.746 and All-three-pass at 0.644. On IMO-GradingBench All-three-pass had the top kappa (0.725). This matches what the paper's own pre-registered held-out check found — all-three-pass did *not* win outright — and reinforces its recommendation to treat unanimity as the high-precision setting rather than the best rule overall.

**4. The prompt's 4-point output scale caps Spearman rho.** The judge prompt (unmodified, as required) permits only {0,1,6,7}, but ProofBench experts use all of 0–7: 122/435 (28.0%) of instances carry an expert grade of 2–5 that no judge can emit. Rank correlations here are therefore a floor, not an estimate of the judges' best achievable ordinal fidelity, and are least comparable to the paper's for the judges that concentrate mass at 0 (DeepSeek rho 0.520 vs 0.732 on IMO-GradingBench). Pass-agreement and kappa are unaffected — they only read the >= 6 boundary.

**5. Higher pass-agreement here is mostly base rate, not skill.** ProofBench's fail rate is 78.4%, so the fail-everything baseline alone scores 0.784 — versus 0.659 on IMO-GradingBench. Every pass-agreement number in the PB column is inflated relative to the GB column for this reason; only the kappa columns are comparable.

**6. Single run, and the provider lottery is live.** Each instance was graded once per judge; there are no multi-seed error bars, and the paper's own stability analysis puts single-judge run-to-run movement at ~2 points (std). Routing was concentrated but not fixed — GPT-OSS ran 387/435 on DigitalOcean and Gemma 322/435 on ModelRun, while DeepSeek was spread across 14 providers. We log which provider served each call but not its serving configuration. Per-call providers are recorded in the raw JSONs for anyone wanting to condition on them.

**7. No material self-preference.** ProofBench proofs come from o3, Gemini-2.5-pro and DeepSeek-R1-0528, so DeepSeek-V4-Flash grades a sibling model. Judge-minus-expert pass rate by generator: DeepSeek-V4-Flash −0.028 on DeepSeek-R1, −0.048 on Gemini-2.5-pro, −0.069 on o3 — conservative everywhere, with the DeepSeek-R1 gap (+0.041 relative to o3) small and well within n=145 noise. GPT-OSS (+0.041/+0.090/+0.041) and Gemma (+0.041/+0.076/−0.021) show no sibling effect either.

**8. Scope.** This replicates the paper's *reference-based* setting only. It is not a comparison against ProofGrader, which additionally consumes the marking scheme and uses a stronger backbone; ProofGrader's headline MAE of 0.926 is not a competing number to anything reported here.

## 6. Files

- `prepare_dataset.py` — parquet -> `data/proofbench_instances.jsonl` (+ integrity checks)
- `run_judges_proofbench.py` — the judge runner (mirrors `code/run_judges.py`)
- `analyze.py` — metrics; writes `per_instance.json`, `summary.json`, this file
- `results/raw_<judge>_<reasoning>_<ts>.json` — every call: score, full verdict text, usage, served provider

_Generated 2026-07-27T03:42:10.307740+00:00._
