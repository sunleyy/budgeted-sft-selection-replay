# Choosing What to Learn and Revisit under a Fixed Fine-Tuning Budget

**CUHK-Shenzhen · Natural Language Processing · Team 116 · B6**

With 490 supervised example uses, should a learner update which subjects it studies, or revisit problems in subjects where it has regressed? We compare eight LoRA policies for Qwen3-0.6B. Every review consumes a training slot. The main experiment uses two training seeds, 42 and 123. The [350-use pilot](#supplementary-pilot) has its own controls and evaluation settings.

**Main finding.** Initial subject weighting (M3) covered 12 more MATH-500 problems than uniform subject allocation (M2) on each seed with four samples. Updating the weights (M4) had the highest mean greedy accuracy, 46.0%, but its margin over M3 changed sign across seeds. Fusion (M7) corrected 21 greedy responses and lost 20 relative to M5 across 1,000 paired outcomes. The study did not establish a positive interaction between the two feedback mechanisms.

![Policies for new examples and the four replay arms](figures/workflow.png)

## Verify the tables without a GPU

Run from the repository root with Python 3.12. The following commands use only the standard library, the checked-in metadata and the recorded item outcomes. No model, dataset download or API key is needed.

```bash
python reproduce.py
python reproduce.py --full
```

The second command includes the first and recomputes 5,000-draw paired question bootstrap intervals. A successful run ends with `PASS: all 16 final runs`. Both paths reconstruct the selector's 7,840 decisions from six probe records per run and check agreement with the ordered training IDs, token totals, learning curves, greedy scores, multi-sample hit counts, stage overlap and pilot summaries. This replays decisions and scoring arithmetic. Checking answer extraction against text requires generating predictions with the [GPU workflow](#gpu-workflow).

### Main results

All numbers are percentages, averaged across seeds. The first two columns of scores use greedy decoding. P@k is MATH-500 Pass@k estimated from four independent sampled attempts per prompt. The displayed values use one decimal place. Exact results and between-seed deviations are in [means.csv](evidence/means.csv).

| Arm | New examples | Reviews | MATH | GSM8K-300 | P@1 | P@2 | P@3 | P@4 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| M1 | Random feasible | None | 43.1 | 50.3 | 39.0 | 50.7 | 57.1 | 61.2 |
| M2 | s1-inspired | None | 44.6 | 56.7 | 43.4 | 54.8 | 60.5 | 64.3 |
| M3 | Initial weights | None | 45.6 | 55.3 | 44.3 | 56.1 | 62.4 | 66.7 |
| M4 | Current errors | None | 46.0 | 56.0 | 43.5 | 54.7 | 60.5 | 64.2 |
| M5 | Initial weights | Uniform | 45.4 | 56.0 | 44.2 | 55.7 | 61.5 | 65.1 |
| M6 | Initial weights | Targeted | 45.0 | 56.5 | 44.2 | 55.8 | 62.0 | 66.1 |
| R | Persistent errors | Uniform | 45.5 | 56.7 | 43.8 | 55.4 | 61.3 | 65.0 |
| M7 | Persistent errors | Targeted | 45.5 | 55.8 | 43.7 | 55.0 | 60.8 | 64.6 |

![Paired differences in greedy and four-sample outcomes](figures/effects.png)

**Ablation logic.** Remove targeted review from M7 to get R, freeze new-item weights to get M6, or remove both changes to get M5. The interaction is `(M7 − R) − (M6 − M5)`. Its greedy estimate was +0.4 percentage points (95% interval −1.4 to +2.2). Only 24 of 120 adjustable review slots changed identity within stage between R and M7. Earlier reviews can change future probe results and hence later new items. These are comparisons of policies.

**Interpretation.** Question-level intervals keep the two seed outcomes for each item together, conditional on these runs. They do not capture uncertainty over future training seeds and are unadjusted for multiple comparisons. Equal training uses and similar GPU times allow different amounts of supervision. M2 consumed about twice as many target tokens as M1. Earlier versions of the project also examined the benchmarks.

## Method and implementation

- [Selection](V9_Core/policies.py) draws M1 uniformly without replacement from 5,804 feasible training items. The [structural checks](V9_Core/sampler.py) retain 5,272 for M2 and its extensions. They check format and the presence of work. Mathematical correctness is not guaranteed. M2 adapts [s1](https://arxiv.org/abs/2501.19393) to existing worked solutions. It draws one of seven subjects uniformly, a level with mass `remaining_count × (level + 3)` and a within-level solution rank with mass `2^(−rank)`. Longest ranks first, starting at zero. Ties are shuffled.
- [Dev70](V9_Core/probe70.json) has ten questions per subject. C denotes correct, W a complete parseable error, T an incorrect truncated output, F an incorrect unparseable output. Correctness takes precedence. For subject c, use `score = (errors + 1)^2 × (correct + 1)` and mix 75% normalized scores with 25% uniform mass. M3 freezes initial scores. M4 refreshes W after 196 and 392 uses. R and M7 refresh using W→W counts from initial to current probes. M6 and M7 use C→W counts to target past examples in affected subjects. The comparison uses the same held-out questions at both checkpoints. A transition is a proxy for forgetting.
- [Training](V9_Core/engine.py) uses five stages of 98 presentations. M1–M4 learn 490 distinct problems. Replay policies use 410 distinct items and 80 reviews. They inherit the same second stage from M5. Each run has 65 optimizer steps with gradient accumulation up to eight. [Configuration](V9_Core/config.json) fixes rank 8, alpha 16, query/value projections, FP16, learning rate 1e-5 and 5e-6 in the final stage. All arms use the same monitoring schedule. Shared training prefixes are charged to each arm. [Timing](evidence/time_plan.json) compares the shortest and longest per-seed times including selection, optimization and pre-endpoint probes. The minimum accepted ratio is 0.95. Later evaluation is separate.
- [Scoring](V9_Core/scoring.py) uses a final closed box, whitespace normalization and Math-Verify. Missing answers count as incorrect. The model receives the same instruction with thinking disabled and a cap of 1,024 generated tokens. Pass@k uses `1 − choose(4 − hits, k) / choose(4, k)` averaged across items. Sampling uses temperature 0.7, top-p 0.95 and top-k disabled. Pass@1 and greedy use different decoding rules.
- [Trainer diff](V9_Core/trainer.diff) compares the shared trainer with the earlier project engine. [Selector diff](V9_Core/selection.diff) compares the selector with a minimal random-only reference. `L`, `J` and `M6rate` remain implementation checks or prospective variants. They have no measured rows in this study.

## GPU workflow

The original V9 run used Linux, Python 3.12.3, PyTorch 2.8.0+cu128 and four RTX 4090 cards, one independent job per card. See the [recorded environment](evidence/environment.json) and [pinned Qwen3-0.6B revision](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca). The public launcher accepts one or more visible GPUs of the same model. A single card schedules jobs sequentially. Hardware, kernels, model versions and batch splitting can affect generated outputs. The scripts do not provision or shut down servers.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python prepare_data.py --pilot
python -B V9_Core/check.py
python run_study.py
```

Omit `--pilot` if only running V9. The preparation step retrieves the seven [MATH train shards](https://huggingface.co/datasets/EleutherAI/hendrycks_math), [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/blob/main/test.jsonl) and [GSM8K main test](https://huggingface.co/datasets/openai/gsm8k/blob/main/main/test-00000-of-00001.parquet). Respect each upstream provider's datasets, model terms and attribution requirements. This repository contains identifiers, hashes and derived measurements. Use the upstream files for source text.

**Offline data option.** If downloads are unavailable, put the seven training Parquet files in separate subject subdirectories under `/data/train`, retaining the `train*.parquet` names. A JSON/JSONL export with `problem` and `solution` is also supported. Provide the full GSM8K test Parquet for the pilot.

```bash
python prepare_data.py --pilot --local /data/train /data/test.jsonl /data/gsm8k_test.parquet
python -B V9_Core/check.py
```

The [split manifest](V9_Core/source_index.json), solution hashes and [input digests](V9_Core/input_sha256.json) enforce the frozen subsets. The preparer rejects changed inputs. The CPU checks also test branch equivalence on synthetic probe signals. The GPU runner additionally validates token lengths using the pinned tokenizer. It fetches the pinned weights if absent from the Hugging Face cache.

**Resuming.** Run `python run_study.py --greedy-only` for training plus greedy evaluation. Continue with `python run_study.py --sample-only` in the same environment. The first 150 sampled problems are reused when reaching 500. Run the same command after an interruption without starting concurrent launchers in the same folder. Use a clean copy for a new experiment. Outputs appear in `V9_Core/runs/`, including `means.csv`, `runs.csv`, `curves.csv`, `contrasts.csv` and full predictions. The output archives include logs and dataset text. Keep them private. Reference evidence in `evidence/` stays unchanged.

## Supplementary pilot

The [pilot](pilot/run_fusion_350.py) used seed 42 and 350 slots, including 56 reviews. A/B/C/D cross fixed or refreshed weights with uniform or subject-accuracy-decline replay. A, B, C and D achieved 43.6%, 41.4%, 42.4% and 41.4% greedy MATH accuracy. The [design](pilot/design.json) and [summary](pilot/summary.json) are archived separately. The pilot used BF16, a different prompt, a 512-token output cap, a different GSM8K subset and a five-subject internal panel. Its public script uses local paths and the recorded panel IDs. The original local model revision was not recorded. The following example uses the V9 revision for a documented rerun. The original pilot supplied aggregate scores only.

```bash
python prepare_data.py --pilot
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir pilot/models/Qwen3-0.6B
python pilot/run_fusion_350.py
```

The pilot checks the original subject/level counts and panel IDs before fitting. Its output goes to `pilot/results_fusion_350_seed42/`. Compare groups within each study.

## Evidence map

| File under `evidence/` | Use |
|---|---|
| `items.csv` | Greedy status by item, 512-token prefix correctness and four-sample hit counts on MATH |
| `steps.csv` | Optimizer updates, timing and learning rates at full precision. The export preserves the final learning rate of 5e-6 from step logs, avoiding rounding to 1e-5 in the original summary writer. | 
| `probes.csv`, `curves.csv` | Item-level Dev70 signals plus mean accuracy, teacher-forced entropy, length and stage loss |
| `selection.csv` | Every new item or review in order, including stage and token counts |
| `runs.csv`, `means.csv`, `levels.csv` | Seed results, compute accounting and difficulty breakdown |
| `contrasts.csv`, `paired_checks.csv` | Paired effects, intervals and win/loss checks |
| `stage_overlap.csv`, `intervention.json` | Within-stage overlap and changes after the common 196-use prefix |

To redraw the [workflow](figures/workflow.svg), [learning curves](figures/curves.svg) and [effect estimates](figures/effects.svg), install Matplotlib and run `python figures.py`. This overwrites the generated PDF, PNG and editable SVG copies in `figures/` using the released CSVs.
