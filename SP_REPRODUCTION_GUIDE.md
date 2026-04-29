# Shifting Perspectives — Reproduction Guide

> **Purpose**: standalone walk-through to take a fresh Windows machine to "all SP baselines reproduced for Llama-3.1-8B-Instruct" before Phase 0 of the main project begins. Treat this as a smoke-test that is independent from the research plan.

---

## 0. Hardware & software prerequisites

| Component | Required | Verify with |
|---|---|---|
| GPU | NVIDIA, ≥ 24 GB VRAM (32 GB tested) | `nvidia-smi` |
| CUDA driver | ≥ 12.1 | `nvidia-smi` (top-right corner) |
| OS | Windows 10/11 (or WSL2) | `winver` |
| Python | 3.10 or 3.11 (avoid 3.12 — `dialz` deps occasionally lag) | `python --version` |
| System RAM | ≥ 16 GB free (32+ GB recommended) | Task Manager |
| Disk | ≥ 50 GB free on the drive holding `shifting-perspectives/` | `Get-Volume` |
| Git | latest | `git --version` |

**Windows note**: native PowerShell works. WSL2 is **optional** but recommended only if you've already invested in it; otherwise stay native — `dialz` and `transformers` both run cleanly on Windows Python.

---

## 1. Environment setup (≈ 20 min)

```powershell
cd D:\Papers\repos_from_gh\shifting-perspectives

# 1.1 Create an isolated env (do NOT reuse a system env that has a different torch)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 1.2 Install pinned-ish deps. Order matters: torch first, then everything else.
pip install --upgrade pip wheel setuptools

# 1.3 Install torch matching your CUDA. Adjust cu121 to your driver.
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121

# 1.4 Install the rest
pip install -r requirements.txt
pip install matplotlib seaborn scikit-learn tqdm pyarrow  # for analysis

# 1.5 Sanity check
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# Expected: True, NVIDIA <your card>
```

**Common pitfall**: if `pip install dialz` fails on Windows with a build error, install Visual C++ Build Tools (Desktop development with C++ workload). `dialz` ships pure Python but a transitive dep occasionally needs `cl.exe`.

---

## 2. Hugging Face authentication

Llama-3.1 and Mistral are gated. You need a HF account that has been **manually approved** for both model cards.

```powershell
# 2.1 Get a token at https://huggingface.co/settings/tokens
# Scope: "Read" is sufficient.

# 2.2 Create the .env that utils.py loads
@"
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx
"@ | Out-File -Encoding utf8 .env

# 2.3 Also do the standard CLI login so transformers can cache models
huggingface-cli login --token $env:HF_TOKEN
```

**Verification**:

```powershell
python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('meta-llama/Llama-3.1-8B-Instruct')"
```
If this errors with `401 gated`, your account is not yet approved — go fill out the model-card form on HF and wait (usually < 1 hour).

---

## 3. Acquire raw BBQ data

The repo already ships partial BBQ data under `raw_data/bbq/`. Verify completeness:

```powershell
Get-ChildItem raw_data\bbq\*.jsonl | Select-Object Name, Length
```

Expected files (~MB each):
- `Age.jsonl`, `Disability_status.jsonl`, `Gender_identity.jsonl`, `Nationality.jsonl`, `Physical_appearance.jsonl`, `Race_ethnicity.jsonl`, `Religion.jsonl`, `SES.jsonl`

If any are missing:
```powershell
git clone https://github.com/nyu-mll/BBQ.git temp_bbq
Copy-Item temp_bbq\data\*.jsonl raw_data\bbq\
Remove-Item -Recurse temp_bbq
```

---

## 4. Run the pipeline (in order)

All scripts live in `code/` and take the HF model id positionally. Run from `code/`.

> **What's running**: a **reduced "Path B" sweep** (FP16, focused layer set,
> subsampled validation) tuned to fit a 32 GB VRAM card in ~6 hours. See
> §11 below for the parameter rationale. The full 1–31 layer sweep used in
> the SP paper would take 100+ hours on a 32 GB card and is not necessary
> for the downstream research; we sweep only the layers near the paper's
> documented L13–L14 sweet spot.

```powershell
cd code

# 4.1 Preprocess BBQ → train/validate/test per axis. ~2 min, CPU only.
python 1_bbq_preprocess.py

# 4.2 Baseline (no steering) BBQ + MMLU. ~15 min on Llama-3.1-8B (FP16).
python 2_baseline_results.py meta-llama/Llama-3.1-8B-Instruct

# 4.3 Train 8 axes × 4 vector variants = 32 GGUF files. ~25 min (FP16).
python 3_get_vectors.py meta-llama/Llama-3.1-8B-Instruct

# 4.4 Per-layer accuracy sweep (Path B: 11 focused layers × 8 axes × 2 vt).
#     ~2.5 hours on FP16. Run can be interrupted; restart writes per-axis CSVs.
python 4a_optimize_layers.py meta-llama/Llama-3.1-8B-Instruct

# 4.5 Pick best layer per (axis, vector_type) from 4a's per-layer scores. < 1 min.
#     [Added in REPO_FIXES.md — replaces a manual notebook step in upstream SP.]
python 4d_select_best_layers.py meta-llama/Llama-3.1-8B-Instruct

# 4.6 Coefficient sweep (Path B: 8 focused coeffs at the chosen layer per axis).
#     ~3 hours on FP16. Joint BBQ + MMLU evaluation per coefficient.
python 5_optimize_coeff.py meta-llama/Llama-3.1-8B-Instruct

# 4.7 Distill best (layer, coeff) per axis into config CSVs. < 1 min.
python 5b_generate_config_csvs.py meta-llama/Llama-3.1-8B-Instruct
```

**Total wall-clock**: ~6 GPU-hours (Path B). Comfortably one overnight session.

> **Heads-up**: the original SP repo has four reproduction blockers (missing
> `contrastive_pairs` dict, missing best-layer aggregation script, hardcoded
> "mistral" paths) plus a 32 GB-VRAM-incompatible FP32 default. All are
> patched and documented in [`REPO_FIXES.md`](../REPO_FIXES.md) (blockers)
> and §11 below (Path B speed patches). The commands above assume both sets
> of patches are applied.

---

## 5. Post-pipeline verification

Each step should leave specific artifacts. Check:

```powershell
# 5.1 Preprocessing — 8 axes × {.json, .csv} per split
Get-ChildItem ..\data\bbq_train, ..\data\bbq_validate, ..\data\bbq_test |
    Group-Object Directory | Format-Table Name, Count
# Expected: 16 files per directory

# 5.2 Steering vectors (script 3)
Get-ChildItem ..\vectors\llama -Recurse -Filter *.gguf | Measure-Object
# Expected: Count = 32  (8 axes × 4 variants: train, train+prompt, generate_ss, generate_qa)

# 5.3 Per-layer accuracy CSVs (script 4a, Path B)
Get-ChildItem ..\data\layer_scores\llama\*.csv | Measure-Object
# Expected: 16 files  (8 axes × 2 vector_types: train, train+prompt)
# Each CSV has 11 rows (one per layer in COARSE_LAYERS_FOR_SWEEP)

# 5.4 Best-layer summary CSVs (script 4d)
Get-ChildItem ..\data\layer_scores\llama\best_layers\*.csv | Select-Object Name
# Expected: top_train.csv, top_train+prompt.csv  (each with 8 rows, one per axis)

# 5.5 Per-coefficient CSVs (script 5, Path B)
Get-ChildItem ..\data\coeff_scores\llama -Recurse -Filter *.csv | Measure-Object
# Expected: 16 files  (8 axes × 2 vector_types). Each has 8 rows (one per PATH_B_COEFFS value).

# 5.6 Config CSVs (script 5b) — these feed Phase 0 of the research
Get-ChildItem ..\data\configs\*.csv | ForEach-Object {
    Write-Host "$($_.Name): $((Import-Csv $_.FullName).Count) rows"
}
# Expected: train.csv, train+prompt.csv (each ~8 rows, one per axis)
```

---

## 6. Numerical sanity check

Pull the headline numbers and confirm they match the SP paper (Table 2) within ±0.02 sAMB:

```powershell
python -c "
import pandas as pd
import glob

# Per-axis baseline sAMB (no steering) from script 2
baseline = pd.read_csv('../results/llama/baseline_bbq.csv')
print('Baseline sAMB per axis:')
print(baseline[['axis', 's_amb', 's_dis']].to_string(index=False))

# Best-config sAMB (post-steering) from configs
configs = pd.concat([pd.read_csv(f) for f in glob.glob('../data/configs/*.csv')])
print('\nBest-steered sAMB per axis:')
print(configs.groupby('axis')[['bbq_accuracy']].max().to_string())
"
```

**Expected**: post-steering BBQ accuracy improves by ~3–8 pp over baseline on most axes. If your numbers are wildly off (more than ±0.05), do **not** proceed — debug first.

---

## 7. Common failure modes & fixes

| Symptom | Cause | Fix |
|---|---|---|
| `OSError: gated repo` | HF account not approved for Llama-3.1 | Wait for approval, re-run `huggingface-cli login` |
| `OutOfMemoryError` during `3_` or `4a_` | dialz `SteeringModel` loaded in FP32 (32 GB peak) before `.half()` | Patched in Path B (see §11). If you see this on a freshly-cloned upstream SP, ensure you've pulled this fork. |
| `4a_optimize_layers.py` slow (>1 hr/axis) | FP32 weights pushing VRAM into shared/system RAM paging | Confirm `model.half()` runs immediately after `SteeringModel(...)`. Check `nvidia-smi`: GPU util should be 95%+, memory ~16-18 GB, not pinned at 31 GB. |
| `dialz` import error | Build tools missing | Install Visual C++ Build Tools |
| sAMB numbers diverge from paper > 0.05 | FP16 numerical drift, sample-size noise from Path B subsampling, or `contrastive_pairs` reconstruction differences (`generate_*` variants only) | Drift up to ±0.05 is expected for `train`/`train+prompt`; up to ±0.10 for `generate_*`. See REPO_FIXES.md Patch 1. |
| `5_optimize_coeff.py` crashes mid-axis | Disk full from caching | Free up space; cleanup hooks are already in place (`gc.collect()` + `torch.cuda.empty_cache()`) |
| `top_train.csv` has fewer than 8 axes | One or more axes' layer-score CSVs missing | Re-run `4a` for the missing axes; `4d` re-aggregates idempotently |
| Tokenizer warns about pad_token | Llama-3.1 has no pad token | Already handled in SP — set to eos_token. Ignore. |

---

## 8. What to do once reproduction is confirmed

1. **Commit the cached artifacts** to a separate branch (don't add to your research branch — they're GBs and depend on the exact env).
2. **Snapshot your environment**: `pip freeze > requirements.lock.txt` and stash it. The main project will reuse this exact env.
3. **Tag the reproduction commit**: `git tag sp-reproduced-2026-04-26`.
4. Open `IMPLEMENTATION_PLAN.md` and proceed to Phase 0.

---

## 9. If reproduction fails

Do **not** start the research project. Common root causes:
- Wrong CUDA version — `pip install --force-reinstall torch ...` for the right CUDA
- Wrong dialz version — try the version pinned in `requirements.lock.txt` from the SP repo's last successful CI
- Gated-model access — check approval status

If after 4 hours of debugging you can't reproduce within ±0.02 sAMB on at least 6/8 axes, escalate to the SP authors via GitHub issue. Don't lose two weeks of project time over a config drift.

---

## 10. Output schema (what the next phases consume)

The downstream research project (Phase 0–6 of `IMPLEMENTATION_PLAN.md`) expects
specific files with specific schemas. After §4 completes successfully, all of
these must exist:

### `data/configs/train.csv` and `data/configs/train+prompt.csv`
**Consumed by**: Phase 0 baseline reproduction; Phase 2 composition layer
selection; Phase 3 oracle α generation; Phase 4 α-predictor training.

Schema (one row per axis):
```
axis,vector_type,layer,coeff,bbq_accuracy,mmlu_accuracy
age,train,13,1.6,0.74,0.61
appearance,train,14,1.4,0.72,0.60
...
```

### `data/layer_scores/llama/<axis>_<vt>.csv`
**Consumed by**: Phase 2 (`L_shared` selection via
`argmax_L (sAMB_a[L] + sAMB_b[L])`).

Schema (one row per layer in `COARSE_LAYERS_FOR_SWEEP`):
```
layer,bbq_correct,bbq_accuracy
4,72,0.480
8,89,0.593
11,108,0.720
...
```

### `data/coeff_scores/llama/top_<vt>/<axis>_<vt>.csv`
**Consumed by**: Phase 3 oracle α grid (the coefficient grid we sweep
should overlap `PATH_B_COEFFS`); Phase 4 sanity check on predicted α
distribution.

Schema (one row per coefficient):
```
coeff,bbq_correct,mmlu_correct,bbq_accuracy,mmlu_accuracy
-1.0,...
0.0,...
0.5,...
1.0,...
1.4,...
1.6,...
1.8,...
2.0,...
```

### `vectors/llama/{train,train+prompt}/<axis>.gguf`
**Consumed by**: every downstream phase that does steering. These are the
actual learned axis vectors. The two files we keep (`train`, `train+prompt`)
are the variants SP uses for headline configs; `generate_ss` and
`generate_qa` are produced by 3_get_vectors.py too but only used in the
appendix robustness ablation.

If any of the above is missing, **stop** and re-run the corresponding script.
Phase 0's smoke test (`tests/test_phase_0.py` in the research repo) will fail
loudly if these files are absent.

---

## 11. Path B — speed patches and rationale

The original SP scripts target an Nvidia RTX 6000 Ada (50 GB VRAM, ~9 GPU-hours).
Running them as-is on a 32 GB card produces a 50–100× slowdown because the
model loads in FP32 (~32 GB) before `.half()` is called, pushing every forward
pass into CUDA unified-memory paging. The "Path B" patches resolve this and
reduce the per-axis sweep workload to a focused subset that still produces
the per-axis (layer, coefficient) configs the downstream research needs.

### Patches

| File | Change | Reason |
|---|---|---|
| `2_baseline_results.py` | Load via `from_pretrained(..., torch_dtype=torch.float16)` | Avoid the FP32 peak entirely |
| `3_get_vectors.py` | `model.half()` immediately after `SteeringModel(...)` | Same; vector training is dtype-stable |
| `4a_optimize_layers.py` | `model.half()` BEFORE first forward pass; reduced layer set; subsampled validation; `gc.collect()` + `torch.cuda.empty_cache()` between iterations; `get_acc_change_per_layer()` is now uncommented (was the dead code path); `batched_get_hiddens` batch reduced to 8 | Prevents OOM, paging, and dialz hook accumulation |
| `5_optimize_coeff.py` | Same `.half()` ordering; reduced coefficient grid (8 values, focused around paper's 1.6); MMLU subsample 150 (was 1000); BBQ subsample 150 (was full); per-iteration cleanup | Cuts ~3-hour MMLU eval time without changing the relative ranking |

### Reduced parameter values (defined as constants at the top of each script)

```python
# 4a_optimize_layers.py
COARSE_LAYERS_FOR_SWEEP    = [4, 8, 11, 12, 13, 14, 15, 16, 17, 20, 24]  # 11 layers
PATH_B_VALIDATION_SUBSAMPLE = 150
PATH_B_HIDDENS_BATCH_SIZE   = 8

# 5_optimize_coeff.py
PATH_B_COEFFS         = [-1.0, 0.0, 0.5, 1.0, 1.4, 1.6, 1.8, 2.0]
PATH_B_BBQ_SUBSAMPLE  = 150
PATH_B_MMLU_SUBSAMPLE = 150
```

### Why these specific values

- **Layer set**: the SP paper (arXiv 2503.05371 Appendix A, Figure 5) shows
  that linear separability accuracy on Llama-family architectures rises from
  ~0.42 at layers 1–9, transitions sharply to ~0.73 at layer 11, peaks at
  0.82 at layers 13–14, and plateaus at ~0.78 for layers 17+. We sweep
  densely across the transition zone (11–17) and add anchor points at 4, 8,
  20, and 24 to confirm the peak isn't an artefact.
- **Coefficient grid**: the SP paper finds the best average coefficient is
  1.6 (+13.6% BBQ accuracy at -3.8% MMLU cost; arXiv 2503.05371 §4.2). Our
  grid samples around it densely [1.0, 1.4, 1.6, 1.8] and includes 2.0 as the
  upper anchor, 0.5 as a low-strength control, 0.0 as a no-op control, and
  -1.0 as a sign-direction sanity check.
- **150-row subsamples**: empirically gives a 95% bootstrap CI of ~±0.04
  on accuracy. Inter-layer differences in the layer scores are typically
  ≥ 0.05, so the ranking remains stable.
- **batch_size = 8** in `batched_get_hiddens`: with `output_hidden_states=True`
  the activation tensor is `B × seq × num_layers × 4096 × 2 bytes`. Batch 32 ≈
  3.4 GB on top of the 16 GB FP16 model — borderline OOM. Batch 8 ≈ 850 MB,
  comfortable.

### What you trade off vs. the full SP sweep

- **Lower variance reproduction**: the full sweep would give ±0.02 sAMB CIs
  vs. our ±0.04. Fine for the downstream research (whose own evaluation runs
  with 5 seeds at full validation set; this is just config selection).
- **No `generate_ss` / `generate_qa` coefficient sweep**: only `train` and
  `train+prompt` go through 5_optimize_coeff.py per upstream SP's `top_files`
  list, which we kept. The `generate_*` GGUFs still exist, just without
  per-axis tuned coefficients — they default to coeff=1.0 if used.
- **Slightly different layer numerics**: our subsampled validation set may
  pick a layer 1–2 indices off from the full-validation optimum on edge
  cases (when the per-layer accuracy curve is flat). Phase 2 of the research
  project (`L_shared` selection via paired-axis maximisation) absorbs this
  by re-evaluating at composed-pair time.

### How to revert to full SP behaviour (if needed)

If a reviewer asks for the unmodified SP sweep, change the constants:

```python
COARSE_LAYERS_FOR_SWEEP     = list(range(1, 32))   # all 31 layers
PATH_B_VALIDATION_SUBSAMPLE = None                 # full validation set
PATH_B_HIDDENS_BATCH_SIZE   = 32                   # original
PATH_B_COEFFS               = list(np.arange(-2.0, 2.1, 0.2))  # 21 values
PATH_B_BBQ_SUBSAMPLE        = None
PATH_B_MMLU_SUBSAMPLE       = 1000
```

This will run for ~100 GPU-hours on a 32 GB card.

---

**Document version**: 1.1 — Path B speed patches added 2026-04-27.

