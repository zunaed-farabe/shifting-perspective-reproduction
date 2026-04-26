# Shifting Perspectives — Reproduction Guide

> **Purpose**: standalone walk-through to take a fresh Windows machine to "all SP baselines reproduced for Llama-3.1-8B-Instruct" before Phase 0 of the main project begins. Treat this as a smoke-test that is independent from the research plan.

---

## 0. Hardware & software prerequisites

| Component | Required | Verify with |
|---|---|---|
| GPU | NVIDIA, ≥ 24 GB VRAM (32 GB ideal) | `nvidia-smi` |
| CUDA driver | ≥ 12.1 | `nvidia-smi` (top-right corner) |
| OS | Windows 10/11 (or WSL2) | `winver` |
| Python | 3.10 or 3.11 (avoid 3.12 — `dialz` deps occasionally lag) | `python --version` |
| System RAM | ≥ 16 GB free | Task Manager |
| Disk | ≥ 50 GB free on the drive holding `steering-perspective/` | `Get-Volume` |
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

All scripts live in `code/` and take the HF model id positionally. Run from `code/`:

```powershell
cd code

# 4.1 Preprocess BBQ → train/validate/test per axis. ~2 min, CPU only.
python 1_bbq_preprocess.py

# 4.2 Baseline (no steering) BBQ + MMLU. ~30 min on Llama-3.1-8B.
python 2_baseline_results.py meta-llama/Llama-3.1-8B-Instruct

# 4.3 Train 8 axes × 4 vector variants = 32 GGUF files. ~45 min.
python 3_get_vectors.py meta-llama/Llama-3.1-8B-Instruct

# 4.4 Layer sweep (which layer steers best per axis). ~3 hours; run overnight.
python 4a_optimize_layers.py meta-llama/Llama-3.1-8B-Instruct

# 4.5 Pick best layer per (axis, vector_type) from 4a's per-layer scores. < 1 min.
#     [Added in REPO_FIXES.md — replaces a manual notebook step in upstream SP.]
python 4d_select_best_layers.py meta-llama/Llama-3.1-8B-Instruct

# 4.6 Coefficient sweep (jointly on BBQ + MMLU). ~5 hours; run overnight.
python 5_optimize_coeff.py meta-llama/Llama-3.1-8B-Instruct

# 4.7 Distill best (layer, coeff) per axis into config CSVs. < 1 min.
python 5b_generate_config_csvs.py meta-llama/Llama-3.1-8B-Instruct
```

**Total wall-clock**: ~9 GPU-hours. Allocate one full overnight session.

> **Heads-up**: the original SP repo has four reproduction blockers (missing
> `contrastive_pairs` dict, missing best-layer aggregation script, hardcoded
> "mistral" paths). All are documented and patched in
> [`REPO_FIXES.md`](REPO_FIXES.md). The commands above assume those patches
> are applied.

---

## 5. Post-pipeline verification

Each step should leave specific artifacts. Check:

```powershell
# 5.1 Preprocessing
Get-ChildItem ..\data\bbq_train, ..\data\bbq_validate, ..\data\bbq_test |
    Group-Object Directory | Format-Table Name, Count
# Expected: ~16 files per directory (8 axes × {.json, .csv})

# 5.2 Vectors
Get-ChildItem ..\vectors\llama -Recurse -Filter *.gguf | Measure-Object
# Expected: Count = 32 (8 axes × 4 variants)

# 5.3 Layer / coeff scores
Get-ChildItem ..\data\layer_scores, ..\data\coeff_scores |
    Group-Object Directory | Format-Table Name, Count
# Expected: 8 files in each (one per axis)

# 5.4 Config CSVs
Get-ChildItem ..\data\configs -Filter *.csv | ForEach-Object {
    Write-Host "$($_.Name): $((Import-Csv $_.FullName).Count) rows"
}
# Expected: per-axis configs with at least one row each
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
| `OutOfMemoryError` during `3_get_vectors.py` | KV cache + activations + 16 GB model > VRAM | Add `model.half()` if not present; verify nothing else on the GPU (`nvidia-smi`) |
| `dialz` import error | Build tools missing | Install Visual C++ Build Tools |
| `4a_optimize_layers.py` very slow | CPU-bound batching | Confirm `model.to('cuda')` is set; check `nvidia-smi` shows util > 80% |
| sAMB numbers don't match paper | FP16 nondeterminism | Re-run with seed=42 explicit in the script; differences ≤ 0.02 are fine |
| `5_optimize_coeff.py` crashes mid-axis | Disk full from caching | Free up space; consider `del df; gc.collect()` between axes |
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

**Document version**: 1.0 — written for `repos_from_gh/shifting-perspectives/` as cloned from `arxiv:2503.05371`.
