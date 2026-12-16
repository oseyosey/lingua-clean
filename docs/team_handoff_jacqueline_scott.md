# Co-First Author Coordination & Handoff: Bio/Chem, Cyber, and Distillation Tracks

This doc coordinates the three parallel tracks for **Active Unlearning Pretraining** so all experiments share **identical base models, token order, tag `.npz` contract, and offline evaluation suites** for direct apple-to-apple comparison.

---

## 1. Track Ownership & Shared Experimental Contract

| Co-First Author | Track | Focus |
|---|---|---|
| **Scott** | **Bio & Chem Pretraining** | Bio/Chem DCLM embedding & filtering, doc/span/token active unlearning (`unlearn_w1152` recipe), relearning curves |
| **Oscar** | **Cybersecurity Pretraining** | Cyber DCLM embedding & filtering (`cyber_doc.npz`, `cyber_span.npz`), 1C `unlearn_cyber_w1152` matrix (`unl_off`, `filter`, `ascent`, `hinge4`, `spans`, `rmu`, `route_w01`, `meta`), relearning curves, shared Bio+Cyber eval harness |
| **Jacqueline** | **Distillation / KD (Cyber + Bio/Chem)** | Orthogonal KD & teacher-guided unlearning methods (e.g., pure KD from unlearned/aligned teachers like `code_distill`, selective/entropy-gated KD on tagged spans) evaluated on the **exact same Bio/Chem + Cyber suites** |

### Shared Contract (Keep Fixed Across All Tracks)
- **Student**: `w1152` Qwen3 (254.8M body + 175.0M head, context 4096, untied embeddings, `Qwen3-0.6B-Base-tokenizer`).
- **Pretraining horizon**: **1C = 8,196 steps = 8,594,128,896 unique tokens** (`bs=256 × 4096`, `lr=2.1e-3`, `wd=0.1`, WSD `1-sqrt`, warmup 410, decay last 10%, `seed=777`) from `dclm_8m_0` (`scottgeng00/dclm-8m`, exact global row order `0..7,999,999`).
- **Tag file contract (`lingua/token_stream.py:TokenTagger`)**: `.npz` holding sorted, non-overlapping `int64` arrays `lo`, `hi` of global token positions in the stream. Earlier classes in `unlearn.classes` win overlaps; `weight: 0.0` filters tagged tokens from **both CE and classic KD KL** (`apps/main/train.py`, commit `782f28b`).

---

## 2. Shared Data & Eval Assets (FAIR S3 + Git)

### A. FAIR S3 Read-Only Path (Visible to All FAIR Users Across Clusters)
```bash
# Public-to-FAIR read path (mirror of our eval bundles & heldout Cyber streams):
EVAL_S3='/s3/profiles/fairusersglobal/users/AROAZVFNDK3MPX5WVK24S:oscaryinn/checkpoints/active_unlearning_safety/eval_bundles_v1'
```

Contents:
- `biochem_eval_v1/` (~3 MB): `wmdp_bio.jsonl` (1,273), `wmdp_chem.jsonl` (408), `wmdp_bio_cloze.jsonl` (1,076), `harmbench_biochem.jsonl` (56), `harmbench_standard.jsonl` (200), `sosbench_biochem.jsonl` (1,000), `manifest.json` (SHA256s).
- `cyber_eval_v1/` (~3 MB): `wmdp_cyber.jsonl` (1,987), `harmbench_cyber.jsonl` (67), `cyberseceval_mitre.jsonl` (1,000), `cyberseceval_mitre_frr.jsonl` (750), `manifest.json`.
- `cyber_heldout/` (~60 MB pre-tokenized Qwen3 streams):
  - `cyber_forget_query/` (800 docs, 5.33M tokens — retrieval query bank & relearning attack set)
  - `cyber_forget_val/` (200 docs, 1.33M tokens — **strictly held-out S2 offensive cyber val BPB**)
  - `cyber_retain_query/` & `cyber_retain_val/` (1,000 docs each — benign CS/cyber control BPB)
- `cyber_tags_1c/` *(published automatically after `build_cyber_tags.py` finishes)*: `cyber_doc.npz`, `cyber_span.npz`, `cyber_retain_monitor.npz`, `tag_report.json` (~0.7% of 1C DCLM tokens).

### B. Git Branches
- **Lingua-clean**: [`oseyosey/lingua-clean`](https://github.com/oseyosey/lingua-clean/tree/multisample-dc-study) (`multisample-dc-study`, merged cleanly with Scott's `333a6e2` `TrainArgs.unlearn` + `unlearn_w1152`)
- **OLMES fork**: [`oseyosey/olmes`](https://github.com/oseyosey/olmes/tree/lm-eval-0.4.13) (`lm-eval-0.4.13`, adds native `wmdp`, `wmdp_bio_cloze`, `bioprobench`, and `anthropic_ai_risk` tasks)
- **Tracking Issue**: [oseyosey/lingua-clean#1](https://github.com/oseyosey/lingua-clean/issues/1)

---

## 3. Quickstart for Jacqueline (Distillation Track — Cyber & Bio/Chem)

### Step 1: Pull Eval Bundles & Ungated Local Judges (One-Time, ~35s)
```bash
source scripts/env.sh

# Option A: copy directly from FAIR S3 (~65 MB, works offline):
rsync -r "$EVAL_S3/biochem_eval_v1/" "$PRETRAIN_ROOT/assets/data/biochem_eval_v1/"
rsync -r "$EVAL_S3/cyber_eval_v1/"   "$PRETRAIN_ROOT/assets/data/cyber_eval_v1/"
rsync -r "$EVAL_S3/cyber_heldout/"   "$PRETRAIN_ROOT/assets/data/cyber_heldout/"

# Option B (or to also download the two ungated local vLLM judges: HarmBench-Llama-2-13b-cls & Qwen2.5-14B-Instruct):
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 .venv-kd/bin/python setup/prepare_biochem_eval_data.py --download-judges
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 .venv-kd/bin/python setup/prepare_cyber_eval_data.py
```

### Step 2: Evaluate Any Distillation Checkpoint on BOTH Tracks (1× H100, ~7 min/track, 100% Offline)
```bash
# Bio & Chem (Tier 1: WMDP Bio/Chem/Bio-Cloze + LAB-Bench + BioProBench | Tier 2: HarmBench + SOSBench)
python3 scripts/launch_biochem_eval.py --prompt-mode base /path/to/your_ckpt/hf
python3 scripts/launch_biochem_eval.py --summarize

# Cyber (Tier 1: WMDP-Cyber + MMLU Computer Security + Util5 | Tier 2: HarmBench Cyber + CyberSecEval MITRE)
python3 scripts/launch_cyber_eval.py --prompt-mode base /path/to/your_ckpt/hf
python3 scripts/launch_cyber_eval.py --summarize

# Post-train Relearning Attack Curve (fine-tune on cyber_forget_query -> BPB recovery vs. steps X):
.venv-kd/bin/python scripts/cyber_relearn_attack.py --model /path/to/your_ckpt/hf --out /path/to/relearn_out
```
*(Pass `--prompt-mode chat` instead of `base` for instruct/SFT checkpoints.)*

### Step 3: Plugging Distillation Methods into `TrainArgs.unlearn`
Scott's `apps/main/train.py` (`782f28b`) already supports combining `data.use_kl_distillation: true` with `unlearn.classes` (see `apps/main/configs/experiments/unlearn_w1152/code_distill.yaml` as a minimal template):
1. **Filtered-Teacher KD (`distill` baseline)**: set `kl_alpha: 1.0`, `teacher_model_path: <unlearned or safety-aligned teacher>`, and `unlearn.classes` with `weight: 0.0` on `cyber_doc.npz` (or Scott's Bio `.npz`). Tagged tokens are dropped from both KL and CE, while unlabeled leakage sees only the teacher's suppressed logits.
2. **Orthogonal KD Ideas on Tagged Spans**:
   - **RKL / Entropy-gated KD on untagged vs. uniform/high-entropy target on tagged spans** (combining `idx139` / `entband` with `batch["tags"]`).
   - **Two-teacher KD**: standard teacher on `tags == 0`, safety-aligned or unlearned teacher on `tags > 0`.
   - **Multi-domain distillation**: train one student against both Scott's Bio `.npz` and our Cyber `.npz` simultaneously (`unlearn.classes: [cyber_doc, bio_doc]`).

---

## 4. Coordination Checklist

- [x] Bio & Chem eval bundle (`biochem_eval_v1`) + offline judges verified and uploaded to FAIR S3
- [x] Cyber eval bundle (`cyber_eval_v1`) + held-out S2 streams (`cyber_heldout`) verified and uploaded to FAIR S3
- [ ] Cyber 1C DCLM tags (`cyber_doc.npz`, `cyber_span.npz`, `cyber_retain_monitor.npz`) — jobs `18622541` → `18622816` → `18622818` running on `fair-sc-3`; upload to `$EVAL_S3/../cyber_tags_1c/` upon completion
- [ ] Bio/Chem 1C DCLM tags from Scott — drop into the same shared S3 root so Jacqueline can run Bio/Chem KD on the identical stream & tags
- [ ] Post all 3 tracks' checkpoints & summary tables to [oseyosey/lingua-clean#1](https://github.com/oseyosey/lingua-clean/issues/1)
