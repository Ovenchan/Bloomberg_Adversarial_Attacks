# A controlled comparison of explanation-based and representation-based adversarial detection

Yunxuan Chen, Ying Jin, and Cara Zhu · Columbia University · IEOR 4742

[Research proposal](Research%20Proposal.md) · [Research plan](PLAN.md) · [All results](All_Results.md) · [Matched Grad-CAM comparison](All_Results.md#4-grad-cam-vit-and-matched-comparisons)

Can a detector recognize successful attacks it has never seen without flagging ordinary image noise? We compare three ways of describing a single image, then ask whether training on several attacks improves transfer when the training set size stays fixed.

| Feature family | What the detector sees | What the comparison tests |
| --- | --- | --- |
| ResNet-50 explanations | Grad-CAM, SLICE and BELIEF maps on a 14 × 14 grid, with positive and signed variants for the latter two | Whether the location and sign of class evidence reveal manipulation |
| Frozen representations | ResNet-50 pooled features, DINOv2 ViT-S/14, DINOv3 ViT-S/16 and ConvNeXt-B embeddings | Whether the attacked model or an independent encoder carries a more transferable signal |
| Grad-CAM-ViT extension | A 14 × 14 map from DINOv3 ViT-S/16 with a dataset-specific ten-class head | Whether explaining the ViT helps compared with CNN Grad-CAM and the ViT's own embedding |

**Main result.** At the 5% clean calibration target, matched CNN Grad-CAM caught 235/317 successful PGD attacks on Imagenette and 190/319 on CIFAR-10. Grad-CAM-ViT caught 9/317 and 26/319. The ViT embedding caught 92.7% and 93.7%, but also flagged 83% and 98% of benign images with Gaussian noise at 8/255. The [full comparison](All_Results.md#4-grad-cam-vit-and-matched-comparisons) includes other attacks, uncertainty, explanation quality and cost.

## Check the saved results first

From the project root, run these read-only commands with Python 3.12 and the saved `results/` tree. No GPU or image tensors are needed for these summaries.

```bash
python -X utf8 scripts/summarize_dinov3_slice_results.py
python -X utf8 scripts/summarize_gradcam_vit.py
```

The first prints the representation, classifier and SLICE comparisons. It can omit missing runs, so check the [artifact index](#trace-the-report-to-the-outputs) for completeness. The second prints the ten numerical tables in Section 4 and checks the attack denominators. **`All_Results.md` is a curated report.** Neither script rebuilds its prose, links or every earlier table. Keep it as the reference when comparing a rerun.

For the earlier explanation tables, run this in Bash. It prints the test attack counts, Stage 1 results, noise controls and held-out Stage 2 rows directly from the three study directories. The values here are unrounded fractions.

```bash
python -X utf8 - <<'PY'
import csv
from pathlib import Path

for study in ("slice_belief_fixed1000", "slice_belief_cifar10_native32_fixed1000",
              "slice_tuned_cifar10_native32"):
    tables = Path("results", study, "tables")
    for name in ("asr", "stage1_detection", "stage1_noise", "stage2_summary"):
        path = tables / (name + ".csv")
        print("\n", path)
        with path.open(newline="", encoding="utf-8") as f:
            rows = csv.DictReader(f)
            print(*rows.fieldnames, sep="\t")
            for row in rows:
                if row.get("partition", "test") == "test" and row.get("is_holdout", "True") == "True":
                    print(*row.values(), sep="\t")
PY
```

## What counts as a comparable run?

The fixed-1,000 YAML files implement the completed study. The proposal and plan also describe earlier targets. The older numbered experiments and `run_all.ps1` use different protocols.

- **Sources.** Seed 42 selects 100 images per class from Imagenette validation or the official CIFAR-10 test split. Assign 350 sources to detector training, 100 to development, 200 to clean calibration and 350 to testing. All variants of a source stay together. A detector sees one image at inference.
- **Target.** All attacks target a frozen ResNet-50. Imagenette uses the ImageNet-1K V2 classifier with a 224-pixel crop. CIFAR-10 uses a linear head fitted on the official training set. Attack and add noise at 32 × 32 before bilinear upsampling to 224 × 224. The independent observers never define attack success.
- **Perturbations.** PGD and APGD use 20 steps and an 8/255 infinity-norm budget. FGSM uses 8/255 at test time only. CW uses its own L2 objective. The patch covers 48 × 48 pixels on Imagenette or 7 × 7 on CIFAR-10. Each noise control uses the same 100 test sources, with Gaussian standard deviations 2, 4 or 8 divided by 255, or uniform noise bounded by 8/255.
- **Stage 1.** Fit a separate logistic regression per feature type on clean and successful PGD examples. Standardize on training data, select `C` by development AUC and freeze thresholds on clean calibration data at 1% and 5% target FPR. Repeat with CW as a separate diagnostic.
- **Stage 2.** Hold out CW, patch or APGD in turn. Restrict both arms to the same training sources where all permitted attacks succeed. Compare PGD alone with one attack per source from the permitted mixture. Report seeds 42, 123 and 2026 separately and as mean ± SD. The 2,000 paired bootstrap resamples for the gain use seed 42.
- **Interpretation.** ASR is successes per originally correct source. TPR is detections per successful attack. Undetected risk is missed successes per originally correct source. Clean FPR uses all 350 clean test images and can differ from the calibration target. These are non-adaptive attacks. On Imagenette, a prediction outside the ten selected classes can itself signal an attack. Tuned SLICE saw development attacks including CW and patch, so its holdouts apply to detector fitting only.

### Keep the two native-32 CIFAR-10 runs separate

This workspace contains six of the original 21 CIFAR-10 image blocks. The regenerated run reused those six and rebuilt the other 15. Across 4,950 variant rows, 25 success flags changed, all for CW or patch. Use the following saved **test counts** to identify the evidence behind a comparison.

| Corpus | Eligible | PGD | APGD | CW | Patch | FGSM | Report sections |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Imagenette fixed-1,000 | 317 | 317 | 317 | 316 | 203 | 107 | Sections 1–4, Imagenette rows |
| CIFAR-10 original | 319 | 319 | 319 | 248 | 297 | 238 | Sections 1.5, 2.6 original methods, 3.7 |
| CIFAR-10 regenerated | 319 | 319 | 319 | 251 | 297 | 238 | Sections 1.6, 2.6 tuned SLICE, 3.8, 4 |

Use the CNN rerun **within Section 4** for matched comparisons with Grad-CAM-ViT. The earlier Imagenette CNN run in Section 2.2 and the original CIFAR-10 run in Section 2.6 are separate measurements. Even equal success counts do not establish identical images. Check the [regeneration audit](results/cifar10_native32_regen_corpus/corpus_regeneration_report.json) and tensor hashes.

## Reproduce the experiments

Run steps 1–5 in order in **one Bash session** (Git Bash on Windows). Use a separate working copy with the complete source, configs, scripts and tests, starting with empty `results/` and `data/processed/` directories. Keep the saved project for comparison. The working copy includes untracked scripts and ignored data, so a Git-only checkout can be incomplete. Check for the [extension driver](scripts/reproduce_dinov3_slice.sh), [tuning code](scripts/tune_slice_native32.py) and [ViT experiment](experiments/gradcam_vit.py) before starting.

These commands reproduce the protocol on CUDA. **Exact historical replay requires the original tensors, metadata and classifier checkpoint.** A fresh run can differ across hardware or library versions. To work from transferred files instead, see [archived inputs](#using-archived-inputs).

### 1. Prepare Python, weights and data

Use Python 3.12 and an NVIDIA GPU with a compatible driver. The commands use the [corpus environment](requirements-corpus.txt) plus `timm` for DINOv3. Keep it separate from the older `requirements.txt` environment.

```bash
set -e
export PYTHONUTF8=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m venv .venv-corpus
if [ -f .venv-corpus/Scripts/activate ]; then
  source .venv-corpus/Scripts/activate
else
  source .venv-corpus/bin/activate
fi
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-corpus.txt timm==1.0.31
python -c "import torch, torchvision, timm; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
python -m pytest -q tests
```

Allow network access for the first downloads or supply cached torchvision ResNet-50 V2, Torch Hub DINOv2 and Hugging Face/timm DINOv3 weights. The experiment loaders expect extracted datasets. This downloads both CIFAR-10 splits and full-resolution Imagenette, including the training images for the classifier heads.

```bash
mkdir -p data/raw
python - <<'PY'
from pathlib import Path
from torchvision.datasets import CIFAR10, Imagenette
CIFAR10("data/raw", train=True, download=True)
if not Path("data/raw/imagenette2").exists():
    Imagenette("data/raw", split="val", size="full", download=True)
for split in ("train", "val"):
    Imagenette("data/raw", split=split, size="full", download=False)
CIFAR10("data/raw", train=False, download=False)
PY

IN=configs/experiments/slice_belief_imagenette_fixed1000.yaml
C32=configs/experiments/slice_belief_cifar10_native32_fixed1000.yaml
ORIG=data/processed/slice_belief_cifar10_native32_fixed1000
REGEN=data/processed/slice_belief_cifar10_native32_regen
if [ ! -f data/processed/models/resnet50_cifar10_head.pt ]; then
  python -m experiments.gradcam --config configs/experiments/compare_gradcam.yaml --stage train-head
fi
```

### 2. Build the shared corpora and explanation baselines (Sections 1–2)

`--stage all` runs `manifest → corpus → segment → sigma → explain → repeats → fidelity`. The first two stages freeze source IDs, images, predictions and success masks. The rest share segmentations and perturbations for SLICE and BELIEF, compute Grad-CAM, repeat explanations five times on a 20-source panel and score deletion against random rankings.

```bash
run_explanations() {
  local cfg=$1 cw_dir=$2
  python -m experiments.slice_belief --config "$cfg" --stage all
  python -m experiments.resnet_representation --config "$cfg" --check
  python -m experiments.slice_belief_analysis --config "$cfg"
  python -m experiments.slice_belief_analysis --config "$cfg" --train-attack cw --tables-dir "$cw_dir"
}
run_explanations "$IN" results/slice_belief_fixed1000_cw_train
run_explanations "$C32" results/slice_belief_cifar10_native32_fixed1000/cw_train
```

The default analysis runs both detector stages and writes quality, noise, cost and uncertainty tables. The CW command runs Stage 1 only. `--check` checks metadata and required files for all 21 blocks. Extraction verifies tensor hashes. To resume a completed corpus, invoke only the remaining `--stage` values in order and then run the analyses. Repeating `corpus` can rewrite the metadata.

### 3. Fit ResNet-50 and DINOv2 representation detectors (Sections 3.1–3.7)

Extract each encoder once and reuse its feature bank for CW. Keep the separate DINOv2 Stage 2 directory because step 4 reads its provenance. `--prediction-policy record` logs discrepancies with the stored target predictions and preserves the original success masks.

```bash
run_representations() {
  local cfg=$1 tag=$2 pool=$3
  local dino="results/dinov2_observer_$tag"
  local base=(python -m experiments.resnet_representation --config "$cfg" --device cuda --prediction-policy record)
  "${base[@]}" --encoder resnet --stage both --output "$pool"
  "${base[@]}" --encoder resnet --stage stage1 --train-attack cw \
    --features "$pool/features" --output "results/resnet_representation_${tag}_cw_train"
  "${base[@]}" --encoder dinov2 --stage stage1 --output "$dino"
  "${base[@]}" --encoder dinov2 --stage stage2 --features "$dino/features" --output "${dino}_stage2"
  "${base[@]}" --encoder dinov2 --stage stage1 --train-attack cw \
    --features "$dino/features" --output "${dino}_cw_train"
}
run_representations "$IN" fixed1000 results/resnet_representation_fixed1000_complete
run_representations "$C32" cifar10_native32 results/resnet_representation_cifar10_native32
```

The original DINOv2 runs used Apple MPS. This CUDA run follows the same design. Compare the saved prediction audit and feature provenance before attributing small differences to a detector.

### 4. Regenerate native-32 CIFAR-10, train heads and tune SLICE (Sections 1.6, 2.6.7, 3.8–3.10)

Seed an empty regeneration directory with the same six blocks used in the transfer. The comparison script also reads `$ORIG/variants.csv` and `results/dinov2_observer_cifar10_native32_stage2/stage2_provenance.json`. If both runs use the same machine and software, the differences can be smaller than in the published transfer.

```bash
mkdir -p "$REGEN/images"
cp "$ORIG/manifest.csv" "$REGEN/"
for block in dev_cw test_apgd test_clean test_patch test_unif8 train_clean; do
  cp "$ORIG/images/$block.pt" "$REGEN/images/"
done
bash scripts/reproduce_dinov3_slice.sh corpus
python -m experiments.resnet_representation --config configs/experiments/cifar10_native32_regen.yaml --check
bash scripts/reproduce_dinov3_slice.sh heads dinov3 references imagenette
bash scripts/reproduce_dinov3_slice.sh slice_tune slice_run summary
```

- `heads` trains the two CIFAR-10 DINOv3 heads. `dinov3` evaluates both DINOv3 observers. `references` reruns ResNet and DINOv2 on the regenerated tensors.
- `imagenette` runs DINOv3 and a CUDA DINOv2 replication on Imagenette, then fits six matched BatchNorm/linear heads across **both** datasets. Keep this step after `heads` so step 5 sees the expected checkpoints.
- `slice_tune` diagnoses the blur fill, screens on 50 development sources and confirms on 100 using source-grouped folds. Check [selection.json](results/slice_tuned_cifar10_native32/tuning/selection.json) against the [frozen configuration](configs/experiments/slice_belief_cifar10_native32_tuned.yaml). The recorded choice was `s3_ks8`, blur σ = 3 pixels and Quickshift kernel size 8. Investigate any selection mismatch before proceeding.
- `slice_run` hard-links the regenerated tensors into the tuned workspace, reruns the explanation and quality stages and fits both detector stages plus the CW diagnostic. Keep both directories on one filesystem with hard-link support. Tuning and the tuned run alone took about 6 and 4.5 hours respectively on an RTX 4060 laptop.

The driver skips some outputs as soon as their file or directory exists. After an interruption, check the expected CSVs and model checkpoints before resuming. Move incomplete outputs aside in the rerun copy. Running the driver with no arguments runs step 4 after its inputs are prepared.

### 5. Compare Grad-CAM-ViT with matched CNN Grad-CAM (Section 4)

This step needs Imagenette and **tuned** CIFAR-10 images, segments and `sigma.json` plus both `data/processed/models/dinov3_vits16_{imagenette,cifar10}_head.pt` files. The smoke test checks a development batch for each model and dataset. Use a new output location at the standard path for the full run so the summarizer can find it.

```bash
python -m experiments.gradcam_vit --smoke
python -m experiments.gradcam_vit --dataset all --output results/gradcam_vit
mkdir -p tmp
python -X utf8 scripts/summarize_dinov3_slice_results.py > tmp/detection-results.txt
python -X utf8 scripts/summarize_gradcam_vit.py > tmp/matched-tables.md
```

For each input, explain the current predicted class. The ViT implementation uses `blocks[-1].norm1` and drops the CLS token and four register tokens. Both methods yield 196 features, reuse the same ResNet attack labels and query their own classifiers for the five-step deletion test.

### Using archived inputs

- **Complete saved corpus.** Restore `manifest.csv`, `variants.csv`, `corpus.json`, all 21 `images/*.pt` files and matching model weights. Run the corresponding `--check` command. Skip `manifest` and `corpus`. Run `segment`, `sigma`, `explain`, `repeats` and `fidelity` individually with `python -m experiments.slice_belief --config "$IN" --stage segment` as the pattern, then run the two analysis commands in step 2. Substitute `"$C32"` for the original CIFAR-10 run.
- **Only the six transferred CIFAR-10 blocks.** To reconstruct the later study, retain the original manifest, variants, six tensors, ResNet head and DINOv2 Stage 2 provenance at the paths in steps 1 and 4. Skip the original CIFAR-10 runs in steps 2–3 and use their saved tables for the historical rows. Complete the Imagenette steps. Start step 4 at the copy commands, or skip through `corpus` if the complete regenerated set is already installed.
- **Original CIFAR-10 audit.** The [Windows replay instructions](results/slice_belief_cifar10_native32_fixed1000/EXPERIMENT.md) cover `python -m experiments.cifar10_explanations` and `python -m scripts.validate_cifar10_explanations`. This path also requires the original representation records, segmentations and σ = 0.3, plus preserved checksums, test records and transfer archives for validation. The historical validator expects 4,282 explanations. A newly generated corpus cannot establish that archive's identity.

### Supporting runs

For the independent 900-image Imagenette replication in Section 2.5 and the fixed-1,000 PGD Stage 1 reanalysis, use the following commands. Keep these outputs separate from the main tables.

```bash
SMALL=configs/experiments/slice_belief_imagenette.yaml
python -m experiments.slice_belief --config "$SMALL" --stage all
python -m experiments.slice_belief_analysis --config "$SMALL"
python -m experiments.slice_belief_analysis --config "$IN" --tables-dir results/slice_belief_fixed1000_stage1_rerun
```

The older CIFAR-10 diagnostic in Section 1.5 perturbed images **after** upsampling. Run it separately to inspect noise sensitivity. Keep its figures out of the native-32 comparison.

```bash
C224=configs/experiments/slice_belief_cifar10_fixed1000.yaml
python -m experiments.slice_belief --config "$C224" --stage manifest
python -m experiments.slice_belief --config "$C224" --stage corpus
run_representations "$C224" cifar10_fixed1000 results/resnet_representation_cifar10_fixed1000
```

## Trace the report to the outputs

Use the two summary files from step 5 alongside the following inputs. Except for `data/processed/`, the paths below are relative to `results/`.

| Part of [All_Results.md](All_Results.md) | Where to get the numbers |
| --- | --- |
| Sections 1.1–1.6 · inputs and attacks | `data/processed/<corpus>/manifest.csv` and `variants.csv` from the project root. Use the explanation tables' `asr.csv` with `partition=test` and the [transfer audit](results/cifar10_native32_regen_corpus/). |
| Sections 2.1–2.5 · Imagenette | [Fixed-1,000 tables](results/slice_belief_fixed1000/tables/), [CW](results/slice_belief_fixed1000_cw_train/), [PGD reanalysis](results/slice_belief_fixed1000_stage1_rerun/) and `slice_belief/tables/` for the separate 900-source study. |
| Section 2.6 · CIFAR-10 | [Original](results/slice_belief_cifar10_native32_fixed1000/) and [tuned](results/slice_tuned_cifar10_native32/) runs each have `tables/` and `cw_train/`. In `tuning/` inspect `fill_diagnosis.csv`, `summary.csv`, `selection.json` and `tuned_settings.json`. |
| Sections 3.1–3.7 · pooled features and DINOv2 | Use the step 3 output folders, their `_cw_train` siblings and DINOv2 `_stage2` folders. Check `run.json` and `stage2_provenance.json` for input identity. |
| Sections 3.8–3.10 · classifiers and observers | [CIFAR-10 head metrics](results/dinov3_classifier_cifar10/), [six matched heads](results/foundation_classifier_heads/summary.csv), `dinov3_*_observer_*`, `*_native32_regen` and `dinov2_observer_imagenette_fixed1000_rerun`, including CW siblings. |
| Section 4 and opening table | [Matched runs](results/gradcam_vit/) under `<dataset>/<method>/{pgd,cw,stage2}/`. Check dataset-level `pgd_bootstrap.csv` and `cw_bootstrap.csv`, method-level `quality.csv`, `stability.csv`, `fidelity.csv` and `features/provenance.json`. Embedding rows come from step 4. |

**Read the tables consistently.** In `stage1_detection.csv` use `auc`, `tpr@0.05`, `clean_fpr@0.05` and `undetected@0.05`. The `test_roc_tpr` columns use the test ROC and answer a different question. Multiply rates by 100 for percentages. Use `stage1_noise.csv` for each benign control and `stage1_bootstrap.csv` where available for intervals.

For Stage 2, filter `stage2_summary.csv` to `is_holdout=True` and compare `mixture` with `pgd_only` for the same method and holdout. Check `stage2_per_seed.csv` and `stage2_bootstrap.csv` for variability. In CW/patch/APGD order, the recorded matched training counts were 195/320/195 on Imagenette, 289/235/221 on original CIFAR-10 and 286/234/220 on regenerated CIFAR-10.

For earlier explanation diagnostics, use `explanation_status.csv` for empty maps, `stability.csv` for repeated maps, `fidelity_summary.csv` for deletion and `cost.csv` for queries and timing. For observer prediction changes, align `features/test_*.npz` predictions to `test_clean.npz` by `source_ids` and restrict comparisons to successful test attacks using the corresponding scores. Timing depends on the device.

To refresh the report, verify counts and hashes first, then update the earlier tables from these CSVs and `tmp/detection-results.txt`. Use `tmp/matched-tables.md` for the numerical tables in Section 4 and recompute the opening comparison from those rows. Retain the corpus labels, links and interpretation with the measurements they describe.
