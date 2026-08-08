# LocoFusion-SHL-Challenge-2026

FroST (Frozen Self-ensemble with Transduction), by team LocoFusion, recognizes
eight locomotion and transportation modes (Still, Walk, Run, Bike, Car, Bus,
Train, Subway) from 5-second, 100 Hz smartphone IMU windows, based on the
Sussex-Huawei Locomotion-Transportation Dataset.
It is a simple pipeline:

- a single frozen raw-IMU time-series foundation model, MantisV2
  (downloaded from the Hugging Face Hub, not fine-tuned);
- a multi-scale self-ensemble: each window is encoded at scales
  {128, 256, 512, 1024} plus a first-difference branch, every view is
  L2-normalized and PCA-reduced to 512 dimensions, and the five blocks are
  concatenated into a 2560-d feature;
- **one trainable linear head** (a 2560x8 multinomial logistic regression).

A test-time transduction step lifts the multi-source baseline by
+2.41 pp macro-F1 (validation OOF, 0.8499 -> 0.8740): a position-weighted
mutual-kNN graph is built over the labeled validation windows and the unlabeled
test windows on the frozen MantisV2 features, validation labels are clamped as
seeds, and the test windows are softly anchored to the linear head before a few
iterations of anchored label propagation. Moves are restricted to the L1 head's
top-3 classes so the graph cannot relabel into an implausible class. Sparse,
high-precision corrections (3.9% of windows changed, none high-confidence, 74%
of changes correct). Implementation in
[`shl/transduction.py`](shl/transduction.py).

This repository is the open-source release of FroST, our MantisV2 pipeline
used in the SHL recognition challenge 2026. By default it runs the full
L0 / L1 / L2 information-access experiment, plots the L1 and L2 confusion
matrices, dumps the per-class F1 table for all three levels, and produces a
test-set submission document with L2 test-time transduction applied.

## Repository layout

```
code/
  run.py                 # end-to-end pipeline (all three stages)
  requirements.txt
  data/                  # place the SHL 2026 data here (see data/README.md)
  shl/
    config.py            # paths and dataset constants
    data.py              # raw text-file loading + magnetometer clipping
    mantis.py            # frozen MantisV2 multi-scale self-ensemble features
    head.py              # trainable linear head (GPU multinomial logistic regression)
    cv.py                # time-block cross-validation folds
    metrics.py           # 8-class macro-F1
    transduction.py      # L2 position-weighted graph label propagation
  results/               # results, figures, and the submission file (created at run time)
```

## Setup

1. **Data.** Download the SHL Challenge 2026 dataset from
   http://www.shl-dataset.org/challenge-2026/ and place it under `data/`
   following the layout in [`data/README.md`](data/README.md).

2. **Dependencies.**
   ```bash
   pip install -r requirements.txt
   ```
   A CUDA-enabled build of PyTorch is strongly recommended. The MantisV2 weights
   are downloaded automatically from the Hugging Face Hub on first run.

## Running

```bash
python run.py            # add --device cpu to force CPU
```

`run.py` extracts the frozen features once and then runs four stages:

1. **L0 / L1 / L2 experiment.** L0 trains the head on User 1 only and evaluates
   on the held-out users (a pure cross-user generalization test); L1
   additionally trains on labeled validation frames and reports pooled
   out-of-fold macro-F1 over time-block folds; L2 then adds one test-time
   transduction step over the position-weighted mutual-kNN graph of the frozen
   features (validation labels clamped as seeds, OOF held-out fold softly
   anchored to the L1 head). Summary written to `results/L0L1L2_results.json`.
2. **Confusion matrices.** The L2 out-of-fold confusion matrix (the "full
   FroST system" view) is saved to `results/confusion_matrix.{png,pdf,json}`;
   the L1 confusion matrix is also saved as `results/confusion_matrix_L1.{...}`.
3. **Per-class report.** Per-class F1, recall, and precision for all three
   information-access levels are written to `results/perclass.json` (the data
   behind the paper's per-class figure).
4. **Test inference.** The head is retrained on all labeled trainval data, the
   test split is predicted, and the L2 test-time transduction step is applied
   over (validation + test). The smoothed submission is written to
   `results/predictions_test.txt` (92726 rows x 500 columns, comma-separated,
   labels 1..8). This stage is skipped automatically if `data/test/` is absent.

## Expected results

| Protocol | macro-F1 | gain |
|----------|----------|------|
| L0 (strict single-source)                    | 0.7488 | --- |
| L1 (multi-source supervised)                 | 0.8499 | +10.11 pp |
| L2 (L1 + test-time transduction)             | 0.8740 | +2.41 pp |

Small run-to-run variation (order 0.001) is expected from randomized SVD and
non-deterministic GPU kernels. The recipe uses mean-token aggregation; the
combined-token variant (CLS concatenated with mean) trails by roughly 0.2 pp.

## Hardware notes

End-to-end run time on an NVIDIA A100-SXM4 (40GB) is about **50 minutes**:

- Frozen MantisV2 self-ensemble feature extraction: about 14 min for the
  588k + 86k trainval windows (five views), plus about 2 min for the 93k test
  windows. The encoder is called once per batch on a (B*9, 1, L) tensor that
  stacks all nine IMU channels into the batch dimension, and the per-view
  standardize / L2-normalize / PCA pipeline runs end-to-end on the GPU (small
  d x d covariance plus `torch.linalg.eigh` for the top-K eigenvectors).
- L0 / L1 head training and pooled OOF prediction: about 25 min.
- L2 test-time transduction: GPU position posteriors (multinomial linear head),
  GPU mutual-kNN over the (val + test) feature matrix, and a few iterations of
  anchored label propagation; under 10 min on top of head training.
- About 32 GB of system RAM is recommended. Raw windows and the 2560-d feature
  matrices are held in memory; there is no intermediate disk cache.
- CPU-only execution is impractically slow. A GPU is strongly recommended.

## Notes

- Paths are resolved relative to the repository with `pathlib`, so the code
  runs unchanged on Linux, Windows, and macOS. `SHL_DATA_DIR` and
  `SHL_RESULTS_DIR` override the defaults if needed.
- Only simple preprocessing: clipping the magnetometer channels to
  their 0.5%/99.5% training quantiles, removing spikes. 
