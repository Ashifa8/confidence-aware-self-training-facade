# Confidence-Aware Self-Training for Facade Segmentation with Limited Pixel-Level Annotations

Code, results and paper for the Applied Computer Vision project at FAST-NUCES (National University of Computing and Emerging Sciences), Islamabad.

**Authors:** Ashifa Ikram (primary first author) and Shanzae Khan (secondary first author), Department of AI/DS.
**Course:** Applied Computer Vision, Dr. Muhammad Nouman Noor.

## What this project does

Dense pixel-level labels are expensive to draw, and building facades make this worse because many classes are thin and rare. We study how much unlabelled images can recover on the **CMP Facade** dataset (12 classes) when only 10%, 20% or 30% of the training images are annotated.

* A **DeepLabV3+ ResNet-50** teacher is trained on the labelled subset.
* The teacher predicts flip-averaged **pseudo-labels** on the unlabelled images.
* A student is trained on labelled and pseudo-labelled images with fixed, class-wise or confidence-weighted thresholds.
* A **regularised teacher** (EMA weights, early stopping, margin penalty, photometric augmentation) lowers over-confidence.
* A FixMatch-style variant (EMA teacher + CutMix) and five attention modules (SE, scSE, CBAM, coordinate attention, strip pooling) are also tested.
* Models trained only on CMP Facade are tested on the **Irregular Facades (IRFs)** dataset on four shared classes.

## Main results (test mIoU %, mean over 3 seeds)

| Labels | Supervised | Best self-training | Gain |
|--------|-----------:|-------------------:|-----:|
| 10%    | 43.1 | 46.9 | +3.0 |
| 20%    | 48.5 | 50.5 | +2.1 |
| 30%    | 50.2 | 51.7 | +1.5 |
| 100% (full supervision) | 55.1 | - | - |

Honest notes (also stated in the paper):

* After Holm correction the paired tests are not significant with three seeds, so the evidence is suggestive rather than conclusive.
* The attention modules gave no measurable gain (all architecture variants are within 43.6-44.1 mIoU at 10% labels).
* The confidence threshold changes final mIoU very little.
* The FixMatch-style runs, the pretraining ablation and the IRFs transfer test use one seed. The IRFs test covers only four shared classes, and the door class stays near 1-4% IoU.

All numbers in `results/` are computed from the run folders by `src/aggregate_results.py`; nothing is typed in by hand.

## Repository layout

```
src/          training, evaluation and analysis code
notebooks/    the Kaggle notebooks that ran the experiments
results/      tables (.csv and .tex) and figures (.pdf) used in the paper
paper/        paper PDF, LaTeX source and bibliography
requirements.txt
```

Main scripts in `src/`:

| File | Purpose |
|------|---------|
| `convert_masks.py` | turn the raw CMP Facade files into the format the scripts expect (class IDs 0..11, 255 = ignore) |
| `check_cmp_dataset.py` | sanity check of the raw dataset |
| `make_splits.py` | fixed train/val/test split (424/61/121) and nested 10/20/30% labelled subsets per seed |
| `datasets.py`, `utils.py` | dataset class, weak/strong augmentation, helpers |
| `models.py`, `modules.py` | DeepLabV3+ builder and optional attention modules |
| `losses.py`, `metrics.py` | class-weighted cross-entropy + Dice, margin penalty, mIoU, Dice, boundary F1, ECE |
| `train_supervised.py` | supervised training (teacher, baselines, ablations) |
| `generate_pseudo_labels.py` | pseudo-labels and their quality statistics |
| `train_semi.py` | offline self-training and the FixMatch-style variant |
| `run_experiments.py`, `run_semi.py`, `run_regularized.py` | launch whole groups of runs (resumable) |
| `cross_eval.py`, `convert_generic.py` | cross-dataset test on IRFs |
| `complexity.py` | parameters, GFLOPs and speed per variant |
| `aggregate_results.py`, `make_figures.py`, `visualize.py` | tables, statistics, figures, qualitative results |

## Setup

```bash
pip install -r requirements.txt
```

The experiments were run on Kaggle with a T4 GPU (see the notebooks). A GPU is needed for training.

## Data

Datasets are **not** included in this repository.

* **CMP Facade Database:** Tylecek and Sara, "Spatial pattern templates for recognition of objects with regular structure", GCPR 2013 (606 images, 12 classes).
* **Irregular Facades (IRFs):** Wei, Hu, Zhang and Liu, *Buildings* 14(9), 2602, 2024, https://doi.org/10.3390/buildings14092602 (used only for testing).

## Reproducing the experiments

The notebooks in `notebooks/` contain the exact commands. In short:

```bash
# 1. data and splits
python convert_masks.py /path/to/raw_cmp --out data_prepared
python make_splits.py data_prepared --out splits

# 2. supervised models (ours + coordinate attention) at 10/20/30/100% labels
python run_experiments.py --data data_prepared --splits splits --out runs \
    --group supervised --seeds 0 1 2 --iters 3000 --ratios 10 20 30 100

# 3. offline self-training with fixed and class-wise thresholds
python run_semi.py --data data_prepared --splits splits --runs runs \
    --ratios 10 20 30 --seeds 0 1 2

# 4. regularised teacher and soft-weighted student
python run_regularized.py --data data_prepared --splits splits --runs runs --student-iters 2000

# 5. architecture ablation at 10% labels
python run_experiments.py --data data_prepared --splits splits --out runs \
    --group arch --seeds 0 1 2 --iters 3000 --arch-ratio 10

# 6. tables and figures
python aggregate_results.py --runs runs --out report/tables
python make_figures.py --runs runs --out report/figures
```

Finished runs are skipped, so any command can be re-run after a session ends. Cross-dataset test on IRFs: see `notebooks/03_cross_dataset_test_irfs.ipynb` (`convert_generic.py` then `cross_eval.py`).

Check each script's options with `python <script>.py --help`.

## Paper

`paper/paper.pdf` is the IEEE-conference paper. The LaTeX source is `paper/main.tex` with `paper/references.bib`.

## Acknowledgements

The segmentation network comes from `segmentation_models_pytorch`. The methods we build on are cited in the paper.
