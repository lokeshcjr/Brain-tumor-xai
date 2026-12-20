# Do brain-tumour classifiers look at the tumour?

Code for a patient-wise study of **heatmap localization** in brain-tumour MRI classifiers on the public Figshare
dataset of Cheng et al. (3,064 T1-weighted contrast-enhanced slices, 233 patients, three tumour types, expert tumour masks).

> Working title and author details are placeholders: Chennampalli Lokesh, MTech(Artificial Intelligence \& Machine Learning), Rajiv Gandhi university of Knowledge technologies, programmingaspirantom@gmail.com .

## What this repository contains

1. A leakage-safe evaluation protocol: **patient-level stratified 5-fold cross-validation** with a verified split.
2. A controlled 2x2 comparison (classification only vs. classification + segmentation, with and without augmentation)
trained with **one identical recipe**.
3. Heatmap evaluation against the true tumour mask (pointing game, share of heat inside the tumour, area-matched Dice),
with a trivial **"always look at the centre"** baseline, plus an **erase-the-tumour** test and a **keep-only-the-tumour** test.
4. Two proposed variants: **`mt\\\\\\\\\\\\\\\_gate`** (tumour-gated pooling) and **`mt\\\\\\\\\\\\\\\_camloss`** (evidence loss).
5. Patient-level bootstrap statistics, figure scripts, and an **overlap audit of the BRISC dataset** against Cheng's data.

## Results at a glance

Numbers are from the runs in `results/` (95% confidence intervals from a bootstrap over the 233 patients; seed 42, and
seed 43 for `cls\\\\\\\\\\\\\\\_aug`, `mt\\\\\\\\\\\\\\\_aug`, `mt\\\\\\\\\\\\\\\_gate`, `mt\\\\\\\\\\\\\\\_camloss`; the two no-augmentation variants have seed 42 only).

|Variant|Slice accuracy|Pointing, all tumours|Pointing, pituitary|Erase-test gap, all|Erase-test gap, pituitary|
|-|-|-|-|-|-|
|(centre guess)|n/a|0.235|0.327|n/a|n/a|
|`cls\\\\\\\\\\\\\\\_noaug` classifier|0.945 \[0.924, 0.963]|0.228|0.017|0.107|-0.033|
|`cls\\\\\\\\\\\\\\\_aug` classifier + augmentation|0.932 \[0.909, 0.952]|0.247|0.014|0.115|-0.050|
|`mt\\\\\\\\\\\\\\\_noaug` multi-task|0.931 \[0.905, 0.954]|0.230|0.020|0.102|-0.043|
|`mt\\\\\\\\\\\\\\\_aug` multi-task + augmentation|0.938 \[0.916, 0.956]|0.250|0.022|0.122|-0.041|
|`mt\\\\\\\\\\\\\\\_camloss` evidence loss|0.940 \[0.919, 0.958]|0.580|0.558|0.151|-0.034|
|`mt\\\\\\\\\\\\\\\_gate` tumour-gated|0.932 \[0.912, 0.950]|0.745|0.705|0.218|+0.171|

*Pointing* = share of slices where the hottest pixel of the class activation map lies inside the (4 px grown) tumour.
*Erase-test gap* = share of correct predictions that change when the tumour is erased, minus the same for an equal-size
patch elsewhere; a negative value means erasing the tumour changes the answer *less* than erasing a random patch.

Main findings (see `results/` for all tables and confidence intervals):

* No variant is reliably more accurate than another at slice level (every paired slice-level accuracy difference has a confidence
interval containing 0). One patient-level difference, `mt\\\\\\\\\\\\\\\_camloss` vs. `mt\\\\\\\\\\\\\\\_aug` (+2.8 points, p = 0.018), is suggestive only: it is
one of about eight uncorrected comparisons and has no slice-level counterpart.
* Standard and multi-task heatmaps are not distinguishable from a centre guess in pointing overall (their share of heat on the tumour is
modestly higher), and on pituitary tumours their pointing is far below the centre guess; erasing a pituitary tumour does not change
those models' predictions.
* `mt\\\\\\\\\\\\\\\_gate` is the only variant whose heatmap lands on the tumour **and** whose decisions depend on it.
* `mt\\\\\\\\\\\\\\\_camloss` moves the heatmap onto the tumour when it produces one, but about 20% of its maps are empty (no positive evidence for
the predicted class; `src/empty\\\\\\\\\\\\\\\_map\\\\\\\\\\\\\\\_check.py`) and its decisions barely depend on the tumour.
* Limitations: 2D slices from a single public dataset, two seeds at most, and no verified independent external test set (see below).

## Repository layout

```
src/        all code (run from inside src/)
splits/     splits.csv: patient-wise folds (copy from data/processed/ after running prepare\\\\\\\\\\\\\\\_data.py)
results/    statistics tables written by stats\\\\\\\\\\\\\\\_report.py (copy from runs/stats/)
figures/    paper figures written by make\\\\\\\\\\\\\\\_figures.py
requirements.txt, , CITATION.cff
```

|Script|Purpose|
|-|-|
|`download\\\\\\\\\\\\\\\_data.py`, `verify\\\\\\\\\\\\\\\_data.py`|download the dataset from Figshare, unzip, check 3,064 `.mat` files|
|`prepare\\\\\\\\\\\\\\\_data.py`|`.mat` to 224x224 arrays, quality checks, patient-level 5-fold splits|
|`common.py`|data loading, models, losses, evaluation|
|`train.py`|train one run (variant, fold, seed)|
|`run\\\\\\\\\\\\\\\_all.sh`, `run\\\\\\\\\\\\\\\_new.sh`, `run\\\\\\\\\\\\\\\_seed2.sh`|the full set of runs|
|`aggregate.py`|accuracy tables across runs|
|`explain\\\\\\\\\\\\\\\_eval.py`|heatmap localization vs. the true mask, with centre and random baselines|
|`deletion\\\\\\\\\\\\\\\_test.py`, `sufficiency\\\\\\\\\\\\\\\_test.py`|erase-the-tumour and keep-only-the-tumour tests|
|`empty\\\\\\\\\\\\\\\_map\\\\\\\\\\\\\\\_check.py`|how often a class activation map is empty|
|`stats\\\\\\\\\\\\\\\_report.py`|patient-level bootstrap confidence intervals and paired differences|
|`make\\\\\\\\\\\\\\\_figures.py`|figures|
|`external\\\\\\\\\\\\\\\_audit.py`, `audit\\\\\\\\\\\\\\\_summary.py`|BRISC overlap audit (see below)|

## Environment

Python 3.11, TensorFlow 2.22.0 with CUDA via `pip install "tensorflow\\\\\\\\\\\\\\\[and-cuda]"`, Ubuntu under WSL2, NVIDIA RTX 3050
Laptop GPU (4 GB; TensorFlow used about 1.7 GB). Mixed precision (`--mixed`) and batch size 4 were needed to fit.
XLA is switched off in `common.py` because its mixed-precision check rejects one gradient of the decoder on this setup.

```bash
python3.11 -m venv \\\\\\\\\\\\\\\~/venvs/brainxai \\\\\\\\\\\\\\\&\\\\\\\\\\\\\\\& source \\\\\\\\\\\\\\\~/venvs/brainxai/bin/activate    # or a conda env with Python 3.11
pip install -r requirements.txt
```

Seeds are fixed (`tf.keras.utils.set\\\\\\\\\\\\\\\_random\\\\\\\\\\\\\\\_seed`), but GPU kernels are not bit-wise deterministic, so a rerun can differ
slightly from the reported numbers.

## Data

The dataset is **not** redistributed here. Download it from Figshare (DOI 10.6084/m9.figshare.1512427) and **check its
licence and citation request on that page** (cite the dataset authors as the page asks). `download\\\\\\\\\\\\\\\_data.py` fetches it through
the Figshare API. On the authoring machine the file server answered 403 to Python's `urllib`; the script then tries `curl`/`wget`
(this fallback was not verified), and if that also fails, download the zip files in a browser, put them in
`\\\\\\\\\\\\\\\~/brain\\\\\\\\\\\\\\\_tumor\\\\\\\\\\\\\\\_xai/data/raw/` and run `verify\\\\\\\\\\\\\\\_data.py`.

`splits/splits.csv` contains only sample ids (the `.mat` file names), the dataset's own patient ids, labels and the fold
assignment, so the exact folds can be recreated.

## Reproducing the results

All paths are under `\\\\\\\\\\\\\\\~/brain\\\\\\\\\\\\\\\_tumor\\\\\\\\\\\\\\\_xai/`. Times are for the RTX 3050 laptop GPU.

```bash
cd src
python download\\\\\\\\\\\\\\\_data.py          # or download in a browser, see above          (minutes)
python verify\\\\\\\\\\\\\\\_data.py            # expect: 3064 slice .mat files
python prepare\\\\\\\\\\\\\\\_data.py           # writes data/processed/{dataset\\\\\\\\\\\\\\\_224.npz, splits.csv, qc\\\\\\\\\\\\\\\_report.json}   (2 min)
bash run\\\\\\\\\\\\\\\_all.sh                  # 20 runs: cls\\\\\\\\\\\\\\\_noaug, cls\\\\\\\\\\\\\\\_aug, mt\\\\\\\\\\\\\\\_noaug, mt\\\\\\\\\\\\\\\_aug x 5 folds               (about 8 h)
bash run\\\\\\\\\\\\\\\_new.sh                  # 10 runs: mt\\\\\\\\\\\\\\\_gate, mt\\\\\\\\\\\\\\\_camloss x 5 folds                                (about 6-7 h, estimated)
bash run\\\\\\\\\\\\\\\_seed2.sh                # 20 runs, seed 43                                                      (about 10 h)
python aggregate.py
python explain\\\\\\\\\\\\\\\_eval.py --batch 4
python deletion\\\\\\\\\\\\\\\_test.py --batch 4
python sufficiency\\\\\\\\\\\\\\\_test.py --batch 4
python empty\\\\\\\\\\\\\\\_map\\\\\\\\\\\\\\\_check.py --folds 0 1 2 3 4 --seed 42
python stats\\\\\\\\\\\\\\\_report.py           # tables in runs/stats/
python make\\\\\\\\\\\\\\\_figures.py           # figures in figures/
```

Training runs write their results to `runs/<variant>\\\\\\\\\\\\\\\_f<fold>\\\\\\\\\\\\\\\_s<seed>/`; finished runs are skipped on restart.
Smoke test for any variant: `python train.py --variant mt\\\\\\\\\\\\\\\_gate --fold 0 --seed 42 --batch 4 --mixed --limit 32 --epochs1 1 --epochs2 1`
(delete the resulting run folder afterwards).

## Trained weights

Weight files (about 0.4-0.5 GB each) are not stored in git. **\[Add the Zenodo DOI here after upload.]**

## Overlap audit of the BRISC dataset

We wanted an external test set and examined BRISC (Zenodo record 17524350), which says it was built from a Kaggle collection that
aggregates Cheng's dataset. `external\\\\\\\\\\\\\\\_audit.py` matches every BRISC tumour image against the 3,064 Cheng slices used here
(correlation of fine-detail maps, tolerant to mirroring, shifts, zooms of -20% to +24%, brightness and JPEG compression; it is calibrated
on Cheng slices from *different* patients, whose best match never exceeded 0.895). Result for the 4,793 BRISC tumour images:

* 4,532 (94.6%) match a Cheng slice at correlation >= 0.99 (none between 0.80 and 0.99); the other 261 (246 meningioma, 15 pituitary,
no glioma) have best correlations of at most 0.792.
* The matches cover 2,873 of the 3,064 Cheng slices (93.8%); 1,598 Cheng slices occur twice in BRISC and 2,866 matched images are
left-right mirrored versions.
* BRISC labels agree with the matching Cheng slice's label in 99.9% of cases (4 of 4,532 differ).

We therefore did not use BRISC as an external test set. The audit has limits: it cannot detect rotations or crops beyond the ranges
above, we did not verify the origin of the 261 unmatched images, and the findings have not been confirmed by the BRISC authors.
`audit\\\\\\\\\\\\\\\_summary.py` also reports how many matched BRISC test images have a copy of the same Cheng slice in BRISC train.

## Development note

Parts of the code and text were developed with the assistance of an AI model (Claude, Anthropic). All experiments were run and checked by the authors.

## Citation

See `CITATION.cff`. **\[Add the paper reference and the Zenodo DOI after publication.]**

