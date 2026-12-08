# FAIRER

This repository contains the implementation for the paper `FAIRER: False-Negative Mining with Representation-based Classifiers and
Raw-signal Priors for Multi-sensor Time Series Contrastive Learning`.

The main experiments use three public multi-sensor time-series datasets: [`SleepEDFx`](https://physionet.org/content/sleep-edfx/1.0.0/), [`UCI-HAR`](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones), and [`PAMAP2`](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring). The code pretrains in a self-supervised way, fine-tunes in a supervised way, and evaluates the fine-tuned checkpoints across folds and seeds.

Portions of this code are adapted from [TS-TCC](https://github.com/emadeldeen24/TS-TCC) and are distributed under its [MIT license](./LICENSE_TS-TCC.txt).

## Environment

Use Python 3. The core dependencies are:

```bash
pip install numpy scipy scikit-learn tqdm einops torch
```

The preprocessing scripts also use:

```bash
pip install mne matplotlib pandas
```

Install the PyTorch build that matches your CUDA/runtime environment.

## Data Layout

Training expects preprocessed subject-wise `.npy` files under a shared `DATA_ROOT`. Each subject folder must contain `data/` and `label/` subdirectories, for example:

```text
DATA_ROOT/
  SleepEDFx/
    00/data/0.npy
    00/label/0.npy
    ...
```

By default, `main_5fold.py` and `test.py` use `--data_root data`, or the `DATA_ROOT` environment variable. You can also bypass the default layout with `--dataset_path` during training or `--input_path` during evaluation.

The supported dataset names are:

```text
SleepEDFx
UCI-HAR
PAMAP2
```

## Preprocessing

If you already have the preprocessed subject-wise files, you can skip this section.

The preprocessing scripts are in `Dataset_preprocess/`:

```bash
DATA_ROOT=/path/to/DATA_ROOT \
SLEEPEDF_RAW_DIR=/path/to/raw/SleepEDFx/SleepCassette \
SLEEPEDF_OUTPUT_DIR=/path/to/DATA_ROOT/SleepEDFx \
python3 Dataset_preprocess/SleepEDFx/preprocess_sleepedf.py

DATA_ROOT=/path/to/DATA_ROOT \
UCI_HAR_RAW_DIR=/path/to/UCI_HAR_Dataset \
UCI_HAR_OUTPUT_DIR=/path/to/DATA_ROOT/UCI-HAR \
python3 Dataset_preprocess/uci_har/preprocess_har.py

DATA_ROOT=/path/to/DATA_ROOT \
PAMAP2_RAW_ROOT=/path/to/raw/PAMAP2_Dataset \
PAMAP2_OUTPUT_DIR=/path/to/DATA_ROOT/PAMAP2 \
python3 Dataset_preprocess/PAMAP2/preprocess_pamap2.py
```

After preprocessing, the generated folders should match the layout above. If your processed folder has a different name, pass the exact folder with `--dataset_path` and `--input_path`.

## Main Training

The default FAIRER setting uses:

```text
--ssl True
--use_prior True
--epochs 10
--prior_model gmm
--prior_delta_mode concat
--prior_num_random_pairs 4000
--prior_segment_len 4
--prior_fit_max_iter 200
```

By default, fine-tuning uses 10 epochs (defined inside `main_5fold.py`).

Run all folds for each main dataset. `SleepEDFx` and `UCI-HAR` use 5 folds; `PAMAP2` uses 4 folds. The training script loops over all seeds provided by `--seeds` for each fold.

The script is designed for running all folds in parallel, controlling current fold by `--current_num_fold`. To run folds in parallel, submit a job array with one task per fold (`1–5` for SleepEDFx and UCI-HAR, `1–4` for PAMAP2). In the job script, set `FOLD` to the scheduler’s array task index, such as `$SLURM_ARRAY_TASK_ID` on Slurm. For example, each SleepEDFx task runs:

```bash
FOLD=${SLURM_ARRAY_TASK_ID:?}

python main_5fold.py \
  --dataset_name SleepEDFx \
  --data_root /path/to/DATA_ROOT \
  --current_num_fold "$FOLD" \
  --model_save_path ckpt_saved/SleepEDFx
```

Each task runs its three seeds sequentially. Tasks for the same dataset can share a checkpoint directory because checkpoints are stored by seed and named by fold. Run `test.py` after all folds finish.

Checkpoints are written under:
```text
SAVE_ROOT/
  [seed]/Pretrained_Model_[num_fold].pkl
  [seed]/Finetuned_Model_[num_fold].pkl
```

## Evaluation

Evaluate all fine-tuned checkpoints for one dataset with:

```bash
python3 test.py \
  --dataset_name SleepEDFx \
  --data_root /path/to/DATA_ROOT \
  --checkpoint_path ckpt_saved/SleepEDFx \
  --checkpoint_name FAIRER
```

The script prints fold-level results, seed-level averages, and the final mean and standard deviation across seeds for balanced accuracy and Macro-F1.

To compare two checkpoint roots with paired significance tests:

```bash
python3 test.py \
  --dataset_name SleepEDFx \
  --data_root /path/to/DATA_ROOT \
  --checkpoint_path ckpt_saved/SleepEDFx \
  --checkpoint_name FAIRER \
  --baseline_checkpoint_path ckpt_saved/Baseline_SleepEDFx \
  --baseline_checkpoint_name Baseline
```
