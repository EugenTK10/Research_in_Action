# Research_in_Action

This repository contains the code and the output of the experiments around Roboflow’s RF-DETR detector on TU/e’s Umbrella cluster: data-cleaning utilities, local training scripts, and Slurm jobs for repeatable runs. The repository embeds the upstream RF-DETR code as a git submodule (Stage 1 of the research) and an older unfinished version of a modified RF-DETR (Stage 2 of the research). 

## Cloning 
Simply clone the repo as usual, using HTTP or SSH. In order to clone the rf-detr submodule do:

```bash
cd rf-detr
git submodule sync --recursive
git submodule update --init --recursive
```

## Setup 
From the root of the project run:

```bash
bash set_up.sh
source venv_rf_detr/bin/activate
```

Moreover, in case you want to run the project from the shell, the following flags need to be enabled

```bash
# Necessary when running in the Umbrella cluster shell
module purge
module load Python/3.10.4-GCCcore-11.3.0
module load CUDA/11.8.0
source venv_rf_detr/bin/activate

# Use these in case the training is happening on a single GPU
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29500
export WORLD_SIZE=1
export RANK=0
export LOCAL_RANK=0
```

Lastly, ensure your dataset is at `$HOME/datasets` with `train/`, `valid/` , `test/` folders.

## Running Training Locally
```bash
source venv_rf_detr/bin/activate
python running_training_scripts/train_rf_detr_modified_current_commit_model.py
# or
python running_training_scripts/train_rfdetr_base_model.py
```

## Submitting Slurm Jobs

To submit a job on the Umbrella cluster, after doing the set-up, from the root of the project, use one the scripts, depending on what model you want to use. Be careful to verify what resources and paths are mentioned in the slurm job configuration and in the python file corresponding with the training procedure. 

The files created by the run will be saved in the slurm_jobs/output and any logs printed by the script while running are saved in the slurm_jobs/run_output. 

```bash
sbatch slurm_jobs/train_job_gpu_base.sh
sbatch slurm_jobs/train_job_gpu_modified_current_repo.sh
sbatch slurm_jobs/inference_job_gpu_base.sh 
```

## Observations

The repositroy includes two RF-DETR code copies (rf-detr submodule, rf-detr-old). The rf-detr submodule contains the stage 1 of the research, with the modified version of the rf-detr model with new loss functions for circles. 

The rf-detr-old represent the old version of the system, where I tried to modify the detector component to work to predict 3 outputs instead of 4. This is not finished and it is quite unusable, since I got stuck at loading the weights of the model. Since the weights were not matching the expected strucutre, it was raising an error that I couldn't solve. Future work could solve this by changing the loading function to load a new neural network with new weights that match the expected structure (not the pretrained models from RF-DETR).

## Repository Layout
- `set_up.sh` — creates `venv_rf_detr` with Python 3.10.4, CUDA 11.8 wheels, PyTorch + `requirements.txt`. Run from repo root on the cluster.
- `requirements.txt` — minimal deps: `rfdetr[metrics]==1.4.0`, `transformers<5`, `numpy` (PyTorch installed separately in `set_up.sh`).
- `data/` — dataset utilities:
  - `labelme_to_coco_json.py` converts LabelMe JSONs in `train/` to `_annotations.coco.json`.
  - `script_ensure_png_json.py` checks every pair has both `.png` and `.json`.
  - `script_dataset_selection.py` moves “depth” images out of `train/` into `extra/`.
  - `data_check.py` prints filename overlaps across `train/`, `valid/`, `test`.
  - `fix_splits.py` removes duplicate filenames across splits; moves extras to `copies/`.
  - `rebuild_coco_splits.py` rebuilds COCO JSONs after duplicates are removed.
  - `annotations/` holds reference COCO splits (`_annotations_{train,valid,test}.coco.json`).
- `running_training_scripts/` — Python entrypoints:
  - `inference_trained_models.py` - script used to run the best models obtained after fine-tunning the model
  - `train_rf_detr_modified_current_commit_model.py` (RFDETRNano, 3 epochs, 320², output → `output/rf_detr_nano_modified_current_repo_model`).
  - `train_rfdetr_base_model.py` (RFDETRMedium, 30 epochs, 640², output → `output/rfdetr_train_medium_base`).
  - `train_rfdetr_modified_model.py` (RFDETRMedium, 1 epoch, 640²; expects an alternate package path `rf-detr-not-so-old`—adjust as needed).
  - `test_deterministic.py` (RFDETRNano; quick determinism check).
  - `main_test.py` (simple inference demo; expects `data/dog.png`, saves to `test/rf_detr_out.jpg`).
  - `input_images_inference_test/` — images from the test set to check the efficiency of the model
  - `output_images_inference_test/` — images from the test set with the annotations of the model
  - `rf_detr_out_inference_example/` — sample inference outputs.
- `slurm_jobs/` — ready-to-submit batch scripts:
  - `train_job_gpu_base.sh` → runs `running_training_scripts/train_rfdetr_base_model.py`.
  - `train_job_gpu_modified.sh` → runs `train_rfdetr_modified_model.py`.
  - `train_job_gpu_modified_current_repo.sh` → runs `train_rf_detr_modified_current_commit_model.py`.
  - `run_output/` contains past `sbatch` stdout/stderr logs.
  - `output/` contains past TensorBoard logs, metrics, and results from Slurm runs.
- `rf-detr/` — git submodule of the official RF-DETR repository (latest code/docs).
- `rf-detr-old/` — older snapshot of RF-DETR kept for reference/experiments.
- `.gitmodules` — lists the `rf-detr` submodule; update with `git submodule update --init --recursive`.