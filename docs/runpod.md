# Training on a RunPod pod

Only `train`, `heads` and `federated` need a GPU. Data preparation runs on the laptop, and the images are uploaded
once.

1. Locally: `python3 -m nutrition5k prepare --full`, then `tar -cf data-full-overhead.tar data`.
2. On RunPod, create a network volume and a Secure Cloud GPU pod with the official PyTorch template in the same data
   center, with at least 8 vCPUs (they decode the images). To use W&B, store your key as a RunPod secret and set the
   pod environment variable `WANDB_API_KEY` to `{{ RUNPOD_SECRET_<secret name> }}`.
3. Upload the data: `runpodctl send data-full-overhead.tar` on the laptop, and `runpodctl receive <code>` inside
   `/workspace/nutrition5k/` on the pod.
4. Open `notebooks/<family>/experiments.ipynb` on the pod (VS Code Remote-SSH or the pod's JupyterLab). It clones
   this repository to `/root/`, extracts the `.tar` to the pod's local disk and links `outputs/` to
   `/workspace/nutrition5k/outputs`. Long runs can also be launched with the same `python -m nutrition5k train ...`
   command inside `tmux`.
5. After each stage, copy the results to the laptop and stop the pod: `tar -cf outputs.tar --exclude=last.pt
   outputs/` and `runpodctl send outputs.tar` on the pod, `runpodctl receive <code>` and `tar -xf outputs.tar` in
   this directory locally.

## Unattended phases

The later notebooks (`training_extras`, `unified`, `federated`) are split into phases, and each folder has a
`run_phase.sh` that executes one phase of its `experiments.ipynb` and then lets the pod stop itself:

```bash
nohup bash notebooks/federated/run_phase.sh <phase> <max hours> [one|two] > /dev/null 2>&1 &
```

A watchdog stops the pod if the phase is still running after `<max hours>`, and the pod stops 30 minutes after the
phase ends unless another one has started. Logs, exit codes and the executed notebooks go to
`/workspace/nutrition5k/executed/<folder>/` on the volume. The header of
`notebooks/training_extras/run_phase.sh` documents the options.

## Starting a pod from the web terminal

Paste these commands in the pod's web terminal (Connect > Web Terminal) once the pod is running. They do the same
as the setup cells of `notebooks/mobilenet/experiments.ipynb`, so the notebook is optional:

```bash
# Repository on the pod's local disk, with the training extra.
git clone https://github.com/victorabellotorres/thesis-multimodal-health-ai.git /root/thesis-multimodal-health-ai
cd /root/thesis-multimodal-health-ai
pip install --break-system-packages -e .[train]  # the image's Python is "externally managed" (PEP 668)

# Results on the volume; images extracted to the local disk.
mkdir -p /workspace/nutrition5k/outputs
ln -s /workspace/nutrition5k/outputs outputs
tar -xf /workspace/nutrition5k/data-full-overhead.tar
python -m nutrition5k check --full

# Long run that survives a closed terminal.
tmux new -s train
python -m nutrition5k train --backbone v2 --augment d4 --schedule cosine --epochs 80 --full
```

On a pod that already has the repository, update it instead of cloning:
`git -C /root/thesis-multimodal-health-ai pull --ff-only`. A new pod loses `/root/`, so run the block again (the
`outputs` link and the volume data persist). Reattach to a running session with `tmux attach -t train`.

## Versions

PyTorch and CUDA come from the RunPod template, not from this repository. Every run records its GPU, its torch and
timm versions and the git commit it ran from in `config.json`. The six finalists ran with PyTorch 2.8.0 (CUDA 12.8)
and timm 1.0.30, and DINOv2-L with timm 1.0.31. `requirements-log.txt` is a full `pip freeze` with those versions.

## Side-angle runs

Until 2026-10-30 the project trained on side-angle video frames. Those runs are not comparable with the overhead
ones and are kept out of Git, in the ignored `antiguo/` folder of the laptop: `antiguo/data/`, `antiguo/outputs/`
and `antiguo/data-{full,pilot}-complete.tar`. They were deleted from the volume when `data-full-overhead.tar` was
uploaded.
