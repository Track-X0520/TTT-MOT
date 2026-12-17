# TTT-MOT

Test-time training for multiple object tracking. A Deformable DETR detects objects in each frame. A trajectory model and ID decoder assign identities. During inference, the TTT adapter (T-MLP then C-MLP) is the only module updated, using a graph alignment loss between detections and tracklets.

![TTT-MOT architecture](./assets/architecture.png)

## Setup

Python 3.12 and PyTorch 2.4. Dataset layout: [docs/DATASET.md](./docs/DATASET.md). Install notes: [docs/INSTALL.md](./docs/INSTALL.md).

```bash
conda create -n ttt-mot python=3.12
conda activate ttt-mot
conda install pytorch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 pytorch-cuda=12.1 -c pytorch -c nvidia
pip install -r requirements.txt
cd models/ops && sh make.sh
```

Put datasets in `./datasets/`. Put the detector initialization at `./pretrains/r50_deformable_detr_coco_dancetrack.pth`.

## Train

DanceTrack checkpoints are saved as `./outputs/checkpoint_{epoch}.pth`.

```bash
accelerate launch --num_processes=1 train.py \
  --data-root ./datasets/ \
  --config-path ./configs/r50_deformable_detr_motip_dancetrack.yaml
```

`TTT_TRAIN_AUX_ENABLE: True` adds the graph loss `L_graph = MSE(G_D, G_Q)` while training. Other configs:

- `configs/r50_deformable_detr_motip_mot17.yaml`
- `configs/r50_deformable_detr_motip_sportsmot.yaml`

## Evaluate

```bash
accelerate launch --num_processes=1 submit_and_evaluate.py \
  --config-path ./configs/r50_deformable_detr_motip_dancetrack.yaml \
  --data-root ./datasets/ \
  --inference-model ./outputs/checkpoint_9.pth \
  --outputs-dir ./outputs
```

`USE_TTT: True` turns on the test-time adapter update. `INFERENCE_MODE: evaluate` reports HOTA, MOTA, and IDF1.
