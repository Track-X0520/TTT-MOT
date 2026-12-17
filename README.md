# TTT-MOT

Test-time training for multiple object tracking, built on [MOTIP](https://github.com/MCG-NJU/MOTIP) (CVPR 2025).

MOTIP treats tracking as in-context ID prediction. TTT-MOT keeps that tracker fixed and, at test time, updates a small temporal adapter so trajectory features stay aligned with the detections in the current clip. The same graph-alignment loss can be used while training the adapter.

![MOTIP overview](./assets/overview.png)

The figure is the MOTIP ID-prediction backbone. The TTT adapter sits on the trajectory features before they are passed to the ID decoder.

## Setup

Python 3.10+ and PyTorch 2.0+ are required. Python 3.12 and PyTorch 2.4 are the versions this code was developed with. Dataset layout is described in [docs/DATASET.md](./docs/DATASET.md). Installation details are in [docs/INSTALL.md](./docs/INSTALL.md).

```bash
conda create -n ttt-mot python=3.12
conda activate ttt-mot
conda install pytorch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 pytorch-cuda=12.1 -c pytorch -c nvidia
pip install -r requirements.txt
cd models/ops && sh make.sh
```

Place datasets under `./datasets/`. Place the DanceTrack-initialized Deformable DETR checkpoint at `./pretrains/r50_deformable_detr_coco_dancetrack.pth`. A COCO Deformable DETR checkpoint is available from the [MOTIP release](https://github.com/MCG-NJU/MOTIP/releases/download/v0.1/r50_deformable_detr_coco.pth).

## Train

```bash
accelerate launch --num_processes=1 train.py \
  --data-root ./datasets/ \
  --exp-name ttt_mot_dancetrack \
  --config-path ./configs/r50_deformable_detr_motip_dancetrack.yaml
```

`TTT_TRAIN_AUX_ENABLE: True` adds the graph-alignment loss on the TTT adapter. Checkpoints are written under `./outputs/ttt_mot_dancetrack/`.

Command-line values override the yaml only when you pass them. Dataset-specific settings live in:

- `configs/r50_deformable_detr_motip_dancetrack.yaml`
- `configs/r50_deformable_detr_motip_mot17.yaml`
- `configs/r50_deformable_detr_motip_sportsmot.yaml`

## Evaluate

```bash
accelerate launch --num_processes=1 submit_and_evaluate.py \
  --config-path ./configs/r50_deformable_detr_motip_dancetrack.yaml \
  --data-root ./datasets/ \
  --inference-model ./outputs/ttt_mot_dancetrack/checkpoint.pth \
  --outputs-dir ./outputs
```

`USE_TTT: True` selects `RuntimeTrackerTTT`. Only `ttt_adapter` is updated online. TrackEval metrics are printed when `INFERENCE_MODE` is `evaluate`.

## Method

1. `AlignBottleneck` maps trajectory and detection features into a lower dimension.
2. `TTTAdapter` mixes the low-dimensional trajectory features along time, then along channel.
3. At test time, `RuntimeTrackerTTT` steps the adapter with a graph-structure loss so the trajectory affinity matches the current detection affinity.
4. The features are lifted back into the MOTIP ID decoder.

## Acknowledgements

This code is based on [MOTIP](https://github.com/MCG-NJU/MOTIP), [Deformable DETR](https://github.com/fundamentalvision/Deformable-DETR), [MOTR](https://github.com/megvii-research/MOTR), and [TrackEval](https://github.com/JonathonLuiten/TrackEval).

## Citation

Please cite MOTIP if you use the base tracker:

```tex
@InProceedings{MOTIP,
    author    = {Gao, Ruopeng and Qi, Ji and Wang, Limin},
    title     = {Multiple Object Tracking as ID Prediction},
    booktitle = {Proceedings of the Computer Vision and Pattern Recognition Conference (CVPR)},
    month     = {June},
    year      = {2025},
    pages     = {27883-27893}
}
```
