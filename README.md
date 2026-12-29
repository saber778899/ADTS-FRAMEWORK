# ADTS: A Framework for Astronaut Visual Body Parts Detection and Tracking in Space Stations

This is the official PyTorch implementation of **"ADTS: A Framework for Astronaut Visual Body Parts Detection and Tracking in Space Stations"** (*IEEE Transactions on Aerospace and Electronic Systems*).

## Demo

https://github.com/user-attachments/assets/122d6f0a-ac9e-40cf-b90e-9271d4ee0e70

## Framework Overview

![image](https://github.com/saber778899/ADTS-FRAMEWORK/blob/main/illustration.png)

## Installation

```bash
git clone https://github.com/saber778899/ADTS-FRAMEWORK.git
cd ADTS-FRAMEWORK
pip install -r requirements.txt

# Evaluated on NVIDIA RTX 3090 GPUs (PyTorch 1.10+ / CUDA 11.1+)
pip3 install torch==1.10.0+cu111 torchvision==0.11.1+cu111 torchaudio==0.10.0+cu111 \
  -f https://download.pytorch.org/whl/cu111/torch_stable.html
```

## Datasets

- Download the **AstroVisData** dataset and annotations: [AstroVisData](https://drive.google.com/drive/folders/1YBMUY0_h-SlYcW-00l2eHwz8g_FhRa0k?usp=drive_link), comprising:
  - **AstroBodyParts**: 9,536 images (9,032 180°-rotated-augmented training images + 504 unaugmented validation images; 63,645 instances across 7 categories).
  - **AstroMultiObj**: 8 multi-astronaut space-station tracking video sequences (17,464 frames, 19 trajectories).

## AstroDetNet Training and Testing

Place the `AstroBodyParts` dataset under `AstroDetNet/datasdc/dataset/coco`.

Process the annotations:

```bash
python AstroDetNet/tools/get_anno_HumanParts_v2.py
```

Prepare YOLOv5-style labels for body parts:

```bash
python AstroDetNet/utils/labels.py --data AstroDetNet/data/JointBP_HumanParts.yaml
```

Train **AstroDetNet-S** (or **AstroDetNet-L** by switching `--cfg` to `models/AstroDetNet-L.yaml`) using the default training configuration (`1280x1280`, batch size 16, 100 epochs):

```bash
cd AstroDetNet
python train.py --cfg models/AstroDetNet-S.yaml --data data/JointBP_HumanParts.yaml \
    --hyp data/hyp-p6.yaml --imgsz 1280 --batch-size 16 --epochs 100 \
    --workers 15 --device 0,1,2,3 --val-scales 1 --val-flips -1
```

Run single-image detection demo:

```bash
python AstroDetNet/demos/image.py
```

## AstroTracNet Training and Testing

Train the **Astronaut-Part Transformer** ReID encoder on [Market-1501](https://drive.google.com/file/d/0B8-rUzbwVRk0c054eEozWG9COHM/view?resourcekey=0-8nyl7K9_x37HlQm34MmrYQ) (40 epochs, AdamW, `lr=2e-4`, batch size 64, `K=3`):

```bash
cd AstroTracNet/astro_sort/astro
python train.py --data-dir /path/to/Market-1501 --epochs 40 --lr 0.0002 --num-parts 3
```

Run online multi-astronaut tracking (`AstroTracNet/configs/astro_sort.yaml` contains the default filter and hierarchical matching hyperparameters):

```bash
python track.py --video-path /path/to/video.mp4 \
    --weights /path/to/astrodetnet_best.pt \
    --astro-sort-weights /path/to/reid_ckpt.t7 \
    --config-astrosort AstroTracNet/configs/astro_sort.yaml \
    --imgsz 1280 --conf-thres 0.25 --iou-thres 0.45 --save-txt
```

For quantitative tracking evaluation (HOTA, MOTA, IDF1, AssA, DetA, IDSW, Frag) on `AstroMultiObj`, please refer to [TrackEval](https://github.com/JonathonLuiten/TrackEval). Place the `AstroMultiObj` ground truth in `TrackEval/data/gt/mot_challenge` and tracker outputs in `TrackEval/data/trackers/mot_challenge`.

## Acknowledgement

Our code refers to the following repositories. We thank the authors for releasing their implementations.

* [TPAMI 2024 (BPJDetPlus) - BPJDet: Extended Object Representation for Generic Body-Part Joint Detection](https://github.com/hnuzhy/BPJDet/tree/BPJDetPlus?tab=readme-ov-file)
* [TIP 2021 (Hier-RCNN & COCOHumanParts) - Hier R-CNN: Instance-level Human Parts Detection and A New Benchmark](https://github.com/soeaver/Hier-R-CNN)
* [YOLOv5 in PyTorch](https://github.com/ultralytics/yolov5)
* [ICIP 2017 - Simple Online and Realtime Tracking with a Deep Association Metric](https://github.com/nwojke/deep_sort)
* [TMM 2023 - StrongSORT: Make DeepSORT Great Again](https://github.com/dyhBUPT/StrongSORT?tab=readme-ov-file)
