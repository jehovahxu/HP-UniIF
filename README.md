# HP-UniIF: Hierarchical Prompt Learning for Unified Image Fusion

**AAAI 2027** &nbsp; | &nbsp; [Installation](#installation) · [Inference](#inference) · [Data](#dataset-preparation) · [Training](#training) · [Citation](#citation)

Xingxin Xu, Siqi Zhao, Yiming Sun, Xin Li, Xinjie Yao, Pengfei Zhu

HP-UniIF learns a shared backbone for visible–infrared, multi-exposure and multi-focus fusion. This release provides two **visible–infrared** applications. Choose the LLVIP model for pedestrian detection or the MSRS model for semantic segmentation. Both produce a fused RGB image.

> Trained checkpoints are pending. You can train from SD-Turbo using the steps below.

![Task Prompt Modulation (TPM), Degradation Prompt Router (DPR) and Application Prompt Bank (APB)](framework.png)

## Installation

Use Python 3.10+ and install a matching [PyTorch and torchvision](https://pytorch.org/get-started/locally/) pair. Run the commands from the repository root.

~~~bash
python -m pip install -r requirements.txt
~~~

Diffusers loads [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo) separately. For offline use, set `SD_TURBO_DIR` to a local snapshot containing `vae/`, `unet/` and `scheduler/`. A CUDA GPU is recommended.

## Inference

Pass **one Stage 3 checkpoint**. Each file contains the fusion layers, restoration controller, frozen SCEdit layers, degradation prompts and selected application adapter. The checkpoint selects the application automatically. Inference requires no teacher networks.

~~~bash
python infer.py visible.png infrared.png --weights weights/detection.pt --output outputs/detection
python infer.py visible.png infrared.png --weights weights/segmentation.pt --output outputs/segmentation
~~~

Pass aligned images of equal size, visible first, or two directories with matching filename stems. Outputs are RGB PNGs at the input resolution, blended from overlapping 512 × 512 patches. Run a separate detector or segmenter on the fused image to obtain boxes or masks.

## Dataset preparation

Use training splits only. Stages 1 and 2 sample the three fusion families equally. Under `data/`, provide at least one dataset for each family. Available datasets within a family are pooled.

| Family | Dataset | First input | Second input |
| --- | --- | --- | --- |
| Visible–infrared | LLVIP | `LLVIP/visible/train` | `LLVIP/infrared/train` |
| Visible–infrared | MSRS | `MSRS/train/vi` | `MSRS/train/ir` |
| Visible–infrared | M3FD | `M3FD/vi` | `M3FD/ir` |
| Multi-exposure | SCIE | `SCIE/oe` (overexposed) | `SCIE/ue` (underexposed) |
| Multi-focus | RealMFF | `RealMFF/imageA` | `RealMFF/imageB` |
| Multi-focus | MFI-WHU | `MFI-WHU/source_1` | `MFI-WHU/source_2` |

Match images by stem, except RealMFF pairs such as `001_A.jpg` and `001_B.jpg`. Keep each pair aligned and equally sized.

Stage 3 uses only the selected dataset, annotations and frozen teacher. For an image named `001.jpg` or `001.png`, prepare the corresponding annotation below.

| Application | Annotation under `data/` | Pretrained teacher |
| --- | --- | --- |
| Detection | `LLVIP/Annotations/001.xml`, Pascal VOC boxes named `person` | Single-class LLVIP YOLOv5 |
| Segmentation | `MSRS/train/label/001.png`, indexed mask with IDs 0–8 and ignore ID 255 | Nine-class MSRS DeepLabV3-ResNet50 |

Use trusted teacher files because these formats can contain serialized Python objects. For detection, point `--yolo-dir` to the YOLOv5 source matching your checkpoint, containing `models/yolo.py` and `utils/loss.py`. The teacher file must contain the model under `model` or `ema`. The segmentation loader accepts a state dictionary or an IF-DeepLabV3 checkpoint with a `model` entry.

## Training

1. **Stage 1 · Fusion.** Train TPM, the latent and decoder fusion layers and the output convolution. Combine family-specific fusion loss with latent MSE against a detached clean target.
2. **Stage 2 · Restoration.** Freeze Stage 1. Train the diffusion controller with latent MSE and the restoration blocks with fusion loss and 0.05 × router cross-entropy. Both stages use clean pairs or corrupt one source online with one of 11 degradations.
3. **Stage 3 · Application adaptation.** Freeze the shared backbone and train only the selected prompt and task adapters. Use the teacher loss, 0.1 × fusion loss and 0.05 × router loss on annotated visible–infrared pairs.

~~~bash
python train.py 1 --data data
python train.py 2 --data data

# LLVIP detection
python -m pip install seaborn "setuptools<81"
python train.py 3 --app detection --data data --teacher teachers/yolov5_visible.pt --yolo-dir yolov5

# MSRS segmentation
python train.py 3 --app segmentation --data data --teacher teachers/last.pth
~~~

Stages 1 and 2 write `weights/stage1.pt` and `weights/stage2.pt`. Both Stage 3 commands start independently from `stage2.pt` and write `detection.pt` or `segmentation.pt` in the same directory. Earlier stages and legacy adapter-only files cannot be passed to `infer.py`.

Training uses AdamW, batch size 1, six-step accumulation and a cosine OneCycle schedule. The default budgets are 200k, 200k and 250k optimizer updates. Each run replaces its latest model file every 1,000 updates and at completion. For a smoke test, append `--steps 1 --accumulate 1 --weights smoke` to each training command. Tests of ten steps or fewer use a fixed learning rate.

## Citation

~~~bibtex
@inproceedings{xu2027hpuniif,
  title = {{HP-UniIF}: Hierarchical Prompt Learning for Unified Image Fusion},
  author = {Xu, Xingxin and Zhao, Siqi and Sun, Yiming and Li, Xin and Yao, Xinjie and Zhu, Pengfei},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
~~~

## Acknowledgments

Our implementation builds on [UniRestore](https://github.com/unirestore/UniRestore). We adapted its diffusion controller, VAE skip connections and application adapters for paired image fusion. We thank the UniRestore authors for sharing their [paper](https://arxiv.org/abs/2501.13134) and code. The original license is preserved in [LICENSE](LICENSE).
