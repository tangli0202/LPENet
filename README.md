# LPENet: A Lightweight Pruned Enhancement Network for Unsound Maize Kernels Recognition

PyTorch implementation: MobileNetV4-Conv-S backbone, BatchNorm-γ structured channel pruning, and ELA / DyReLU / DropBlock enhancement fine-tuning.

## 1. Model Structure

```
Input 224x224x3
 -> Stem: 3x3 conv s2, 32ch
 -> Stage 0: 2 x UIB, 64ch,  k3, s2 (first block)   56x56
 -> Stage 1: 4 x UIB, 96ch,  k3, s2 (first block)   28x28  + ELA + DropBlock
 -> Stage 2: 6 x UIB, 160ch, k5, s2 (first block)   14x14  + ELA + DropBlock
 -> Stage 3: 4 x UIB, 256ch, k5, s2 (first block)    7x7
 -> Head: 1x1 conv 256->1024 + BN + act -> GAP -> Dropout(0.1) -> FC(num_classes)
```

- **UIB**: depthwise kxk (stride s) → 1x1 expand (ratios 2,2,2,3) → 1x1 project + BN, with identity or 1x1 conv shortcut. Default order is `dw → expand → project` (`dw_first=True`); `dw_first=False` gives `expand → dw → project`. Explicit per-block channel configs allow channel removal and reconstruction.
- **ELA** (stages 1-2): strip pooling along H and W → two depthwise 1D convs (k=5) + sigmoid → outer product → `x * att_h * att_w`. Adds only `2*C*k` weights; zero weights and bias 5.0 make it near-identity at init.
- **DyReLU** (all UIB blocks): GAP → Linear(C→hidden) → ReLU → Linear(hidden→2K), K=2, coefficients shared across channels, output `max_k(a_k*x + b_k)`. Initialised as exactly ReLU (`a_0=1, b_0=0`, other branches 0).
- **DropBlock** (stages 1-2): block size 7, `gamma` computed from keep_prob, max-pooled mask, rescale by `1/keep_prob`; keep_prob annealed 0.9 → 0.7.
- **Pruning**: `|BN γ|` as importance; global ranking with a per-group floor (`min_keep=0.5`); conv/BN/shortcut/head weights copied by retained indices; `scope=expand` prunes block-internal channels, `scope=all` also prunes stem/stage widths.

Dense model: ~2.50 M parameters, 0.40 G MACs (0.80 G FLOPs) at 224x224.

## 2. Environment Requirements

Python ≥ 3.9 (tested 3.10), PyTorch ≥ 2.0 (tested 2.6.0 + CUDA 12.4), torchvision, numpy, Pillow, PyYAML, matplotlib. No timm / thop / OpenCV / TensorBoard dependency.

```bash
pip install -r requirements.txt
```

## 3. Dataset Description

The paper uses six classes of unsound maize kernels with 1000 images each (6000 in total), resized to 224x224; this repository discovers classes from folder names (or a `path,label` CSV manifest) and stores the class order in every checkpoint, so any class set works. Data must be laid out as `data/{train,val,test}/<class>/*.png`; `python tools/make_splits.py --root <dir> --out-dir splits/main --val-ratio 0.15 --test-ratio 0.15` creates stratified manifests when only one pool is available. The local test set contains 7 classes and 1260 PNG images (`AP 100, BN 200, FM 100, HD 120, MY 300, NOR 400, SD 40`), variable resolution, one kernel per image on a white background, labels taken from folder names.

## 4. Training Commands

```bash
# 1) dense backbone, 120 epochs (Nadam, lr 1e-3 cosine -> 1e-6, bs 64)
python train.py --train-dir data/train --val-dir data/val --test-dir data/test \
    --arch mnv4_conv_s --img-size 224 --epochs 120 --batch-size 64 \
    --lr 1e-3 --min-lr 1e-6 --optimizer nadam --weight-decay 1e-4 --output runs/dense

# 2) sparsity-aware training, 60 epochs (L1 on BN gamma, lambda = 1e-4)
python train.py --config configs/sparse_train.yaml --init runs/dense/best.pt --output runs/sparse

# 3) structured pruning, global 20%, per-layer floor 50%
python prune.py --checkpoint runs/sparse/best.pt --ratio 0.2 --min-keep 0.5 \
    --scope expand --data-dir data/val --output runs/prune/pruned.pt --report runs/prune/pruned.json

# 4) enhancement fine-tuning, 40 epochs (ELA + DyReLU + DropBlock)
python train.py --config configs/finetune.yaml --init runs/prune/pruned.pt --output runs/lpenet
```

All scripts accept `--config <yaml>` with CLI values taking precedence; `--resume` restores model, optimizer, scheduler and epoch.

## 5. Test Commands

```bash
# standard evaluation: report, metrics json, predictions
python test.py --checkpoint runs/lpenet/best.pt --data-dir data/test \
    --output-dir runs/eval --save-preds

# evaluation with Grad-CAM and latency
python test.py --checkpoint runs/lpenet/best.pt --data-dir data/test \
    --output-dir runs/eval --grad-cam 8 --latency
```

Outputs: `test_report.txt`, `test_metrics.json`, `predictions.csv`, `confusion_matrix.png`, `gradcam/*.png`, `latency.json`.
