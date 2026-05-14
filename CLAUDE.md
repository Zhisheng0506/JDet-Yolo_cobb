# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is the official implementation of **COBB (Continuous Oriented Bounding Boxes)**, a CVPR 2024 paper that proposes a theoretically-continuous representation for oriented bounding boxes in object detection. Built on top of **JDet** (Jittor's detection toolbox) which uses the **Jittor** deep learning framework.

Jittor is a JIT-compiled framework with a NumPy-like API — its tensor operations look similar to PyTorch but the underlying execution model differs (JIT compilation via `jt.Var` instead of eager `torch.Tensor`).

## Environment & Commands

```bash
# Install dependencies and the jdet package in development mode
python -m pip install -r requirements.txt
python setup.py develop

# Install CUDA support for Jittor (run once)
JITTOR_HOME=build/ python -m jittor_utils.install_cuda
```

### Training

```bash
CUDA_VISIBLE_DEVICES=0 JITTOR_HOME=build/ python tools/run_net.py \
    --config-file configs/cobb/faster_rcnn_cobb_sig_r50_fpn_1x_dota.py
```

### Testing

```bash
CUDA_VISIBLE_DEVICES=0 JITTOR_HOME=build/ python tools/run_net.py \
    --config-file configs/cobb/faster_rcnn_cobb_sig_r50_fpn_1x_dota.py \
    --load_from path/to/checkpoint.pkl \
    --task test
```

The main entrypoint is [tools/run_net.py](tools/run_net.py). Configs are Python files; `JITTOR_HOME` controls where Jittor caches compiled CUDA kernels.

## Architecture: Where COBB Lives

### Core COBB Algorithm — [python/jdet/models/boxes/cobb_coder.py](python/jdet/models/boxes/cobb_coder.py)

This is **the file to study**. COBB replaces direct OBB regression (cx, cy, w, h, angle) with:

1. **HBB regression** — standard horizontal bbox branch (unchanged)
2. **`ratio` parameter** — a single scalar that encodes the inner OBB shape within the HBB. Two encoding modes:
   - `'sig'`: ratio → `1 - sqrt(1 - r)` (sigmoid-like, maps [0,1] → [0,1])
   - `'ln'`: ratio → `1 + log2(ratio)` then clamped (log-based, maps [0,1] → (-∞, +∞))
3. **IoU score matrix** — a 4-class classification that picks the correct OBB topology out of 4 possible polygon configurations derived from the HBB + ratio

The `encode()` method converts a rotated box → (ratio, IoU scores). The `decode()` method converts (HBB, ratio, IoU scores) → rotated box by:
- Solving `x(1-x) = r/4` to get the cutting point on each HBB edge
- Building 4 candidate polygons (inner rectangle orientations) from these cut points
- Using the 4-class score to select the correct topology

**Key classes:**
- `COBBCoder` — basic encoder/decoder, works on HBB → OBB
- `RotatedCOBBCoder(COBBCoder)` — works on rotated anchors → OBB. Has an internal `base_coder` (e.g. `DeltaXYWHBBoxCoder`) for the standard HBB delta regression, then applies COBB on top

### COBB RoI Head — [python/jdet/models/roi_heads/cobb_roi_head.py](python/jdet/models/roi_heads/cobb_roi_head.py)

Extends `ConvFCRoIHead` with two additional branches on top of the standard classification and bbox regression heads:

- **Score branch** — predicts 4-class IoU scores (4 candidate OBB topologies). Configurable via `score_type`: `'cos'`, `'sigmoid'`, `'softmax'`, `'add0.5'`
- **Ratio branch** — predicts the single scalar ratio parameter. Configurable via `ratio_type`: `'cos'`, `'sigmoid'`, `'add0.5'`

**Head variants:**
| Class | Purpose |
|-------|---------|
| `COBBRoIHead` | Full COBB head with separate cls/reg/score/ratio branches |
| `SharedCOBBRoIHead` | Same but with shared FC layers (fewer params) |
| `COBBRoIHeadRbboxes` | For refinement stages — bbox_coder directly produces (base_bias, ratio, scores) from rotated anchors |
| `SharedCOBBRoIHeadRbboxes` | Shared FC variant of the above |

### Bounding Box Type Conversions — [python/jdet/ops/bbox_transforms.py](python/jdet/ops/bbox_transforms.py)

Comprehensive conversion functions between 3 box formats:
- **hbb**: `[x1, y1, x2, y2]` (axis-aligned)
- **obb**: `[cx, cy, w, h, angle]` (rotated, `w ≥ h`, angle in [-π/2, π/2))
- **poly**: `[x1, y1, x2, y2, x3, y3, x4, y4]` (4 corner points)

The `regular_obb()` function normalizes OBBs so that `w ≥ h` and angle is in the standard range.

### Config System

Configs use Python files with a `_base_` inheritance mechanism. COBB configs at [configs/cobb/](configs/cobb/) extend their base detector counterparts:

```python
_base_ = ['../faster_rcnn/faster_rcnn_obb_r50_fpn_1x_dota.py']  # inherit
# Then override the bbox_head with COBB variant
model = dict(bbox_head=dict(type='SharedCOBBRoIHead', ...))
```

### Package Structure

The actual library code is under [python/jdet/](python/jdet/), installed via `setup.py develop`:
- `python/jdet/models/networks/` — full detector networks (Faster R-CNN, RoI Transformer, RetinaNet, S2ANet, etc.)
- `python/jdet/models/roi_heads/` — detection heads including COBB
- `python/jdet/models/boxes/` — box coders, anchor generators, IoU calculators, including COBB coder
- `python/jdet/models/backbones/` — ResNet, Res2Net, ReResNet
- `python/jdet/models/necks/` — FPN variants
- `python/jdet/ops/` — CUDA/C++ ops (NMS, ROI align, deformable conv, etc.)
- `python/jdet/data/` — datasets (DOTA, COCO, custom) and transforms
- `python/jdet/runner/` — training loop

## Key Design Details for COBB

1. **Two encoding modes**: `'sig'` is more stable (output range [0,1]), `'ln'` is more expressive (unbounded range, used in the best-performing models). Paper reports COBB-ln > COBB-sig.

2. **`pow_iou` parameter**: Applied as `iou^pow_iou` to soften IoU score targets. Higher values push the IoU distribution toward sharper peaks. Default: 1.0 or 2.0.

3. **Loss weights**: COBB adds two loss terms (`cobb_loss_score`, `cobb_loss_ratio`) on top of standard classification and bbox regression losses. Ratio loss typically has higher weight (e.g., 16.0 in basic configs).

4. **For two-stage detectors** (RoI Transformer): The first stage uses `COBBCoder` directly on HBB proposals; the refinement stage uses `RotatedCOBBCoder` which operates on rotated anchors. The configs at [configs/cobb/roi_transformer_cobb_ln_sig_r50_fpn_1x_dota.py](configs/cobb/roi_transformer_cobb_ln_sig_r50_fpn_1x_dota.py) show a two-stage setup with different `ratio_type` per stage.

## Important Jittor-Specific Patterns

- `jt.Var` is the tensor type (not `torch.Tensor`). Operations are similar: `jt.stack`, `jt.concat`, `jt.zeros_like`, etc.
- `@jt.no_grad()` decorator for inference-only methods
- `jt.init.gauss_`, `jt.init.xavier_uniform_`, `jt.init.constant_` for weight init
- `nn.Module` / `nn.Linear` / `nn.Conv` etc. follow PyTorch-like API
- Module registration uses decorators: `@HEADS.register_module()`, `@BOXES.register_module()`, `@LOSSES.register_module()`
- Config-driven construction via `build_from_cfg(config_dict, REGISTRY)`
- `jt.argmax` returns `(values, indices)` tuple (differs from PyTorch)
