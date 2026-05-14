"""
Unit tests for COBB-YOLOv5.
Run on CPU: python projects/yolo_cobb/test_cobb_yolo.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import jittor as jt
import numpy as np


def test_cobb_coder_roundtrip():
    """Verify COBBCoder encode -> decode consistency."""
    from jdet.models.boxes.cobb_coder import COBBCoder

    print("=" * 60)
    print("Test 1: COBBCoder encode/decode roundtrip")
    print("=" * 60)

    coder_ln = COBBCoder(pow_iou=1.0, ratio_type='ln')
    coder_sig = COBBCoder(pow_iou=1.0, ratio_type='sig')

    np.random.seed(42)
    n = 20
    rboxes = np.stack([
        np.random.uniform(100, 500, n),
        np.random.uniform(100, 500, n),
        np.random.uniform(20, 200, n),
        np.random.uniform(10, 150, n),
        np.random.uniform(-np.pi / 2, np.pi / 2, n),
    ], axis=-1).astype(np.float32)
    rboxes_t = jt.array(rboxes)

    for name, coder in [('ln', coder_ln), ('sig', coder_sig)]:
        print(f"\n  Ratio type: {name}")

        ratio_gt, iou_scores_gt = coder.encode(rboxes_t)
        assert ratio_gt.shape == (n, 1), f"ratio shape: {ratio_gt.shape}"
        assert iou_scores_gt.shape == (n, 4), f"iou_scores shape: {iou_scores_gt.shape}"

        from jdet.ops.bbox_transforms import obb2hbb
        hbb = obb2hbb(rboxes_t)
        assert hbb.shape == (n, 4)

        rboxes_recovered = coder.decode(hbb, ratio_gt, iou_scores_gt)
        assert rboxes_recovered.shape == (n, 5)

        best_idx = jt.argmax(iou_scores_gt, dim=-1, keepdims=False)[0]
        print(f"    Topology distribution: {np.bincount(best_idx.numpy(), minlength=4)}")

        ious = compute_rotated_iou(rboxes, rboxes_recovered.numpy())
        print(f"    Mean IoU: {ious.mean():.4f}  Min IoU: {ious.min():.4f}")
        assert ious.mean() > 0.95, f"IoU too low: {ious.mean():.4f}"
        print("    PASSED")
    print()


def compute_rotated_iou(rboxes1, rboxes2):
    """Compute pairwise rotated box IoU."""
    from jdet.ops.bbox_transforms import obb2poly
    poly1 = obb2poly(jt.array(rboxes1)).numpy()
    poly2 = obb2poly(jt.array(rboxes2)).numpy()
    ious = []
    for p1, p2 in zip(poly1.reshape(-1, 4, 2), poly2.reshape(-1, 4, 2)):
        try:
            from shapely.geometry import Polygon
            sp1, sp2 = Polygon(p1), Polygon(p2)
            inter = sp1.intersection(sp2).area if sp1.is_valid and sp2.is_valid else 0
            union = sp1.union(sp2).area if sp1.is_valid and sp2.is_valid else 1
            ious.append(inter / union if union > 0 else 0)
        except ImportError:
            ious.append(_simple_hbb_iou(p1, p2))
    return np.array(ious)


def _simple_hbb_iou(p1, p2):
    """Fallback IoU using axis-aligned bounding boxes."""
    x1_1, y1_1 = p1.min(axis=0); x2_1, y2_1 = p1.max(axis=0)
    x1_2, y1_2 = p2.min(axis=0); x2_2, y2_2 = p2.max(axis=0)
    a1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    a2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    ix = max(0, min(x2_1, x2_2) - max(x1_1, x1_2))
    iy = max(0, min(y2_1, y2_2) - max(y1_1, y1_2))
    inter = ix * iy
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0


def test_cobb_detect_forward():
    """Verify CobbDetect forward pass produces correct output shapes."""
    from jdet.models.networks.yolo import CobbDetect

    print("=" * 60)
    print("Test 2: CobbDetect forward pass shapes")
    print("=" * 60)

    nc, na = 10, 3
    anchors = [[10, 13, 16, 30, 33, 23],
               [30, 61, 62, 45, 59, 119],
               [116, 90, 156, 198, 373, 326]]
    ch = [256, 512, 1024]
    detect = CobbDetect(nc=nc, anchors=anchors, ch=ch)

    x = [jt.randn(2, ch[0], 80, 80),
         jt.randn(2, ch[1], 40, 40),
         jt.randn(2, ch[2], 20, 20)]

    detect.train()
    out = detect(x)
    assert isinstance(out, list)
    for i, o in enumerate(out):
        assert o.shape[1] == na and o.shape[-1] == nc + 10
        print(f"  Layer {i}: shape={o.shape} OK")

    # Re-init x (training modifies it in-place)
    x = [jt.randn(2, ch[0], 80, 80),
         jt.randn(2, ch[1], 40, 40),
         jt.randn(2, ch[2], 20, 20)]

    detect.eval()
    detect.stride = jt.array([8, 16, 32])  # Set stride manually (normally done by YOLO builder)
    inf_out, train_out = detect(x)
    total_anchors = (80*80 + 40*40 + 20*20) * na
    assert inf_out.shape == (2, total_anchors, nc + 10)
    print(f"  Inference output: shape={inf_out.shape} OK")
    print("  PASSED\n")


def test_model_instantiation():
    """Verify COBBYOLO model can be instantiated."""
    from jdet.models.networks.yolo import COBBYOLO, CobbDetect

    print("=" * 60)
    print("Test 3: COBBYOLO model instantiation")
    print("=" * 60)

    model = COBBYOLO(cfg=_make_cfg(nc=10), ch=3, nc=10, imgsz=640,
                     cobb_coder=None, loss_ratio=None, loss_score=None,
                     ratio_type='ln', score_type='cos')

    assert isinstance(model.model[-1], CobbDetect)
    assert hasattr(model, 'cobb_coder')
    print(f"  nc={model.nc}, head={type(model.model[-1]).__name__}")
    print(f"  COBB coder: {type(model.cobb_coder).__name__}")
    print(f"  Stride: {model.stride.tolist()}")
    print("  PASSED\n")


def test_loss_forward():
    """Verify loss computation runs without NaN."""
    from jdet.models.networks.yolo import COBBYOLO

    print("=" * 60)
    print("Test 4: COBBYOLO loss computation (synthetic data)")
    print("=" * 60)

    model = COBBYOLO(cfg=_make_cfg(nc=10), ch=3, nc=10, imgsz=640,
                     cobb_coder=None, loss_ratio=None, loss_score=None,
                     ratio_type='ln', score_type='cos')

    model.train()
    x = jt.randn(1, 3, 640, 640)
    out = model.forward_once(x)
    for i, o in enumerate(out):
        assert o.shape[-1] == 20, f"Layer {i}: no={o.shape[-1]}"
    print(f"  Forward outputs: {[o.shape for o in out]} OK")

    # HBB-only targets (no COBB loss)
    targets = jt.array([[0, 3, 0.5, 0.5, 0.3, 0.2],
                        [0, 7, 0.2, 0.3, 0.1, 0.15]])
    losses = model.compute_loss(out, targets, rbox_targets=None)
    for k, v in losses.items():
        assert not jt.isnan(v).any() and v.item() >= 0, f"Bad value in {k}"
    print(f"  HBB-only loss: box={losses['box_loss'].item():.4f} OK")

    # With rbox targets (COBB loss enabled)
    rbox_targets = jt.array([[0, 320, 320, 100, 80, 0.3],
                             [0, 160, 200, 60, 40, -0.5]])
    losses2 = model.compute_loss(out, targets, rbox_targets=rbox_targets)
    for k, v in losses2.items():
        assert not jt.isnan(v).any() and v.item() >= 0, f"Bad value in {k}"
    if 'cobb_loss_ratio' in losses2:
        print(f"  COBB ratio loss: {losses2['cobb_loss_ratio'].item():.4f}")
        print(f"  COBB score loss: {losses2['cobb_loss_score'].item():.4f}")
    print("  PASSED\n")


def test_model_from_yaml():
    """Verify COBBYOLO can be loaded from yaml config."""
    from jdet.models.networks.yolo import COBBYOLO, CobbDetect
    from pathlib import Path

    print("=" * 60)
    print("Test 5: COBBYOLO from YAML file")
    print("=" * 60)

    yaml_path = Path(__file__).parent / 'configs' / 'yolov5s_cobb.yaml'
    if not yaml_path.exists():
        print(f"  SKIP: yaml not found at {yaml_path}")
        return

    model = COBBYOLO(cfg=str(yaml_path), ch=3, nc=10, imgsz=640,
                     cobb_coder=None, loss_ratio=None, loss_score=None,
                     ratio_type='ln', score_type='cos')

    assert isinstance(model.model[-1], CobbDetect)
    assert model.model[-1].no == 20
    print(f"  Loaded from yaml: nc={model.nc}, no={model.model[-1].no}")
    print("  PASSED\n")


def _make_cfg(nc=10):
    """Helper: build a minimal CobbDetect model config dict."""
    anchors = [[10, 13, 16, 30, 33, 23],
               [30, 61, 62, 45, 59, 119],
               [116, 90, 156, 198, 373, 326]]
    return dict(
        ch=3, nc=nc, depth_multiple=0.33, width_multiple=0.50,
        anchors=anchors,
        backbone=[
            [-1, 1, 'Focus', [64, 3]],
            [-1, 1, 'Conv', [128, 3, 2]],
            [-1, 3, 'C3', [128]],
            [-1, 1, 'Conv', [256, 3, 2]],
            [-1, 9, 'C3', [256]],
            [-1, 1, 'Conv', [512, 3, 2]],
            [-1, 9, 'C3', [512]],
            [-1, 1, 'Conv', [1024, 3, 2]],
            [-1, 1, 'SPP', [1024, [5, 9, 13]]],
            [-1, 3, 'C3', [1024, False]],
        ],
        head=[
            [-1, 1, 'Conv', [512, 1, 1]],
            [-1, 1, 'nn.Upsample', [2, 'nearest']],
            [[-1, 6], 1, 'Concat', [1]],
            [-1, 3, 'C3', [512, False]],
            [-1, 1, 'Conv', [256, 1, 1]],
            [-1, 1, 'nn.Upsample', [2, 'nearest']],
            [[-1, 4], 1, 'Concat', [1]],
            [-1, 3, 'C3', [256, False]],
            [-1, 1, 'Conv', [256, 3, 2]],
            [[-1, 14], 1, 'Concat', [1]],
            [-1, 3, 'C3', [512, False]],
            [-1, 1, 'Conv', [512, 3, 2]],
            [[-1, 10], 1, 'Concat', [1]],
            [-1, 3, 'C3', [1024, False]],
            [[17, 20, 23], 1, 'CobbDetect', [nc, anchors]],
        ],
    )


if __name__ == '__main__':
    jt.flags.use_cuda = 0

    test_cobb_coder_roundtrip()
    test_cobb_detect_forward()
    test_model_instantiation()
    test_loss_forward()
    test_model_from_yaml()

    print("=" * 60)
    print("All tests passed!")
    print("=" * 60)
