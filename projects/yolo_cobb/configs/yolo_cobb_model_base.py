# COBB-YOLO model base configuration
model = dict(
    type='COBBYOLOv5S',
    ch=3,
    nc=80,
    boxlg=0.05,
    clslg=0.5,
    objlg=1.0,
    cls_pw=1.0,
    obj_pw=1.0,
    fl_gamma=0.0,
    anchor_t=4.0,
    ema=True,
    imgsz=640,
    is_coco=False,

    # COBB-specific
    ratio_type='ln',
    score_type='cos',
    cobb_coder=dict(
        type='COBBCoder',
        pow_iou=1.0,
        ratio_type='ln',
    ),
    loss_ratio=dict(
        type='SmoothL1Loss',
        beta=0.05,
        loss_weight=16.0,
    ),
    loss_score=dict(
        type='SmoothL1Loss',
        beta=0.05,
        loss_weight=1.0,
    ),
)
