_base_ = [
    'yolo_cobb_model_base.py',
    '../../configs/_base_/dotav1.py',
]

model = dict(
    type='COBBYOLOv5S',
    nc=16,
    ema=True,
    imgsz=1024,
    is_coco=False,
    ratio_type='ln',
    score_type='cos',
    cobb_coder=dict(type='COBBCoder', pow_iou=1.0, ratio_type='ln'),
    loss_ratio=dict(type='SmoothL1Loss', beta=0.05, loss_weight=16.0),
    loss_score=dict(type='SmoothL1Loss', beta=0.05, loss_weight=1.0),
)

batch_size = 2
max_epoch = 12
log_interval = 50
eval_interval = 1
checkpoint_interval = 1
stride = 32
imgsz = 1024
imgsz_test = 1024

dataset = dict(
    train=dict(
        type='DOTADataset',
        dataset_dir='datasets/processed_DOTA/trainval_1024_200_1.0',
        version='1',
        transforms=[
            dict(type='RotatedResize', min_size=1024, max_size=1024),
            dict(type='RotatedRandomFlip', direction='horizontal', prob=0.5),
            dict(type='RotatedRandomFlip', direction='vertical', prob=0.5),
            dict(type='Pad', size_divisor=32),
            dict(type='Normalize', mean=[123.675, 116.28, 103.53],
                 std=[58.395, 57.12, 57.375], to_bgr=False),
        ],
        batch_size=2,
        num_workers=4,
        shuffle=True,
        filter_empty_gt=False,
    ),
    val=dict(
        type='DOTADataset',
        dataset_dir='datasets/processed_DOTA/trainval_1024_200_1.0',
        version='1',
        transforms=[
            dict(type='RotatedResize', min_size=1024, max_size=1024),
            dict(type='Pad', size_divisor=32),
            dict(type='Normalize', mean=[123.675, 116.28, 103.53],
                 std=[58.395, 57.12, 57.375], to_bgr=False),
        ],
        batch_size=2,
        num_workers=4,
        shuffle=False,
    ),
    test=dict(
        type='ImageDataset',
        images_dir='datasets/processed_DOTA/test_1024_200_1.0/images',
        transforms=[
            dict(type='RotatedResize', min_size=1024, max_size=1024),
            dict(type='Pad', size_divisor=32),
            dict(type='Normalize', mean=[123.675, 116.28, 103.53],
                 std=[58.395, 57.12, 57.375], to_bgr=False),
        ],
        num_workers=4,
        batch_size=1,
    ),
)

optimizer = dict(
    type='SGD',
    lr=0.01,
    momentum=0.937,
    nesterov=True,
    grad_clip=dict(max_norm=35, norm_type=2),
)

scheduler = dict(
    type='StepLR',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=1.0 / 3,
    milestones=[7, 10],
)

parameter_groups_generator = dict(batch_size=batch_size)
logger = dict(type='RunLogger')
