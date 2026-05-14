# COBB-YOLOv5 环境搭建与训练指南

> 把这份文档给室友电脑上的 Claude Code 看，它会帮你一步步搞定。

---

## 前提

- Windows 系统 + NVIDIA 4060Ti 16G
- 已安装 Miniconda/Anaconda
- 项目代码已拷贝过来（JDet-cobb 目录）

---

## 1. 创建 Python 3.10 环境

```bash
conda create -n jdet310 python=3.10 -y
conda activate jdet310
```

## 2. 安装依赖

```bash
# Jittor（固定版本，勿升级）
pip install jittor==1.3.6.3

# 核心依赖
pip install shapely pyyaml tqdm requests scipy matplotlib pycocotools

# numpy 必须 <2.0，否则 JDet 报 `numpy.lib.save` 不存在
pip install "numpy<2"

# 其他
pip install opencv-python tensorboardX terminaltables Pillow
```

## 3. 安装 JDet

```bash
cd JDet-cobb
python setup.py develop
```

验证：
```bash
python -c "import jittor; print('jittor:', jittor.__version__)"
python -c "import jdet; print('jdet: ok')"
```

## 4. DOTA v1 数据集

### 4.1 下载

去 https://captain-whu.github.io/DOTA/ 注册下载 DOTA-v1.0_train.zip 和 DOTA-v1.0_val.zip。

### 4.2 解压

```
DOTA/
├── train/
│   ├── images/     # .png 图片
│   └── labelTxt/   # .txt 旋转框标注
└── val/
    ├── images/
    └── labelTxt/
```

### 4.3 修改预处理配置

编辑 `configs/preprocess/dota_preprocess_config.py`，把路径改对：

```python
type='DOTA'
source_dataset_path='D:/datasets/DOTA/'          # ← 改成你解压的路径
target_dataset_path='datasets/processed_DOTA/'   # 输出到项目下

tasks=[
    dict(
        label='trainval',
        config=dict(
            subimage_size=1024,
            overlap_size=200,
            multi_scale=[1.0],
            horizontal_flip=False,
            vertical_flip=False,
            rotation_angles=[0.]
        )
    ),
    dict(
        label='test',
        config=dict(
            subimage_size=1024,
            overlap_size=200,
            multi_scale=[1.0],
            horizontal_flip=False,
            vertical_flip=False,
            rotation_angles=[0.]
        )
    )
]
```

### 4.4 运行预处理（CPU，约 30 分钟）

```bash
python tools/preprocess.py --config-file configs/preprocess/dota_preprocess_config.py
```

验证：
```bash
python -c "import jittor; d = jittor.load('datasets/processed_DOTA/trainval_1024_200_1.0/labels.pkl'); print('images:', len(d))"
```

## 5. Jittor CUDA 编译（一次性，约 10 分钟）

```bash
python -c "import jittor as jt; a=jt.array([1.0]); print('CUDA ok')"
```

## 6. 跑单元测试（可选）

```bash
python projects/yolo_cobb/test_cobb_yolo.py
```

## 7. 启动训练

```bash
python projects/yolo_cobb/run_net.py --config-file=configs/yolov5s_cobb_dota.py --task=train
```

- batch_size=2，4060Ti 16G 刚好
- 12 epoch，预计 4-6 小时
- checkpoint 存项目根目录，日志存 `logs/`

---

## 常见问题

| 问题 | 解决 |
|------|------|
| `numpy.lib.save` 报错 | `pip install "numpy<2"` |
| CUDA out of memory | 改 `yolov5s_cobb_dota.py` 里 `batch_size` 为 1 |
| `cl.exe` not found | Jittor 会自动下载 MSVC，等就行 |
| Jittor 编译卡住 | 删缓存：`rm -rf ~/.cache/jittor` 重试 |
