from jdet.runner import Runner


def main():
    """Entry point for COBB-YOLO training/testing.

    Usage:
        python projects/yolo_cobb/run_net.py --config-file=configs/yolov5s_cobb_dota.py --task=train
        python projects/yolo_cobb/run_net.py --config-file=configs/yolov5s_cobb_dota.py --task=test --load_from=path/to/ckpt.pkl
    """
    runner = Runner()
    runner.run()


if __name__ == '__main__':
    main()
