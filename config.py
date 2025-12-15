# config.py
import torch


class Config:
    # 数据集配置
    dataset = "cifar10"
    data_root = "./data"
    num_classes = 10
    image_size = 32

    # 训练配置
    batch_size = 256
    num_epochs = 200
    target_lr = 0.1  # 目标模型学习率
    rl_lr = 0.0001  # RL智能体学习率
    momentum = 0.9
    weight_decay = 5e-4



    # RL配置
    selection_ratio = 0.8  # 目标选择比例 (80%)
    epsilon = 0.1  # ε-覆盖阈值
    gamma = 0.99  # 折扣因子
    threshold = 0.5  # 二值化阈值

    # 模型配置
    target_arch = "resnet18"
    feature_dim = 512  # ResNet-18特征维度

    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 保存路径
    save_dir = "./checkpoints"
    results_dir = "./results"


config = Config()