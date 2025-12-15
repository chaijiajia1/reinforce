# data_loader.py
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset


class CIFAR10WithIndices(Dataset):
    """包装CIFAR-10，返回样本索引"""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        return image, label, idx


def get_cifar10_loaders(batch_size=256):
    """获取CIFAR-10数据加载器"""
    # 训练数据增强
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010]
        ),
    ])

    # 测试/验证变换
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010]
        ),
    ])

    # 训练集
    train_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=train_transform
    )
    train_dataset_with_indices = CIFAR10WithIndices(train_dataset)

    # 测试集
    test_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=test_transform
    )

    # 完整训练集（无增强，用于最终选择）
    full_train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010]
        ),
    ])
    full_train_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=full_train_transform
    )
    full_train_dataset_with_indices = CIFAR10WithIndices(full_train_dataset)

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset_with_indices,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    full_train_loader = DataLoader(
        full_train_dataset_with_indices,  # 使用包装后的数据集
        batch_size=batch_size,
        shuffle=False,  # 重要：不shuffle以保持索引顺序
        num_workers=2,
        pin_memory=True
    )

    classes = ('plane', 'car', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck')

    return train_loader, test_loader, full_train_loader, classes