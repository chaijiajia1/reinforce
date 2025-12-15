# utils.py
import matplotlib.pyplot as plt
import torch


def plot_training_results(losses, accuracies):
    """绘制训练结果"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # 目标模型损失
    axes[0].plot(losses['target'])
    axes[0].set_title('Target Model Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].grid(True)

    # RL智能体损失
    axes[1].plot(losses['actor'], label='Actor Loss')
    axes[1].plot(losses['critic'], label='Critic Loss')
    axes[1].set_title('RL Agent Losses')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)

    # 准确率
    axes[2].plot(accuracies)
    axes[2].set_title('Target Model Accuracy')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Accuracy')
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig('results/training_results.png')
    plt.show()


def evaluate_model(model, data_loader, device):
    """评估模型"""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return correct / total


def visualize_selected_samples(dataset, selected_indices, num_samples=16):
    """可视化选定的样本"""
    import numpy as np

    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    axes = axes.flatten()

    for i, idx in enumerate(selected_indices[:num_samples]):
        image, label, _ = dataset[idx]

        # 反标准化
        mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
        std = torch.tensor([0.2023, 0.1994, 0.2010]).view(3, 1, 1)
        image = image * std + mean
        image = torch.clamp(image, 0, 1)

        # 转换为numpy并显示
        img = image.permute(1, 2, 0).numpy()
        axes[i].imshow(img)
        axes[i].set_title(f'Index: {idx}, Label: {label}')
        axes[i].axis('off')

    plt.tight_layout()
    plt.savefig('results/selected_samples.png')
    plt.show()