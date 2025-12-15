# core.py
import torch
import torch.nn.functional as F


# core.py - 修改 compute_epsilon_cover 函数
def compute_epsilon_cover(features, labels, epsilon=0.3):
    """使用归一化特征计算覆盖度"""
    batch_size = features.size(0)
    device = features.device

    # 关键：L2归一化
    features_norm = F.normalize(features, p=2, dim=1)

    # 归一化后，特征范数=1，欧氏距离范围[0, 2]
    # 对应余弦距离 = 1 - 余弦相似度

    cover_degrees = torch.zeros(batch_size, device=device)
    unique_labels = torch.unique(labels)

    for lbl in unique_labels:
        class_mask = (labels == lbl)
        class_indices = torch.where(class_mask)[0]
        class_features = features_norm[class_mask]

        if class_features.size(0) <= 1:
            continue

        # 计算余弦距离（归一化后更稳定）
        # 对于L2归一化特征：||x-y||² = 2(1-cos(x,y))
        # 所以欧氏距离 = sqrt(2*(1-cos_sim))

        cos_sim = torch.matmul(class_features, class_features.T)  # 余弦相似度[-1,1]
        cos_dist = 1.0 - cos_sim  # 余弦距离[0,2]

        eye_mask = torch.eye(class_features.size(0), device=device, dtype=torch.bool)
        non_diag_dist = cos_dist[~eye_mask]

        # print(f"\n[NORM COVER] 类别 {lbl.item()}:")
        # print(f"  样本数: {class_features.size(0)}")
        # print(f"  余弦距离范围: [{non_diag_dist.min():.4f}, {non_diag_dist.max():.4f}]")
        # print(f"  使用ε: {epsilon}")

        # 计算覆盖（使用余弦距离）
        epsilon_cover = (cos_dist < epsilon).float().sum(dim=1)
        epsilon_cover = epsilon_cover - (cos_dist.diag() < epsilon).float()

        # print(f"  覆盖统计: 总覆盖={epsilon_cover.sum().item():.1f}, "
        #       f"平均={epsilon_cover.mean().item():.2f}")

        for idx, class_idx in enumerate(class_indices):
            cover_degrees[class_idx] = epsilon_cover[idx]

    return cover_degrees


def train_target_model(model, images, labels, criterion, optimizer):
    """训练目标模型

    Args:
        model: 目标模型
        images: 输入图像 [batch_size, 3, H, W]
        labels: 标签 [batch_size]
        criterion: 损失函数
        optimizer: 优化器

    Returns:
        loss: 损失值
        accuracy: 准确率
    """
    model.train()

    # 前向传播
    outputs = model(images)
    loss = criterion(outputs, labels)

    # 计算准确率
    _, predicted = outputs.max(1)
    accuracy = (predicted == labels).float().mean()

    # 反向传播
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item(), accuracy.item()