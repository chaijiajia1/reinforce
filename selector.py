# selector.py
import torch
import numpy as np
from tqdm import tqdm
import os
import json

from config import config
from models import TargetModel
from rl_agent import RLAgent


class DataSelector:
    """数据选择器"""

    def __init__(self, target_model, rl_agent):
        self.target_model = target_model
        self.rl_agent = rl_agent
        self.device = config.device

        # 设置评估模式
        self.target_model.eval()
        self.rl_agent.net.eval()

    def select_subset(self, data_loader, threshold=0.5,selection_ratio=0.8, save_path=None):
        """
        使用 top-k 选择数据子集
        """

        print("开始选择数据子集... (top-k 模式)")
        print(f"选择比例 = {selection_ratio * 100:.1f}%")

        all_probs = []
        all_indices = []

        # ======= 1. 遍历所有 batch，收集 features → action_probs =======
        with torch.no_grad():
            for batch_idx, (images, labels, indices) in enumerate(tqdm(data_loader, desc="提取动作概率")):
                images = images.to(self.device)

                # 提取特征
                features, _ = self.target_model(images, return_feature=True)

                # 特征标准化（保持你原来的修复逻辑）
                eps = 1e-8
                feature_mean = features.mean(dim=1, keepdim=True)
                feature_std = features.std(dim=1, keepdim=True) + eps
                features = torch.tanh((features - feature_mean) / feature_std) * 2.0

                # 通过 RL 模型获得动作概率
                action_probs, values, actions = self.rl_agent.act(features)

                all_probs.extend(action_probs.cpu().numpy())
                all_indices.extend(indices.cpu().numpy())

        all_probs = np.array(all_probs)
        all_indices = np.array(all_indices)

        N = len(all_probs)
        print(f"总样本数：{N}")

        # ======= 2. 计算 top-k =======
        k = max(1, int(N * selection_ratio))
        print(f"top-k: 选择 {k}/{N} 个样本 ({k / N:.2%})")

        # 获取概率最高的 k 个索引
        topk_indices = np.argpartition(-all_probs, k - 1)[:k]

        selected_indices = all_indices[topk_indices]

        # ======= 3. 构建 selection_mask =======
        selection_mask = np.zeros(N, dtype=np.int32)
        selection_mask[topk_indices] = 1

        print("\n选择完成!")
        print(f"  选择的数据集大小: {len(selected_indices)}")
        print(f"  选择比例: {len(selected_indices) / N:.2%}")

        # ======= 4. 保存 =======
        if save_path:
            self.save_selection_results(selected_indices.tolist(), selection_mask, save_path)

        return selected_indices.tolist(), selection_mask


    def save_selection_results(self, selected_indices, selection_mask, save_path):
        """保存选择结果"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        # 保存为JSON
        results = {
            'selected_indices': selected_indices,
            'selection_mask': selection_mask.tolist(),
            'num_selected': len(selected_indices),
            'num_total': len(selection_mask),
            'selection_ratio': len(selected_indices) / len(selection_mask),
            'threshold': config.threshold
        }

        json_path = save_path.replace('.pth', '.json')
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"选择结果已保存到: {json_path}")

        # 保存掩码为numpy文件
        np_path = save_path.replace('.pth', '_mask.npy')
        np.save(np_path, selection_mask)
        print(f"选择掩码已保存到: {np_path}")

    def create_selected_dataset(self, original_dataset, selected_indices):
        """创建选定的数据集"""
        from torch.utils.data import Subset
        return Subset(original_dataset, selected_indices)