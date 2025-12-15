# trainer.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
import os

from config import config
from models import TargetModel
from rl_agent import RLAgent
from core import compute_epsilon_cover, train_target_model


class RLSelectorTrainer:
    """RL-Selector训练器"""

    def __init__(self, train_loader, num_classes=10):
        self.train_loader = train_loader
        self.device = config.device

        # 创建目标模型
        self.target_model = TargetModel(
            num_classes=num_classes,
            arch=config.target_arch
        ).to(self.device)

        # 创建RL智能体
        self.rl_agent = RLAgent(
            feature_dim=config.feature_dim,
            device=self.device,
            lr=config.rl_lr
        )

        # 损失函数和优化器
        self.criterion = nn.CrossEntropyLoss()
        self.target_optimizer = optim.SGD(
            self.target_model.parameters(),
            lr=config.target_lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay
        )

        # 学习率调度器
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.target_optimizer,
            T_max=config.num_epochs
        )

        # 记录
        self.losses = {'target': [], 'actor': [], 'critic': [], 'total': []}
        self.accuracies = []
        self.rewards = []

    def train_epoch(self, epoch, expected_ratio):
        """训练一个epoch"""

        self.target_model.train()

        epoch_target_loss = 0
        epoch_accuracy = 0
        epoch_rl_losses = {
            'actor': 0,
            'critic': 0,
            'total': 0
        }

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch + 1}/{config.num_epochs}')

        for batch_idx, (images, labels, indices) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)

            # ===== Step 1: 提取特征 =====
            with torch.no_grad():
                features, _ = self.target_model(images, return_feature=True)

            # ===== Step 2: RL智能体选择动作 =====
            action_probs, _, actions = self.rl_agent.act(features, deterministic=False)

            # ===== Step 3: ε-cover 计算 =====
            cover_degrees = compute_epsilon_cover(features, labels, config.epsilon)

            # ===== Step 4: 更新 RL（update 内部自动 compute_reward）=====
            rl_metrics = self.rl_agent.update(
                states=features,
                action_probs=action_probs,
                actions=actions,
                cover_degrees=cover_degrees,
                expected_ratio=expected_ratio
            )

            # ===== Step 5: 更新目标模型 =====
            target_loss, accuracy = train_target_model(
                self.target_model, images, labels,
                self.criterion, self.target_optimizer
            )

            # ===== 统计 =====
            epoch_target_loss += target_loss
            epoch_accuracy += accuracy

            epoch_rl_losses['actor'] += rl_metrics['actor']
            epoch_rl_losses['critic'] += rl_metrics['critic']
            epoch_rl_losses['total'] += rl_metrics['total']

            # ===== 进度条 =====
            pbar.set_postfix({
                'Target Loss': f'{target_loss:.4f}',
                'Actor Loss': f'{rl_metrics["actor"]:.4f}',
                'Critic Loss': f'{rl_metrics["critic"]:.4f}',
                'Accuracy': f'{accuracy:.2%}'
            })

        # ===== epoch 平均 =====
        num_batches = len(self.train_loader)
        epoch_target_loss /= num_batches
        epoch_accuracy /= num_batches

        epoch_rl_losses['actor'] /= num_batches
        epoch_rl_losses['critic'] /= num_batches
        epoch_rl_losses['total'] /= num_batches

        # ===== 记录 =====
        self.losses['target'].append(epoch_target_loss)
        self.losses['actor'].append(epoch_rl_losses['actor'])
        self.losses['critic'].append(epoch_rl_losses['critic'])
        self.losses['total'].append(epoch_rl_losses['total'])
        self.accuracies.append(epoch_accuracy)

        self.scheduler.step()

        print(f"epoch_rl_losses: {epoch_rl_losses}")
        return epoch_target_loss, epoch_accuracy, epoch_rl_losses

    def train(self, num_epochs, expected_ratio):
        """完整训练过程"""

        print(f"开始训练 RL-Selector，目标选择比例: {expected_ratio * 100}%")
        print(f"使用设备: {self.device}")
        print(f"目标模型: {config.target_arch}")
        print(f"RL学习率: {config.rl_lr}")
        print(f"目标模型学习率: {config.target_lr}")
        print("-" * 50)

        for epoch in range(num_epochs):
            target_loss, accuracy, rl_losses = self.train_epoch(epoch, expected_ratio)

            print(f"\nEpoch {epoch + 1}/{num_epochs}:")
            print(f"  目标模型 - 损失: {target_loss:.4f}, 准确率: {accuracy:.2%}")
            print(f"  RL智能体 - Actor损失: {rl_losses['actor']:.4f}, Critic损失: {rl_losses['critic']:.4f}")
            print(f"  当前学习率: {self.scheduler.get_last_lr()[0]:.6f}")

        print("\n训练完成!")

        # 保存模型
        self.save_checkpoint()

        return self.losses, self.accuracies

    def save_checkpoint(self, filename='rl_selector_checkpoint.pth'):
        """保存检查点"""
        os.makedirs(config.save_dir, exist_ok=True)
        checkpoint_path = os.path.join(config.save_dir, filename)

        checkpoint = {
            'target_model_state_dict': self.target_model.state_dict(),
            'rl_agent_network_state_dict': self.rl_agent.net.state_dict(),
            'target_optimizer_state_dict': self.target_optimizer.state_dict(),
            'rl_optimizer_state_dict': self.rl_agent.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'losses': self.losses,
            'accuracies': self.accuracies,
            'epoch': len(self.accuracies),
        }

        torch.save(checkpoint, checkpoint_path)
        print(f"检查点已保存到: {checkpoint_path}")

    def load_checkpoint(self, filename='rl_selector_checkpoint.pth'):
        """加载检查点"""
        checkpoint_path = os.path.join(config.save_dir, filename)

        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

            # target model
            self.target_model.load_state_dict(checkpoint['target_model_state_dict'])

            # RL agent: 修复这里
            self.rl_agent.net.load_state_dict(checkpoint['rl_agent_network_state_dict'])

            # optimizers
            self.target_optimizer.load_state_dict(checkpoint['target_optimizer_state_dict'])
            self.rl_agent.optimizer.load_state_dict(checkpoint['rl_optimizer_state_dict'])

            # scheduler
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

            # metrics
            self.losses = checkpoint['losses']
            self.accuracies = checkpoint['accuracies']

            print(f"检查点已从 {checkpoint_path} 加载")
            return True
        else:
            print(f"未找到检查点: {checkpoint_path}")
            return False
