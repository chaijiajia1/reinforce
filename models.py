# models.py
import torch
import torch.nn as nn


from torchvision.models import resnet18

class TargetModel(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.backbone = resnet18(pretrained=False)

        # CIFAR-10 adaptation
        self.backbone.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.backbone.maxpool = nn.Identity()

        self.feature_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(self.feature_dim, num_classes)

    def forward(self, x, return_feature=False):
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)

        x = self.backbone.avgpool(x)
        features = torch.flatten(x, 1)
        logits = self.backbone.fc(features)

        if return_feature:
            return features, logits
        return logits



class A2CNetwork(nn.Module):
    """A2C智能体网络（Actor-Critic共享特征提取层）"""

    def __init__(self, input_dim=512):
        super().__init__()

        # 共享特征层
        self.shared = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
        )

        # Actor网络：输出选择概率
        self.actor = nn.Sequential(
            nn.Linear(256, 1),
            nn.Sigmoid()  # 输出 [0, 1]
        )

        # Critic网络：输出状态价值
        self.critic = nn.Linear(256, 1)

    def forward(self, state):
        """前向传播

        Args:
            state: 状态 [batch_size, feature_dim]

        Returns:
            action_probs: 动作概率 [batch_size]
            state_value: 状态价值 [batch_size]
        """
        shared_features = self.shared(state)

        action_probs = self.actor(shared_features).squeeze(-1)
        state_value = self.critic(shared_features).squeeze(-1)

        return action_probs, state_value