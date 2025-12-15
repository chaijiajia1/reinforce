# test.py
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from config import config
from data_loader import get_cifar10_loaders
from models import TargetModel
from rl_agent import RLAgent
from selector import DataSelector
from utils import evaluate_model

def train_on_selected_data(train_indices, num_epochs=200):
    """
    使用选定的子集快速评估数据选择质量
    - 使用标准 CIFAR10 transform（与 target model 训练对齐）
    - 训练一个新的 target model
    - 测试其在完整 test set 上的性能
    """

    print("=========== 测试模式：在选定子集上训练模型 ===========")

    import torchvision.transforms as transforms
    from torchvision.datasets import CIFAR10
    from torch.utils.data import Subset, DataLoader
    import torch.nn as nn
    import torch.optim as optim

    # ---------------------- transforms ----------------------
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010]
        ),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010]
        ),
    ])

    # ---------------------- dataset ----------------------
    full_train_dataset = CIFAR10(
        root='./data', train=True, download=False, transform=train_transform
    )
    test_dataset = CIFAR10(
        root='./data', train=False, download=False, transform=test_transform
    )

    selected_dataset = Subset(full_train_dataset, train_indices)
    print(f"选定数据集大小：{len(selected_dataset)}, 占比 {len(selected_dataset)/len(full_train_dataset):.2%}")

    selected_loader = DataLoader(
        selected_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=2
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=2
    )

    # ---------------------- model ----------------------
    model = TargetModel(num_classes=10).to(config.device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.SGD(
        model.parameters(),
        lr=config.target_lr,  # 使用0.1而不是0.05
        momentum=config.momentum,
        weight_decay=config.weight_decay,
        nesterov=True  # 添加Nesterov动量
    )

    # 更适合短时间测试的调度器
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[100, 150],
        gamma=0.1
    )

    # ---------------------- training ----------------------
    best_acc = 0
    for epoch in range(num_epochs):
        print(f"\n--- 训练 Epoch {epoch+1}/{num_epochs} ---")
        model.train()
        train_loss, correct, total = 0, 0, 0

        for images, labels in selected_loader:
            images, labels = images.to(config.device), labels.to(config.device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        scheduler.step()

        # ------ eval ------
        acc = evaluate_model(model, test_loader, config.device)
        best_acc = max(best_acc, acc)

        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}] "
                  f"TrainLoss={train_loss/len(selected_loader):.4f}, "
                  f"TrainAcc={100.*correct/total:.2f}%, "
                  f"TestAcc={100.*acc:.2f}%")

    print(f"\n👉 子集最佳测试准确率: {100.*best_acc:.2f}%")
    return best_acc



def main():
    parser = argparse.ArgumentParser(description='测试和应用 RL-Selector')
    parser.add_argument('--mode', choices=['select', 'test'], default='select',
                        help='模式: select=选择数据, test=在选定数据上训练测试')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/rl_selector_checkpoint.pth',
                        help='检查点路径')
    parser.add_argument('--save-results', action='store_true', help='保存选择结果')
    args = parser.parse_args()

    # # 加载检查点
    # checkpoint = torch.load(args.checkpoint, map_location=config.device)
    #
    # # 创建模型和智能体
    # target_model = TargetModel(num_classes=10).to(config.device)
    # rl_agent = RLAgent(
    #     feature_dim=config.feature_dim,
    #     device=config.device,
    #     lr=config.rl_lr
    # )
    #
    # target_model.load_state_dict(checkpoint['target_model_state_dict'])
    # rl_agent.net.load_state_dict(checkpoint['rl_agent_network_state_dict'])
    #
    # # 在创建选择器后立即添加诊断
    # print("=" * 60)
    # print("RL智能体详细诊断")
    # print("=" * 60)
    #
    # # 1. 检查网络架构
    # print("1. 检查RL智能体网络架构:")
    # print(rl_agent.net)
    #
    # # 2. 检查网络参数
    # print("\n2. 检查网络参数:")
    # all_zero = True
    # for name, param in rl_agent.net.named_parameters():
    #     if param.requires_grad:
    #         param_min = param.min().item()
    #         param_max = param.max().item()
    #         param_mean = param.mean().item()
    #         print(f"  {name}: shape={param.shape}, min={param_min:.6f}, max={param_max:.6f}, mean={param_mean:.6f}")
    #         if abs(param_mean) > 1e-6:  # 如果有非零值
    #             all_zero = False
    #
    # if all_zero:
    #     print("⚠️  警告: 所有网络参数都是0或接近0!")
    # # 创建选择器
    # selector = DataSelector(target_model, rl_agent)
    #
    # if args.mode == 'select':
    #     # 选择数据
    #     train_loader, _, full_train_loader, _ = get_cifar10_loaders(
    #         batch_size=config.batch_size
    #     )
    #
    #     save_path = 'results/selected_indices.pth' if args.save_results else None
    #     selected_indices, _ = selector.select_subset(
    #         full_train_loader,
    #         threshold=config.threshold,
    #         selection_ratio=config.selection_ratio,
    #         save_path=save_path
    #     )
    #
    #     print(f"\n选择完成!")
    #     print(f"选择了 {len(selected_indices)} 个样本")
    #     print(f"选择比例: {len(selected_indices) / 50000:.2%}")
    #
    #     # 保存选择的索引
    #     if args.save_results:
    #         with open('results/selected_indices.txt', 'w') as f:
    #             for idx in selected_indices:
    #                 f.write(f"{idx}\n")
    #
    # elif args.mode == 'test':
        # 加载之前选择的索引
        # try:
        #     with open('results/selected_indices.json', 'r') as f:
        #         import json
        #         results = json.load(f)
        #         selected_indices = results['selected_indices']
        # except:
        #     print("未找到选择的索引文件，请先运行选择模式")
        #     return
        #
        # # 在选定数据上训练测试
        # best_acc = train_on_selected_data(selected_indices)
        #
        # # 作为对比，在全数据上训练
        # print("\n" + "=" * 50)
        # print("作为对比，在全数据上训练:")
        # print("=" * 50)
    all_indices = list(range(50000))
    best_acc_full = train_on_selected_data(all_indices)

        # print("\n" + "=" * 50)
        # print("结果对比:")
        # print(f"  全数据训练最佳准确率: {100. * best_acc_full:.2f}%")
        # print(f"  选定数据训练最佳准确率: {100. * best_acc:.2f}%")
        # print(f"  性能保留率: {best_acc / best_acc_full:.2%}")
        # print("=" * 50)
        #
        # # ========== 添加：保存结果到文件 ==========
        # import json
        # import os
        # from datetime import datetime
        #
        # # 创建结果字典
        # results = {
        #     "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        #     "checkpoint_used": args.checkpoint,
        #     "num_selected_samples": len(selected_indices),
        #     "selection_ratio": len(selected_indices) / 50000,
        #     "full_data_accuracy": float(best_acc_full),
        #     "selected_data_accuracy": float(best_acc),
        #     "performance_retention": float(best_acc / best_acc_full),
        #     "test_config": {
        #         "num_epochs": 200,
        #         "batch_size": config.batch_size,
        #         "learning_rate": 0.05
        #     }
        # }


if __name__ == '__main__':
    main()

