# train.py
import argparse
import matplotlib.pyplot as plt

from config import config
from data_loader import get_cifar10_loaders
from trainer import RLSelectorTrainer
from utils import plot_training_results


def main():
    parser = argparse.ArgumentParser(description='训练 RL-Selector')
    parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--selection-ratio', type=float, default=0.8, help='目标选择比例')
    parser.add_argument('--resume', action='store_true', help='从检查点恢复训练')
    args = parser.parse_args()

    # 获取数据
    train_loader, test_loader, full_train_loader, classes = get_cifar10_loaders(
        batch_size=config.batch_size
    )

    print(f"数据集: CIFAR-10")
    print(f"训练样本数: {len(train_loader.dataset)}")
    print(f"测试样本数: {len(test_loader.dataset)}")

    # 创建训练器
    trainer = RLSelectorTrainer(train_loader, num_classes=config.num_classes)

    # 恢复训练（如果指定）
    if args.resume:
        trainer.load_checkpoint()

    # 训练
    losses, accuracies = trainer.train(
        num_epochs=args.epochs,
        expected_ratio=args.selection_ratio
    )

    # 绘制训练结果
    plot_training_results(losses, accuracies)

    print("\n训练完成!")
    print(f"目标模型最终准确率: {accuracies[-1]:.2%}")


if __name__ == '__main__':
    main()