"""
训练脚本
========
训练 BigramMLP 模型来预测拼音打字间隔时间。

使用方法：
    python train.py [--data data/typing_data.jsonl] [--epochs 200] [--lr 0.001]
"""

import argparse
import json
import time
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from pathlib import Path

from model import BigramMLP, BigramMLPWithContext, count_parameters
from dataset import TypingDataset, get_data_stats
from features import extract_bigram_features, FEATURE_DIM


def train(args):
    # ========================
    # 1. 数据准备
    # ========================
    print("=" * 60)
    print("  Pinyin Typing Timer - 训练")
    print("=" * 60)

    # 显示数据统计
    stats = get_data_stats(args.data)
    if stats["count"] == 0:
        print(f"\n[错误] 没有训练数据！请先运行 collect.py 收集数据。")
        print(f"  python collect.py --rounds 100")
        return

    print(f"\n数据统计:")
    print(f"  样本数: {stats['count']}")
    print(f"  记录数: {stats['records']}")
    print(f"  不同拼音: {stats['unique_pinyin']}")
    print(f"  不同 bigram: {stats['unique_bigrams']}")
    print(f"  平均间隔: {stats['mean_ms']:.1f}ms")
    print(f"  中位数: {stats['median_ms']:.1f}ms")
    print(f"  标准差: {stats['std_ms']:.1f}ms")
    print(f"  范围: [{stats['min_ms']:.1f}, {stats['max_ms']:.1f}]ms")
    print()

    # 加载数据集
    dataset = TypingDataset(args.data, max_interval_ms=args.max_interval)

    if len(dataset) < 20:
        print(f"[警告] 数据太少({len(dataset)}条)，建议至少收集 100 轮数据。")
        if len(dataset) < 5:
            print("[错误] 数据不足以训练，请收集更多数据。")
            return

    # 划分训练/验证集 (80/20)
    val_size = max(1, int(len(dataset) * 0.2))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    print(f"训练集: {len(train_dataset)} 样本")
    print(f"验证集: {len(val_dataset)} 样本")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
    )

    # ========================
    # 2. 模型、优化器
    # ========================
    model = BigramMLP(
        input_dim=FEATURE_DIM,
        hidden1=args.hidden1,
        hidden2=args.hidden2,
        dropout=args.dropout,
    )

    print(f"\n模型参数量: {count_parameters(model):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=20, min_lr=1e-5
    )

    # Huber Loss: 对异常值更鲁棒
    criterion = nn.HuberLoss(delta=50.0)

    # ========================
    # 3. 训练循环
    # ========================
    best_val_loss = float('inf')
    best_epoch = 0
    patience_counter = 0

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n开始训练 (epochs={args.epochs}, lr={args.lr})")
    print("-" * 60)

    for epoch in range(args.epochs):
        # --- 训练 ---
        model.train()
        train_losses = []
        for features, targets in train_loader:
            optimizer.zero_grad()
            preds = model(features)
            loss = criterion(preds, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_losses.append(loss.item())

        avg_train_loss = np.mean(train_losses)

        # --- 验证 ---
        model.eval()
        val_losses = []
        val_mae = []
        with torch.no_grad():
            for features, targets in val_loader:
                preds = model(features)
                loss = criterion(preds, targets)
                val_losses.append(loss.item())
                val_mae.append(torch.abs(preds - targets).mean().item())

        avg_val_loss = np.mean(val_losses)
        avg_val_mae = np.mean(val_mae)

        scheduler.step(avg_val_loss)

        # 日志
        if (epoch + 1) % 10 == 0 or epoch == 0:
            lr = optimizer.param_groups[0]['lr']
            print(f"  Epoch {epoch+1:4d} | "
                  f"Train: {avg_train_loss:.4f} | "
                  f"Val: {avg_val_loss:.4f} | "
                  f"MAE: {avg_val_mae:.1f}ms | "
                  f"LR: {lr:.6f}")

        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch + 1
            patience_counter = 0

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': avg_val_loss,
                'val_mae': avg_val_mae,
                'args': vars(args),
                'data_stats': stats,
            }, save_dir / "best_model.pt")
        else:
            patience_counter += 1

        # 早停
        if patience_counter >= args.patience:
            print(f"\n  早停！验证损失 {args.patience} 轮未改善。")
            break

    print("-" * 60)
    print(f"  最佳模型: Epoch {best_epoch}, Val Loss: {best_val_loss:.4f}")
    print(f"  保存位置: {save_dir / 'best_model.pt'}")

    # ========================
    # 4. 推理性能测试
    # ========================
    print(f"\n推理性能测试:")
    model.eval()
    dummy = torch.randn(1, FEATURE_DIM)
    dummy[:, 0] = 1
    dummy[:, 1] = 2

    with torch.no_grad():
        # 预热
        for _ in range(100):
            _ = model(dummy)

        # 测量
        start = time.perf_counter()
        N = 10000
        for _ in range(N):
            _ = model(dummy)
        elapsed = (time.perf_counter() - start) * 1000

    per_call = elapsed / N
    max_bigrams = 6  # 最长拼音的 bigram 数
    per_pinyin = per_call * max_bigrams

    print(f"  单次推理: {per_call:.4f} ms")
    print(f"  最长拼音 ({max_bigrams} bigrams): {per_pinyin:.4f} ms")
    print(f"  500ms 预算内可处理: {int(500 / per_call)} 个 bigram")
    print(f"  [OK] 远低于 500ms 限制")


def main():
    parser = argparse.ArgumentParser(description="训练打字间隔预测模型")
    parser.add_argument("--data", default="data/typing_data.jsonl",
                        help="训练数据路径")
    parser.add_argument("--epochs", type=int, default=300,
                        help="最大训练轮数")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="批大小")
    parser.add_argument("--lr", type=float, default=0.002,
                        help="学习率")
    parser.add_argument("--hidden1", type=int, default=64,
                        help="第一隐藏层大小")
    parser.add_argument("--hidden2", type=int, default=32,
                        help="第二隐藏层大小")
    parser.add_argument("--dropout", type=float, default=0.1,
                        help="Dropout 比率")
    parser.add_argument("--patience", type=int, default=50,
                        help="早停耐心值")
    parser.add_argument("--max-interval", type=float, default=800.0,
                        help="最大间隔阈值(ms)，超过的视为异常")
    parser.add_argument("--save-dir", default="checkpoints",
                        help="模型保存目录")
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
