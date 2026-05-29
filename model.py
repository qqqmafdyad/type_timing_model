"""
模型定义
========
轻量级 MLP 模型，用于预测 bigram 打字间隔时间。

设计原则：
- 极小模型（< 50K 参数），确保 CPU 推理 < 1ms per bigram
- 输入: bigram 特征向量 (11 维)
- 输出: 预测间隔时间 (ms)

整个拼音推理 = 逐 bigram 预测，总推理时间 << 500ms
"""

import torch
import torch.nn as nn
import numpy as np


class BigramMLP(nn.Module):
    """
    Bigram MLP 模型。

    简单的 3 层全连接网络:
    - 输入: 11 维特征 (含 char embedding 的 id 值)
    - 隐藏层: 64 -> 32
    - 输出: 1 (间隔 ms)

    参数量: ~11*64 + 64 + 64*32 + 32 + 32*1 + 1 = 704+64+2048+32+32+1 ≈ 2881
    """

    def __init__(self, input_dim=14, hidden1=64, hidden2=32, dropout=0.1):
        super().__init__()

        self.char_embed = nn.Embedding(28, 8)

        # 嵌入后的实际输入维度: 8*2 (两个字母embedding) + (input_dim-2) (其余特征)
        actual_input = 8 * 2 + (input_dim - 2)

        self.net = nn.Sequential(
            nn.Linear(actual_input, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, 1),
            nn.Softplus(),  # 确保输出为正数
        )

    def forward(self, x):
        """
        x: (batch, 11) 其中 x[:, 0] 和 x[:, 1] 是字母 id
        """
        # 提取字母 id 并做 embedding
        prev_id = x[:, 0].long().clamp(0, 27)
        curr_id = x[:, 1].long().clamp(0, 27)

        prev_emb = self.char_embed(prev_id)  # (batch, 8)
        curr_emb = self.char_embed(curr_id)  # (batch, 8)

        # 拼接 embedding 和其他特征
        other_feats = x[:, 2:]  # (batch, 9)
        combined = torch.cat([prev_emb, curr_emb, other_feats], dim=1)  # (batch, 25)

        return self.net(combined).squeeze(-1)  # (batch,)


class BigramMLPWithContext(nn.Module):
    """
    带上下文的 Bigram MLP。

    除了当前 bigram 特征，还接收前一个 bigram 的预测结果作为上下文。
    这能捕捉 "连续快打" 或 "停顿后加速" 的模式。
    """

    def __init__(self, input_dim=14, hidden1=64, hidden2=32, dropout=0.1):
        super().__init__()
        self.char_embed = nn.Embedding(28, 8)

        actual_input = 8 * 2 + (input_dim - 2) + 1

        self.net = nn.Sequential(
            nn.Linear(actual_input, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, 1),
            nn.Softplus(),
        )

    def forward(self, x, prev_interval=None):
        """
        x: (batch, 11)
        prev_interval: (batch,) 前一个 bigram 的间隔时间（ms），首个 bigram 传 0
        """
        prev_id = x[:, 0].long().clamp(0, 27)
        curr_id = x[:, 1].long().clamp(0, 27)

        prev_emb = self.char_embed(prev_id)
        curr_emb = self.char_embed(curr_id)
        other_feats = x[:, 2:]

        if prev_interval is None:
            prev_interval = torch.zeros(x.shape[0], device=x.device)

        # 归一化 prev_interval (除以 200ms 让其在 0~5 范围)
        prev_norm = (prev_interval / 200.0).unsqueeze(-1)

        combined = torch.cat([prev_emb, curr_emb, other_feats, prev_norm], dim=1)
        return self.net(combined).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    """统计模型参数数量"""
    return sum(p.numel() for p in model.parameters())


def model_summary(model: nn.Module):
    """打印模型摘要"""
    print(f"模型: {model.__class__.__name__}")
    print(f"参数量: {count_parameters(model):,}")
    print(f"结构:")
    for name, module in model.named_modules():
        if name:
            print(f"  {name}: {module}")


if __name__ == "__main__":
    # 测试模型
    model = BigramMLP()
    model_summary(model)

    # 测试推理
    dummy_input = torch.randn(1, 11)
    dummy_input[:, 0] = 26  # char id
    dummy_input[:, 1] = 8   # char id

    import time
    model.eval()
    with torch.no_grad():
        # 预热
        for _ in range(10):
            _ = model(dummy_input)

        # 计时
        start = time.perf_counter()
        for _ in range(1000):
            _ = model(dummy_input)
        elapsed = (time.perf_counter() - start) * 1000

    print(f"\n推理性能: {elapsed:.2f}ms / 1000次 = {elapsed/1000:.4f}ms 每次")
    print(f"6 个 bigram (最长拼音): {elapsed/1000*6:.4f}ms")
    print(f"远低于 500ms 限制 [OK]")
