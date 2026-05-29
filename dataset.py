"""
数据加载模块
============
从 JSONL 数据文件加载打字数据，转换为 PyTorch 数据集。
"""

import json
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import List, Tuple

from features import extract_bigram_features, FEATURE_DIM


class TypingDataset(Dataset):
    """
    打字数据集。

    每个样本是一个 bigram（相邻字母对）的特征 -> 间隔时间(ms) 映射。
    这样做而不是整个序列预测的好处：
    1. 数据量大幅增加（每个拼音贡献多个样本）
    2. 模型更简单，更容易学到规律
    3. 推理时顺序拼接即可
    """

    def __init__(self, data_path: str, max_interval_ms: float = 1000.0):
        self.samples: List[Tuple[np.ndarray, float]] = []
        self.max_interval = max_interval_ms

        data_file = Path(data_path)
        if not data_file.exists():
            print(f"[WARNING] 数据文件不存在: {data_path}")
            return

        with open(data_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                self._process_record(record)

        print(f"[数据集] 从 {data_path} 加载了 {len(self.samples)} 个样本")

    def _process_record(self, record: dict):
        """从一条打字记录中提取所有 bigram 样本"""
        pinyin = record["pinyin"]
        intervals = record["intervals_ms"]

        sentence_ctx = None
        if record.get("mode") == "sentence":
            sentence_ctx = {
                "word_index": record["word_index"],
                "total_words": record["total_words"],
            }

        features = extract_bigram_features(pinyin, sentence_ctx)

        # features 和 intervals 长度应该相同（都是 len(pinyin)-1）
        assert len(features) == len(intervals), \
            f"特征数量({len(features)}) != 间隔数量({len(intervals)}) for '{pinyin}'"

        for feat, interval in zip(features, intervals):
            # 过滤掉异常值（太慢的可能是走神了）
            if 0 < interval < self.max_interval:
                self.samples.append((feat, interval))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        feat, interval = self.samples[idx]
        return (
            torch.tensor(feat, dtype=torch.float32),
            torch.tensor(interval, dtype=torch.float32),
        )


class SequenceDataset(Dataset):
    """
    序列数据集：每个样本是整个拼音的特征序列 -> 间隔序列。
    用于序列模型（如 GRU）训练。
    """
    MAX_SEQ = 6  # 最多 6 个 bigram

    def __init__(self, data_path: str, max_interval_ms: float = 1000.0):
        self.samples = []
        self.max_interval = max_interval_ms

        data_file = Path(data_path)
        if not data_file.exists():
            print(f"[WARNING] 数据文件不存在: {data_path}")
            return

        with open(data_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                self._process_record(record)

        print(f"[序列数据集] 从 {data_path} 加载了 {len(self.samples)} 个序列")

    def _process_record(self, record: dict):
        pinyin = record["pinyin"]
        intervals = record["intervals_ms"]

        sentence_ctx = None
        if record.get("mode") == "sentence":
            sentence_ctx = {
                "word_index": record["word_index"],
                "total_words": record["total_words"],
            }

        features = extract_bigram_features(pinyin, sentence_ctx)

        if len(features) != len(intervals):
            return

        # 检查所有间隔是否在合理范围内
        if any(iv <= 0 or iv >= self.max_interval for iv in intervals):
            return

        # 填充到固定长度
        feat_matrix = np.zeros((self.MAX_SEQ, FEATURE_DIM), dtype=np.float32)
        target = np.zeros(self.MAX_SEQ, dtype=np.float32)
        mask = np.zeros(self.MAX_SEQ, dtype=np.float32)

        seq_len = min(len(features), self.MAX_SEQ)
        for i in range(seq_len):
            feat_matrix[i] = features[i]
            target[i] = intervals[i]
            mask[i] = 1.0

        self.samples.append((feat_matrix, target, mask))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        feat, target, mask = self.samples[idx]
        return (
            torch.tensor(feat, dtype=torch.float32),
            torch.tensor(target, dtype=torch.float32),
            torch.tensor(mask, dtype=torch.float32),
        )


def get_data_stats(data_path: str) -> dict:
    """获取数据集的统计信息"""
    data_file = Path(data_path)
    if not data_file.exists():
        return {"count": 0}

    all_intervals = []
    pinyin_counts = {}
    bigram_counts = {}

    with open(data_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            pinyin = record["pinyin"]
            intervals = record["intervals_ms"]

            pinyin_counts[pinyin] = pinyin_counts.get(pinyin, 0) + 1
            all_intervals.extend(intervals)

            chars = list(pinyin)
            for i in range(1, len(chars)):
                bg = f"{chars[i-1]}->{chars[i]}"
                bigram_counts[bg] = bigram_counts.get(bg, 0) + 1

    if not all_intervals:
        return {"count": 0}

    intervals = np.array(all_intervals)
    return {
        "count": len(all_intervals),
        "records": sum(pinyin_counts.values()),
        "unique_pinyin": len(pinyin_counts),
        "unique_bigrams": len(bigram_counts),
        "mean_ms": float(np.mean(intervals)),
        "std_ms": float(np.std(intervals)),
        "median_ms": float(np.median(intervals)),
        "min_ms": float(np.min(intervals)),
        "max_ms": float(np.max(intervals)),
        "p10_ms": float(np.percentile(intervals, 10)),
        "p90_ms": float(np.percentile(intervals, 90)),
    }


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/typing_data.jsonl"
    stats = get_data_stats(path)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
