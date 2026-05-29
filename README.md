# Pinyin Typing Timer - 拼音打字时间预测模型

输入拼音，预测每个字母之间的打字间隔时间（ms）。

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 收集数据（建议至少 100 轮）
python collect.py --rounds 100

# 3. 训练模型
python train.py

# 4. 预测
python predict.py zhong guo ren
python predict.py --interactive
```

## 项目结构

```
F:\type_timing_model\
├── collect.py      # CLI 数据收集器（按显示的拼音打字，记录精确 timing）
├── features.py     # 特征工程（QWERTY 距离、手指分配、位置编码等）
├── dataset.py      # 数据加载和 PyTorch Dataset
├── model.py        # BigramMLP 模型定义
├── train.py        # 训练脚本
├── predict.py      # 推理接口
├── data/
│   └── typing_data.jsonl   # 收集的打字数据
└── checkpoints/
    └── best_model.pt       # 训练好的模型
```

## 模型设计

- **输入**: 拼音字符串中相邻字母对(bigram)的特征向量(11维)
  - 字母 embedding (8维×2)
  - QWERTY 键盘物理距离
  - 同手/同指标记
  - 位置比例
  - 拼音长度
- **输出**: 预测的间隔时间(ms)
- **结构**: 3层MLP (25→64→32→1)，参数量 < 3000
- **推理性能**: 单个拼音 < 0.1ms（远低于500ms限制）

## 数据格式 (JSONL)

```json
{"pinyin": "zhong", "keystrokes": [{"char": "z", "timestamp": 0.0}, ...], "intervals_ms": [45.2, 32.1, ...]}
```
