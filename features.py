"""
特征工程模块
============
将原始拼音字符串转换为模型可用的特征向量。

核心特征：
1. Bigram 编码 (前一个字母 + 当前字母)
2. QWERTY 键盘物理距离
3. 同手/换手标记
4. 同指/换指标记
5. 字母在拼音中的位置
"""

import numpy as np
from typing import List, Tuple

# QWERTY 键盘坐标 (行, 列)，单位约 19mm 标准键距
QWERTY_POS = {
    'q': (0, 0),    'w': (0, 1),    'e': (0, 2),    'r': (0, 3),    't': (0, 4),
    'y': (0, 5),    'u': (0, 6),    'i': (0, 7),    'o': (0, 8),    'p': (0, 9),
    'a': (1, 0),    's': (1, 1),    'd': (1, 2),    'f': (1, 3),    'g': (1, 4),
    'h': (1, 5),    'j': (1, 6),    'k': (1, 7),    'l': (1, 8),
    'z': (2, 0),    'x': (2, 1),    'c': (2, 2),    'v': (2, 3),    'b': (2, 4),
    'n': (2, 5),    'm': (2, 6),
}

# 每行有 offset（QWERTY 键盘各行错开）
ROW_OFFSET = {0: 0.0, 1: 0.25, 2: 0.75}

# 手指分配 (0-3=左小指到食指, 4-7=右食指到小指)
FINGER_MAP = {
    'q': 0, 'a': 0, 'z': 0,
    'w': 1, 's': 1, 'x': 1,
    'e': 2, 'd': 2, 'c': 2,
    'r': 3, 'f': 3, 'v': 3, 't': 3, 'g': 3, 'b': 3,
    'y': 4, 'h': 4, 'n': 4, 'u': 4, 'j': 4, 'm': 4,
    'i': 5, 'k': 5,
    'o': 6, 'l': 6,
    'p': 7,
}

# 手分配 (0=左手, 1=右手)
HAND_MAP = {k: (0 if v <= 3 else 1) for k, v in FINGER_MAP.items()}

# 字母到 index
CHAR_VOCAB = {c: i + 1 for i, c in enumerate("abcdefghijklmnopqrstuvwxyz")}
CHAR_VOCAB["<pad>"] = 0
VOCAB_SIZE = 28  # 26 letters + pad + unknown


def key_distance(c1: str, c2: str) -> float:
    """计算两个键之间的欧几里得距离（考虑行偏移）"""
    if c1 not in QWERTY_POS or c2 not in QWERTY_POS:
        return 0.0
    r1, col1 = QWERTY_POS[c1]
    r2, col2 = QWERTY_POS[c2]
    # 考虑行偏移
    x1 = col1 + ROW_OFFSET[r1]
    x2 = col2 + ROW_OFFSET[r2]
    y1, y2 = r1, r2
    return np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def same_hand(c1: str, c2: str) -> bool:
    return HAND_MAP.get(c1, -1) == HAND_MAP.get(c2, -2)


def same_finger(c1: str, c2: str) -> bool:
    return FINGER_MAP.get(c1, -1) == FINGER_MAP.get(c2, -2)


def extract_bigram_features(pinyin: str, sentence_ctx: dict = None) -> List[np.ndarray]:
    """
    对一个拼音的每个 bigram (相邻字母对) 提取特征向量。

    输入: "zhong"
    输出: 4 个特征向量 (z->h, h->o, o->n, n->g)

    每个特征向量包含:
        [0]  prev_char_id       前一个字母编码 (1-26)
        [1]  curr_char_id       当前字母编码 (1-26)
        [2]  distance           物理键距
        [3]  same_hand          是否同手 (0/1)
        [4]  same_finger        是否同指 (0/1)
        [5]  prev_finger        前一个手指编号 (0-7)
        [6]  curr_finger        当前手指编号 (0-7)
        [7]  prev_row           前一个键的行号 (0-2)
        [8]  curr_row           当前键的行号 (0-2)
        [9]  position_ratio     当前位置在整个拼音中的比例 (0-1)
        [10] pinyin_length      拼音总长度 (归一化)
        [11] is_sentence_mode   是否长句模式 (0/1)
        [12] is_word_start      是否词首 bigram (句子模式下第一个 bigram)
        [13] word_position_ratio 词在句中的位置比例 (0-1)

    sentence_ctx: {"word_index": int, "total_words": int} 或 None
    """
    chars = list(pinyin.lower())
    features = []

    is_sentence = 1.0 if sentence_ctx else 0.0
    word_pos_ratio = 0.0
    if sentence_ctx and sentence_ctx["total_words"] > 1:
        word_pos_ratio = sentence_ctx["word_index"] / (sentence_ctx["total_words"] - 1)

    for i in range(1, len(chars)):
        prev_c = chars[i - 1]
        curr_c = chars[i]

        feat = np.array([
            CHAR_VOCAB.get(prev_c, 0),                        # [0] prev char id
            CHAR_VOCAB.get(curr_c, 0),                        # [1] curr char id
            key_distance(prev_c, curr_c),                     # [2] distance
            float(same_hand(prev_c, curr_c)),                 # [3] same hand
            float(same_finger(prev_c, curr_c)),               # [4] same finger
            FINGER_MAP.get(prev_c, 0),                        # [5] prev finger
            FINGER_MAP.get(curr_c, 0),                        # [6] curr finger
            QWERTY_POS.get(prev_c, (0, 0))[0],               # [7] prev row
            QWERTY_POS.get(curr_c, (0, 0))[0],               # [8] curr row
            i / len(chars),                                   # [9] position ratio
            len(chars) / 7.0,                                 # [10] pinyin len (norm)
            is_sentence,                                      # [11] sentence mode
            1.0 if (is_sentence and i == 1) else 0.0,         # [12] word start bigram
            word_pos_ratio,                                   # [13] word position
        ], dtype=np.float32)

        features.append(feat)

    return features


FEATURE_DIM = 14


def extract_sequence_features(pinyin: str) -> np.ndarray:
    """
    提取整个拼音序列的特征矩阵。

    返回: shape (max_len-1, feature_dim) 的数组，不足的部分用 0 填充
    max_len = 7 (最长拼音如 zhuang, shuang 是 6-7 个字母)
    """
    MAX_LEN = 7
    features = extract_bigram_features(pinyin)

    # 填充到固定长度
    result = np.zeros((MAX_LEN - 1, FEATURE_DIM), dtype=np.float32)
    seq_len = min(len(features), MAX_LEN - 1)

    for i in range(seq_len):
        result[i] = features[i]

    return result


def extract_sequence_features_with_mask(pinyin: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    提取特征 + mask。

    返回:
        features: shape (6, 11)
        mask: shape (6,)  1=有数据, 0=padding
    """
    MAX_SEQ = 6  # 最多 6 个 bigram (7字母拼音)
    features = extract_bigram_features(pinyin)

    feat_matrix = np.zeros((MAX_SEQ, FEATURE_DIM), dtype=np.float32)
    mask = np.zeros(MAX_SEQ, dtype=np.float32)

    seq_len = min(len(features), MAX_SEQ)
    for i in range(seq_len):
        feat_matrix[i] = features[i]
        mask[i] = 1.0

    return feat_matrix, mask
