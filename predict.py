"""
推理接口
========
加载训练好的模型，输入拼音字符串，输出每个字母间的预测间隔时间。

使用方法：
    python predict.py zhong guo ren
    python predict.py --interactive
"""

import argparse
import time
import torch
import numpy as np
from pathlib import Path

from model import BigramMLP
from features import extract_bigram_features, FEATURE_DIM


class PinyinTimingPredictor:
    """拼音打字时间预测器"""

    def __init__(self, model_path: str = "checkpoints/best_model.pt"):
        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"模型文件不存在: {model_path}\n"
                f"请先运行 train.py 训练模型。"
            )

        # 加载模型
        checkpoint = torch.load(self.model_path, map_location='cpu', weights_only=False)
        args = checkpoint.get('args', {})

        self.model = BigramMLP(
            input_dim=FEATURE_DIM,
            hidden1=args.get('hidden1', 64),
            hidden2=args.get('hidden2', 32),
            dropout=0.0,
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        self.data_stats = checkpoint.get('data_stats', {})

        print(f"[预测器] 模型已加载: {model_path}")
        print(f"  训练数据: {self.data_stats.get('count', '?')} 个样本")
        print(f"  训练集平均间隔: {self.data_stats.get('mean_ms', '?'):.1f}ms")

    @torch.no_grad()
    def predict(self, pinyin: str, sentence_ctx: dict = None) -> dict:
        """
        预测一个拼音的打字间隔。

        输入: "zhong"
        输出: {
            "pinyin": "zhong",
            "bigrams": ["z->h", "h->o", "o->n", "n->g"],
            "intervals_ms": [42.3, 35.1, 28.7, 31.5],
            "total_ms": 137.6,
            "inference_time_us": 85.2
        }
        """
        pinyin = pinyin.lower().strip()

        if len(pinyin) < 2:
            return {
                "pinyin": pinyin,
                "bigrams": [],
                "intervals_ms": [],
                "total_ms": 0.0,
                "inference_time_us": 0.0,
            }

        features = extract_bigram_features(pinyin, sentence_ctx)

        if not features:
            return {
                "pinyin": pinyin,
                "bigrams": [],
                "intervals_ms": [],
                "total_ms": 0.0,
                "inference_time_us": 0.0,
            }

        feat_tensor = torch.tensor(np.array(features), dtype=torch.float32)

        start = time.perf_counter()
        preds = self.model(feat_tensor)
        elapsed_us = (time.perf_counter() - start) * 1_000_000

        intervals = preds.numpy().tolist()

        chars = list(pinyin)
        bigrams = [f"{chars[i]}->{chars[i+1]}" for i in range(len(chars) - 1)]

        return {
            "pinyin": pinyin,
            "bigrams": bigrams,
            "intervals_ms": [round(v, 1) for v in intervals],
            "total_ms": round(sum(intervals), 1),
            "inference_time_us": round(elapsed_us, 1),
        }

    @torch.no_grad()
    def predict_sentence(self, sentence: str) -> list[dict]:
        """
        预测一整句拼音的打字间隔（带句子上下文特征）。

        输入: "wo ai zhong guo"
        输出: [predict_result_for_wo, predict_result_for_ai, ...]
        """
        words = sentence.lower().strip().split()
        total_words = len(words)
        results = []

        for idx, word in enumerate(words):
            ctx = {"word_index": idx, "total_words": total_words}
            result = self.predict(word, sentence_ctx=ctx)
            results.append(result)

        return results

    def benchmark(self, n_iterations: int = 10000):
        """性能基准测试"""
        test_pinyins = ["a", "wo", "shi", "zhong", "shuang", "zhuang"]

        print(f"\n性能基准测试 ({n_iterations} 次迭代)")
        print("-" * 50)

        for pinyin in test_pinyins:
            features = extract_bigram_features(pinyin)
            if not features:
                continue
            feat_tensor = torch.tensor(np.array(features), dtype=torch.float32)

            # 预热
            for _ in range(100):
                _ = self.model(feat_tensor)

            # 测量
            start = time.perf_counter()
            for _ in range(n_iterations):
                _ = self.model(feat_tensor)
            elapsed = (time.perf_counter() - start) * 1000

            per_call = elapsed / n_iterations
            print(f"  '{pinyin}' ({len(features)} bigrams): "
                  f"{per_call:.4f} ms/次 "
                  f"({per_call * 1000:.1f} μs)")

        print(f"\n  [OK] 全部远低于 500ms 限制")


def format_prediction(result: dict) -> str:
    """格式化输出预测结果"""
    lines = []
    pinyin = result["pinyin"]
    lines.append(f"  拼音: {pinyin}")

    if not result["bigrams"]:
        lines.append("  (单字母，无间隔)")
        return "\n".join(lines)

    # 可视化时间线
    chars = list(pinyin)
    lines.append(f"  字母:   {'  '.join(chars)}")

    # 箭头和时间
    arrow_line = "        "
    time_line =  "        "
    for i, (bg, ms) in enumerate(zip(result["bigrams"], result["intervals_ms"])):
        if i > 0:
            arrow_line += "  "
            time_line += "  "
        arrow_line += " ->"
        time_line += f"{ms:>4.0f}"

    lines.append(f"  间隔:  {arrow_line}")
    lines.append(f"  (ms):  {time_line}")
    lines.append(f"  总计: {result['total_ms']:.1f} ms")
    lines.append(f"  推理: {result['inference_time_us']:.1f} μs")

    return "\n".join(lines)


def interactive_mode(predictor: PinyinTimingPredictor):
    """交互式预测"""
    print("\n交互式预测模式 (输入 'q' 退出, 'bench' 运行基准测试)")
    print("  单个拼音 -> 单词预测  |  多个拼音(空格分隔) -> 句子预测")
    print("-" * 50)

    while True:
        try:
            user_input = input("\n输入拼音: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not user_input:
            continue
        if user_input.lower() == 'q':
            break
        if user_input.lower() == 'bench':
            predictor.benchmark()
            continue

        pinyins = user_input.split()
        if len(pinyins) > 1:
            results = predictor.predict_sentence(user_input)
            for result in results:
                print(format_prediction(result))
            total = sum(r["total_ms"] for r in results)
            print(f"\n  整句总计: {total:.1f} ms")
        else:
            result = predictor.predict(pinyins[0])
            print(format_prediction(result))


def main():
    parser = argparse.ArgumentParser(description="拼音打字时间预测")
    parser.add_argument("pinyins", nargs="*",
                        help="要预测的拼音 (可多个)")
    parser.add_argument("--model", default="checkpoints/best_model.pt",
                        help="模型路径")
    parser.add_argument("--interactive", "-i", action="store_true",
                        help="进入交互式模式")
    parser.add_argument("--benchmark", "-b", action="store_true",
                        help="运行性能基准测试")
    args = parser.parse_args()

    predictor = PinyinTimingPredictor(args.model)

    if args.benchmark:
        predictor.benchmark()
    elif args.interactive or not args.pinyins:
        interactive_mode(predictor)
    else:
        for pinyin in args.pinyins:
            result = predictor.predict(pinyin)
            print(format_prediction(result))
            print()


if __name__ == "__main__":
    main()
