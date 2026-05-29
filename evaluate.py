"""
评估脚本
========
让用户实时打一组拼音，记录真实间隔，与模型预测结果逐 bigram 对比。

使用方法：
    单词模式: python evaluate.py [--n 10]
    长句模式: python evaluate.py --sentence [--n 8]
"""

import argparse
import random
import sys
import time
import numpy as np

from collect import PINYIN_LIST, get_key
from predict import PinyinTimingPredictor


def collect_typing(pinyin: str) -> dict | None:
    """让用户打一个拼音，返回间隔数据。按 ESC 跳过。"""
    print(f"\n  请打: \033[1;36m{pinyin}\033[0m  ", end="", flush=True)

    keystrokes = []
    expected_chars = list(pinyin)
    i = 0

    while i < len(expected_chars):
        ch, t = get_key()

        if ch == '\x1b':
            print("  [跳过]")
            return None

        if ch in ('\x08', '\x7f'):
            if keystrokes:
                keystrokes.pop()
                i -= 1
                print('\b \b', end='', flush=True)
            continue

        if ch.lower() == expected_chars[i]:
            keystrokes.append({"char": ch.lower(), "timestamp": t})
            print(f"\033[1;32m{ch}\033[0m", end="", flush=True)
            i += 1
            continue

        print(f"\033[1;31mx\033[0m\b \b", end="", flush=True)

    intervals_ms = []
    for j in range(1, len(keystrokes)):
        dt = (keystrokes[j]["timestamp"] - keystrokes[j - 1]["timestamp"]) * 1000
        intervals_ms.append(round(dt, 2))

    total = sum(intervals_ms)
    print(f"  \033[0;33m({total:.0f}ms)\033[0m")

    return {
        "pinyin": pinyin,
        "intervals_ms": intervals_ms,
    }


def show_comparison(pinyin: str, actual: list[float], predicted: list[float]):
    """逐 bigram 对比打印"""
    chars = list(pinyin)
    bigrams = [f"{chars[i]}->{chars[i+1]}" for i in range(len(chars) - 1)]

    n = len(bigrams)
    errors = [actual[i] - predicted[i] for i in range(n)]
    abs_errors = [abs(e) for e in errors]

    col_w = 10

    header = f"  {'Bigram':<8}"
    for bg in bigrams:
        header += f"{bg:^{col_w}}"
    header += f"  {'Total':^{col_w}}"
    print(header)
    print("  " + "-" * (8 + col_w * (n + 1)))

    row_actual = f"  {'实际':<6}"
    for v in actual:
        row_actual += f"{v:^{col_w}.1f}"
    row_actual += f"  {sum(actual):^{col_w}.1f}"
    print(row_actual)

    row_pred = f"  {'预测':<6}"
    for v in predicted:
        row_pred += f"{v:^{col_w}.1f}"
    row_pred += f"  {sum(predicted):^{col_w}.1f}"
    print(row_pred)

    row_err = f"  {'误差':<6}"
    for e in errors:
        sign = "+" if e >= 0 else ""
        row_err += f"{sign}{e:^{col_w - 1}.1f}"
    total_err = sum(actual) - sum(predicted)
    sign = "+" if total_err >= 0 else ""
    row_err += f"  {sign}{total_err:^{col_w - 1}.1f}"
    print(row_err)

    mae = np.mean(abs_errors)
    print(f"  MAE: {mae:.1f}ms")


SAMPLE_SENTENCES = [
    "jin tian tian qi zhen hao wo men yi qi chu qu wan ba",
    "zhong guo ren min gong he guo wan sui",
    "wo xiang chi yi wan re la de niu rou mian",
    "ming tian zao shang qi dian zhong kai hui",
    "qing ni ba zhe ge wen jian fa gei wo",
    "xue xi bian cheng shi yi jian you qu de shi qing",
    "ta men zheng zai cao chang shang ti zu qiu",
    "zhe jia can ting de cai fei chang hao chi",
    "wo mei tian dou yao he yi bei ka fei",
    "xia tian dao le tian qi yue lai yue re",
]


def collect_sentence(sentence: str) -> dict | None:
    """
    让用户连续打一整句拼音（含空格分隔）。
    返回每个拼音内部的 bigram 间隔，空格间隔单独记录。
    按 ESC 取消。
    """
    words = sentence.split()
    full_chars = list(sentence)

    print(f"\n  请打: \033[1;36m{sentence}\033[0m")
    print(f"  ", end="", flush=True)

    keystrokes = []
    i = 0

    while i < len(full_chars):
        expected = full_chars[i]
        ch, t = get_key()

        if ch == '\x1b':
            print("  [取消]")
            return None

        if ch in ('\x08', '\x7f'):
            if keystrokes:
                keystrokes.pop()
                i -= 1
                print('\b \b', end='', flush=True)
            continue

        if ch == ' ' and expected == ' ':
            keystrokes.append({"char": " ", "timestamp": t})
            print(" ", end="", flush=True)
            i += 1
            continue

        if ch.lower() == expected:
            keystrokes.append({"char": ch.lower(), "timestamp": t})
            print(f"\033[1;32m{ch}\033[0m", end="", flush=True)
            i += 1
            continue

        print(f"\033[1;31mx\033[0m\b \b", end="", flush=True)

    total_ms = (keystrokes[-1]["timestamp"] - keystrokes[0]["timestamp"]) * 1000
    print(f"  \033[0;33m({total_ms:.0f}ms)\033[0m")

    word_results = []
    ki = 0
    for word in words:
        word_len = len(word)
        word_keystrokes = keystrokes[ki:ki + word_len]
        intervals = []
        for j in range(1, len(word_keystrokes)):
            dt = (word_keystrokes[j]["timestamp"] - word_keystrokes[j - 1]["timestamp"]) * 1000
            intervals.append(round(dt, 2))
        word_results.append({
            "pinyin": word,
            "intervals_ms": intervals,
        })
        ki += word_len
        if ki < len(keystrokes) and keystrokes[ki]["char"] == " ":
            ki += 1

    return {
        "words": word_results,
        "total_ms": round(total_ms, 2),
    }


def show_sentence_comparison(word_results: list[dict], predictor):
    """逐词、逐 bigram 对比，最后整句汇总"""
    all_actual = []
    all_predicted = []
    per_word = []

    sentence = " ".join(wr["pinyin"] for wr in word_results)
    pred_results = predictor.predict_sentence(sentence)

    for wr, pred in zip(word_results, pred_results):
        pinyin = wr["pinyin"]
        actual = wr["intervals_ms"]
        predicted = pred["intervals_ms"]

        if len(actual) != len(predicted):
            continue

        chars = list(pinyin)
        bigrams = [f"{chars[j]}->{chars[j+1]}" for j in range(len(chars) - 1)]

        all_actual.extend(actual)
        all_predicted.extend(predicted)
        per_word.append({
            "pinyin": pinyin,
            "bigrams": bigrams,
            "actual": actual,
            "predicted": predicted,
        })

    if not per_word:
        return

    # 逐词详细对比
    print()
    for pw in per_word:
        pinyin = pw["pinyin"]
        actual = pw["actual"]
        predicted = pw["predicted"]
        bigrams = pw["bigrams"]
        n = len(bigrams)

        if n == 0:
            continue

        col_w = 8
        header = f"  {pinyin:<6} "
        for bg in bigrams:
            header += f"{bg:^{col_w}}"
        header += f" | {'Sum':^{col_w}}"
        print(header)

        row_a = f"  {'实际':<4} "
        for v in actual:
            row_a += f"{v:^{col_w}.0f}"
        row_a += f" | {sum(actual):^{col_w}.0f}"

        row_p = f"  {'预测':<4} "
        for v in predicted:
            row_p += f"{v:^{col_w}.0f}"
        row_p += f" | {sum(predicted):^{col_w}.0f}"

        errors = [a - p for a, p in zip(actual, predicted)]
        row_e = f"  {'diff':<4} "
        for e in errors:
            s = "+" if e >= 0 else ""
            row_e += f"{s}{e:^{col_w - 1}.0f}"
        te = sum(actual) - sum(predicted)
        s = "+" if te >= 0 else ""
        row_e += f" | {s}{te:^{col_w - 1}.0f}"

        print(row_a)
        print(row_p)
        print(row_e)
        print()

    # 整句汇总
    all_actual = np.array(all_actual)
    all_predicted = np.array(all_predicted)
    all_errors = all_actual - all_predicted
    all_abs = np.abs(all_errors)

    print(f"  --- 整句汇总 ---")
    print(f"  Bigram 数: {len(all_actual)}")
    print(f"  MAE:  {np.mean(all_abs):.1f}ms | "
          f"RMSE: {np.sqrt(np.mean(all_errors**2)):.1f}ms | "
          f"偏差: {np.mean(all_errors):+.1f}ms")

    within_20 = np.mean(all_abs <= 20) * 100
    within_50 = np.mean(all_abs <= 50) * 100
    print(f"  |err|<=20ms: {within_20:.0f}% | |err|<=50ms: {within_50:.0f}%")

    return {
        "all_actual": all_actual.tolist(),
        "all_predicted": all_predicted.tolist(),
        "per_word": per_word,
    }


def print_summary(results):
    """打印汇总报告（单词模式和长句模式共用）"""
    all_actual = []
    all_predicted = []
    per_pinyin = []

    for r in results:
        all_actual.extend(r["actual"])
        all_predicted.extend(r["predicted"])
        per_pinyin.append(r)

    all_actual = np.array(all_actual)
    all_predicted = np.array(all_predicted)
    all_errors = all_actual - all_predicted
    all_abs_errors = np.abs(all_errors)

    print(f"\n  评估拼音数: {len(per_pinyin)}")
    print(f"  总 bigram 数: {len(all_actual)}")

    print(f"\n  Bigram 级别指标:")
    print(f"    MAE  (平均绝对误差):  {np.mean(all_abs_errors):.1f} ms")
    print(f"    RMSE (均方根误差):    {np.sqrt(np.mean(all_errors**2)):.1f} ms")
    print(f"    MedAE (中位绝对误差): {np.median(all_abs_errors):.1f} ms")
    print(f"    偏差  (均值误差):     {np.mean(all_errors):+.1f} ms")

    within_20 = np.mean(all_abs_errors <= 20) * 100
    within_50 = np.mean(all_abs_errors <= 50) * 100
    within_100 = np.mean(all_abs_errors <= 100) * 100
    print(f"\n  误差分布:")
    print(f"    |误差| <= 20ms:  {within_20:5.1f}%")
    print(f"    |误差| <= 50ms:  {within_50:5.1f}%")
    print(f"    |误差| <= 100ms: {within_100:5.1f}%")

    print(f"\n  拼音级别 (总耗时对比):")
    print(f"    {'拼音':<10} {'实际(ms)':>10} {'预测(ms)':>10} {'误差(ms)':>10} {'MAE':>8}")
    print(f"    {'-'*48}")
    for r in sorted(per_pinyin, key=lambda x: x["mae"], reverse=True):
        total_err = r["actual_total"] - r["predicted_total"]
        sign = "+" if total_err >= 0 else ""
        print(f"    {r['pinyin']:<10} {r['actual_total']:>10.1f} {r['predicted_total']:>10.1f}"
              f" {sign}{total_err:>9.1f} {r['mae']:>7.1f}")

    avg_actual_total = np.mean([r["actual_total"] for r in per_pinyin])
    avg_pred_total = np.mean([r["predicted_total"] for r in per_pinyin])
    print(f"    {'-'*48}")
    print(f"    {'平均':<10} {avg_actual_total:>10.1f} {avg_pred_total:>10.1f}"
          f" {avg_actual_total - avg_pred_total:>+10.1f}"
          f" {np.mean([r['mae'] for r in per_pinyin]):>7.1f}")

    if len(all_actual) >= 3:
        corr = np.corrcoef(all_actual, all_predicted)[0, 1]
        print(f"\n  相关系数 (Pearson r): {corr:.3f}")


def run_word_mode(args, predictor):
    """单词模式：逐个拼音评估"""
    candidates = [p for p in PINYIN_LIST if args.min_len <= len(p) <= args.max_len]
    selected = random.sample(candidates, min(args.n, len(candidates)))

    print("\n" + "=" * 60)
    print("  模型评估 - 单词模式")
    print("=" * 60)
    print(f"  共 {len(selected)} 个拼音，请逐个输入。")
    print(f"  ESC 跳过，Ctrl+C 结束。")
    print()
    input("  按 Enter 开始...")

    results = []

    try:
        for idx, pinyin in enumerate(selected):
            print(f"\n--- [{idx + 1}/{len(selected)}] ---")

            typing_result = collect_typing(pinyin)
            if typing_result is None:
                continue

            pred_result = predictor.predict(pinyin)

            actual = typing_result["intervals_ms"]
            predicted = pred_result["intervals_ms"]

            if len(actual) != len(predicted):
                print("  [数据长度不匹配，跳过]")
                continue

            show_comparison(pinyin, actual, predicted)

            abs_errors = [abs(a - p) for a, p in zip(actual, predicted)]
            results.append({
                "pinyin": pinyin,
                "actual": actual,
                "predicted": predicted,
                "mae": np.mean(abs_errors),
                "actual_total": sum(actual),
                "predicted_total": sum(predicted),
            })

    except KeyboardInterrupt:
        print("\n\n  评估中断。")

    if not results:
        print("\n  没有有效结果。")
        return

    print("\n" + "=" * 60)
    print("  汇总报告")
    print("=" * 60)
    print_summary(results)
    print("\n" + "=" * 60)


def run_sentence_mode(args, predictor):
    """长句模式：连续打一整句拼音"""
    sentences = SAMPLE_SENTENCES[:]
    random.shuffle(sentences)
    sentences = sentences[:args.n]

    print("\n" + "=" * 60)
    print("  模型评估 - 长句模式")
    print("=" * 60)
    print(f"  共 {len(sentences)} 句，像正常打字一样连续输入（含空格）。")
    print(f"  ESC 跳过当前句，Ctrl+C 结束。")
    print()
    input("  按 Enter 开始...")

    all_results = []

    try:
        for idx, sentence in enumerate(sentences):
            words = sentence.split()
            print(f"\n{'='*60}")
            print(f"  第 {idx + 1}/{len(sentences)} 句 ({len(words)} 个拼音)")
            print(f"{'='*60}")

            sr = collect_sentence(sentence)
            if sr is None:
                continue

            comp = show_sentence_comparison(sr["words"], predictor)
            if comp is None:
                continue

            for pw in comp["per_word"]:
                actual = pw["actual"]
                predicted = pw["predicted"]
                if len(actual) > 0:
                    abs_errors = [abs(a - p) for a, p in zip(actual, predicted)]
                    all_results.append({
                        "pinyin": pw["pinyin"],
                        "actual": actual,
                        "predicted": predicted,
                        "mae": np.mean(abs_errors),
                        "actual_total": sum(actual),
                        "predicted_total": sum(predicted),
                    })

    except KeyboardInterrupt:
        print("\n\n  评估中断。")

    if not all_results:
        print("\n  没有有效结果。")
        return

    print("\n" + "=" * 60)
    print("  全部长句汇总报告")
    print("=" * 60)
    print_summary(all_results)
    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(description="模型评估：真实打字 vs 模型预测")
    parser.add_argument("--n", type=int, default=10, help="评估数量 (单词个数或句子个数)")
    parser.add_argument("--model", default="checkpoints/best_model.pt", help="模型路径")
    parser.add_argument("--min-len", type=int, default=3, help="最短拼音长度 (单词模式)")
    parser.add_argument("--max-len", type=int, default=6, help="最长拼音长度 (单词模式)")
    parser.add_argument("--sentence", "-s", action="store_true", help="长句模式")
    args = parser.parse_args()

    predictor = PinyinTimingPredictor(args.model)

    if args.sentence:
        run_sentence_mode(args, predictor)
    else:
        run_word_mode(args, predictor)


if __name__ == "__main__":
    main()
