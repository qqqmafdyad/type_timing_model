"""
Pinyin Typing Data Collector (CLI)
===================================
显示拼音让你打，精确记录每个按键的时间戳。
数据保存为 JSON 格式，供后续训练使用。

使用方法：
    单词模式: python collect.py [--rounds 50]
    长句模式: python collect.py --sentence [--rounds 20]
"""

import json
import time
import random
import argparse
import sys
import os
from pathlib import Path

# 常见拼音列表（覆盖声母韵母组合）
PINYIN_LIST = [
    # 单字拼音
    "a", "o", "e", "ai", "ei", "ao", "ou", "an", "en", "ang", "eng", "er",
    # 声母+韵母
    "ba", "bo", "bi", "bu", "bai", "bei", "bao", "ban", "ben", "bang", "beng",
    "bian", "biao", "bie", "bin", "bing",
    "pa", "po", "pi", "pu", "pai", "pei", "pao", "pou", "pan", "pen", "pang",
    "peng", "pian", "piao", "pie", "pin", "ping",
    "ma", "mo", "mi", "mu", "mai", "mei", "mao", "mou", "man", "men", "mang",
    "meng", "mian", "miao", "mie", "min", "ming", "miu",
    "fa", "fo", "fu", "fei", "fou", "fan", "fen", "fang", "feng",
    "da", "de", "di", "du", "dai", "dei", "dao", "dou", "dan", "den", "dang",
    "deng", "dong", "dian", "diao", "die", "diu", "ding", "dui", "dun", "duo",
    "ta", "te", "ti", "tu", "tai", "tao", "tou", "tan", "tang", "teng", "tong",
    "tian", "tiao", "tie", "ting", "tui", "tun", "tuo",
    "na", "ne", "ni", "nu", "nai", "nei", "nao", "nou", "nan", "nen", "nang",
    "neng", "nong", "nian", "niang", "niao", "nie", "nin", "ning", "niu", "nuo",
    "la", "le", "li", "lu", "lai", "lei", "lao", "lou", "lan", "lang", "leng",
    "long", "lian", "liang", "liao", "lie", "lin", "ling", "liu", "luo",
    "ga", "ge", "gu", "gai", "gei", "gao", "gou", "gan", "gen", "gang", "geng",
    "gong", "gua", "guai", "guan", "guang", "gui", "gun", "guo",
    "ka", "ke", "ku", "kai", "kao", "kou", "kan", "ken", "kang", "keng", "kong",
    "kua", "kuai", "kuan", "kuang", "kui", "kun", "kuo",
    "ha", "he", "hu", "hai", "hei", "hao", "hou", "han", "hen", "hang", "heng",
    "hong", "hua", "huai", "huan", "huang", "hui", "hun", "huo",
    "ji", "ju", "jia", "jian", "jiang", "jiao", "jie", "jin", "jing", "jiu",
    "juan", "jue", "jun",
    "qi", "qu", "qia", "qian", "qiang", "qiao", "qie", "qin", "qing", "qiu",
    "quan", "que", "qun",
    "xi", "xu", "xia", "xian", "xiang", "xiao", "xie", "xin", "xing", "xiu",
    "xuan", "xue", "xun",
    "zhi", "zha", "zhe", "zhu", "zhai", "zhao", "zhou", "zhan", "zhen", "zhang",
    "zheng", "zhong", "zhua", "zhuai", "zhuan", "zhuang", "zhui", "zhun", "zhuo",
    "chi", "cha", "che", "chu", "chai", "chao", "chou", "chan", "chen", "chang",
    "cheng", "chong", "chua", "chuai", "chuan", "chuang", "chui", "chun", "chuo",
    "shi", "sha", "she", "shu", "shai", "shao", "shou", "shan", "shen", "shang",
    "sheng", "shua", "shuai", "shuan", "shuang", "shui", "shun", "shuo",
    "ri", "re", "ru", "rao", "rou", "ran", "ren", "rang", "reng", "rong",
    "ruan", "rui", "run", "ruo",
    "zi", "za", "ze", "zu", "zai", "zei", "zao", "zou", "zan", "zen", "zang",
    "zeng", "zong", "zui", "zun", "zuo",
    "ci", "ca", "ce", "cu", "cai", "cao", "cou", "can", "cen", "cang", "ceng",
    "cong", "cui", "cun", "cuo",
    "si", "sa", "se", "su", "sai", "sao", "sou", "san", "sen", "sang", "seng",
    "song", "sui", "sun", "suo",
    "ya", "ye", "yi", "yu", "yao", "you", "yan", "yang", "ying", "yong",
    "yuan", "yue", "yun",
    "wa", "wo", "wu", "wai", "wei", "wan", "wen", "wang", "weng",
]


def get_key_windows():
    """Windows 下使用 msvcrt 捕获按键和精确时间"""
    import msvcrt
    while True:
        if msvcrt.kbhit():
            ch = msvcrt.getwch()
            t = time.perf_counter()
            return ch, t
        time.sleep(0.0005)  # 0.5ms 轮询，精度足够


def get_key_unix():
    """Unix/Mac 下使用 termios 捕获按键"""
    import tty
    import termios
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        t = time.perf_counter()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    return ch, t


if sys.platform == 'win32':
    get_key = get_key_windows
else:
    get_key = get_key_unix


SENTENCE_LIST = [
    "jin tian tian qi zhen hao",
    "wo men yi qi chu qu wan ba",
    "zhong guo ren min gong he guo wan sui",
    "wo xiang chi yi wan re la de niu rou mian",
    "ming tian zao shang qi dian zhong kai hui",
    "qing ni ba zhe ge wen jian fa gei wo",
    "xue xi bian cheng shi yi jian you qu de shi qing",
    "ta men zheng zai cao chang shang ti zu qiu",
    "zhe jia can ting de cai fei chang hao chi",
    "wo mei tian dou yao he yi bei ka fei",
    "xia tian dao le tian qi yue lai yue re",
    "ni hao qing wen zhe ge duo shao qian",
    "wo jia zhu zai bei jing shi chao yang qu",
    "ta shi yi ge fei chang you neng li de ren",
    "zuo tian wan shang wo kan le yi bu dian ying",
    "xian zai shi xia wu san dian ban le",
    "qing da jia an jing yi xia hui yi kai shi le",
    "wo de shou ji mei you dian le xu yao chong dian",
    "jin nian xia tian te bie re yao duo he shui",
    "ta zheng zai tu shu guan li xue xi",
]


def collect_one_round(pinyin: str) -> dict | None:
    """
    收集一个拼音的打字数据。
    """
    print(f"\n  请打: \033[1;36m{pinyin}\033[0m  ", end="", flush=True)

    keystrokes = []
    expected_chars = list(pinyin)
    i = 0

    while i < len(expected_chars):
        expected = expected_chars[i]
        ch, t = get_key()

        # ESC 跳过
        if ch == '\x1b':
            print("\n  [跳过]")
            return None

        # Backspace：退回一格
        if ch in ('\x08', '\x7f'):
            if keystrokes:
                keystrokes.pop()
                i -= 1
                print('\b \b', end='', flush=True)
            continue

        # 正确输入
        if ch.lower() == expected:
            keystrokes.append({"char": ch.lower(), "timestamp": t})
            print(f"\033[1;32m{ch}\033[0m", end="", flush=True)
            i += 1
            continue

        # 错误输入：提示，不记录，不前进
        print(f"\033[1;31mx\033[0m", end="", flush=True)
        print(f"\b \b", end="", flush=True)

    # 计算间隔时间
    intervals_ms = []
    for i in range(1, len(keystrokes)):
        dt = (keystrokes[i]["timestamp"] - keystrokes[i - 1]["timestamp"]) * 1000
        intervals_ms.append(round(dt, 2))

    # 归一化时间戳
    t0 = keystrokes[0]["timestamp"]
    for ks in keystrokes:
        ks["timestamp"] = round((ks["timestamp"] - t0) * 1000, 2)

    print(f"  \033[0;33m({sum(intervals_ms):.0f}ms)\033[0m", end="")

    return {
        "pinyin": pinyin,
        "keystrokes": keystrokes,
        "intervals_ms": intervals_ms,
    }


def collect_sentence_round(sentence: str) -> list[dict] | None:
    """
    收集一整句拼音的打字数据。
    返回每个词的记录列表（含句子上下文），或 None（ESC 取消）。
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

    total_words = len(words)
    records = []
    ki = 0
    for word_idx, word in enumerate(words):
        word_len = len(word)
        word_ks = keystrokes[ki:ki + word_len]

        intervals = []
        for j in range(1, len(word_ks)):
            dt = (word_ks[j]["timestamp"] - word_ks[j - 1]["timestamp"]) * 1000
            intervals.append(round(dt, 2))

        t0 = word_ks[0]["timestamp"]
        normalized_ks = [{"char": ks["char"], "timestamp": round((ks["timestamp"] - t0) * 1000, 2)} for ks in word_ks]

        records.append({
            "pinyin": word,
            "keystrokes": normalized_ks,
            "intervals_ms": intervals,
            "mode": "sentence",
            "word_index": word_idx,
            "total_words": total_words,
            "sentence": sentence,
        })

        ki += word_len
        if ki < len(keystrokes) and keystrokes[ki]["char"] == " ":
            ki += 1

    return records

def main():
    parser = argparse.ArgumentParser(description="拼音打字数据收集器")
    parser.add_argument("--rounds", type=int, default=50,
                        help="收集多少轮数据（默认50）")
    parser.add_argument("--output", type=str, default="data/typing_data.jsonl",
                        help="输出文件路径")
    parser.add_argument("--min-len", type=int, default=2,
                        help="最短拼音长度（默认2）")
    parser.add_argument("--max-len", type=int, default=6,
                        help="最长拼音长度（默认6）")
    parser.add_argument("--sentence", "-s", action="store_true",
                        help="长句采集模式")
    args = parser.parse_args()

    # 确保输出目录存在
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 统计已有数据
    existing_count = 0
    if output_path.exists():
        with open(output_path, 'r', encoding='utf-8') as f:
            existing_count = sum(1 for _ in f)

    print("=" * 60)
    if args.sentence:
        print("  拼音打字 Timing 数据收集器 (长句模式)")
    else:
        print("  拼音打字 Timing 数据收集器")
    print("=" * 60)
    print(f"  - 本次计划收集: {args.rounds} 轮")
    print(f"  - 已有数据: {existing_count} 条")
    print(f"  - 输出文件: {args.output}")
    if args.sentence:
        print(f"  - 模式: 长句 ({len(SENTENCE_LIST)} 个句子库)")
    else:
        print(f"  - 拼音范围: {args.min_len}-{args.max_len} 字母")
    print()
    print("  操作说明:")
    if args.sentence:
        print("    - 看到整句拼音后连续打出（含空格）")
    else:
        print("    - 看到拼音后尽快打出来")
    print("    - 打错会提示，继续打正确的即可")
    print("    - 按 ESC 跳过当前拼音")
    print("    - 按 Ctrl+C 结束收集")
    print()
    input("  按 Enter 开始...")
    print()

    collected = 0
    skipped = 0

    if args.sentence:
        _collect_sentence_mode(args, output_path, existing_count)
    else:
        _collect_word_mode(args, output_path, existing_count)


def _collect_word_mode(args, output_path, existing_count):
    candidates = [p for p in PINYIN_LIST if args.min_len <= len(p) <= args.max_len]
    collected = 0
    skipped = 0

    try:
        for round_num in range(args.rounds):
            pinyin = random.choice(candidates)
            result = collect_one_round(pinyin)

            if result is None:
                skipped += 1
                continue

            with open(output_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(result, ensure_ascii=False) + '\n')

            collected += 1

            if (round_num + 1) % 10 == 0:
                print(f"\n  --- 进度: {round_num + 1}/{args.rounds} "
                      f"(收集: {collected}, 跳过: {skipped}) ---")

    except KeyboardInterrupt:
        print("\n\n  收集中断。")

    print(f"\n{'='*60}")
    print(f"  收集完成！")
    print(f"  - 本次收集: {collected} 条")
    print(f"  - 跳过: {skipped} 条")
    print(f"  - 数据文件: {args.output}")
    print(f"  - 总数据量: {existing_count + collected} 条")
    print(f"{'='*60}")


def _collect_sentence_mode(args, output_path, existing_count):
    sentences = SENTENCE_LIST[:]
    collected_words = 0
    collected_sentences = 0
    skipped = 0

    try:
        for round_num in range(args.rounds):
            sentence = random.choice(sentences)
            word_count = len(sentence.split())

            print(f"\n  --- 第 {round_num + 1}/{args.rounds} 句 ({word_count} 个拼音) ---")

            records = collect_sentence_round(sentence)

            if records is None:
                skipped += 1
                continue

            with open(output_path, 'a', encoding='utf-8') as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n')

            collected_sentences += 1
            collected_words += len(records)

            print(f"    写入 {len(records)} 条记录")

    except KeyboardInterrupt:
        print("\n\n  收集中断。")

    print(f"\n{'='*60}")
    print(f"  收集完成！")
    print(f"  - 本次收集: {collected_sentences} 句, {collected_words} 个词")
    print(f"  - 跳过: {skipped} 句")
    print(f"  - 数据文件: {args.output}")
    print(f"  - 总数据量: {existing_count + collected_words} 条")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
