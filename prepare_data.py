"""
データ準備ユーティリティ
様々な形式のデータを学習用 JSONL に変換します

使い方:
  python prepare_data.py --input raw_data.csv --format csv --output data/train.jsonl
  python prepare_data.py --input raw_data.json --format json --output data/train.jsonl
  python prepare_data.py --split data/train.jsonl --val_ratio 0.1
"""

import argparse
import csv
import json
import random
from pathlib import Path


# ========== 変換関数 ==========

def from_csv(file_path: str, instruction_col: str = "instruction",
             input_col: str = "input", output_col: str = "output") -> list[dict]:
    """CSV (instruction/input/output 形式) → messages 形式"""
    results = []
    with open(file_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            instruction = row.get(instruction_col, "").strip()
            input_text = row.get(input_col, "").strip()
            output = row.get(output_col, "").strip()

            if not instruction or not output:
                continue

            user_content = instruction
            if input_text:
                user_content += f"\n\n{input_text}"

            results.append({
                "messages": [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": output},
                ]
            })
    return results


def from_json(file_path: str) -> list[dict]:
    """JSON/JSONL → messages 形式 (messages キーがあればそのまま使用)"""
    results = []
    with open(file_path, encoding="utf-8") as f:
        content = f.read().strip()

    # JSONL か JSON かを判定
    if content.startswith("["):
        items = json.loads(content)
    else:
        items = [json.loads(line) for line in content.splitlines() if line.strip()]

    for item in items:
        if "messages" in item:
            results.append(item)
        elif "instruction" in item and "output" in item:
            user_content = item["instruction"]
            if item.get("input"):
                user_content += f"\n\n{item['input']}"
            results.append({
                "messages": [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": item["output"]},
                ]
            })
        elif "prompt" in item and "response" in item:
            results.append({
                "messages": [
                    {"role": "user", "content": item["prompt"]},
                    {"role": "assistant", "content": item["response"]},
                ]
            })

    return results


def from_text_pairs(file_path: str) -> list[dict]:
    """Q:...\\nA:... 形式のテキストファイルを変換"""
    results = []
    with open(file_path, encoding="utf-8") as f:
        content = f.read()

    pairs = content.strip().split("\n\n")
    for pair in pairs:
        lines = pair.strip().splitlines()
        q_lines, a_lines = [], []
        mode = None
        for line in lines:
            if line.startswith("Q:") or line.startswith("質問:"):
                mode = "q"
                q_lines.append(line.split(":", 1)[1].strip())
            elif line.startswith("A:") or line.startswith("回答:"):
                mode = "a"
                a_lines.append(line.split(":", 1)[1].strip())
            elif mode == "q":
                q_lines.append(line)
            elif mode == "a":
                a_lines.append(line)

        if q_lines and a_lines:
            results.append({
                "messages": [
                    {"role": "user", "content": "\n".join(q_lines)},
                    {"role": "assistant", "content": "\n".join(a_lines)},
                ]
            })

    return results


def save_jsonl(data: list[dict], output_path: str):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"保存完了: {output_path} ({len(data)} 件)")


def split_dataset(input_path: str, val_ratio: float = 0.1, seed: int = 42):
    """JSONL ファイルを train/val に分割"""
    data = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))

    random.seed(seed)
    random.shuffle(data)

    split_idx = max(1, int(len(data) * (1 - val_ratio)))
    train_data = data[:split_idx]
    val_data = data[split_idx:]

    stem = Path(input_path).stem
    parent = Path(input_path).parent

    train_path = str(parent / f"{stem}_train.jsonl")
    val_path = str(parent / f"{stem}_val.jsonl")

    save_jsonl(train_data, train_path)
    save_jsonl(val_data, val_path)

    print(f"分割完了: train={len(train_data)}, val={len(val_data)}")
    return train_path, val_path


def validate_jsonl(file_path: str):
    """JSONL ファイルの形式を検証"""
    errors = []
    with open(file_path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if "messages" not in item:
                    errors.append(f"行{i}: 'messages' キーがありません")
                else:
                    for msg in item["messages"]:
                        if "role" not in msg or "content" not in msg:
                            errors.append(f"行{i}: メッセージに 'role' または 'content' がありません")
            except json.JSONDecodeError as e:
                errors.append(f"行{i}: JSON パースエラー - {e}")

    if errors:
        print(f"検証エラー ({len(errors)} 件):")
        for e in errors[:10]:
            print(f"  {e}")
    else:
        print(f"検証OK: {file_path}")


def main():
    parser = argparse.ArgumentParser(description="学習データ準備ツール")
    subparsers = parser.add_subparsers(dest="command")

    # convert サブコマンド
    conv = subparsers.add_parser("convert", help="データ形式の変換")
    conv.add_argument("--input", required=True)
    conv.add_argument("--output", required=True)
    conv.add_argument("--format", choices=["csv", "json", "text"], default="json")
    conv.add_argument("--instruction_col", default="instruction")
    conv.add_argument("--input_col", default="input")
    conv.add_argument("--output_col", default="output")

    # split サブコマンド
    sp = subparsers.add_parser("split", help="train/val 分割")
    sp.add_argument("--input", required=True)
    sp.add_argument("--val_ratio", type=float, default=0.1)
    sp.add_argument("--seed", type=int, default=42)

    # validate サブコマンド
    val = subparsers.add_parser("validate", help="JSONL 形式の検証")
    val.add_argument("--input", required=True)

    args = parser.parse_args()

    if args.command == "convert":
        if args.format == "csv":
            data = from_csv(args.input, args.instruction_col, args.input_col, args.output_col)
        elif args.format == "json":
            data = from_json(args.input)
        elif args.format == "text":
            data = from_text_pairs(args.input)
        save_jsonl(data, args.output)

    elif args.command == "split":
        split_dataset(args.input, args.val_ratio, args.seed)

    elif args.command == "validate":
        validate_jsonl(args.input)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
