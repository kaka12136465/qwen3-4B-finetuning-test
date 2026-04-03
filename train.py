"""
Qwen3-4B QLoRA ファインチューニングスクリプト
使い方: python train.py [--config config.yaml]
"""

import argparse
import json
import os
import sys
from pathlib import Path

# RTX 3060 Ti (8GB) でのメモリ断片化を軽減
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import yaml
from datasets import Dataset, load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTConfig, SFTTrainer


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_jsonl(file_path: str) -> list[dict]:
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def prepare_dataset(cfg: dict, tokenizer) -> tuple[Dataset, Dataset]:
    """データセットを読み込み、train/val に分割して返す"""
    data_cfg = cfg["data"]
    train_file = data_cfg["train_file"]

    print(f"データ読み込み中: {train_file}")
    raw_data = load_jsonl(train_file)

    # val ファイルが別途指定されている場合
    val_file = data_cfg.get("val_file")
    if val_file and Path(val_file).exists():
        val_data = load_jsonl(val_file)
        train_data = raw_data
    else:
        # train から自動分割
        val_ratio = data_cfg.get("val_split_ratio", 0.1)
        split_idx = max(1, int(len(raw_data) * (1 - val_ratio)))
        train_data = raw_data[:split_idx]
        val_data = raw_data[split_idx:]

    print(f"学習データ: {len(train_data)} 件, 検証データ: {len(val_data)} 件")

    # チャットテンプレートを適用してテキストに変換
    template_format = cfg["template"]["format"]
    system_prompt = cfg["template"].get("system_prompt", "")

    def apply_template(example: dict) -> dict:
        messages = example.get("messages", [])

        # system メッセージがなければデフォルトを挿入
        if system_prompt and (not messages or messages[0]["role"] != "system"):
            messages = [{"role": "system", "content": system_prompt}] + messages

        if template_format == "chatml":
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        elif template_format == "alpaca":
            # Alpaca 形式 (instruction/input/output キーを想定)
            instruction = example.get("instruction", "")
            input_text = example.get("input", "")
            output = example.get("output", "")
            prompt = f"### Instruction:\n{instruction}"
            if input_text:
                prompt += f"\n\n### Input:\n{input_text}"
            prompt += f"\n\n### Response:\n{output}"
            text = prompt
        else:
            # そのまま text フィールドを使用
            text = example.get("text", "")

        return {"text": text}

    train_dataset = Dataset.from_list(train_data).map(apply_template)
    val_dataset = Dataset.from_list(val_data).map(apply_template)

    return train_dataset, val_dataset


def build_model_and_tokenizer(cfg: dict):
    model_name = cfg["model"]["name"]
    q_cfg = cfg["quantization"]
    train_cfg = cfg["training"]

    print(f"モデル読み込み中: {model_name}")

    # 4bit 量子化設定
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=q_cfg["load_in_4bit"],
        bnb_4bit_compute_dtype=getattr(torch, q_cfg["bnb_4bit_compute_dtype"]),
        bnb_4bit_quant_type=q_cfg["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=q_cfg["bnb_4bit_use_double_quant"],
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # LoRA 設定
    lora_cfg = cfg["lora"]
    lora_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg["bias"],
        target_modules=lora_cfg["target_modules"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


def find_latest_checkpoint(output_dir: str) -> str | None:
    """output_dir 内の最新チェックポイントを返す（なければ None）"""
    output_path = Path(output_dir)
    checkpoints = sorted(output_path.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return str(checkpoints[-1]) if checkpoints else None


def is_training_complete(output_dir: str) -> bool:
    """final/ ディレクトリが存在する（学習完了済み）か確認"""
    return (Path(output_dir) / "final" / "adapter_config.json").exists()


def train(cfg: dict, resume: bool = False, retrain: bool = False):
    train_cfg = cfg["training"]
    output_dir = train_cfg["output_dir"]

    # ── 保護チェック ──────────────────────────────────
    if is_training_complete(output_dir) and not retrain:
        print(f"スキップ: 学習済みモデルがすでに存在します → {output_dir}/final")
        print("  再学習する場合は --retrain フラグを付けてください")
        return

    # ── チェックポイント検出 ──────────────────────────
    resume_from_checkpoint = None
    if resume and not retrain:
        checkpoint = find_latest_checkpoint(output_dir)
        if checkpoint:
            print(f"チェックポイントから再開: {checkpoint}")
            resume_from_checkpoint = checkpoint
        else:
            print("チェックポイントが見つかりません。最初から学習します")

    model, tokenizer = build_model_and_tokenizer(cfg)
    train_dataset, val_dataset = prepare_dataset(cfg, tokenizer)

    sft_config = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=train_cfg["num_train_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        warmup_ratio=train_cfg["warmup_ratio"],
        weight_decay=train_cfg["weight_decay"],
        max_grad_norm=train_cfg["max_grad_norm"],
        max_length=train_cfg["max_length"],
        fp16=train_cfg["fp16"],
        bf16=train_cfg["bf16"],
        logging_steps=train_cfg["logging_steps"],
        save_steps=train_cfg["save_steps"],
        save_total_limit=train_cfg["save_total_limit"],
        eval_strategy=train_cfg["eval_strategy"],
        eval_steps=train_cfg["eval_steps"],
        per_device_eval_batch_size=1,
        eval_accumulation_steps=1,
        load_best_model_at_end=train_cfg["load_best_model_at_end"],
        report_to=train_cfg["report_to"],
        dataset_text_field="text",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
    )

    print("\n学習開始...")
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    print(f"\nモデル保存中: {output_dir}/final")
    trainer.save_model(f"{output_dir}/final")
    tokenizer.save_pretrained(f"{output_dir}/final")
    print("完了!")


def main():
    parser = argparse.ArgumentParser(description="Qwen3-4B QLoRA ファインチューニング")
    parser.add_argument("--config", default="config.yaml", help="設定ファイルのパス")
    parser.add_argument("--resume", action="store_true", help="中断したチェックポイントから再開")
    parser.add_argument("--retrain", action="store_true", help="学習済みでも最初から再学習（上書き）")
    args = parser.parse_args()

    if not Path(args.config).exists():
        print(f"エラー: 設定ファイルが見つかりません: {args.config}")
        sys.exit(1)

    cfg = load_config(args.config)
    train(cfg, resume=args.resume, retrain=args.retrain)


if __name__ == "__main__":
    main()
