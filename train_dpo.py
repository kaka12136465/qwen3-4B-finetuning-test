"""
ES添削 DPO学習スクリプト
使い方: python train_dpo.py [--config configs/es_correction_dpo.yaml]
"""

import argparse
import json
import os
from pathlib import Path

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


# ────────────────────────────────────────────────
# 設定読み込み
# ────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ────────────────────────────────────────────────
# モデル構築
# ────────────────────────────────────────────────

def build_model_and_tokenizer(cfg: dict):
    model_name = cfg["model"]["name"]
    q_cfg = cfg["quantization"]
    l_cfg = cfg["lora"]

    print(f"モデル読み込み中: {model_name}")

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

    lora_config = LoraConfig(
        r=l_cfg["r"],
        lora_alpha=l_cfg["lora_alpha"],
        lora_dropout=l_cfg["lora_dropout"],
        bias=l_cfg["bias"],
        target_modules=l_cfg["target_modules"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


# ────────────────────────────────────────────────
# データ読み込み
# ────────────────────────────────────────────────

def load_dataset_from_jsonl(path: str) -> Dataset:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return Dataset.from_list(records)


# ────────────────────────────────────────────────
# DPO 学習
# ────────────────────────────────────────────────

def train(cfg: dict):
    dpo_cfg = cfg["dpo"]
    output_dir = dpo_cfg["output_dir"]
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    model, tokenizer = build_model_and_tokenizer(cfg)

    print(f"訓練データ読み込み: {cfg['data']['train_file']}")
    train_dataset = load_dataset_from_jsonl(cfg["data"]["train_file"])
    eval_dataset  = load_dataset_from_jsonl(cfg["data"]["eval_file"])
    print(f"  train: {len(train_dataset)}件, eval: {len(eval_dataset)}件")

    dpo_config = DPOConfig(
        output_dir=output_dir,
        beta=dpo_cfg["beta"],
        num_train_epochs=dpo_cfg["num_train_epochs"],
        per_device_train_batch_size=dpo_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=dpo_cfg["gradient_accumulation_steps"],
        learning_rate=dpo_cfg["learning_rate"],
        lr_scheduler_type=dpo_cfg["lr_scheduler_type"],
        warmup_ratio=dpo_cfg["warmup_ratio"],
        weight_decay=dpo_cfg["weight_decay"],
        max_grad_norm=dpo_cfg["max_grad_norm"],
        max_length=dpo_cfg["max_length"],
        fp16=dpo_cfg["fp16"],
        bf16=dpo_cfg["bf16"],
        logging_steps=dpo_cfg["logging_steps"],
        save_steps=dpo_cfg["save_steps"],
        save_total_limit=dpo_cfg["save_total_limit"],
        eval_strategy=dpo_cfg["eval_strategy"],
        eval_steps=dpo_cfg["eval_steps"],
        per_device_eval_batch_size=dpo_cfg["per_device_eval_batch_size"],
        eval_accumulation_steps=dpo_cfg["eval_accumulation_steps"],
        load_best_model_at_end=dpo_cfg["load_best_model_at_end"],
        report_to=dpo_cfg["report_to"],
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,          # PEFTと組み合わせる場合はNoneで自動処理
        args=dpo_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )

    print("\nDPO学習開始...")
    trainer.train()

    final_dir = f"{output_dir}/final"
    print(f"\nモデル保存中: {final_dir}")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print("完了")


# ────────────────────────────────────────────────
# エントリーポイント
# ────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="ES添削 DPO学習")
    parser.add_argument("--config", default="configs/es_correction_dpo.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train(cfg)


if __name__ == "__main__":
    main()
