"""
LoRAアダプターをベースモデルにマージするスクリプト
DPO学習の前処理として実行する

使い方:
  python merge_lora.py                                         # デフォルト (es_correction → es_correction_merged)
  python merge_lora.py --lora output/es_correction/final
  python merge_lora.py --lora output/es_correction/final --out output/es_correction_merged
"""

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def merge(lora_path: str, out_path: str):
    lora_path = Path(lora_path)
    out_path  = Path(out_path)

    # ベースモデル名をadapter_config.jsonから取得
    adapter_cfg_path = lora_path / "adapter_config.json"
    if not adapter_cfg_path.exists():
        raise FileNotFoundError(f"adapter_config.json が見つかりません: {adapter_cfg_path}")

    with open(adapter_cfg_path) as f:
        base_model_name = json.load(f)["base_model_name_or_path"]

    print(f"ベースモデル : {base_model_name}")
    print(f"LoRAアダプター: {lora_path}")
    print(f"マージ先     : {out_path}")
    print()

    # CPUでロード（マージはGPU不要）
    print("ベースモデル読み込み中（CPU）...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )

    print("LoRAアダプター適用中...")
    model = PeftModel.from_pretrained(base_model, str(lora_path))

    print("マージ中（merge_and_unload）...")
    merged_model = model.merge_and_unload()

    out_path.mkdir(parents=True, exist_ok=True)
    print(f"保存中: {out_path}")
    merged_model.save_pretrained(out_path, safe_serialization=True)

    tokenizer = AutoTokenizer.from_pretrained(str(lora_path), trust_remote_code=True)
    tokenizer.save_pretrained(out_path)

    print(f"\n✅ マージ完了: {out_path}")
    print("  DPO学習コマンド: python train_dpo.py --config configs/es_correction_dpo.yaml")


def main():
    parser = argparse.ArgumentParser(description="LoRAをベースモデルにマージする")
    parser.add_argument("--lora", default="output/es_correction/final", help="LoRAアダプターのパス")
    parser.add_argument("--out",  default="output/es_correction_merged", help="マージ済みモデルの保存先")
    args = parser.parse_args()
    merge(args.lora, args.out)


if __name__ == "__main__":
    main()
