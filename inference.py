"""
ファインチューニング済みモデルの推論スクリプト

使い方:
  python inference.py                               # 対話式モデル選択メニュー
  python inference.py --model output/es_correction/final
  python inference.py --model output/es_correction/final --prompt "ESを添削してください..."
  python inference.py --list                        # 学習済みモデルの一覧
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


# ────────────────────────────────────────────────
# モデル管理
# ────────────────────────────────────────────────

def list_available_models(output_dir: Path = Path("output")) -> list[dict]:
    """output/ 配下の学習済みモデルを検索"""
    models = []
    if not output_dir.exists():
        return models
    for model_dir in sorted(output_dir.iterdir()):
        final_dir = model_dir / "final"
        if final_dir.exists() and (final_dir / "adapter_config.json").exists():
            try:
                with open(final_dir / "adapter_config.json") as f:
                    adapter_cfg = json.load(f)
                base_model = adapter_cfg.get("base_model_name_or_path", "不明")
            except Exception:
                base_model = "不明"

            # configs/ から system_prompt を取得
            system_prompt = ""
            config_path = Path("configs") / f"{model_dir.name}.yaml"
            if config_path.exists():
                import yaml
                with open(config_path, encoding="utf-8") as f:
                    cfg = yaml.safe_load(f)
                system_prompt = cfg.get("template", {}).get("system_prompt", "")

            models.append({
                "name": model_dir.name,
                "path": str(final_dir),
                "base_model": base_model,
                "system_prompt": system_prompt,
            })
    return models


def print_model_list(models: list[dict]):
    print("\n" + "=" * 60)
    print("  学習済みモデル一覧")
    print("=" * 60)
    if not models:
        print("  （学習済みモデルがありません）")
        print("  まず train_all.py または train.py を実行してください")
    else:
        for i, m in enumerate(models, 1):
            sp_short = m["system_prompt"][:50] + "..." if len(m["system_prompt"]) > 50 else m["system_prompt"]
            print(f"\n  [{i}] {m['name']}")
            print(f"      保存先: {m['path']}")
            print(f"      用途  : {sp_short}")
    print("=" * 60)


def select_model_interactive(models: list[dict]) -> dict | None:
    """対話式でモデルを選択"""
    print_model_list(models)
    if not models:
        return None
    while True:
        try:
            choice = input(f"\n使用するモデルを選択してください [1-{len(models)}]: ").strip()
            idx = int(choice) - 1
            if 0 <= idx < len(models):
                return models[idx]
            print(f"  1〜{len(models)} の数字を入力してください")
        except (ValueError, KeyboardInterrupt):
            return None


# ────────────────────────────────────────────────
# モデルの読み込み・推論
# ────────────────────────────────────────────────

def load_model(model_path: str, use_4bit: bool = True):
    """LoRA アダプターをベースモデルにロードして推論用モデルを返す"""
    print(f"\nモデル読み込み中: {model_path}")
    model_path = Path(model_path)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    ) if use_4bit else None

    adapter_config_path = model_path / "adapter_config.json"
    if adapter_config_path.exists():
        with open(adapter_config_path) as f:
            adapter_cfg = json.load(f)
        base_model_name = adapter_cfg["base_model_name_or_path"]
        print(f"ベースモデル: {base_model_name}")

        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(base_model, str(model_path))
        tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    else:
        # LoRA なし（マージ済みモデルなど）
        model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()
    print("読み込み完了\n")
    return model, tokenizer


def generate(
    model,
    tokenizer,
    prompt: str,
    system_prompt: str = "",
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> str:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if temperature > 0 else None,
            do_sample=temperature > 0,
            top_p=top_p if temperature > 0 else None,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)


# ────────────────────────────────────────────────
# 対話モード
# ────────────────────────────────────────────────

def interactive_chat(model, tokenizer, system_prompt: str, model_name: str):
    print(f"\n対話モード: [{model_name}]")
    print(f"システムプロンプト: {system_prompt[:80]}...")
    print("終了: 'quit' / 'exit' / Ctrl+C")
    print("-" * 50)

    while True:
        try:
            user_input = input("\nあなた: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit", "q", "終了"):
                break

            print("\nアシスタント:")
            response = generate(model, tokenizer, user_input, system_prompt=system_prompt)
            print(response)

        except KeyboardInterrupt:
            break

    print("\n終了しました。")


# ────────────────────────────────────────────────
# メイン
# ────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="ファインチューニング済みモデルの推論")
    parser.add_argument("--model", default=None, help="モデルのパス (例: output/es_correction/final)")
    parser.add_argument("--prompt", default=None, help="プロンプト（指定時は1回だけ実行）")
    parser.add_argument("--system", default=None, help="システムプロンプトの上書き")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--no-4bit", action="store_true", help="4bit量子化を無効化")
    parser.add_argument("--list", action="store_true", help="学習済みモデルの一覧を表示して終了")
    args = parser.parse_args()

    # 一覧表示
    if args.list:
        models = list_available_models()
        print_model_list(models)
        return

    # モデルパスを決定
    model_path = args.model
    system_prompt = args.system or ""
    model_name = "model"

    if model_path is None:
        # 対話式でモデルを選択
        models = list_available_models()
        selected = select_model_interactive(models)
        if selected is None:
            print("モデルが選択されませんでした")
            return
        model_path = selected["path"]
        model_name = selected["name"]
        if not system_prompt:
            system_prompt = selected["system_prompt"]
    else:
        model_name = Path(model_path).parent.name
        # configs/ から system_prompt を自動取得
        if not system_prompt:
            config_path = Path("configs") / f"{model_name}.yaml"
            if config_path.exists():
                import yaml
                with open(config_path, encoding="utf-8") as f:
                    cfg = yaml.safe_load(f)
                system_prompt = cfg.get("template", {}).get("system_prompt", "")

    # モデル読み込み
    model, tokenizer = load_model(model_path, use_4bit=not args.no_4bit)

    # 推論実行
    if args.prompt:
        response = generate(
            model, tokenizer, args.prompt,
            system_prompt=system_prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
        )
        print(f"\n【{model_name}】\n{response}")
    else:
        interactive_chat(model, tokenizer, system_prompt, model_name)


if __name__ == "__main__":
    main()
