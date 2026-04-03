"""
ES添削LLM GUI アプリ
使い方: python app.py
        python app.py --model output/es_correction/final
"""

import argparse
import json
import os
from pathlib import Path

import gradio as gr
import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ────────────────────────────────────────────────
# モデル管理
# ────────────────────────────────────────────────

def list_available_models(output_dir: Path = Path("output")) -> list[dict]:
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

            system_prompt = ""
            config_path = Path("configs") / f"{model_dir.name}.yaml"
            if config_path.exists():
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


def load_model(model_path: str):
    model_path = Path(model_path)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    with open(model_path / "adapter_config.json") as f:
        base_model_name = json.load(f)["base_model_name_or_path"]

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, str(model_path))
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    return model, tokenizer


# ────────────────────────────────────────────────
# グローバル状態
# ────────────────────────────────────────────────

class ModelState:
    model = None
    tokenizer = None
    system_prompt = ""
    model_name = ""

state = ModelState()


def load_selected_model(model_name: str) -> str:
    """UIからモデルを切り替え"""
    models = list_available_models()
    selected = next((m for m in models if m["name"] == model_name), None)
    if selected is None:
        return "❌ モデルが見つかりません"
    try:
        state.model, state.tokenizer = load_model(selected["path"])
        state.system_prompt = selected["system_prompt"]
        state.model_name = model_name
        return f"✅ [{model_name}] 読み込み完了"
    except Exception as e:
        return f"❌ 読み込みエラー: {e}"


# ────────────────────────────────────────────────
# 推論
# ────────────────────────────────────────────────

def generate_response(
    company: str,
    industry: str,
    question: str,
    user_text: str,
    char_limit: int,
    max_new_tokens: int,
    temperature: float,
) -> tuple[str, str, str]:
    if state.model is None:
        return "⚠️ 先にモデルを読み込んでください（左のパネルで選択）", "", ""
    if not user_text.strip():
        return "⚠️ ES本文を入力してください", "", ""

    # 設問に字数制限を付与（学習データ形式に合わせる）
    q = question.strip()
    if char_limit > 0 and q and f"{char_limit}字" not in q:
        q = f"{q}（{char_limit}字以内）"

    # 学習データと同じ形式でプロンプトを組み立て
    lines = ["以下のエントリーシートを添削してください。", ""]
    if company.strip():
        lines.append(f"【応募企業】{company.strip()}")
    if industry.strip():
        lines.append(f"【業界】{industry.strip()}")
    if q:
        lines.append(f"【設問】{q}")
    lines.append("")
    lines.append(f"【あなたの回答】\n{user_text.strip()}")
    prompt = "\n".join(lines)

    messages = []
    if state.system_prompt:
        messages.append({"role": "system", "content": state.system_prompt})
    messages.append({"role": "user", "content": prompt})

    text = state.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = state.tokenizer(text, return_tensors="pt").to(state.model.device)

    with torch.no_grad():
        outputs = state.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if temperature > 0 else None,
            do_sample=temperature > 0,
            top_p=0.9 if temperature > 0 else None,
            repetition_penalty=1.1,
            pad_token_id=state.tokenizer.eos_token_id,
        )

    generated = outputs[0][inputs["input_ids"].shape[1]:]
    result = state.tokenizer.decode(generated, skip_special_tokens=True)

    # 字数カウント（添削済み文章部分のみ抽出して計測）
    count_target = result
    if "【添削済み文章】" in result:
        # 【添削済み文章】〜次の【】までを抽出
        import re
        m = re.search(r"【添削済み文章】\s*([\s\S]*?)(?=\n【|\Z)", result)
        if m:
            count_target = m.group(1).strip()
    char_count = len(count_target)
    limit_str = f"/ {char_limit}字以内" if char_limit > 0 else ""
    count_info = f"📝 添削後の文字数: {char_count}字 {limit_str}"

    return result, count_info, text


# ────────────────────────────────────────────────
# UI
# ────────────────────────────────────────────────

def build_ui(preload_model: str | None = None) -> gr.Blocks:
    models = list_available_models()
    model_names = [m["name"] for m in models]
    default_model = preload_model if preload_model else ("es_correction" if "es_correction" in model_names else (model_names[0] if model_names else None))

    # 起動時に自動ロード
    if default_model:
        msg = load_selected_model(default_model)
        print(msg)

    with gr.Blocks(title="ES添削LLM") as demo:

        # ── ヘッダー ──────────────────────────────
        gr.Markdown("# ES添削LLM", elem_classes="header")
        gr.Markdown(
            "ファインチューニング済みモデルでエントリーシートを添削します",
            elem_classes="header",
        )

        with gr.Row():
            # ── 左パネル: モデル・設定 ───────────────
            with gr.Column(scale=1, min_width=220):
                gr.Markdown("### モデル設定")

                model_dropdown = gr.Dropdown(
                    choices=model_names,
                    value=default_model,
                    label="使用するモデル",
                    interactive=True,
                )
                load_btn = gr.Button("読み込む", variant="secondary", size="sm")
                status_box = gr.Textbox(
                    value=f"✅ [{default_model}] 読み込み完了" if default_model else "モデルを選択してください",
                    label="状態",
                    interactive=False,
                    elem_classes="status-box",
                )

                gr.Markdown("### 生成パラメータ")
                max_tokens = gr.Slider(
                    minimum=128, maximum=4096, value=1024, step=64,
                    label="最大生成トークン数",
                )
                temperature = gr.Slider(
                    minimum=0.0, maximum=1.5, value=0.7, step=0.05,
                    label="Temperature（0=固定, 高いほど多様）",
                )

            # ── 右パネル: 入出力 ─────────────────────
            with gr.Column(scale=3):
                gr.Markdown("### 添削するES")

                with gr.Row():
                    company = gr.Textbox(
                        label="応募企業（任意）",
                        placeholder="例: 地方銀行、○○株式会社",
                        scale=1,
                    )
                    industry = gr.Textbox(
                        label="業界（任意）",
                        placeholder="例: 金融（銀行）、IT・Web",
                        scale=1,
                    )
                    question = gr.Textbox(
                        label="設問",
                        placeholder="例: 学生時代に最も力を入れたことを教えてください",
                        scale=3,
                    )
                    char_limit = gr.Number(
                        label="字数制限（0=指定なし）",
                        value=400,
                        minimum=0,
                        maximum=2000,
                        step=50,
                        scale=1,
                    )

                user_input = gr.Textbox(
                    label="あなたの回答（添削前）",
                    placeholder="ここにESの本文を入力してください...",
                    lines=8,
                )

                with gr.Row():
                    clear_btn = gr.Button("クリア", variant="secondary")
                    submit_btn = gr.Button("添削する", variant="primary", scale=2)

                gr.Markdown("### 添削結果")
                char_count_label = gr.Textbox(
                    label="文字数",
                    value="",
                    interactive=False,
                    lines=1,
                )
                output = gr.Textbox(
                    label="添削後",
                    lines=12,
                    interactive=False,
                )

                with gr.Accordion("送信したプロンプトを確認", open=False):
                    prompt_display = gr.Textbox(
                        label="実際に送信されたプロンプト（chat template 適用後）",
                        lines=15,
                        interactive=False,
                    )

        # ── サンプル ──────────────────────────────
        gr.Markdown("### サンプル入力")
        gr.Examples(
            examples=[
                [
                    "地方銀行",
                    "金融（銀行）",
                    "当社を志望する理由を教えてください。",
                    "私が金融業界を志望する理由は、簿記資格取得の経験が背景にあります。数字が苦手で簿記の概念がなかなか理解できなかったという課題を問題集を3冊消化し、模擬試験を毎週受けて弱点を潰したことで解決した経験から、ビジネスにおける課題解決のやりがいを強く感じました。その中でも貴社の事業内容に魅力を感じ、志望しました。",
                    400,
                ],
                [
                    "IT企業",
                    "IT・Web",
                    "学生時代に最も力を入れたことを教えてください。",
                    "私が学生時代に最も力を入れたことは、飲食店でのアルバイトです。最初はミスが多く、先輩に怒られることもありましたが、努力して改善しました。お客様に感謝されることも増え、やりがいを感じました。この経験を通じて、コミュニケーション能力と粘り強さを身につけることができました。",
                    400,
                ],
                [
                    "大手コンサル",
                    "コンサルティング",
                    "あなたの強みを教えてください。",
                    "私の強みは分析力です。大学のゼミで研究をする中で、データを分析することが得意になりました。複雑な問題も整理して考えることができます。この強みを貴社でも活かしていきたいと考えています。",
                    200,
                ],
            ],
            inputs=[company, industry, question, user_input, char_limit],
        )

        # ── イベント ──────────────────────────────
        load_btn.click(
            fn=load_selected_model,
            inputs=[model_dropdown],
            outputs=[status_box],
        )

        submit_btn.click(
            fn=generate_response,
            inputs=[company, industry, question, user_input, char_limit, max_tokens, temperature],
            outputs=[output, char_count_label, prompt_display],
        )

        clear_btn.click(
            fn=lambda: ("", "", "", "", 400, "", "", ""),
            outputs=[company, industry, question, user_input, char_limit, output, char_count_label, prompt_display],
        )

    return demo


# ────────────────────────────────────────────────
# エントリーポイント
# ────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="ES添削LLM GUI")
    parser.add_argument("--model", default=None, help="起動時に読み込むモデル名")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="外部公開URLを生成")
    args = parser.parse_args()

    demo = build_ui(preload_model=args.model)
    demo.launch(
        server_port=args.port,
        share=args.share,
        inbrowser=True,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()
