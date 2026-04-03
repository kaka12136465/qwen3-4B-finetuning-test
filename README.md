# Qwen3-4B QLoRA ファインチューニング環境

RTX 3060 Ti（8GB VRAM）で動作する、用途別 LLM ファインチューニング環境です。
SFT（教師あり学習）と DPO（好み学習）の両方に対応しています。

---

## 特徴

- **QLoRA**: 4-bit 量子化 + LoRA アダプターによるメモリ効率の高い学習
- **用途別モデル**: ES 添削・カスタマーサポート・要約・翻訳を別々のモデルとして学習
- **DPO 対応**: SFT モデルをベースにした好み学習で出力品質を向上
- **Gradio GUI**: ブラウザから簡単に推論できるインターフェース
- **一括学習**: `train_all.py` で全モデルを順番に学習

---

## 環境

| 項目 | バージョン |
|------|-----------|
| Python | 3.11+ |
| PyTorch | 2.1.0+cu128 |
| transformers | 5.4.0 |
| peft | 0.18.1 |
| trl | 0.29.1 |
| bitsandbytes | 0.49.2 |
| gradio | 6.x |

```bash
pip install torch transformers peft trl bitsandbytes gradio accelerate
```

---

## ファイル構成

```
.
├── train.py                  # SFT 学習スクリプト
├── train_dpo.py              # DPO 学習スクリプト
├── train_all.py              # 全モデル一括学習
├── merge_lora.py             # SFT LoRA をベースモデルにマージ（DPO前処理）
├── generate_training_data.py # ES添削 学習データ生成（10,000件）
├── generate_dpo_data.py      # DPO ペアデータ生成（750件）
├── inference.py              # CUI 推論
├── prepare_data.py           # データ変換ユーティリティ
├── app.py                    # Gradio GUI
├── configs/
│   ├── es_correction.yaml    # ES添削（SFT）
│   ├── es_correction_dpo.yaml# ES添削（DPO）
│   ├── customer_support.yaml # カスタマーサポート
│   ├── summarization.yaml    # 要約
│   └── translation_ja_en.yaml# 日→英 翻訳
└── data/
    ├── es_training_data.jsonl # ES添削 学習データ（10,000件）
    ├── dpo/
    │   ├── train.jsonl        # DPO 学習ペア（713件）
    │   └── eval.jsonl         # DPO 評価ペア（37件）
    ├── customer_support/
    ├── summarization/
    └── translation/
```

---

## クイックスタート

### 1. データ生成

```bash
# ES添削 学習データ（10,000件）を生成
python generate_training_data.py

# DPO ペアデータ（750件）を生成
python generate_dpo_data.py
```

### 2. SFT 学習

**単一モデルを学習する場合**
```bash
python train.py --config configs/es_correction.yaml
```

**全モデルを一括学習する場合**
```bash
python train_all.py
```

学習済みのモデルは自動的にスキップされます。強制的に再学習する場合:
```bash
python train_all.py --retrain
```

### 3. DPO 学習（ES添削モデルの精度向上）

DPO 学習は SFT 完了後に行います。

```bash
# ① SFT の LoRA をベースモデルにマージ
python merge_lora.py

# ② DPO 学習
python train_dpo.py --config configs/es_correction_dpo.yaml
```

`train_all.py` は DPO も含めた学習計画を自動で表示・実行します。

### 4. Gradio GUI で利用

```bash
python app.py
```

ブラウザが自動で開きます。モデル・最大トークン数・応募企業・業界・設問・字数制限を指定してES添削が行えます。

---

## 学習の流れ（ES添削モデル）

```
Qwen3-4B（ベース）
    ↓ SFT（10,000件）
output/es_correction/          ← LoRA アダプター
    ↓ merge_lora.py
output/es_correction_merged/   ← マージ済みモデル（完全な重み）
    ↓ DPO（750ペア）
output/es_correction_dpo/      ← DPO 済み LoRA アダプター
```

---

## 学習設定のカスタマイズ

各 `configs/*.yaml` を編集します。

### VRAM 削減（OOM が出る場合）

```yaml
lora:
  r: 8                          # 16 → 8
training:
  max_length: 512               # 1024 → 512
  gradient_accumulation_steps: 16  # 8 → 16
```

### 精度向上

```yaml
lora:
  r: 32
  lora_alpha: 64
training:
  num_train_epochs: 5
  learning_rate: 1.0e-4
```

### DPO 設定（`es_correction_dpo.yaml`）

```yaml
dpo:
  beta: 0.1     # 小さいほど SFT モデルから離れにくい（保守的）
  learning_rate: 5.0e-6  # SFT より低い学習率を推奨
```

---

## データ形式

### SFT データ（ChatML 形式）

```jsonl
{
  "messages": [
    {"role": "system", "content": "システムプロンプト"},
    {"role": "user", "content": "以下のエントリーシートを添削してください。\n\n【応募企業】〇〇株式会社\n..."},
    {"role": "assistant", "content": "【添削済み文章】\n..."}
  ]
}
```

### DPO データ（chosen/rejected 形式）

```jsonl
{
  "prompt": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."}
  ],
  "chosen": [{"role": "assistant", "content": "優れた回答"}],
  "rejected": [{"role": "assistant", "content": "劣った回答"}]
}
```

DPO の rejected パターン（5種類）:
- `no_format`: 出力形式なし
- `advice_only`: 添削文なし・アドバイスのみ
- `vague_numbers`: 数値が曖昧
- `no_company_connection`: 企業との接続なし
- `generic`: 汎用的で個性のない回答

---

## 推論（CUI）

```bash
# 対話モード
python inference.py --model ./output/es_correction/final

# 1回実行
python inference.py --model ./output/es_correction/final \
  --prompt "自己PRを添削してください：私は..."
```

---

## ハードウェア要件

| 項目 | 推奨 |
|------|------|
| GPU VRAM | 8GB 以上（RTX 3060 Ti で動作確認済み） |
| RAM | 16GB 以上 |
| ストレージ | 学習済みモデル 1つあたり約 2-9GB |

> **Note**: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` は Linux 環境でのみ有効です。Windows では設定不要です。

---

## モデル一覧

| config | 用途 | 学習データ |
|--------|------|-----------|
| `es_correction.yaml` | ES添削（SFT） | 10,000件 |
| `es_correction_dpo.yaml` | ES添削（DPO） | 750ペア |
| `customer_support.yaml` | カスタマーサポート | - |
| `summarization.yaml` | 文書要約 | - |
| `translation_ja_en.yaml` | 日→英 翻訳 | - |
