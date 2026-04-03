# Qwen3-4B QLoRA ファインチューニング環境

RTX 3060 Ti (8GB VRAM) 向けの QLoRA ファインチューニング環境です。

## 環境

| 項目 | バージョン |
|------|----------|
| Python | 3.14 |
| PyTorch | 2.11.0+cu128 |
| transformers | 5.4.0 |
| peft | 0.18.1 |
| trl | 0.29.1 |
| bitsandbytes | 0.49.2 |

## ファイル構成

```
.
├── config.yaml        # 学習設定 (ここを編集)
├── train.py           # 学習スクリプト
├── inference.py       # 推論スクリプト
├── prepare_data.py    # データ変換ユーティリティ
├── data/
│   └── sample_data.jsonl  # サンプルデータ (5件)
└── output/            # 学習済みモデルの保存先
```

## クイックスタート

### 1. データ準備

`data/train.jsonl` を以下の形式で作成します:

```jsonl
{"messages": [{"role": "user", "content": "質問"}, {"role": "assistant", "content": "回答"}]}
```

サンプルデータをそのまま使う場合は `config.yaml` の `train_file` を変更:
```yaml
data:
  train_file: "./data/sample_data.jsonl"
```

### 2. 学習

```bash
python train.py
# または設定ファイルを指定
python train.py --config config.yaml
```

### 3. 推論テスト

```bash
# 対話モード
python inference.py --model ./output/final

# 1回だけ実行
python inference.py --model ./output/final --prompt "Pythonでリストをソートする方法を教えてください"
```

## データ変換

### CSV から変換
```bash
python prepare_data.py convert --input mydata.csv --output data/train.jsonl --format csv
```

### JSON/JSONL から変換
```bash
python prepare_data.py convert --input mydata.json --output data/train.jsonl --format json
```

### train/val 分割
```bash
python prepare_data.py split --input data/train.jsonl --val_ratio 0.1
```

### データ検証
```bash
python prepare_data.py validate --input data/train.jsonl
```

## 設定カスタマイズ (`config.yaml`)

### VRAM 節約 (OOM が出る場合)
```yaml
lora:
  r: 8              # 16 → 8 に下げる
training:
  max_seq_length: 1024  # 2048 → 1024 に下げる
  per_device_train_batch_size: 1  # そのまま
  gradient_accumulation_steps: 16  # 8 → 16 に増やす
```

### 学習精度向上
```yaml
lora:
  r: 32             # ランクを上げる
  lora_alpha: 64
training:
  num_train_epochs: 5
  learning_rate: 1.0e-4  # 少し下げる
```

## データ形式リファレンス

### ChatML 形式 (推奨)
```json
{
  "messages": [
    {"role": "system", "content": "システムプロンプト"},
    {"role": "user", "content": "ユーザーの入力"},
    {"role": "assistant", "content": "モデルの回答"}
  ]
}
```

### Alpaca 形式 (config.yaml で format: alpaca に変更)
```json
{
  "instruction": "タスクの説明",
  "input": "追加入力 (省略可)",
  "output": "期待される出力"
}
```
