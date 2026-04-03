"""
複数モデルの一括ファインチューニング オーケストレータ

デフォルト動作（安全設計）:
  - 学習済みモデル（output/*/final/ が存在）は自動スキップ
  - 中断中のモデル（checkpoint/ が存在、final/ なし）は自動で再開
  - 未学習のモデルだけを新規学習

使い方:
  python train_all.py                              # 未学習・中断中のみ学習（安全）
  python train_all.py --configs es_correction      # 特定モデルのみ
  python train_all.py --configs es customer summ   # 複数指定（部分名でマッチ）
  python train_all.py --retrain                    # 学習済みも含めて全て再学習（上書き）
  python train_all.py --retrain --configs es       # 特定モデルだけ再学習
  python train_all.py --list                       # 学習済みモデルの一覧表示
  python train_all.py --dry-run                    # 実行計画の確認のみ
"""

import argparse
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import yaml


def find_configs(configs_dir: Path, names: list[str] | None = None) -> list[Path]:
    """configs/ ディレクトリから YAML ファイルを検索"""
    all_configs = sorted(configs_dir.glob("*.yaml"))
    if not all_configs:
        print(f"エラー: {configs_dir} に YAML ファイルが見つかりません")
        sys.exit(1)

    if names is None:
        return all_configs

    # 部分名マッチ
    matched = []
    for name in names:
        found = [c for c in all_configs if name.lower() in c.stem.lower()]
        if not found:
            print(f"警告: '{name}' にマッチする設定ファイルが見つかりません（スキップ）")
        matched.extend(found)

    # 重複除去・順序保持
    seen = set()
    result = []
    for c in matched:
        if c not in seen:
            seen.add(c)
            result.append(c)
    return result


def load_config_meta(config_path: Path) -> dict:
    """設定ファイルの基本情報を読み込む（SFT・DPO両対応）"""
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    is_dpo = "dpo" in cfg and "training" not in cfg

    if is_dpo:
        dpo = cfg["dpo"]
        return {
            "path":       config_path,
            "name":       config_path.stem,
            "mode":       "dpo",
            "output_dir": Path(dpo["output_dir"]),
            "train_file": Path(cfg["data"]["train_file"]),
            "model":      cfg["model"]["name"],
            "epochs":     dpo["num_train_epochs"],
            "beta":       dpo.get("beta", 0.1),
        }
    else:
        return {
            "path":       config_path,
            "name":       config_path.stem,
            "mode":       "sft",
            "output_dir": Path(cfg["training"]["output_dir"]),
            "train_file": Path(cfg["data"]["train_file"]),
            "model":      cfg["model"]["name"],
            "epochs":     cfg["training"]["num_train_epochs"],
        }


def check_training_done(output_dir: Path) -> bool:
    """学習完了済み（final/ が存在）か確認（SFT=adapter_config.json / DPO=config.json）"""
    final = output_dir / "final"
    return final.exists() and (
        (final / "adapter_config.json").exists() or (final / "config.json").exists()
    )


def find_latest_checkpoint(output_dir: Path) -> Path | None:
    """中断中のチェックポイントを検索"""
    checkpoints = sorted(output_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return checkpoints[-1] if checkpoints else None


def get_model_state(output_dir: Path) -> str:
    """
    モデルの状態を返す:
      'done'        - 学習完了（final/ あり）
      'interrupted' - 中断中（checkpoint/ あり、final/ なし）
      'pending'     - 未学習
    """
    if check_training_done(output_dir):
        return "done"
    if find_latest_checkpoint(output_dir):
        return "interrupted"
    return "pending"


def format_duration(seconds: float) -> str:
    td = timedelta(seconds=int(seconds))
    h, rem = divmod(td.seconds, 3600)
    m, s = divmod(rem, 60)
    if td.days > 0:
        return f"{td.days}日{h}時間{m}分"
    elif h > 0:
        return f"{h}時間{m}分{s}秒"
    else:
        return f"{m}分{s}秒"


STATE_ICON = {
    "done":        "✅ 学習済み  → スキップ",
    "interrupted": "⏸  中断中    → チェックポイントから再開",
    "pending":     "○  未学習    → 新規学習",
}
STATE_ICON_RETRAIN = {
    "done":        "🔄 学習済み  → 再学習（上書き）",
    "interrupted": "🔄 中断中    → 最初から再学習",
    "pending":     "○  未学習    → 新規学習",
}


def print_plan(metas: list[dict], retrain: bool):
    """学習計画を表示"""
    icons = STATE_ICON_RETRAIN if retrain else STATE_ICON
    print("\n" + "=" * 60)
    print("  学習計画")
    print("=" * 60)
    for i, meta in enumerate(metas, 1):
        state = get_model_state(meta["output_dir"])
        status = icons[state]
        ckpt = find_latest_checkpoint(meta["output_dir"])
        mode_label = "【DPO】" if meta.get("mode") == "dpo" else "【SFT】"
        print(f"\n[{i}/{len(metas)}] {meta['name']} {mode_label}")
        print(f"  状態        : {status}")
        if state == "interrupted" and ckpt and not retrain:
            print(f"  再開地点    : {ckpt.name}")
        print(f"  設定ファイル: {meta['path'].name}")
        print(f"  学習データ  : {meta['train_file']}")
        print(f"  出力先      : {meta['output_dir']}/final")
        print(f"  エポック数  : {meta['epochs']}")
        print(f"  ベースモデル: {meta['model']}")
        if meta.get("mode") == "dpo":
            print(f"  beta        : {meta.get('beta', 0.1)}")
    print("\n" + "=" * 60)


def run_training(meta: dict, log_dir: Path, resume: bool = False, retrain: bool = False) -> tuple[bool, float]:
    """train.py / train_dpo.py を子プロセスとして実行"""
    config_path = meta["path"]
    is_dpo = meta.get("mode") == "dpo"

    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{config_path.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    if is_dpo:
        cmd = [sys.executable, "train_dpo.py", "--config", str(config_path)]
    else:
        cmd = [sys.executable, "train.py", "--config", str(config_path)]
        if resume:
            cmd.append("--resume")
        if retrain:
            cmd.append("--retrain")
    start = time.time()

    print(f"\n  ログ: {log_file}")
    print(f"  開始: {datetime.now().strftime('%H:%M:%S')}")

    with open(log_file, "w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        for line in proc.stdout:
            print(f"  | {line}", end="")
            log_f.write(line)
        proc.wait()

    elapsed = time.time() - start
    success = proc.returncode == 0
    return success, elapsed


def list_models(output_dir: Path):
    """学習済みモデルの一覧を表示"""
    print("\n" + "=" * 60)
    print("  学習済みモデル一覧")
    print("=" * 60)

    models = []
    for model_dir in sorted(output_dir.iterdir()):
        final_dir = model_dir / "final"
        if final_dir.exists() and (final_dir / "adapter_config.json").exists():
            # adapter_config.json からベースモデル名を取得
            import json
            try:
                with open(final_dir / "adapter_config.json") as f:
                    adapter_cfg = json.load(f)
                base_model = adapter_cfg.get("base_model_name_or_path", "不明")
            except Exception:
                base_model = "不明"

            size_mb = sum(f.stat().st_size for f in final_dir.rglob("*") if f.is_file()) / 1024 / 1024
            models.append((model_dir.name, base_model, size_mb, final_dir))

    if not models:
        print("  （学習済みモデルがありません）")
    else:
        for name, base, size, path in models:
            print(f"\n  📦 {name}")
            print(f"     ベースモデル: {base}")
            print(f"     保存先      : {path}")
            print(f"     サイズ      : {size:.1f} MB")

    print("\n  推論コマンド例:")
    if models:
        name = models[0][0]
        print(f"    python inference.py --model output/{name}/final")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="複数モデルの一括ファインチューニング")
    parser.add_argument("--configs", nargs="+", metavar="NAME", help="実行する設定名（部分一致）")
    parser.add_argument("--configs-dir", default="configs", help="設定ファイルのディレクトリ")
    parser.add_argument("--dry-run", action="store_true", help="設定確認のみ（学習は実行しない）")
    parser.add_argument("--retrain", action="store_true", help="学習済みモデルも最初から再学習（上書き）")
    parser.add_argument("--list", action="store_true", help="学習済みモデルの一覧を表示")
    parser.add_argument("--log-dir", default="logs", help="ログ出力ディレクトリ")
    args = parser.parse_args()

    configs_dir = Path(args.configs_dir)
    output_dir = Path("output")
    log_dir = Path(args.log_dir)

    # 一覧表示モード
    if args.list:
        list_models(output_dir)
        return

    if not configs_dir.exists():
        print(f"エラー: {configs_dir} ディレクトリが存在しません")
        sys.exit(1)

    # 設定ファイルを収集
    config_paths = find_configs(configs_dir, args.configs)
    if not config_paths:
        print("実行する設定ファイルがありません")
        sys.exit(1)

    metas = [load_config_meta(p) for p in config_paths]

    # 計画表示
    print_plan(metas, args.retrain)

    if args.dry_run:
        print("\n[dry-run] 計画確認のみ完了。学習は実行していません。")
        return

    # 確認プロンプト（--retrain は破壊的なので強調）
    if args.retrain:
        print("⚠️  --retrain: 学習済みモデルを上書きします")
        ans = input(f"本当に {len(metas)} モデルを再学習しますか？ [yes/N]: ").strip().lower()
        if ans != "yes":
            print("キャンセルしました（'yes' と入力すると実行されます）")
            return
    else:
        ans = input(f"\n上記の計画で学習を開始しますか？ [y/N]: ").strip().lower()
        if ans not in ("y", "yes"):
            print("キャンセルしました")
            return

    # 順番に学習実行
    total_start = time.time()
    results = []

    for i, meta in enumerate(metas, 1):
        print(f"\n{'=' * 60}")
        print(f"[{i}/{len(metas)}] {meta['name']}")
        print("=" * 60)

        state = get_model_state(meta["output_dir"])

        # 学習済みスキップ（--retrain がない場合）
        if state == "done" and not args.retrain:
            print(f"  ✅ スキップ: 学習済みモデルが存在します → {meta['output_dir']}/final")
            results.append({"name": meta["name"], "status": "skipped", "duration": 0})
            continue

        # データファイルの存在確認
        if not meta["train_file"].exists():
            print(f"  ❌ エラー: 学習データが見つかりません: {meta['train_file']}")
            print(f"     データを配置してから再実行してください")
            results.append({"name": meta["name"], "status": "no_data", "duration": 0})
            continue

        # 中断中は自動で再開
        should_resume = (state == "interrupted") and not args.retrain
        if should_resume:
            ckpt = find_latest_checkpoint(meta["output_dir"])
            print(f"  ⏸  中断中のチェックポイントから再開: {ckpt.name}")

        success, elapsed = run_training(meta, log_dir, resume=should_resume, retrain=args.retrain)

        status = "success" if success else "failed"
        results.append({"name": meta["name"], "status": status, "duration": elapsed})

        if success:
            print(f"\n  ✅ 完了: {format_duration(elapsed)}")
            print(f"     保存先: {meta['output_dir']}/final")
        else:
            print(f"\n  ❌ 失敗: {meta['name']} （ログを確認してください）")

        # GPU メモリをクリアする猶予
        if i < len(metas):
            print("  （次のモデルの準備中...）")
            time.sleep(5)

    # 最終サマリー
    total_elapsed = time.time() - total_start
    print(f"\n{'=' * 60}")
    print("  完了サマリー")
    print("=" * 60)
    for r in results:
        icon = {"success": "✅", "failed": "❌", "skipped": "⏭", "no_data": "⚠️"}.get(r["status"], "?")
        dur = f"（{format_duration(r['duration'])}）" if r["duration"] > 0 else ""
        print(f"  {icon} {r['name']}: {r['status']} {dur}")

    print(f"\n  総所要時間: {format_duration(total_elapsed)}")
    print("=" * 60)

    # 完成モデル一覧
    success_count = sum(1 for r in results if r["status"] == "success")
    if success_count > 0:
        print()
        list_models(output_dir)


if __name__ == "__main__":
    main()
