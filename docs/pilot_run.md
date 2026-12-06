# 3巻実証の実行手順

設計は `docs/pilot_3vol_design.md`。ここは動かし方だけ。

## 0. 準備（初回だけ）

```bash
pip install opencv-python numpy pyyaml onnxruntime anthropic
# 読み手B（NDLOCR-Lite）のモデルと文字リスト
git clone --depth 1 https://github.com/ndl-lab/ndlocr-lite ../ndlocr-lite
export NDLOCR_SRC=$(cd ../ndlocr-lite/src && pwd)
```

巻の設定は `config/volumes.yaml`（PID・コマ範囲・欄の構成）。

## 1. 画像を取る

```bash
python -m tools.pilot fetch          # samples/ に {PID}_{コマ}.jpg（既存はスキップ）
```

## 1b. 巻の型を測る（新しい巻を足したときだけ）

```bash
python -m tools.pilot layout --vol s07s           # 全ページのセル高さと中央値を表示
python -m tools.pilot layout --vol s07s --write   # 揃っていれば volumes.yaml に書く
```

行（セル）の区切りは、巻ごとの「型」（表のセル高さの並び。`config/volumes.yaml` の
`row_heights`）を各ページに当てはめて決める。型は全ページを測った中央値で、内側の
セルは全ページが ±6px、最初（馬名）と最後（倶楽部）は ±20px に揃ったときだけ書き込む
（揃わなければ画像を目視）。3巻ぶんは測定済み。型が当てはまらないページ（名簿でない・
レイアウトが違う）は読み取りの段階で止まる。

## 2. 読む

```bash
python -m tools.pilot read-b         # 読み手B（無料・CPU。3巻で約10分）→ output/pilot/B/
                                     # ページごとに「セルのずれの疑い」を点検して表示
python -m tools.pilot read-a         # 読み手A（Claude、Batch API）→ output/pilot/A/
```

- 読み手Aは APIキーが要る（`ant auth login`、または環境変数 `ANTHROPIC_API_KEY`）。
  このリポジトリのクラウド環境にはキーを置かないので、ユーザーのPCで実行する。
- 既定のモデルは `claude-opus-5-5`（`--model` で変更可）。思考は止められないモデルなので
  effort=low で読む。巻ごとに1回のバッチにまとめて投入する（数分〜1時間）。
- 費用の見込み: 約32ページ×約14列。1ページ約$0.07〜0.10（Batch・複数列まとめ）なので
  合計 $2〜4 程度。実行後に推定額を表示する。
- 一部の巻だけ: `--vol s07s`。読み直し: `--force`。

## 3. 照合・集計・報告

```bash
python -m tools.pilot run            # → output/pilot/report.md ほか
```

出力:

| ファイル | 中身 |
|---|---|
| `output/pilot/pilot.sqlite` | 読み取り・対応付け・確定値（由来つき） |
| `output/pilot/report.md` | H1〜H5 の数値（対応付け・自動確定率・正解データとの比較） |
| `output/pilot/horses.csv` | 馬1頭1行の確定値と状態 |
| `output/pilot/links_sample.csv` | 対応付けの抜き取り検査用（50組。最後の列に 同じ/別 を記入） |

読み手Aの出力が無ければ読み手Bだけで集計する（その場合「単独」は出ない＝同じ行を
2人が読んでいないため）。
