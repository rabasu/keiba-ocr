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
python -m tools.pilot read-b         # 読み手B（無料・CPU。3巻で約10分）→ reads/pilot/B/
                                     # ページごとに「セルのずれの疑い」を点検して表示
python -m tools.pilot read-a         # 読み手A（Claude、Batch API）→ reads/pilot/A/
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
| `output/pilot/data.csv` | セルごとの判定（段階・人が見るか・値・登録値・A・B） |
| `data/horse_master.csv` ほか | 完成する馬データ（horse_master・horse_appearances・horse_variants。人の値は正解データと確認画面の判断。git に入れる） |

置き場所（2026-12-12）: 読み手の読みは `reads/pilot/<フォルダ>/`、完成する馬データは `data/` で、どちらも
git に入れる。`output/pilot/` は作り直せる中間物と報告だけ（gitignore）。前の置き場所 `output/pilot/<フォルダ>`
にある読み（git に入れていない実験の読み）も、`reads/pilot/` に同じ名前が無ければ読む。

読み手Aの出力が無ければ読み手Bだけで集計する（その場合「単独」は出ない＝同じ行を
2人が読んでいないため）。

## 4. 人が見るセルを確認する（スマホ）

```bash
python -m tools.review_server       # 表示されたURLの「3巻実証の確認（スマホでセルごとにスワイプ）」
```

`tools.pilot run` が書いた `output/pilot/review_queue.json` のセルを1枚ずつ出す。右スワイプ＝採用、
左＝保留、上＝直す（打ち直す）。判断は `samples/pilot/review/decisions.csv` に保存し、次の
`tools.pilot run` で人の値として判定に戻る。巻を終えたら画面の「作り直す」で一覧を作り直してから次の巻へ
（後の巻の既知の馬のセルは前の巻の判断で変わる）。画像は `samples/` の見開き画像から切り出すので、
画像の無い巻はセルの画像が出ない。

## 別の所蔵（個人送信資料）を読む（2026-12-11、12春の PID 1904998）

同じ版の別の本は `config/volumes.yaml` に `copy_of`（元の巻）・`copy_koma`（コマの対応）つきで書く
（例 `s12k`）。`run`（3巻実証の判定・評価）には入らず、`--vol s12k` と名指ししたときだけ読む。

1. 個人送信のPDFから取り出した元のJPEGを `samples/1904998_0324.jpg` 〜 `_0328.jpg` に置く（git に入れない。
   `fetch` は個人送信資料を取りに行かない）。
2. 読む:
   ```bash
   python -m tools.pilot read-b --vol s12k --rec30 output/b_train/parseq-keiba-30-v9.onnx --squeeze --tag ft9
   python -m tools.pilot read-a --vol s12k --page 324_right,324_left,325_right,325_left,326_right,326_left,327_right,327_left,328_left
   ```
   （コマ328右＝12春のコマ151右は凡例の列が混じって列がずれ、採点から外すので読まない。A は約 $1.1）
3. 採点（元の巻の正解データで、元の巻の同じ読み手と並べる）:
   ```bash
   python -m tools.pilot copy-eval --vol s12k --readers A,B_ft9
   ```
