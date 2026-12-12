# 本番の手順（全巻のデータ化）

3巻実証で作った仕組み（読み手A・B、巻をまたいだ紐付け、既知の馬は登録し直さない、スマホの確認画面）で、
『競馬成績書』の登録馬名簿 **昭和2年春季〜12年春季の21季** を処理する。設計と経緯は
`docs/pilot_3vol_design.md`（「全巻の範囲と画像の出どころ」「全巻のデータ化の形」）。

## 0. 進め方

- **巻は季の順に処理する**（2春 → 2秋 → 3春 …）。初めて出た馬はその巻の値で登録し、後の巻では
  更新と見直し候補だけ人が見る。前の巻の判断が後の巻の確認の量を決めるので、**1巻ずつ確認まで終えてから
  次の巻へ**。
- 所蔵の選び方: 個人送信版がある季は個人送信版（画質が良く、12春の試験で人が見るセルが 59→35）。
  公開版だけの季（3秋・6秋・7春・7秋・8春・8秋）は公開版。
- 個人送信の画像・PDFは git に入れない（`samples/*.jpg` は gitignore）。その巻の読み取りと画像を見る確認は
  PCで行う。読みのテキスト（`reads/pilot/`）・判断（`samples/pilot/review/decisions.csv`）・完成データ（`data/`）は
  git に入れる。
- 料金がかかるのは読み手Aだけ（12春の個人送信版9ページで約 $1.1 ＝ 1ページ約 $0.12）。読む範囲を決めてから。

## 1. 巻を足す

```bash
python -m tools.pilot new-vol --year 2 --season 春 --pid <PID> --koma <最初>-<最後> --personal --layout L6
python -m tools.pilot new-vol ... --write        # 表示を確かめてから volumes.yaml に足す
```
- `--koma` は登録馬名簿の全コマ（イの最初からンの最後まで）。巻IDは `s02s`（春）・`s02a`（秋）。
- **凡例を読み、欄の並びを確かめる**（CLAUDE.md §3・`docs/pilot_run.md` 1b）。今ある並びは L6（6秋）・
  L7（7春・7秋）・L8（8秋・12春）。違えば `config/volumes.yaml` の `layouts` に足す（Claude に頼む）。
- 春秋で1冊の本（9年・10年・11年）は、同じ PID で巻を2つ書く（コマ範囲が違う）。

## 2. 画像を置く

- 公開版: `python -m tools.pilot fetch --vol s03a`（国会図書館から1コマずつ、1秒待って取る。
  新しい巻を取るのはユーザーの同意を得てから）。
- 個人送信版: 送信サービスでその巻の登録馬名簿のコマをPDFに出し、PCで
  ```bash
  python -m tools.pilot import-pdf --vol s02s --pdf <PDF> --first-koma <PDFの1ページ目のコマ>
  ```
  ページごとに埋め込まれた元の画像（JPEG）をそのまま `samples/<PID>_<コマ4桁>.jpg` に置く。ページの文字
  （透かしの利用者情報など）は読まない。PDF の1ページ＝1コマで、連番に番号を振る。

## 3. 画像の写り方と型を測る

```bash
python -m tools.pilot page-setup --vol s02s --koma 120,140         # 個人送信版
python -m tools.pilot page-setup --vol s02s --koma 120,140 --write # crop・glyph_scale を書く
python -m tools.pilot layout --vol s02s --write                     # 型（row_heights）
```
- `page-setup` は紙の範囲（crop）・綴じ目・列の間隔を測り、`output/pilot/setup/` に重ね描き画像を出す
  （緑＝紙の範囲、青＝綴じ目、赤＝列、橙＝見出し帯）。**重ね描きで、馬の列が全部赤線で拾えているか、見出し帯が
  馬名の上半分にかかっているかを見る**。外れていれば `header_band` を直す。
- 字の縮尺 `glyph_scale` は列の間隔 ÷ 88.5（公開5巻の平均）。±6% に収まれば 1.0。
- `layout` は罫線から全ページのセル高さを測る。罫線が足りず測れない巻（12春のように上下の枠が無い）は、
  同じ欄の並びの巻の型を縮尺で写した初期値を `page-setup --scale-from <巻>` で出し、`read-b` の
  「セルのずれの疑い」で確かめる。

## 4. 読み手B（無料・CPU）

```bash
python -m tools.pilot read-b --vol s02s --rec30 models/parseq-keiba-30-v10.onnx --squeeze --tag ft10
```
- 最新の採用モデル（`models/`、いまは v10）で読む。読んだフォルダを `volumes.yaml` の巻に `readers: {B: B_ft10}` と書く
  （`run` はこれを使う）。
- 「セルのずれの疑い」が出たページは、型・見出し帯を見直す（読み手Aを読む前に）。

## 5. 新しい時代の巻では正解データを数ページ作る

組版・活字が変わる巻（昭和2〜5年など）では、読み手Aの前に2〜4ページの正解データを作る
（review_server の「3巻実証の正解データ作り」。下書きは読み手Bの読みでもよい）。`run` の報告にその巻の
読み手Bの成績が出る＝まだ学習していない巻での正直な測定。正解データのあるセルは確認画面に出ない。
作ったページの一部は、読み手Bの検査ページ（`config/b_holdout.yaml`）に足す。

## 6. 読み手A（PC・有料）

```bash
python -m tools.pilot read-a --vol s02s            # 全欄を opus、母ノ父母だけ fable で読み直す
```
読む範囲と料金をユーザーが決めてから。途中で止まっても、読み終えたページは飛ばして続きから読む。

## 7. 判定と確認

```bash
python -m tools.pilot run                          # → output/pilot/report.md・review_queue.json・data/
python -m tools.review_server                      # スマホで「3巻実証の確認」
```
- 確認画面で、その巻の人が見るセルを片づける（右＝採用・左＝保留・上＝直す）。
- 巻を終えたら画面の「作り直す」（`run` をもう一度）。後の巻の既知の馬のセルが、この巻の判断で変わる。
- 完成する馬データは `data/horse_master.csv`・`horse_appearances.csv`・`horse_variants.csv`。
  人の値は正解データ（エラッタ込み）と確認画面の判断。保留のセルは採った値のまま（未確認）。
- 表記揺れの候補（`python -m tools.promote_fixed --variants`）とエラッタの昇格候補は、ときどき見て
  ユーザーが固定置換に足すか決める。

## 8. 片づけ

`config/volumes.yaml`・`reads/pilot/<A・B_*>/`・`data/`・`samples/pilot/review/decisions.csv`・正解データを
commit・push する（画像は入らない）。

## 読み手Bの追加学習（2〜3巻ごと、または組版の変わる巻に入るとき）

`docs/reader_b_training.md`。正解データがたまったら教材に足して学習し、**検査ページで新旧を比べてから**
使う:
```bash
python -m tools.reader_b_train make-data --out output/b_train/data11 --append --vols s02s,s02a   # data10 を複写してから
python -m tools.reader_b_train train ...  &&  python -m tools.reader_b_train export ...
python -m tools.reader_b_train gate --old models/parseq-keiba-30-v10.onnx \
    --new output/b_train/parseq-keiba-30-v11.onnx --squeeze
```
- 検査ページ（`config/b_holdout.yaml`）は教材に入らない（make-data が外す）。
- `gate` は合計で新しいモデルだけ正しいセルが古いモデルだけ正しいセル以上なら「採用してよい」。負け越した
  項目は、新しいモデルだけ誤ったセルを並べるので中身を見る。
- 採用したモデルは `models/` に置いて git に入れ（`models/README.md` の表に1行）、その後に処理する巻から使う。**処理済みの巻は読み直さない**（登録値はそのまま）。
- 教材の切り抜きは画像なので `output/b_train/` に置き、git に入れない。学習はPC（CPU で1エポック約3分）。

## まだ決めていない・できていないこと

- 改名の紐付け（同じ巻の「X（改名Y）」と「Y（舊名X）」を対にする）。全巻を通す前に作る。
- 12春は公開版（s12s）で判定している。個人送信版（s12k）への差し替えは、s12k の読み手Aの読み直し（約 $1.1）と
  コマ328右の凡例の列の扱いを決めてから。
- 春秋で1冊の本、10秋の2冊（どちらを主にするか）は、その巻に来たときに決める。
