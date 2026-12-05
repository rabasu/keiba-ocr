# 読み手B（NDLOCR-Lite の文字列認識）の追加学習

3巻実証で、読み手AとBが食い違ったセルの過半は「Aが正しくBが誤り」だった
（docs/pilot_3vol_design.md §12）。Bを強くすれば、見逃しを増やさずに要確認の印が減る見込み。
そこで NDLOCR-Lite の文字列認識（PARSeq）を、この名簿の正解データで追加学習する。

## 仕組み

- NDLOCR-Lite は「レイアウト認識」「文字列認識（PARSeq）」「表構造認識」の3部品。読み手Bは
  文字列認識だけを使い、行の切り出しはこのプロジェクトの Layer 1 が行う。
- 追加学習は、国会図書館が公開している学習済みチェックポイント（ver2.0・30字モデル
  `parseq-ndl-24x256-30-tiny-499epoch-261124.ckpt`）を出発点に、この名簿の行画像と正しい
  文字列の組で微調整する。字の種類（約7千字の文字リスト）は変えない。
- 教材は正解データ（samples/pageXX_side_manual.csv）。各セルを読み手Bと同じ切り出しで行画像に
  分け、値を「／」（物理行の区切り）で割った断片と1対1に組にする。
  - **3巻実証の評価に使う6秋イ節（page02〜11）は教材に入れない**（学習前後を同じ物差しで比べる）。
  - 列の対応は、今の読み手Bで馬名を読み、正解データの馬名と照らして決める。
  - 行数と断片の数が合わないセル、2行が1枚にまとまった行画像、「[不明]」「?」を含む断片は使わない。
  - **正解が空欄のセルに写った汚れ・はみ込みの行画像は「何も書いていない」（空の文字列）として
    教える**。これが無いと、学習後のモデルが汚れを「中」「ア」などの字として読むようになる
    （公開モデルは記号を返し、読み手Bがそれを捨てていた）。
  - 2026-12-06 時点で page12〜35 の24ページから 5516 行（うち空欄 422 行、確認用 324 行）。
- 読み手A（Claude）の出力は教材に使わない（Bの独立性を保つ。Bが学ぶのは人が確かめた正解だけ）。

## 手順

```
# 1. 教材づくり（onnxruntime と NDLOCR-Lite の clone があれば動く。1分弱）
python -m tools.reader_b_train make-data

# 2. 学習（PyTorch と parseq が要る。下記）。CPU でも回る（4コアで1エポック約3分）
python -m tools.reader_b_train train --ckpt parseq-ndl-24x256-30-tiny-499epoch-261124.ckpt \
    --out output/b_train/run2 --epochs 5 --batch 64 --lr 4e-4 [--cpu]

# 3. 読み手Bで使える ONNX に変換
# check-export は変換したうえで PyTorch と読みが一致するかも確かめる（export は変換だけ）
python -m tools.reader_b_train check-export --ckpt output/b_train/run2/best.ckpt \
    --out output/b_train/parseq-keiba-30-v2.onnx

# 4. 3巻実証で比べる（公開モデルの B はそのまま残し、B_ft に読ませる）
python -m tools.pilot read-b --rec30 output/b_train/parseq-keiba-30-v2.onnx --tag ft2
python -m tools.pilot run --b B_ft2
```

学習の環境（parseq は pip 配布が無いので clone して入れる）:
```
pip install torch torchvision pytorch-lightning timm nltk pyyaml pillow onnx onnxruntime opencv-python
git clone https://github.com/baudm/parseq
pip install --no-deps -e parseq
```
チェックポイントは lab.ndl.go.jp の公式URL（ndlocr-lite の train/README.md に一覧）から取る。
中に pickle を含むので、**信頼できる入手元のファイルだけを読み込むこと**。

## 変換（ONNX）についての注意

- parseq のままでは、因果マスクが bool で書き出され onnxruntime が実行できない。国会図書館の
  手順はマスクの型を float に変えるだけだが、それだと未来位置に +1 が足されるだけの別の計算になる。
  ここでは未来位置を -inf にして PyTorch と同じ計算にした（`_patch_mask_for_onnx`）。
- **変換時に逐次生成の打ち切りを無効にする**（`_export` の `_FullLength`）。ONNX への変換は
  見本の入力（乱数画像）で1回実行した流れを写し取るので、PyTorch の「全行が終端に達したら
  打ち切る」分岐が見本入力で判定され、そこで固定される。空欄を教えたモデルは乱数画像をすぐ
  「空」と読むため、逐次生成が1歩で終わる ONNX ができていた（正解率が下がり、「（阪））））…」
  のような終わらない読みが出た）。max_length を渡して常に最後まで回す（終端より後ろは捨てる
  だけなので読みは変わらない）。
- `check-export` で、変換後の ONNX が PyTorch のモデルと同じ読み（終端までの文字列）をすることを
  確かめられる（元のチェックポイント・追加学習1・追加学習2のいずれも 200/200 一致）。
- parseq の採点（正規化編集距離）は空の正解で0除算になるので、学習時に1行だけ差し替えている
  （`_patch_eval_for_empty_labels`）。
- 公開されている ONNX は、同名のチェックポイントから作ったものと完全には一致しない
  （旧字体・新字体の出し分けなどが違う。正解率は確認用150行で同じ 94/150）。比べるときは、
  学習前の基準として公開 ONNX（既存の B）を使う。

## 結果（2026-12-06）

公開モデルに比べ、6秋イ節（教材外）の主要10項目で B 1回読みの誤りが 182→100 セル、A+B 3巻の
印が 151→111、人が見る件数が1頭あたり 2.94→2.11 件。教材に入っていない7春・7秋でも A・B の
食い違いが減った。詳細は docs/pilot_3vol_design.md §12。

| 学習 | 内容 | 確認用の正解率 |
|---|---|---|
| run1 | 15エポック（最良は7エポック目）、空欄の教材なし | 94.6%（空欄を含まない確認用） |
| run2（採用） | 5エポック、空欄の教材あり | 93.5%（空欄を含む確認用。run1 の同じ確認用では 302/324、run2 は 301/324） |
