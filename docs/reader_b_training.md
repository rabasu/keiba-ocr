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
  - 2026-12-06 時点で page12〜35 の24ページから 5094 行（うち確認用 295 行）。
- 読み手A（Claude）の出力は教材に使わない（Bの独立性を保つ。Bが学ぶのは人が確かめた正解だけ）。

## 手順

```
# 1. 教材づくり（onnxruntime と NDLOCR-Lite の clone があれば動く。1分弱）
python -m tools.reader_b_train make-data

# 2. 学習（PyTorch と parseq が要る。下記）。CPU でも回る（4コアで1エポック約3分）
python -m tools.reader_b_train train --ckpt parseq-ndl-24x256-30-tiny-499epoch-261124.ckpt \
    --out output/b_train/run1 --epochs 15 --batch 64 --lr 4e-4 [--cpu]

# 3. 読み手Bで使える ONNX に変換
python -m tools.reader_b_train export --ckpt output/b_train/run1/best.ckpt \
    --out output/b_train/parseq-keiba-30.onnx

# 4. 3巻実証で比べる（公開モデルの B はそのまま残し、B_ft に読ませる）
python -m tools.pilot read-b --rec30 output/b_train/parseq-keiba-30.onnx --tag ft
python -m tools.pilot run --b B_ft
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
- `check-export` で、変換後の ONNX が PyTorch のモデルと同じ読みをすることを確かめられる
  （元のチェックポイントで 150/150 一致を確認済み）。
- 公開されている ONNX は、同名のチェックポイントから作ったものと完全には一致しない
  （旧字体・新字体の出し分けなどが違う。正解率は確認用150行で同じ 94/150）。比べるときは、
  学習前の基準として公開 ONNX（既存の B）を使う。
