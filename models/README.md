# 読み手Bの採用モデル

追加学習した読み手B（NDLOCR-Lite の30字モデル PARSeq）のうち、本番で使うと決めたものだけを置く
（`docs/production_run.md`「読み手Bの追加学習」）。実験の版や教材（行画像の切り抜き）は `output/b_train/`
（git に入れない。個人送信の画像の切り抜きを含むため）。

| ファイル | 教材 | 読み方 | 検査ページでの成績 |
|---|---|---|---|
| `parseq-keiba-30-v10.onnx` | 6秋（評価用イ節を除く）・7春・7秋・8秋・12春151〜153（公開）・12春の個人送信326〜328 | `--squeeze` | 12春154〜155 公開 94.6%（v9 91.6%） |

使い方: `python -m tools.pilot read-b --vol <巻> --rec30 models/parseq-keiba-30-v10.onnx --squeeze --tag ft10`

新しい版は `reader_b_train gate` で今の版と比べ、採用するときだけここに足して表に1行書く。
