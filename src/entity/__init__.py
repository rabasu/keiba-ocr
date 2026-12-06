"""巻をまたいで同じ馬をまとめ、馬単位で値を確定する層（3巻実証。docs/pilot_3vol_design.md）。

- db: SQLite のスキーマと読み書き
- textutil: 正規化・編集距離・漢数字
- link: 対応付け（行 → 馬ID）
- resolve: 確定判定（馬 × 項目 → 確定／単独／未確定）
- evaluate: 正解データとの比較と報告
- pipeline: 取り込みから報告までの一括実行
"""
