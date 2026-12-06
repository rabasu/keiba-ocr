"""SQLite のスキーマ。1ファイルに読み取り・対応付け・確定・人の判断をまとめる。"""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS rows (
    row_id TEXT PRIMARY KEY,        -- vid:koma:side:col
    vid TEXT, koma INTEGER, side TEXT, col INTEGER,
    season_year INTEGER, season_order INTEGER
);
CREATE TABLE IF NOT EXISTS observations (
    row_id TEXT, field TEXT, reader TEXT,   -- reader: A=Claude, B=NDLOCR-Lite, GT=正解データ
    raw TEXT, norm TEXT, conf REAL,
    PRIMARY KEY (row_id, field, reader)
);
CREATE TABLE IF NOT EXISTS links (
    row_id TEXT PRIMARY KEY, horse_id TEXT, method TEXT, score REAL
);
CREATE TABLE IF NOT EXISTS link_pairs (
    row_a TEXT, row_b TEXT, score REAL, name_dist INTEGER, accepted INTEGER, detail TEXT
);
CREATE TABLE IF NOT EXISTS resolved (
    horse_id TEXT, field TEXT, value TEXT, norm TEXT, status TEXT,
    n_support INTEGER, n_rival INTEGER, detail TEXT,
    PRIMARY KEY (horse_id, field)
);
CREATE TABLE IF NOT EXISTS row_values (
    row_id TEXT, field TEXT, value TEXT, norm TEXT, status TEXT, detail TEXT,
    PRIMARY KEY (row_id, field)
);
-- 人の判断。anchor_row はその馬（季ごとの項目ならその行）に属する行の1つ。
-- note='row' はその行（その巻の翻刻）だけの判断（巻の間で食い違った行）。
-- 馬IDは対応付けのやり直しで変わりうるので、行で覚えておき、適用時に今の馬IDへ引き直す。
CREATE TABLE IF NOT EXISTS reviews (
    anchor_row TEXT, field TEXT, value TEXT, decided_at TEXT, seconds REAL, note TEXT
);
"""

# 再計算で作り直すテーブル（reviews は人の判断なので消さない）
DERIVED = ("rows", "observations", "links", "link_pairs", "resolved", "row_values")


def connect(path: Path | str) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def reset_derived(con: sqlite3.Connection) -> None:
    # 作り直すテーブルは消して作り直す（列の追加など定義の変更もこれで反映される）
    for t in DERIVED:
        con.execute(f"DROP TABLE IF EXISTS {t}")
    con.executescript(SCHEMA)
    con.commit()
