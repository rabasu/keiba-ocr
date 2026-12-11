"""
reader_claude.py

読み手A: 既存のセル単位方式（src/ocr.py・src/prompts.py。複数列まとめ＋Message
Batches API）を、巻ごとの欄構成（config/volumes.yaml）で動かす。3巻実証用。

既存の OCR 機構は fields.yaml の欄定義を前提にしているので、実行中だけ
prompts.load_field_schema を「巻の欄構成に合わせた定義」に差し替える
（CLAUDE.md §3.18 追補で登録区分だけを再OCRしたときと同じ手法）。除外項目は無し
（全項目を読む）。プロンプトの規約（行画像1枚=1要素、母ノ父母はセル全体、小書き禁止
など）はそのまま効く。

要るもの: ANTHROPIC_API_KEY（.env または環境変数）。このリポジトリのクラウド環境には
キーを置かないので、ユーザーのPCで実行する（docs/pilot_3vol_design.md §9）。
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from src import ocr, prompts, segment
from src.volumes import (SPLITTERS, Volume, cell_layout, expand_cells,
                         segment_volume_page)

# 巻の欄構成にある新しい欄（fields.yaml に無いもの）のラベルと注記
EXTRA_FIELD_DEFS = {
    "uma_mei": {
        "label": "馬名",
        "notes": "見出し行に相当。カナが1文字ずつ縦に積まれている場合がある。馬名の下や脇に"
                 "括弧書きの小字（舊名・改名の注記、アラブ血量。例:（舊名マイアミー）（三九・一））が"
                 "あれば、括弧ごと印字どおり馬名の後に続けて書く（落とさない）。馬名の上に「△」の印"
                 "（地方競馬に出馬登録した古馬の印）があれば、馬名の先頭に「△」と書く"
                 "（例: △イワヲ）。これは注記記号を含めない規則の例外。",
    },
    "shori_izen": {
        "label": "勝利度数（上の小欄・前季まで）",
        "notes": "勝利度数欄の上の小欄。前季までの勝利度数（漢数字。「障」が付くことが"
                 "ある）。記載が無ければ空。",
    },
    "shori_dosuu": {
        "label": "勝利度数（下の小欄・今季）",
        "notes": "勝利度数欄の下の小欄。記載が無ければ空。",
    },
    "honshougaku": {
        "label": "本賞額（七春以後）",
        "notes": "賞金の額。漢数字で、位取りの読点や〇を含む（例: 一〇〇、一、二〇〇、九、〇〇〇）。"
                 "書かれたとおりに書き起こす。記載が無ければ空。",
    },
    "keiro_sei_nenrei": {
        "label": "毛色・性・年齢",
        "notes": "縦1行に毛色（鹿・栗・黒鹿・栃栗など）、性（牡・牝・騸）、年齢（漢数字）が"
                 "続けて書かれている。書かれた順に1つの文字列として書き起こす（例: 栗牝七）。",
    },
}

# 料金（USD / 100万トークン、定価）。バッチは半額。
PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-fable-5-2": (8.0, 40.0),
}


def volume_field_schema(vol: Volume, only_fields: set[str] | None = None) -> list[dict]:
    """巻の欄構成に合わせた、prompts.load_field_schema 互換の欄定義。

    only_fields: 指定すると、それ以外の欄を exclude にする（送らない・読ませない）。
    条件を変えた読み直しの実験で、1つの欄だけを読むときに使う。"""
    base = {f["key"]: f for f in _load_base()}
    out = []
    for cell in cell_layout(vol):
        key = cell["split"] or cell["keys"][0]
        d = dict(base.get(key, {}))
        if vol.layout_name != "L6" and key in EXTRA_FIELD_DEFS:
            d.update(EXTRA_FIELD_DEFS[key])
        d["key"] = key
        d.setdefault("label", key)
        d["max_lines"] = cell["max_lines"]
        d["whole_cell"] = cell["whole_cell"]
        d["exclude"] = bool(only_fields) and key not in only_fields
        out.append(d)
    return out


def _load_base() -> list[dict]:
    import yaml
    with open(prompts.FIELDS_YAML, encoding="utf-8") as f:
        return yaml.safe_load(f)["fields"]


@contextmanager
def volume_schema(vol: Volume, model: str, only_fields: set[str] | None = None,
                  effort: str = "low", upscale: int | None = None):
    """実行中だけ欄定義・モデル・effort・拡大率を巻用（実験条件）に差し替える。"""
    saved = (prompts.load_field_schema, ocr.MODEL, ocr._EXTRA_KW, ocr.MULTI_MAX_TOKENS,
             ocr.CELL_UPSCALE)
    schema = volume_field_schema(vol, only_fields)
    prompts.load_field_schema = lambda: schema
    ocr.MODEL = model
    # claude-opus-5-5 は thinking を無効にできない（{"type": "disabled"} は 400）。
    # 思考は省略（＝adaptive）し、effort を low にして思考を最小にする。思考トークンも
    # max_tokens に含まれるので、出力上限を広げる（応答本文はテキストブロックだけを読む）。
    # effort を上げると思考が長くなるので、さらに広げる。
    ocr._EXTRA_KW = {"output_config": {"effort": effort}}
    ocr.MULTI_MAX_TOKENS = 16000 if effort == "low" else 32000
    if upscale:
        ocr.CELL_UPSCALE = upscale
    try:
        yield
    finally:
        (prompts.load_field_schema, ocr.MODEL, ocr._EXTRA_KW,
         ocr.MULTI_MAX_TOKENS, ocr.CELL_UPSCALE) = saved


def page_cell_lines(page_bgr: np.ndarray, vol: Volume,
                    only_fields: set[str] | None = None) -> list[list[list[np.ndarray]]]:
    """1ページを、読み手Bと同じ切り出しで「列→欄→行画像」に分ける。
    only_fields を指定すると、それ以外の欄は行画像を空にする（送らない）。"""
    layout = cell_layout(vol)
    n = len(layout)
    cols, grid = segment_volume_page(page_bgr, vol)
    out = []
    for ci, col in enumerate(cols):
        cell_lines = []
        for c, cell in zip(segment.crop_cells(col, grid[ci]), layout):
            if only_fields and (cell["split"] or cell["keys"][0]) not in only_fields:
                cell_lines.append([])
                continue
            lines = segment.split_cell_lines(c, max_lines=cell["max_lines"],
                                             min_narrow_ink=cell["min_ink"])
            if cell["whole_cell"]:
                cell_lines.append([c] if lines else [])
            else:
                cell_lines.append(lines)
        out.append(cell_lines)
    return out


def read_pages_claude(
    pages: list[tuple[str, np.ndarray]], vol: Volume, model: str = "claude-opus-5-5",
    log=print, only_fields: set[str] | None = None, effort: str = "low",
    upscale: int | None = None,
) -> tuple[dict[str, list[dict]], float]:
    """複数ページをまとめて1回のバッチで読む。

    pages: [(page_key, ページ画像)]。戻り値: ({page_key: 列ごとの行dict}, 推定費用USD)。
    only_fields / effort / upscale は条件を変えた読み直しの実験用（既定は本番と同じ）。
    only_fields を指定したときは、行dictにはその欄だけが入る。
    """
    import anthropic

    from src.env import load_env

    load_env()      # .env の ANTHROPIC_API_KEY（既存の環境変数は上書きしない）
    layout = cell_layout(vol)
    columns: list[tuple[str, list]] = []
    for key, img in pages:
        for ci, cl in enumerate(page_cell_lines(img, vol, only_fields)):
            columns.append((f"{key}#{ci}", cl))
    client = anthropic.Anthropic()
    # 1欄だけ読むと1列=画像1〜数枚になり、本番の上限（90枚）では数十列が1リクエストに
    # 詰まる。本番（約5列/リクエスト）から離れすぎないよう、列数で15に抑える。
    kw = {"max_images_per_request": 15} if only_fields else {}
    with volume_schema(vol, model, only_fields, effort, upscale):
        res = ocr.transcribe_columns_batch(client, columns, log=log, **kw)
    p_in, p_out = PRICES.get(model, (5.0, 25.0))
    cost = 0.0
    out: dict[str, list[dict]] = {key: [] for key, _ in pages}
    for cid, _ in columns:
        key, ci = cid.rsplit("#", 1)
        r = res[cid]
        cost += (r.input_tokens * p_in + r.output_tokens * p_out) / 1e6 * 0.5
        values = []
        for cell in layout:
            k = cell["split"] or cell["keys"][0]
            values.append(r.data.get(k, "") if not r.error else "")
        row = {"column_index": int(ci)}
        cells = expand_cells(layout, values)
        if only_fields:
            keep = set()
            for cell in layout:
                k = cell["split"] or cell["keys"][0]
                if k in only_fields:
                    keep |= set(SPLITTERS[k]("")) if cell["split"] else {k}
            cells = {k: v for k, v in cells.items() if k in keep}
        row.update(cells)
        row["error"] = r.error or ("; ".join(r.warnings) if r.warnings else "")
        out[key].append(row)
    return out, cost
