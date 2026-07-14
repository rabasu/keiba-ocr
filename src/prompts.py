"""
prompts.py

Claude に列画像を渡して構造化させる際のプロンプトを組み立てる。

ここに書かれているルールは、すべて人手検証で判明した失敗パターンへの
対処である。新しい失敗パターンが見つかったら、コード内の値を直接書き換える
のではなく、このファイルに追記していくこと（再現性・レビューのため）。
"""

import yaml
from pathlib import Path

FIELDS_YAML = Path(__file__).parent.parent / "config" / "fields.yaml"


def load_field_schema() -> list[dict]:
    with open(FIELDS_YAML, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["fields"]


def build_system_prompt() -> str:
    fields = load_field_schema()
    field_lines = "\n".join(
        f"  {i+1}. {f['label']} (key: \"{f['key']}\")"
        + (f" — {f['notes']}" if f.get("notes") else "")
        for i, f in enumerate(fields)
    )
    keys_json_example = ", ".join(f'"{f["key"]}": "..."' for f in fields)

    return f"""あなたは戦前期の日本語競馬名簿（縦書き・文語体・旧字体を含む）を
一列ずつ画像から書き起こす専門家です。渡される画像は、1頭分のデータに
相当する「1列」だけを切り出したものです。他の列の情報は一切含まれて
いません。

## 出力するべき項目（上から下の順）
{field_lines}

## 絶対に守ること
1. **この画像に写っている文字だけを書き起こしてください。**
   会話の前後の文脈や、一般的な馬名・地名の知識から推測して埋めては
   いけません。読めない文字は絶対に創作せず "[不明]" と書いてください。
2. 各項目の境界は、画像内の**改行・相対位置**のみで判断してください。
   ある単語が「馬名らしくない」「地名がそのまま使われていて不自然」
   といった内容面の"それらしさ"で境界を動かさないでください。
   戦前の馬名には地名や意外な単語がそのまま使われることが多くあります。
3. 「母の父」「母の母」は、凡例上は1つの欄（母ノ父母）ですが、実データ
   では改行で2行に分かれています。1行目を母の父、2行目を母の母として
   分割してください。どちらか一方しか書かれていない場合は、書かれて
   いる方をその項目に入れ、もう片方は空文字列にしてください。
4. 「牡」「牝」は字形が非常に似ています。自信が持てない場合は、
   値の末尾に "?" を付けてください（例: "牡?"）。
5. 出力は必ず以下のキーを持つ1つのJSONオブジェクトのみとしてください。
   説明文・前置き・Markdownのコードフェンスは一切不要です。

## 出力フォーマット
{{{keys_json_example}}}
"""


def build_user_text() -> str:
    return (
        "添付した画像は登録馬名簿の1列分です。"
        "指示に従い、この列の内容だけをJSONで書き起こしてください。"
    )


# ---------------------------------------------------------------------------
# セル方式（行=罫線検出で機械分割済み）のプロンプト
#
# 列画像を項目ごとのセルに機械的に切り分けてから渡すため、LLMは
# 「どの範囲がどの項目か」の判断を一切しなくてよい。行またぎの混同を
# 構造的に排除するための方式（正解データとの比較で、支配的なエラーが
# 項目境界の誤りだったことが判明した経緯による）。
# ---------------------------------------------------------------------------

def build_cell_layout() -> list[dict]:
    """
    セル（=原本の罫線で区切られた欄）のリストを返す。fields.yaml の項目と
    1対1（「母ノ父母」も凡例どおり1項目として扱う。折り返しがあるため
    OCR段階で父/母に分割せず、行区切りを「／」で保持する設計）。

    Returns:
        [{"label": セルの見出し, "keys": [対応する出力キー...], "notes": str}]
    """
    return [
        {
            "label": f["label"],
            "keys": [f["key"]],
            "notes": f.get("notes", "") or "",
            "max_lines": f.get("max_lines"),
        }
        for f in load_field_schema()
    ]


def build_cell_system_prompt() -> str:
    cells = build_cell_layout()
    fields = load_field_schema()

    cell_lines = []
    for i, c in enumerate(cells):
        keys = " / ".join(f'"{k}"' for k in c["keys"])
        line = f"  {i + 1}. {c['label']} (key: {keys})"
        notes = c["notes"].strip().replace("\n", "")
        if notes:
            line += f" — {notes}"
        cell_lines.append(line)
    keys_json_example = ", ".join(f'"{f["key"]}": ["..."]' for f in fields)

    return f"""あなたは戦前期の日本語競馬名簿（縦書き・文語体・旧字体を含む）を
書き起こす専門家です。これから、名簿の1列（=1頭分）を原本の罫線と行間で
機械的に切り分けた画像を、項目名のラベル付きで順番に渡します。

- 項目が縦書き1行だけの場合: 「N. 項目名:」のラベルの後に画像が1枚。
- 項目が縦書き複数行の場合: 「N. 項目名 — 行1:」「N. 項目名 — 行2:」…の
  ラベル付きで、**読み順（原本の右の行が行1）に並べ替え済み**の行画像を
  1行ずつ渡します。

## 項目の一覧（渡す順）
{chr(10).join(cell_lines)}

## 絶対に守ること
1. **各画像に写っている文字だけを、その項目として書き起こしてください。**
   他の項目の内容や、一般的な馬名・地名の知識から推測して埋めては
   いけません。読めない文字は絶対に創作せず "[不明]" と書いてください。
   何も書かれていない項目は空配列 [] にしてください。
2. 各行画像は縦書き1行です。**上から下**に読んでください。
3. 出力のJSONでは、各項目の値を**文字列の配列**にしてください。
   配列の要素は渡した行画像と1対1です（行1の読み取り結果が最初の要素）。
   行画像が1枚だけの項目は要素1個の配列、「（空欄）」と示した項目は
   空配列 [] にしてください。**行画像の枚数と要素数は必ず一致**させ、
   複数の行を1要素にまとめたり、1枚の行画像を複数要素に分けたり
   しないでください。例: 行1「日高」行2「静内村」→ ["日高", "静内村"]。
   （長い記載は行の途中で折り返されていることがありますが、折り返しか
   どうかの判断はせず、行画像1枚 = 1要素としてください。）
   読める文字が全く無い行画像は "" としてください。
4. 書かれている内容が「馬名らしくない」「地名として不自然」といった
   内容面の"それらしさ"を理由に、読み取った文字を変えたり、別の項目に
   移したりしないでください。戦前の馬名・繁殖牝馬名には地名や意外な
   単語がそのまま使われることが多くあります。
5. 「牡」「牝」は字形が非常に似ています。自信が持てない場合は、
   値の末尾に "?" を付けてください（例: "牡?"）。
   勝利度数・年齢の欄に見える横棒1本は漢数字の "一" です（ダッシュ "―"
   ではありません）。體高の欄だけは、横長のダッシュ（―）のみの場合
   「記載なし」を意味するので、その行の要素を "" にしてください。
6. 読点は原本どおり "、" を使ってください（中黒 "・" にしない）。
   馬名の上部に付く "※" などの注記記号は値に含めないでください。
   画像の端に写り込んだ罫線（黒い直線）は文字ではないので無視して
   ください。
7. 出力は必ず以下のキーを持つ1つのJSONオブジェクトのみとしてください。
   説明文・前置き・Markdownのコードフェンスは一切不要です。

## 出力フォーマット
{{{keys_json_example}}}
"""


def build_cell_user_content(
    cell_lines_b64: list[list[str]], media_type: str
) -> list[dict]:
    """
    セルごとの行画像（base64のリストのリスト、外側は build_cell_layout() と
    同順、内側は読み順=右→左）から、ラベルと画像を交互に並べた
    user content ブロックのリストを作る。

    行が検出できなかったセル（空欄）は画像を送らず、ラベルに「空欄」と
    明記する（モデルに空文字列を返させるため）。
    """
    cells = build_cell_layout()
    if len(cell_lines_b64) != len(cells):
        raise ValueError(
            f"セル数 {len(cell_lines_b64)} がセル定義数 {len(cells)} と一致しません"
        )
    content: list[dict] = [{
        "type": "text",
        "text": "登録馬名簿の1列分を、項目ごと・行ごとに切り分けた画像です。"
                "指示に従い、1つのJSONで書き起こしてください。",
    }]
    for i, (cell, lines) in enumerate(zip(cells, cell_lines_b64)):
        label = f"{i + 1}. {cell['label']}"
        if not lines:
            content.append({"type": "text", "text": f"{label}: （空欄）"})
            continue
        if len(lines) == 1:
            content.append({"type": "text", "text": f"{label}:"})
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": media_type,
                           "data": lines[0]},
            })
            continue
        for j, b64 in enumerate(lines):
            content.append({"type": "text", "text": f"{label} — 行{j + 1}:"})
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": media_type,
                           "data": b64},
            })
    return content
