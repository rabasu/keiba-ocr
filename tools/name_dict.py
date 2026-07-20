"""
name_dict.py

Layer 3（データセット横断の整合、CLAUDE.md §3.10）の第1段:
正解データ（samples/*_manual.csv）から血統名の頻度辞書を作り、
OCR出力の血統3欄（父馬・母馬・母ノ父母）を編集距離で照合して
修正候補を提案する。

使い方:
    python -m tools.name_dict build                 # 辞書の中身を確認
    python -m tools.name_dict suggest <ocr.csv> [--out suggestions.csv]
    python -m tools.name_dict audit                 # 辞書内部の近接対を列挙

設計方針:
    - **自動修正は絶対にしない**（CLAUDE.md §3.4）。提案・列挙のみ。
      同じ種牡馬名は巻内で何十回も出現するため、「1枚では読めない小字も
      他の出現箇所が読めていれば直せる」（§3.10 Layer 3）が、直すのは
      原本を確認できる人間。
    - 辞書はオンザフライで構築する（ファイル永続化しない）。正解データは
      レビューのたびに増え、辞書ファイルの陳腐化・二重管理を避けたい。
      53頭程度なら構築は一瞬で終わる。
    - 種類トークンの語彙は config/validation.yaml の breed_prefix_vocab を
      読んで使う（Layer 2 と同じ知識を二重管理しない）。
    - "[不明]" はワイルドカード「〓」として扱い、〓との置換コストは0。
      これが「[不明]を含む名前の復元候補」の仕掛け（例: "函〓〓" は
      "函館" と距離1）。〓は原本に現れない字なので衝突しない。
"""

import argparse
import csv
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools import validate_csv as vcsv  # noqa: E402
from tools.eval_csv import _GLYPH_VARIANTS  # noqa: E402  字体正規化を評価系と共有

ROOT = Path(__file__).parent.parent
SAMPLES_DIR = ROOT / "samples"

# 血統名が入る3欄（config/fields.yaml の現行キー）
PEDIGREE_FIELDS = ("chichi_uma", "haha_uma", "haha_no_fubo")

# "[不明]"（判読不能・1トークンで複数文字のことがある）の置き換え先。
# 原本に現れない字を使い、レーベンシュタイン距離で置換コスト0の
# ワイルドカードとして扱う。
WILDCARD = "〓"

# 「不詳」は血統不明を表す定型語で、種類トークンなしで単独の行に書かれる
# （実例: page04 col6「内サラ、ロングトム／不詳」、page05 col8
# 「濠洋、不詳／濠洋、不詳」）。「／」除去で前の名前と融合するため、
# 名前の末尾に付いた「不詳」は独立したエントリに切り離す。
UNKNOWN_PSEUDO_NAME = "不詳"


# ---------------------------------------------------------------------------
# 正規化・編集距離
# ---------------------------------------------------------------------------

def normalize(value: str) -> str:
    """
    名寄せ用の正規化。「／」（物理行区切り）・空白・低信頼の「?」を除去し、
    "[不明]" をワイルドカード〓に、旧字体・小書き仮名を新字体・並字に
    そろえる（ラシカッター/ラシカツター型の揺れを同一視するため。
    tools/eval_csv.py の「実質精度」の測定と同じ字体正規化を共有する）。
    """
    s = unicodedata.normalize("NFC", value or "")
    s = s.replace("[不明]", WILDCARD)
    for ch in ("／", "/", " ", "　", "\t", "?", "？"):
        s = s.replace(ch, "")
    return s.translate(_GLYPH_VARIANTS)


def levenshtein(a: str, b: str) -> int:
    """
    レーベンシュタイン距離（stdlibのみ）。〓はワイルドカードで、
    どの文字との置換もコスト0とする（挿入・削除は通常どおり1。
    [不明] 1つが複数文字に相当することがあるため、その分は呼び出し側が
    閾値に上乗せする）。
    """
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            sub = 0 if (ca == cb or ca == WILDCARD or cb == WILDCARD) else 1
            cur.append(min(prev[j] + 1,        # 削除
                           cur[j - 1] + 1,     # 挿入
                           prev[j - 1] + sub)) # 置換
        prev = cur
    return prev[-1]


# ---------------------------------------------------------------------------
# 血統欄のエントリ分割
# ---------------------------------------------------------------------------

_PURE_KANA = re.compile(r"[ァ-ヾ〓]+")


def load_breed_vocab(rules: dict | None = None) -> list[str]:
    """validation.yaml の breed_prefix_vocab を長い順（最長一致用）で返す。"""
    rules = rules or vcsv.load_rules()
    vocab = rules["fields"]["chichi_uma"]["breed_prefix_vocab"]
    return sorted({normalize(t) for t in vocab}, key=len, reverse=True)


def split_pedigree(value: str, vocab: list[str]) -> tuple[list, list]:
    """
    血統欄の値を（正規化してから）「種類トークン、名前」のエントリ列に
    分割する。返り値は (entries, unknowns):
        entries:  [(token|None, name), ...]
        unknowns: [("prefix"|"fused", text), ...] — 語彙で解決できなかった
                  トークン部分。suggest がここに曖昧照合を掛ける
                  （実例: "来サラ"（prefix）、"…インタグリオー漢洋"（fused））

    仕組み: 「／」除去後の文字列を「、」で分割すると、
        先頭片 = トークン1 / 中間片 = 名前k + トークンk+1 / 末尾片 = 名前n
    になるので、中間片は語彙トークンの**最長サフィックス一致**で
    名前とトークンに切り分ける（「／」を先に消すのは、折り返しで
    エントリが物理行をまたぐため。例: "第二四イン／内洋、…"）。

    先頭片のサフィックス切り分けは、残り（=トークンなしの先頭名前）が
    純カナのときだけ許す。トークンなし名は輸入馬等の純カナ実例しかなく
    （「キキヨー」「アノ」）、漢字を許すと "来サラ"（米サラの誤読）が
    「来 + サラ」に誤分割されてしまうため。
    """
    s = normalize(value)
    if not s:
        return [], []
    pieces = s.split("、")

    entries: list[tuple[str | None, str]] = []
    unknowns: list[tuple[str, str]] = []

    if len(pieces) == 1:
        # 「、」なし = トークンなしの名前だけ（例: アンフオーチユネート）
        entries.append((None, s))
        return _expand_fusho(entries), unknowns

    # 先頭片: トークンのはず
    head = pieces[0]
    pending: str | None = None
    if head in vocab:
        pending = head
    else:
        matched = False
        for tok in vocab:  # 長い順
            if head.endswith(tok) and len(head) > len(tok):
                remainder = head[: -len(tok)]
                if _PURE_KANA.fullmatch(remainder):
                    entries.append((None, remainder))  # 例: キキヨー
                    pending = tok
                    matched = True
                    break
        if not matched:
            # トークン位置に未知の文字列（誤読の疑い）。名前としても
            # 残しつつ、suggest でトークン語彙と曖昧照合させる
            entries.append((None, head))
            unknowns.append(("prefix", head))
            pending = None

    # 中間片: 名前 + 次のトークン（最長サフィックス一致）
    for piece in pieces[1:-1]:
        for tok in vocab:
            if piece.endswith(tok) and len(piece) >= len(tok):
                entries.append((pending, piece[: -len(tok)]))
                pending = tok
                break
        else:
            # トークン境界が見つからない = 次のトークンが誤読されている疑い
            entries.append((pending, piece))
            unknowns.append(("fused", piece))
            pending = None

    entries.append((pending, pieces[-1]))
    return _expand_fusho(entries), unknowns


def _expand_fusho(entries: list) -> list:
    """名前の末尾に融合した「不詳」を独立エントリに切り離す（冒頭コメント参照）。"""
    result = []
    for tok, name in entries:
        if (name != UNKNOWN_PSEUDO_NAME
                and name.endswith(UNKNOWN_PSEUDO_NAME)
                and len(name) > len(UNKNOWN_PSEUDO_NAME)):
            result.append((tok, name[: -len(UNKNOWN_PSEUDO_NAME)]))
            result.append((None, UNKNOWN_PSEUDO_NAME))
        elif name:
            result.append((tok, name))
        elif tok:
            result.append((tok, ""))  # 名前が空でもトークン頻度は数える
    return result


# ---------------------------------------------------------------------------
# 辞書構築（build）
# ---------------------------------------------------------------------------

def build_dictionary(paths: list[Path] | None = None,
                     vocab: list[str] | None = None) -> tuple[Counter, Counter]:
    """
    正解データ（信頼できる人手レビュー済みCSV）から
    名前→出現回数・種類トークン→出現回数の頻度辞書を作る。
    """
    vocab = vocab or load_breed_vocab()
    if paths is None:
        paths = sorted(SAMPLES_DIR.glob("*_manual.csv"))
    names: Counter = Counter()
    tokens: Counter = Counter()
    for path in paths:
        for row in vcsv.load_ocr_csv(path):
            for field in PEDIGREE_FIELDS:
                entries, _ = split_pedigree(row.get(field, "") or "", vocab)
                for tok, name in entries:
                    if tok:
                        tokens[tok] += 1
                    if name:
                        names[name] += 1
    return names, tokens


# ---------------------------------------------------------------------------
# 照合・提案（suggest）
# ---------------------------------------------------------------------------

def _plausible_cand(name: str, cand: str,
                    conf_pairs: set[tuple[str, str]] | None) -> bool:
    """name→cand の置換が「誤読としてあり得るか」（tools/misreadings の
    実観測誤読＋手作り字形表 conf_pairs で判定）。

    - conf_pairs が None なら常に許可（フィルタ無効＝従来動作）。
    - 長さが違う（挿入・削除）候補はこのフィルタの対象外＝許可（星旗/波旗の
      ような1字置換だけを字形で選別する。長音欠落などの挿入削除は別種）。
    - 〓（[不明]＝判読不能）の位置は誤読でなく欠損なので免除。〓以外の実置換が
      すべて conf_pairs にあるときだけ「あり得る誤読」とみなす。
    """
    if conf_pairs is None or len(name) != len(cand):
        return True
    subs = [(a, b) for a, b in zip(name, cand) if a != b and a != WILDCARD]
    return all((a, b) in conf_pairs for a, b in subs)


def _match_name(name: str, names: Counter,
                conf_pairs: set[tuple[str, str]] | None = None) -> dict | None:
    """
    名前1つを辞書と照合し、修正候補（提案dict）または None を返す。
    完全一致は提案不要。閾値は max(1, len//4) + ワイルドカード数
    （[不明]1つは複数文字に相当しうるため上乗せ。過剰提案よりも
    取りこぼし気味でよい: 提案はレビューの補助であり自動修正はしない）。

    conf_pairs を渡すと、同長1字差の候補を「字形が近い＝あり得る誤読」だけに
    絞る（星旗/波旗は残し・グリオー/ダリオは直す。ユーザー方針 2026-07-19）。
    """
    if not name or not name.strip(WILDCARD):
        return None  # 全部ワイルドカード（例: "〓〓"）は何にでも合うので無意味
    if name in names:
        return None
    wildcards = name.count(WILDCARD)
    threshold = max(1, len(name) // 4) + wildcards
    # 候補選別の第2キー = 実文字（非ワイルドカード）の共有数。
    # [不明] を含む名前（例「函〓〓」）は、〓が任意の字に置換コスト0で合う
    # ため、辞書が育つほど距離1で合う候補が大量に出る（〓〓が任意2字に合致し
    # 「函」を1字削るだけで、あらゆる2字名と距離1になる）。頻度だけで選ぶと
    # 実文字「函」を含まない高頻度の別名（イボア・不詳…）に本来の「函館」が
    # 埋もれる。実文字の一致を頻度より優先して、復元候補を候補群に残す。
    real = {c for c in name if c != WILDCARD}
    scored = sorted(
        (levenshtein(name, cand),
         -sum(ch in cand for ch in real),
         -names[cand], cand)
        for cand in names
    )
    if not scored or scored[0][0] > threshold:
        return None
    best = scored[0][0]
    cands = [c for d, _s, _f, c in scored if d == best]
    # 「あり得る誤読」だけに絞る（字形の遠い別物への寄せを出さない）。
    cands = [c for c in cands if _plausible_cand(name, c, conf_pairs)][:3]
    if not cands:
        return None
    return {
        "kind": "name",
        "ocr_text": name,
        "suggestion": "|".join(cands),
        "distance": best,
        "dict_freq": names[cands[0]],
    }


def _match_unknown_token(kind: str, text: str, tokens: Counter) -> dict | None:
    """
    語彙で解決できなかったトークン部分を既知トークンと曖昧照合する。
    - prefix: 文字列全体をトークンとみなして比較（例: 来サラ→米サラ）
    - fused:  「名前+トークン」の融合片なので、各既知トークンと同じ長さの
      サフィックスだけを比較（例: "…インタグリオー漢洋" の末尾2字
      漢洋→濠洋）。距離0は起こらない（語彙一致なら分割済みのため）。

    最良距離の候補は**全部**返す（「|」区切り）。例えば 漢洋 は 濠洋 とも
    内洋 とも距離1で、頻度だけで片方に決めると誤誘導になる。どれが正しい
    かは原本を見る人間が決める（自動修正をしない方針と同じ理由）。
    並び順は (字数差, 頻度降順): 誤読は字形の置換が主で、字の湧き出し・
    消失（字数が変わる）より起こりやすいため、同字数を先に出す。
    """
    cands = []  # (距離, 字数差, -頻度, surface, token)
    for tok, freq in tokens.items():
        if kind == "prefix":
            surface = text
        else:
            if len(text) <= len(tok):
                continue
            surface = text[-len(tok):]
        if len(surface) - surface.count(WILDCARD) < 2:
            # ワイルドカードだらけのサフィックス（例: "〓〓" や "ロ〓〓"）は
            # ほぼどのトークンとも距離0〜1になってしまう。トークンと断定
            # できる実文字が2字未満なら根拠不足として照合しない
            continue
        d = levenshtein(surface, tok)
        if d <= 1 and d < len(tok):
            cands.append((d, abs(len(surface) - len(tok)), -freq, surface, tok))
    if not cands:
        return None
    cands.sort()
    best_d, _, _, best_surface, _ = cands[0]
    picked = [c for c in cands if c[0] == best_d and c[3] == best_surface][:3]
    return {
        "kind": "token",
        "ocr_text": best_surface,
        "suggestion": "|".join(c[4] for c in picked),
        "distance": best_d,
        "dict_freq": -picked[0][2],
    }


def _is_sire_field(field: str) -> bool:
    """種牡馬名が現れうるフィールドか（父馬・母ノ父母）。繁殖牝馬（母馬）は
    馬名だけでの推定が困難なのでコーパス名寄せの対象にしない（ユーザー方針
    2026-07-19。§3.10 の「種牡馬に絞れば馬名だけで精度が出る」）。"""
    return field in ("chichi_uma", "haha_no_fubo")


def _is_sire_entry(field: str, entry_index: int) -> bool:
    """そのエントリが種牡馬か。父馬は全体、母ノ父母は先頭エントリ（＝母の父）が
    種牡馬で、以降（母の母）は繁殖牝馬。"""
    if field == "chichi_uma":
        return True
    if field == "haha_no_fubo" and entry_index == 0:
        return True
    return False


def build_sire_dictionary(paths: list[Path] | None = None,
                          vocab: list[str] | None = None) -> Counter:
    """種牡馬名（父馬の全エントリ＋母ノ父母の先頭エントリ＝母の父）の頻度辞書。
    繁殖牝馬名を混ぜない分、馬名だけでの照合精度が上がる。"""
    vocab = vocab or load_breed_vocab()
    if paths is None:
        paths = sorted(SAMPLES_DIR.glob("*_manual.csv"))
    sires: Counter = Counter()
    for path in paths:
        for row in vcsv.load_ocr_csv(path):
            entries, _ = split_pedigree(row.get("chichi_uma", "") or "", vocab)
            for _tok, name in entries:
                if name:
                    sires[name] += 1
            entries, _ = split_pedigree(
                row.get("haha_no_fubo", "") or "", vocab)
            if entries and entries[0][1]:
                sires[entries[0][1]] += 1
    return sires


def find_suggestions(rows: list[dict], names: Counter, tokens: Counter,
                     vocab: list[str],
                     conf_pairs: set[tuple[str, str]] | None = None
                     ) -> list[dict]:
    """OCR出力の行リストから修正候補（提案のみ・修正はしない）を集める。

    - `names` は種牡馬辞書（build_sire_dictionary）を渡す想定。名前の照合は
      種牡馬エントリ（父馬・母の父）だけに絞る（繁殖牝馬は提案しない）。
    - `conf_pairs`（tools/misreadings）を渡すと、名前の距離1提案を「字形が近い＝
      あり得る誤読」だけに絞る（星旗/波旗は残す）。
    - トークン（品種）の照合は父母を問わず全フィールドで行う（品種の誤読は
      名前と違い母集団が閉語彙で限られ、フィールドに依らないため）。
    """
    suggestions = []
    for row in rows:
        idx = row.get("column_index", "")
        for field in PEDIGREE_FIELDS:
            value = row.get(field, "") or ""
            entries, unknowns = split_pedigree(value, vocab)
            # トークンを切り出せた融合片は、名前としての照合をスキップする
            # （トークン提案＋残り部分の照合で二重報告になるため）
            resolved_fused: set[str] = set()
            for kind, text in unknowns:
                sugg = _match_unknown_token(kind, text, tokens)
                if sugg:
                    suggestions.append(
                        {"column_index": idx, "field": field, **sugg})
                    # 融合片からトークンを取り除いた残り（=名前）も照合する
                    # （種牡馬フィールドのみ。母馬の融合名は提案しない）
                    if kind == "fused":
                        resolved_fused.add(text)
                        if _is_sire_field(field):
                            rest = text[: -len(sugg["ocr_text"])]
                            nsugg = _match_name(rest, names, conf_pairs)
                            if nsugg:
                                suggestions.append(
                                    {"column_index": idx, "field": field,
                                     **nsugg})
            for entry_index, (tok, name) in enumerate(entries):
                if name in resolved_fused:
                    continue
                if not _is_sire_entry(field, entry_index):
                    continue  # 繁殖牝馬（母馬・母の母）は名寄せしない
                sugg = _match_name(name, names, conf_pairs)
                if sugg:
                    suggestions.append(
                        {"column_index": idx, "field": field, **sugg})
    return suggestions


# ---------------------------------------------------------------------------
# 辞書内部の相互照合（audit）
# ---------------------------------------------------------------------------

def audit_pairs(names: Counter) -> list[tuple[int, str, str]]:
    """
    辞書内の近接エントリ対（正解データ自体の表記揺れ・タイポの疑い）を
    列挙する。ユーザーが原本確認で統一するための材料
    （実例: オーノル/オーノール — おそらく同一馬）。

    足切り: 距離1は3文字以上、距離2は5文字以上の対だけを出す。
    漢字1〜2字の馬名（富勇/富巌 等）は距離1でも別馬が普通で、
    全部並べるとノイズになるため。
    """
    keys = sorted(names)
    pairs = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if abs(len(a) - len(b)) > 2:
                continue
            shorter = min(len(a), len(b))
            d = levenshtein(a, b)
            if (d == 1 and shorter >= 3) or (d == 2 and shorter >= 5):
                pairs.append((d, a, b))
    return sorted(pairs)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _print_suggestions(suggestions: list[dict]) -> None:
    if not suggestions:
        print("提案なし（すべて辞書と完全一致、または近い候補なし）")
        return
    print(f"{'col':>4} {'field':<14} {'種別':<6} {'OCR該当部分':<16} "
          f"{'候補':<20} {'距離':>4} {'頻度':>4}")
    for s in suggestions:
        print(f"{str(s['column_index']):>4} {s['field']:<14} "
              f"{s['kind']:<6} {s['ocr_text']:<16} {s['suggestion']:<20} "
              f"{s['distance']:>4} {s['dict_freq']:>4}")


def main():
    parser = argparse.ArgumentParser(
        description="血統名辞書（Layer 3）の構築・照合。提案のみ・自動修正なし")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="辞書を構築して中身を表示")
    p_sugg = sub.add_parser("suggest", help="OCR出力CSVを辞書と照合して修正候補を提案")
    p_sugg.add_argument("csv_path", type=Path)
    p_sugg.add_argument("--out", type=Path, help="提案をCSVに書き出す")
    p_audit = sub.add_parser("audit", help="辞書内の近接エントリ対（表記揺れ疑い）を列挙")
    for p in (p_build, p_sugg, p_audit):
        p.add_argument("--samples-dir", type=Path, default=None,
                       help="正解データのディレクトリ（既定: samples/）")
    args = parser.parse_args()

    vocab = load_breed_vocab()
    paths = None
    if args.samples_dir:
        paths = sorted(args.samples_dir.glob("*_manual.csv"))
    names, tokens = build_dictionary(paths, vocab)
    n_sources = len(paths) if paths is not None else len(
        sorted(SAMPLES_DIR.glob("*_manual.csv")))
    print(f"[dict] 正解データ {n_sources} ファイルから "
          f"名前 {len(names)} 種（延べ {sum(names.values())}）・"
          f"トークン {len(tokens)} 種を収集\n")

    if args.command == "build":
        print("--- 種類トークン頻度 ---")
        for tok, freq in tokens.most_common():
            print(f"  {tok:<8}{freq:>4}")
        print("\n--- 名前頻度（上位30） ---")
        for name, freq in names.most_common(30):
            print(f"  {name:<24}{freq:>4}")

    elif args.command == "suggest":
        rows = vcsv.load_ocr_csv(args.csv_path)
        suggestions = find_suggestions(rows, names, tokens, vocab)
        print(f"=== suggest: {args.csv_path.name}（提案 {len(suggestions)} 件） ===")
        _print_suggestions(suggestions)
        if args.out:
            with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=[
                    "column_index", "field", "kind", "ocr_text",
                    "suggestion", "distance", "dict_freq"])
                writer.writeheader()
                writer.writerows(suggestions)
            print(f"\n提案を書き出しました: {args.out}")

    elif args.command == "audit":
        pairs = audit_pairs(names)
        print(f"=== audit: 近接エントリ対 {len(pairs)} 組 ===")
        for d, a, b in pairs:
            print(f"  距離{d}: {a} ({names[a]}回) / {b} ({names[b]}回)")
        if not pairs:
            print("  なし")


if __name__ == "__main__":
    main()
