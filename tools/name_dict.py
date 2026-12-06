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
# 折り返し「／」（物理行区切り）の位置の保存・再挿入
# （コーパス名は「／」を除いて保持するため、素の名前を入れると折り返しが消える。
#  辞書候補の適用・replay 自動修正の双方で、元値の折り返し位置を復元するのに使う）
# ---------------------------------------------------------------------------

_NORMALIZE_REMOVE = {"／", "/", " ", "　", "\t", "?", "？"}


def _norm_break_offsets(raw_from: str) -> list[int]:
    """生値 raw_from の**正規化文字列上での「／」（物理行区切り）位置**を返す。
    1字ずつ写しながら正規化後の文字数を数え、「／」「/」に出会うたびその時点の
    文字数を記録する（"[不明]" は1文字ぶん、除去文字は0文字ぶん、字体展開は
    複数字ぶんに数える）。reinsert_breaks が候補側の分割位置に使う。"""
    offsets: list[int] = []
    norm_count = 0
    i, n = 0, len(raw_from)
    while i < n:
        if raw_from.startswith("[不明]", i):
            norm_count += 1
            i += len("[不明]")
            continue
        ch = raw_from[i]
        i += 1
        if ch in ("／", "/"):
            offsets.append(norm_count)
        elif ch in _NORMALIZE_REMOVE:
            continue
        else:
            norm_count += len(ch.translate(_GLYPH_VARIANTS))
    return offsets


def reinsert_breaks(raw_from: str, candidate: str) -> str:
    """raw_from に含まれる「／」（折り返しの物理行区切り）を、同じ正規化文字
    位置で candidate に再挿入する（辞書候補の適用・replay 自動修正の後も折り返し
    位置を保つ。辞書/コーパスの名前は「／」を除いて保持されるため）。

    例: raw_from="インタ／ダリオ", candidate="インタグリオー"
        → "インタ／グリオー"（「／」は "インタ" の後＝オフセット3）。
    オフセットが候補の範囲外（0 または末尾以降）になる「／」は落とす
    （空セグメントを生むだけ）。"""
    offsets = [o for o in _norm_break_offsets(raw_from)
               if 0 < o < len(candidate)]
    if not offsets:
        return candidate
    parts, prev = [], 0
    for o in offsets:
        parts.append(candidate[prev:o])
        prev = o
    parts.append(candidate[prev:])
    return "／".join(parts)


# ---------------------------------------------------------------------------
# 血統欄のエントリ分割
# ---------------------------------------------------------------------------

_PURE_KANA = re.compile(r"[ァ-ヾ〓]+")


def load_breed_vocab(rules: dict | None = None) -> list[str]:
    """validation.yaml の breed_prefix_vocab を長い順（最長一致用）で返す。"""
    rules = rules or vcsv.load_rules()
    vocab = rules["fields"]["chichi_uma"]["breed_prefix_vocab"]
    return sorted({normalize(t) for t in vocab}, key=len, reverse=True)


# フィールドごとの既知エントリ数（血統欄の構造）。父馬・母馬は1頭＝1エントリ、
# 母ノ父母は「母の父／母の母」の2エントリ。split_pedigree に上限として渡すと、
# 種類が現れる行が既に max_entries 個に達したあと、さらに「種類、名前」様の行が
# 出ても新エントリを開かず現在の名前に連結する（＝誤検出した3頭目を防ぐ安全弁）。
FIELD_MAX_ENTRIES = {"chichi_uma": 1, "haha_uma": 1, "haha_no_fubo": 2}


def _entry_start(row: str, vset: set[str]) -> tuple[str | None, str, bool]:
    """物理行が「種類、名前」の**エントリ開始行**か判定して分解する。

    返り値 (breed, name_part, is_start):
    - 行に「、」があり、先頭（最初の「、」より前）が非空 → エントリ開始。
      breed=先頭部（語彙内なら種類、語彙外なら誤読された種類）、name_part=残り。
      **最初の「、」でだけ切る**ので、名前内の中黒読点（当時の読点は現在の「・」
      の役割も兼ねる。§3.12。例「ゼ、ヴアイキング」）は name_part 側に残る。
    - それ以外（「、」なし、または先頭が空）→ is_start=False の折り返し行
      （前の名前の続き。例「タグリオー」「ノ三」）。
    """
    if "、" in row:
        pre, rest = row.split("、", 1)
        if pre != "":
            return pre, rest, True
    return None, row, False


def split_pedigree(value: str, vocab: list[str],
                   max_entries: int | None = None,
                   return_raw: bool = False):
    """
    血統欄の値を「種類トークン、名前」のエントリ列に分割する。返り値は
    (entries, unknowns):
        entries:  [(token|None, name), ...]
        unknowns: [("prefix", text), ...] — 語彙で解決できなかった種類トークン
                  （誤読の疑い）。suggest がここに曖昧照合を掛ける（例「漢洋」→濠洋・
                  「来サラ」→米サラ）。名前ではなく種類位置の文字列だけを載せる。

    return_raw=True のときは (entries, unknowns, raw_groups) の3要素を返す。
    raw_groups は最終 entries と同じ長さで、各エントリを構成した**元の（正規化前）
    ／区切りセグメント**のリスト。tools/name_audit.py がセル内の1エントリだけを
    外科的に置換する（他エントリ・旧字体・折り返しの「／」を保つ）ために使う。
    融合「不詳」の切り離しが起きたエントリは raw を空 [] にする（呼び出し側の
    「raw_groups の再構成 == 元のセル値」判定で auto-correct を無効化＝保守的）。

    仕組み（母の父母セルの特性に沿う。CLAUDE.md §3.5/§3.12）:
    **「／」（物理改行）を親エントリ境界の一次信号にする。** 母の父と母の母の間には
    必ず改行が入る（長い名前は途中で折り返して改行しうるが、父母が改行なしで
    続くことはない）。各物理行を `_entry_start` で判定し、
    - 「種類、名前」の**開始行** → 新しい親エントリ（最初の「、」でだけ種類を切る）
    - **折り返し行**（種類なし＝「、」を持たない行） → 直前の名前に連結
    することで、中黒読点・折り返し・**種類欠落**（純カナ名 例「キキヨー」）・
    **種類誤読**（漢洋＝濠洋の誤読でも「、を持つ行」で開始行と分かる）を一貫して扱う。
    行頭の種類が語彙外なら、その文字列を unknowns（prefix）に載せて suggest に回す
    （トークンには数えない＝誤読を辞書に混入させない）。

    max_entries（フィールド由来。FIELD_MAX_ENTRIES）は開くエントリ数の上限。
    達したあとの開始行様の行は折り返し扱いにする（3頭目の誤検出防止）。None は上限なし。

    **限界**: 父母が両方とも種類なしの純カナ名（例「ヤツパ／ジーレーカー」）は、
    折り返し行と種類欠落エントリが content 上区別できない。max_entries=2 で行数が
    ちょうど2なら各行を1エントリに割る救済のみ（それ以外は最善努力。§3.5 のとおり
    厳密な父母分割は意味理解を要するため人手レビューに委ねる）。
    """
    if not value:
        return ([], [], []) if return_raw else ([], [])
    vset = set(vocab)
    # 正規化前の生セグメントと正規化後を lockstep で保持する（return_raw 用）。
    raw_all = re.split(r"[／/]", value)
    norm_all = [normalize(r) for r in raw_all]
    rows: list[str] = []
    raws: list[str] = []
    for norm_seg, raw_seg in zip(norm_all, raw_all):
        if norm_seg:
            rows.append(norm_seg)
            raws.append(raw_seg)
    if not rows:
        return ([], [], []) if return_raw else ([], [])
    cap = max_entries if max_entries is not None else 10 ** 9

    entries: list[tuple[str | None, str]] = []
    entry_raws: list[list[str]] = []
    unknowns: list[tuple[str, str]] = []
    cur_tok: str | None = None
    cur_name = ""
    cur_raw: list[str] = []
    started = False

    def _join(a: str, b: str) -> str:
        # 中黒読点を復元しつつ連結（どちらか空なら「、」を挟まない）
        if not a:
            return b
        if not b:
            return a
        return a + "、" + b

    def flush():
        nonlocal cur_tok, cur_name, cur_raw, started
        if started:
            entries.append((cur_tok, cur_name))
            entry_raws.append(cur_raw)
        cur_tok, cur_name, cur_raw, started = None, "", [], False

    for i, (row, raw) in enumerate(zip(rows, raws)):
        pre, rest, is_start = _entry_start(row, vset)
        # 行0は必ずエントリ開始（種類なしの純カナ実体＝キキヨーも含む）
        new_entry = is_start or (i == 0)
        # 上限に達していれば新エントリを開かず折り返し扱い（3頭目の誤検出防止）
        if new_entry and started and len(entries) + 1 >= cap:
            new_entry = False

        if new_entry:
            flush()
            started = True
            cur_raw = [raw]
            if pre is None:
                cur_tok, cur_name = None, rest         # 種類なし純カナ名（キキヨー）
            elif pre in vset:
                cur_tok, cur_name = pre, rest          # 種類、名前
            else:
                # 誤読された種類（漢洋→濠洋 等）。トークンには数えず unknowns へ
                cur_tok, cur_name = None, rest
                unknowns.append(("prefix", pre))
        else:
            # 折り返し行：前の名前に連結。開始行様の行が上限で折り返しに回った
            # 場合は「pre、rest」を中黒読点で復元してから連結する
            frag = _join(pre, rest) if pre is not None else rest
            cur_name = (_join(cur_name, frag) if pre is not None
                        else (cur_name + frag if cur_name else frag))
            cur_raw.append(raw)
            started = True
    flush()

    # 種類欠落で undersplit したときの救済（§3.5 のユーザー方針「父母の間には
    # 必ず改行が入る」）。父母が両方とも種類なしの純カナ名だと開始行を種類で
    # 見つけられず1頭に融合するが、**物理行数がちょうど max_entries** なら
    # 「改行＝親境界」とみなして各行を1エントリに割る（実例「ヤツパ／ジーレーカー」・
    # 「濠サラ、ハアリー／ベシー」）。行数が超過（折り返し混在）だと境界が一意に
    # 定まらないので触らない＝最善努力（厳密分割は人手レビュー。§3.5）。
    if (max_entries is not None and len(entries) < max_entries
            and len(rows) == max_entries):
        entries, entry_raws, unknowns = [], [], []
        for row, raw in zip(rows, raws):
            pre, rest, _ = _entry_start(row, vset)
            if pre is None:
                entries.append((None, rest))
            elif pre in vset:
                entries.append((pre, rest))
            else:
                entries.append((None, rest))
                unknowns.append(("prefix", pre))
            entry_raws.append([raw])

    entries, entry_raws = _expand_fusho(entries, entry_raws)
    if return_raw:
        return entries, unknowns, entry_raws
    return entries, unknowns


def _expand_fusho(entries: list, entry_raws: list | None = None):
    """名前の末尾に融合した「不詳」を独立エントリに切り離す（冒頭コメント参照）。

    entry_raws を渡すと raw も追従させて (entries, entry_raws) を返す。切り離しが
    起きたエントリは元セル文字列への忠実な逆写像が一意でないため raw を空 [] にする
    （name_audit 側の「再構成==元値」判定で auto-correct を無効化する保守フラグ）。
    互換のため entry_raws=None のときは従来どおり entries のリストだけを返す。
    """
    result: list = []
    result_raw: list = []
    raws = entry_raws if entry_raws is not None else [None] * len(entries)
    for (tok, name), rw in zip(entries, raws):
        if (name != UNKNOWN_PSEUDO_NAME
                and name.endswith(UNKNOWN_PSEUDO_NAME)
                and len(name) > len(UNKNOWN_PSEUDO_NAME)):
            result.append((tok, name[: -len(UNKNOWN_PSEUDO_NAME)]))
            result.append((None, UNKNOWN_PSEUDO_NAME))
            result_raw.append([])
            result_raw.append([])
        elif name:
            result.append((tok, name))
            result_raw.append(rw)
        elif tok:
            result.append((tok, ""))  # 名前が空でもトークン頻度は数える
            result_raw.append(rw)
    if entry_raws is not None:
        return result, result_raw
    return result


# ---------------------------------------------------------------------------
# 母ノ父母の母父/母母分割（派生表現。生データ manual は忠実のまま）
# ---------------------------------------------------------------------------

def split_haha_no_fubo(value: str, vocab: list[str]
                       ) -> tuple[tuple, tuple, bool]:
    """母ノ父母セルを (母父エントリ, 母母エントリ, ambiguous) に分ける。

    エントリは split_pedigree と同じ (token|None, name)。ambiguous=True は
    「2エントリに割れなかった＝境界が一意に決まらない」で人手確認が要る
    （純カナ×2で種類トークンが無く物理行が3つ以上、など。§3.5 の限界）。
    生データ（manual）は変えない。コーパス構築・エクスポート・レビューの
    注目判定が**同じこの関数**を使う（判定の単一情報源）。
    """
    entries, _u = split_pedigree(
        value, vocab, max_entries=FIELD_MAX_ENTRIES["haha_no_fubo"])
    real = [(t, n) for t, n in entries if n]
    segs = [r for r in re.split(r"[／/]", value or "") if normalize(r)]
    if len(real) >= 2:
        return real[0], real[1], False
    # 1エントリしか取れないのに物理行が複数 ＝ 境界不定（融合したゴミ）
    ambiguous = len(segs) >= 2
    chichi = real[0] if real else (None, "")
    return chichi, (None, ""), ambiguous


def is_haha_fubo_ambiguous(value: str, vocab: list[str]) -> bool:
    """母ノ父母セルが母父/母母に一意分割できない（人手確認が要る）か。"""
    return bool(value) and split_haha_no_fubo(value, vocab)[2]


def haha_breed_dropped(value: str, vocab: list[str]) -> bool:
    """母ノ父母のどちらかの親の種類トークンが語彙外で split に捨てられたか
    （＝種類が欠落。エクスポートの安全網用）。

    非カタカナの誤読種類は Layer 2（validate_csv）が既にレビューでフラグする。
    カタカナ接頭辞は中黒読点の輸入馬名（「ゼ、ハーミツト」）と区別できず Layer 2 が
    免除するため、既知のカタカナ種類（アラ 等）は vocab に入れて解消し、残りは
    ここでデータセット上に印を付けて気づけるようにする（レビューには重複フラグを
    足さない＝ノイズ回避）。
    """
    if not value:
        return False
    _e, unknowns = split_pedigree(
        value, vocab, max_entries=FIELD_MAX_ENTRIES["haha_no_fubo"])
    return any(kind == "prefix" for kind, _t in unknowns)


def _entry_str(entry: tuple) -> str:
    """(token, name) を「種類、名前」形（トークンが無ければ名前のみ）に戻す。"""
    tok, name = entry
    return (tok + "、" + name) if tok and name else (name or tok or "")


# ---------------------------------------------------------------------------
# 辞書構築（build）
# ---------------------------------------------------------------------------

def _page_id_of(path: Path) -> str:
    stem = path.stem
    return stem[: -len("_manual")] if stem.endswith("_manual") else stem


def _effective_value(row: dict, page_id: str, field: str,
                     errata: dict | None) -> str:
    """コーパスに投入する血統欄の値。エラッタ登録セルは **corrected（正しい値）**を
    採る（未登録・corrected 空なら翻刻の生値）。

    コーパス（＝正解の名前の集合）は「原本どおりの誤綴り printed」ではなく
    「正しい値 corrected」で作るべき（CLAUDE.md autofix-unlock。エラッタで
    掃除した誤綴りがコーパスに残ると、後段の自動修正バックテストが歪む）。
    翻刻データ自体（manual）は原本忠実のまま保持し、ここで読み替えるだけ。
    """
    raw = row.get(field, "") or ""
    if not errata:
        return raw
    ent = errata.get((page_id, str(row.get("column_index", "")), field))
    if ent:
        corr = (ent.get("corrected") or "").strip()
        if corr:
            return corr
    return raw


def build_dictionary(paths: list[Path] | None = None,
                     vocab: list[str] | None = None,
                     apply_errata: bool = True,
                     errata: dict | None = None) -> tuple[Counter, Counter]:
    """
    正解データ（信頼できる人手レビュー済みCSV）から
    名前→出現回数・種類トークン→出現回数の頻度辞書を作る。

    apply_errata=True（既定）: samples/errata.csv の登録セルは corrected（正しい値）
    でコーパスに投入する（原本の誤字・表記揺れの掃除をコーパスへ反映。§3.15/
    autofix-unlock）。errata を渡さなければ既定の errata.csv を読む。apply_errata=False
    で従来どおり翻刻の生値（printed）から作る。
    """
    vocab = vocab or load_breed_vocab()
    if paths is None:
        paths = sorted(SAMPLES_DIR.glob("*_manual.csv"))
    if apply_errata and errata is None:
        errata = vcsv.load_errata()
    if not apply_errata:
        errata = None
    names: Counter = Counter()
    tokens: Counter = Counter()
    for path in paths:
        pid = _page_id_of(path)
        for row in vcsv.load_ocr_csv(path):
            for field in PEDIGREE_FIELDS:
                value = _effective_value(row, pid, field, errata)
                # 母ノ父母が母父/母母に一意分割できないセルは、融合したゴミ名を
                # コーパスに入れない（人手確認待ち。§3.5・レビューで注目セル化）
                if field == "haha_no_fubo" and is_haha_fubo_ambiguous(value, vocab):
                    continue
                entries, _ = split_pedigree(
                    value, vocab, max_entries=FIELD_MAX_ENTRIES.get(field))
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
        # 完全一致でも、誤読がコーパス（manual）に混入していれば辞書エントリに
        # なりうる（実例: OCR「ボートランドベー」＝頻度4、正しくは「ポートランドベー」
        # ＝頻度9。ボ↔ポ の誤読が正解データ4ページに混入）。字形が近い（あり得る
        # 誤読＝等長1字置換で conf_pairs）距離1の別エントリが**明確に高頻度**なら、
        # 誤読の疑いとしてヒント提示する（自動修正はしない・§3.4/§3.11。採否は
        # 原本を見る人間が決める）。提案「だけ」のセルは注目セルに昇格しない
        # （flagged_only ではフラグ/NDL不一致のセルに併記されるときだけ表示）ため、
        # 表示は既に開いているセルに限定されノイズにならない。
        own = names[name]
        alts = sorted(
            (cand for cand in names
             if cand != name and len(cand) == len(name)
             and names[cand] > own
             and levenshtein(name, cand) == 1
             and _plausible_cand(name, cand, conf_pairs)),
            key=lambda c: (-names[c], c),
        )[:3]
        if not alts:
            return None
        return {
            "kind": "name",
            "ocr_text": name,
            "suggestion": "|".join(alts),
            "distance": 1,
            "dict_freq": names[alts[0]],
        }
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
                          vocab: list[str] | None = None,
                          apply_errata: bool = True,
                          errata: dict | None = None) -> Counter:
    """種牡馬名（父馬の全エントリ＋母ノ父母の先頭エントリ＝母の父）の頻度辞書。
    繁殖牝馬名を混ぜない分、馬名だけでの照合精度が上がる。

    apply_errata=True（既定）: エラッタ登録セルは corrected でコーパスに投入する
    （build_dictionary と同じ理由。§3.15/autofix-unlock）。"""
    vocab = vocab or load_breed_vocab()
    if paths is None:
        paths = sorted(SAMPLES_DIR.glob("*_manual.csv"))
    if apply_errata and errata is None:
        errata = vcsv.load_errata()
    if not apply_errata:
        errata = None
    sires: Counter = Counter()
    for path in paths:
        pid = _page_id_of(path)
        for row in vcsv.load_ocr_csv(path):
            entries, _ = split_pedigree(
                _effective_value(row, pid, "chichi_uma", errata), vocab,
                max_entries=FIELD_MAX_ENTRIES["chichi_uma"])
            for _tok, name in entries:
                if name:
                    sires[name] += 1
            hv = _effective_value(row, pid, "haha_no_fubo", errata)
            if is_haha_fubo_ambiguous(hv, vocab):
                continue  # 境界不定＝母の父を確定できないので入れない
            entries, _ = split_pedigree(
                hv, vocab, max_entries=FIELD_MAX_ENTRIES["haha_no_fubo"])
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
            entries, unknowns = split_pedigree(
                value, vocab, max_entries=FIELD_MAX_ENTRIES.get(field))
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
# データセット・エクスポート（母ノ父母を母父/母母の2カラムに分ける派生層）
# ---------------------------------------------------------------------------

def export_dataset(out_path: Path, paths: list[Path] | None = None,
                   vocab: list[str] | None = None,
                   apply_errata: bool = True) -> dict:
    """全 manual を1つのデータセットCSVに書き出す（派生層。生データは不変）。

    - 母ノ父母(haha_no_fubo) を **haha_no_chichi / haha_no_haha** の2カラムに分ける
      （split_haha_no_fubo。「種類、名前」形で出力）。境界不定セルは分けずに
      haha_no_chichi に全文を残し haha_split_check=要確認 を立てる。
    - エラッタ登録セルは corrected（正しい値）を全項目に適用（§3.15）。
    - fields.yaml の exclude:true 欄（体高・特徴・出馬倶楽部・勝利度数）は落とす。
    - 先頭に page_id 列を足す。行順は ページ順→column_index。
    生データ（manual）は原本忠実のまま。ここは「今後のデータ化」用の派生出力。
    """
    from src.prompts import build_cell_layout  # 遅延 import（exclude 判定用）
    vocab = vocab or load_breed_vocab()
    if paths is None:
        paths = sorted(SAMPLES_DIR.glob("*_manual.csv"))
    errata = vcsv.load_errata() if apply_errata else None
    layout = build_cell_layout()
    excluded = {c["keys"][0] for c in layout if c.get("exclude")}

    # 出力列: manual の列から exclude と haha_no_fubo を除き、haha_no_fubo の
    # 位置に haha_no_chichi/haha_no_haha を差し込む。先頭に page_id。
    header_src = None
    out_rows = []
    n_amb = 0
    for path in paths:
        pid = _page_id_of(path)
        rows = vcsv.load_ocr_csv(path)
        if header_src is None and rows:
            header_src = list(rows[0].keys())
        for row in rows:
            o = {"page_id": pid}
            for col in (header_src or row.keys()):
                if col in excluded:
                    continue
                if col == "haha_no_fubo":
                    hv = _effective_value(row, pid, "haha_no_fubo", errata)
                    chichi, haha, amb = split_haha_no_fubo(hv, vocab)
                    if amb:
                        n_amb += 1
                        o["haha_no_chichi"] = hv
                        o["haha_no_haha"] = ""
                        o["haha_split_check"] = "要確認(境界)"
                    else:
                        o["haha_no_chichi"] = _entry_str(chichi)
                        o["haha_no_haha"] = _entry_str(haha)
                        # 種類トークンが語彙外で落ちたセルは印を付ける（安全網）
                        o["haha_split_check"] = (
                            "種類要確認" if haha_breed_dropped(hv, vocab) else "")
                    continue
                o[col] = _effective_value(row, pid, col, errata)
            out_rows.append(o)

    # 出力ヘッダを組み立て
    out_header = ["page_id"]
    for col in (header_src or []):
        if col in excluded:
            continue
        if col == "haha_no_fubo":
            out_header += ["haha_no_chichi", "haha_no_haha", "haha_split_check"]
        else:
            out_header.append(col)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out_header, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)
    return {"rows": len(out_rows), "pages": len(paths),
            "ambiguous": n_amb, "columns": out_header}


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
    p_export = sub.add_parser(
        "export", help="母ノ父母を母父/母母に分けたデータセットCSVを書き出す")
    p_export.add_argument("--out", type=Path, required=True)
    for p in (p_build, p_sugg, p_audit, p_export):
        p.add_argument("--samples-dir", type=Path, default=None,
                       help="正解データのディレクトリ（既定: samples/）")
    args = parser.parse_args()

    if args.command == "export":
        paths = (sorted(args.samples_dir.glob("*_manual.csv"))
                 if args.samples_dir else None)
        r = export_dataset(args.out, paths=paths)
        print(f"書き出しました: {args.out}  {r['rows']}行 / {r['pages']}ページ"
              f" / 母父母カラム分割（要確認 {r['ambiguous']}件）")
        return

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
