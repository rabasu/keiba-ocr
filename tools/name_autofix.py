"""
name_autofix.py

種牡馬名の **replay 自動修正**（CLAUDE.md §3.4「自動修正しない」の唯一の例外）。
「最近傍推測」ではなく、**人がレビューで確定した『同一の誤字文字列 → 同一の修正』**を
コーパス横断で台帳化し、それに完全一致するOCR読みだけを再適用（replay）する。
距離で推測しないので、似て非なる別馬・番号違いの別個体への過剰修正は原理的に起きない
（メモリ autofix-unlock 参照）。

構造:
    - **台帳 build_ledger**: output/{page}.csv（OCR）× errata適用 manual（正しい値）を
      種牡馬エントリ（父馬・母の父）で本体単位に突合し、
        本体誤読(ocr_body) → 確定修正(correct_body) : support(観測ページ数)
      の写像を作る。本体＝馬名から番号（第N・ノN・埋め込み漢数字）を正規化除去した核。
    - **本体コーパス build_body_corpus**: errata適用 manual の種牡馬本体の集合。
      「OCR本体が既知の正しい本体ならそもそも直さない」ゲート(a)に使う。
    - **replay ゲート3条件**: (a) OCR本体がコーパスに無い ∧ (b) 台帳に一致 ∧
      (c) 修正先が support≥閾値 で一意。

自動修正は §3.4 の例外なので、機能適用は必ず可逆・全ログ（別モジュールで基盤化）。
本モジュールは台帳・replay 判定・LOO バックテスト（安全な support 閾値の実測）を担う。

使い方:
    python -m tools.name_autofix backtest            # LOO で support 閾値を掃引
    python -m tools.name_autofix ledger              # 台帳の中身を確認
"""

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from datetime import date as _date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools import validate_csv as vcsv  # noqa: E402
from tools import name_dict as nd  # noqa: E402

ROOT = Path(__file__).parent.parent
SAMPLES_DIR = ROOT / "samples"
OUTPUT_DIR = ROOT / "output"

# 馬名に付く番号（別個体を表す。誤読ではない＝本体キーからは除去する）。
# 前置「第N」・後置/埋め込み「ノN」「N」。漢数字＋〇（ゼロ）を数字とみなす。
_NUM_CHARS = "一二三四五六七八九十〇零廿卅百千"
_NUM_RE = re.compile(r"第|ノ?[" + _NUM_CHARS + r"]+")


_LEAD_NUM_RE = re.compile(r"^第[" + _NUM_CHARS + r"]+")


def _split_lead_num(name: str) -> tuple[str, str]:
    """先頭の「第N」番号接辞と本体に分ける。返り値 (prefix, body)。

    本体キーは**前置「第N」だけ**を剥がす。後置ノN・末尾漢数字を剥がさない理由:
    末尾の「一」は長音「ー」の誤読であることが多く（ラシカツタ一＝ラシカツター）、
    番号として剥がすと本体から実文字が落ち、修正の再結合で壊れる（ラシカツター一）。
    後置ノN の個体番号（ギドラン四〇ノ七）は本体に残す＝取りこぼす（＝人手レビュー
    に残る＝安全側）ことを許容する。番号接辞（第N）だけは個体差なので本体キーから
    外し、修正時は接辞をそのまま再付与する。
    """
    m = _LEAD_NUM_RE.match(name)
    if m:
        return name[:m.end()], name[m.end():]
    return "", name


def _body(name: str) -> str:
    """馬名本体キー（前置「第N」を除いた核）。"""
    return _split_lead_num(name)[1]


def _full_num_normalize(name: str) -> str:
    """全番号を除去する本体キー（比較用・危険。末尾長音ーの誤読も剥がす）。"""
    return _NUM_RE.sub("", name)


def _reconstruct(o_name: str, new_body: str, body_fn) -> str:
    """OCR名の番号接辞を保ったまま本体を修正後本体で置き換えた完成名。

    prefix-only（_body）では接辞は先頭「第N」だけなので、それを付け直す。
    """
    if body_fn is _body:
        prefix, _ = _split_lead_num(o_name)
        return prefix + new_body
    # full-num-normalize は接辞の位置が復元できない（比較用途のみ）。
    return new_body


# 血統3欄すべて（父馬・母馬・母ノ父母）。母馬・母の母は繁殖牝馬。
PEDIGREE_FIELDS = ("chichi_uma", "haha_uma", "haha_no_fubo")


def _is_mare_entry(field: str, entry_index: int) -> bool:
    """そのエントリが繁殖牝馬か（母馬の全エントリ・母ノ父母の2番目＝母の母）。"""
    if field == "haha_uma":
        return True
    if field == "haha_no_fubo" and entry_index == 1:
        return True
    return False


def _target_names(field: str, value: str, vocab: list[str],
                  include_mares: bool = False) -> dict[int, str]:
    """血統欄の値から replay 対象エントリ {entry_index: 正規化名前} を返す。

    既定は種牡馬（父馬・母の父）のみ。include_mares=True で繁殖牝馬
    （母馬・母の母）も対象に含める（効果の実測用。母馬は名前だけでの推定が
    難しいので既定では除外＝§3.10・memory）。
    """
    if field not in PEDIGREE_FIELDS:
        return {}
    entries, _ = nd.split_pedigree(
        value, vocab, max_entries=nd.FIELD_MAX_ENTRIES.get(field))
    out: dict[int, str] = {}
    for idx, (_tok, name) in enumerate(entries):
        if not name or not name.strip(nd.WILDCARD):
            continue
        if nd._is_sire_entry(field, idx) or (
                include_mares and _is_mare_entry(field, idx)):
            out[idx] = name
    return out


# ---------------------------------------------------------------------------
# ページ読み込み（OCR = output/{pid}.csv、正しい値 = errata適用 manual）
# ---------------------------------------------------------------------------

def _load_pages(paths: list[Path] | None = None,
                errata: dict | None = None):
    """[(pid, ocr_by_col, manual_rows)] を返す。ocr_by_col は列番号→行dict。
    manual_rows は errata 適用済みの「正しい値」を各血統欄に持たせた行dict。"""
    if paths is None:
        paths = sorted(SAMPLES_DIR.glob("page*_manual.csv"))
    if errata is None:
        errata = vcsv.load_errata()
    pages = []
    for mpath in paths:
        pid = nd._page_id_of(mpath)
        ocr_path = OUTPUT_DIR / f"{pid}.csv"
        if not ocr_path.exists():
            continue
        ocr_by_col = {str(r.get("column_index", "")): r
                      for r in vcsv.load_ocr_csv(ocr_path)}
        man_rows = []
        for row in vcsv.load_ocr_csv(mpath):
            eff = dict(row)
            for field in PEDIGREE_FIELDS:
                eff[field] = nd._effective_value(row, pid, field, errata)
            man_rows.append(eff)
        pages.append((pid, ocr_by_col, man_rows))
    return pages


def _observations(pages, vocab, body_fn=_body, include_mares=False):
    """各対象エントリの (pid, o_name, m_name) 観測を列挙する。
    o_name=OCR読み（正規化）、m_name=正しい値（errata適用manual・正規化）。"""
    for pid, ocr_by_col, man_rows in pages:
        for mrow in man_rows:
            col = str(mrow.get("column_index", ""))
            orow = ocr_by_col.get(col)
            if not orow:
                continue
            for field in PEDIGREE_FIELDS:
                o_sires = _target_names(field, orow.get(field, ""), vocab,
                                        include_mares)
                m_sires = _target_names(field, mrow.get(field, ""), vocab,
                                        include_mares)
                for idx, m_name in m_sires.items():
                    o_name = o_sires.get(idx)
                    if o_name is None:
                        continue
                    yield pid, o_name, m_name


# ---------------------------------------------------------------------------
# 台帳・コーパス
# ---------------------------------------------------------------------------

def build_ledger(pages, vocab, body_fn=_body, include_mares=False,
                 skip_wildcard=True):
    """本体誤読 → {確定修正: support(観測ページ数)} の台帳。

    OCR本体 ≠ 正しい本体（番号を除いた核が違う）＝誤読の観測だけを積む。
    番号だけの違い（別個体）は本体が一致するので台帳に入らない。
    support は「その ocr_body→correct_body を観測した相異なるページ数」。

    skip_wildcard=True（既定）: 本体に〓（[不明]＝判読不能）を含む観測は積まない。
    [不明] の穴埋めは「確定した誤読の再適用」ではなく復元＝別扱い（NDL一致ゲート付きの
    別パス。ユーザー方針 2026-07-25）。実測で唯一の support≥2 過剰修正がこの穴埋め案件
    だった（不〓→不詳 が真値=平龍 を塗り潰す）ので確定 replay からは外す。
    """
    raw: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    for pid, o_name, m_name in _observations(pages, vocab, body_fn,
                                             include_mares):
        ob, mb = body_fn(o_name), body_fn(m_name)
        if not ob or not mb or ob == mb:
            continue
        if skip_wildcard and (nd.WILDCARD in ob or nd.WILDCARD in mb):
            continue
        raw[ob][mb].add(pid)
    ledger: dict[str, Counter] = {}
    for ob, corr in raw.items():
        ledger[ob] = Counter({mb: len(pids) for mb, pids in corr.items()})
    return ledger


def build_body_corpus(pages, vocab, body_fn=_body, include_mares=False) -> set:
    """errata適用 manual の対象馬名本体の集合（既知の正しい本体）。"""
    corpus: set = set()
    for _pid, _ocr, man_rows in pages:
        for mrow in man_rows:
            for field in PEDIGREE_FIELDS:
                for _idx, name in _target_names(
                        field, mrow.get(field, ""), vocab,
                        include_mares).items():
                    b = body_fn(name)
                    if b:
                        corpus.add(b)
    return corpus


def replay_lookup(o_name: str, ledger: dict, corpus_bodies: set,
                  support_min: int, body_fn=_body) -> str | None:
    """OCR本体名に replay を当てるべきか判定し、当てるなら修正後の本体を返す。

    ゲート: (a) OCR本体がコーパスに無い ∧ (b) 台帳に一致 ∧
            (c) support≥support_min の修正先が一意。
    本体に〓（[不明]）を含むセルは確定 replay の対象外（穴埋めは別パス。build_ledger 参照）。
    """
    ob = body_fn(o_name)
    if not ob or nd.WILDCARD in ob or ob in corpus_bodies:
        return None
    corr = ledger.get(ob)
    if not corr:
        return None
    cands = [mb for mb, sup in corr.items() if sup >= support_min]
    if len(cands) != 1:
        return None
    return cands[0]


# ---------------------------------------------------------------------------
# production replay（セル値への適用。§3.4 の唯一の例外＝可逆・全ログ前提）
# ---------------------------------------------------------------------------

# 安全な運用点（LOO 実測で本体過剰修正ゼロの部分集合。memory autofix-unlock）。
# 二層運用（ユーザー方針 2026-07-25）: support が高いほど信頼できるので、
#   support≥SILENT_MIN → **暗黙修正**（レビューに出さず値だけ直す・ログは残す）
#   REVIEW_MIN≤support<SILENT_MIN → **レビュー表示**（直した上でバッジ＋撤回で要確認）
#   support<REVIEW_MIN → 適用しない
# どちらの tier も LOO 実測で本体過剰修正ゼロ（≥3=1.5件/頁・==2=0.9件/頁）。
DEFAULT_SUPPORT_MIN = 2       # = REVIEW_MIN（適用する下限）
DEFAULT_SILENT_MIN = 3        # これ以上は暗黙修正（目視省略）
# replay スコープ: 繁殖牝馬（母馬・母の母）も含める。確定誤読（[不明]なし）なら
# 牝馬込みでも support≥2 で本体過剰修正ゼロ（実測 2026-07-25）。今は手数増は乏しいが、
# コーパスが育てば牝馬の誤読再発にコード変更なしで発火する（ユーザー方針）。
DEFAULT_INCLUDE_MARES = True


def correction_tier(support: int, silent_min: int = DEFAULT_SILENT_MIN,
                    review_min: int = DEFAULT_SUPPORT_MIN) -> str:
    """support から tier を返す（"silent"=暗黙修正／"review"=要確認／"none"=非適用）。"""
    if support >= silent_min:
        return "silent"
    if support >= review_min:
        return "review"
    return "none"


def load_ledger_corpus(paths: list[Path] | None = None,
                       errata: dict | None = None,
                       include_mares: bool = DEFAULT_INCLUDE_MARES,
                       vocab: list[str] | None = None):
    """全 manual ページ（errata適用）から台帳とコーパスを構築して返す。
    未レビューページの OCR に replay を当てるための本番用（LOO ではない）。"""
    vocab = vocab or nd.load_breed_vocab()
    pages = _load_pages(paths, errata)
    return (build_ledger(pages, vocab, include_mares=include_mares),
            build_body_corpus(pages, vocab, include_mares=include_mares), vocab)


def _restore_breaks(new_name: str, entry_raws: list, idx: int) -> str:
    """修正後の名前に、元エントリ（entry_raws[idx]）の折り返し「／」を復元する
    （manual の慣習＝折り返しを保持。辞書候補適用と同じ reinsert_breaks）。"""
    raw_grp = entry_raws[idx] if idx < len(entry_raws) else []
    if not raw_grp:
        return new_name
    raw_entry = "／".join(raw_grp)
    first = raw_grp[0]
    prefix = (first.split("、", 1)[0] + "、") if "、" in first else ""
    raw_name = (raw_entry[len(prefix):]
                if raw_entry.startswith(prefix) else raw_entry)
    return nd.reinsert_breaks(raw_name, new_name)


def correct_cell(raw_value: str, field: str, vocab: list[str],
                 ledger: dict, corpus_bodies: set,
                 support_min: int = DEFAULT_SUPPORT_MIN,
                 include_mares: bool = DEFAULT_INCLUDE_MARES,
                 ndl_text: str = "") -> tuple[str, list]:
    """血統欄セル値に replay 自動修正を当てる。返り値 (new_value, corrections)。

    corrections = [{entry_index, from, to, body_from, body_to, support, tier}, ...]。
    対象エントリ（種牡馬＝父馬・母の父、include_mares なら繁殖牝馬＝母馬・母の母も）を、
    本体キー一致・support閾値・修正先一意の3ゲート（replay_lookup。[不明]含みは除外）に
    通し、**name_audit.apply_name_correction** で外科的に1エントリだけ置換する（種類
    トークン・折り返し「／」・他エントリは保つ）。

    **support==1 の NDL一致ゲート**（ndl_text を渡したとき）: support≥2 に届かない
    （＝1ページでしか観測していない）本体でも、**NDL の独立読みが修正後名に一致**すれば
    要確認tier(review)で適用する（2ソース一致＝§3.16）。LOO実測で追加24件・過剰ゼロ
    （番号違い別個体のギドラン過剰2件は NDL が弾く）。単独では要確認表示なので、積み
    重なって support≥3 に達するまで暗黙化しない＝低リスク（ユーザー方針 2026-07-25）。

    自動修正は §3.4 の例外。呼び出し側は必ずログに from/to/support を記録し可逆にすること。
    """
    from tools import name_audit  # 遅延 import（循環回避）
    if not raw_value or field not in PEDIGREE_FIELDS:
        return raw_value, []
    entries, _unk, entry_raws = nd.split_pedigree(
        raw_value, vocab, max_entries=nd.FIELD_MAX_ENTRIES.get(field),
        return_raw=True)
    ndl_names: dict[int, str] = {}
    if ndl_text:
        nde, _u = nd.split_pedigree(
            ndl_text, vocab, max_entries=nd.FIELD_MAX_ENTRIES.get(field))
        ndl_names = {i: n for i, (_t, n) in enumerate(nde)}
    corrections: list[dict] = []
    value = raw_value
    for idx, (_tok, o_name) in enumerate(entries):
        is_target = nd._is_sire_entry(field, idx) or (
            include_mares and _is_mare_entry(field, idx))
        if not is_target:
            continue
        if not o_name or not o_name.strip(nd.WILDCARD):
            continue
        ndl_gated = False
        new_body = replay_lookup(o_name, ledger, corpus_bodies, support_min)
        if new_body is None and ndl_text:
            # support==1 の候補を NDL一致で救済する
            cand = replay_lookup(o_name, ledger, corpus_bodies, 1)
            if cand is not None:
                nm = _restore_breaks(_reconstruct(o_name, cand, _body),
                                     entry_raws, idx)
                ndl_name = ndl_names.get(idx, "")
                if ndl_name and nd.normalize(ndl_name) == nd.normalize(nm):
                    new_body, ndl_gated = cand, True
        if new_body is None:
            continue
        new_name = _restore_breaks(_reconstruct(o_name, new_body, _body),
                                   entry_raws, idx)
        if nd.normalize(new_name) == nd.normalize(o_name):
            continue
        new_value, ok, _reason = name_audit.apply_name_correction(
            value, field, vocab, idx, new_name)
        if not ok or new_value is None:
            continue  # 再構成不一致など安全に置換できないセルは触らない
        sup = ledger[_body(o_name)][new_body]
        corrections.append({
            "entry_index": idx, "from": o_name, "to": new_name,
            "body_from": _body(o_name), "body_to": new_body, "support": sup,
            # support≥2 は台帳のみ（silent/review）。support==1 は NDL一致で救済
            # ＝要確認tier（単独では暗黙化しない）。
            "tier": "review" if ndl_gated else correction_tier(sup),
            "ndl_gated": ndl_gated,
        })
        value = new_value

    # 改行欠損の相方修復（母ノ父母のみ。ユーザー指摘 2026-07-27）。
    # 「改行で母の父の末尾が欠け、その欠損部分が母の母の頭/末尾に紛れ込む」型
    # （§3.5 の合流問題の一種。例: OCR「ポートランド／濠洋、ベーセントマリヤ」で
    #  母の父を replay で「ポートランドベー」に復元したら、母の母の頭に残った
    #  「ベー」を除いて「セントマリヤ」にする）。条件を絞って誤爆を防ぐ:
    #   (1) 母ノ父母セル (2) replay 修正が **append 型**（body_to=body_from+欠損
    #       または 欠損+body_from） (3) 欠損部分が2字以上（1字＝長音ー等は母の母の
    #       末尾に正当に現れうるので除外） (4) **自動修正していない**別エントリの
    #       頭 xor 末尾が欠損部分に一致（頭・末尾の両方一致は曖昧＝触らない）。
    # 除去分も要確認(review)tier の修正として記録（バッジ表示・撤回可能）。
    if field == "haha_no_fubo":
        corrected_idxs = {c["entry_index"] for c in corrections}
        for c in list(corrections):
            bf, bt = c["body_from"], c["body_to"]
            if bt.startswith(bf) and len(bt) > len(bf):
                frag = bt[len(bf):]
            elif bt.endswith(bf) and len(bt) > len(bf):
                frag = bt[:len(bt) - len(bf)]
            else:
                continue
            if len(frag) < 2:
                continue
            cur_entries, _u3 = nd.split_pedigree(
                value, vocab, max_entries=nd.FIELD_MAX_ENTRIES.get(field))
            for oidx, (_ot, oname) in enumerate(cur_entries):
                if oidx in corrected_idxs or not oname:
                    continue
                at_head = oname.startswith(frag) and len(oname) > len(frag)
                at_tail = oname.endswith(frag) and len(oname) > len(frag)
                if at_head == at_tail:          # 両方一致(曖昧) or 不一致
                    continue
                new_o = (oname[len(frag):] if at_head
                         else oname[:len(oname) - len(frag)])
                new_value, ok, _r = name_audit.apply_name_correction(
                    value, field, vocab, oidx, new_o)
                if not ok or new_value is None:
                    continue
                corrections.append({
                    "entry_index": oidx, "from": oname, "to": new_o,
                    "body_from": oname, "body_to": new_o, "support": 0,
                    "tier": "review", "ndl_gated": False, "leak_repair": True,
                })
                corrected_idxs.add(oidx)
                value = new_value
    return value, corrections


# ---------------------------------------------------------------------------
# NDL一致ゲート付き [不明] 穴埋め（確定 replay とは別パス。§3.16 の第二の読み活用）
# ---------------------------------------------------------------------------
#
# 血統名の [不明]（判読不能・〓）を、**NDL の独立読みで置換**する。ただし
# 「NDL が幻の名前を入れる」危険を避けるため多重ゲート:
#   (a) NDL の当該エントリ読みに〓が無い（NDL は読めている）
#   (b) OCR の読めた字（非〓）が NDL 読みの**部分列**（＝同じ名前を読んでいる）
#   (c) OCR の読めた字数 ≥ NDL_FILL_MIN_READABLE（1字アンカーの偶然一致を防ぐ）
#   (d) NDL 読みが**コーパス既知名**（頻度 ≥ NDL_FILL_MIN_CORPUS_FREQ）
# LOO 実測（34頁）で 6件発火・6件正・**過剰修正ゼロ**（両ゲートとも寄与＝外すと
# 過剰7〜29件）。収量は小さい（約0.18件/頁）が [不明] の安全な自動復元。
NDL_FILL_MIN_READABLE = 2
NDL_FILL_MIN_CORPUS_FREQ = 1


def build_corpus_freq(paths: list[Path] | None = None,
                      errata: dict | None = None,
                      include_mares: bool = DEFAULT_INCLUDE_MARES,
                      vocab: list[str] | None = None) -> Counter:
    """errata適用 manual の対象馬名（[不明]なし）の正規化名 → 出現頻度。
    NDL穴埋めの「コーパス既知名」ゲートに使う（既知＝幻名でないの担保）。"""
    vocab = vocab or nd.load_breed_vocab()
    pages = _load_pages(paths, errata)
    freq: Counter = Counter()
    for _pid, _ocr, man_rows in pages:
        for mrow in man_rows:
            for field in PEDIGREE_FIELDS:
                for _i, name in _target_names(
                        field, mrow.get(field, ""), vocab, include_mares).items():
                    if name and nd.WILDCARD not in name:
                        freq[nd.normalize(name)] += 1
    return freq


def _is_subsequence(a: str, b: str) -> bool:
    """a の全文字が b に順序を保って現れるか（OCR読み字が NDL 読みの部分列か）。"""
    it = iter(b)
    return all(ch in it for ch in a)


def ndl_fill_cell(raw_value: str, field: str, vocab: list[str],
                  ndl_text: str, corpus_freq: Counter,
                  include_mares: bool = DEFAULT_INCLUDE_MARES,
                  min_readable: int = NDL_FILL_MIN_READABLE,
                  min_corpus_freq: int = NDL_FILL_MIN_CORPUS_FREQ
                  ) -> tuple[str, list]:
    """血統欄セルの [不明] を含む対象エントリを NDL の読みで穴埋めする。
    返り値 (new_value, fills)。fills=[{entry_index, from, to, ndl, corpus_freq, tier}]。

    ndl_text は当該セルの NDL 読み（normalize_ndl 済み）。上記4ゲートを通った
    ときだけ NDL 読みで置換する（name_audit.apply_name_correction で外科的に・
    折り返し／は元エントリから復元）。self は §3.4 の例外＝可逆・全ログ前提。
    """
    from tools import name_audit
    if not raw_value or field not in PEDIGREE_FIELDS or not ndl_text:
        return raw_value, []
    entries, _u, entry_raws = nd.split_pedigree(
        raw_value, vocab, max_entries=nd.FIELD_MAX_ENTRIES.get(field),
        return_raw=True)
    nde, _u2 = nd.split_pedigree(
        ndl_text, vocab, max_entries=nd.FIELD_MAX_ENTRIES.get(field))
    ndl_names = {i: n for i, (_t, n) in enumerate(nde)}
    fills: list[dict] = []
    value = raw_value
    for idx, (_tok, o_name) in enumerate(entries):
        is_target = nd._is_sire_entry(field, idx) or (
            include_mares and _is_mare_entry(field, idx))
        if not is_target or nd.WILDCARD not in o_name:
            continue
        ndl_name = ndl_names.get(idx, "")
        if not ndl_name or nd.WILDCARD in ndl_name:
            continue                                       # (a) NDL も読めていない
        readable = o_name.replace(nd.WILDCARD, "")
        if len(readable) < min_readable:                   # (c) アンカー字数
            continue
        if not _is_subsequence(readable, ndl_name):        # (b) 同じ名前か
            continue
        cf = corpus_freq.get(nd.normalize(ndl_name), 0)
        if cf < min_corpus_freq:                           # (d) コーパス既知名
            continue
        new_name = _restore_breaks(ndl_name, entry_raws, idx)
        new_value, ok, _r = name_audit.apply_name_correction(
            value, field, vocab, idx, new_name)
        if not ok or new_value is None:
            continue
        fills.append({
            "entry_index": idx, "from": o_name, "to": new_name,
            "ndl": ndl_name, "corpus_freq": cf, "tier": "ndlfill",
        })
        value = new_value
    return value, fills


# ---------------------------------------------------------------------------
# LOO バックテスト
# ---------------------------------------------------------------------------

def backtest(paths: list[Path] | None = None, body_fn=_body,
             support_levels=(1, 2, 3), include_mares=False):
    """Leave-one-page-out。各ページを保留し他ページで台帳・コーパスを作って
    replay を当て、保留ページの manual で正誤を測る。"""
    vocab = nd.load_breed_vocab()
    errata = vcsv.load_errata()
    pages = _load_pages(paths, errata)
    npages = len(pages)

    # 母数: 対象エントリの総照合数と、うち誤り数
    total = errors = 0
    for _pid, o_name, m_name in _observations(pages, vocab, body_fn,
                                              include_mares):
        total += 1
        if nd.normalize(o_name) != nd.normalize(m_name):
            errors += 1

    results = {}
    for smin in support_levels:
        fired = full_ok = body_ok = body_over = affix_only = 0
        body_over_ex = []
        affix_ex = []
        for held in range(npages):
            train = [p for i, p in enumerate(pages) if i != held]
            ledger = build_ledger(train, vocab, body_fn, include_mares)
            corpus = build_body_corpus(train, vocab, body_fn, include_mares)
            hpid = pages[held][0]
            for pid, o_name, m_name in _observations(
                    [pages[held]], vocab, body_fn, include_mares):
                new_body = replay_lookup(o_name, ledger, corpus, smin, body_fn)
                if new_body is None:
                    continue
                fired += 1
                new_full = _reconstruct(o_name, new_body, body_fn)
                body_correct = new_body == body_fn(m_name)
                full_correct = nd.normalize(new_full) == nd.normalize(m_name)
                if not body_correct:
                    # 本体を誤った修正にした＝真の過剰修正（安全性の核心）
                    body_over += 1
                    body_over_ex.append((hpid, o_name, new_full, m_name))
                elif full_correct:
                    body_ok += 1
                    full_ok += 1
                else:
                    # 本体は正しく直ったが番号接辞が manual と食い違う（replay対象外）
                    body_ok += 1
                    affix_only += 1
                    affix_ex.append((hpid, o_name, new_full, m_name))
        results[smin] = {
            "fired": fired, "full_ok": full_ok, "body_ok": body_ok,
            "body_over": body_over, "affix_only": affix_only,
            "recall": full_ok / errors if errors else 0.0,
            "per_page": fired / npages if npages else 0.0,
            "body_over_ex": body_over_ex, "affix_ex": affix_ex,
        }
    return {
        "npages": npages, "total": total, "errors": errors,
        "by_support": results,
    }


# ---------------------------------------------------------------------------
# 可逆・全ログ台帳（§3.4 の例外＝自動修正を可逆に。errata と同型のオーバーレイ）
# ---------------------------------------------------------------------------
#
# output/{page}.csv（初回OCR値の記録）は絶対に上書きしない（§3.18 追補）。
# 自動修正は **オーバーレイ台帳** として持ち、`effective_value` が生OCR値の上に
# 重ねる（errata の `_effective_value` と同じ流儀）。全修正を1行=1エントリで記録し、
# `status=reverted` にするか行を消せば撤回できる（可逆・全ログ）。

LOG_CSV = OUTPUT_DIR / "name_autofix_log.csv"
_LOG_FIELDS = ["page_id", "column_index", "field", "entry_index",
               "from", "to", "body_from", "body_to", "support",
               "date", "status"]


def load_log(path: Path | None = None) -> list[dict]:
    """自動修正ログを行のリストで返す（ファイルが無ければ空）。"""
    path = path or LOG_CSV
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig") as f:
        return [dict(r) for r in csv.DictReader(f)]


def _log_index(log: list[dict]) -> dict:
    """(page_id, column_index, field, entry_index) → 有効な(status!=reverted)修正。"""
    idx = {}
    for r in log:
        if (r.get("status") or "applied") == "reverted":
            continue
        key = (r.get("page_id", ""), str(r.get("column_index", "")),
               r.get("field", ""), str(r.get("entry_index", "")))
        idx[key] = r
    return idx


def write_log(log: list[dict], path: Path | None = None) -> None:
    path = path or LOG_CSV
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_LOG_FIELDS)
        w.writeheader()
        for r in log:
            w.writerow({k: r.get(k, "") for k in _LOG_FIELDS})


def effective_value(raw_value: str, page_id: str, column_index,
                    field: str, vocab: list[str],
                    log_index: dict) -> tuple[str, list]:
    """生OCRセル値に、ログに登録済みの有効な自動修正を重ねた値を返す。

    返り値 (value, applied)。applied は当てたログ行（レビューUIでバッジ表示・撤回に使う）。
    ログは entry_index 単位なので、name_audit.apply_name_correction で該当エントリだけを
    置換する（生セグメント再構成==元値でなければ安全に置換不能＝スキップ）。
    """
    from tools import name_audit
    if not raw_value or field not in PEDIGREE_FIELDS:
        return raw_value, []
    col = str(column_index)
    value = raw_value
    applied = []
    entries, _u = nd.split_pedigree(
        raw_value, vocab, max_entries=nd.FIELD_MAX_ENTRIES.get(field))
    for idx in range(len(entries)):
        r = log_index.get((page_id, col, field, str(idx)))
        if not r:
            continue
        # ログは「from（当時のOCR本体名）」が今のOCR値と食い違えば当てない
        # （再OCRで値が変わったら古い修正を貼らない＝安全）。
        cur_name = entries[idx][1]
        if nd.normalize(cur_name) != nd.normalize(r.get("from", "")):
            continue
        new_value, ok, _reason = name_audit.apply_name_correction(
            value, field, vocab, idx, r.get("to", ""))
        if ok and new_value is not None:
            value = new_value
            applied.append(r)
    return value, applied


def propose_page(page_id: str, vocab: list[str], ledger: dict,
                 corpus_bodies: set, support_min: int = DEFAULT_SUPPORT_MIN,
                 ocr_path: Path | None = None) -> list[dict]:
    """1ページの OCR CSV に replay を当て、修正候補をログ行のリストで返す
    （ファイルには書かない。呼び出し側が確認して merge_log する）。"""
    ocr_path = ocr_path or (OUTPUT_DIR / f"{page_id}.csv")
    today = _date.today().isoformat()
    rows: list[dict] = []
    for orow in vcsv.load_ocr_csv(ocr_path):
        col = str(orow.get("column_index", ""))
        for field in PEDIGREE_FIELDS:
            _new, corrections = correct_cell(
                orow.get(field, ""), field, vocab, ledger, corpus_bodies,
                support_min)
            for c in corrections:
                rows.append({
                    "page_id": page_id, "column_index": col, "field": field,
                    "entry_index": c["entry_index"], "from": c["from"],
                    "to": c["to"], "body_from": c["body_from"],
                    "body_to": c["body_to"], "support": c["support"],
                    "date": today, "status": "applied",
                })
    return rows


def merge_log(new_rows: list[dict], path: Path | None = None) -> list[dict]:
    """新しい修正行を既存ログに upsert（同一 key は最新で置換）して書き戻す。"""
    path = path or LOG_CSV
    log = load_log(path)
    by_key = {(r["page_id"], str(r["column_index"]), r["field"],
               str(r["entry_index"])): r for r in log}
    for r in new_rows:
        by_key[(r["page_id"], str(r["column_index"]), r["field"],
                str(r["entry_index"]))] = r
    merged = list(by_key.values())
    write_log(merged, path)
    return merged


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cmd_backtest(args):
    for label, fn in (("prefix-only(本番)", _body),
                      ("full-num-normalize(比較・危険)", _full_num_normalize)):
        r = backtest(body_fn=fn)
        print(f"\n=== body-key: {label} ===")
        print(f"{r['npages']}ページ・照合{r['total']}・誤り{r['errors']}")
        print(f"{'support':>8} | {'発火':>4} | {'完全正(recall)':>14} | "
              f"{'本体正':>6} | {'本体過剰':>8} | {'番号差のみ':>10} | {'件/頁':>6}")
        for smin, d in r["by_support"].items():
            print(f"{'≥' + str(smin):>8} | {d['fired']:>4} | "
                  f"{d['full_ok']:>4}({d['recall'] * 100:4.1f}%)   | "
                  f"{d['body_ok']:>6} | {d['body_over']:>8} | "
                  f"{d['affix_only']:>10} | {d['per_page']:>6.1f}")
        for smin, d in r["by_support"].items():
            if d["body_over_ex"]:
                print(f"  -- support≥{smin} 本体過剰修正（危険）:")
                for hpid, o, nf, m in d["body_over_ex"]:
                    print(f"     {hpid}: {o} →(直){nf}  正={m}")
            if smin == 2 and d["affix_ex"]:
                print(f"  -- support≥{smin} 番号差のみ（本体は正）:")
                for hpid, o, nf, m in d["affix_ex"]:
                    print(f"     {hpid}: {o} →(直){nf}  正={m}")


def _cmd_ledger(args):
    vocab = nd.load_breed_vocab()
    pages = _load_pages()
    ledger = build_ledger(pages, vocab)
    rows = []
    for ob, corr in ledger.items():
        for mb, sup in corr.most_common():
            rows.append((sup, ob, mb))
    rows.sort(key=lambda t: (-t[0], t[1]))
    print(f"台帳エントリ {len(rows)} 件（本体誤読→修正: support）")
    for sup, ob, mb in rows:
        print(f"  {sup:>2}  {ob} → {mb}")


def _cmd_ledger_show(args):
    return _cmd_ledger(args)


def _cmd_propose(args):
    """1ページ以上の OCR CSV に replay を当て、修正候補を表示（--apply でログに記録）。"""
    ledger, corpus, vocab = load_ledger_corpus()
    smin = args.support
    page_ids = args.pages or [nd._page_id_of(p)
                              for p in sorted(SAMPLES_DIR.glob("page*_manual.csv"))]
    all_rows: list[dict] = []
    for pid in page_ids:
        ocr_path = OUTPUT_DIR / f"{pid}.csv"
        if not ocr_path.exists():
            print(f"  (skip {pid}: {ocr_path.name} なし)")
            continue
        rows = propose_page(pid, vocab, ledger, corpus, smin, ocr_path)
        for r in rows:
            print(f"  {r['page_id']} col{r['column_index']} {r['field']}"
                  f"[{r['entry_index']}]: {r['from']} → {r['to']}"
                  f"  (support {r['support']})")
        all_rows.extend(rows)
    print(f"\n合計 {len(all_rows)} 件の修正候補（support≥{smin}）")
    if args.apply:
        merge_log(all_rows)
        print(f"→ {LOG_CSV} に記録した（撤回: revert）")
    else:
        print("（--apply でログに記録・オーバーレイ適用。未指定なら表示のみ）")


def _cmd_revert(args):
    """ログの該当行を status=reverted にして自動修正を撤回する。"""
    log = load_log()
    n = 0
    for r in log:
        if args.page and r.get("page_id") != args.page:
            continue
        if args.field and r.get("field") != args.field:
            continue
        if args.column and str(r.get("column_index")) != str(args.column):
            continue
        if (r.get("status") or "applied") != "reverted":
            r["status"] = "reverted"
            n += 1
    write_log(log)
    print(f"{n} 件を撤回した（status=reverted）")


def _cmd_log(args):
    log = load_log()
    active = [r for r in log if (r.get("status") or "applied") != "reverted"]
    print(f"自動修正ログ {len(log)} 行（有効 {len(active)}）")
    for r in log:
        st = "" if (r.get("status") or "applied") != "reverted" else " [撤回]"
        print(f"  {r['page_id']} col{r['column_index']} {r['field']}"
              f"[{r['entry_index']}]: {r['from']} → {r['to']}"
              f"  (support {r['support']}){st}")


def main():
    ap = argparse.ArgumentParser(description="種牡馬名 replay 自動修正")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("backtest", help="LOO で support 閾値を掃引")
    sub.add_parser("ledger", help="台帳の中身を表示")
    pp = sub.add_parser("propose", help="OCR CSV に replay を当て候補を表示/記録")
    pp.add_argument("pages", nargs="*", help="page_id（省略で全 manual ページ）")
    pp.add_argument("--support", type=int, default=DEFAULT_SUPPORT_MIN)
    pp.add_argument("--apply", action="store_true", help="ログに記録して適用")
    rv = sub.add_parser("revert", help="自動修正を撤回（status=reverted）")
    rv.add_argument("--page")
    rv.add_argument("--field")
    rv.add_argument("--column")
    sub.add_parser("log", help="自動修正ログを表示")
    args = ap.parse_args()
    {"backtest": _cmd_backtest, "ledger": _cmd_ledger, "propose": _cmd_propose,
     "revert": _cmd_revert, "log": _cmd_log}[args.cmd](args)


if __name__ == "__main__":
    main()
