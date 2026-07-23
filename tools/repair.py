"""
repair.py

機能3（統合リペア提案、CLAUDE.md §3.10 Layer 2〜3 の合流点）。
フラグ（validation違反）の**原因を構造的な編集で解消する候補**を作り、
検証層に通して**フラグが実際に消えるものだけ**を「推奨」として提示する。

設計方針（ユーザー決定 2026-07-19）:
    - 目的はフラグ解消＝レビュー工数の削減。「NDLの読みそのまま」のような
      提案はしない（レビューUIの機能1＝Claude/NDL切替ボタンで一撃なので、
      重複表示は却って混乱を招く）。候補が正規化後にNDL値と同一なら除外する。
    - 既存の辞書候補ボタン（機能2＝name_dict の個別置換）と同じ結果になる
      候補も抑制する（二重表示を避ける）。
    - **自動修正は絶対にしない**（§3.4）。候補はワンタップで入力欄に入るだけで、
      採否は原本を見る人間が決める。ここが担保するのは「出す候補は必ず
      validation を通る（＝そのセルのフラグをすべて消す）」ことだけ。
    - 初版の生成器は「置換・補完」に限る（ユーザー指示）:
        1. 長音復元:   カナ文脈の 1 | 丨 - ― ─ 等 → ー
        2. 読点・トークン補完: 血統3欄で先頭の閉語彙トークンを共通接頭辞で
                       完成させ「、」を挿入（雑初花→雑、初花／
                       内アクロンウエール→内アア、クロンウエール）
        3. 體高値域補正: 五↔三の誤読・余分な読点を、値域内の「一、五五」型へ
      コーパス全体寄せ・NDL部分マージは次段（コーパス寄せはNDLとの突合を
      経てから、というユーザー方針。初版ではコーパス/NDLは候補生成でなく
      「裏付け・順位付け」にだけ使う）。
    - **flag_pattern系（體高値域・勝利度数の区切り不確実＝正当な値でも立つ
      予防的フラグ）も対象に含める**（ユーザー指示）。安全は「候補が
      check_field+check_global で理由ゼロになる（flag_pattern も含めて消える）」
      ことで担保する。勝利度数の区切りは候補が一意に定まらない（§4-4）ため
      初版の生成器は持たない。
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools import validate_csv as vcsv  # noqa: E402
from tools import name_dict as nd  # noqa: E402

# 長音「ー」に誤読されやすい記号（縦棒・ダッシュ・ラテン l/I・全角類）。
# 漢数字「一」は年齢・勝利度数・體高で正当に使われるためここには含めない
# （カナ文脈限定でも、血統名の「一」＝第一・二一…と衝突するため危険）。
_CHOON_LOOKALIKE = "1|丨-‐―─━ｰ｜│IlＩｌ１"

# 體高の字形近傍（誤読の相互置換）。正解データ実測では小数第1位は四・五・六
# のみで、OCR誤読の最頻は「五↔三」（CLAUDE.md taikou の flag_pattern コメント）。
# 過剰提案を避けるため確度の高い対応だけを持つ（増やすときは実データの根拠を書く）。
_TAIKOU_DIGITS = "〇一二三四五六七八九"
_TAIKOU_SUB = {"三": "五", "五": "三"}


# ---------------------------------------------------------------------------
# 生成器（候補文字列の集合を返す。受理・順位付けは propose_repairs が行う）
# ---------------------------------------------------------------------------

def _gen_choon(value: str) -> set[str]:
    """カナ（または既存の「ー」）の直後にある長音類似記号を「ー」に置換。

    末尾の欠落長音（「キングスタ1」→「キングスター」）と語中（「ロ|ヤル」）の
    両方を1passで拾う。非カナ文脈（漢数字・記号の羅列）は置換しない。
    """
    pat = re.compile(rf"(?<=[ァ-ヾー])[{re.escape(_CHOON_LOOKALIKE)}]")
    cand = pat.sub("ー", value)
    return {cand} if cand != value else set()


def _lcp_len(a: str, b: str) -> int:
    n = 0
    while n < len(a) and n < len(b) and a[n] == b[n]:
        n += 1
    return n


def _gen_token_touten(value: str, vocab: list[str]) -> set[str]:
    """血統3欄で、先頭の閉語彙トークンを共通接頭辞で完成させ「、」を挿入。

    値（fold正規化後）と各トークンの共通接頭辞を測り、
        候補 = トークン全体 + 「、」 + 値の残り
    を作る。共通接頭辞が2字以上（または短いトークンとの完全一致）を要求して
    誤爆を防ぐ。既に「トークン、…」と読点で始まる正当な値は接頭辞が読点を
    含まないので候補が元と変わらず、propose_repairs 側で落ちる。

    例: 「雑初花」→「雑、初花」（トークン「雑」完全一致・読点欠落）
        「内アクロンウエール」→「内アア、クロンウエール」
        （共通接頭辞「内ア」＋トークン残「ア」＋読点）
    """
    v = vcsv.normalize_for_match(value, _RULES)
    if not v or "、" in v.split("／", 1)[0]:
        # 先頭の物理行に既に読点があれば構造は満たされている（別の誤読は
        # 機能2の辞書候補が扱う）。ここは「読点なしでトークンが埋もれた」形に絞る
        return set()
    out: set[str] = set()
    for tok in vocab:
        lcp = _lcp_len(v, tok)
        if lcp < min(2, len(tok)):
            continue           # 接頭辞が短すぎる（1字トークンは完全一致で拾う）
        if lcp >= len(tok) and v[len(tok):len(tok) + 1] == "、":
            continue           # 既に「tok、…」= 正当
        rest = v[lcp:]
        if not rest:
            continue
        out.add(tok + "、" + rest)
    return out


def _snap_breed_prefix(prefix: str, vocab: list[str], rules: dict,
                       conf_pairs: set[tuple[str, str]] | None) -> str | None:
    """NDLの品種トークン（例「內祥」）を閉語彙の値に寄せる。

    旧字体fold（內→内）で語彙に一致すればそれを、しなければ**字形が近い
    （conf_pairs にある）1字置換**で語彙に届くトークンを返す（祥→洋 で 内洋）。
    確証が無ければ None（読み取ったまま）。conf_pairs が None のときは
    字形の裏付けが取れないので snap しない。
    """
    folded = vcsv._fold_variants(prefix, rules)
    if folded in vocab:
        return folded
    if conf_pairs is None:
        return None
    for tok in vocab:
        if len(tok) != len(folded):
            continue
        subs = [(a, b) for a, b in zip(folded, tok) if a != b]
        if len(subs) == 1 and subs[0] in conf_pairs:
            return tok
    return None


def _gen_ndl_breed_merge(value: str, ndl_value: str, vocab: list[str],
                         rules: dict,
                         conf_pairs: set[tuple[str, str]] | None) -> set[str]:
    """NDL部分マージ（ユーザー方針 2026-07-19）。血統3欄で、NDLの読みを土台に
    **品種トークンだけ**を閉語彙＋字形類似で復元する（名前部分はNDLのまま採る）。

    例: NDL「內祥、浦風／內祥、秋菊」→ 品種「內祥」を旧字体fold＋字形類似
        （祥→洋）で「内洋」に寄せ、「内洋、浦風／内洋、秋菊」を得る
        （Claudeが名前を [不明] としていても、NDLが読めていれば復元できる）。

    名前部分は原本忠実のため字体を変えない（品種は閉語彙なので新字体に寄せる）。
    """
    if not ndl_value:
        return set()
    out_segs, changed = [], False
    for seg in ndl_value.split("／"):
        if "、" in seg:
            prefix, rest = seg.split("、", 1)
            snapped = _snap_breed_prefix(prefix, vocab, rules, conf_pairs)
            if snapped and snapped != prefix:
                seg = snapped + "、" + rest
                changed = True
        out_segs.append(seg)
    return {"／".join(out_segs)} if changed else set()


def _gen_taikou(value: str) -> set[str]:
    """體高（一、五五 型）の五↔三誤読・余分な読点を値域内へ寄せる。

    値から漢数字だけを取り出し「一、」＋続く2桁を基本形にする
    （余分な読点「一、三五、三七」→「一、三五」を吸収）。小数第1位が
    四・五・六でなければ、字形近傍（三↔五）の置換候補も足す。
    """
    digits = [c for c in vcsv.normalize_for_match(value, _RULES)
              if c in _TAIKOU_DIGITS]
    if len(digits) < 3:
        return set()
    base = "一、" + "".join(digits[1:3])   # 整数部は常に「一」
    out = {base}
    tenths = base[2]
    if tenths in _TAIKOU_SUB:
        out.add(base[:2] + _TAIKOU_SUB[tenths] + base[3])
    return out


# ---------------------------------------------------------------------------
# 受理・順位付け・エントリポイント
# ---------------------------------------------------------------------------

# check_field/check_global に渡す rules を生成器からも参照したいので、
# propose_repairs 呼び出しのたびにモジュール変数へ束ねる（純粋性より
# 生成器のシグネチャの簡潔さを優先。並行呼び出しはしない前提）。
_RULES: dict = {}

_PEDIGREE = set(nd.PEDIGREE_FIELDS)


def _name_in_corpus(field: str, cand: str, names, vocab) -> bool:
    """候補の名前部分がコーパス辞書に完全一致するか（順位付けの裏付け用）。"""
    if names is None or field not in _PEDIGREE:
        return False
    entries, _ = nd.split_pedigree(
        cand, vocab, max_entries=nd.FIELD_MAX_ENTRIES.get(field))
    return any(name and name in names for _tok, name in entries)


def propose_repairs(
    field: str,
    value: str,
    rules: dict,
    *,
    reasons: list[str] | None = None,
    ndl_value: str = "",
    names=None,
    tokens=None,
    vocab: list[str] | None = None,
    conf_pairs: set[tuple[str, str]] | None = None,
    row: dict | None = None,
    exclude_values: frozenset = frozenset(),
    limit: int = 2,
) -> list[dict]:
    """
    1セルのフラグを解消するリペア候補を返す（無ければ空）。

    受理条件は「候補を check_field+check_global に通して理由がゼロ」
    （＝そのセルのフラグを flag_pattern 系も含めてすべて消す）。NDL値と
    正規化一致する候補（機能1で一撃）と exclude_values（機能2の辞書候補適用
    結果など）は除外する。順位は corpus裏付け > 元値との編集距離小。

    reasons を渡すと、フラグ理由の無いセルは早期に空を返す（機能3は
    フラグ解消が目的なので、フラグの無いセルには何も出さない）。
    """
    global _RULES
    _RULES = rules
    if reasons is not None and not reasons:
        return []

    vocab = vocab if vocab is not None else nd.load_breed_vocab(rules)

    cands: dict[str, str] = {}   # value -> kind（同値は先に付いた種別を残す）
    for kind, gen in (
        ("長音復元", _gen_choon(value)),
        ("読点補完", _gen_token_touten(value, vocab)
         if field in _PEDIGREE else set()),
        ("NDL品種マージ",
         _gen_ndl_breed_merge(value, ndl_value, vocab, rules, conf_pairs)
         if field in _PEDIGREE else set()),
        ("體高補正", _gen_taikou(value) if field == "taikou" else set()),
    ):
        for cand in gen:
            cands.setdefault(cand, kind)

    ndl_norm = vcsv.normalize_for_match(ndl_value, rules) if ndl_value else None

    results = []
    for cand, kind in cands.items():
        if cand == value or cand in exclude_values:
            continue
        after = (vcsv.check_global(cand, rules, field)
                 + vcsv.check_field(field, cand, rules, row=row))
        if after:
            continue          # フラグが残る候補は出さない
        if ndl_norm is not None and \
                vcsv.normalize_for_match(cand, rules) == ndl_norm:
            continue          # NDLそのまま＝機能1で。重複を出さない
        corpus = _name_in_corpus(field, cand, names, vocab)
        results.append({
            "value": cand,
            "kind": kind,
            "corpus": corpus,
            "distance": nd.levenshtein(nd.normalize(value), nd.normalize(cand)),
        })

    # corpus裏付けを最優先、次に元値に近い（大胆すぎない）順
    results.sort(key=lambda r: (not r["corpus"], r["distance"], r["value"]))
    return results[:limit]
