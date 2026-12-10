"""
巻をまたいだ規則（docs/pilot_3vol_design.md §13）。

1. 他の巻との食い違いで印を残す差の種類（flag_kind）
   この行の読み手A・Bが一致し、同じ馬の他の巻の一致した読みと食い違うとき、印を残すのは
   差が「濁点・半濁点」「長音（ー／一）」「ヱ・ヰ」だけのときに限る。この3種は版面で潰れ
   やすく、読み手2人がそろって同じ側に読み違えることがある（実測: 3巻で A=B なのに
   誤りだった8件はすべてこの3種）。それ以外の差（別の字・注記の有無など）は、巻ごとに
   原本の印刷が違う場合がほとんどで、A=B の読みをそのまま採る。

2. 読み手の癖で読みを選ぶ（prefer_b_marks）
   A・B の差が「A に印が無く B にだけ濁点がある」「A がエ・B がヱ」「A がイかキ・B がヰ」だけなら
   B を採る（同じ画像の2つの読みのどちらかを選ぶだけ。CLAUDE.md §3.4）。実測（3巻の正解データ）:
   A は濁点を落とし（ヅ→ツ 22・ヂ→チ 12 など）、ヱをすべてエにする（22/22。現代の仮名遣いへの
   直しとみられる）。B は無い濁点・ヱ・ヰを付けたことが無い。この形の食い違いでは B が 57/57 正しかった。
   逆向き（A にだけ濁点がある・半濁点と濁点の取り違え）はどちらとも言えないので選ばない。

3. [不明] を他の巻で補完する（fill_unknown）
   採った値に「[不明]」があり、同じ馬の他の巻の値でその箇所だけが埋まるときに限り補う。
   条件（ユーザーと合意 2026-12-07）:
   - 補う元は、人が確かめた値（正解データ。エラッタの正しい値があればそれ）か、その巻の
     読み手A・Bが一致した値。元が複数あるときは、補った結果がすべて一致すること。
   - [不明] の外に字があること（まるごと [不明] のセルは補わない）。
   - 照合で無視するのは旧字体と「／」の位置だけ。[不明] の外の字が1字でも違えば補わない
     （[不明] のついでに長音・種類などの違いを持ち込まないため）。
   補った値は版面で確かめた値ではないので、評価では推定（エラッタの kind=推定）と同じ扱い。
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

UNKNOWN = "[不明]"
_ANCHOR_DROP = set("／、 　")


@lru_cache(maxsize=None)
def _fold_map() -> dict[str, str]:
    from tools import validate_csv as vcsv
    m = (vcsv.load_rules().get("normalize") or {}).get("fold_variants") or {}
    return {k: v for k, v in m.items() if len(k) == 1 and len(v) == 1}


def _fold(s: str) -> str:
    m = _fold_map()
    return "".join(m.get(c, c) for c in s)


def _plain(s: str) -> str:
    """「／」と空白を除き NFC にする（旧字体は畳まない）。"""
    return "".join(c for c in unicodedata.normalize("NFC", s) if c not in "／/ 　\t")


def _strip_daku(s: str) -> str:
    return unicodedata.normalize(
        "NFC", "".join(c for c in unicodedata.normalize("NFD", s) if c not in "゙゚"))


def _loose(s: str) -> str:
    s = _strip_daku(s).replace("ヱ", "エ").replace("ヰ", "イ")
    return re.sub("[ー一]", "", s)


def flag_kind(a: str, b: str) -> bool:
    """比較用の値 a・b の差が、濁点・半濁点／長音（ー・一）／ヱ・ヰ の組み合わせだけなら True。"""
    return a != b and _loose(a) == _loose(b)


_B_ONLY = {("エ", "ヱ"), ("イ", "ヰ"), ("キ", "ヰ")}


def _mark(ch: str) -> tuple[str, str]:
    d = unicodedata.normalize("NFD", ch)
    base = unicodedata.normalize("NFC", d.replace("\u3099", "").replace("\u309a", ""))
    return base, ("゛" if "\u3099" in d else "゜" if "\u309a" in d else "")


def prefer_b_marks(a: str, b: str) -> bool:
    """比較用の値 a（読み手A）・b（読み手B）の差が、B にだけ濁点・ヱ・ヰがある形だけなら True。"""
    if a == b or len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x == y:
            continue
        (xb, xm), (yb, ym) = _mark(x), _mark(y)
        if (x, y) in _B_ONLY or (xb == yb and xm == "" and ym == "゛"):
            continue
        return False
    return True


def _breed_token(tok: str, raw: str) -> str:
    """名前の種類トークン（旧字体は新字体に畳む）。語彙に無いトークンは split_pedigree が空にするので、
    元の文字列の最初の読点より前を採る。"""
    from src.normalize import _FOLD_TABLE
    t = tok or (raw.split("、", 1)[0] if "、" in raw else "")
    return t.translate(_FOLD_TABLE)


def breed_token_fix(raw_a: str, raw_b: str, field: str) -> str | None:
    """血統欄の2つの読みの差が、種類トークンの誤読だけなら、正しい方の読み手（"A"/"B"）を返す。

    条件（ユーザー提案 2026-12-10）: 名前の数と名前がすべて同じで、違う種類トークンはどれも
    「片方は語彙（breed_prefix_vocab、閉集合）にあり、もう片方は語彙に無く、字数が同じで1字違い」。
    直す側が1つに決まるときだけ（A と B が別々の名前で誤っているものは決めない）。
    例: 12春 コマ154 右 列4 母ノ父母 A「サラ、ガロン」B「ナラ、ガロン」→ A。"""
    from src.entity.ledger import entries
    from src.normalize import _BREED_VOCAB
    vocab = set(_BREED_VOCAB)
    ea, eb = entries(raw_a, field), entries(raw_b, field)
    if not ea or len(ea) != len(eb):
        return None
    sides = set()
    for (ta, na, xa), (tb, nb, xb) in zip(ea, eb):
        if na != nb:
            return None
        ta, tb = _breed_token(ta, xa), _breed_token(tb, xb)
        if ta == tb:
            continue
        if len(ta) != len(tb) or sum(x != y for x, y in zip(ta, tb)) != 1:
            return None
        if ta in vocab and tb not in vocab:
            sides.add("A")
        elif tb in vocab and ta not in vocab:
            sides.add("B")
        else:
            return None
    return sides.pop() if len(sides) == 1 else None


def name_mark_only(a: str, b: str) -> str | None:
    """2つの馬名の読みの差が、先頭の印「△」の有無だけなら △ の付いた方を返す（どちらの読み手でも）。
    B は△を読み落とすことが一定数ある（ムなどの誤読もなく、△だけが無い）。ユーザー判断で、△の
    有無だけの差は A・B 一致とみなし、△の付いた方に倒す（2026-12-10）。"""
    if not a or not b or a == b:
        return None
    if a.startswith("△") and a[1:] == b:
        return a
    if b.startswith("△") and b[1:] == a:
        return b
    return None


def prefer_a_name_mark(a: str, b: str) -> bool:
    """馬名の印「△」（昭和12春。地方競馬に出馬登録した古馬）を A だけが読んだ形なら True。
    B（NDLOCR-Lite）は印を落とすか別の1字（ム・ア）に読む。A は印をよく拾う（12春の実測で
    A 23頭・B 4頭、画像で確かめた10頭は A がすべて正しい）。印より後ろが完全に一致するときだけ。"""
    if not a.startswith("△") or a == b:
        return False
    rest = a[1:]
    return b == rest or (len(b) == len(a) and b[1:] == rest)


def fill_unknown(target: str, sources: list[str]) -> str | None:
    """target の [不明] を sources で補った値。条件を満たさなければ None。"""
    if not target or UNKNOWN not in target or not sources:
        return None
    parts = target.split(UNKNOWN)
    if not any(c not in _ANCHOR_DROP for p in parts for c in p):
        return None
    pat = "(.+?)".join(re.escape(_fold(_plain(p))) for p in parts)
    rx_lazy, rx_greedy = re.compile(pat), re.compile(pat.replace("(.+?)", "(.+)"))
    fills: set[tuple[str, ...]] = set()
    for src in sources:
        if not src or UNKNOWN in src:
            return None
        plain = _plain(src)
        key = _fold(plain)
        m1, m2 = rx_lazy.fullmatch(key), rx_greedy.fullmatch(key)
        if not m1 or not m2 or m1.span(0) != m2.span(0) or \
                [m1.span(i) for i in range(1, len(parts))] != [m2.span(i) for i in range(1, len(parts))]:
            return None             # 合わない、または埋め方が一通りに決まらない
        fills.add(tuple(plain[slice(*m1.span(i))] for i in range(1, len(parts))))
    if len({tuple(_fold(x) for x in f) for f in fills}) != 1:
        return None
    fill = sorted(fills)[0]
    out = parts[0]
    for i, p in enumerate(parts[1:]):
        out += fill[i] + p
    return out
