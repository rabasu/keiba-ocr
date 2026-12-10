"""
確定判定: 馬 × 項目 ごとに、複数の読み（巻 × 読み手）から値を決める
（docs/pilot_3vol_design.md §6）。

状態:
- confirmed  : 同じ値を2つ以上の読みが支持し、それが2つ以上の行（巻）にまたがる。
- single     : 支持は2つ以上だが1つの行の中だけ（その巻にしか載らない馬で、読み手A=B）。
               季ごとに変わる項目（勝利度数・出馬倶楽部）は行ごとに判定するので、A=B なら single。
- unresolved : それ以外（支持1つだけ・対立値が2票以上・同点・検証ルール違反）。人の確認に回す。

「対立値が2票以上なら未確定」は、ある読み手が巻をまたいで同じ誤りを繰り返したとき
（癖）に、それを多数決で通さないための備えも兼ねる。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from src.entity.link import RowInfo
from src.entity.textutil import drop_name_marks, int_to_kansuji, kansuji_to_int, tokens
from src.volumes import KEIRO_VOCAB, SEI_VOCAB

INVARIANT = ["uma_mei", "shurui", "keiro", "sei", "sanchi", "chichi_uma", "haha_uma",
             "haha_no_fubo", "kubun_touroku"]
NONEMPTY: list[str] = []       # 空欄は「値なし」で、値どうしだけを比べる（現在は該当なし）
TOKENSET = ["tokuchou"]        # 要素の集合で比べる
BIRTH = ["nenrei"]             # 生年に換算して比べる
# 季ごとに変わる項目は行（その巻のそのセル）ごとに決める。体高も馬の成長で変わる
# （実測: 昭和6秋「一、五六」→ 7春・7秋「一、五八」。6秋で空欄の馬に7年の値が入る
# 誤りも出た）ので、巻をまたいで多数決しない。
PER_SEASON = ["shori_izen", "shori_dosuu", "honshougaku", "taikou", "shutsuba_club_mei"]
HORSE_FIELDS = INVARIANT + NONEMPTY + TOKENSET + BIRTH

READER_PREF = {"A": 0, "B": 1}
# 票が同数で決まらないとき、仮置きに使う読み手を項目ごとに選ぶ。6秋イ節でAとBが食い違った
# セルの正誤（追加学習・ぶら下げ分割後の B）: 父馬 B正15/A正3、母馬 13/4、母ノ父母 31/9、
# 馬名 1/9、産地 1/3。血統名は B、それ以外は A を先にする（印の付き方は変えない）。
B_FIRST_FIELDS = {"chichi_uma", "haha_uma", "haha_no_fubo"}


def _pref(reader: str, field: str) -> int:
    if field in B_FIRST_FIELDS and reader in ("A", "B"):
        return 1 - READER_PREF[reader]
    return READER_PREF.get(reader, 9)


@dataclass
class Vote:
    key: object        # 比べるための鍵（正規化値・要素集合・生年）
    row_id: str
    reader: str
    raw: str
    norm: str


@dataclass
class Decision:
    key: object
    value: str
    norm: str
    status: str
    n_support: int
    n_rival: int
    detail: str


def _valid(field: str, norm: str) -> bool:
    if field == "keiro" and norm:
        return norm in KEIRO_VOCAB
    if field == "sei" and norm:
        return norm in SEI_VOCAB
    return "[不明]" not in norm


def decide(votes: list[Vote], field: str) -> Decision:
    if field in NONEMPTY and any(v.norm for v in votes):
        votes = [v for v in votes if v.norm]
    if not votes:
        return Decision(None, "", "", "unresolved", 0, 0, "読みなし")
    groups: dict[object, list[Vote]] = defaultdict(list)
    for v in votes:
        groups[v.key].append(v)
    ranked = sorted(groups.items(),
                    key=lambda kv: (-len(kv[1]), -len({v.row_id for v in kv[1]}),
                                    min(_pref(v.reader, field) for v in kv[1])))
    top_key, top = ranked[0]
    rival = len(ranked[1][1]) if len(ranked) > 1 else 0
    rep = min(top, key=lambda v: _pref(v.reader, field))
    n_rows = len({v.row_id for v in top})
    summary = " / ".join(f"{g[0].norm or '(空)'}×{len(g)}" for _, g in ranked)
    if rival and rival == len(top):
        status, why = "unresolved", "同点"
    elif rival >= 2:
        status, why = "unresolved", "対立値が2票以上"
    elif len(top) >= 2 and n_rows >= 2:
        status, why = "confirmed", ""
    elif len(top) >= 2:
        status, why = "single", ""
    else:
        status, why = "unresolved", "支持1つ"
    if status != "unresolved" and not _valid(field, rep.norm):
        status, why = "unresolved", "検証ルール違反"
    value, vnorm = rep.raw, rep.norm
    if field == "uma_mei":      # 馬の値（名寄せ・台帳の単位）は印（△）なし
        value, vnorm = drop_name_marks(value), drop_name_marks(vnorm)
    return Decision(top_key, value, vnorm, status, len(top), rival,
                    (why + "｜" if why else "") + summary)


def _votes(rows: list[RowInfo], field: str, readers: set[str]) -> list[Vote]:
    out = []
    for r in rows:
        for reader, norm in r.reads.get(field, {}).items():
            if reader not in readers:
                continue
            raw = r.raws.get(field, {}).get(reader, norm)
            if field in TOKENSET:
                key: object = tokens(norm)
            elif field in BIRTH:
                n = kansuji_to_int(norm)
                if n is None:
                    key = ("?", norm)
                else:
                    key = r.season_year - n
            elif field == "uma_mei":
                key = drop_name_marks(norm)     # 印（△）は巻ごとに付いたり付かなかったりする
            else:
                key = norm
            out.append(Vote(key, r.row_id, reader, raw, norm))
    return out


def _row_decision(r: RowInfo, f: str, d: Decision, readers: set[str]) -> Decision:
    """馬の値をこの行（その巻の翻刻）に書いてよいか。

    この行の読みのどれも馬の値と一致しないときは書き戻さない。誤読かもしれないが、
    原本の誤植や巻ごとの表記の違い（産地「北海道静内村」/「日高静内村」、
    イワヲの登録区分「六秋札呼」/「七秋札抽」）かもしれない。翻刻は原本どおりが
    原則（CLAUDE.md §3.11）なので、行の値はこの行の読みのまま「未確定」にして
    人の確認に回す。馬の値は多数決のまま。
    """
    own = _votes([r], f, readers)
    if d.status == "unresolved" or not own:
        return d
    same = [v for v in own if v.key == d.key]
    if same:
        if f == "uma_mei":      # 馬の値は印なし。この行には印字どおり、印の付いた読みがあればそれを
            v = max(same, key=lambda x: (x.norm != x.key, -_pref(x.reader, f)))
            return Decision(d.key, v.raw, v.norm, d.status, d.n_support, d.n_rival, d.detail)
        return d
    od = decide(own, f)
    return Decision(od.key, od.value, od.norm, "unresolved", od.n_support, 0,
                    f"巻の間で食い違い: この巻は「{od.norm or '(空)'}」、"
                    f"馬の値は「{d.norm or '(空)'}」（誤読か原本の誤植）")


@dataclass
class Resolution:
    horse: dict[tuple[str, str], Decision]       # (horse_id, field) -> Decision
    row: dict[tuple[str, str], Decision]         # (row_id, field) -> Decision


def resolve_all(rows: list[RowInfo], horse_of: dict[str, str],
                readers: set[str]) -> Resolution:
    members: dict[str, list[RowInfo]] = defaultdict(list)
    for r in rows:
        members[horse_of[r.row_id]].append(r)

    horse_dec: dict[tuple[str, str], Decision] = {}
    row_dec: dict[tuple[str, str], Decision] = {}
    for hid, rs in members.items():
        for f in HORSE_FIELDS:
            d = decide(_votes(rs, f, readers), f)
            horse_dec[(hid, f)] = d
            for r in rs:
                if f in BIRTH and isinstance(d.key, int):
                    age = r.season_year - d.key
                    v = int_to_kansuji(age) if 1 <= age <= 40 else ""
                    row_dec[(r.row_id, f)] = Decision(d.key, v, v, d.status, d.n_support,
                                                      d.n_rival, d.detail)
                else:
                    row_dec[(r.row_id, f)] = _row_decision(r, f, d, readers)
        for r in rs:
            for f in PER_SEASON:
                if f not in r.reads:        # その巻に無い欄（例: 本賞額は昭和8秋から）
                    continue
                row_dec[(r.row_id, f)] = decide(_votes([r], f, readers), f)
    return Resolution(horse=horse_dec, row=row_dec)
