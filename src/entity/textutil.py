"""照合用の正規化・距離・漢数字。翻刻データは書き換えない（比較のためだけに使う）。"""

from __future__ import annotations

import re
from functools import lru_cache

from src.normalize import normalize_cell
from tools.eval_csv import normalize as _eval_normalize

# 比較のときに無視する注記記号
_DROP = str.maketrans("", "", "※*＊")


def norm(value: str | None, field: str) -> str:
    """比較用の正規化（CLAUDE.md §3.17 の (1) データ更新正規化 ＋ (3) 比較正規化）。

    小書き→大書き・種類トークンの閉語彙スナップ・旧字体の吸収・改行「／」と空白の
    除去・括弧の吸収・「?」の除去・「[不明]」はそのまま残す（不一致として扱う）。
    """
    if not value:
        return ""
    v = normalize_cell(value, field)
    return _eval_normalize(v, fold_variants=True).translate(_DROP)


# 馬名の欄の括弧書きの注記（舊名・改名・アラブ血量など）。閉じ括弧の欠けた読みも末尾まで外す。
_NAME_NOTE = re.compile(r"[（(][^）)]*(?:[）)]|$)")
# アラブ血量（昭和12春などで馬名の下に「（三九・一）」）。漢数字・漢数字。
_KETSURYOU = re.compile(r"^[〇一二三四五六七八九十]+・[〇一二三四五六七八九]+$")


# 馬名に付く印（昭和12春の「△」＝昭和10年1月1日〜12年7月31日に地方競馬に出馬登録したと判明した古馬。
# ユーザーが凡例で確認）。翻刻では印字どおり馬名の先頭に書き、照合では外す（巻ごとに付いたり付かなかったり）。
NAME_MARKS = "△"
_DROP_MARKS = str.maketrans("", "", NAME_MARKS)


def drop_name_marks(value: str) -> str:
    """馬名の印（△）を外す。書き起こしでは印字どおり残すが、台帳・名寄せ・巻をまたいだ多数決では
    印なしで数える（巻ごとに付いたり付かなかったりする。ユーザー判断 2026-12-10）。"""
    return (value or "").translate(_DROP_MARKS)


def split_name_note(value: str) -> tuple[str, list[str]]:
    """比較用の馬名（norm 後）を、括弧書きの注記を外した馬名と注記のリストに分ける。
    翻刻（正解データ）は原本どおり注記を含めて書く。照合（同じ馬か）は注記を外した馬名で比べる
    （同じ馬でも注記は巻ごとに付いたり付かなかったりする）。"""
    v = value or ""
    marks = [c for c in v if c in NAME_MARKS]
    v = v.translate(_DROP_MARKS)
    notes = marks + [m.strip("（()）") for m in _NAME_NOTE.findall(v)]
    return _NAME_NOTE.sub("", v), notes


def ketsuryou(notes: list[str]) -> str | None:
    """注記のうちアラブ血量（例「三九・一」）。無ければ None。"""
    for n in notes:
        n = n.replace(" ", "").replace("　", "").replace("．", "・").replace(".", "・")
        if _KETSURYOU.match(n):
            return n
    return None


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a or not b:
        return max(len(a), len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def similarity(a: str, b: str) -> float:
    """1 − 編集距離/長い方の長さ。どちらかが空なら 0。"""
    if not a or not b:
        return 0.0
    return 1.0 - levenshtein(a, b) / max(len(a), len(b))


_KANSUJI = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8,
            "九": 9}


@lru_cache(maxsize=None)
def kansuji_to_int(s: str) -> int | None:
    """「七」→7、「十二」→12、「二十」→20、「一〇」→10。読めなければ None。

    原本の年齢は位取り表記（10歳＝「一〇」。昭和6秋の正解データで10件）。
    「一二」のような〇以外の2字は区切りが不確実なので数にしない。"""
    s = re.sub(r"[?？\s／]", "", s or "")
    if len(s) == 2 and s[1] == "〇" and s[0] in _KANSUJI:
        return _KANSUJI[s[0]] * 10
    if not s or any(ch not in _KANSUJI and ch != "十" for ch in s):
        return None
    if "十" in s:
        if s.count("十") > 1:
            return None
        hi, _, lo = s.partition("十")
        if (hi and hi not in _KANSUJI) or (lo and lo not in _KANSUJI):
            return None
        return (_KANSUJI[hi] if hi else 1) * 10 + (_KANSUJI[lo] if lo else 0)
    if len(s) == 1:
        return _KANSUJI[s]
    return None


def int_to_kansuji(n: int) -> str:
    rev = {v: k for k, v in _KANSUJI.items()}
    if n < 10:
        return rev[n]
    if n % 10 == 0 and n < 100:
        return rev[n // 10] + "〇"     # 原本の位取り表記（10歳＝一〇）
    tens, ones = divmod(n, 10)
    return ("" if tens == 1 else rev[tens]) + "十" + (rev[ones] if ones else "")


def tokens(value: str) -> frozenset[str]:
    """特徴欄の要素集合（「、」区切り）。"""
    return frozenset(t for t in value.split("、") if t)
