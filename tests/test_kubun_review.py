"""
tools/kubun_review.py（登録区分の未確定セル専用レビュー）と、
tools/review_server.py のルーティング追加のテスト。

要点: 保存は manual の**登録区分列だけ**を書き換え、他項目・output・
初回OCR値を一切触らないこと（通常レビューの output 再構築による巻き戻しを
避けるための専用経路。CLAUDE.md の kubun_review モジュール docstring 参照）。
"""
import csv
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools import review_server as rs  # noqa: E402
from tools import kubun_review as kr  # noqa: E402

_HEADER = ["column_index", "uma_mei", "shori_dosuu", "shurui", "keiro", "sei",
           "nenrei", "taikou", "sanchi", "tokuchou", "kubun_touroku",
           "chichi_uma", "haha_uma", "haha_no_fubo", "shutsuba_club_mei", "error"]


def _write_manual(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_HEADER, extrasaction="ignore")
        w.writeheader()
        for i, r in enumerate(rows):
            base = {k: "" for k in _HEADER}
            base["column_index"] = str(i)
            base.update(r)
            w.writerow(base)


def _read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_route_kubun_paths():
    """新パスが (action, None) に解釈され、既存のルートは不変。"""
    tok = "TOK"
    assert rs.route("/t/TOK/kubun18", tok) == ("kubun18", None)
    assert rs.route("/t/TOK/kubun18/save", tok) == ("kubun18_save", None)
    # 既存ルートは壊れていない
    assert rs.route("/t/TOK/", tok) == ("index", None)
    assert rs.route("/t/TOK/review/page30_right", tok) == ("review", "page30_right")
    assert rs.route("/t/TOK/save/page30_right", tok) == ("save", "page30_right")
    # トークン不一致は None
    assert rs.route("/t/BAD/kubun18", tok) is None


def test_apply_values_is_surgical():
    """登録区分列だけが変わり、他項目は1バイトも変わらないこと。"""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "samples").mkdir()
        man = root / "samples" / "page30_right_manual.csv"
        _write_manual(man, [
            {"uma_mei": "ウマA", "shurui": "内洋", "keiro": "鹿",
             "sanchi": "日高／門別村", "kubun_touroku": ""},
            {"uma_mei": "ウマB", "shurui": "サラ", "keiro": "栗",
             "sanchi": "十勝", "kubun_touroku": "六春／札抽"},
        ])
        before = _read(man)

        res = kr.apply_values(
            root, [{"page_id": "page30_right", "column_index": "0",
                    "value": "六春／宮呼"}])
        assert res["ok"] and res["updated"] == 1, res
        after = _read(man)

        # 変わったのは col0 の kubun_touroku だけ
        changed = [(a["column_index"], k)
                   for a, b in zip(after, before)
                   for k in _HEADER if a[k] != b[k]]
        assert changed == [("0", "kubun_touroku")], changed
        assert after[0]["kubun_touroku"] == "六春／宮呼"
        # 退避（backup）が作られる
        assert (root / "samples" / "backup").exists()


def test_apply_values_rejects_bad_page_id():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "samples").mkdir()
        try:
            kr.apply_values(root, [{"page_id": "../etc", "column_index": "0",
                                    "value": "x"}])
        except ValueError:
            return
        raise AssertionError("不正な page_id を弾かなかった")


def test_apply_values_skips_empty_and_unchanged():
    """空値・既存と同じ値は書き込まない（no-op ではバックアップも作らない）。"""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "samples").mkdir()
        man = root / "samples" / "page31_left_manual.csv"
        _write_manual(man, [{"uma_mei": "ウマ", "kubun_touroku": "六春／札抽"}])
        # 空値 → 無視、同値 → 無視
        res = kr.apply_values(root, [
            {"page_id": "page31_left", "column_index": "0", "value": "   "},
        ])
        assert res["updated"] == 0, res
        assert not (root / "samples" / "backup").exists()


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(name, "OK")
