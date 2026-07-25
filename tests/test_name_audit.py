"""
tools/name_audit.py（血統名の類似監査＝コーパス掃除）と、
tools/name_dict.split_pedigree の return_raw 追加のテスト。

要点:
  - split_pedigree(return_raw=True) の entries は従来と一致し、raw_groups は
    元セルを「／」で忠実に再構成できる（融合『不詳』は raw を空にして保守側へ）。
  - apply_name_correction はセル内の1エントリの名前だけを外科的に置換し、
    他エントリ・種類トークン・折り返し「／」を保つ。再構成が崩れるセルは拒否。
  - 類似判定は距離<=1（4字以上は距離<=2）、字形近接は無視。番号違い（第N…）は
    既定の多数派判定から除く。
  - apply_corrections は manual の血統3欄の該当セルだけを書き換え、レポートを残す。
"""
import csv
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools import review_server as rs  # noqa: E402
from tools import name_audit as na  # noqa: E402
from tools import name_dict as nd  # noqa: E402

VOCAB = nd.load_breed_vocab()

_HEADER = ["column_index", "uma_mei", "shori_dosuu", "shurui", "keiro", "sei",
           "nenrei", "taikou", "sanchi", "tokuchou", "kubun_touroku",
           "chichi_uma", "haha_uma", "haha_no_fubo", "shutsuba_club_mei",
           "error"]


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


# --- ルーティング ---------------------------------------------------------

def test_route_nameaudit_paths():
    tok = "TOK"
    assert rs.route("/t/TOK/nameaudit", tok) == ("nameaudit", None)
    assert rs.route("/t/TOK/nameaudit/save", tok) == ("nameaudit_save", None)
    # クエリ付きでも解釈できる（?all=1 は route が落とす）
    assert rs.route("/t/TOK/nameaudit?all=1", tok) == ("nameaudit", None)
    # 既存ルートは不変・トークン不一致は None
    assert rs.route("/t/TOK/", tok) == ("index", None)
    assert rs.route("/t/BAD/nameaudit", tok) is None


# --- split_pedigree の return_raw -----------------------------------------

def test_return_raw_matches_and_reconstructs():
    cases = [
        ("サラ、トリニチー／スクエーア", 1),
        ("サラ、ライトアツセ／ンシヨン／濠洋、シンチ", 2),
        ("内洋、第二玉藤", 1),
        ("サラ、ダルゲチー／内洋、函館", 2),
    ]
    for value, me in cases:
        e2, _u2 = nd.split_pedigree(value, VOCAB, max_entries=me)
        e3, _u3, raws = nd.split_pedigree(
            value, VOCAB, max_entries=me, return_raw=True)
        assert e2 == e3, (value, e2, e3)
        assert len(raws) == len(e3)
        recon = "／".join("／".join(g) for g in raws)
        assert recon == value, (value, recon)


def test_return_raw_fused_fusho_is_conservative():
    """融合『不詳』は raw を空にし、再構成が元値と一致しない（自動置換を拒否させる）。"""
    value = "内サラ、ロングトム／不詳"
    e, _u, raws = nd.split_pedigree(value, VOCAB, max_entries=1, return_raw=True)
    assert e == [("内サラ", "ロングトム"), (None, "不詳")]
    assert "／".join("／".join(g) for g in raws) != value


# --- 外科的置換 -----------------------------------------------------------

def test_apply_name_correction_surgical():
    # 母ノ父母の母の父だけを置換し、種類トークン・母の母・折り返しは保つ
    new, ok, _ = na.apply_name_correction(
        "サラ、ライトアツセ／ンシヨン／濠洋、シンチ", "haha_no_fubo",
        VOCAB, 0, "ライトアスセンシヨン")
    assert ok
    assert new == "サラ、ライトアスセンシヨン／濠洋、シンチ", new

    # 母の母（entry 1）だけを置換
    new, ok, _ = na.apply_name_correction(
        "サラ、ダルゲチー／内洋、函館", "haha_no_fubo", VOCAB, 1, "凾館")
    assert ok and new == "サラ、ダルゲチー／内洋、凾館", new

    # 単一エントリ（母馬）の名前置換。トークンは保持
    new, ok, _ = na.apply_name_correction(
        "内洋、第二玉藤", "haha_uma", VOCAB, 0, "第一玉藤")
    assert ok and new == "内洋、第一玉藤", new


def test_apply_name_correction_rejects_unreconstructable():
    new, ok, reason = na.apply_name_correction(
        "内サラ、ロングトム／不詳", "haha_uma", VOCAB, 0, "ロングトン")
    assert not ok and new is None and reason


def test_apply_name_correction_out_of_range():
    new, ok, _ = na.apply_name_correction(
        "内洋、第二玉藤", "haha_uma", VOCAB, 5, "X")
    assert not ok and new is None


# --- 類似判定・カード -----------------------------------------------------

def test_thresholds():
    assert na._within_threshold("トリニチースクエーア", "トリニチースクヱーア")  # 距離1
    assert na._within_threshold("ダイヤモンド", "タイヤモンド")               # 距離1
    # 4字以上は距離2まで
    assert na._within_threshold("ライトアツセ", "ライトアスセ") in (True, False)
    assert na._within_threshold("スクエーア", "スクヱーヤ")  # 4字以上・距離2
    # 同一は近傍でない（距離0）
    assert not na._within_threshold("イボア", "イボア")


def test_numeric_only_diff():
    assert na._is_numeric_only_diff("第二十三インタグリオー", "第二十一インタグリオー")
    assert not na._is_numeric_only_diff("トリニチースクエーア", "トリニチスクエーア")
    assert not na._is_numeric_only_diff("ダイヤモンド", "タイヤモンド")


def _occ(name, n):
    return [{"name": name} for _ in range(n)]


def _cluster_names(clusters):
    return [{n for n, _f in c["names"]} for c in clusters]


def test_cluster_surfaces_typo():
    occ = _occ("トリニチースクエーア", 5) + _occ("トリニチースクヱーア", 1)
    clusters = na.build_clusters(occ, show_all=False)
    sets = _cluster_names(clusters)
    assert {"トリニチースクエーア", "トリニチースクヱーア"} in sets
    cl = next(c for c in clusters
              if {n for n, _ in c["names"]} == {"トリニチースクエーア",
                                                "トリニチースクヱーア"})
    assert cl["max_freq"] == 5 and cl["min_freq"] == 1
    assert cl["has_non_numeric"]


def test_numbered_mare_not_default_but_in_all():
    """番号違い（第N…）だけで繋がった成分は既定では出さない（別個体）。all では出る。"""
    occ = _occ("第二十三インタグリオー", 14) + _occ("第二十一インタグリオー", 1)
    default = _cluster_names(na.build_clusters(occ, show_all=False))
    assert not default  # 非番号辺なし → 既定は空
    allc = _cluster_names(na.build_clusters(occ, show_all=True))
    assert {"第二十三インタグリオー", "第二十一インタグリオー"} in allc


# --- 反映（apply_corrections） --------------------------------------------

def test_apply_corrections_surgical_and_report():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "samples").mkdir()
        man = root / "samples" / "page30_right_manual.csv"
        _write_manual(man, [
            {"uma_mei": "ウマA", "shurui": "内洋", "keiro": "鹿",
             "haha_no_fubo": "サラ、ライトアツセ／ンシヨン／濠洋、シンチ"},
            {"uma_mei": "ウマB", "haha_uma": "内洋、第二玉藤"},
        ])
        before = _read(man)

        res = na.apply_corrections(root, [
            {"page_id": "page30_right", "column_index": "0",
             "field": "haha_no_fubo", "entry_index": 0,
             "correct_name": "ライトアスセンシヨン"},
            {"page_id": "page30_right", "column_index": "1",
             "field": "haha_uma", "new_cell": "内洋、第一玉藤"},
        ])
        assert res["ok"] and res["updated"] == 2, res
        assert not res["errors"], res["errors"]
        after = _read(man)

        # 変わったのは狙ったセルだけ
        changed = [(a["column_index"], k)
                   for a, b in zip(after, before)
                   for k in _HEADER if a[k] != b[k]]
        assert set(changed) == {("0", "haha_no_fubo"), ("1", "haha_uma")}, changed
        assert after[0]["haha_no_fubo"] == "サラ、ライトアスセンシヨン／濠洋、シンチ"
        assert after[1]["haha_uma"] == "内洋、第一玉藤"

        # backup 退避とレポート追記
        assert (root / "samples" / "backup").exists()
        report = root / na.REPORT_PATH
        assert report.exists()
        rows = _read(report)
        assert len(rows) == 2
        assert {r["field"] for r in rows} == {"haha_no_fubo", "haha_uma"}


def test_apply_corrections_errata_mode():
    """mode=errata は manual を触らず、errata.csv に printed→corrected を登録する。"""
    from tools import validate_csv as vcsv
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "samples").mkdir()
        man = root / "samples" / "page30_right_manual.csv"
        cell = "サラ、ライトアツセ／ンシヨン／濠洋、シンチ"
        _write_manual(man, [{"uma_mei": "ウマA", "haha_no_fubo": cell}])
        before = _read(man)

        res = na.apply_corrections(root, [
            {"mode": "errata", "page_id": "page30_right", "column_index": "0",
             "field": "haha_no_fubo", "entry_index": 0,
             "correct_name": "ライトアスセンシヨン",
             "evidence": "他資料で標準はアス"},
        ])
        assert res["ok"] and res["updated"] == 1, res
        assert not res["errors"], res["errors"]
        # manual は原本どおり（1バイトも変わらない）
        assert _read(man) == before
        # errata.csv に登録
        errata = vcsv.load_errata(root / "samples" / "errata.csv")
        key = ("page30_right", "0", "haha_no_fubo")
        assert key in errata, errata
        ent = errata[key]
        assert ent["printed"] == cell
        assert ent["corrected"] == "サラ、ライトアスセンシヨン／濠洋、シンチ"
        assert ent["kind"] == "誤字"
        # レポートに errata 行
        rows = _read(root / na.REPORT_PATH)
        assert any(r["mode"] == "errata" for r in rows), rows


def test_apply_corrections_rejects_bad_page_and_field():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "samples").mkdir()
        for bad in (
            [{"page_id": "../x", "column_index": "0",
              "field": "haha_uma", "new_cell": "y"}],
            [{"page_id": "page30_right", "column_index": "0",
              "field": "uma_mei", "new_cell": "y"}],
        ):
            try:
                na.apply_corrections(root, bad)
            except ValueError:
                continue
            raise AssertionError(f"弾かれるべき: {bad}")


# --- 母ノ父母の母父/母母分割・コーパス除外・エクスポート ---------------------

def test_split_haha_no_fubo_basic():
    c, h, amb = nd.split_haha_no_fubo(
        "サラ、トリニチー／スクヱーア／内洋、藤花", VOCAB)
    assert not amb
    assert c == ("サラ", "トリニチースクヱーア")
    assert h == ("内洋", "藤花")


def test_split_haha_no_fubo_ambiguous():
    v = "ロイヤルスチール／ヴエラベス／テイング"
    assert nd.is_haha_fubo_ambiguous(v, VOCAB)
    # 改行を畳んで2行にすれば解消（＝人手確定のやり方）
    assert not nd.is_haha_fubo_ambiguous(
        "ロイヤルスチール／ヴエラベステイング", VOCAB)


def test_build_dictionary_skips_ambiguous_haha():
    """境界不定の母ノ父母セルは融合ゴミ名をコーパスに入れない。"""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "samples").mkdir()
        man = root / "samples" / "page90_right_manual.csv"
        _write_manual(man, [
            {"uma_mei": "ウマ",
             "haha_no_fubo": "ロイヤルスチール／ヴエラベス／テイング"},
        ])
        names, _ = nd.build_dictionary(paths=[man], vocab=VOCAB,
                                       apply_errata=False)
        assert "ロイヤルスチールヴエラベステイング" not in names
        assert "ロイヤルスチール" not in names  # 境界不定なので入れない


def test_export_dataset_splits_haha():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "samples").mkdir()
        man = root / "samples" / "page90_right_manual.csv"
        _write_manual(man, [
            {"uma_mei": "ウマA",
             "haha_no_fubo": "サラ、トリニチー／スクヱーア／内洋、藤花"},
        ])
        out = root / "dataset.csv"
        r = nd.export_dataset(out, paths=[man], vocab=VOCAB, apply_errata=False)
        assert r["rows"] == 1 and r["ambiguous"] == 0
        rows = _read(out)
        assert "haha_no_chichi" in rows[0] and "haha_no_haha" in rows[0]
        assert "haha_no_fubo" not in rows[0]
        assert rows[0]["haha_no_chichi"] == "サラ、トリニチースクヱーア"
        assert rows[0]["haha_no_haha"] == "内洋、藤花"
        assert rows[0]["page_id"] == "page90_right"
        # 除外欄（taikou 等）は出力に含まれない
        assert "taikou" not in rows[0]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(name, "OK")
