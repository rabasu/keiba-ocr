"""
tools/review_server.py の単体テスト。

実APIやネットワーク（ループバック除く）を使わない。ルーティング・保存の
純粋部分を合成データで検証し、最後にポート0（OS任せ）のループバックで
GET/POST の結線だけを確認する。保存系のテストはすべて一時ディレクトリで
行い、実リポジトリの samples/・output/ には触れない（マニフェストも
manifest_loader の差し替えで実ファイルを読まない）。
実行方法:
    python -c "import sys; sys.path.insert(0,'.'); from tests import test_review_server as t; [getattr(t,n)() or print(n,'OK') for n in dir(t) if n.startswith('test_')]"
"""

import datetime
import json
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools import review_server as rs  # noqa: E402
from tools import validate_csv as vcsv  # noqa: E402

TOKEN = "sekrit-token"


# ---------------------------------------------------------------------------
# ルーティング（トークン・パス・page_id の解釈）
# ---------------------------------------------------------------------------

def test_route_index():
    assert rs.route(f"/t/{TOKEN}/", TOKEN) == ("index", None)
    # 末尾スラッシュ無しでも一覧（スマホでの手打ち・リンク共有を許容）
    assert rs.route(f"/t/{TOKEN}", TOKEN) == ("index", None)


def test_route_review_and_save():
    assert rs.route(f"/t/{TOKEN}/review/page02_right", TOKEN) == \
        ("review", "page02_right")
    assert rs.route(f"/t/{TOKEN}/save/page05_left", TOKEN) == \
        ("save", "page05_left")


def test_route_ignores_query_and_fragment():
    assert rs.route(f"/t/{TOKEN}/review/page02_right?x=1#top", TOKEN) == \
        ("review", "page02_right")


def test_route_wrong_token_is_none():
    """トークン不一致は一覧もレビューも一切見せない（=404）。"""
    assert rs.route("/t/wrong/", TOKEN) is None
    assert rs.route("/t/wrong/review/page02_right", TOKEN) is None
    assert rs.route("/t//", TOKEN) is None
    assert rs.route("/", TOKEN) is None
    assert rs.route("/review/page02_right", TOKEN) is None


def test_route_rejects_bad_page_id():
    """page_id の検証（ディレクトリトラバーサル対策の第一関門）。"""
    bad = [
        f"/t/{TOKEN}/review/..",
        f"/t/{TOKEN}/review/../../etc/passwd",   # "/" を含む → 不一致
        f"/t/{TOKEN}/save/page02_center",        # right/left 以外
        f"/t/{TOKEN}/save/page02_right.csv",     # 余計な拡張子
        f"/t/{TOKEN}/review/page02_right/extra", # 余計なセグメント
        f"/t/{TOKEN}/unknown/page02_right",      # 未知のアクション
    ]
    for path in bad:
        assert rs.route(path, TOKEN) is None, path


# ---------------------------------------------------------------------------
# POSTボディの解釈
# ---------------------------------------------------------------------------

def _payload(manual="a,b\r\n1,2\r\n", diff="c,d\r\n"):
    return json.dumps({"manual_csv": manual, "diff_csv": diff}).encode("utf-8")


def test_parse_save_payload_ok():
    manual, diff, errata = rs.parse_save_payload(_payload())
    assert manual == "a,b\r\n1,2\r\n"
    assert diff == "c,d\r\n"
    assert errata == ""   # 旧UI（errata_csv なし）との後方互換


def test_parse_save_payload_diff_optional():
    body = json.dumps({"manual_csv": "a,b\r\n"}).encode("utf-8")
    manual, diff, errata = rs.parse_save_payload(body)
    assert diff == ""
    assert errata == ""


def test_parse_save_payload_errata():
    body = json.dumps({"manual_csv": "a,b\r\n", "diff_csv": "",
                       "errata_csv": "column_index,field\r\n"}).encode("utf-8")
    manual, diff, errata = rs.parse_save_payload(body)
    assert errata == "column_index,field\r\n"
    try:
        rs.parse_save_payload(json.dumps(
            {"manual_csv": "a", "errata_csv": 1}).encode())
        raise AssertionError("ValueError になるべき")
    except ValueError:
        pass


def test_parse_save_payload_rejects_broken():
    """壊れたJSON・型違い・空の manual_csv（全消し保存の誤操作）を拒否。"""
    broken = [
        b"not json at all",
        b"[1, 2, 3]",                                  # オブジェクトでない
        json.dumps({"diff_csv": "x"}).encode(),        # manual_csv 欠落
        json.dumps({"manual_csv": 42}).encode(),       # 文字列でない
        json.dumps({"manual_csv": "  \r\n"}).encode(), # 実質空
        json.dumps({"manual_csv": "a", "diff_csv": 1}).encode(),
        b"\xff\xfe\x00",                               # UTF-8ですらない
    ]
    for body in broken:
        try:
            rs.parse_save_payload(body)
            raise AssertionError(f"ValueError になるべき: {body!r}")
        except ValueError:
            pass


# ---------------------------------------------------------------------------
# 保存（一時ディレクトリ。実リポジトリには触れない）
# ---------------------------------------------------------------------------

def _tmp_root() -> Path:
    root = Path(tempfile.mkdtemp(prefix="review_server_test_"))
    (root / "samples").mkdir()
    (root / "output").mkdir()
    return root


def test_save_review_new_file_with_bom():
    root = _tmp_root()
    res = rs.save_review("page02_right", "a,b\r\nウマ,鹿\r\n", "c,d\r\n", root)
    assert res == {"ok": True, "path": "samples/page02_right_manual.csv"}

    manual = root / "samples" / "page02_right_manual.csv"
    raw = manual.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # BOM付きUTF-8（utf-8-sig）
    assert raw.decode("utf-8-sig") == "a,b\r\nウマ,鹿\r\n"

    diff = root / "output" / "page02_right_diff.csv"
    assert diff.read_bytes().startswith(b"\xef\xbb\xbf")
    # read_text は改行を "\n" に丸めるので、生バイトで "\r\n" 保持を確認
    assert diff.read_bytes().decode("utf-8-sig") == "c,d\r\n"


def test_save_review_strips_client_bom():
    """クライアントがBOM込みで送ってきても二重BOMにならないこと。"""
    root = _tmp_root()
    rs.save_review("page02_right", "\ufeff" + "a,b\r\n", "", root)
    raw = (root / "samples" / "page02_right_manual.csv").read_bytes()
    assert raw == b"\xef\xbb\xbf" + "a,b\r\n".encode("utf-8")


def test_save_review_backs_up_existing():
    """既存の正解データは backup/ に退避してから上書きされること
    （レビュー済み正解データの誤破壊防止が保存機能の要）。"""
    root = _tmp_root()
    rs.save_review("page03_left", "旧データ\r\n", "", root)
    rs.save_review("page03_left", "新データ\r\n", "", root)

    manual = root / "samples" / "page03_left_manual.csv"
    assert manual.read_bytes().decode("utf-8-sig") == "新データ\r\n"
    backups = sorted((root / "samples" / "backup").glob("page03_left_manual.*.csv"))
    assert len(backups) == 1
    assert backups[0].read_bytes().decode("utf-8-sig") == "旧データ\r\n"


def test_save_review_backup_names_do_not_collide():
    """同一秒内（now固定）の連続保存でも退避ファイルが潰れないこと。"""
    root = _tmp_root()
    now = datetime.datetime(2026, 7, 14, 12, 0, 0)
    rs.save_review("page02_right", "v1", "", root, now=now)
    rs.save_review("page02_right", "v2", "", root, now=now)
    rs.save_review("page02_right", "v3", "", root, now=now)

    backups = (root / "samples" / "backup").glob("page02_right_manual.*.csv")
    contents = sorted(p.read_bytes().decode("utf-8-sig") for p in backups)
    assert contents == ["v1", "v2"]  # v1・v2 両方が残っている


def test_save_review_rejects_bad_page_id():
    """ルーティングを迂回して呼ばれても page_id を再検証すること。"""
    root = _tmp_root()
    for bad in ("../evil", "page02_right/../x", "page02_center", ""):
        try:
            rs.save_review(bad, "x", "", root)
            raise AssertionError(f"ValueError になるべき: {bad!r}")
        except ValueError:
            pass
    # 何も書かれていないこと
    assert list((root / "samples").iterdir()) == []
    assert list((root / "output").iterdir()) == []


# ---------------------------------------------------------------------------
# エラッタ（samples/errata.csv へのセル単位 upsert。CLAUDE.md §3.15）
# ---------------------------------------------------------------------------

def _errata_payload(rows):
    lines = ["column_index,field,kind,printed,corrected,evidence"]
    lines += [",".join(r) for r in rows]
    return "\r\n".join(lines) + "\r\n"


def test_merge_errata_upsert_update_delete():
    root = _tmp_root()
    path = root / "samples" / "errata.csv"
    # 新規登録
    n = rs.merge_errata("page10_right", _errata_payload(
        [["0", "kubun_touroku", "誤字", "小春／小呼", "六春／小呼", "他巻と突合"]]),
        root)
    assert n == 1
    key = ("page10_right", "0", "kubun_touroku")
    assert vcsv.load_errata(path)[key]["corrected"] == "六春／小呼"
    assert vcsv.load_errata(path)[key]["kind"] == "誤字"
    # 同セルの上書き（件数は増えない）
    rs.merge_errata("page10_right", _errata_payload(
        [["0", "kubun_touroku", "誤字", "小春／小呼", "六春／小呼", "根拠を更新"]]),
        root)
    entries = vcsv.load_errata(path)
    assert entries[key]["evidence"] == "根拠を更新"
    assert len(entries) == 1
    # corrected 空 = 登録解除
    n = rs.merge_errata("page10_right", _errata_payload(
        [["0", "kubun_touroku", "誤字", "小春／小呼", "", ""]]), root)
    assert n == 0
    assert vcsv.load_errata(path) == {}


def test_merge_errata_kind_suitei_and_default():
    """kind=推定（判読不能・他資料から推定）が保存されること。kind 列の無い
    旧ペイロード・未知の kind は「誤字」に落ちること（後方互換）。"""
    root = _tmp_root()
    path = root / "samples" / "errata.csv"
    rs.merge_errata("page12_right", _errata_payload(
        [["4", "haha_no_fubo", "推定", "サラ、フロリースカ", "サラ、フロリースカツプ",
          "他巻の同馬記載"]]), root)
    entries = vcsv.load_errata(path)
    assert entries[("page12_right", "4", "haha_no_fubo")]["kind"] == "推定"
    # kind 列なしの旧形式ペイロード
    old = ("column_index,field,printed,corrected,evidence\r\n"
           "1,taikou,一、三五,一、五五,x\r\n")
    rs.merge_errata("page12_right", old, root)
    assert vcsv.load_errata(path)[("page12_right", "1", "taikou")]["kind"] == "誤字"
    # 未知の kind は誤字に落とす
    rs.merge_errata("page12_right", _errata_payload(
        [["2", "sei", "greska", "牝", "牡", ""]]), root)
    assert vcsv.load_errata(path)[("page12_right", "2", "sei")]["kind"] == "誤字"


def test_merge_errata_keeps_other_pages_and_untouched_cells():
    """別ページの登録と、ペイロードに現れないセル（他端末で登録したもの）は
    維持されること（保存＝全置換ではなく upsert）。"""
    root = _tmp_root()
    path = root / "samples" / "errata.csv"
    rs.merge_errata("page10_right", _errata_payload(
        [["0", "kubun_touroku", "誤字", "小春", "六春", ""]]), root)
    rs.merge_errata("page10_right", _errata_payload(
        [["5", "taikou", "推定", "一、三五", "一、五五", ""]]), root)
    rs.merge_errata("page11_left", _errata_payload(
        [["3", "sanchi", "誤字", "靑森", "青森", ""]]), root)
    entries = vcsv.load_errata(path)
    assert ("page10_right", "0", "kubun_touroku") in entries
    assert ("page10_right", "5", "taikou") in entries
    assert ("page11_left", "3", "sanchi") in entries


def test_merge_errata_backs_up_and_save_review_wires_it():
    root = _tmp_root()
    res = rs.save_review("page02_right", "a,b\r\n", "", root,
                         errata_csv=_errata_payload(
                             [["1", "taikou", "誤字", "一、三五", "一、五五", "x"]]))
    assert res["errata"] == 1
    # 2度目の保存（内容変更）で既存 errata.csv が backup に退避されること
    rs.save_review("page02_right", "a,b\r\n", "", root,
                   errata_csv=_errata_payload(
                       [["1", "taikou", "誤字", "一、三五", "一、五六", "x"]]))
    assert list((root / "samples" / "backup").glob("errata.*.csv"))
    entries = vcsv.load_errata(root / "samples" / "errata.csv")
    assert entries[("page02_right", "1", "taikou")]["corrected"] == "一、五六"
    # errata_csv が空文字列（旧UI）ならファイルを作らない
    root2 = _tmp_root()
    res2 = rs.save_review("page02_right", "a,b\r\n", "", root2)
    assert "errata" not in res2
    assert not (root2 / "samples" / "errata.csv").exists()


# ---------------------------------------------------------------------------
# 一覧HTML
# ---------------------------------------------------------------------------

def _fake_entry(page_id="page02_right", ocr_at="2026-07-14T00:00:00",
                manual=None, flags=3):
    side = page_id.rsplit("_", 1)[1]
    return {
        "koma": 111, "side": side, "page_no": 2, "page_id": page_id,
        "image": "samples/1031742_0111.jpg", "csv": f"output/{page_id}.csv",
        "ocr_at": ocr_at, "pipeline_fp": "deadbeef", "flags": flags,
        "manual_csv": manual,
    }


def test_render_index_splits_pending_and_reviewed():
    entries = [
        _fake_entry("page02_right",
                    manual="samples/page02_right_manual.csv"),  # レビュー済み
        _fake_entry("page03_left", flags=7),                    # レビュー待ち
        _fake_entry("page04_right", ocr_at=None, flags=None),   # 未OCR → 出さない
    ]
    html_text = rs.render_index(entries, TOKEN)
    assert "レビュー待ち（1）" in html_text
    assert "レビュー済み（再閲覧・1）" in html_text
    assert f'href="/t/{TOKEN}/review/page03_left"' in html_text
    assert f'href="/t/{TOKEN}/review/page02_right"' in html_text
    assert "page04_right" not in html_text
    assert "フラグ 7 件" in html_text
    # スマホ向け viewport が入っている
    assert '<meta name="viewport"' in html_text


# ---------------------------------------------------------------------------
# ループバック結合（実マニフェスト・実画像は使わない）
# ---------------------------------------------------------------------------

def _start_server(entries, root):
    server = rs.ReviewServer(("127.0.0.1", 0), TOKEN, root=root,
                             manifest_loader=lambda: entries)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def _get_status(url):
    try:
        with urllib.request.urlopen(url) as res:
            return res.status, res.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def test_server_loopback_get_and_post():
    root = _tmp_root()
    entries = [_fake_entry("page02_right")]
    server, base = _start_server(entries, root)
    try:
        # 正しいトークンの一覧 → 200
        status, body = _get_status(f"{base}/t/{TOKEN}/")
        assert status == 200
        assert "page02_right" in body

        # 誤トークン・トークン無し → 404
        assert _get_status(f"{base}/t/wrong/")[0] == 404
        assert _get_status(f"{base}/")[0] == 404

        # 保存 POST → samples/ に書かれる
        req = urllib.request.Request(
            f"{base}/t/{TOKEN}/save/page02_right", data=_payload(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req) as res:
            assert res.status == 200
            result = json.loads(res.read().decode("utf-8"))
        assert result["ok"] is True
        assert (root / "samples" / "page02_right_manual.csv").exists()

        # マニフェストに無いページへの保存 → 404
        req = urllib.request.Request(
            f"{base}/t/{TOKEN}/save/page99_left", data=_payload(),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            urllib.request.urlopen(req)
            raise AssertionError("404 になるべき")
        except urllib.error.HTTPError as e:
            assert e.code == 404

        # 壊れたJSON → 400
        req = urllib.request.Request(
            f"{base}/t/{TOKEN}/save/page02_right", data=b"broken",
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            urllib.request.urlopen(req)
            raise AssertionError("400 になるべき")
        except urllib.error.HTTPError as e:
            assert e.code == 400
    finally:
        server.shutdown()
        server.server_close()


def test_pilot_gt_routes_and_paths(tmp_path=None):
    """3巻実証の正解データ作り（/pgt）: ページIDの検証と保存先・gt_path の対応。"""
    import tempfile
    from pathlib import Path
    from tools import pilot_gt as pg
    from src.entity.pipeline import gt_path
    from src.volumes import load_volumes
    assert rs.route("/t/tok/pgt", "tok") == ("pgt", None)
    assert rs.route("/t/tok/pgt/review/s07s_0121_right", "tok") == ("pgt_review", "s07s_0121_right")
    assert rs.route("/t/tok/pgt/save/s07a_0120_left", "tok") == ("pgt_save", "s07a_0120_left")
    assert rs.route("/t/tok/pgt/review/..%2Fx", "tok") is None
    assert rs.route("/t/tok/pgt/save/page02_right", "tok") is None
    root = Path(tmp_path or tempfile.mkdtemp())
    vol = load_volumes()["s07s"]
    assert gt_path(root / "samples", vol, 121, "right") is None
    r1 = pg.save(root, "s07s_0121_right", "column_index,uma_mei\r\n0,イチ\r\n")
    assert r1["path"].replace("\\", "/") == "samples/pilot/s07s_0121_right_manual.csv"
    assert gt_path(root / "samples", vol, 121, "right") == root / r1["path"]
    pg.save(root, "s07s_0121_right", "column_index,uma_mei\r\n0,イチニ\r\n")
    assert len(list((root / "samples" / "pilot" / "backup").iterdir())) == 1
    try:
        pg.save(root, "../evil", "a\r\n")
        assert False, "不正なページIDを受け付けた"
    except ValueError:
        pass
