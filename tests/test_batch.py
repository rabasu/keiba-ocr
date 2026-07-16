"""tools/batch.py のテスト（ネットワーク・APIを呼ばない純粋部分のみ）。"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools import batch  # noqa: E402


# ---------------------------------------------------------------------------
# コマ↔誌面ページの対応則（§3.8: コマ111 = page02右/page03左、以降+2）
# ---------------------------------------------------------------------------

def test_koma_to_page_no():
    assert batch.koma_to_page_no(111, "right") == 2
    assert batch.koma_to_page_no(111, "left") == 3
    assert batch.koma_to_page_no(112, "right") == 4
    assert batch.koma_to_page_no(112, "left") == 5
    assert batch.koma_to_page_no(120, "right") == 20


def test_page_id_of():
    assert batch.page_id_of(111, "right") == "page02_right"
    assert batch.page_id_of(113, "left") == "page07_left"


def test_new_entry_paths_are_posix_relative():
    e = batch.new_entry(113, "right")
    assert e["page_id"] == "page06_right"
    assert e["image"] == "samples/1031742_0113.jpg"
    assert e["csv"] == "output/page06_right.csv"
    assert "\\" not in e["image"] + e["csv"]
    assert e["ocr_at"] is None and e["manual_csv"] is None


def test_wave_of():
    # Wave 0 = 手作業期の koma 111/112、以降5コマずつ
    assert batch.wave_of(111) == 0
    assert batch.wave_of(112) == 0
    assert batch.wave_of(113) == 1
    assert batch.wave_of(117) == 1
    assert batch.wave_of(118) == 2


# ---------------------------------------------------------------------------
# 終端の自動検出の判定
# ---------------------------------------------------------------------------

def test_classify_layout_ok():
    ok, reason = batch.classify_layout(12, None)
    assert ok and "12" in reason


def test_classify_layout_bad_column_count():
    ok, reason = batch.classify_layout(4, None)
    assert not ok and "4" in reason
    ok, _ = batch.classify_layout(30, None)
    assert not ok


def test_classify_layout_error():
    ok, reason = batch.classify_layout(None, "ValueError: 見出しが検出できない")
    assert not ok and "ValueError" in reason


# ---------------------------------------------------------------------------
# pipeline_fingerprint（内容が同じ→同値、変わる→変化）
# ---------------------------------------------------------------------------

def _make_fp_root(tmp: Path, salt: str = "") -> Path:
    for rel in batch.FINGERPRINT_FILES:
        p = tmp / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"content of {rel}{salt}", encoding="utf-8")
    return tmp


def test_pipeline_fingerprint_stable_and_sensitive():
    with tempfile.TemporaryDirectory() as d:
        root = _make_fp_root(Path(d))
        fp1 = batch.pipeline_fingerprint(root)
        fp2 = batch.pipeline_fingerprint(root)
        assert fp1 == fp2 and len(fp1) == 8
        (root / batch.FINGERPRINT_FILES[0]).write_text("changed", encoding="utf-8")
        assert batch.pipeline_fingerprint(root) != fp1


# ---------------------------------------------------------------------------
# マニフェストの読み書き・レビュー済み判定・既存CSVの選択
# ---------------------------------------------------------------------------

def test_manifest_roundtrip_sorted():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "manifest.json"
        entries = [batch.new_entry(112, "left"), batch.new_entry(111, "right"),
                   batch.new_entry(111, "left")]
        batch.save_manifest(entries, path)
        loaded = batch.load_manifest(path)
        # (koma昇順, 右→左) に並ぶ = 資料の読み順
        assert [e["page_id"] for e in loaded] == [
            "page02_right", "page03_left", "page05_left"]


def test_load_manifest_missing_returns_empty():
    assert batch.load_manifest(Path("no/such/manifest.json")) == []


def test_refresh_manual_status():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "samples").mkdir()
        (root / "samples/page02_right_manual.csv").write_text("x", encoding="utf-8")
        entries = [batch.new_entry(111, "right"), batch.new_entry(111, "left")]
        batch.refresh_manual_status(entries, root)
        assert entries[0]["manual_csv"] == "samples/page02_right_manual.csv"
        assert entries[1]["manual_csv"] is None


def test_pick_existing_csv_prefers_latest_generation():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        out = root / "output"
        out.mkdir()
        # 無印（旧列方式の残骸）より世代付きの最大を優先する
        for name in ("page02_right.csv", "page02_right_cells.csv",
                     "page02_right_cells3.csv"):
            (out / name).write_text("x", encoding="utf-8")
        assert (batch._pick_existing_csv("page02_right", root)
                == "output/page02_right_cells3.csv")
        (out / "page04_right.csv").write_text("x", encoding="utf-8")
        assert batch._pick_existing_csv("page04_right", root) == "output/page04_right.csv"
        assert batch._pick_existing_csv("page99_left", root) is None


def test_bootstrap_manifest():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "samples").mkdir()
        (root / "output").mkdir()
        # koma111: 画像+CSV+manual、koma112: CSVのみ、koma113以降: なし
        (root / "samples/1031742_0111.jpg").write_bytes(b"\xff\xd8")
        (root / "output/page02_right_cells4.csv").write_text("x", encoding="utf-8")
        (root / "samples/page02_right_manual.csv").write_text("x", encoding="utf-8")
        (root / "output/page04_right.csv").write_text("x", encoding="utf-8")
        entries = batch.bootstrap_manifest(root)
        ids = [e["page_id"] for e in entries]
        assert ids == ["page02_right", "page03_left", "page04_right", "page05_left"]
        e02 = batch.find_entry(entries, "page02_right")
        assert e02["csv"] == "output/page02_right_cells4.csv"
        assert e02["ocr_at"] == "(bootstrap)"
        assert e02["manual_csv"] == "samples/page02_right_manual.csv"
        # CSVが無い左ページは未OCR扱いで登録される
        e03 = batch.find_entry(entries, "page03_left")
        assert e03["ocr_at"] is None
        # koma113 は何も無いので登録されない
        assert batch.find_entry(entries, "page06_right") is None


def test_next_komas_and_pending():
    assert batch._next_komas([], 3) == [111, 112, 113]
    entries = [batch.new_entry(111, "right"), batch.new_entry(112, "left")]
    assert batch._next_komas(entries, 5) == [113, 114, 115, 116, 117]

    entries[0]["ocr_at"] = "2026-07-14T00:00:00"
    entries[0]["manual_csv"] = None
    entries[1]["ocr_at"] = "2026-07-14T00:00:00"
    entries[1]["manual_csv"] = "samples/page05_left_manual.csv"
    assert [e["page_id"] for e in batch.pending_entries(entries)] == ["page02_right"]


def test_manifest_json_is_utf8_readable():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "manifest.json"
        batch.save_manifest([batch.new_entry(111, "right")], path)
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data[0]["koma"] == 111
