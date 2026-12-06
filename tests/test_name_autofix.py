"""
tools/name_autofix.py の単体テスト（既存テストと同じ関数スタイル）。

replay 自動修正の安全性（本体キー・ゲート3条件・外科的置換・可逆ログ）を
合成データで検証する。値はすべて実データの誤読例（ロイチユール/ロイヂユール・
第二ラピア/第二ラピアス・ボ↔ポ）から取っている。

実行方法:
    python -c "import sys; sys.path.insert(0,'.'); from tests import test_name_autofix as t; [getattr(t,n)() or print(n,'OK') for n in dir(t) if n.startswith('test_')]"
"""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools import name_autofix as af  # noqa: E402
from tools import name_dict as nd  # noqa: E402

VOCAB = nd.load_breed_vocab()


# ---------------------------------------------------------------------------
# 本体キー（prefix-only）
# ---------------------------------------------------------------------------

def test_body_strips_lead_number_only():
    # 前置「第N」は個体番号なので本体キーから外す
    assert af._body("第二ラピアス") == "ラピアス"
    assert af._body("第四十一インタグリオー") == "インタグリオー"
    # 末尾の漢数字「一」（長音ーの誤読が多い）は剥がさない＝本体に残す
    assert af._body("ロイチユ一ル") == "ロイチユ一ル"
    assert af._body("ラシカツタ一") == "ラシカツタ一"
    # 後置ノN の個体番号は本体に残す（取りこぼす＝人手レビューに残す＝安全側）
    assert af._body("ギドラン四〇ノ七") == "ギドラン四〇ノ七"


def test_reconstruct_keeps_lead_prefix():
    # 本体だけ直し、前置「第N」はそのまま再付与する
    assert af._reconstruct("第二ラピア", "ラピアス", af._body) == "第二ラピアス"
    assert af._reconstruct("ロイチユ一ル", "ロイヂユール", af._body) == "ロイヂユール"


# ---------------------------------------------------------------------------
# 台帳・ゲート
# ---------------------------------------------------------------------------

def _pages_from(spec):
    """spec: [(pid, [(col, {field: (ocr, correct)})])] から _load_pages 相当の
    (pid, ocr_by_col, man_rows) 列を作る（ファイルを介さない）。"""
    pages = []
    for pid, cols in spec:
        ocr_by_col, man_rows = {}, []
        for col, fields in cols:
            orow = {"column_index": str(col)}
            mrow = {"column_index": str(col)}
            for fld, (o, m) in fields.items():
                orow[fld] = o
                mrow[fld] = m
            ocr_by_col[str(col)] = orow
            man_rows.append(mrow)
        pages.append((pid, ocr_by_col, man_rows))
    return pages


def test_build_ledger_counts_page_support():
    # 同じ誤読→修正が2ページで観測されれば support=2
    pages = _pages_from([
        ("p1", [(0, {"chichi_uma": ("ロイチユール", "ロイヂユール")})]),
        ("p2", [(0, {"chichi_uma": ("ロイチユール", "ロイヂユール")})]),
    ])
    ledger = af.build_ledger(pages, VOCAB)
    assert ledger["ロイチユール"]["ロイヂユール"] == 2


def test_ledger_ignores_number_only_difference():
    # 番号だけ違う別個体（第一/第二）は本体が同じ＝台帳に入らない
    pages = _pages_from([
        ("p1", [(0, {"chichi_uma": ("第一ラピアス", "第二ラピアス")})]),
    ])
    ledger = af.build_ledger(pages, VOCAB)
    assert "ラピアス" not in ledger  # 本体一致（ラピアス→ラピアス）は誤読でない


def test_replay_lookup_gates():
    ledger = {"ロイチユール": Counter({"ロイヂユール": 2})}
    corpus = {"ロイヂユール"}
    # (a) コーパスにある正しい本体は直さない
    assert af.replay_lookup("ロイヂユール", ledger, corpus, 2) is None
    # (b)(c) コーパス外・台帳一致・support充足 → 修正先を返す
    assert af.replay_lookup("ロイチユール", ledger, corpus, 2) == "ロイヂユール"
    # support 閾値未満は発火しない
    assert af.replay_lookup("ロイチユール", ledger, corpus, 3) is None
    # 台帳に無い本体は None
    assert af.replay_lookup("ミラクル", ledger, corpus, 2) is None


def test_replay_lookup_ambiguous_target_blocked():
    # 同一本体誤読に support充足の修正先が2つ＝一意でない → 発火しない
    ledger = {"アイ": Counter({"アイウ": 2, "アイエ": 2})}
    assert af.replay_lookup("アイ", ledger, set(), 2) is None


def test_support1_ndl_gate_applies_when_ndl_agrees():
    # support==1（台帳に1回だけ）でも NDL の読みが修正後名に一致すれば救済（要確認）
    ledger = {"ミラク": Counter({"ミラクル": 1})}
    # NDLなし → 発火しない（support<2）
    new0, c0 = af.correct_cell("サラ、ミラク", "chichi_uma", VOCAB,
                               ledger, set(), 2)
    assert new0 == "サラ、ミラク" and c0 == []
    # NDLが「ミラクル」と一致 → 救済して適用（tier=review・ndl_gated）
    new, c = af.correct_cell("サラ、ミラク", "chichi_uma", VOCAB, ledger, set(),
                             2, ndl_text="サラ、ミラクル")
    assert new == "サラ、ミラクル" and len(c) == 1
    assert c[0]["tier"] == "review" and c[0]["ndl_gated"] is True


def test_support1_ndl_gate_blocks_when_ndl_differs():
    # NDL が別の値（番号違い別個体など）→ support==1 は救済しない
    ledger = {"ミラク": Counter({"ミラクル": 1})}
    new, c = af.correct_cell("サラ、ミラク", "chichi_uma", VOCAB, ledger, set(),
                             2, ndl_text="サラ、ミラクス")
    assert new == "サラ、ミラク" and c == []


# ---------------------------------------------------------------------------
# セル修正（外科的置換・種類/／保持）
# ---------------------------------------------------------------------------

def test_correct_cell_preserves_breed_token():
    ledger = {"ロイチユール": Counter({"ロイヂユール": 2})}
    corpus = {"ロイヂユール"}
    new, corr = af.correct_cell("サラ、ロイチユール", "chichi_uma", VOCAB,
                                ledger, corpus, 2)
    assert new == "サラ、ロイヂユール"       # 種類トークン「サラ、」を保つ
    assert len(corr) == 1
    assert corr[0]["from"] == "ロイチユール" and corr[0]["to"] == "ロイヂユール"
    assert corr[0]["support"] == 2


def test_correct_cell_sire_only_skips_mother_of_dam():
    # include_mares=False では母ノ父母の先頭（母の父＝種牡馬）だけ対象・母の母は触らない
    ledger = {"ロイチユール": Counter({"ロイヂユール": 2})}
    new, corr = af.correct_cell("サラ、ロイチユール／サラ、ロイチユール",
                                "haha_no_fubo", VOCAB, ledger, set(), 2,
                                include_mares=False)
    assert new == "サラ、ロイヂユール／サラ、ロイチユール"
    assert len(corr) == 1 and corr[0]["entry_index"] == 0


def test_correct_cell_includes_mares_by_default():
    # 既定は牝馬（母馬・母の母）も対象（確定誤読なら牝馬込みでも安全。2026-07-25）
    ledger = {"ロイチユール": Counter({"ロイヂユール": 2})}
    new, corr = af.correct_cell("サラ、ロイチユール", "haha_uma", VOCAB,
                                ledger, set(), 2)
    assert new == "サラ、ロイヂユール" and len(corr) == 1
    # include_mares=False なら母馬は対象外（種牡馬のみに絞る場合）
    new2, corr2 = af.correct_cell("サラ、ロイチユール", "haha_uma", VOCAB,
                                  ledger, set(), 2, include_mares=False)
    assert new2 == "サラ、ロイチユール" and corr2 == []


def test_correct_cell_mother_of_dam_targeted():
    # 母ノ父母の2番目（母の母＝牝馬）も既定で対象
    ledger = {"ロイチユール": Counter({"ロイヂユール": 2})}
    new, corr = af.correct_cell("サラ、ガロン／サラ、ロイチユール",
                                "haha_no_fubo", VOCAB, ledger, set(), 2)
    assert new == "サラ、ガロン／サラ、ロイヂユール"
    assert len(corr) == 1 and corr[0]["entry_index"] == 1


def test_wildcard_body_not_replayed():
    # [不明]（〓）を含む本体は確定 replay の対象外（穴埋めは NDL ゲート付き別パス）
    ledger = {"不〓": Counter({"不詳": 3})}
    assert af.replay_lookup("不〓", ledger, set(), 2) is None
    new, corr = af.correct_cell("内洋、不[不明]", "chichi_uma", VOCAB,
                                ledger, set(), 2)
    assert new == "内洋、不[不明]" and corr == []


def test_build_ledger_skips_wildcard():
    # 本体に〓を含む観測は台帳に積まない
    pages = _pages_from([
        ("p1", [(0, {"chichi_uma": ("不[不明]", "不詳")})]),
        ("p2", [(0, {"chichi_uma": ("不[不明]", "不詳")})]),
    ])
    ledger = af.build_ledger(pages, VOCAB, include_mares=True)
    assert "不〓" not in ledger


def test_correct_cell_no_change_when_not_in_ledger():
    new, corr = af.correct_cell("サラ、ミラクル", "chichi_uma", VOCAB,
                                {}, set(), 2)
    assert new == "サラ、ミラクル" and corr == []


# ---------------------------------------------------------------------------
# 改行欠損の相方修復（母ノ父母の合流。ユーザー指摘 2026-07-27）
# ---------------------------------------------------------------------------

def test_leak_repair_removes_head_fragment():
    # 母の父を append 復元（ポートランド→ポートランドベー）した欠損「ベー」が
    # 母の母の頭に紛れ込んでいたら除く（ベーセントマリヤ→セントマリヤ）
    ledger = {"ポートランド": Counter({"ポートランドベー": 4})}
    new, corr = af.correct_cell("サラ、ポートランド／濠洋、ベーセントマリヤ",
                                "haha_no_fubo", VOCAB, ledger,
                                {"ポートランドベー"}, 2)
    assert new == "サラ、ポートランドベー／濠洋、セントマリヤ"
    rep = [c for c in corr if c.get("leak_repair")]
    assert len(rep) == 1 and rep[0]["entry_index"] == 1
    assert rep[0]["from"] == "ベーセントマリヤ" and rep[0]["to"] == "セントマリヤ"


def test_leak_repair_removes_tail_fragment():
    ledger = {"ポートランド": Counter({"ポートランドベー": 4})}
    new, corr = af.correct_cell("サラ、ポートランド／濠洋、セントマリヤベー",
                                "haha_no_fubo", VOCAB, ledger,
                                {"ポートランドベー"}, 2)
    assert new == "サラ、ポートランドベー／濠洋、セントマリヤ"


def test_leak_repair_only_haha_no_fubo():
    # 父馬は単一エントリで相方が無い＝leak修復は起きない（そもそも1エントリ）
    ledger = {"ポートランド": Counter({"ポートランドベー": 4})}
    new, corr = af.correct_cell("サラ、ポートランド", "chichi_uma", VOCAB,
                                ledger, {"ポートランドベー"}, 2)
    assert new == "サラ、ポートランドベー"
    assert not any(c.get("leak_repair") for c in corr)


def test_leak_repair_skips_single_char_fragment():
    # 欠損が1字（長音ー）＝母の母の末尾に正当に現れうるので除去しない
    ledger = {"キングスタ": Counter({"キングスター": 4})}
    new, corr = af.correct_cell("サラ、キングスタ／濠洋、セントー",
                                "haha_no_fubo", VOCAB, ledger,
                                {"キングスター"}, 2)
    assert new == "サラ、キングスター／濠洋、セントー"  # 母の母は不変
    assert not any(c.get("leak_repair") for c in corr)


def test_leak_repair_skips_when_no_match():
    # 母の母が欠損部分で始まらない/終わらない → 触らない
    ledger = {"ポートランド": Counter({"ポートランドベー": 4})}
    new, corr = af.correct_cell("サラ、ポートランド／濠洋、セントマリヤ",
                                "haha_no_fubo", VOCAB, ledger,
                                {"ポートランドベー"}, 2)
    assert new == "サラ、ポートランドベー／濠洋、セントマリヤ"
    assert not any(c.get("leak_repair") for c in corr)


# ---------------------------------------------------------------------------
# 可逆・全ログ（オーバーレイ／撤回）
# ---------------------------------------------------------------------------

def test_effective_value_overlay_and_from_guard():
    log = [{
        "page_id": "p1", "column_index": "0", "field": "chichi_uma",
        "entry_index": "0", "from": "ロイチユール", "to": "ロイヂユール",
        "support": "2", "date": "2026-07-25", "status": "applied",
    }]
    idx = af._log_index(log)
    # from が現OCR値と一致 → オーバーレイ適用
    val, applied = af.effective_value("サラ、ロイチユール", "p1", "0",
                                      "chichi_uma", VOCAB, idx)
    assert val == "サラ、ロイヂユール" and len(applied) == 1
    # 再OCRで値が変わり from と食い違う → 古い修正は貼らない（安全）
    val2, applied2 = af.effective_value("サラ、ベツプ", "p1", "0",
                                        "chichi_uma", VOCAB, idx)
    assert val2 == "サラ、ベツプ" and applied2 == []


def test_reverted_row_not_applied():
    log = [{
        "page_id": "p1", "column_index": "0", "field": "chichi_uma",
        "entry_index": "0", "from": "ロイチユール", "to": "ロイヂユール",
        "support": "2", "date": "2026-07-25", "status": "reverted",
    }]
    idx = af._log_index(log)
    val, applied = af.effective_value("サラ、ロイチユール", "p1", "0",
                                      "chichi_uma", VOCAB, idx)
    assert val == "サラ、ロイチユール" and applied == []


def test_merge_log_roundtrip(tmp_path=None):
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "log.csv"
        row = {
            "page_id": "p9", "column_index": "1", "field": "chichi_uma",
            "entry_index": "0", "from": "アイ", "to": "アイウ",
            "body_from": "アイ", "body_to": "アイウ", "support": 2,
            "date": "2026-07-25", "status": "applied",
        }
        af.merge_log([row], p)
        log = af.load_log(p)
        assert len(log) == 1 and log[0]["to"] == "アイウ"
        # 同一キーの upsert は置換（重複しない）
        row2 = dict(row, to="アイエ")
        af.merge_log([row2], p)
        log2 = af.load_log(p)
        assert len(log2) == 1 and log2[0]["to"] == "アイエ"


# ---------------------------------------------------------------------------
# NDL一致ゲート付き [不明] 穴埋め
# ---------------------------------------------------------------------------

def test_ndl_fill_all_gates_pass():
    # OCR[イ〓ア]（[不明]含む）を NDL[イボア]（コーパス既知）で穴埋め
    cf = Counter({"イボア": 25})
    new, fills = af.ndl_fill_cell("サラ、イ[不明]ア", "haha_no_fubo", VOCAB,
                                  "サラ、イボア", cf)
    assert new == "サラ、イボア" and len(fills) == 1
    assert fills[0]["to"] == "イボア" and fills[0]["tier"] == "ndlfill"


def test_ndl_fill_rejects_when_ndl_also_unreadable():
    cf = Counter({"イボア": 25})
    new, fills = af.ndl_fill_cell("サラ、イ[不明]ア", "haha_no_fubo", VOCAB,
                                  "サラ、イ[不明]ア", cf)
    assert new == "サラ、イ[不明]ア" and fills == []


def test_ndl_fill_rejects_non_subsequence():
    # NDL が別名（読めた字 花浦 が NDL[花園] の部分列でない）→ 穴埋めしない
    cf = Counter({"花園": 5})
    new, fills = af.ndl_fill_cell("サラ、花[不明]浦", "haha_no_fubo", VOCAB,
                                  "サラ、花園", cf)
    assert new == "サラ、花[不明]浦" and fills == []


def test_ndl_fill_rejects_single_anchor():
    # 読めた字が1字（隆）＝アンカー不足で偶然一致を防ぐ → 穴埋めしない
    cf = Counter({"隆鶴": 5})
    new, fills = af.ndl_fill_cell("サラ、隆[不明]", "haha_no_fubo", VOCAB,
                                  "サラ、隆鶴", cf)
    assert new == "サラ、隆[不明]" and fills == []


def test_ndl_fill_rejects_unknown_corpus():
    # NDL 読みがコーパスに無い（幻名の疑い）→ 穴埋めしない
    new, fills = af.ndl_fill_cell("サラ、イ[不明]ア", "haha_no_fubo", VOCAB,
                                  "サラ、イボア", Counter())
    assert new == "サラ、イ[不明]ア" and fills == []


def test_ndl_fill_preserves_break():
    # 折り返し／を元エントリから復元する
    cf = Counter({"ラシカツター": 11})
    new, fills = af.ndl_fill_cell("サラ、ラシカツタ[不明]", "chichi_uma", VOCAB,
                                  "サラ、ラシカツター", cf)
    assert new == "サラ、ラシカツター" and fills[0]["to"] == "ラシカツター"


if __name__ == "__main__":
    for name in sorted(n for n in dir() if n.startswith("test_")):
        globals()[name]()
        print(name, "OK")
