"""既知の馬は登録済みの値を流用する（src/entity/carry.py）。"""

from src.entity import carry
from src.entity.evaluate import Cell, NO_LOOK
from src.entity.link import RowInfo


def _row(rid, vid, year, order, **vals):
    r = RowInfo(rid, vid, year, order)
    for f, v in vals.items():
        a, b = (v, v) if isinstance(v, str) else v
        r.reads[f] = {"A": a, "B": b}
        r.raws[f] = {"A": a, "B": b}
    return r


BASE = dict(uma_mei="イワイ", nenrei="四", sei="牝", haha_uma="雑、春風", chichi_uma="サラ、ガロン")


def _later(**kw):
    d = dict(BASE, nenrei="五")
    d.update(kw)
    return _row("v2:1", "v2", 7, 2, **d)


def test_strict_link_accepts_same_horse():
    e = _row("v1:1", "v1", 6, 1, **BASE)
    assert carry.strict_link(e, _later()) == (True, "")
    # 読み手の癖（濁点）だけの1字違いは許す
    assert carry.strict_link(e, _later(uma_mei="イワイ"))[0]
    # 牡 → 騸 は許す
    e2 = _row("v1:2", "v1", 6, 1, **dict(BASE, sei="牡"))
    assert carry.strict_link(e2, _later(sei="騸"))[0]
    # 時間を遡る巻を後から処理しても、牡→騸 の向きは季の順で決める
    old = _row("v0:1", "v0", 5, 0, **dict(BASE, nenrei="三", sei="騸"))
    assert not carry.strict_link(e2, old)[0]
    young = _row("v0:2", "v0", 5, 0, **dict(BASE, nenrei="三", sei="牡"))
    e3 = _row("v1:3", "v1", 6, 1, **dict(BASE, sei="騸"))
    assert carry.strict_link(e3, young)[0]


def test_strict_link_rejects_full_sibling():
    """全兄弟（母・父が同じ）は生年と性でしか分けられない（実例 イワイ／イセイ）。"""
    e = _row("v1:1", "v1", 6, 1, **BASE)
    assert carry.strict_link(e, _later(uma_mei="イセイ", nenrei="四", sei="牡")) == (False, "馬名")
    assert carry.strict_link(e, _later(nenrei="四")) == (False, "生年")     # ±1 も許さない
    assert carry.strict_link(e, _later(sei="牡")) == (False, "性")
    assert carry.strict_link(e, _later(haha_uma="雑、秋菊")) == (False, "母馬")


def test_strict_link_name_needs_quirk_explanation():
    e = _row("v1:1", "v1", 6, 1, **dict(BASE, uma_mei="イヅ"))
    assert carry.strict_link(e, _later(uma_mei="イツ"))[0]          # 濁点だけの違い
    assert not carry.strict_link(e, _later(uma_mei="イセ"))[0]      # 別の字


def test_reader_quirk_is_directional():
    assert carry.reader_quirk("イツ", "イヅ")                       # 濁点を落とした
    assert carry.reader_quirk("キリーグレ", "キリーグレー")          # 長音を落とした
    assert not carry.reader_quirk("スクヱーア", "スクエーア")       # 印が多い＝印字の違い
    assert not carry.reader_quirk("館", "舘")


def _cells(rows, fields, values, stage="確定"):
    out = {}
    for r in rows:
        for f in fields:
            a, b = values[(r.row_id, f)]
            out[(r.row_id, f)] = Cell(r.vid, r.row_id, f, stage if a == b else "要確認",
                                      a if a == b else b, a, b)
    return out


def test_carry_stages_rules_and_human_override():
    r1 = _row("v1:1", "v1", 6, 1, **BASE)
    r2 = _later()
    r3 = _row("v3:1", "v3", 7, 3, **dict(BASE, nenrei="五"))
    horse = {"v1:1": "h", "v2:1": "h", "v3:1": "h"}
    fields = ["sanchi", "haha_no_fubo", "chichi_uma"]
    vals = {
        ("v1:1", "sanchi"): ("日高", "日高"),
        ("v1:1", "haha_no_fubo"): ("黒雲", "黒雲"),          # 両方が同じ誤読（人は見ない）
        ("v1:1", "chichi_uma"): ("ガロン", "ガロン"),
        ("v2:1", "sanchi"): ("北海道", "北海道"),            # A=B で登録と違う → 流用＋注記
        ("v2:1", "haha_no_fubo"): ("黒鷹", "黒雪"),          # 母ノ父母は一致しなければ人
        ("v2:1", "chichi_uma"): ("ガロソ", "ガロン"),        # 片方が登録と一致 → 流用
        ("v3:1", "sanchi"): ("日高", "日高"),
        ("v3:1", "haha_no_fubo"): ("黒鷹", "黒雲"),          # v2 で人が見た値で上書き済み
        ("v3:1", "chichi_uma"): ("ガロン", "ガロン"),
    }
    base = _cells([r1, r2, r3], fields, vals)
    human = {("v2:1", "haha_no_fubo"): "黒鷹"}
    out = carry.carry_stages([r1, r2, r3], horse, fields, base, ["v1", "v2", "v3"], NO_LOOK, human)
    assert not out[("v1:1", "sanchi")].known
    c = out[("v2:1", "sanchi")]
    assert (c.stage, c.value, c.looked, c.note) == ("流用", "日高", False, "北海道")
    c = out[("v2:1", "haha_no_fubo")]
    assert (c.stage, c.looked) == ("登録と違う", True)
    assert out[("v2:1", "chichi_uma")].stage == "流用"
    c = out[("v3:1", "haha_no_fubo")]
    assert (c.stage, c.value, c.looked, c.reg, c.reg_human) == ("流用", "黒鷹", False, "黒鷹", True)


def test_carry_skips_name_with_note():
    r1 = _row("v1:1", "v1", 6, 1, **BASE)
    r2 = _later(uma_mei=("イワイ", "イワイ（舊名ハル）"))
    vals = {("v1:1", "uma_mei"): ("イワイ", "イワイ"),
            ("v2:1", "uma_mei"): ("イワイ", "イワイ（舊名ハル）")}
    base = _cells([r1, r2], ["uma_mei"], vals)
    out = carry.carry_stages([r1, r2], {"v1:1": "h", "v2:1": "h"}, ["uma_mei"], base,
                             ["v1", "v2"], NO_LOOK, {})
    assert out[("v2:1", "uma_mei")].stage == "要確認"


def test_name_note_is_ignored_for_linking_and_ketsuryou_is_evidence():
    from src.entity.textutil import ketsuryou, split_name_note
    assert split_name_note("イチフク（三九・一）") == ("イチフク", ["三九・一"])
    assert split_name_note("イチサカエ（二五・〇")[0] == "イチサカエ"       # 閉じ括弧の欠け
    assert ketsuryou(split_name_note("イチフジ（舊名マイアミー）")[1]) is None
    e = _row("v1:1", "v1", 6, 1, **dict(BASE, uma_mei="イワイ"))
    assert carry.strict_link(e, _later(uma_mei="イワイ（三九・一）"))[0]
    e2 = _row("v1:2", "v1", 6, 1, **dict(BASE, uma_mei="イワイ（二五・〇）"))
    assert carry.strict_link(e2, _later(uma_mei="イワイ（三九・一）")) == (False, "血量")
    from src.entity.link import score_pair
    s = score_pair(e2, _later(uma_mei="イワイ（二五・〇）"))
    assert s is not None and s[3]["ketsuryou"] == 1.0 and s[3]["name"] == 3.0


def test_dam_note_is_ignored_for_linking():
    """昭和8秋以降は母馬にも「（舊名フリーン）」のような注記が付く（実例 イワウメ）。"""
    e = _row("v1:1", "v1", 6, 1, **BASE)
    assert carry.strict_link(e, _later(haha_uma="雑、春風（舊名フリーン）"))[0]


def test_value_with_note_is_not_carried():
    """この行か登録値のどちらかに括弧書きがある欄は流用しない（印字から離れるため）。"""
    for v1, v2 in (("雑、春風", "雑、春風（舊名フリーン）"),      # この行に注記
                   ("雑、春風（舊名フリーン）", "雑、春雨")):       # 登録値に注記
        r1 = _row("v1:1", "v1", 6, 1, **dict(BASE, haha_uma=v1))
        r2 = _later(haha_uma=v2)
        base = _cells([r1, r2], ["haha_uma"], {("v1:1", "haha_uma"): (v1, v1),
                                               ("v2:1", "haha_uma"): (v2, v2)})
        out = carry.carry_stages([r1, r2], {"v1:1": "h", "v2:1": "h"}, ["haha_uma"],
                                 base, ["v1", "v2"], NO_LOOK, {})
        c = out[("v2:1", "haha_uma")]
        assert c.reg == "" and c.value == v2


def test_local_racing_mark_is_ignored_for_linking():
    """昭和12春の「△」（地方競馬に出馬登録した古馬の印）は照合では外し、流用もしない。"""
    from src.entity.textutil import split_name_note
    assert split_name_note("△イワヲ") == ("イワヲ", ["△"])
    assert split_name_note("△イチフク（三九・一）") == ("イチフク", ["△", "三九・一"])
    e = _row("v1:1", "v1", 6, 1, **BASE)
    assert carry.strict_link(e, _later(uma_mei="△イワイ"))[0]
    r2 = _later(uma_mei="△イワイ")
    base = _cells([e, r2], ["uma_mei"], {("v1:1", "uma_mei"): ("イワイ", "イワイ"),
                                         ("v2:1", "uma_mei"): ("△イワイ", "△イワイ")})
    out = carry.carry_stages([e, r2], {"v1:1": "h", "v2:1": "h"}, ["uma_mei"], base,
                             ["v1", "v2"], NO_LOOK, {})
    assert out[("v2:1", "uma_mei")].reg == ""


def test_prefer_a_name_mark():
    from src.entity.crossvol import prefer_a_name_mark
    assert prefer_a_name_mark("△イクラ", "イクラ")          # B が印を落とす
    assert prefer_a_name_mark("△イクラ", "ムイクラ")        # B が印を別の1字に読む
    assert not prefer_a_name_mark("△イクラ", "イクヲ")      # 印より後ろが違う
    assert not prefer_a_name_mark("イクラ", "ムイクラ")      # A に印が無い
    assert not prefer_a_name_mark("△イクラ", "△イクラ")


def test_name_mark_only_counts_as_agreement():
    from src.entity.crossvol import name_mark_only
    from src.entity.evaluate import row_stages
    from src.entity.ledger import Ledger
    assert name_mark_only("△イワテフジ", "イワテフジ") == "△イワテフジ"   # B が△を落とす
    assert name_mark_only("イワテフジ", "△イワテフジ") == "△イワテフジ"   # A が△を落とす
    assert name_mark_only("△イワテフジ", "ムイワテフジ") is None          # 誤読は従来の「読み手の癖」
    assert name_mark_only("△イワテフジ", "イワテフヂ") is None
    # 台帳に△なしの値があっても、△の付いた方で確定する（12春 コマ152 左 イワテフジ）
    r = _row("s12s:1", "s12s", 12, 1, uma_mei=("△イワテフジ", "イワテフジ"))
    led = Ledger()
    led.add("uma_mei", "イワテフジ")
    for ledger in (None, led):
        c = row_stages([r], {"s12s:1": "h1"}, ["uma_mei"], ledger)[("s12s:1", "uma_mei")]
        assert (c.stage, c.value, c.raw) == ("確定", "△イワテフジ", "△イワテフジ")
    r = _row("s12s:2", "s12s", 12, 1, uma_mei=("イワテフジ", "△イワテフジ"))
    c = row_stages([r], {"s12s:2": "h2"}, ["uma_mei"], led)[("s12s:2", "uma_mei")]
    assert (c.stage, c.value, c.raw) == ("確定", "△イワテフジ", "△イワテフジ")


def test_name_mark_is_ignored_in_ledger_and_votes():
    from src.entity.evaluate import row_stages
    from src.entity.ledger import Ledger
    from src.entity.resolve import resolve_all
    led = Ledger()
    led.add("uma_mei", "△イワテフジ")                   # 台帳は印なしで持つ
    assert ("uma_mei", "イワテフジ") in led and ("uma_mei", "△イワテフジ") in led
    # 台帳で決まるときも、この行の印（△）は残す
    assert led.pick_raw("uma_mei", {"A": "△イワテフジ", "B": "ムイワテフジ"}) == ("△イワテフジ", "△イワテフジ")
    assert led.pick_raw("uma_mei", {"A": "イワテフジ", "B": "イワテフヂ"}) == ("イワテフジ", "イワテフジ")
    assert not led.near_fragile("uma_mei", "△イワテフジ")
    # 巻をまたいだ多数決: 馬の値は印なし、行の値は印字どおり
    r1 = _row("s08a:1", "s08a", 8, 2, uma_mei="イワテフジ")
    r2 = _row("s12s:1", "s12s", 12, 1, uma_mei="△イワテフジ")
    horse_of = {"s08a:1": "h", "s12s:1": "h"}
    res = resolve_all([r1, r2], horse_of, {"A", "B"})
    d = res.horse[("h", "uma_mei")]
    assert (d.value, d.status) == ("イワテフジ", "confirmed") and "対立" not in d.detail
    assert res.row[("s12s:1", "uma_mei")].value == "△イワテフジ"
    assert res.row[("s08a:1", "uma_mei")].value == "イワテフジ"
    # 裏付け: 他の巻の一致値と印を外して同じ読みを、この行の表記のまま採る
    r3 = _row("s12s:2", "s12s", 12, 1, uma_mei=("△イワテフジ", "△イワテフヂ"))
    c = row_stages([r1, r3], {"s08a:1": "h", "s12s:2": "h"}, ["uma_mei"])[("s12s:2", "uma_mei")]
    assert (c.stage, c.value) == ("裏付け", "△イワテフジ")


def test_breed_token_fix():
    from src.entity.crossvol import breed_token_fix as fix
    from src.entity.evaluate import row_stages
    f = "haha_no_fubo"
    assert fix("サラ、ガロン／内サラ、第六ウエツ／トセール", "ナラ、ガロン／内サラ、第六ウエツ／トセール", f) == "A"
    assert fix("豫洋、ブルダイン", "濠洋、ブルダイン", "haha_uma") == "B"
    assert fix("サラ、ガロン", "ナラ、ガロソ", f) is None          # 名前も違う
    assert fix("サラ、ガロン", "内アラ、ガロン", f) is None        # 字数が違う
    assert fix("サラ、ガロン", "アラ、ガロン", f) is None          # どちらも語彙にある
    assert fix("ナラ、ガロン／内洋、春", "サラ、ガロン／林洋、春", f) is None   # 直す側が割れる
    r = _row("s12s:1", "s12s", 12, 1, haha_no_fubo=("サラ、ガロン／内洋、春", "ナラ、ガロン／内洋、春"))
    c = row_stages([r], {"s12s:1": "h"}, [f])[("s12s:1", f)]
    assert c.stage == "確定" and c.raw == "サラ、ガロン／内洋、春"


def test_breed_token_fix_yields_to_other_volumes():
    from src.entity.evaluate import row_stages
    f = "haha_no_fubo"
    old = _row("s07a:1", "s07a", 7, 2, haha_no_fubo="サラ、イボア／濠洋、水穂")
    new = _row("s12s:1", "s12s", 12, 1, haha_no_fubo=("サラ、イボア／内洋、水穂", "サラ、イボア／※洋、水穂"))
    cells = row_stages([old, new], {"s07a:1": "h", "s12s:1": "h"}, [f])
    assert cells[("s12s:1", f)].stage == "要確認"
    assert cells[("s07a:1", f)].stage == "確定"      # 直しで決めた値は他の巻の裏付けに使わない


def test_kubun_year_after_volume_goes_to_human():
    from src.entity.evaluate import kubun_after_volume, row_stages
    assert kubun_after_volume("十三秋／札抽", 12) and not kubun_after_volume("十二秋／札抽", 12)
    assert not kubun_after_volume("呼", 12)
    f = "kubun_touroku"
    r = _row("s12s:1", "s12s", 12, 1, kubun_touroku="十三秋／札抽")
    ok = _row("s12s:2", "s12s", 12, 1, kubun_touroku="十二春／日抽")
    cells = row_stages([r, ok], {"s12s:1": "h1", "s12s:2": "h2"}, [f])
    assert cells[("s12s:1", f)].stage == "要確認"
    assert cells[("s12s:2", f)].stage == "確定"
