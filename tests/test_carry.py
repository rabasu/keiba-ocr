"""既知の馬は登録し直さない（src/entity/carry.py）。"""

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


def _run(rows, fields, vals, human=None):
    horse = {r.row_id: "h" for r in rows}
    base = _cells(rows, fields, vals)
    return carry.carry_stages(rows, horse, fields, base, [r.vid for r in rows], NO_LOOK,
                              human or {})


def test_known_horse_reference_fields_use_registered_value():
    r1 = _row("v1:1", "v1", 6, 1, **BASE)
    r2 = _later()
    r3 = _row("v3:1", "v3", 7, 3, **dict(BASE, nenrei="五"))
    fields = ["sanchi", "haha_no_fubo", "chichi_uma"]
    vals = {
        ("v1:1", "sanchi"): ("日高", "日高"),
        ("v1:1", "haha_no_fubo"): ("黒雲", "黒雲"),          # 両方が同じ誤読（人は見ない）
        ("v1:1", "chichi_uma"): ("ガロン", "ガロン"),
        ("v2:1", "sanchi"): ("北海道", "北海道"),            # A=B で登録と違う → 登録値＋注記
        ("v2:1", "haha_no_fubo"): ("黒鷹", "黒雪"),          # 登録を人が確かめていない → 見直し候補
        ("v2:1", "chichi_uma"): ("ガロソ", "ガロワ"),        # どちらも違っても登録値（人は見ない）
        ("v3:1", "sanchi"): ("日高", "日高"),
        ("v3:1", "haha_no_fubo"): ("黒鷲", "黒雲"),          # v2 で人が見た値で登録し直し済み
        ("v3:1", "chichi_uma"): ("ガロン", "ガロン"),
    }
    out = _run([r1, r2, r3], fields, vals, {("v2:1", "haha_no_fubo"): "黒鷹"})
    assert not out[("v1:1", "sanchi")].known
    c = out[("v2:1", "sanchi")]
    assert (c.stage, c.value, c.looked, c.note) == ("登録値", "日高", False, "北海道")
    c = out[("v2:1", "haha_no_fubo")]
    assert (c.stage, c.looked) == ("見直し候補", True)
    c = out[("v2:1", "chichi_uma")]
    assert (c.stage, c.value, c.looked, c.note) == ("登録値", "ガロン", False, "")
    c = out[("v3:1", "haha_no_fubo")]          # 人が確かめた登録値は、違っても見直さない
    assert (c.stage, c.value, c.looked, c.reg, c.reg_human) == ("登録値", "黒鷹", False, "黒鷹", True)


def test_known_horse_updatable_fields():
    r1 = _row("v1:1", "v1", 6, 1, **BASE)
    r2 = _later()
    fields = ["kubun_touroku", "sei", "shurui"]
    vals = {
        ("v1:1", "kubun_touroku"): ("六秋札呼", "六秋札呼"),
        ("v1:1", "sei"): ("牝", "牝"),
        ("v1:1", "shurui"): ("サラ", "サラ"),
        ("v2:1", "kubun_touroku"): ("七秋札抽", "七秋札抽"),  # どちらも違う → 更新の確認
        ("v2:1", "sei"): ("牝", "牡"),                        # 片方が一致 → 登録値
        ("v2:1", "shurui"): ("アラ", "アラ"),                 # 種類は見直し候補
    }
    out = _run([r1, r2], fields, vals)
    assert (out[("v2:1", "kubun_touroku")].stage, out[("v2:1", "kubun_touroku")].looked) == \
        ("更新の確認", True)
    assert (out[("v2:1", "sei")].stage, out[("v2:1", "sei")].value) == ("登録値", "牝")
    assert out[("v2:1", "shurui")].stage == "見直し候補"


def test_known_horse_reader_quirk_is_not_an_update():
    r1 = _row("v1:1", "v1", 6, 1, **dict(BASE, uma_mei="イヅミ"))
    r2 = _later(uma_mei="イツミ")
    out = _run([r1, r2], ["uma_mei"], {("v1:1", "uma_mei"): ("イヅミ", "イヅミ"),
                                       ("v2:1", "uma_mei"): ("イツミ", "イツミ")})
    c = out[("v2:1", "uma_mei")]
    assert (c.stage, c.value, c.looked) == ("登録値", "イヅミ", False)


def test_known_horse_age_comes_from_birth_year():
    r1 = _row("v1:1", "v1", 6, 1, **BASE)
    r2 = _row("v2:1", "v2", 10, 2, **dict(BASE, nenrei="八"))
    out = _run([r1, r2], ["nenrei"], {("v1:1", "nenrei"): ("四", "四"),
                                      ("v2:1", "nenrei"): ("三", "八")})
    c = out[("v2:1", "nenrei")]
    assert (c.stage, c.value, c.looked) == ("登録値", "八", False)


def test_known_horse_breed_token_only_goes_to_review():
    r1 = _row("v1:1", "v1", 6, 1, **BASE)
    r2 = _later()
    out = _run([r1, r2], ["haha_uma"], {("v1:1", "haha_uma"): ("濠、春風", "濠、春風"),
                                        ("v2:1", "haha_uma"): ("雑、春風", "雑、春風")})
    c = out[("v2:1", "haha_uma")]
    assert (c.stage, c.looked) == ("見直し候補", True)
    assert carry.strip_breed("濠、ヒンドスタン雑、ミス") == "ヒンドスタンミス"


def test_name_note_change_is_an_update():
    r1 = _row("v1:1", "v1", 6, 1, **BASE)
    r2 = _later(uma_mei="イワイ（舊名ハル）")
    out = _run([r1, r2], ["uma_mei"], {("v1:1", "uma_mei"): ("イワイ", "イワイ"),
                                       ("v2:1", "uma_mei"): ("イワイ（舊名ハル）", "イワイ（舊名ハル）")})
    assert out[("v2:1", "uma_mei")].stage == "更新の確認"


def test_rename_pointer_row_is_not_known():
    """「（改名 キングホース）」の行は改名後の列への案内（他の欄は空）。既知の馬として扱わない。"""
    r1 = _row("v1:1", "v1", 6, 1, **BASE)
    r2 = _later(uma_mei="イワイ（改名キングホース）")
    out = _run([r1, r2], ["uma_mei", "sanchi"],
               {("v1:1", "uma_mei"): ("イワイ", "イワイ"), ("v1:1", "sanchi"): ("日高", "日高"),
                ("v2:1", "uma_mei"): ("イワイ（改名キングホース）",) * 2,
                ("v2:1", "sanchi"): ("", "")})
    assert not out[("v2:1", "sanchi")].known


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


def test_dam_note_becomes_note():
    """母馬の括弧書き（舊名）は巻ごとに付いたり付かなかったりする。登録値を使い、注記に残す。"""
    r1 = _row("v1:1", "v1", 6, 1, **dict(BASE, haha_uma="雑、春風"))
    r2 = _later(haha_uma="雑、春風（舊名フリーン）")
    out = _run([r1, r2], ["haha_uma"], {("v1:1", "haha_uma"): ("雑、春風", "雑、春風"),
                                        ("v2:1", "haha_uma"): ("雑、春風（舊名フリーン）",) * 2})
    c = out[("v2:1", "haha_uma")]
    assert (c.value, c.note, c.looked) == ("雑、春風", "雑、春風（舊名フリーン）", False)


def test_local_racing_mark_is_ignored_for_linking():
    """昭和12春の「△」（地方競馬に出馬登録した古馬の印）は照合では外し、季ごとの印として扱う。"""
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
    c = out[("v2:1", "uma_mei")]          # A=B がそろって△を読んだ: 季の印として付ける
    assert (c.stage, c.value, c.looked) == ("登録値", "△イワイ", False)
    # A だけが△を読み、登録時に△が無い → 更新の確認（12春 イシマキザン）
    r3 = _later(uma_mei=("△イワイ（五五・九）", "イワイ"))
    out = _run([e, r3], ["uma_mei"], {("v1:1", "uma_mei"): ("イワイ", "イワイ"),
                                      ("v2:1", "uma_mei"): ("△イワイ（五五・九）", "イワイ")})
    assert out[("v2:1", "uma_mei")].stage == "更新の確認"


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


def test_dam_sire_recheck_when_registered_value_unconfirmed():
    """父馬・母馬: 登録値を人が確かめておらず、A=B で違う値が読めたら見直し候補（7春 イナズマ 大瀧→大龍）。
    人が確かめた登録値なら注記のまま。"""
    r1 = _row("v1:1", "v1", 6, 1, **dict(BASE, haha_uma="内アア、大瀧"))
    r2 = _later(haha_uma="内アア、大龍")
    vals = {("v1:1", "haha_uma"): ("内アア、大瀧", "内アア、大瀧"),
            ("v2:1", "haha_uma"): ("内アア、大龍", "内アア、大龍")}
    c = _run([r1, r2], ["haha_uma"], vals)[("v2:1", "haha_uma")]
    assert (c.stage, c.looked, c.read) == ("見直し候補", True, "内アア、大龍")
    base = _cells([r1, r2], ["haha_uma"], vals)
    base[("v1:1", "haha_uma")].stage = "要確認"          # 初回に人が見た
    out = carry.carry_stages([r1, r2], {"v1:1": "h", "v2:1": "h"}, ["haha_uma"], base,
                             ["v1", "v2"], NO_LOOK, {("v1:1", "haha_uma"): "内アア、大瀧"})
    c = out[("v2:1", "haha_uma")]
    assert (c.stage, c.looked, c.note) == ("登録値", False, "内アア、大龍")


def test_variant_pairs_are_name_level():
    r1 = _row("v1:1", "v1", 6, 1, **dict(BASE, chichi_uma="サラ、ライトアスセンシヨン"))
    r2 = _later(chichi_uma="サラ、ライトアツスセンシヨン")
    vals = {("v1:1", "chichi_uma"): ("サラ、ライトアスセンシヨン",) * 2,
            ("v2:1", "chichi_uma"): ("サラ、ライトアツスセンシヨン",) * 2,
            ("v1:1", "uma_mei"): ("イワイ", "イワイ"), ("v2:1", "uma_mei"): ("イワイ", "イワイ")}
    cells = _run([r1, r2], ["uma_mei", "chichi_uma"], vals)
    v = carry.variant_pairs(cells)
    assert [(x["read"], x["registered"], x["horse"]) for x in v] == \
        [("ライトアツスセンシヨン", "ライトアスセンシヨン", "イワイ")]
    assert carry.blood_names("濠、ヒンドスタン雑、ミス") == ["ヒンドスタン", "ミス"]


def test_promote_variants_candidates():
    from collections import Counter
    from tools import promote_fixed as pf
    rows = [{"read": "第四綾浪", "registered": "第四綾波", "field": "haha_uma", "vid": "v2",
             "horse": "イワイ", "reg_human": "0"},
            {"read": "ソツソー", "registered": "[不明]", "field": "haha_no_fubo", "vid": "v2",
             "horse": "イチ", "reg_human": "1"}]
    c = pf.variant_candidates(rows, Counter({"綾浪": 8, "綾波": 2}), {})
    assert len(c) == 1                               # [不明] は外す
    assert (c[0]["read"], c[0]["registered"], c[0]["n_read"], c[0]["n_reg"]) == \
        ("綾浪", "綾波", 8, 2)                       # 「第◯」は両方から外して名前で数える


def test_horse_records_keep_corrected_value_as_variant():
    """後の巻で訂正した登録値は、馬の値を直し、前の巻の値は表記の記録に残す（エラッタを書かずに済む）。"""
    r1 = _row("v1:1", "v1", 7, 1, **dict(BASE, haha_uma="内アア、大瀧"))
    r2 = _row("v2:1", "v2", 7, 2, **dict(BASE, haha_uma="内アア、大龍"))
    vals = {("v1:1", "haha_uma"): ("内アア、大瀧",) * 2, ("v2:1", "haha_uma"): ("内アア、大龍",) * 2,
            ("v1:1", "uma_mei"): ("イワイ",) * 2, ("v2:1", "uma_mei"): ("イワイ",) * 2,
            ("v1:1", "nenrei"): ("四",) * 2, ("v2:1", "nenrei"): ("四",) * 2}
    horse = {"v1:1": "h", "v2:1": "h"}
    base = _cells([r1, r2], ["uma_mei", "nenrei", "haha_uma"], vals)
    reg: dict = {}
    cells = carry.carry_stages([r1, r2], horse, ["uma_mei", "nenrei", "haha_uma"], base,
                               ["v1", "v2"], NO_LOOK, {("v2:1", "haha_uma"): "内アア、大龍"}, reg)
    master, appear, notes = carry.horse_records(reg, horse, cells)
    assert len(master) == 1 and master[0]["haha_uma"] == "内アア、大龍"
    assert master[0]["birth_year"] == 1925 + 3 and master[0]["n_rows"] == 2
    assert [a["row_id"] for a in appear] == ["v1:1", "v2:1"]
    assert notes == [{"horse_id": "h", "field": "haha_uma", "row_id": "v1:1", "value": "内アア、大瀧",
                      "kind": "後の巻で訂正した値", "by": "v2:1"}]


def test_name_columns_for_search():
    c = carry.name_columns(["イスズ（舊名ライト）", "イスズ（舊名ライト）", "イスズ"])
    assert (c["uma_mei"], c["former_names"], c["record_type"]) == ("イスズ", "ライト", "馬")
    c = carry.name_columns(["イチヒカリ（舊名フクモリ）（三九・一）"])
    assert (c["uma_mei"], c["former_names"], c["ketsuryou"]) == ("イチヒカリ", "フクモリ", "三九・一")
    c = carry.name_columns(["△イチマル"])
    assert (c["uma_mei"], c["former_names"]) == ("イチマル", "")
    c = carry.name_columns(["インターホース（改名キングホース）"])
    assert (c["uma_mei"], c["renamed_to"], c["record_type"]) == \
        ("インターホース", "キングホース", "改名の案内")
