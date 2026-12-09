"""
取り込み → 対応付け → 確定判定 → 評価・報告 の一括実行（tools/pilot.py run から呼ぶ）。

読み取り結果は output/pilot/{A,B}/{vid}_{koma}_{side}.csv（tools/pilot.py read-a / read-b）。
正解データ（samples/pageXX_side_manual.csv、昭和6秋のみ）は評価にだけ使い、
対応付け・確定判定には入れない。
"""

from __future__ import annotations

import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

from src.entity import db as dbm
from src.entity import evaluate
from src.entity.link import RowInfo, link_rows
from src.entity.resolve import BIRTH, HORSE_FIELDS, PER_SEASON, Decision, resolve_all
from src.entity.textutil import int_to_kansuji, kansuji_to_int
from src.normalize import unify_names
from src.entity.textutil import norm
from src.volumes import ALL_FIELDS, Volume

READERS = ("A", "B")

LABELS = {
    "uma_mei": "馬名", "shori_izen": "勝利度数(前季まで)", "shori_dosuu": "勝利度数", "honshougaku": "本賞額",
    "shurui": "種類", "keiro": "毛色", "sei": "性", "nenrei": "年齢", "taikou": "体高",
    "sanchi": "産地", "tokuchou": "特徴", "kubun_touroku": "登録区分",
    "chichi_uma": "父馬", "haha_uma": "母馬", "haha_no_fubo": "母ノ父母",
    "shutsuba_club_mei": "出馬倶楽部",
}
# 優先度（人の確認の順）: 1=馬名・血統 2=産地・出走情報 3=体高・特徴
TIER = {"uma_mei": 1, "chichi_uma": 1, "haha_uma": 1, "haha_no_fubo": 1, "shurui": 1,
        "keiro": 1, "sei": 1, "nenrei": 1,
        "sanchi": 2, "kubun_touroku": 2, "shori_izen": 2, "shori_dosuu": 2, "honshougaku": 3,
        "shutsuba_club_mei": 2, "taikou": 3, "tokuchou": 3}


# 昭和6秋以外の巻の正解データ（tools/pilot_gt.py）で人が確かめた項目。CSV には他の欄も
# 入っているが、それは読み手Aの下書きのままなので正解として使わない。
PILOT_GT_FIELDS = ["uma_mei", "shurui", "keiro", "sei", "nenrei", "sanchi",
                   "kubun_touroku", "chichi_uma", "haha_uma", "haha_no_fubo"]


def gt_path(samples: Path, vol: Volume, koma: int, side: str) -> Path | None:
    """正解データのパス。昭和6秋は samples/pageXX_<side>_manual.csv（コマ111右 = page02_right。
    以降コマ+1で誌面+2）。他の巻は samples/pilot/<vid>_<コマ4桁>_<side>_manual.csv
    （tools/pilot_gt.py で作る）。"""
    if not vol.ground_truth:
        p = samples / "pilot" / f"{vol.vid}_{koma:04d}_{side}_manual.csv"
        return p if p.exists() else None
    page = 2 + (koma - 111) * 2 + (1 if side == "left" else 0)
    p = samples / f"page{page:02d}_{side}_manual.csv"
    return p if p.exists() else None


def _read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def ingest(con, out_dir: Path, vols: dict[str, Volume], samples: Path,
           reader_dirs: dict[str, str] | None = None) -> list[RowInfo]:
    """reader_dirs: 読み手 → 出力フォルダ名（既定は読み手名と同じ。追加学習した読み手Bの
    出力 B_ft を「B」として比べるときなどに使う）。巻ごとに変えるときは
    「B_ft8u,s08a=B_ft9,s12s=B_ft9」（既定のフォルダ、続けて 巻=フォルダ）。"""
    dirs = {r: r for r in READERS}
    dirs.update(reader_dirs or {})

    def folder(reader: str, vid: str) -> str:
        default, *pairs = dirs[reader].split(",")
        return dict(p.split("=", 1) for p in pairs).get(vid, default)

    rows: dict[str, RowInfo] = {}
    for vol in vols.values():
        for koma, side in vol.pages():
            sources = {r: out_dir / folder(r, vol.vid) / f"{vol.vid}_{koma:04d}_{side}.csv"
                       for r in READERS}
            gt = gt_path(samples, vol, koma, side)
            if gt:
                sources["GT"] = gt
            for reader, path in sources.items():
                if not path.exists():
                    continue
                for rec in _read_csv(path):
                    ci = int(rec["column_index"])
                    rid = f"{vol.vid}:{koma}:{side}:{ci}"
                    if reader == "GT" and rid not in rows:
                        continue    # 正解データだけにある行（読み取り側に無い）は評価対象外
                    if rid not in rows:
                        rows[rid] = RowInfo(rid, vol.vid, vol.season_year, vol.season_order)
                        con.execute("INSERT INTO rows VALUES (?,?,?,?,?,?,?)",
                                    (rid, vol.vid, koma, side, ci, vol.season_year,
                                     vol.season_order))
                    for f in ALL_FIELDS:
                        if f not in rec:
                            continue
                        if reader == "GT" and not vol.ground_truth and f not in PILOT_GT_FIELDS:
                            continue
                        # 名前の表記の統一（固定的な誤読の置換・血統名の読点の除去）は、読みにも
                        # 正解データにも当てる（成果物は正しい文字での馬のデータ。CLAUDE.md §1）
                        raw = unify_names(rec.get(f) or "", f)
                        nv = norm(raw, f)
                        conf = rec.get(f"conf_{f}") or None
                        con.execute(
                            "INSERT OR REPLACE INTO observations VALUES (?,?,?,?,?,?)",
                            (rid, f, reader, raw, nv, float(conf) if conf else None))
                        if reader != "GT":
                            rows[rid].reads.setdefault(f, {})[reader] = nv
                            rows[rid].raws.setdefault(f, {})[reader] = raw
    con.commit()
    return list(rows.values())


def apply_reviews(con, rows: list[RowInfo], horse_of: dict[str, str], res) -> int:
    """人の判断（reviews。tools/pilot_review.py）を確定値として上書きする（状態 reviewed）。

    同じ対象への判断が複数あれば新しいものを採る。note='row' の判断（巻の間で
    食い違った行）はその行の翻刻だけに効く。年齢は「その行の年齢」として
    記録されるので、生年に直して同じ馬の各行の年齢を引き直す。
    """
    by_id = {r.row_id: r for r in rows}
    members = defaultdict(list)
    for r in rows:
        members[horse_of[r.row_id]].append(r)
    n = 0
    # 馬全体の判断を先に、行だけの判断を後に当てる（行の判断が馬の判断で消えないように）
    for rv in con.execute("SELECT * FROM reviews ORDER BY note = 'row', decided_at"):
        anchor, f, value = rv["anchor_row"], rv["field"], rv["value"]
        if anchor not in by_id:
            continue
        d = Decision(None, value, norm(value, f), "reviewed", 0, 0, "人の判断")
        n += 1
        if f in PER_SEASON or rv["note"] == "row":
            # 季ごとの項目と、巻の間で食い違った行の判断は、その行だけに効く
            res.row[(anchor, f)] = d
            continue
        hid = horse_of[anchor]
        res.horse[(hid, f)] = d
        if f in BIRTH:
            age = kansuji_to_int(d.norm)
            by = by_id[anchor].season_year - age if age else None
            for r in members[hid]:
                v = int_to_kansuji(r.season_year - by) if by is not None and \
                    1 <= r.season_year - by <= 40 else value
                res.row[(r.row_id, f)] = Decision(by, v, v, "reviewed", 0, 0, "人の判断")
        else:
            for r in members[hid]:
                res.row[(r.row_id, f)] = d
    return n


def _gt(con, raw: bool = False) -> dict[tuple[str, str], str]:
    return {(r["row_id"], r["field"]): r["raw" if raw else "norm"]
            for r in con.execute("SELECT * FROM observations WHERE reader='GT'")}


def page_id_of(vols: dict[str, Volume], row_id: str) -> tuple[str, str]:
    """行ID（巻:コマ:側:列）→（正解データ・エラッタの page_id, 列番号）。"""
    vid, koma, side, col = row_id.split(":")
    if vols[vid].ground_truth:
        return f"page{2 + (int(koma) - 111) * 2 + (1 if side == 'left' else 0):02d}_{side}", col
    return f"{vid}_{int(koma):04d}_{side}", col


def _truth(con, horse_of: dict[str, str], vols: dict[str, Volume]) -> "evaluate.Truth":
    """正解データ＋エラッタ（samples/errata.csv）から評価用の Truth を作る。"""
    from tools import validate_csv as vcsv
    errata = vcsv.load_errata()
    gt, gt_raw = _gt(con), _gt(con, raw=True)
    cell = {}
    for rid, f in gt_raw:
        pid, col = page_id_of(vols, rid)
        e = errata.get((pid, col, f))
        if e:
            cell[(rid, f)] = e
    return evaluate.prepare_truth(gt, gt_raw, horse_of, cell, errata)


def _single_reader_acc(con, reader: str, gt: dict) -> dict[str, tuple[int, int]]:
    acc: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in con.execute("SELECT * FROM observations WHERE reader=?", (reader,)):
        k = (r["row_id"], r["field"])
        if k in gt:
            acc[r["field"]][1] += 1
            acc[r["field"]][0] += r["norm"] == gt[k]
    return {f: tuple(v) for f, v in acc.items()}


def run_all(db_path: Path, out_dir: Path, vols: dict[str, Volume], samples: Path,
            seed: int = 0, reader_dirs: dict[str, str] | None = None) -> str:
    con = dbm.connect(db_path)
    dbm.reset_derived(con)
    rows = ingest(con, out_dir, vols, samples, reader_dirs)
    readers = {rd for r in rows for f in r.reads.values() for rd in f}
    if not rows:
        return "読み取り結果がありません（tools/pilot.py read-b / read-a を先に）。"

    lk = link_rows(rows)
    for rid, hid in lk.horse_of.items():
        con.execute("INSERT INTO links VALUES (?,?,?,?)", (rid, hid, "auto", None))
    for a, b, s, d, ok, det in lk.pairs:
        con.execute("INSERT INTO link_pairs VALUES (?,?,?,?,?,?)",
                    (a, b, s, d, int(ok), repr(det)))

    res = resolve_all(rows, lk.horse_of, readers)
    n_reviews = apply_reviews(con, rows, lk.horse_of, res)
    for (hid, f), d in res.horse.items():
        con.execute("INSERT INTO resolved VALUES (?,?,?,?,?,?,?,?)",
                    (hid, f, d.value, d.norm, d.status, d.n_support, d.n_rival, d.detail))
    for (rid, f), d in res.row.items():
        con.execute("INSERT INTO row_values VALUES (?,?,?,?,?,?)",
                    (rid, f, d.value, d.norm, d.status, d.detail))
    con.commit()

    report = build_report(con, rows, lk, res, readers, vols, seed, n_reviews)
    truth = _truth(con, lk.horse_of, vols)
    report += "\n" + evaluate.report_section(rows, lk.horse_of, truth, PILOT_GT_FIELDS,
                                             vols, samples)
    export_links_sample(con, rows, lk, out_dir / "links_sample.csv", seed)
    export_link_disagreements(rows, lk, vols, out_dir / "links_strict_diff.csv")
    export_horses(con, rows, lk, res, out_dir / "horses.csv")
    evaluate.export_translation(rows, lk.horse_of, truth, PILOT_GT_FIELDS,
                                vols, samples, out_dir / "translation.csv")
    return report


def export_link_disagreements(rows, lk, vols, path: Path) -> None:
    """ゆるい対応付けと流用の紐付け（src/entity/carry.strict_link）で判定が分かれた組。"""
    from src.entity import carry
    import csv
    out = carry.link_disagreements(rows, lk.pairs, {v: vols[v].season_order for v in vols})
    with open(path, "w", encoding="utf-8", newline="") as f:
        cols = ["先の行", "後の行", "ゆるい", "厳しい", "得点", "馬名", "生年", "性", "母馬", "父馬",
                "裁定（同じ／別）"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for d in out:
            w.writerow(d)


def export_links_sample(con, rows, lk, path: Path, seed: int, n: int = 50) -> None:
    """対応付けの正しさの抜き取り検査用（H1）。採用した組から無作為に n 組。"""
    by_id = {r.row_id: r for r in rows}
    acc = [p for p in lk.pairs if p[4]]
    random.Random(seed).shuffle(acc)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_a", "row_b", "score", "馬名a", "馬名b", "生年a", "生年b",
                    "母a", "母b", "判定(同じ/別)"])
        for a, b, s, d, ok, det in acc[:n]:
            ra, rb = by_id[a], by_id[b]
            w.writerow([a, b, round(s, 1),
                        "|".join(sorted(ra.values("uma_mei"))),
                        "|".join(sorted(rb.values("uma_mei"))),
                        "|".join(map(str, sorted(ra.birth_years()))),
                        "|".join(map(str, sorted(rb.birth_years()))),
                        "|".join(sorted(ra.values("haha_uma"))),
                        "|".join(sorted(rb.values("haha_uma"))), ""])


def export_horses(con, rows, lk, res, path: Path) -> None:
    """馬1頭1行の表（確定値と状態）。"""
    members = defaultdict(list)
    for r in rows:
        members[lk.horse_of[r.row_id]].append(r.row_id)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        head = ["horse_id", "rows"]
        for fld in HORSE_FIELDS:
            head += [fld, f"{fld}_status"]
        w.writerow(head)
        for hid in sorted(members):
            line = [hid, " ".join(sorted(members[hid]))]
            for fld in HORSE_FIELDS:
                d = res.horse[(hid, fld)]
                v = d.key if fld == "nenrei" and isinstance(d.key, int) else d.value
                line += [f"生年{v}" if fld == "nenrei" and isinstance(d.key, int) else v,
                         d.status]
            w.writerow(line)


def _pct(a: int, n: int) -> str:
    return f"{a / n * 100:.1f}%" if n else "-"


def build_report(con, rows, lk, res, readers, vols, seed, n_reviews=0) -> str:
    out: list[str] = []
    w = out.append
    w("# 3巻実証 報告（自動生成）\n")
    w(f"読み手: {', '.join(sorted(readers))}（A=Claude, B=NDLOCR-Lite）\n")

    # --- 対応付け（H1）
    members = defaultdict(list)
    for r in rows:
        members[lk.horse_of[r.row_id]].append(r)
    apps = Counter(len(m) for m in members.values())
    w("## 対応付け（H1）\n")
    w("| 巻 | 行数 |\n|---|---|")
    for vid in vols:
        w(f"| {vid} | {sum(1 for r in rows if r.vid == vid)} |")
    w("")
    w(f"- 馬の数: {len(members)}（行 {len(rows)}）")
    w("- 載っている巻の数ごとの頭数: "
      + "、".join(f"{k}巻 {apps[k]}頭" for k in sorted(apps)))
    near = [p for p in lk.pairs if not p[4] and p[2] >= 3.0]
    w(f"- 対応付け保留（得点3以上で基準未満、または同じ巻の衝突）: {len(near)}組")
    w(f"- 正しさの抜き取り: output/pilot/links_sample.csv（採用した組から無作為50組）\n")

    # --- 確定（H2・H4）
    st = Counter(d.status for (hid, f), d in res.horse.items())
    w("## 名寄せ: 馬ごとの代表値（H2）\n")
    w("巻をまたいだ多数決で馬ごとの代表値を決めた結果。翻刻（行ごとの値）の確定には使わない"
      "（設計書 §13。行ごとの段階は末尾の「計画の物差し」と output/pilot/translation.csv）。\n")
    w("馬 × 項目（季ごとに変わる項目を除く）:\n")
    w("| 項目 | 確定 | 単独 | 未確定 |\n|---|---|---|---|")
    for f in HORSE_FIELDS:
        c = Counter(res.horse[(h, f)].status for h in members)
        n = len(members)
        w(f"| {LABELS[f]} | {_pct(c['confirmed'], n)} | {_pct(c['single'], n)} "
          f"| {_pct(c['unresolved'], n)} |")
    for f in PER_SEASON:
        have = [(r.row_id, f) for r in rows if (r.row_id, f) in res.row]   # 欄の無い巻の行は数えない
        if not have:
            continue
        c = Counter(res.row[k].status for k in have)
        n = len(have)
        w(f"| {LABELS[f]}（行ごと） | - | {_pct(c['single'], n)} | {_pct(c['unresolved'], n)} |")
    unres_h = sum(1 for d in res.horse.values() if d.status == "unresolved")
    unres_r = sum(1 for (rid, f), d in res.row.items()
                  if f in PER_SEASON and d.status == "unresolved")
    conflict = [(rid, f, d) for (rid, f), d in res.row.items()
                if f not in PER_SEASON and d.status == "unresolved"
                and res.horse[(lk.horse_of[rid], f)].status != "unresolved"]
    w("")
    w(f"- 人が見る件数: 馬×項目 {unres_h} 件 ＋ 行×季ごとの項目 {unres_r} 件 "
      f"＋ 巻の間で食い違った行 {len(conflict)} 件 "
      f"＝ 1頭あたり {(unres_h + unres_r + len(conflict)) / len(members):.2f} 件"
      f"（全体 {st['confirmed'] + st['single'] + st['unresolved']} 件中）")
    if n_reviews:
        secs = [r[0] for r in con.execute("SELECT seconds FROM reviews") if r[0] is not None]
        w(f"- 人の判断を反映済み: {n_reviews} 件"
          + (f"（1件あたり中央値 {sorted(secs)[len(secs) // 2]:.0f} 秒）" if secs else ""))
    if conflict:
        cf = Counter(f for _, f, _ in conflict)
        w("- 巻の間で食い違った行（馬の値は多数決で決まったが、その行の読みが一致しない。"
          "誤読か原本の誤植で、行の値は上書きせずその行の読みのまま）: "
          + "、".join(f"{LABELS[f]} {n}" for f, n in cf.most_common()))
    tier = Counter(TIER[f] for (h, f), d in res.horse.items() if d.status == "unresolved")
    w(f"- 優先度別（馬×項目）: 馬名・血統 {tier[1]} / 産地・出走 {tier[2]} / 体高・特徴 {tier[3]}\n")

    # --- 正確さ（H3・H5）。推定のセル（エラッタ kind=推定・[不明] の補完）は除く
    gt = _truth(con, lk.horse_of, vols).score
    if gt:
        w("## 名寄せの代表値を行に書き戻した場合の正解データとの比較（参考）\n")
        # 巻ごと（3巻とも正解データのある主要10項目で揃えて比べる）
        w("巻ごと（主要10項目。7春・7秋の正解データはこの10項目だけ）:\n")
        w("| 巻 | セル | " + " | ".join(f"{rd}単独の一致率" for rd in sorted(readers))
          + " | 自動確定率 | 確定値の誤り | 残る誤り率 |")
        w("|---" * (len(readers) + 5) + "|")
        obs = defaultdict(dict)
        for r in con.execute("SELECT row_id, field, reader, norm FROM observations"):
            obs[(r["row_id"], r["field"])][r["reader"]] = r["norm"]
        for vid in vols:
            keys = [k for k in gt if k[0].split(":")[0] == vid and k[1] in PILOT_GT_FIELDS
                    and k in res.row]
            if not keys:
                continue
            auto = [k for k in keys if res.row[k].status in ("confirmed", "single")]
            wrong = [k for k in auto if res.row[k].norm != gt[k]]
            cols = " | ".join(_pct(sum(obs[k].get(rd) == gt[k] for k in keys), len(keys))
                              for rd in sorted(readers))
            w(f"| {vols[vid].title} | {len(keys)} | {cols} | {_pct(len(auto), len(keys))} "
              f"| {len(wrong)} | {_pct(len(wrong), len(keys))} |")
        w("\n項目ごと（全巻。昭和6秋は全項目、7春・7秋は主要10項目）:\n")
        w("確定値（確定・単独）の誤り率と、1回読みの誤り率。未確定は人が直す前提で"
          "「残る誤り」には数えない。\n")
        base = {rd: _single_reader_acc(con, rd, gt) for rd in sorted(readers)}
        head = "| 項目 | " + " | ".join(f"{rd}単独の一致率" for rd in sorted(readers))
        w(head + " | 自動確定率 | 確定値の誤り | 残る誤り率 |")
        w("|---" * (len(readers) + 4) + "|")
        tot = Counter()
        wrong_samples = []
        for f in ALL_FIELDS:
            keys = [k for k in gt if k[1] == f and k in res.row]
            if not keys:
                continue
            auto = [k for k in keys if res.row[k].status in ("confirmed", "single")]
            wrong = [k for k in auto if res.row[k].norm != gt[k]]
            tot.update(n=len(keys), auto=len(auto), wrong=len(wrong))
            wrong_samples += [(k, res.row[k], gt[k]) for k in wrong]
            cols = " | ".join(_pct(*base[rd].get(f, (0, 0))) for rd in sorted(readers))
            w(f"| {LABELS[f]} | {cols} | {_pct(len(auto), len(keys))} | {len(wrong)} "
              f"| {_pct(len(wrong), len(keys))} |")
        w(f"| **全体** | " + " | ".join("" for _ in readers)
          + f" | {_pct(tot['auto'], tot['n'])} | {tot['wrong']} | {_pct(tot['wrong'], tot['n'])} |")
        w("")
        cg = [(k, res.row[k], gt[k]) for k in gt if k in res.row and k[1] not in PER_SEASON
              and res.row[k].detail.startswith("巻の間で食い違い")]
        if cg:
            row_ok = sum(1 for k, d, g in cg if d.norm == g)
            horse_ok = sum(1 for k, d, g in cg
                           if res.horse[(lk.horse_of[k[0]], k[1])].norm == g)
            w(f"- 巻の間で食い違った行のうち正解データのある {len(cg)} 件: "
              f"その行の読みが正解 {row_ok} 件（馬の値で上書きすると誤りになっていた）／"
              f"馬の値が正解 {horse_ok} 件（その行の誤読）／どちらも違う "
              f"{len(cg) - row_ok - horse_ok} 件\n")
        w("### 自動確定したのに正解と違ったもの（H5: 癖・正解データ側の疑いを含む）\n")
        for (rid, f), d, g in wrong_samples[:60]:
            w(f"- {rid} {LABELS[f]}: 確定「{d.norm}」({d.status}) ≠ 正解「{g}」 ｜ {d.detail}")
        w("")
    return "\n".join(out)
