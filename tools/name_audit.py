"""
name_audit.py

正解データ（samples/*_manual.csv）に登録された血統名の中から、**似た馬名の
組（人手入力ミスの疑い）**を洗い出し、原本を見られる人間がスマホで採用・却下
するための監査ページを組み立てる。採用すると manual のセルを**外科的に**
（血統3欄の該当セル・さらにセル内の1エントリだけ）修正し、変更内容を
output/name_audit_report.csv に残す。

背景（CLAUDE.md の autofix-unlock-status / §3.10 Layer 3）:
  種牡馬名は開語彙で、閉語彙の一意到達では守れない。血統名の自動修正を
  解禁する前提として、コーパス（＝正解データの血統名）に混じった**少数派の
  綴りミス**を掃除しておく必要がある。汚れたコーパスでバックテストしても
  過修正率が歪むため。「間違った馬名がコーパスを汚染する」方がリスクなので、
  候補選定は**緩く**する（字形近接を無視して距離1、4文字以上は距離2まで）。

なぜ専用ページか（kubun_review.py と同じ理由）:
  通常のレビューUIは output CSV から全項目を再構築して manual を保存するため、
  既レビュー済みページを再保存すると他項目が巻き戻る。ここは **output を
  一切触らず**、血統3欄の1セル（さらにセル内の1エントリ）だけを外科的に
  upsert する。

対象（ユーザー決定 2026-07-24）:
  血統3欄（父馬・母馬・母ノ父母）の **split_pedigree 由来の名前すべて**。
  build_dictionary（Layer 3 のコーパス）と同一の名前を監査対象にする。
  母ノ父母は「／（改行）」ベースの父母分割（§3.5）で導いた母の父・母の母を
  それぞれ1エントリとして扱う。

抽出の設計（連結成分ではなく「少数派中心の ego ネットワーク」）:
  距離1の連結成分だと、短い漢字名（繁殖牝馬）が数百件も1つの巨大ブロブに
  連鎖して判定に使えない。ユーザーの想定は「距離1の名前が3つ以上あり、
  1つがミス・2つは別々の正解」＝**疑わしい少数派名を中心に近傍候補を並べ、
  どれの誤りかを人が指定する**構造。そこで:
  - **少数派名（低頻度）を1枚のカードの主役**にし、その近傍（類似名）を
    修正候補として並べる。連結成分は作らない（ブロブ回避）。
  - 既定は「近傍に多数派（より高頻度の名前）がいる」少数派だけを前面に出す
    （少数派 vs 多数派。?all=1 で全少数派）。
  - **番号違いの繁殖牝馬**（第二十三インタグリオー／第二十一インタグリオー等、
    漢数字だけが違う別馬）は誤りでなく別個体なので、その差だけの近傍は
    既定の「多数派」判定から除く（候補としては一応残す）。

安全策:
  - 名前1つの外科的置換は、セルの生セグメントを「／」で再構成した文字列が
    元のセル値と一致するときだけ許す（`apply_name_correction`）。融合『不詳』
    等で再構成が崩れるセルは auto-correct を無効化し、自由入力に落とす。
  - 自動修正はしない（§3.4）。ページは候補を提示するだけで、採否は人間が決める。
  - 書き込み前に manual を samples/backup/ へ退避する。
"""

import csv
import datetime
import html
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2  # noqa: E402

from src import segment  # noqa: E402
from src import ocr  # noqa: E402  画像エンコードを共有
from src.prompts import build_cell_layout  # noqa: E402
from tools import batch  # noqa: E402
from tools import validate_csv as vcsv  # noqa: E402
from tools import name_dict as nd  # noqa: E402
from tools.make_review_html import draw_line_spans  # noqa: E402


def _thumb_uri(cell, spans) -> str:
    """監査用の軽量セル画像（等倍・JPEG・行枠オーバーレイ）。

    通常レビューは 2倍拡大 PNG（render_cell_image）だが、監査は1ページに
    数百枚のセルを並べるため、**等倍 JPEG**にしてHTML全体のサイズを抑える
    （2倍拡大は画素4倍・PNGは非圧縮寄り。字形の見分けには等倍で足りる）。
    重複排除は build_html 側で行う（同一セルの data URI は1回だけ埋め込む）。
    """
    return "data:image/jpeg;base64," + ocr.encode_image_b64(
        draw_line_spans(cell, spans), ".jpg")

HEADER_BAND = batch.HEADER_BAND
PAGE_ID_RE = re.compile(r"^page\d+_(right|left)$")

# 監査対象の血統3欄（name_dict と同一）
PEDIGREE_FIELDS = nd.PEDIGREE_FIELDS

FIELD_LABELS = {
    "chichi_uma": "父馬",
    "haha_uma": "母馬",
    "haha_no_fubo": "母ノ父母",
}

# 類似判定のしきい値（ユーザー方針: 緩くてよい・字形近接は無視）。
#   距離 <= 1 は常に許容、名前が4文字以上なら距離 <= 2 まで許容。
DIST2_MIN_LEN = 4
# 監査から外す名前の最小長（1字名は距離1で何にでも繋がりノイズ）。
MIN_NAME_LEN = 2

# 既定で前面に出すクラスタの条件（少数派 vs 多数派が同居する変種クラスタ）:
#   低頻度(<= MINORITY_MAX)の綴りと高頻度(>= MAJORITY_MIN)の綴りが同じクラスタにいる。
MINORITY_MAX = 2
MAJORITY_MIN = 3

# クラスタ（類似名の連結成分）の表示上限。短い漢字名・短いカナ名は距離1で
# 数百件が1つの巨大ブロブに連鎖する（別個体が大半）ので、大きすぎる成分は
# 落とす。既定はさらに小さく（tight な変種クラスタだけ）。
CLUSTER_MAX_DEFAULT = 8
CLUSTER_MAX_ALL = 20

# 出現を「編集可能な行」として全部並べる頻度の上限。これ超（＝確立した多数派・
# 標準形とみなす）は編集行にせず、見比べ用の参照画像だけ出す（双方向修正が
# 要るのは低頻度どうしの表記揺れ＝セントフオ×3 vs フヲ×2 のような場合で、
# 真の多数派 ×13・×20 はまず標準で覆さないため）。
OCC_EDIT_MAX_FREQ = 6

# 監査対象から除く擬似名（血統不明の定型語・判読不能プレースホルダ）。
_EXCLUDE_NAMES = {nd.UNKNOWN_PSEUDO_NAME, ""}

# 漢数字・番号接頭（繁殖牝馬の「第二十三…」等）。ここだけが違う近傍は
# 「別個体」であって綴りミスではないため、既定の多数派判定から除く。
_NUMERIC_CHARS = set("第一二三四五六七八九十百千〇零壱弐参肆伍陸漆捌玖拾廿卅")


def _auditable(name: str) -> bool:
    """監査対象の名前か。空・『不詳』・1字・ワイルドカード含みは除く。"""
    if name in _EXCLUDE_NAMES or len(name) < MIN_NAME_LEN:
        return False
    if nd.WILDCARD in name:  # [不明] を含む＝判読不能。監査ではなく復元の領分
        return False
    return True


def entry_role(field: str, entry_index: int) -> str:
    """母ノ父母のエントリの役割ラベル（0=母の父 / 1=母の母）。他欄は空。"""
    if field == "haha_no_fubo":
        return "母の父" if entry_index == 0 else "母の母"
    return ""


# ---------------------------------------------------------------------------
# 出現の収集
# ---------------------------------------------------------------------------

def collect_occurrences(root: Path, vocab: list[str]) -> list[dict]:
    """全 manual ページを走査し、血統3欄の各エントリ名を1件の「出現」として返す。

    各出現: {page_id, side, column_index(str), field, entry_index(int),
             name(正規化名), raw_cell(manual のその項目の生値), uma_mei,
             recon_ok(bool)}
    """
    occ: list[dict] = []
    for path in sorted((root / "samples").glob("*_manual.csv")):
        stem = path.stem
        page_id = stem[: -len("_manual")] if stem.endswith("_manual") else stem
        if not PAGE_ID_RE.fullmatch(page_id):
            continue
        side = "right" if page_id.endswith("_right") else "left"
        for row in vcsv.load_ocr_csv(path):
            ci = str(row.get("column_index", ""))
            uma = row.get("uma_mei", "") or ""
            for field in PEDIGREE_FIELDS:
                raw_cell = row.get(field, "") or ""
                if not raw_cell.strip():
                    continue
                entries, _unk, raws = nd.split_pedigree(
                    raw_cell, vocab,
                    max_entries=nd.FIELD_MAX_ENTRIES.get(field),
                    return_raw=True)
                recon_ok = ("／".join("／".join(g) for g in raws) == raw_cell)
                for i, (_tok, name) in enumerate(entries):
                    if not _auditable(name):
                        continue
                    occ.append({
                        "page_id": page_id, "side": side, "column_index": ci,
                        "field": field, "entry_index": i, "name": name,
                        "raw_cell": raw_cell, "uma_mei": uma,
                        "recon_ok": recon_ok,
                    })
    return occ


# ---------------------------------------------------------------------------
# 近傍（類似名）と変種クラスタ
# ---------------------------------------------------------------------------

def _within_threshold(a: str, b: str) -> bool:
    """a, b が類似しきい値内か（距離<=1、両者4字以上なら距離<=2）。"""
    limit = 2 if min(len(a), len(b)) >= DIST2_MIN_LEN else 1
    if abs(len(a) - len(b)) > limit:
        return False
    return 1 <= nd.levenshtein(a, b) <= limit


def _is_numeric_only_diff(a: str, b: str) -> bool:
    """a と b の違いが漢数字・番号接頭の位置だけか（＝別個体の疑い）。

    同長・距離1で、置換された1文字のいずれかが漢数字/第 のとき True。
    長さ違い（挿入・削除）は綴りミスもありうるので False（安全側）。
    """
    if len(a) != len(b):
        return False
    diffs = [(x, y) for x, y in zip(a, b) if x != y]
    if len(diffs) != 1:
        return False
    x, y = diffs[0]
    return x in _NUMERIC_CHARS or y in _NUMERIC_CHARS


def build_neighbor_index(names: list[str]) -> dict[str, list[str]]:
    """名前ごとの類似近傍（しきい値内の別名）リスト。長さでバケット化して比較を絞る。"""
    by_len: dict[int, list[str]] = defaultdict(list)
    for n in names:
        by_len[len(n)].append(n)
    neigh: dict[str, set[str]] = defaultdict(set)
    for n in names:
        ln = len(n)
        for m in range(ln, ln + 3):  # 同長〜+2（対称なので片側だけ走査）
            for other in by_len.get(m, ()):
                if other <= n:
                    continue
                if _within_threshold(n, other):
                    neigh[n].add(other)
                    neigh[other].add(n)
    return {n: sorted(neigh[n]) for n in names if neigh.get(n)}


def build_clusters(occ: list[dict], show_all: bool = False) -> list[dict]:
    """類似名の連結成分（変種クラスタ）を作る。

    返す各クラスタ: {names: [(name, freq), ...] 頻度降順, freq: {name: 回数},
                     min_freq, max_freq, size, has_non_numeric}。
    - 連結成分（union-find）だが、巨大ブロブ（短い名前が距離1で数百件連鎖・
      別個体が大半）は size 上限で落とす。
    - has_non_numeric = 成分内に「漢数字違いでない」辺が1本でもあるか。番号違い
      （第N…）だけで繋がった成分（別個体の集まり）を既定表示から外すのに使う。
    show_all=False は「少数派 vs 多数派が同居・非番号辺あり・size<=DEFAULT」だけ、
    True は size<=ALL の全成分。
    """
    freq: Counter = Counter(o["name"] for o in occ)
    names = [n for n in freq if _auditable(n)]
    neigh = build_neighbor_index(names)

    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, others in neigh.items():
        for b in others:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

    comp: dict[str, list[str]] = defaultdict(list)
    for n in names:
        comp[find(n)].append(n)

    clusters = []
    for members in comp.values():
        size = len(members)
        if size < 2:
            continue
        mset = set(members)
        has_nn = any(
            b in mset and a < b and not _is_numeric_only_diff(a, b)
            for a in members for b in neigh.get(a, ()))
        fmap = {m: freq[m] for m in members}
        cl = {
            "names": sorted(members, key=lambda m: (-fmap[m], m)),
            "freq": fmap, "size": size,
            "min_freq": min(fmap.values()), "max_freq": max(fmap.values()),
            "has_non_numeric": has_nn,
        }
        cl["names"] = [(m, fmap[m]) for m in cl["names"]]
        if show_all:
            if size > CLUSTER_MAX_ALL:
                continue
        else:
            if size > CLUSTER_MAX_DEFAULT:
                continue
            if not (cl["min_freq"] <= MINORITY_MAX
                    and cl["max_freq"] >= MAJORITY_MIN and has_nn):
                continue
        clusters.append(cl)

    # 長い名前・多数派が明確なものほど「本物の綴りミス/揺れ」の可能性が高い → 上に。
    clusters.sort(key=lambda c: (-max(len(n) for n in c["freq"]),
                                 -c["max_freq"], c["names"][0][0]))
    return clusters


# ---------------------------------------------------------------------------
# セルの外科的置換（1エントリの名前だけを差し替える）
# ---------------------------------------------------------------------------

def apply_name_correction(raw_value: str, field: str, vocab: list[str],
                          entry_index: int, new_name: str
                          ) -> tuple[str | None, bool, str]:
    """セル値 raw_value の entry_index 番目のエントリ名を new_name に置き換えた
    新しいセル値を返す。他エントリ・種類トークン・旧字体・折り返しの「／」は保つ。

    返り値 (new_value, ok, reason)。安全のため、生セグメントを「／」で再構成した
    文字列が元値と一致するときだけ置換する（融合『不詳』等で崩れるセルは
    ok=False で拒否＝呼び出し側は自由入力に誘導する）。
    """
    entries, _unk, raws = nd.split_pedigree(
        raw_value, vocab, max_entries=nd.FIELD_MAX_ENTRIES.get(field),
        return_raw=True)
    if not (0 <= entry_index < len(entries)):
        return None, False, f"entry_index {entry_index} が範囲外（{len(entries)}）"
    if "／".join("／".join(g) for g in raws) != raw_value:
        return None, False, "セルの生セグメント再構成が元値と一致しません（自動置換不可）"
    grp = raws[entry_index]
    first = grp[0] if grp else ""
    prefix = (first.split("、", 1)[0] + "、") if "、" in first else ""
    pieces = [prefix + new_name if i == entry_index else "／".join(g)
              for i, g in enumerate(raws)]
    return "／".join(pieces), True, ""


# ---------------------------------------------------------------------------
# 画像つきの監査データ組み立て
# ---------------------------------------------------------------------------

def _field_cell_pos(layout) -> dict[str, int]:
    return {c["keys"][0]: j for j, c in enumerate(layout)}


def collect(root: Path, show_all: bool = False) -> list[dict]:
    """変種クラスタを、低頻度メンバーの全出現（編集可能）＋高頻度メンバーの
    参照画像つきで組み立てて返す。

    重いのは画像のセグメンテーションなので、**必要なページだけ**を1回ずつ処理する。
    各クラスタ: {names, occurrences(編集行), references(参照のみ)}。
    """
    vocab = nd.load_breed_vocab()
    occ = collect_occurrences(root, vocab)
    clusters = build_clusters(occ, show_all=show_all)
    if not clusters:
        return []

    by_name: dict[str, list[dict]] = defaultdict(list)
    for o in occ:
        by_name[o["name"]].append(o)
    errata = vcsv.load_errata()  # (page_id, col, field) -> エントリ dict

    def _cellkey(o):
        return (o["page_id"], o["column_index"], o["field"])

    # 必要なセル画像: 編集行（低頻度メンバーの全出現）＋参照（高頻度メンバーの代表1件）
    needed: set[tuple[str, str, str]] = set()
    for cl in clusters:
        for name, f in cl["names"]:
            if f <= OCC_EDIT_MAX_FREQ:
                for o in by_name.get(name, ()):
                    needed.add(_cellkey(o))
            else:
                reps = by_name.get(name)
                if reps:
                    needed.add(_cellkey(reps[0]))
    img_uris = _render_page_cells(root, needed)

    def _occ_view(o):
        er = errata.get(_cellkey(o))
        return {
            **o,
            "field_label": FIELD_LABELS.get(o["field"], o["field"]),
            "role": entry_role(o["field"], o["entry_index"]),
            "img_uri": img_uris.get(_cellkey(o), ""),
            "occ_id": f"{o['page_id']}|{o['column_index']}|"
                      f"{o['field']}|{o['entry_index']}",
            "errata_corrected": (er or {}).get("corrected", ""),
        }

    out = []
    for cl in clusters:
        occ_rows: list[dict] = []
        references: list[dict] = []
        for name, f in cl["names"]:
            if f <= OCC_EDIT_MAX_FREQ:
                occ_rows.extend(_occ_view(o) for o in by_name.get(name, ()))
            else:
                reps = by_name.get(name)
                rep = reps[0] if reps else None
                references.append({
                    "name": name, "freq": f,
                    "img_uri": img_uris.get(_cellkey(rep), "") if rep else "",
                    "meta": (f"{rep['page_id']} 列{rep['column_index']} "
                             f"{FIELD_LABELS.get(rep['field'], rep['field'])}"
                             if rep else ""),
                })
        # 編集行は頻度昇順（＝疑わしい少数派を上に）。列挙の安定のためページ順も。
        occ_rows.sort(key=lambda o: (cl["freq"][o["name"]], o["page_id"],
                                     int(o["column_index"]) if
                                     o["column_index"].isdigit() else 0,
                                     o["entry_index"]))
        # 各行の「差し替え先」候補 = 自分以外の全メンバー名（双方向）
        members = [(n, f) for n, f in cl["names"]]
        out.append({
            "names": cl["names"], "members": members,
            "occurrences": occ_rows, "references": references,
        })
    return out


def _render_page_cells(root: Path, needed: set[tuple[str, str, str]]
                       ) -> dict[tuple[str, str, str], str]:
    """(page_id, column_index, field) -> セル画像 data URI。ページごとに1回だけ
    セグメンテーションする。画像が無い・列外のセルは省略（キーが無ければ空表示）。"""
    layout = build_cell_layout()
    field_pos = _field_cell_pos(layout)
    entries = batch.load_manifest()
    if not entries:
        entries = batch.bootstrap_manifest(root)
    by_page = {e["page_id"]: e for e in entries}

    wanted: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for pid, ci, field in needed:
        wanted[pid].add((ci, field))

    out: dict[tuple[str, str, str], str] = {}
    for pid, cells_wanted in wanted.items():
        e = by_page.get(pid)
        if e is None:
            continue
        spread = cv2.imread(str(root / e["image"]))
        if spread is None:
            continue
        right, left = segment.split_spread(spread)
        page_bgr = right if e["side"] == "right" else left
        bounds = segment.build_column_bounds(page_bgr, header_band_frac=HEADER_BAND)
        columns = [segment.crop_column_dewarped(page_bgr, b) for b in bounds]
        grid = segment.build_row_grid(columns, len(layout),
                                      header_band_frac=HEADER_BAND)
        for ci, field in cells_wanted:
            if not ci.isdigit():
                continue
            col = int(ci)
            cell_pos = field_pos.get(field)
            if col >= len(columns) or cell_pos is None:
                continue
            cells = segment.crop_cells(columns[col], grid[col])
            cell = cells[cell_pos]
            spans = segment.split_cell_line_spans(
                cell, max_lines=layout[cell_pos]["max_lines"])
            out[(pid, ci, field)] = _thumb_uri(cell, spans)
    return out


# ---------------------------------------------------------------------------
# 採用の反映（manual を外科的に修正 ＋ レポート）
# ---------------------------------------------------------------------------

REPORT_PATH = "output/name_audit_report.csv"
REPORT_COLUMNS = ["applied_at", "mode", "page_id", "column_index", "uma_mei",
                  "field", "entry_index", "correct_name", "old_value",
                  "new_value"]


def _decision_mode(d: dict) -> str:
    """振り分け。'manual'（翻刻ミス→manual修正）/ 'errata'（原本の誤字・表記揺れ→
    errata登録）。未指定は後方互換で 'manual'。"""
    m = d.get("mode", "manual")
    return "errata" if m == "errata" else "manual"


def _corrected_cell(printed: str, field: str, vocab: list[str],
                    ds: list[dict]) -> tuple[str | None, str, str]:
    """1セルに対する複数の決定（同セル内の複数エントリ・自由入力）から、修正後の
    セル全文を作る。返り値 (corrected|None, correct_names, evidence)。

    自由入力（new_cell）があればそれを最終値にする（混在時は自由入力優先＝全文指定）。
    なければ entry_index 昇順に apply_name_correction を積み、種類トークン・他エントリ・
    折り返しを保ったまま各エントリ名を差し替える。1つでも再構成不能なら None。
    """
    frees = [str(d["new_cell"]).strip() for d in ds if "new_cell" in d]
    evid = "; ".join(s for s in (d.get("evidence", "") for d in ds) if s)
    if frees:
        return frees[-1], "", evid
    cur = printed
    names = []
    for d in sorted(ds, key=lambda x: int(x.get("entry_index", 0))):
        name = str(d.get("correct_name", "")).strip()
        if not name:
            return None, "", "修正先が空です"
        new, ok, reason = apply_name_correction(
            cur, field, vocab, int(d["entry_index"]), name)
        if not ok:
            return None, "", reason
        cur, _ = new, names.append(name)
    return cur, "／".join(names), evid


def apply_corrections(root: Path, decisions: list[dict],
                      now: datetime.datetime | None = None) -> dict:
    """採用された修正を反映する。決定は2系統（振り分けは各決定の mode）:

      - mode="manual"（既定・翻刻ミス）: manual の血統3欄の該当セルを外科的に修正。
          名前置換 {page_id, column_index, field, entry_index, correct_name}
          自由入力 {page_id, column_index, field, new_cell}
      - mode="errata"（原本の誤字・表記揺れ）: **manual は原本どおり保持**し、
          samples/errata.csv に printed→corrected をセル単位で登録（非破壊・§3.15）。
          決定の形は manual と同じ（＋任意の evidence）。corrected は printed に
          置換を適用した全文（§3.22 の混在セルにも対応：同セルの複数エントリを
          まとめて1つの corrected にする）。

    どちらも他項目・output は触らない。manual は書き込み前に samples/backup/ へ
    退避。変更は output/name_audit_report.csv に追記。返り値に変更一覧とエラーを含む。
    """
    vocab = nd.load_breed_vocab()
    now = now or datetime.datetime.now()
    ts = now.strftime("%Y%m%d-%H%M%S")
    applied_at = now.strftime("%Y-%m-%d %H:%M:%S")

    by_page: dict[str, list[dict]] = defaultdict(list)
    for d in decisions:
        pid = d.get("page_id", "")
        if not PAGE_ID_RE.fullmatch(pid):
            raise ValueError(f"page_id が不正です: {pid!r}")
        if d.get("field") not in PEDIGREE_FIELDS:
            raise ValueError(f"field が不正です: {d.get('field')!r}")
        by_page[pid].append(d)

    samples = root / "samples"
    backup_dir = samples / "backup"
    changes: list[dict] = []
    errors: list[str] = []
    errata_by_page: dict[str, list[dict]] = {}

    for pid, ds in by_page.items():
        man = samples / f"{pid}_manual.csv"
        if not man.exists():
            errors.append(f"manual がありません: {pid}")
            continue
        with open(man, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
            rows = list(reader)
        by_idx = {str(r.get("column_index", "")): r for r in rows}
        # errata の printed は「版面どおりの翻刻値」＝この batch の manual 編集前の値
        orig = {(str(r.get("column_index", "")), fld): (r.get(fld, "") or "")
                for r in rows for fld in PEDIGREE_FIELDS}

        manual_ds = [d for d in ds if _decision_mode(d) == "manual"]
        errata_ds = [d for d in ds if _decision_mode(d) == "errata"]

        # --- manual（外科的に manual を修正） ---
        page_changes: list[dict] = []
        for d in manual_ds:
            ci = str(d["column_index"])
            field = d["field"]
            row = by_idx.get(ci)
            if row is None:
                errors.append(f"{pid} 列{ci} が見つかりません")
                continue
            old = row.get(field, "") or ""
            if "new_cell" in d:
                new = str(d["new_cell"]).strip()
                correct_name = ""
            else:
                ei = int(d["entry_index"])
                correct_name = str(d.get("correct_name", "")).strip()
                if not correct_name:
                    errors.append(f"{pid} 列{ci} {field}: 修正先が空です")
                    continue
                new, ok, reason = apply_name_correction(
                    old, field, vocab, ei, correct_name)
                if not ok:
                    errors.append(f"{pid} 列{ci} {field}: {reason}")
                    continue
            if new == old:
                continue
            row[field] = new
            page_changes.append({
                "applied_at": applied_at, "mode": "manual", "page_id": pid,
                "column_index": ci, "uma_mei": row.get("uma_mei", "") or "",
                "field": field, "entry_index": d.get("entry_index", ""),
                "correct_name": correct_name, "old_value": old,
                "new_value": new,
            })
        if page_changes:
            backup_dir.mkdir(parents=True, exist_ok=True)
            backup = backup_dir / f"{pid}_manual.{ts}.csv"
            n = 1
            while backup.exists():
                backup = backup_dir / f"{pid}_manual.{ts}-{n}.csv"
                n += 1
            man.replace(backup)
            with open(man, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                w.writeheader()
                w.writerows(rows)
            changes.extend(page_changes)

        # --- errata（manual は保持・errata.csv に登録） ---
        grp: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for d in errata_ds:
            grp[(str(d["column_index"]), d["field"])].append(d)
        for (ci, field), gds in grp.items():
            printed = orig.get((ci, field), "")
            corrected, names, ev = _corrected_cell(printed, field, vocab, gds)
            if corrected is None:
                errors.append(f"{pid} 列{ci} {field}(エラッタ): {ev}")
                continue
            if corrected == printed:
                continue
            errata_by_page.setdefault(pid, []).append({
                "column_index": ci, "field": field, "kind": "誤字",
                "printed": printed, "corrected": corrected, "evidence": ev,
            })
            changes.append({
                "applied_at": applied_at, "mode": "errata", "page_id": pid,
                "column_index": ci,
                "uma_mei": (by_idx.get(ci) or {}).get("uma_mei", "") or "",
                "field": field, "entry_index": "", "correct_name": names,
                "old_value": printed, "new_value": corrected,
            })

    # errata の書き込みは既存の非破壊 upsert を再利用（backup・他セル保持・§3.15）
    if errata_by_page:
        from tools import review_server as rs  # 遅延 import（循環回避）
        import io
        for pid, entries in errata_by_page.items():
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=[
                "column_index", "field", "kind", "printed", "corrected",
                "evidence"])
            w.writeheader()
            w.writerows(entries)
            try:
                rs.merge_errata(pid, buf.getvalue(), root, now=now)
            except (ValueError, OSError) as e:
                errors.append(f"{pid} エラッタ書き込み失敗: {e}")

    if changes:
        _append_report(root, changes)
    return {"ok": True, "changes": changes, "errors": errors,
            "updated": len(changes)}


def _append_report(root: Path, changes: list[dict]) -> None:
    path = root / REPORT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with open(path, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REPORT_COLUMNS, extrasaction="ignore")
        if new_file:
            w.writeheader()
        w.writerows(changes)


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

_TEMPLATE = """<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>馬名の類似監査（コーパス掃除）</title>
<style>
 body{font-family:"Hiragino Sans","Yu Gothic",Meiryo,sans-serif;margin:0;background:#f5f5f2;color:#222}
 header{position:sticky;top:0;background:#fff;border-bottom:2px solid #ccc;padding:10px 14px;z-index:10}
 header h1{font-size:16px;margin:0 0 4px}
 #progress{font-size:13px;color:#555}
 button#save{font-size:14px;padding:8px 16px;margin-top:6px;background:#1b7f2e;color:#fff;border:1px solid #145a20;border-radius:4px;cursor:pointer}
 button#save:disabled{opacity:.5}
 p.help{font-size:12px;color:#666;margin:6px 0 0}
 a.toggle{font-size:12px;color:#1558b0}
 .card{background:#fff;margin:14px 10px;border:1px solid #ddd;border-radius:6px;padding:10px 12px}
 .card>h2{font-size:15px;margin:0 0 2px;line-height:1.6}
 .card>h2 .n{display:inline-block;margin-right:12px;white-space:nowrap}
 .card>h2 .n.min{color:#b00;font-weight:bold}
 .card>h2 .n.maj{color:#146c2e;font-weight:bold}
 .card>h2 .fq{color:#888;font-weight:normal;font-size:12px}
 .card>.sub{font-size:12px;color:#888;margin:0 0 8px}
 .occ{display:flex;gap:12px;align-items:flex-start;flex-wrap:wrap;border-top:1px dashed #eee;padding:8px 0}
 .imgwrap{border:1px solid #ccc;background:#fff;max-height:260px;overflow:auto;flex:0 0 auto}
 .imgwrap img{display:block}
 .noimg{color:#aaa;font-size:12px;padding:18px 8px;border:1px dashed #ddd}
 .vals{flex:1;min-width:240px}
 .meta{font-size:12px;color:#777;margin:0 0 3px}
 .raw{font-size:12px;color:#555;margin:2px 0;word-break:break-all}
 select.dec{font-size:14px;padding:6px;margin-top:4px;max-width:100%}
 select.dec.man{background:#e7f6ea;border:1px solid #1b7f2e}
 select.dec.err{background:#fdeede;border:1px solid #c07a1b}
 input.free,input.evi{font-size:15px;padding:7px;width:100%;box-sizing:border-box;border:1px solid #bbb;border-radius:3px;margin-top:4px;display:none}
 input.free.show,input.evi.show{display:block}
 input.evi{font-size:13px;border-color:#c07a1b;background:#fffdf8}
 .ebadge{display:inline-block;font-size:11px;background:#c07a1b;color:#fff;border-radius:3px;padding:1px 6px;margin-left:6px}
 .refs{margin-top:8px;border-top:1px solid #eee;padding-top:6px}
 .refs .lbl{font-size:12px;color:#666;margin-bottom:4px}
 .refrow{display:flex;gap:10px;flex-wrap:wrap}
 .ref{border:1px solid #ddd;border-radius:5px;padding:4px 6px;background:#fafafa;font-size:12px;text-align:center}
 .ref .cn{font-weight:bold;color:#146c2e}
 .ref .cm{color:#999;font-size:11px}
 .ref img{display:block;max-height:150px;margin:3px auto 0;border:1px solid #eee}
 #toast{position:fixed;left:50%;bottom:20px;transform:translateX(-50%);padding:10px 18px;border-radius:6px;background:#2e7d32;color:#fff;opacity:0;transition:opacity .3s;z-index:100;max-width:92%}
 #toast.show{opacity:1}#toast.error{background:#c0392b}
 #report{margin:12px 10px;font-size:12px;color:#333}
 #report table{border-collapse:collapse;width:100%}
 #report td,#report th{border:1px solid #ddd;padding:3px 6px;text-align:left;word-break:break-all}
 @media(max-width:700px){.occ{flex-direction:column}.imgwrap{max-width:100%}.imgwrap img{max-width:100%;height:auto}}
</style></head><body>
<header>
 <h1>馬名の類似監査（コーパス掃除）</h1>
 <span id="progress"></span>
 <div><button id="save">採用を反映</button></div>
 <p class="help">似た血統名のクラスタごとに、低頻度の綴りを編集行に、高頻度の綴りを参照に並べました。
 各出現の扱いを2系統から選べます:
 <b>翻刻ミス→manual修正</b>（原本と食い違う＝コーパス汚染。manual を直す）／
 <b>原本の誤字・表記揺れ→エラッタ</b>（翻刻は原本どおり保持し errata.csv に printed→corrected を記録・非破壊）。
 修正先は自分以外のどのメンバーにも向けられます（双方向。多数派→少数派も可）。原本で必ず確認すること。 __TOGGLE__</p>
</header>
<div id="report"></div>
__CARDS__
<div id="toast"></div>
<script>
// 画像は重複排除して1回だけ埋め込み、data-img の添字で参照する（同じ候補が
// 多数のカードに出るため、直接 src 埋め込みだと HTML が肥大する）。
const IMG=__IMGDATA__;
document.querySelectorAll('img[data-img]').forEach(i=>{const u=IMG[+i.dataset.img];if(u)i.src=u;});
function decMode(v){return v.startsWith('err:')||v==='freeerr'?'err':(v==='keep'?'':'man');}
function updateProgress(){
  const sels=[...document.querySelectorAll('select.dec')];
  const man=sels.filter(s=>decMode(s.value)==='man').length;
  const err=sels.filter(s=>decMode(s.value)==='err').length;
  document.getElementById('progress').textContent='manual修正 '+man+' 件 / エラッタ '+err+' 件 / 編集セル '+sels.length+' 件';
}
document.querySelectorAll('.occ').forEach(occ=>{
  const sel=occ.querySelector('select.dec');
  const free=occ.querySelector('input.free');
  const evi=occ.querySelector('input.evi');
  const key='nameaudit::'+sel.dataset.occ;
  const saved=localStorage.getItem(key);
  if(saved!==null){sel.value=saved; if([...sel.querySelectorAll('option')].every(o=>o.value!==saved)){sel.value='keep';}}
  function sync(){
    const mode=decMode(sel.value);
    sel.classList.toggle('man',mode==='man');
    sel.classList.toggle('err',mode==='err');
    free.classList.toggle('show',sel.value==='freeman'||sel.value==='freeerr');
    evi.classList.toggle('show',mode==='err');
    localStorage.setItem(key,sel.value);
    updateProgress();
  }
  sel.addEventListener('change',sync);
  const fkey='nameaudit-free::'+sel.dataset.occ;
  const fsaved=localStorage.getItem(fkey); if(fsaved!==null) free.value=fsaved;
  free.addEventListener('input',()=>localStorage.setItem(fkey,free.value));
  const ekey='nameaudit-evi::'+sel.dataset.occ;
  const esaved=localStorage.getItem(ekey); if(esaved!==null) evi.value=esaved;
  evi.addEventListener('input',()=>localStorage.setItem(ekey,evi.value));
  sync();
});
updateProgress();
let tt=null;
function toast(msg,ok){const t=document.getElementById('toast');t.textContent=msg;t.classList.toggle('error',!ok);t.classList.add('show');clearTimeout(tt);tt=setTimeout(()=>t.classList.remove('show'),ok?6000:9000);}
function esc(s){return (s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;');}
function renderReport(changes){
  if(!changes||!changes.length){document.getElementById('report').innerHTML='';return;}
  let h='<h2 style="font-size:14px;margin:8px 4px">反映したレポート ('+changes.length+'件)</h2>';
  h+='<table><tr><th>種別</th><th>ページ</th><th>列</th><th>馬</th><th>項目</th><th>変更前</th><th>変更後</th></tr>';
  for(const c of changes){h+='<tr><td>'+(c.mode==='errata'?'エラッタ':'manual')+'</td><td>'+esc(c.page_id)+'</td><td>'+esc(c.column_index)+'</td><td>'+esc(c.uma_mei)+'</td><td>'+esc(c.field)+'</td><td>'+esc(c.old_value)+'</td><td>'+esc(c.new_value)+'</td></tr>';}
  h+='</table><p class="help">output/name_audit_report.csv にも追記しました。エラッタは samples/errata.csv に登録（manual は原本どおり保持）。反映済みは再読込で消えます。</p>';
  document.getElementById('report').innerHTML=h;
  document.getElementById('report').scrollIntoView({behavior:'smooth'});
}
document.getElementById('save').addEventListener('click',async()=>{
  const decisions=[];
  document.querySelectorAll('.occ').forEach(occ=>{
    const sel=occ.querySelector('select.dec');
    const v=sel.value; if(v==='keep') return;
    const mode=decMode(v);
    const d={mode:mode==='err'?'errata':'manual',page_id:sel.dataset.pid,column_index:sel.dataset.col,field:sel.dataset.field,entry_index:parseInt(sel.dataset.ei,10)};
    if(v==='freeman'||v==='freeerr'){
      const free=occ.querySelector('input.free');
      if(!free.value.trim()) return;
      d.new_cell=free.value.trim();
    }else if(v.startsWith('man:')){ d.correct_name=v.slice(4);
    }else if(v.startsWith('err:')){ d.correct_name=v.slice(4);
    }else return;
    if(mode==='err'){ const evi=occ.querySelector('input.evi'); d.evidence=evi.value.trim(); }
    decisions.push(d);
  });
  if(!decisions.length){toast('修正指定がありません',false);return;}
  const nErr=decisions.filter(d=>d.mode==='errata').length;
  if(!confirm(decisions.length+'件を反映します（うちエラッタ '+nErr+'件）。よろしいですか？')) return;
  const btn=document.getElementById('save');btn.disabled=true;
  try{
    const res=await fetch(location.pathname.replace(/\\/$/,'')+'/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({decisions})});
    const data=await res.json().catch(()=>({}));
    if(!res.ok||!data.ok) throw new Error(data.error||('HTTP '+res.status));
    renderReport(data.changes);
    const applied=new Set(data.changes.map(c=>c.page_id+'|'+c.column_index+'|'+c.field));
    Object.keys(localStorage).filter(k=>k.startsWith('nameaudit')).forEach(k=>{
      const rest=(k.split('::')[1]||'').split('|'); if(applied.has(rest.slice(0,3).join('|'))) localStorage.removeItem(k);
    });
    let msg='反映しました: '+data.updated+'件。';
    if(data.errors&&data.errors.length) msg+=' 未反映(要確認) '+data.errors.length+'件。';
    toast(msg,true);
    if(data.errors&&data.errors.length) console.warn('未反映:',data.errors);
  }catch(e){toast('反映に失敗: '+e.message,false);}finally{btn.disabled=false;}
});
</script></body></html>"""


def _card_html(card: dict, ref) -> str:
    """カード1枚のHTML。ref(uri)->int は画像の重複排除用の添字を返す（uri空なら None）。"""
    e = html.escape

    def img_tag(uri, alt):
        i = ref(uri)
        return f'<img data-img="{i}" alt="{alt}">' if i is not None else ""

    # 見出し: クラスタの全メンバー名（少数派=赤・多数派=緑）
    head = []
    for name, f in card["names"]:
        cls = "min" if f <= MINORITY_MAX else ("maj" if f >= MAJORITY_MIN else "")
        head.append(f'<span class="n {cls}">{e(name)}'
                    f'<span class="fq"> ×{f}</span></span>')

    occ_html = []
    for o in card["occurrences"]:
        others = [(m, f) for m, f in card["members"] if m != o["name"]]
        opts = ['<option value="keep">そのまま（正しい・変更なし）</option>']
        if o["recon_ok"] and others:
            man = "".join(
                f'<option value="man:{e(m, quote=True)}">'
                f'→ {e(m)} に直す（×{f}）</option>' for m, f in others)
            err = "".join(
                f'<option value="err:{e(m, quote=True)}">'
                f'→ {e(m)}（×{f}）</option>' for m, f in others)
            opts.append(f'<optgroup label="翻刻ミス→manual修正">{man}</optgroup>')
            opts.append(f'<optgroup label="原本の誤字・表記揺れ→エラッタ">{err}'
                        f'</optgroup>')
        opts.append('<option value="freeman">自由入力（manual修正）…</option>')
        opts.append('<option value="freeerr">自由入力（エラッタ登録）…</option>')
        role = f'（{o["role"]}）' if o["role"] else ""
        tag = img_tag(o["img_uri"], "cell")
        img = (f'<div class="imgwrap">{tag}</div>' if tag
               else '<div class="noimg">（画像なし）</div>')
        badge = (f'<span class="ebadge">エラッタ登録済: '
                 f'{e(o["errata_corrected"])}</span>'
                 if o.get("errata_corrected") else "")
        occ_html.append(f"""
  <div class="occ">
    {img}
    <div class="vals">
      <p class="meta">{e(o['page_id'])} 列{e(o['column_index'])} ·
        {e(o['field_label'])}{role} · {e(o['uma_mei'])}{badge}</p>
      <p class="raw">セル: {e(o['raw_cell'])}</p>
      <select class="dec" data-occ="{e(o['occ_id'], quote=True)}"
              data-pid="{e(o['page_id'], quote=True)}"
              data-col="{e(o['column_index'], quote=True)}"
              data-field="{e(o['field'], quote=True)}"
              data-ei="{o['entry_index']}">{''.join(opts)}</select>
      <input class="free" placeholder="正しいセル全文（原本どおり）"
             value="{e(o['raw_cell'], quote=True)}">
      <input class="evi" placeholder="エラッタの根拠（例: 他資料で標準は◯◯）">
    </div>
  </div>""")

    refs = ""
    if card["references"]:
        rh = "".join(
            f'<div class="ref"><span class="cn">{e(r["name"])}</span>'
            f' <span class="cm">×{r["freq"]}</span>'
            f'<div class="cm">{e(r["meta"])}</div>{img_tag(r["img_uri"], "ref")}'
            f'</div>' for r in card["references"])
        refs = (f'<div class="refs"><div class="lbl">高頻度メンバー（標準とみられる'
                f'・参照。修正先に選べます）</div><div class="refrow">{rh}</div></div>')

    return (f'<div class="card"><h2>{"".join(head)}</h2>'
            f'<p class="sub">同クラスタ内の似た綴り。どれが誤り／標準か原本で確認</p>'
            f'{"".join(occ_html)}{refs}</div>')


def build_html(root: Path, show_all: bool = False) -> str:
    cards = collect(root, show_all=show_all)
    toggle = ('<a class="toggle" href="?all=1">より広く全クラスタを表示</a>'
              if not show_all else
              '<a class="toggle" href="?">少数派 vs 多数派のみ</a>')

    # 画像の重複排除: 同じ data URI は一度だけ IMG 配列に入れ、img は添字で参照する。
    img_list: list[str] = []
    img_ids: dict[str, int] = {}

    def ref(uri: str):
        if not uri:
            return None
        i = img_ids.get(uri)
        if i is None:
            i = len(img_list)
            img_ids[uri] = i
            img_list.append(uri)
        return i

    if not cards:
        body = ('<div class="card"><h2>似た馬名の組はありません 🎉</h2>'
                '<p class="help">' +
                ('全クラスタを走査しても該当なし。' if show_all else
                 '少数派 vs 多数派の疑わしい組は見つかりませんでした。'
                 '<a class="toggle" href="?all=1">より広く見る</a>') +
                '</p></div>')
    else:
        body = "".join(_card_html(c, ref) for c in cards)
    img_data = "[" + ",".join(f'"{u}"' for u in img_list) + "]"
    return (_TEMPLATE.replace("__CARDS__", body)
            .replace("__TOGGLE__", toggle)
            .replace("__IMGDATA__", img_data))


# ---------------------------------------------------------------------------
# CLI（サーバなしの確認用。採用の反映はサーバ経由の POST のみ）
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="正解データの類似馬名を洗い出す監査（提案のみ・反映はサーバ経由）")
    sub = parser.add_subparsers(dest="command", required=True)
    p_list = sub.add_parser("list", help="変種クラスタをコンソールに列挙")
    p_list.add_argument("--all", action="store_true",
                        help="より広く全クラスタ（既定は少数派vs多数派）")
    p_html = sub.add_parser("html", help="監査HTMLをファイルに書き出す（file:閲覧用）")
    p_html.add_argument("--out", type=Path, required=True)
    p_html.add_argument("--all", action="store_true")
    args = parser.parse_args()

    root = batch.ROOT
    if args.command == "list":
        vocab = nd.load_breed_vocab()
        occ = collect_occurrences(root, vocab)
        clusters = build_clusters(occ, show_all=args.all)
        print(f"=== 変種クラスタ {len(clusters)} 件"
              f"（{'全' if args.all else '少数派vs多数派'}） ===")
        for c in clusters:
            print("  " + " / ".join(f"{n}×{f}" for n, f in c["names"]))
    elif args.command == "html":
        html_text = build_html(root, show_all=args.all)
        args.out.write_text(html_text, encoding="utf-8")
        print(f"書き出しました: {args.out}")


if __name__ == "__main__":
    main()
