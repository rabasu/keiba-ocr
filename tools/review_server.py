"""
review_server.py

スマホからOCRレビューを回すためのローカルHTTPサーバ（CLAUDE.md §3.10
Layer 4 のスマホ経路。標準ライブラリのみ・新規依存なし）。

使い方:
    python -m tools.review_server [--port 8787] [--host 0.0.0.0] [--token XXX]

起動すると接続用URL（localhost / LAN IP）を表示する。外出先からは
Tailscale 等でユーザーが接続する想定だが、実装は接続手段に依存しない。
トークン付きURLパス（/t/<token>/...）を保険として必須にし、トークン
不一致はすべて404にする（存在自体を明かさない）。

設計方針:
    - レビューHTMLは tools/make_review_html.build_html() を**リクエスト時に
      呼んで動的生成**する。file: 用の事前生成HTMLを配るのではなく都度
      作るのは、Layer 3 の辞書（samples/*_manual.csv 由来）と Layer 2 の
      ルール（config/validation.yaml）が育つたびに、提案・フラグへ自動で
      反映させるため。生成は数秒かかるので、入力のmtime群をキーにした
      メモリキャッシュを持つ。
    - 保存（POST /save/）は samples/<page_id>_manual.csv への直接書き込み。
      レビュー済み正解データの誤破壊を防ぐため、既存ファイルは必ず
      samples/backup/ にタイムスタンプ付きで退避してから上書きする。
      書き込みは BOM付きUTF-8（utf-8-sig。既存の正解データ・Excel運用と
      同じ流儀）。
    - ページ台帳は tools/batch.py のマニフェストをリクエストごとに
      読み直す（batch ocr が並行して進んでも一覧が追随する。
      refresh_manual_status により保存直後の一覧にも「済」が反映される）。
    - page_id はルーティング正規表現（^page\\d+_(right|left)$）で検証し、
      ファイル名に使う直前にも再検証する（ディレクトリトラバーサル対策）。
"""

import argparse
import csv
import datetime
import html
import io
import json
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools import batch  # noqa: E402
from tools import make_review_html as review  # noqa: E402
from tools import validate_csv as vcsv  # noqa: E402

PAGE_ID_RE = re.compile(r"^page\d+_(right|left)$")


# ---------------------------------------------------------------------------
# ルーティング・保存の純粋部分（HTTPに依存しない。テスト対象）
# ---------------------------------------------------------------------------

def route(path: str, token: str) -> tuple[str, str | None] | None:
    """
    リクエストパスを (action, page_id) に解釈する。該当なしは None（=404）。

    action は "index" / "review" / "save"。トークンは secrets.compare_digest
    で照合する（URLパスに載せる時点でタイミング攻撃の実害はほぼ無いが、
    比較の作法として）。page_id は PAGE_ID_RE に完全一致しない限り
    受け付けない（"../" 等はここで落ちる）。
    """
    path = path.split("?", 1)[0].split("#", 1)[0]
    m = re.match(r"^/t/([^/]+)(/.*)?$", path)
    if m is None:
        return None
    # bytes 同士で比較する（compare_digest は非ASCIIの str を受け付けず
    # TypeError になる。リクエスト行は外部入力なので例外にせず不一致扱い）
    if not secrets.compare_digest(
        m.group(1).encode("utf-8", "replace"), token.encode("utf-8")
    ):
        return None
    rest = m.group(2) or "/"
    if rest == "/":
        return ("index", None)
    # 登録区分（kubun_touroku）の未確定セルだけをまとめてレビューする専用ページ
    # （tools/kubun_review.py）。通常レビューと違い output を触らず、保存も
    # manual の登録区分列だけを外科的に upsert する（2026-07-23）。
    if rest == "/kubun18":
        return ("kubun18", None)
    if rest == "/kubun18/save":
        return ("kubun18_save", None)
    # 血統名の類似監査（コーパス掃除。tools/name_audit.py）。通常レビューと違い
    # output を触らず、血統3欄の1セル（さらにセル内の1エントリ）だけを外科的に
    # upsert する（2026-07-24）。
    # 3巻実証の正解データ作り（7春・7秋。tools/pilot_gt.py）。保存先は samples/pilot/。
    if rest == "/pgt":
        return ("pgt", None)
    m3 = re.match(r"^/pgt/(review|save)/([^/]+)$", rest)
    if m3 is not None:
        from tools.pilot_gt import PID_RE
        if not PID_RE.fullmatch(m3.group(2)):
            return None
        return ("pgt_" + m3.group(1), m3.group(2))
    # 3巻実証の本番の確認画面（スマホでセルを1枚ずつ。tools/pilot_review.py）。
    # 保存先は samples/pilot/review/decisions.csv。
    if rest == "/pr":
        return ("pr", None)
    if rest in ("/pr/queue", "/pr/save", "/pr/undo", "/pr/rebuild"):
        return ("pr_" + rest[4:], None)
    m4 = re.match(r"^/pr/img/([^/]+)/([a-z_]+)$", rest)
    if m4 is not None:
        from urllib.parse import unquote
        from tools.pilot_review import ROW_ID_RE
        rid = unquote(m4.group(1))
        if not ROW_ID_RE.fullmatch(rid):
            return None
        return ("pr_img", f"{rid}|{m4.group(2)}")
    if rest == "/nameaudit":
        return ("nameaudit", None)
    if rest == "/nameaudit/save":
        return ("nameaudit_save", None)
    # HackGen フォント（レビューUIの仮名判別用。webフォントとして配信し、
    # ブラウザに長期キャッシュさせる。assets/fonts/ が無ければ 404＝CSSは既定
    # フォントにフォールバック）。
    if rest == "/font/hackgen.woff2":
        return ("font", None)
    m2 = re.match(r"^/(review|save)/([^/]+)$", rest)
    if m2 is None or not PAGE_ID_RE.fullmatch(m2.group(2)):
        return None
    return (m2.group(1), m2.group(2))


def parse_save_payload(body: bytes) -> tuple[str, str, str]:
    """
    POSTボディの JSON {manual_csv, diff_csv, errata_csv} を検証して返す。
    壊れていれば ValueError（ハンドラが400にする）。
    errata_csv は省略可（旧UIからの保存との後方互換）。
    """
    try:
        data = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"JSONを解釈できません: {e}")
    if not isinstance(data, dict):
        raise ValueError("JSONオブジェクトではありません")
    manual = data.get("manual_csv")
    diff = data.get("diff_csv", "")
    errata = data.get("errata_csv", "")
    # 空の manual_csv は全消し保存になるので受け付けない（誤操作対策）
    if not isinstance(manual, str) or not manual.strip():
        raise ValueError("manual_csv が空か、文字列ではありません")
    if not isinstance(diff, str):
        raise ValueError("diff_csv が文字列ではありません")
    if not isinstance(errata, str):
        raise ValueError("errata_csv が文字列ではありません")
    return manual, diff, errata


def merge_errata(
    page_id: str,
    errata_csv: str,
    root: Path,
    now: datetime.datetime | None = None,
) -> int:
    """
    レビューUIから送られたエラッタ（確認済みの原本側誤字。CLAUDE.md §3.15）を
    samples/errata.csv に**セル単位で upsert** する。

    - ペイロードに現れないセルの既存登録は維持する（別端末・別セッションで
      登録したものを消さないため。UIは「その端末で触ったセル」だけを送る）。
    - corrected が空の行は登録解除の指示として扱い、該当セルを削除する。
    - kind は「誤字」（原本の印字が誤り）/「推定」（判読不能・他資料から
      推定）の2値。欠落・未知の値は「誤字」に落とす（旧UIとの後方互換）。
    - 他ページの登録には触れない。
    - 既存ファイルは samples/backup/ に退避してから書き換える
      （manual CSV と同じ誤破壊防止）。

    戻り値: マージ後の、このページの登録件数。
    """
    if not PAGE_ID_RE.fullmatch(page_id):
        raise ValueError(f"page_id が不正です: {page_id!r}")
    payload_rows = list(csv.DictReader(
        io.StringIO(errata_csv.lstrip("\ufeff"))))
    entries = vcsv.load_errata(root / "samples" / "errata.csv")
    date = (now or datetime.datetime.now()).strftime("%Y-%m-%d")
    changed = False
    for r in payload_rows:
        col = str(r.get("column_index", "")).strip()
        field = (r.get("field") or "").strip()
        if not col or not field:
            continue
        key = (page_id, col, field)
        corrected = (r.get("corrected") or "").strip()
        if not corrected:
            changed |= entries.pop(key, None) is not None
        else:
            kind = (r.get("kind") or "").strip()
            if kind not in vcsv.ERRATA_KINDS:
                kind = "誤字"
            new = {"page_id": page_id, "column_index": col, "field": field,
                   "kind": kind, "printed": r.get("printed", ""),
                   "corrected": corrected,
                   "evidence": r.get("evidence", ""), "date": date}
            old = entries.get(key)
            # 内容が同じなら date も含めて触らない（無変更保存で履歴を汚さない）
            if old is None or any(old.get(k, "") != new[k]
                                  for k in ("kind", "printed",
                                            "corrected", "evidence")):
                entries[key] = new
                changed = True
    n_page = sum(1 for k in entries if k[0] == page_id)
    if not changed:
        return n_page

    errata_path = root / "samples" / "errata.csv"
    if errata_path.exists():
        ts = (now or datetime.datetime.now()).strftime("%Y%m%d-%H%M%S")
        backup_dir = root / "samples" / "backup"
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup = backup_dir / f"errata.{ts}.csv"
        n = 1
        while backup.exists():
            backup = backup_dir / f"errata.{ts}-{n}.csv"
            n += 1
        errata_path.replace(backup)
    errata_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=vcsv.ERRATA_COLUMNS,
                            lineterminator="\r\n", extrasaction="ignore")
    writer.writeheader()
    for key in sorted(entries, key=lambda k: (k[0], int(k[1]) if k[1].isdigit()
                                              else 0, k[2])):
        writer.writerow(entries[key])
    errata_path.write_text(buf.getvalue(), encoding="utf-8-sig", newline="")
    return n_page


def save_review(
    page_id: str,
    manual_csv: str,
    diff_csv: str,
    root: Path,
    errata_csv: str = "",
    now: datetime.datetime | None = None,
) -> dict:
    """
    修正版CSVを samples/<page_id>_manual.csv、差分CSVを
    output/<page_id>_diff.csv に BOM付きUTF-8（utf-8-sig）で書く。

    - 既存の manual.csv がある場合は samples/backup/ にタイムスタンプ付きで
      退避してから上書きする（レビュー済み正解データの誤破壊防止）。
      同一秒内の連続保存でも退避が潰れないよう、衝突時は連番を付ける。
    - page_id はファイル名になるため、ルーティングとは別にここでも
      再検証する（この関数を単体で呼ぶ経路への防衛）。
    """
    if not PAGE_ID_RE.fullmatch(page_id):
        raise ValueError(f"page_id が不正です: {page_id!r}")

    samples_dir = root / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    manual_path = samples_dir / f"{page_id}_manual.csv"
    if manual_path.exists():
        ts = (now or datetime.datetime.now()).strftime("%Y%m%d-%H%M%S")
        backup_dir = samples_dir / "backup"
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup = backup_dir / f"{page_id}_manual.{ts}.csv"
        n = 1
        while backup.exists():
            backup = backup_dir / f"{page_id}_manual.{ts}-{n}.csv"
            n += 1
        manual_path.replace(backup)

    # - クライアントが先頭にBOMを含めて送ってきても二重BOMにしない
    #   （utf-8-sig の書き込みが必ず1つだけBOMを付ける）
    # - newline="": レビューUIのJSは行区切りを "\r\n" で組み立てて送る。
    #   既定（newline=None）だと Windows では "\n"→os.linesep の変換で
    #   "\r\n" が "\r\r\n" に化けるため、受け取った文字列をそのまま書く
    manual_path.write_text(manual_csv.lstrip("\ufeff"),
                           encoding="utf-8-sig", newline="")
    out_dir = root / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{page_id}_diff.csv").write_text(
        diff_csv.lstrip("\ufeff"), encoding="utf-8-sig", newline="")
    result = {"ok": True, "path": f"samples/{manual_path.name}"}
    # \u30a8\u30e9\u30c3\u30bf\uff08\u3053\u306e\u30da\u30fc\u30b8\u5206\u306e\u30bb\u30eb\u5358\u4f4d upsert\u3002\u8a73\u7d30\u306f merge_errata\uff09\u3002
    # \u30da\u30a4\u30ed\u30fc\u30c9\u306b\u30c7\u30fc\u30bf\u884c\u304c\u7121\u3051\u308c\u3070\u30d5\u30a1\u30a4\u30eb\u306b\u89e6\u3089\u306a\u3044\u3002
    if errata_csv.strip():
        n = merge_errata(page_id, errata_csv, root, now=now)
        result["errata"] = n
        if n:
            result["path"] += f"\uff08\u30a8\u30e9\u30c3\u30bf {n} \u4ef6\uff09"
    return result


# ---------------------------------------------------------------------------
# 一覧ページ（マニフェスト → HTML。純粋関数。テスト対象）
# ---------------------------------------------------------------------------

_INDEX_TEMPLATE = """<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OCRレビュー一覧</title>
<style>
  body { font-family: "Hiragino Sans", "Yu Gothic", Meiryo, sans-serif;
         margin: 0; background: #f5f5f2; color: #222; }
  header { background: #fff; border-bottom: 2px solid #ccc; padding: 12px 16px; }
  header h1 { font-size: 17px; margin: 0; }
  header p { font-size: 12px; color: #777; margin: 4px 0 0; }
  h2 { font-size: 14px; margin: 16px 12px 6px; color: #555; }
  ul { list-style: none; margin: 0 8px; padding: 0; }
  /* スマホの主経路なので1カラム・タップ領域を大きく取る */
  li a { display: flex; justify-content: space-between; align-items: center;
         gap: 8px; background: #fff; border: 1px solid #ddd; border-radius: 6px;
         margin: 6px 4px; padding: 14px 14px; text-decoration: none;
         color: #222; font-size: 15px; }
  li a:active { background: #eef4fb; }
  .meta { font-size: 12px; color: #777; white-space: nowrap; }
  .badge { display: inline-block; font-size: 11px; border-radius: 3px;
           padding: 2px 7px; color: #fff; }
  .badge.pending { background: #c0392b; }
  .badge.done { background: #2e7d32; }
  .empty { margin: 8px 16px; font-size: 13px; color: #777; }
</style>
</head>
<body>
<header>
<h1>OCRレビュー一覧</h1>
<p>レビューHTMLは開くたびに最新の辞書・検証ルールで生成されます
（初回は数秒かかります）。</p>
</header>
__BODY__
</body>
</html>
"""


def _index_item(entry: dict, done: bool) -> str:
    pid = html.escape(entry["page_id"], quote=True)
    flags = entry.get("flags")
    flag_txt = f"フラグ {flags} 件" if flags is not None else "フラグ -"
    badge = ('<span class="badge done">済</span>' if done
             else '<span class="badge pending">待ち</span>')
    # 一覧が /t/<token>（末尾スラッシュ無し）で開かれても壊れないよう
    # 相対でなく token 込みの絶対パスにする（__TOKEN__ は render_index が埋める）
    return (f'<li><a href="/t/__TOKEN__/review/{pid}">'
            f'<span>{pid}</span>'
            f'<span class="meta">{html.escape(flag_txt)} {badge}</span>'
            f'</a></li>')


def render_index(entries: list[dict], token: str) -> str:
    """
    マニフェストから一覧HTMLを作る。「レビュー待ち」（OCR済み・manual無し）を
    上に、レビュー済みは再閲覧用に下に出す。未OCRのページはレビューする
    ものが無いので出さない。
    """
    pending = batch.pending_entries(entries)
    reviewed = [e for e in entries if e["ocr_at"] and e["manual_csv"]]

    # 登録区分の再OCR分（2026-07-23）は全ページ確定済みのため、一覧からの導線は
    # 撤去した。専用ページ（/kubun18）とルートは休眠状態で残す（将来の巻で
    # 登録区分が空のセルが出たら直接URLで再利用できる。tools/kubun_review.py）。
    parts = [f"<h2>レビュー待ち（{len(pending)}）</h2>"]
    if pending:
        parts.append("<ul>" +
                     "".join(_index_item(e, done=False) for e in pending) +
                     "</ul>")
    else:
        parts.append('<p class="empty">レビュー待ちのページはありません。</p>')
    parts.append(f"<h2>レビュー済み（再閲覧・{len(reviewed)}）</h2>")
    if reviewed:
        parts.append("<ul>" +
                     "".join(_index_item(e, done=True) for e in reviewed) +
                     "</ul>")
    else:
        parts.append('<p class="empty">レビュー済みのページはまだありません。</p>')
    # 横断ツール: 血統名の類似監査（コーパス掃除。tools/name_audit.py）。
    parts.append("<h2>横断ツール</h2><ul>"
                 f'<li><a href="/t/{token}/nameaudit">'
                 "<span>馬名の類似監査（コーパス掃除）</span>"
                 '<span class="meta">似た血統名の入力ミスを採用/却下</span>'
                 "</a></li>"
                 f'<li><a href="/t/{token}/pr">'
                 "<span>3巻実証の確認（スマホでセルごとにスワイプ）</span>"
                 '<span class="meta">人が見るセルだけ・判断は samples/pilot/review/</span>'
                 "</a></li>"
                 f'<li><a href="/t/{token}/pgt">'
                 "<span>3巻実証の正解データ作り（7春・7秋・8秋・12春）</span>"
                 '<span class="meta">全項目・ページ単位</span>'
                 "</a></li></ul>")
    body = "\n".join(parts)
    return _INDEX_TEMPLATE.replace("__BODY__", body).replace("__TOKEN__", token)


# ---------------------------------------------------------------------------
# レビューHTMLのメモリキャッシュ
# ---------------------------------------------------------------------------

def cache_key(entry: dict, root: Path) -> tuple:
    """
    レビューHTMLの再生成が必要になる入力の変化を捉えるキー。

    - OCR出力CSVのmtime（再OCRで変わる）
    - samples/*_manual.csv の最大mtime（Layer 3 の辞書はここから都度
      構築されるため、正解データが増える／更新されると提案が変わる）
    - config/validation.yaml のmtime（Layer 2 のフラグが変わる）
    - samples/errata.csv のmtime（エラッタ登録でフラグ免除とプリフィルが
      変わる。保存直後のリロードに最新の登録を反映させるため）
    - samples/ndl/*.json の最大mtime（NDLの2度読み表示。§3.16。取得後の
      リロードでバッジが出るようにする）
    """
    csv_m = (root / entry["csv"]).stat().st_mtime_ns
    manual_m = max(
        (p.stat().st_mtime_ns for p in (root / "samples").glob("*_manual.csv")),
        default=0,
    )
    rules_m = (root / "config" / "validation.yaml").stat().st_mtime_ns
    errata_path = root / "samples" / "errata.csv"
    errata_m = errata_path.stat().st_mtime_ns if errata_path.exists() else 0
    ndl_m = max(
        (p.stat().st_mtime_ns for p in (root / "samples" / "ndl").glob("*.json")),
        default=0,
    )
    return (entry["page_id"], csv_m, manual_m, rules_m, errata_m, ndl_m)


class ReviewCache:
    """page_id → (cache_key, html) のメモリキャッシュ（スレッドセーフ）。"""

    def __init__(self):
        # キーは (page_id, flagged_only)。選別レビュー（フラグのみ）と全項目
        # 表示は別のHTMLなので、モードごとに独立してキャッシュする。
        self._store: dict[tuple[str, bool], tuple[tuple, str]] = {}
        self._lock = threading.Lock()

    def get_or_build(self, entry: dict, root: Path,
                     flagged_only: bool = True) -> str:
        key = cache_key(entry, root)
        store_key = (entry["page_id"], flagged_only)
        with self._lock:
            hit = self._store.get(store_key)
            if hit is not None and hit[0] == key:
                return hit[1]
        # 生成（数秒）はロックの外で行う。同一ページへの同時アクセスで
        # 二重生成になりうるが、正しさには影響せず頻度も低い
        html_text, _stats = review.build_html(
            root / entry["image"], root / entry["csv"],
            page=entry["side"], header_band=batch.HEADER_BAND,
            flagged_only=flagged_only,
        )
        with self._lock:
            self._store[store_key] = (key, html_text)
        return html_text


# ---------------------------------------------------------------------------
# HTTPサーバ
# ---------------------------------------------------------------------------

_NOT_FOUND = ("<!DOCTYPE html><html lang='ja'><head><meta charset='utf-8'>"
              "<title>404</title></head><body><p>404 Not Found</p>"
              "</body></html>").encode("utf-8")


class ReviewServer(ThreadingHTTPServer):
    """
    token / root / manifest_loader をハンドラから参照できるサーバ。
    root と manifest_loader を差し替え可能にしてあるのは、テストが
    実リポジトリの samples/ や output/manifest.json に触れないようにするため
    （load_or_bootstrap_manifest は初回に manifest.json を書くことがある）。
    """

    daemon_threads = True
    # 直前のインスタンスが TIME_WAIT でポートを掴んでいても再バインドできる
    # （生きているプロセスの奪取は _free_port が担当。こちらは残骸対策）。
    allow_reuse_address = True

    def __init__(self, addr, token: str,
                 root: Path | None = None, manifest_loader=None):
        super().__init__(addr, ReviewHandler)
        self.token = token
        self.root = Path(root) if root is not None else batch.ROOT
        self.manifest_loader = manifest_loader or batch.load_or_bootstrap_manifest
        self.cache = ReviewCache()


class ReviewHandler(BaseHTTPRequestHandler):
    server_version = "keiba-review/1.0"

    # --- 送信ヘルパ ---

    def _send(self, status: int, body: bytes,
              ctype: str = "text/html; charset=utf-8") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        # レビューHTMLは辞書・ルールの成長で変わるのでブラウザに持たせない
        # （鮮度管理はサーバ側のメモリキャッシュに一元化する）
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, obj: dict) -> None:
        self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    # --- ルーティング ---

    def do_GET(self):  # noqa: N802 — http.server の規約
        r = route(self.path, self.server.token)
        if r is None:
            self._send(404, _NOT_FOUND)
            return
        action, page_id = r
        if action == "index":
            entries = self.server.manifest_loader()
            body = render_index(entries, self.server.token).encode("utf-8")
            self._send(200, body)
        elif action == "kubun18":
            from tools import kubun_review as kr
            try:
                body = kr.build_html(self.server.root).encode("utf-8")
            except Exception as e:  # noqa: BLE001 — 画像欠落等。止めない
                self._send(500, (f"<p>登録区分レビューの生成に失敗: "
                                 f"{type(e).__name__}: {e}</p>").encode("utf-8"))
                return
            self._send(200, body)
        elif action in ("pgt", "pgt_review"):
            from tools import pilot_gt as pg
            try:
                if action == "pgt":
                    body = pg.render_index(self.server.root, self.server.token)
                else:
                    body = pg.build_html(self.server.root, page_id)
            except Exception as e:  # noqa: BLE001 — 画像欠落等。止めない
                self._send(500, (f"<p>正解データ作りページの生成に失敗: "
                                 f"{type(e).__name__}: {e}</p>").encode("utf-8"))
                return
            self._send(200, body.encode("utf-8"))
        elif action in ("pr", "pr_queue", "pr_img", "pr_rebuild"):
            self._get_pilot_review(action, page_id)
        elif action == "font":
            # HackGen woff2 を長期キャッシュ付きで配信（静的・不変）。
            fp = self.server.root / "assets" / "fonts" / "HackGen-Regular.woff2"
            if not fp.exists():
                self._send(404, _NOT_FOUND)
                return
            data = fp.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "font/woff2")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "public, max-age=31536000, immutable")
            self.end_headers()
            self.wfile.write(data)
        elif action == "nameaudit":
            from tools import name_audit as na
            q = parse_qs(urlparse(self.path).query)
            show_all = q.get("all", ["0"])[0] == "1"
            try:
                body = na.build_html(
                    self.server.root, show_all=show_all).encode("utf-8")
            except Exception as e:  # noqa: BLE001 — 画像欠落等。止めない
                self._send(500, (f"<p>類似監査の生成に失敗: "
                                 f"{type(e).__name__}: {e}</p>").encode("utf-8"))
                return
            self._send(200, body)
        elif action == "review":
            # 既定は選別レビュー（フラグ・NDL不一致・提案・エラッタのある
            # 注目セルのみ）。?all=1 で全項目表示に戻す（HTML側のトグルリンクと対）。
            q = parse_qs(urlparse(self.path).query)
            show_all = q.get("all", ["0"])[0] == "1"
            self._get_review(page_id, flagged_only=not show_all)
        else:  # save への GET は無効（POSTのみ）
            self._send(404, _NOT_FOUND)

    def _get_pilot_review(self, action: str, arg: str | None) -> None:
        from tools import pilot_review as pr
        try:
            if action == "pr":
                self._send(200, pr.render(self.server.token).encode("utf-8"))
            elif action == "pr_queue":
                self._send_json(200, pr.queue(self.server.root))
            elif action == "pr_rebuild":
                self._send_json(200, pr.rebuild_status())
            else:
                rid, field = arg.split("|")
                ctx = parse_qs(urlparse(self.path).query).get("ctx", [""])[0]
                if ctx == "pos":
                    self._send_json(200, pr.cell_pos(rid, field))
                    return
                body = pr.cell_jpeg(rid, field, ctx)
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "private, max-age=3600")
                self.end_headers()
                self.wfile.write(body)
        except Exception as e:  # noqa: BLE001 — 画像欠落等。止めない
            self._send_json(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})

    def _get_review(self, page_id: str, flagged_only: bool = True) -> None:
        entries = self.server.manifest_loader()
        entry = batch.find_entry(entries, page_id)
        if entry is None or not entry["ocr_at"]:
            self._send(404, _NOT_FOUND)
            return
        try:
            html_text = self.server.cache.get_or_build(
                entry, self.server.root, flagged_only=flagged_only)
        except Exception as e:  # noqa: BLE001 — 画像欠落等。サーバは止めない
            msg = (f"<p>レビューHTMLの生成に失敗しました: "
                   f"{type(e).__name__}: {e}</p>")
            self._send(500, msg.encode("utf-8"))
            return
        self._send(200, html_text.encode("utf-8"))

    def do_POST(self):  # noqa: N802
        r = route(self.path, self.server.token)
        if r is not None and r[0] == "kubun18_save":
            from tools import kubun_review as kr
            try:
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length) or b"{}")
                values = payload.get("values")
                if not isinstance(values, list):
                    raise ValueError("values が配列ではありません")
                result = kr.apply_values(self.server.root, values)
            except (ValueError, json.JSONDecodeError) as e:
                self._send_json(400, {"ok": False, "error": str(e)})
                return
            except OSError as e:
                self._send_json(500, {"ok": False, "error": f"書き込み失敗: {e}"})
                return
            print(f"[save] 登録区分 {result['updated']}セル -> {result['pages']}")
            self._send_json(200, result)
            return
        if r is not None and r[0] == "pgt_save":
            from tools import pilot_gt as pg
            try:
                length = int(self.headers.get("Content-Length") or 0)
                manual, diff, _errata = parse_save_payload(self.rfile.read(length))
                result = pg.save(self.server.root, r[1], manual, diff)
            except ValueError as e:
                self._send_json(400, {"ok": False, "error": str(e)})
                return
            except OSError as e:
                self._send_json(500, {"ok": False, "error": f"書き込み失敗: {e}"})
                return
            print(f"[save] 正解データ {result['path']}")
            self._send_json(200, result)
            return
        if r is not None and r[0] in ("pr_save", "pr_undo", "pr_rebuild"):
            from tools import pilot_review as pr
            try:
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(payload, dict):
                    raise ValueError("JSON がオブジェクトではありません")
                if r[0] == "pr_save":
                    result = pr.save(self.server.root, payload)
                    print(f"[save] 確認 {result['row_id']} {result['field']} "
                          f"{result['action']} {result['value']}")
                elif r[0] == "pr_undo":
                    result = pr.undo(self.server.root, payload)
                else:
                    result = pr.start_rebuild(self.server.root)
            except (ValueError, json.JSONDecodeError) as e:
                self._send_json(400, {"ok": False, "error": str(e)})
                return
            except OSError as e:
                self._send_json(500, {"ok": False, "error": f"書き込み失敗: {e}"})
                return
            self._send_json(200, {"ok": True, **result})
            return
        if r is not None and r[0] == "nameaudit_save":
            from tools import name_audit as na
            try:
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length) or b"{}")
                decisions = payload.get("decisions")
                if not isinstance(decisions, list):
                    raise ValueError("decisions が配列ではありません")
                result = na.apply_corrections(self.server.root, decisions)
            except (ValueError, json.JSONDecodeError) as e:
                self._send_json(400, {"ok": False, "error": str(e)})
                return
            except OSError as e:
                self._send_json(500, {"ok": False, "error": f"書き込み失敗: {e}"})
                return
            print(f"[save] 類似監査 {result['updated']}件修正"
                  f"（未反映 {len(result['errors'])}）")
            self._send_json(200, result)
            return
        if r is None or r[0] != "save":
            self._send_json(404, {"ok": False, "error": "not found"})
            return
        page_id = r[1]
        entries = self.server.manifest_loader()
        if batch.find_entry(entries, page_id) is None:
            self._send_json(
                404, {"ok": False, "error": f"未登録のページです: {page_id}"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            manual, diff, errata = parse_save_payload(self.rfile.read(length))
        except ValueError as e:
            self._send_json(400, {"ok": False, "error": str(e)})
            return
        try:
            result = save_review(page_id, manual, diff, self.server.root,
                                 errata_csv=errata)
        except OSError as e:
            self._send_json(500, {"ok": False, "error": f"書き込み失敗: {e}"})
            return
        print(f"[save] {page_id} -> {result['path']}")
        self._send_json(200, result)


# ---------------------------------------------------------------------------
# 起動
# ---------------------------------------------------------------------------

def lan_ip() -> str | None:
    """
    LAN内での自分のIPを返す（取れなければ None）。UDPソケットの connect は
    パケットを送らず経路選択だけを行うため、外部に何も送信しない。
    """
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
        finally:
            s.close()
    except OSError:
        return None


def tailscale_ip() -> str | None:
    """Tailscale の IPv4（tailscale コマンドが無い・未接続なら None）。外出先からの接続用。"""
    try:
        out = subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True,
                             timeout=3).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return None
    return out[0] if out else None


def show_qr(url: str, open_browser: bool = False) -> None:
    """スマホで読み取るための QR コードを出す（トークン入りの URL を打たずに済む）。
    端末に表示し、output/review_qr.svg にも保存する（--qr でブラウザに開く）。
    qrcode が無ければ入れ方だけ表示する（pip install qrcode）。"""
    try:
        import qrcode
        import qrcode.image.svg
    except ImportError:
        print("[server] QRコードを出すには: pip install qrcode", flush=True)
        return
    qr = qrcode.QRCode(border=2)
    qr.add_data(url)
    qr.make(fit=True)
    svg = Path(__file__).resolve().parents[1] / "output" / "review_qr.svg"
    svg.parent.mkdir(parents=True, exist_ok=True)
    qr.make_image(image_factory=qrcode.image.svg.SvgPathImage).save(str(svg))
    # 端末の背景は暗い前提: 暗いモジュール＝空白、明るいモジュール＝塗り（2文字で正方形）
    rows = ["".join("  " if m else "██" for m in row) for row in qr.get_matrix()]
    print(f"[server] スマホのカメラで読み取り（{url}）:")
    try:
        print("\n".join(rows), flush=True)
    except UnicodeEncodeError:      # cp932 などで塗りの字が出せない端末
        print(f"[server] この端末では表示できないので画像を開いてください: {svg}", flush=True)
        open_browser = True
    if open_browser:
        import webbrowser
        webbrowser.open(svg.as_uri())


TOKEN_FILE = ".review_token"


def persistent_token() -> str:
    """トークンをリポジトリ直下の .review_token に永続化する。

    毎起動でランダム生成すると URL が変わりスマホのブックマークが切れる。
    ファイルに保存して再利用し、無ければ生成して書く（gitignore 済み）。
    """
    p = batch.ROOT / TOKEN_FILE
    if p.exists():
        tok = p.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    tok = secrets.token_urlsafe(9)
    p.write_text(tok, encoding="utf-8")
    return tok


def _free_port(port: int) -> None:
    """port を LISTEN しているプロセス（＝前回の自分のサーバ）を止める。

    毎ウェーブ、確認や手動 kill 無しで `python -m tools.review_server` を
    打ち直すだけで建て直せるようにするための自己復旧。ポートの占有者だけを
    狙って止めるので、無関係なプロセスは触らない。
    """
    pids: set[str] = set()
    if sys.platform == "win32":
        out = subprocess.run(["netstat", "-ano", "-p", "TCP"],
                             capture_output=True, text=True).stdout
        for line in out.splitlines():
            parts = line.split()
            if (len(parts) >= 5 and parts[-2].upper() == "LISTENING"
                    and parts[1].endswith(f":{port}")):
                pids.add(parts[-1])
        for pid in pids:
            subprocess.run(["taskkill", "/PID", pid, "/F"],
                           capture_output=True)
    else:
        try:
            out = subprocess.run(
                ["lsof", "-ti", f"tcp:{port}", "-sTCP:LISTEN"],
                capture_output=True, text=True).stdout
        except FileNotFoundError:
            return
        for pid in out.split():
            pids.add(pid)
            try:
                os.kill(int(pid), signal.SIGTERM)
            except (OSError, ValueError):
                pass
    if pids:
        print(f"[server] ポート{port}の既存サーバ(PID {', '.join(sorted(pids))})"
              "を停止しました", flush=True)
        time.sleep(0.8)  # ソケットが解放されるまで少し待つ


def main():
    parser = argparse.ArgumentParser(
        description="スマホからのOCRレビュー用ローカルHTTPサーバ（Layer 4）")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--host", default="0.0.0.0",
                        help="待ち受けアドレス（既定: 全インタフェース）")
    parser.add_argument("--token", default=None,
                        help="URLパスに埋めるトークン"
                             "（省略時は .review_token を再利用/生成）")
    parser.add_argument("--qr", action="store_true",
                        help="スマホ用URLのQRコードを画像（output/review_qr.svg）でブラウザに開く")
    parser.add_argument("--qr-host", default=None,
                        help="QRコードに入れるホスト（既定: Tailscale のIP、無ければLANのIP）")
    args = parser.parse_args()

    token = args.token or persistent_token()
    _free_port(args.port)
    server = ReviewServer((args.host, args.port), token)
    port = server.server_address[1]

    print("[server] レビューサーバを起動しました（Ctrl+C で停止）")
    print("[server] 接続URL:")
    print(f"  http://localhost:{port}/t/{token}/")
    ip, ts = lan_ip(), tailscale_ip()
    if ip:
        print(f"  http://{ip}:{port}/t/{token}/  （LAN から）")
    if ts and ts != ip:
        print(f"  http://{ts}:{port}/t/{token}/  （Tailscale から。外出先でも使える）")
    sys.stdout.flush()  # バックグラウンド起動でも URL を即表示する
    host = args.qr_host or ts or ip
    if host:
        show_qr(f"http://{host}:{port}/t/{token}/", open_browser=args.qr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[server] 停止します")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
