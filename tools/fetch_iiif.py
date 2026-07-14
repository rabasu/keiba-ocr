"""
fetch_iiif.py

国立国会図書館デジタルコレクションの IIIF Image API から、資料のコマ画像を
フル解像度でダウンロードする。

使い方:
    python -m tools.fetch_iiif --pid 1031742 --pages 111-115 --out samples
    python -m tools.fetch_iiif --pid 1031742 --pages 111,113,120-122 --out samples

背景（CLAUDE.md §3.8）:
    NDLのPDFダウンロードは埋め込みJPEGの圧縮率が高く細かい文字が潰れるが、
    IIIF Image API の full/full なら高解像度・低圧縮の画像が得られる
    （『競馬成績書 昭和6年秋季』PID=1031742 では 3583×2633px、
    見開き1コマ=2ページ）。この解像度が罫線検出（セルベース方式）の前提。

URL形式（実際のレスポンスで確認済み・IIIF Image API 2.0）:
    https://dl.ndl.go.jp/api/iiif/{PID}/R{コマ番号7桁}/full/full/0/default.jpg
    ※「ページ」はコマ番号（見開き1枚=1コマ）。次世代デジタルライブラリー
      （lab.ndl.go.jp）の閲覧UIと同じ番号体系。

マナー:
    公共APIなのでコマ間に既定1秒のウェイトを入れる（--delay で変更可）。
    既存ファイルは既定でスキップする（再取得は --overwrite）。
"""

import argparse
import sys
import time
import urllib.request
from pathlib import Path

BASE_URL = "https://dl.ndl.go.jp/api/iiif/{pid}/R{koma:07d}/full/full/0/default.jpg"
USER_AGENT = "keiba-ocr/0.1 (research use; IIIF Image API client)"


def parse_pages(spec: str) -> list[int]:
    """"111-113,120" のような指定をコマ番号のリストに展開する（昇順・重複なし）。"""
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            lo, hi = int(lo), int(hi)
            if lo > hi:
                raise ValueError(f"範囲の指定が逆です: {part}")
            pages.update(range(lo, hi + 1))
        else:
            pages.add(int(part))
    if not pages:
        raise ValueError(f"コマ番号を解釈できません: {spec!r}")
    return sorted(pages)


def output_path(out_dir: Path, pid: str, koma: int) -> Path:
    return out_dir / f"{pid}_{koma:04d}.jpg"


def fetch_koma(pid: str, koma: int, dest: Path, timeout: float = 60.0) -> int:
    """1コマをダウンロードして dest に保存し、バイト数を返す。"""
    url = BASE_URL.format(pid=pid, koma=koma)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    # JPEGマジックナンバーの確認（エラーページ等のHTMLを画像として
    # 保存してしまわないための保険）
    if not data.startswith(b"\xff\xd8"):
        raise ValueError(f"JPEGではないレスポンスを受信しました: {url}")
    dest.write_bytes(data)
    return len(data)


def main():
    parser = argparse.ArgumentParser(description="NDL IIIF コマ画像ダウンローダ")
    parser.add_argument("--pid", required=True, help="資料のPID（例: 1031742）")
    parser.add_argument("--pages", required=True,
                        help="コマ番号の指定（例: 111-115 / 111,113,120-122）")
    parser.add_argument("--out", type=Path, default=Path("samples"),
                        help="保存先ディレクトリ（既定: samples）")
    parser.add_argument("--delay", type=float, default=1.0,
                        help="コマ間のウェイト秒（既定: 1.0。公共APIへの配慮）")
    parser.add_argument("--overwrite", action="store_true",
                        help="既存ファイルも再取得する")
    args = parser.parse_args()

    komas = parse_pages(args.pages)
    args.out.mkdir(parents=True, exist_ok=True)

    fetched = 0
    for i, koma in enumerate(komas):
        dest = output_path(args.out, args.pid, koma)
        if dest.exists() and not args.overwrite:
            print(f"[skip] {dest}（既存）")
            continue
        if fetched > 0 or i > 0:
            time.sleep(args.delay)
        try:
            size = fetch_koma(args.pid, koma, dest)
        except Exception as e:
            print(f"[error] コマ {koma}: {e}", file=sys.stderr)
            sys.exit(1)
        print(f"[fetch] コマ {koma} -> {dest}（{size / 1024:.0f} KB）")
        fetched += 1
    print(f"[done] {fetched} コマを取得しました")


if __name__ == "__main__":
    main()
