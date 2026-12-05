"""
fetch_font.py

レビューUIの仮名判別用フォント **HackGen（白源）** を取得して
`assets/fonts/HackGen-Regular.woff2` に配置する（review_server が
`/t/<token>/font/hackgen.woff2` で配信）。平仮名「べ」と片仮名「ベ」など
酷似する仮名を判別しやすくするため（ユーザー要望 2026-07-27）。

フォント本体（約3.3MB）は git 管理外（.gitignore）なので、新環境・
scratchpad 消失時はこのスクリプトで復元する:

    python -m tools.fetch_font

依存: fonttools + brotli（woff2 変換用）。未導入なら
    python -m pip install fonttools brotli
HackGen は SIL Open Font License（yuru7/HackGen）。既に woff2 があればスキップ。
"""

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).parent.parent
FONT_DIR = ROOT / "assets" / "fonts"
WOFF2 = FONT_DIR / "HackGen-Regular.woff2"
API_LATEST = "https://api.github.com/repos/yuru7/HackGen/releases/latest"
# zip 内の目的ファイル（プロポーショナルの Regular。Console/35/NF は使わない）
TTF_SUFFIX = "HackGen-Regular.ttf"


def _latest_zip_url() -> str:
    import json
    req = urllib.request.Request(API_LATEST, headers={"User-Agent": "keiba-ocr"})
    data = json.load(urllib.request.urlopen(req, timeout=30))
    for a in data["assets"]:
        # アイコン入りの NF 版ではなく標準版を選ぶ
        if a["name"].startswith("HackGen_v") and a["name"].endswith(".zip"):
            return a["browser_download_url"]
    raise RuntimeError("HackGen 標準版 zip が見つかりません")


def fetch() -> Path:
    if WOFF2.exists():
        print(f"既にあり: {WOFF2}（{WOFF2.stat().st_size // 1024 // 1024}MB）")
        return WOFF2
    try:
        from fontTools.ttLib import TTFont
        import brotli  # noqa: F401  woff2 保存に必要
    except ImportError:
        sys.exit("fonttools/brotli が要ります: python -m pip install fonttools brotli")

    url = _latest_zip_url()
    print(f"ダウンロード: {url}")
    blob = urllib.request.urlopen(url, timeout=120).read()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        name = next((n for n in z.namelist() if n.endswith(TTF_SUFFIX)), None)
        if name is None:
            sys.exit(f"zip 内に {TTF_SUFFIX} が見つかりません")
        ttf_bytes = z.read(name)
    FONT_DIR.mkdir(parents=True, exist_ok=True)
    font = TTFont(io.BytesIO(ttf_bytes))
    font.flavor = "woff2"
    font.save(str(WOFF2))
    print(f"保存: {WOFF2}（{WOFF2.stat().st_size / 1024 / 1024:.1f}MB）")
    return WOFF2


if __name__ == "__main__":
    fetch()
