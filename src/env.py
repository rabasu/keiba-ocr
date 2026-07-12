"""プロジェクトルートの .env から環境変数を読み込む。"""

from pathlib import Path

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ENV_FILE = _PROJECT_ROOT / ".env"


def load_env() -> None:
    """`.env` が存在すれば環境変数として読み込む。既存の環境変数は上書きしない。"""
    load_dotenv(_ENV_FILE, override=False)
