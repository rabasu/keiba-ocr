"""
ocr.py

列画像1枚を Claude API に単発（会話履歴なし）で渡し、構造化JSONを得る。

重要: 呼び出しは必ず「履歴を持たない単発リクエスト」にすること。
同じ会話/セッションで複数列を続けて処理すると、前の列の内容を連想的に
引きずってしまう現象が人手検証で確認されている
（例: 全く別の列なのに直前に見た列とほぼ同じ内容を返してしまう）。
そのため本モジュールは列ごとに新規の messages.create 呼び出しを行い、
過去のやりとりを一切含めない。
"""

import base64
import json
import time
from dataclasses import dataclass

import anthropic
import cv2
import numpy as np

from .prompts import build_system_prompt, build_user_text, load_field_schema

MODEL = "claude-sonnet-4-6"
MAX_RETRIES = 3


@dataclass
class ColumnOcrResult:
    column_index: int
    data: dict
    raw_response: str
    error: str | None = None


def encode_image_b64(img_bgr: np.ndarray, ext: str = ".png") -> str:
    ok, buf = cv2.imencode(ext, img_bgr)
    if not ok:
        raise ValueError("画像のエンコードに失敗しました")
    return base64.b64encode(buf).decode("utf-8")


def _media_type(ext: str) -> str:
    return {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg"}[
        ext.lstrip(".").lower()
    ]


def transcribe_column(
    client: "anthropic.Anthropic",
    img_bgr: np.ndarray,
    column_index: int,
    ext: str = ".png",
) -> ColumnOcrResult:
    """
    1列分の画像をClaude APIに送り、構造化データを得る。
    会話履歴は持たない（毎回まっさらな1メッセージのみ）。
    """
    img_b64 = encode_image_b64(img_bgr, ext)
    system_prompt = build_system_prompt()
    user_text = build_user_text()

    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=1024,
                system=system_prompt,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": _media_type(ext),
                                    "data": img_b64,
                                },
                            },
                            {"type": "text", "text": user_text},
                        ],
                    }
                ],
            )
            raw_text = "".join(
                block.text for block in response.content if block.type == "text"
            )
            data = _parse_json_response(raw_text)
            return ColumnOcrResult(
                column_index=column_index, data=data, raw_response=raw_text
            )
        except (json.JSONDecodeError, ValueError) as e:
            last_error = str(e)
            time.sleep(1.5 * attempt)
        except anthropic.APIError as e:
            last_error = str(e)
            time.sleep(2.0 * attempt)

    return ColumnOcrResult(
        column_index=column_index, data={}, raw_response="", error=last_error
    )


def _parse_json_response(text: str) -> dict:
    """モデルが誤ってコードフェンス等を付けてきた場合の簡易サニタイズ込みでパースする。"""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
    data = json.loads(cleaned)

    expected_keys = {f["key"] for f in load_field_schema()}
    missing = expected_keys - set(data.keys())
    if missing:
        raise ValueError(f"レスポンスに必要なキーが不足しています: {missing}")
    return data
