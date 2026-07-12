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

from .prompts import (
    build_cell_system_prompt,
    build_cell_user_content,
    build_system_prompt,
    build_user_text,
    load_field_schema,
)

MODEL = "claude-sonnet-4-6"
MAX_RETRIES = 3


@dataclass
class ColumnOcrResult:
    column_index: int
    data: dict
    raw_response: str
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    latency_sec: float = 0.0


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
    raw_text = ""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            t0 = time.monotonic()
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
            latency = time.monotonic() - t0
            raw_text = "".join(
                block.text for block in response.content if block.type == "text"
            )
            data = _parse_json_response(raw_text)
            return ColumnOcrResult(
                column_index=column_index,
                data=data,
                raw_response=raw_text,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                latency_sec=latency,
            )
        except (json.JSONDecodeError, ValueError) as e:
            last_error = f"{e} | raw: {raw_text[:120]}"
            time.sleep(1.5 * attempt)
        except anthropic.APIError as e:
            last_error = str(e)
            time.sleep(2.0 * attempt)

    return ColumnOcrResult(
        column_index=column_index, data={}, raw_response="", error=last_error
    )


CELL_UPSCALE = 2  # セル・行画像は小さいので拡大して判読性を上げる


def _upscale(img: np.ndarray) -> np.ndarray:
    # ぶら下げ注記などの細い行画像（幅30px未満）はさらに拡大する
    factor = 3 if img.shape[1] < 30 else CELL_UPSCALE
    return cv2.resize(
        img, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC
    )


def transcribe_column_cells(
    client: "anthropic.Anthropic",
    cell_line_images: list[list[np.ndarray]],
    column_index: int,
    ext: str = ".png",
) -> ColumnOcrResult:
    """
    機械分割済みのセル・行画像群（1列分）を1回のAPI呼び出しで書き起こす。

    cell_line_images: セルごとの行画像リスト（外側は build_cell_layout() と
    同順、内側は読み順=右→左。segment.split_cell_lines() の出力）。
    空セルは空リスト。

    列ごとに独立した単発リクエストである点は transcribe_column と同じ
    （他の列の情報は一切含めない。CLAUDE.md §3.3）。
    """
    cell_b64 = [
        [encode_image_b64(_upscale(img), ext) for img in lines]
        for lines in cell_line_images
    ]
    system_prompt = build_cell_system_prompt()
    content = build_cell_user_content(cell_b64, _media_type(ext))

    last_error = None
    raw_text = ""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            t0 = time.monotonic()
            response = client.messages.create(
                model=MODEL,
                max_tokens=1024,
                system=system_prompt,
                messages=[{"role": "user", "content": content}],
            )
            latency = time.monotonic() - t0
            raw_text = "".join(
                block.text for block in response.content if block.type == "text"
            )
            data = _parse_json_response(raw_text)
            return ColumnOcrResult(
                column_index=column_index,
                data=data,
                raw_response=raw_text,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                latency_sec=latency,
            )
        except (json.JSONDecodeError, ValueError) as e:
            last_error = f"{e} | raw: {raw_text[:120]}"
            time.sleep(1.5 * attempt)
        except anthropic.APIError as e:
            last_error = str(e)
            time.sleep(2.0 * attempt)

    return ColumnOcrResult(
        column_index=column_index, data={}, raw_response="", error=last_error
    )


def _parse_json_response(text: str) -> dict:
    """
    モデルが誤ってコードフェンスや前置き・後置きテキストを付けてきた場合の
    サニタイズ込みでパースする（実レスポンスで両パターンとも観測済み）。
    """
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        # 前置き・後置きが付いた場合: 最初の '{' から最後の '}' までを試す
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise
        data = json.loads(cleaned[start:end + 1])

    expected_keys = {f["key"] for f in load_field_schema()}
    missing = expected_keys - set(data.keys())
    if missing:
        raise ValueError(f"レスポンスに必要なキーが不足しています: {missing}")
    return data
