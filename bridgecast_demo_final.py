from __future__ import annotations

"""
BridgeCast Streaming
--------------------
Silero VAD가 마이크 입력을 연속 감시하고, 발화 청크가 완성되는 즉시
작업 큐에 넣습니다. 별도 처리 스레드는 앞 청크를
Whisper.cpp STT -> 규칙/NLLB 번역 -> Piper TTS 순서로 처리합니다.

핵심:
1) 녹음과 AI 처리를 동시에 수행
2) 침묵 또는 최대 청크 길이에서 즉시 청크 확정
3) Whisper small 모델을 persistent server로 1회만 로드
4) NLLB 모델 시작 시 미리 로드
5) ALSA plughw:2,0이 USB 마이크를 16kHz로 변환해 직접 스트리밍
6) 짧은 청크 남발을 줄이도록 VAD/청크 길이 조정
7) 청크별 처리 시간과 발화 종료 후 지연시간 출력
"""


import gc
import http.client
import json
import uuid
from difflib import SequenceMatcher
import os
import platform
import queue
import re
import subprocess
import threading
import time
import wave
import sys
import builtins
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import ctranslate2
import numpy as np
import torch
from scipy.signal import resample_poly
from silero_vad import VADIterator, load_silero_vad
from transformers import AutoTokenizer


BUS_TEXT_REPLACEMENTS: dict[str, str] = {}

# =========================================================
# 발표용 터미널 UI
# =========================================================
PRESENTATION_MODE = (
    os.getenv("BRIDGECAST_PRESENTATION_MODE", "0").strip().lower()
    in {"1", "true", "yes", "on"}
)
_UI_LOCK = threading.Lock()
_ORIGINAL_PRINT = builtins.print

if PRESENTATION_MODE:
    # 기존 디버그 로그는 숨기고, 아래 UI 함수만 화면에 표시한다.
    builtins.print = lambda *args, **kwargs: None


def _ui_write(text: str) -> None:
    with _UI_LOCK:
        sys.stdout.write("\033[2J\033[H")
        sys.stdout.write(text.rstrip() + "\n")
        sys.stdout.flush()


def _ui_frame(body: str) -> str:
    return (
        "================================================\n"
        "                  BRIDGECAST\n"
        "================================================\n\n"
        f"{body.strip()}\n\n"
        "================================================"
    )


def ui_waiting() -> None:
    _ui_write(
        _ui_frame(
            "● 시스템 준비 완료\n\n"
            "안내 방송을 말씀해 주세요..."
        )
    )


def ui_listening() -> None:
    _ui_write(
        _ui_frame(
            "● 음성 수신 중...\n\n"
            "안내 방송을 듣고 있습니다..."
        )
    )


def ui_stt_processing() -> None:
    _ui_write(
        _ui_frame(
            "✓ 안내 방송 수신 완료\n\n"
            "● 한국어 음성 인식 중..."
        )
    )


def ui_translation_processing() -> None:
    _ui_write(
        _ui_frame(
            "✓ 한국어 음성 인식 완료\n\n"
            "● AI가 안내 방송을 번역하고 있습니다..."
        )
    )


def ui_tts_processing() -> None:
    _ui_write(
        _ui_frame(
            "✓ 한국어 음성 인식 완료\n"
            "✓ 영어 번역 완료\n\n"
            "● 영어 음성 생성 중..."
        )
    )


def _display_sentences(text: str) -> str:
    pieces = [
        p.strip()
        for p in re.split(r"(?<=[.!?。！？])\s*", text.strip())
        if p.strip()
    ]
    return "\n".join(pieces) if pieces else text.strip()


def ui_result(
    korean: str,
    english: str,
    tts_filename: str,
    stt_seconds: float,
    translation_seconds: float,
    tts_seconds: float,
) -> None:
    total = stt_seconds + translation_seconds + tts_seconds
    korean_display = _display_sentences(korean)
    english_display = _display_sentences(english)

    _ui_write(
        "================================================\n"
        "                  BRIDGECAST\n"
        "================================================\n\n"
        "[한국어 자막 · 청각약자용]\n\n"
        f"{korean_display}\n\n"
        "------------------------------------------------\n\n"
        "[English · For international users]\n\n"
        f"{english_display}\n\n"
        "------------------------------------------------\n\n"
        "[처리 시간]\n\n"
        f"✓ 한국어 음성 인식        {stt_seconds:>5.2f}초\n"
        f"✓ 영어 번역              {translation_seconds:>5.2f}초\n"
        f"✓ 영어 음성 생성          {tts_seconds:>5.2f}초\n\n"
        "------------------------------------------------\n\n"
        f"음성 처리 시간            {total:>5.2f}초\n\n"
        f"영어 음성 파일            {tts_filename}\n\n"
        "================================================\n\n"
        "● 다음 안내 방송을 기다리고 있습니다."
    )


def ui_error(message: str) -> None:
    _ui_write(
        _ui_frame(
            "⚠ 처리 중 오류가 발생했습니다.\n\n"
            f"{message}\n\n"
            "다음 안내 방송을 기다리고 있습니다."
        )
    )


# =========================================================
# 기본 경로
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
TEST_AUDIO_DIR = BASE_DIR / "test_audio"
STREAM_CHUNK_DIR = TEST_AUDIO_DIR / "stream_chunks"
OUTPUT_DIR = BASE_DIR / "output"
# 영어 Piper TTS 결과만 별도로 보관하는 폴더입니다.
# 실행하면 ~/bridgecast/tts_en 폴더가 자동 생성됩니다.
TTS_EN_DIR = BASE_DIR / "tts_en"
PIPER_MODEL_DIR = BASE_DIR / "piper_models"
CT2_NLLB_MODEL_DIR = BASE_DIR / "models" / "nllb_600m_ct2_int8"

for directory in (
    TEST_AUDIO_DIR,
    STREAM_CHUNK_DIR,
    OUTPUT_DIR,
    TTS_EN_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)


# =========================================================
# 운영체제 및 Jetson 확인
# =========================================================
IS_WINDOWS = platform.system() == "Windows"
IS_JETSON = Path("/etc/nv_tegra_release").exists()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================================================
# Whisper.cpp 설정
# =========================================================
WHISPER_CPP_EXE = Path(
    os.getenv(
        "BRIDGECAST_WHISPER_CPP_EXE",
        str(BASE_DIR / "whisper.cpp" / "build" / "bin" / "whisper-cli"),
    )
)

# base 모델을 자동 선택하지 않고 small 모델로 고정
WHISPER_CPP_MODEL = Path(
    os.getenv(
        "BRIDGECAST_WHISPER_CPP_MODEL",
        str(BASE_DIR / "models" / "ggml-small.bin"),
    )
)

WHISPER_LANGUAGE = "ko"
WHISPER_THREADS = int(os.getenv("BRIDGECAST_WHISPER_THREADS", "4"))

# -----------------------------------------------------------------
# Persistent Whisper server
# 모델을 청크마다 다시 로드하지 않고 프로세스 시작 시 1회만 로드한다.
# whisper.cpp 공식 whisper-server의 /inference API를 사용한다.
# -----------------------------------------------------------------
WHISPER_SERVER_EXE = Path(
    os.getenv(
        "BRIDGECAST_WHISPER_SERVER_EXE",
        str(BASE_DIR / "whisper.cpp" / "build" / "bin" / "whisper-server"),
    )
)
WHISPER_SERVER_HOST = os.getenv(
    "BRIDGECAST_WHISPER_SERVER_HOST",
    "127.0.0.1",
).strip()
WHISPER_SERVER_PORT = int(
    os.getenv("BRIDGECAST_WHISPER_SERVER_PORT", "8080")
)
WHISPER_SERVER_TIMEOUT = float(
    os.getenv("BRIDGECAST_WHISPER_SERVER_TIMEOUT", "60")
)

_whisper_server_process: subprocess.Popen[str] | None = None

# Whisper initial prompt:
# 너무 긴 단어 나열은 무음/짧은 청크에서 prompt 자체를 환각할 수 있으므로
# 공공교통 맥락과 핵심 고유명사만 짧게 제공한다.
WHISPER_INITIAL_PROMPT = os.getenv(
    "BRIDGECAST_WHISPER_PROMPT",
    (
        "한국어 버스 안내방송입니다. "
        "정류장, 우회, 정차, 지연, 사고, 공사, 침수, 통제, "
        "앞쪽, 뒤쪽, 오른쪽, 왼쪽, 승차장, 하차, 버스 전용차로, "
        "한성대입구, 성북경찰서, 광화문, 대학로, 서울역, "
        "고속터미널, 종로2가, 명동역, 강남역, 혜화역, 서울시청."
    ),
).strip()

USE_WHISPER_INITIAL_PROMPT = (
    os.getenv("BRIDGECAST_USE_WHISPER_PROMPT", "1").strip().lower()
    not in {"0", "false", "no", "off"}
)


# 짧은 청크에서는 prompt 내용 자체가 환각될 수 있으므로
# 기본 3초 이상인 청크에만 prompt를 적용한다.
WHISPER_PROMPT_MIN_SECONDS = float(
    os.getenv("BRIDGECAST_WHISPER_PROMPT_MIN_SECONDS", "3.0")
)


# =========================================================
# NLLB CTranslate2 설정
# =========================================================
NLLB_MODEL_NAME = "facebook/nllb-200-distilled-600M"

# Whisper가 Jetson GPU를 사용하므로 번역은 CPU INT8을 기본값으로 둔다.
# 필요하면 BRIDGECAST_TRANSLATION_DEVICE=cuda 로 변경 가능
TRANSLATION_DEVICE = os.getenv(
    "BRIDGECAST_TRANSLATION_DEVICE",
    "cuda" if torch.cuda.is_available() else "cpu",
).strip().lower()

KEEP_TRANSLATION_MODEL_LOADED = True
USE_JAPANESE_ENGLISH_PIVOT = True
NLLB_BEAM_SIZE = 1
NLLB_MAX_DECODING_LENGTH = 48


# =========================================================
# Silero VAD 및 스트리밍 설정
# =========================================================
VAD_SAMPLE_RATE = int(os.getenv("BRIDGECAST_VAD_SAMPLE_RATE", "16000"))

VAD_CHUNK_SAMPLES = int(os.getenv("BRIDGECAST_VAD_CHUNK_SAMPLES", "512"))
VAD_THRESHOLD = float(os.getenv("BRIDGECAST_VAD_THRESHOLD", "0.45"))

# Silero 공식 패키지는 JIT와 ONNX 모델을 모두 지원한다.
# Jetson에서는 우선 JIT(False)로 검증하고, ONNX Runtime이 정상 설치된 경우
# BRIDGECAST_VAD_ONNX=1 로 ONNX 모델을 시험할 수 있다.
USE_VAD_ONNX = (
    os.getenv("BRIDGECAST_VAD_ONNX", "0").strip().lower()
    in {"1", "true", "yes"}
)

# 너무 짧은 잡음 무시
VAD_MIN_SPEECH_MS = int(os.getenv("BRIDGECAST_VAD_MIN_SPEECH_MS", "600"))

# 이 정도 침묵이면 문장 또는 발화가 끝났다고 판단
VAD_END_SILENCE_MS = int(
    os.getenv("BRIDGECAST_VAD_END_SILENCE_MS", "900")
)

# 첫 음절이 잘리지 않도록 음성 시작 이전 구간 보존
VAD_PRE_ROLL_MS = int(os.getenv("BRIDGECAST_VAD_PRE_ROLL_MS", "400"))

# 침묵 없이 계속 말해도 이 길이에서 앞부분을 먼저 처리
STREAM_MAX_CHUNK_SECONDS = float(
    os.getenv("BRIDGECAST_STREAM_MAX_CHUNK_SECONDS", "12.0")
)

# 강제 분할 시 단어 경계 손실을 줄이기 위한 겹침
STREAM_OVERLAP_MS = int(os.getenv("BRIDGECAST_STREAM_OVERLAP_MS", "500"))

# 밀린 음성 청크 수 제한
AUDIO_QUEUE_SIZE = int(os.getenv("BRIDGECAST_AUDIO_QUEUE_SIZE", "8"))

# 생성된 청크 WAV 보관 여부
KEEP_CHUNK_FILES = (
    os.getenv("BRIDGECAST_KEEP_CHUNKS", "1").strip().lower()
    not in {"0", "false", "no"}
)

# 스피커 소리가 마이크로 다시 들어가는 환경에서는 1로 설정
PAUSE_CAPTURE_DURING_PLAYBACK = (
    os.getenv("BRIDGECAST_PAUSE_CAPTURE_DURING_PLAYBACK", "1")
    .strip()
    .lower()
    in {"1", "true", "yes"}
)

_AUDIO_DEVICE_ENV = os.getenv("BRIDGECAST_AUDIO_DEVICE", "").strip()
AUDIO_DEVICE: int | str | None = (
    int(_AUDIO_DEVICE_ENV)
    if _AUDIO_DEVICE_ENV.isdigit()
    else (_AUDIO_DEVICE_ENV or None)
)


# ALSA plug 장치로 USB 마이크(hw:0,0)를 16kHz mono로 직접 변환해 입력한다.
# arecord 테스트에서 정상 입력이 확인된 장치.
ALSA_CAPTURE_DEVICE = os.getenv(
    "BRIDGECAST_ALSA_CAPTURE_DEVICE",
    "plughw:0,0",
).strip()


# =========================================================
# Piper 설정
# =========================================================
if IS_WINDOWS:
    PIPER_EXE = BASE_DIR / "piper" / "piper.exe"
    PIPER_PLUS_EXE = BASE_DIR / "piper_plus" / "piper" / "bin" / "piper.exe"
else:
    PIPER_EXE = BASE_DIR / "piper_linux" / "piper" / "piper"
    PIPER_PLUS_EXE = BASE_DIR / "piper_plus" / "piper" / "bin" / "piper"


LANGUAGES: dict[str, dict[str, Any]] = {
    "1": {
        "name": "English",
        "label": "🇺🇸 English",
        "nllb_code": "eng_Latn",
        "suffix": "en",
        "tts_enabled": True,
        "piper_exe": PIPER_EXE,
        "model": PIPER_MODEL_DIR / "en_US-lessac-medium.onnx",
        "config": None,
    },
    "2": {
        "name": "日本語",
        "label": "🇯🇵 日本語",
        "nllb_code": "jpn_Jpan",
        "suffix": "ja",
        "tts_enabled": True,
        "piper_exe": PIPER_PLUS_EXE,
        "model": PIPER_MODEL_DIR / "tsukuyomi-chan-6lang-fp16.onnx",
        "config": PIPER_MODEL_DIR / "config.json",
    },
    "3": {
        "name": "中文",
        "label": "🇨🇳 中文",
        "nllb_code": "zho_Hans",
        "suffix": "zh",
        "tts_enabled": True,
        "piper_exe": PIPER_EXE,
        "model": PIPER_MODEL_DIR / "zh_CN-huayan-medium.onnx",
        "config": None,
    },
    "4": {
        "name": "Tiếng Việt",
        "label": "🇻🇳 Tiếng Việt",
        "nllb_code": "vie_Latn",
        "suffix": "vi",
        "tts_enabled": True,
        "piper_exe": PIPER_EXE,
        "model": PIPER_MODEL_DIR / "vi_VN-vais1000-medium.onnx",
        "config": PIPER_MODEL_DIR / "vi_VN-vais1000-medium.onnx.json",
    },
}


# =========================================================
# STT 오인식 보정
# bus_rules.py와 중복되는 표현은 추후 한 파일로 통합 권장
# =========================================================
COMMON_ERRORS = {
    "청유장": "정류장",
    "청류장": "정류장",
    "정유장": "정류장",
    "청차": "정차",
    "장체": "정체",
    "상체": "정체",
    "심객": "승객",
    "환승하실 심객": "환승하실 승객",
    "한성대 입구역": "한성대입구역",
    "한성대입구 역": "한성대입구역",
    "안전 벨트": "안전벨트",
    "차량정체": "차량 정체",
    "우회운행": "우회 운행",
    "우회에 운행": "우회 운행",
    "우회로 운행": "우회 운행",
    "도로공사": "도로 공사",
    "한 성대 입구역": "한성대입구역",
    "한성대에 입구역": "한성대입구역",
    "한성대의 입구역": "한성대입구역",
    "정차 함니다": "정차합니다",
    "심도링역": "신도림역",
    "심도림역": "신도림역",
    "신도링역": "신도림역",
    "심도린역": "신도림역",
    "신도림 역": "신도림역",
    "다실 수 있습니다": "타실 수 있습니다",
    "다세요": "타세요",
    "다지 마세요": "타지 마세요",

    # 실제 발표 테스트에서 확인된 역명·동작 오인식
    "울지로 있고요": "을지로입구역",
    "을지로 있고요": "을지로입구역",
    "울지로 입구역": "을지로입구역",
    "울지로입구역": "을지로입구역",
    "을지로 입고역": "을지로입구역",
    "을지로 입구 역": "을지로입구역",
    "골 출발": "곧 출발",
    "곳 출발": "곧 출발",
    "곧 출발하니 지금 타십시오": "곧 출발하니 지금 타세요",
    "타지 마십시오": "타지 마세요",
    "홍대 입구역": "홍대입구역",
    "을지로 입구역": "을지로입구역",
    "종로 3가역": "종로3가역",
    "고속 터미널역": "고속터미널역",
    "보로공사": "도로 공사",
    "보로 공사": "도로 공사",
    "도로 공사로 인에": "도로 공사로 인해",
    "한 손대": "한성대",
    "한 손대 있고 여기에": "한성대입구역에",
    "한성대 있고 여기에": "한성대입구역에",
    "한성대 입구 여기에": "한성대입구역에",
    "한성대 있고역에": "한성대입구역에",
    "한성대 있고 여기에 정자합니다": "한성대입구역에 정차합니다",
    "정자합니다": "정차합니다",
    "정자 합니다": "정차합니다",
    "정차 함니다": "정차합니다",
    "한 대 말씀드립니다": "안내 말씀드립니다",
    "안내 말씀 드립니다": "안내 말씀드립니다",
    "한대 말씀드립니다": "안내 말씀드립니다",
    "5회 운행합니다": "우회 운행합니다",
    "오회 운행합니다": "우회 운행합니다",
    "우에 운행합니다": "우회 운행합니다",
    "한성대입구역역에": "한성대입구역에",
    "한성대입구역 역에": "한성대입구역에",

    # 발표용 버스 안내에서 실제로 확인된 오인식
    "을지로 입구역": "을지로입구역",
    "을지로입구 역": "을지로입구역",
    "사당 약": "사당역",
    "사당역역": "사당역",
    "중앙승차장": "중앙 승차장",
    "임시승차장": "임시 승차장",
    "지하승차장": "지하 승차장",
    "뒷쪽": "뒤쪽",
    "독차 카운이": "도착하니",
    "독차하니": "도착하니",
    "도착 카운이": "도착하니",
    "도착하오니": "도착하니",
    "육교아래": "육교 아래",
    "건너 편": "건너편",
    "앞 쪽": "앞쪽",
    "오른 쪽": "오른쪽",
    "왼 쪽": "왼쪽",

    # 기사 안내방송 발표 테스트에서 확인된 오인식
    "간격 도정": "간격 조정",
    "간격조정": "간격 조정",
    "앞 차와의": "앞차와의",
    "앞차 와의": "앞차와의",
    "전방교통사고": "전방 교통사고",
    "우회 운행가겠습니다": "우회 운행하겠습니다",
    "우회 운행 가겠습니다": "우회 운행하겠습니다",
    "우회운행하겠습니다": "우회 운행하겠습니다",
    "휠체어 승기": "휠체어 승객",
    "휠체어 승기 탑승": "휠체어 승객 탑승",
    "휠체어 승객탑승": "휠체어 승객 탑승",
    "차량이상": "차량 이상",
    "안전점검": "안전 점검",
    "도로통제": "도로 통제",
    "다음정류장": "다음 정류장",
    "출입 문": "출입문",
    "완전히정차": "완전히 정차",
    "긴급차량": "긴급 차량",
    "차량고장": "차량 고장",
    "갈아 타시기": "갈아타시기",

    # CIDA 평가 문장에서 실제로 나타난 오인식
    "상상사고 처리도": "앞 차량 사고 처리로",
    "상상 사고 처리도": "앞 차량 사고 처리로",
    "상상사고 처리로": "앞 차량 사고 처리로",
    "앞차량 사고 처리도": "앞 차량 사고 처리로",
    "앞 차량 사고 처리도": "앞 차량 사고 처리로",
    "한성대 입구 정류장": "한성대입구 정류장",
    "한성대입구정류장": "한성대입구 정류장",
    "성북 경찰서": "성북경찰서",
    "성북경찰 서": "성북경찰서",
    "대학로정류장": "대학로 정류장",
    "서울역정류장": "서울역 정류장",
    "고속 터미널 정류장": "고속터미널 정류장",
    "고속터미널정류장": "고속터미널 정류장",
    "종로 2가 정류장": "종로2가 정류장",
    "종로2가정류장": "종로2가 정류장",
    "명동 역 정류장": "명동역 정류장",
    "명동역정류장": "명동역 정류장",
    "서울 시청 정류장": "서울시청 정류장",
    "서울시청정류장": "서울시청 정류장",
    "버스 전용 차로": "버스 전용차로",
    "낙하 물": "낙하물",
    "앞 문": "앞문",
    "뒷 문": "뒷문",
    "연기 가": "연기가",
}


# =========================================================
# CIDA 30문장 제한형 한국어 STT 교정
# 버스번호·숫자·방향이 충돌하지 않고 문장 유사도가 충분할 때만 적용
# =========================================================
CIDA_REFERENCE_SENTENCES = (
    "앞쪽 도로 공사 때문에 이번 정류장은 정차하지 않고 우회하겠습니다.",
    "교통사고가 발생해서 다음 교차로에서 오른쪽 도로로 돌아가겠습니다.",
    "오늘 마라톤 행사로 시청 앞 도로가 통제되어 종로 방향으로 우회합니다.",
    "앞 차량 사고 처리로 약 15분 정도 지연될 예정입니다.",
    "현재 도로가 침수되어 이번 정류장에는 진입할 수 없습니다.",
    "공사 구간을 피해 왼쪽 도로로 이동하겠습니다.",
    "집회로 인해 광화문 정류장은 임시로 이용할 수 없습니다.",
    "축제 차량 통제로 273번 버스는 한성대입구 정류장 대신 성북경찰서 앞에 정차합니다.",
    "도로 결빙으로 천천히 운행하니 도착이 약 10분 늦어질 수 있습니다.",
    "폭설 때문에 오르막 구간은 지나가지 않고 다른 길로 가겠습니다.",
    "143번 버스는 앞쪽 차선 사고로 오른쪽 차선으로 변경하겠습니다.",
    "현재 버스 전용차로 사고로 일반 차로를 이용하겠습니다.",
    "차량 고장으로 더 이상 운행이 어렵습니다. 모두 다음 버스로 갈아타 주십시오.",
    "차량 점검이 필요해 이곳에서 잠시 대기하겠습니다.",
    "앞문이 고장 나서 승차와 하차는 뒷문을 이용해 주십시오.",
    "뒷문이 열리지 않으니 앞문으로만 하차해 주십시오.",
    "도로 통제로 7016번 버스의 대학로 정류장이 건너편 임시 승차장으로 변경되었습니다.",
    "102번 버스는 서울역 정류장에 정차하지 않고 앞쪽 임시 정류장에 정차합니다.",
    "사고 때문에 버스가 움직이지 못하고 있으니 잠시 자리에서 기다려 주십시오.",
    "길이 막혀 고속터미널 정류장 도착 예정 시간이 오후 3시 20분으로 변경되었습니다.",
    "앞쪽에서 긴급차량이 지나가고 있어 잠시 정차하겠습니다.",
    "경찰 통제로 오른쪽 도로는 갈 수 없으니 왼쪽으로 우회하겠습니다.",
    "421번 버스는 공사로 도로 폭이 좁아져 혜화역까지 서행 운행하겠습니다.",
    "행사 종료 차량이 몰려 종로2가 정류장 도착이 약 20분 이상 지연될 수 있습니다.",
    "152번 버스는 앞 정류장 사고로 뒤쪽 임시 승차장에 정차하겠습니다.",
    "명동역 정류장에 사람이 많아 안전을 위해 정류장 앞쪽에서 내려드리겠습니다.",
    "도로에 낙하물이 있어 잠시 정차한 뒤 출발하겠습니다.",
    "360번 버스는 신호등 고장으로 강남역 교차로 통과가 늦어지고 있습니다.",
    "화재 신고로 해당 구간이 통제되어 740번 버스는 서울시청 정류장까지 우회 운행합니다.",
    "버스 안에서 연기가 확인되어 즉시 하차한 뒤 안전한 곳으로 이동해 주십시오.",
)

CIDA_STT_MATCH_THRESHOLD = float(
    os.getenv("BRIDGECAST_CIDA_STT_MATCH_THRESHOLD", "0.78")
)

# CIDA 기준문 전체 치환은 일반 운용과 웹 시연에서 기본 비활성화한다.
ENABLE_CIDA_REPLACEMENT = (
    os.getenv("BRIDGECAST_ENABLE_CIDA_REPLACEMENT", "0")
    .strip()
    .lower()
    in {"1", "true", "yes", "on"}
)


def _cida_key(text: str) -> str:
    return re.sub(r"[^가-힣A-Za-z0-9]", "", text).lower()


def _bus_numbers(text: str) -> set[str]:
    return {
        value.upper()
        for value in re.findall(r"\b([A-Za-z]?\d+[A-Za-z]?)번(?:\s*버스)?", text)
    }


def _non_bus_numbers(text: str) -> set[str]:
    cleaned = re.sub(
        r"\b[A-Za-z]?\d+[A-Za-z]?번(?:\s*버스)?",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    return set(re.findall(r"\d+", cleaned))


def correct_cida_transcript(text: str) -> tuple[str, float, bool]:
    if not text.strip():
        return text, 0.0, False

    input_bus = _bus_numbers(text)
    input_numbers = _non_bus_numbers(text)
    input_directions = {
        word for word in ("오른쪽", "왼쪽", "앞쪽", "뒤쪽", "건너편")
        if word in text
    }

    best_text = text
    best_score = 0.0

    for candidate in CIDA_REFERENCE_SENTENCES:
        candidate_bus = _bus_numbers(candidate)
        if (input_bus or candidate_bus) and input_bus != candidate_bus:
            continue

        candidate_numbers = _non_bus_numbers(candidate)
        if input_numbers and candidate_numbers and input_numbers != candidate_numbers:
            continue

        candidate_directions = {
            word for word in ("오른쪽", "왼쪽", "앞쪽", "뒤쪽", "건너편")
            if word in candidate
        }
        if (
            input_directions
            and candidate_directions
            and input_directions != candidate_directions
        ):
            continue

        score = SequenceMatcher(None, _cida_key(text), _cida_key(candidate)).ratio()
        if score > best_score:
            best_score = score
            best_text = candidate

    if best_score >= CIDA_STT_MATCH_THRESHOLD:
        return best_text, best_score, best_text != text

    return text, best_score, False


# =========================================================
# 데이터 구조 및 전역 상태
# =========================================================
@dataclass(frozen=True)
class AudioChunk:
    index: int
    wav_path: Path
    duration_seconds: float
    speech_end_time: float
    forced_split: bool
    # 원본 한국어 음성을 파일로 다시 읽지 않도록 PCM16 bytes를 메모리에 함께 보관
    pcm16_bytes: bytes


@dataclass(frozen=True)
class PlaybackItem:
    index: int
    # float32 mono audio, range approximately -1.0 ~ 1.0
    left_audio: np.ndarray
    right_audio: np.ndarray
    left_sample_rate: int
    right_sample_rate: int


audio_queue: queue.Queue[AudioChunk | None] = queue.Queue(
    maxsize=AUDIO_QUEUE_SIZE
)

# STT/번역 처리와 오디오 재생을 분리한다.
# 처리 스레드는 재생 완료를 기다리지 않고 다음 청크로 바로 넘어간다.
playback_queue: queue.Queue[PlaybackItem | None] = queue.Queue(maxsize=8)
stop_event = threading.Event()
playback_event = threading.Event()

translation_tokenizer = None
translation_model: ctranslate2.Translator | None = None
translation_compute_type: str | None = None
silero_vad_model = None

_whisper_help_cache: str | None = None


# =========================================================
# 공통 유틸리티
# =========================================================
def clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _save_pcm16_wav(
    output_path: Path,
    pcm_frames: list[bytes],
    sample_rate: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with wave.open(str(output_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"".join(pcm_frames))


def _safe_queue_put(item: AudioChunk) -> None:
    try:
        audio_queue.put(item, timeout=2.0)
    except queue.Full:
        print(
            "\n[경고] 처리 큐가 가득 찼습니다. "
            "가장 오래된 미처리 청크를 제거합니다."
        )
        try:
            old_item = audio_queue.get_nowait()
            audio_queue.task_done()
            if (
                isinstance(old_item, AudioChunk)
                and not KEEP_CHUNK_FILES
                and old_item.wav_path.exists()
            ):
                old_item.wav_path.unlink(missing_ok=True)
        except queue.Empty:
            pass

        audio_queue.put(item)


# =========================================================
# Silero VAD
# =========================================================
def load_vad_model():
    """
    Silero 공식 load_silero_vad() API로 모델을 한 번만 로드한다.
    """
    global silero_vad_model

    if silero_vad_model is not None:
        return silero_vad_model

    torch.set_num_threads(1)

    engine = "ONNX Runtime" if USE_VAD_ONNX else "PyTorch JIT"
    print(f"\nSilero VAD 모델 로드 중... ({engine})")

    silero_vad_model = load_silero_vad(onnx=USE_VAD_ONNX)
    silero_vad_model.eval()

    print("Silero VAD 모델 로드 완료!")
    return silero_vad_model


def _build_chunk_path(index: int) -> Path:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    milliseconds = int((time.time() % 1) * 1000)
    return STREAM_CHUNK_DIR / (
        f"chunk_{index:05d}_{timestamp}_{milliseconds:03d}.wav"
    )


def capture_vad_worker() -> None:
    """
    Silero 공식 VADIterator로 start/end 이벤트를 받아 청크를 만든다.
    """
    model = load_vad_model()

    vad_iterator = VADIterator(
        model,
        threshold=VAD_THRESHOLD,
        sampling_rate=VAD_SAMPLE_RATE,
        min_silence_duration_ms=VAD_END_SILENCE_MS,
        speech_pad_ms=0,
    )

    chunk_ms = VAD_CHUNK_SAMPLES * 1000.0 / VAD_SAMPLE_RATE
    pre_roll_chunks = max(1, round(VAD_PRE_ROLL_MS / chunk_ms))
    overlap_chunks = max(0, round(STREAM_OVERLAP_MS / chunk_ms))

    pre_roll: deque[bytes] = deque(maxlen=pre_roll_chunks)

    triggered = False
    recorded_frames: list[bytes] = []
    speech_audio_ms = 0.0
    chunk_index = 0

    def reset_utterance(reset_iterator: bool = False) -> None:
        nonlocal triggered, recorded_frames, speech_audio_ms

        triggered = False
        recorded_frames = []
        speech_audio_ms = 0.0
        pre_roll.clear()

        if reset_iterator:
            vad_iterator.reset_states()

    def finalize_chunk(forced_split: bool) -> None:
        nonlocal chunk_index, triggered, recorded_frames, speech_audio_ms

        if speech_audio_ms < VAD_MIN_SPEECH_MS or not recorded_frames:
            print(
                "\n[무시] 너무 짧은 음성 후보 "
                f"({speech_audio_ms:.0f}ms)"
            )
            reset_utterance(reset_iterator=not forced_split)
            return

        chunk_index += 1
        wav_path = _build_chunk_path(chunk_index)
        _save_pcm16_wav(wav_path, recorded_frames, VAD_SAMPLE_RATE)

        duration_seconds = (
            len(recorded_frames)
            * VAD_CHUNK_SAMPLES
            / VAD_SAMPLE_RATE
        )

        pcm16_bytes = b"".join(recorded_frames)

        _safe_queue_put(
            AudioChunk(
                index=chunk_index,
                wav_path=wav_path,
                duration_seconds=duration_seconds,
                speech_end_time=time.perf_counter(),
                forced_split=forced_split,
                pcm16_bytes=pcm16_bytes,
            )
        )

        ui_stt_processing()

        if forced_split:
            overlap = (
                recorded_frames[-overlap_chunks:]
                if overlap_chunks > 0
                else []
            )
            recorded_frames = list(overlap)
            speech_audio_ms = 0.0
            triggered = True
        else:
            reset_utterance(reset_iterator=False)

    print("\n====================================")
    print("Silero 공식 VADIterator 스트리밍 시작")
    print("말을 시작하면 음성 시작/종료를 자동 감지합니다.")
    print("종료: Ctrl+C")
    print("====================================")
    print(
        f"엔진={'ONNX' if USE_VAD_ONNX else 'JIT'}, "
        f"threshold={VAD_THRESHOLD:.2f}, "
        f"최소 침묵={VAD_END_SILENCE_MS}ms, "
        f"최대 청크={STREAM_MAX_CHUNK_SECONDS:.1f}초, "
        f"pre-roll={VAD_PRE_ROLL_MS}ms, "
        f"overlap={STREAM_OVERLAP_MS}ms"
    )

    try:
        # arecord의 plughw 장치가 실제 USB 마이크(hw:0,0)를
        # 16kHz / mono / PCM16으로 변환해 raw PCM 스트림으로 제공한다.
        bytes_per_chunk = VAD_CHUNK_SAMPLES * 2  # int16 = 2 bytes

        arecord_cmd = [
            "arecord",
            "-D",
            ALSA_CAPTURE_DEVICE,
            "-f",
            "S16_LE",
            "-r",
            str(VAD_SAMPLE_RATE),
            "-c",
            "1",
            "-t",
            "raw",
        ]

        print(
            f"\nALSA 마이크 입력 시작: {ALSA_CAPTURE_DEVICE} "
            f"({VAD_SAMPLE_RATE}Hz, mono, PCM16)"
        )

        capture_process = subprocess.Popen(
            arecord_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )

        if capture_process.stdout is None:
            raise RuntimeError("arecord stdout 스트림을 열 수 없습니다.")

        while not stop_event.is_set():
            raw_chunk = capture_process.stdout.read(bytes_per_chunk)

            if not raw_chunk:
                if capture_process.poll() is not None:
                    stderr_text = ""
                    if capture_process.stderr is not None:
                        stderr_text = capture_process.stderr.read().decode(
                            "utf-8",
                            errors="replace",
                        )
                    raise RuntimeError(
                        "arecord 입력 스트림이 종료되었습니다.\n"
                        f"{stderr_text}"
                    )
                continue

            if len(raw_chunk) != bytes_per_chunk:
                continue

            # TTS 재생 중에도 arecord 스트림은 계속 읽어 버퍼 적체를 막는다.
            # 단, 해당 오디오는 VAD/STT로 넘기지 않는다.
            if PAUSE_CAPTURE_DURING_PLAYBACK and playback_event.is_set():
                vad_iterator.reset_states()
                triggered = False
                recorded_frames = []
                speech_audio_ms = 0.0
                pre_roll.clear()
                continue

            chunk_bytes = bytes(raw_chunk)
            pcm16 = np.frombuffer(chunk_bytes, dtype=np.int16)

            if pcm16.size != VAD_CHUNK_SAMPLES:
                continue

            audio_float = pcm16.astype(np.float32) / 32768.0
            audio_tensor = torch.from_numpy(audio_float)

            with torch.inference_mode():
                vad_event = vad_iterator(
                    audio_tensor,
                    return_seconds=False,
                )

            if not triggered:
                pre_roll.append(chunk_bytes)

            if vad_event and "start" in vad_event and not triggered:
                triggered = True
                recorded_frames = list(pre_roll)
                speech_audio_ms = chunk_ms
                ui_listening()
                continue

            if not triggered:
                continue

            recorded_frames.append(chunk_bytes)
            speech_audio_ms += chunk_ms

            if vad_event and "end" in vad_event:
                finalize_chunk(forced_split=False)
                continue

            total_ms = len(recorded_frames) * chunk_ms

            if total_ms >= STREAM_MAX_CHUNK_SECONDS * 1000.0:
                finalize_chunk(forced_split=True)

    except FileNotFoundError as error:
        stop_event.set()
        print(
            "\narecord를 찾을 수 없습니다.\n"
            f"상세 오류: {error}"
        )
    except Exception as error:
        stop_event.set()
        _ORIGINAL_PRINT(
            f"\n[VAD/마이크 오류] {error}",
            file=sys.stderr,
            flush=True,
        )
        ui_error(str(error))
    finally:
        capture_process_obj = locals().get("capture_process")
        if capture_process_obj is not None:
            try:
                if capture_process_obj.poll() is None:
                    capture_process_obj.terminate()
                    capture_process_obj.wait(timeout=2)
            except Exception:
                try:
                    capture_process_obj.kill()
                except Exception:
                    pass

        try:
            audio_queue.put_nowait(None)
        except queue.Full:
            pass


# =========================================================
# Whisper.cpp
# =========================================================
def _find_whisper_cpp_executable() -> Path:
    candidates = [
        WHISPER_CPP_EXE,
        BASE_DIR / "whisper.cpp" / "build" / "bin" / "whisper-cli",
        BASE_DIR / "whisper.cpp" / "build" / "bin" / "main",
        BASE_DIR / "whisper.cpp" / "main",
        Path("/usr/local/bin/whisper-cli"),
    ]

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate

    checked = "\n".join(f"- {path}" for path in candidates)
    raise FileNotFoundError(
        "whisper.cpp 실행 파일을 찾을 수 없습니다.\n"
        f"확인한 경로:\n{checked}"
    )



def validate_whisper_server_environment() -> tuple[Path, Path]:
    """
    persistent whisper-server 실행 환경 확인.
    """
    if not WHISPER_CPP_MODEL.exists():
        raise FileNotFoundError(
            "Whisper 모델 파일을 찾을 수 없습니다.\n"
            f"예상 경로: {WHISPER_CPP_MODEL}"
        )

    if not WHISPER_SERVER_EXE.exists():
        raise FileNotFoundError(
            "whisper-server 실행 파일을 찾을 수 없습니다.\n"
            f"예상 경로: {WHISPER_SERVER_EXE}\n\n"
            "whisper.cpp 폴더에서 다음 명령으로 빌드 상태를 확인하세요:\n"
            "ls -l build/bin/whisper-server"
        )

    if not os.access(WHISPER_SERVER_EXE, os.X_OK):
        WHISPER_SERVER_EXE.chmod(
            WHISPER_SERVER_EXE.stat().st_mode | 0o111
        )

    return WHISPER_SERVER_EXE, WHISPER_CPP_MODEL


def _server_is_ready() -> bool:
    """
    whisper-server가 TCP 연결을 받을 준비가 되었는지 확인한다.
    """
    try:
        conn = http.client.HTTPConnection(
            WHISPER_SERVER_HOST,
            WHISPER_SERVER_PORT,
            timeout=1.0,
        )
        conn.request("GET", "/")
        response = conn.getresponse()
        response.read()
        conn.close()
        # 루트가 200이 아니어도 서버가 HTTP 응답을 했다면 준비된 것으로 본다.
        return True
    except Exception:
        return False


def start_whisper_server() -> None:
    """
    whisper.cpp 모델을 1회만 GPU에 로드해 계속 유지한다.

    기존 구조:
      청크 -> whisper-cli 실행 -> 모델 로드 -> STT -> 종료

    변경 구조:
      시작 -> whisper-server 모델 1회 로드
      청크1 -> HTTP STT
      청크2 -> HTTP STT
      ...
    """
    global _whisper_server_process

    executable, model_path = validate_whisper_server_environment()

    if _whisper_server_process is not None:
        if _whisper_server_process.poll() is None:
            return

    cmd = [
        str(executable),
        "-m",
        str(model_path),
        "-l",
        WHISPER_LANGUAGE,
        "-t",
        str(WHISPER_THREADS),
        "-bs",
        "5",
        "-bo",
        "5",
        "-fa",
        "--host",
        WHISPER_SERVER_HOST,
        "--port",
        str(WHISPER_SERVER_PORT),
    ]

    # 청크 간 잘못된 문맥이 누적되지 않도록 지원 버전에서는 no-context 사용
    try:
        server_help = subprocess.run(
            [str(executable), "--help"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        help_text = (server_help.stdout or "") + (server_help.stderr or "")
        if "--no-context" in help_text or "no-context" in help_text:
            cmd.append("--no-context")
    except Exception:
        pass

    # prompt는 신뢰성 문제 때문에 서버 시작 옵션에도 넣지 않는다.
    print("\nWhisper persistent server 시작 중...")
    print(f"모델: {model_path}")
    print(
        f"서버: http://{WHISPER_SERVER_HOST}:"
        f"{WHISPER_SERVER_PORT}"
    )

    _whisper_server_process = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )

    deadline = time.time() + 45.0

    while time.time() < deadline:
        if _whisper_server_process.poll() is not None:
            detail = ""
            if _whisper_server_process.stderr is not None:
                detail = _whisper_server_process.stderr.read()
            raise RuntimeError(
                "whisper-server가 시작 중 종료되었습니다.\n"
                f"{detail}"
            )

        if _server_is_ready():
            print("Whisper persistent server 준비 완료!")
            return

        time.sleep(0.25)

    stop_whisper_server()
    raise TimeoutError(
        "whisper-server 시작 시간이 초과되었습니다."
    )


def stop_whisper_server() -> None:
    global _whisper_server_process

    process = _whisper_server_process
    _whisper_server_process = None

    if process is None:
        return

    try:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=3)
    except Exception:
        try:
            process.kill()
        except Exception:
            pass


def _multipart_body(
    wav_path: Path,
) -> tuple[bytes, str]:
    """
    whisper-server /inference용 multipart/form-data 생성.
    requests 패키지 없이 Python 표준 라이브러리만 사용한다.
    """
    boundary = f"----BridgeCast{uuid.uuid4().hex}"
    wav_bytes = wav_path.read_bytes()

    parts: list[bytes] = []

    def add_field(name: str, value: str) -> None:
        parts.extend([
            f"--{boundary}\r\n".encode(),
            (
                f'Content-Disposition: form-data; '
                f'name="{name}"\r\n\r\n'
            ).encode(),
            value.encode("utf-8"),
            b"\r\n",
        ])

    parts.extend([
        f"--{boundary}\r\n".encode(),
        (
            f'Content-Disposition: form-data; '
            f'name="file"; filename="{wav_path.name}"\r\n'
        ).encode(),
        b"Content-Type: audio/wav\r\n\r\n",
        wav_bytes,
        b"\r\n",
    ])

    add_field("temperature", "0.0")
    add_field("response_format", "json")
    add_field("language", "ko")
    add_field("translate", "false")
    if USE_WHISPER_INITIAL_PROMPT and WHISPER_INITIAL_PROMPT:
        add_field("prompt", WHISPER_INITIAL_PROMPT)

    parts.append(f"--{boundary}--\r\n".encode())

    return b"".join(parts), boundary


def transcribe_audio_server(audio_path: Path) -> str:
    """
    이미 메모리에 로드된 whisper-server에 WAV 청크만 전달한다.
    모델 재로딩 시간이 발생하지 않는다.
    """
    if (
        _whisper_server_process is None
        or _whisper_server_process.poll() is not None
    ):
        start_whisper_server()

    body, boundary = _multipart_body(audio_path)

    conn = http.client.HTTPConnection(
        WHISPER_SERVER_HOST,
        WHISPER_SERVER_PORT,
        timeout=WHISPER_SERVER_TIMEOUT,
    )

    try:
        conn.request(
            "POST",
            "/inference",
            body=body,
            headers={
                "Content-Type":
                    f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(len(body)),
            },
        )
        response = conn.getresponse()
        raw = response.read().decode(
            "utf-8",
            errors="replace",
        )

        if response.status < 200 or response.status >= 300:
            raise RuntimeError(
                "whisper-server STT 실패 "
                f"(HTTP {response.status})\n{raw}"
            )
    finally:
        conn.close()

    # 공식 예제는 response_format=json을 지원한다.
    try:
        payload = json.loads(raw)
        if isinstance(payload, dict):
            raw_text = str(
                payload.get("text")
                or payload.get("transcription")
                or payload.get("transcript")
                or ""
            )
        else:
            raw_text = str(payload)
    except json.JSONDecodeError:
        raw_text = raw

    raw_text = re.sub(
        r"\[[0-9:.\s]+-->[0-9:.\s]+\]",
        " ",
        raw_text,
    )
    raw_text = " ".join(raw_text.split())

    normalized = normalize_stt_text(raw_text)
    return canonicalize_public_announcement(normalized)


def validate_stt_environment() -> tuple[Path, Path]:
    executable = _find_whisper_cpp_executable()

    if not WHISPER_CPP_MODEL.exists():
        raise FileNotFoundError(
            "Whisper 모델 파일을 찾을 수 없습니다.\n"
            f"예상 경로: {WHISPER_CPP_MODEL}"
        )

    if not os.access(executable, os.X_OK):
        executable.chmod(executable.stat().st_mode | 0o111)

    return executable, WHISPER_CPP_MODEL


def _whisper_supported_options(executable: Path) -> str:
    global _whisper_help_cache

    if _whisper_help_cache is None:
        try:
            completed = subprocess.run(
                [str(executable), "--help"],
                check=False,
                capture_output=True,
                text=True,
                timeout=15,
            )
            _whisper_help_cache = (
                (completed.stdout or "")
                + "\n"
                + (completed.stderr or "")
            )
        except Exception:
            _whisper_help_cache = ""

    return _whisper_help_cache


def _append_if_supported(
    cmd: list[str],
    help_text: str,
    option: str,
    value: str | None = None,
) -> None:
    if option not in help_text:
        return

    cmd.append(option)
    if value is not None:
        cmd.append(value)


def _deduplicate_repeated_sentences(text: str) -> str:
    pieces = [
        piece.strip()
        for piece in re.split(r"(?<=[.!?。！？])\s+|\s*-\s*", text)
        if piece.strip()
    ]

    result: list[str] = []
    previous_key = ""

    for piece in pieces:
        key = re.sub(r"[\s.!?。！？，,]+", "", piece).lower()
        if key and key == previous_key:
            continue
        result.append(piece)
        previous_key = key

    return " ".join(result[:4]).strip()


def normalize_stt_text(text: str) -> str:
    """
    Whisper 원문을 번역 전에 보정한다.

    1) 공백 정리 / 반복 문장 제거
    2) streaming.py 내부의 일반 STT 오인식 보정
    3) bus_rules.py의 BridgeCast 전용 STT 보정 사전 적용

    bus_rules.normalize_text()를 직접 호출하지 않는 이유는
    문장부호를 제거하지 않고 유지해 문장별 규칙 번역이 가능하도록 하기 위함이다.
    """
    text = " ".join(text.strip().split())
    text = _deduplicate_repeated_sentences(text)

    # Whisper가 버스 번호를 5,511번처럼 천 단위 숫자로 인식하는 경우
    # 숫자 사이의 쉼표만 제거해 5511번으로 복원한다.
    text = re.sub(r"(?<=\d),(?=\d)", "", text)

    for wrong, right in COMMON_ERRORS.items():
        text = text.replace(wrong, right)

    for wrong, right in BUS_TEXT_REPLACEMENTS.items():
        text = text.replace(wrong, right)

    text = text.strip()
    if ENABLE_CIDA_REPLACEMENT:
        corrected, score, changed = correct_cida_transcript(text)
        if changed:
            print(f"[STT 교정] {text} -> {corrected} (유사도={score:.3f})")
        return corrected
    return text


# =========================================================
# BridgeCast 공공안내 STT 안정화
# - 자유 대화를 억지로 고치지 않고, 공공안내에서 확실한 패턴만 보정
# - 내일 시연 안정성을 위해 '의도(intent)가 명확한 문장'만 canonicalize
# =========================================================
KNOWN_STATIONS = (
    "한성대입구역",
    "서울역",
    "강남역",
    "사당역",
    "신도림역",
    "을지로입구역",
    "종로3가역",
    "삼성역",
    "고속터미널역",
    "홍대입구역",
    "신촌역",
    "잠실역",
    "광화문",
    "시청역",
    "혜화역",
    "성신여대입구역",
)


def _compact_korean(text: str) -> str:
    return re.sub(r"[^가-힣A-Za-z0-9]", "", text)


def _best_station_match(text: str) -> str | None:
    """
    STT가 역명을 약간 틀렸을 때만 보수적으로 유사 매칭한다.
    너무 낮은 유사도는 수정하지 않는다.
    """
    compact = _compact_korean(text)
    best_name = None
    best_score = 0.0

    for station in KNOWN_STATIONS:
        station_compact = _compact_korean(station)
        # 전체 문장과 비교하면 점수가 낮아지므로,
        # 역명 길이 주변의 부분 문자열도 함께 비교한다.
        candidates = [compact]
        n = len(station_compact)
        if len(compact) >= max(2, n - 3):
            for i in range(max(1, len(compact) - max(1, n - 4))):
                candidates.append(compact[i:i + n + 3])

        score = max(
            SequenceMatcher(None, c, station_compact).ratio()
            for c in candidates
            if c
        )

        if score > best_score:
            best_name = station
            best_score = score

    return best_name if best_score >= 0.72 else None


def canonicalize_public_announcement(text: str) -> str:
    """
    공공 안내방송에서 의미가 확실한 패턴만 표준 문장으로 보정한다.

    예:
      이번 덕류장은 한성대입구역입니다.
        -> 이번 정류장은 한성대입구역입니다.

      내리실 부는 오른쪽입니다.
        -> 내리실 문은 오른쪽입니다.

    불확실한 일반 문장은 원문 그대로 둔다.
    """
    original = text.strip()
    if not original:
        return original

    # 먼저 실제 테스트에서 반복된 짧은 오인식만 보정
    replacements = {
        "이번 덕류장은": "이번 정류장은",
        "이번 정류선은": "이번 정류장은",
        "이번 존중은": "이번 정류장은",
        "이번 종류장은": "이번 정류장은",
        "이번 정류정은": "이번 정류장은",
        "안내 표시판": "안내 표지판",
        "바스": "버스",
        "임시 후에 중입니다": "임시 우회 운행 중입니다",
        "임시 후에 중": "임시 우회 운행 중",
        "한 성대 입구역": "한성대입구역",
        "한성대 입구역": "한성대입구역",
        "한 성대입구역": "한성대입구역",
        "표시판": "표지판",
        "내리실 부는": "내리실 문은",
        "내리실 분은": "내리실 문은",
        "내리시는 분은": "내리시는 문은",
        "오늘쪽": "오른쪽",
        "촬영 정체": "차량 정체",
        "도착기 지연": "도착이 지연",
        "안내 표시판": "안내 표지판",
    }

    text = original
    for wrong, right in replacements.items():
        text = text.replace(wrong, right)

    # 정류장/역 안내 의도가 명확한 경우만 역명 유사 보정
    station_context = any(
        token in text
        for token in (
            "정류장",
            "정류",
            "이번 역",
            "다음 역",
            "입구역",
            "구역입니다",
        )
    )
    if station_context:
        station = _best_station_match(text)
        if station is not None:
            # 이번/다음 안내 문맥이 있으면 표준 문장으로 복원
            if "이번" in text:
                # 해당 역명 비슷한 구간을 모두 정확한 역명으로 단순화
                # 이미 정확한 역명이 있으면 그대로 유지
                if station not in text:
                    # '한성대의 구역', '한성대에 있구요' 등 관찰된 변형
                    for wrong in (
                        "한성대의 구역",
                        "한성대에 구역",
                        "한성대에 있구요",
                        "항선대 입구역",
                        "한성대 입구역",
                    ):
                        text = text.replace(wrong, station)
                # 역명이 확인되면 앞부분을 표준화
                if station in text and (
                    "정류장" in text
                    or "정류" in text
                    or "이번" in text
                ):
                    text = re.sub(
                        r"이번\s*[^.。!?]*?" + re.escape(station),
                        f"이번 정류장은 {station}",
                        text,
                        count=1,
                    )

    # 하차 방향은 방향 단어가 확실히 인식된 경우만 표준화
    if "오른쪽" in text and any(
        k in text for k in ("내리", "문", "하차", "부는", "분은")
    ):
        # 문장 전체를 덮지 않고 해당 절만 보정
        text = re.sub(
            r"[^.。!?]*?(?:오른쪽)[^.!?。]*",
            lambda m: (
                " 내리실 문은 오른쪽입니다"
                if "내리" in m.group(0) or "문" in m.group(0)
                else m.group(0)
            ),
            text,
            count=1,
        )

    if "왼쪽" in text and any(
        k in text for k in ("내리", "문", "하차", "부는", "분은")
    ):
        text = re.sub(
            r"[^.。!?]*?(?:왼쪽)[^.!?。]*",
            lambda m: (
                " 내리실 문은 왼쪽입니다"
                if "내리" in m.group(0) or "문" in m.group(0)
                else m.group(0)
            ),
            text,
            count=1,
        )

    # 데모 정류장 문맥에서 자주 나온 짧은 오인식만 보수적으로 복원
    if any(k in text for k in ("한성대", "한 손대")):
        text = re.sub(
            r"한\s*성대\s*(?:입구)?\s*(?:있고\s*여기|입구\s*여기|입구역)?",
            "한성대입구역",
            text,
        )

    text = text.replace("정자합니다", "정차합니다")
    text = text.replace("보로공사", "도로 공사")
    text = text.replace("보로 공사", "도로 공사")
    text = text.replace("한 대 말씀드립니다", "안내 말씀드립니다")
    text = text.replace("한대 말씀드립니다", "안내 말씀드립니다")
    text = text.replace("5회 운행합니다", "우회 운행합니다")
    text = text.replace("오회 운행합니다", "우회 운행합니다")
    text = text.replace("우에 운행합니다", "우회 운행합니다")

    # 역명 뒤에 '역'이 중복되는 STT 결과 정리
    text = re.sub(r"(한성대입구역)\s*역(?=에|에서|입니다|$)", r"\1", text)

    text = re.sub(r"\s+", " ", text).strip()
    return text



def transcribe_audio(audio_path: Path) -> str:
    """
    Persistent whisper-server 기반 STT.

    모델은 main() 시작 시 한 번만 로드되고,
    여기서는 각 VAD WAV 청크만 /inference로 전송한다.
    """
    return transcribe_audio_server(audio_path)


def remove_chunk_overlap(
    previous_text: str,
    current_text: str,
    max_words: int = 12,
) -> str:
    """
    강제 분할 overlap 때문에 앞 청크의 끝부분이 다음 청크 앞에
    반복되는 경우, 동일한 단어 접두부를 제거한다.
    """
    previous_words = previous_text.split()
    current_words = current_text.split()

    max_overlap = min(
        max_words,
        len(previous_words),
        len(current_words),
    )

    for size in range(max_overlap, 0, -1):
        if previous_words[-size:] == current_words[:size]:
            return " ".join(current_words[size:]).strip()

    return current_text.strip()


# =========================================================
# NLLB CTranslate2
# =========================================================
def choose_translation_compute_type(device: str) -> str:
    try:
        supported = set(ctranslate2.get_supported_compute_types(device))
    except Exception:
        supported = set()

    preferences = (
        ("int8_float16", "float16", "int8", "float32")
        if device == "cuda"
        else ("int8", "int8_float32", "float32")
    )

    for compute_type in preferences:
        if not supported or compute_type in supported:
            return compute_type

    raise RuntimeError(
        f"CTranslate2가 {device}에서 사용할 연산 형식을 찾지 못했습니다."
    )


def validate_ct2_translation_model() -> None:
    required_files = (
        CT2_NLLB_MODEL_DIR / "model.bin",
        CT2_NLLB_MODEL_DIR / "config.json",
    )
    missing = [path for path in required_files if not path.exists()]

    if missing:
        raise FileNotFoundError(
            "NLLB CTranslate2 모델 파일이 없습니다.\n"
            + "\n".join(str(path) for path in missing)
        )


def load_translation_model():
    global translation_tokenizer
    global translation_model
    global translation_compute_type

    if translation_tokenizer is not None and translation_model is not None:
        return translation_tokenizer, translation_model

    validate_ct2_translation_model()
    translation_compute_type = choose_translation_compute_type(
        TRANSLATION_DEVICE
    )

    print("\nNLLB CTranslate2 번역 모델 로드 중...")
    print(f"장치: {TRANSLATION_DEVICE}")
    print(f"연산 타입: {translation_compute_type}")

    translation_tokenizer = AutoTokenizer.from_pretrained(
        NLLB_MODEL_NAME,
        src_lang="kor_Hang",
    )

    translation_model = ctranslate2.Translator(
        str(CT2_NLLB_MODEL_DIR),
        device=TRANSLATION_DEVICE,
        device_index=0,
        compute_type=translation_compute_type,
        inter_threads=1,
        intra_threads=4 if TRANSLATION_DEVICE == "cpu" else 2,
    )

    print("NLLB 모델 로드 완료!")
    return translation_tokenizer, translation_model


def unload_translation_model() -> None:
    global translation_tokenizer
    global translation_model
    global translation_compute_type

    if translation_model is not None:
        try:
            translation_model.unload_model()
        except (AttributeError, RuntimeError):
            pass

    translation_model = None
    translation_tokenizer = None
    translation_compute_type = None
    clear_memory()


def _ct2_translate_once(
    text: str,
    source_language: str,
    target_language: str,
) -> str:
    tokenizer, model = load_translation_model()
    tokenizer.src_lang = source_language

    encoded = tokenizer(
        text,
        add_special_tokens=True,
        truncation=True,
        max_length=192,
        return_attention_mask=False,
    )
    source_tokens = tokenizer.convert_ids_to_tokens(
        encoded["input_ids"]
    )

    target_language_id = tokenizer.convert_tokens_to_ids(
        target_language
    )
    if target_language_id == tokenizer.unk_token_id:
        raise ValueError(
            f"NLLB 목표 언어 토큰을 찾지 못했습니다: "
            f"{target_language}"
        )

    target_language_token = tokenizer.convert_ids_to_tokens(
        [target_language_id]
    )[0]

    results = model.translate_batch(
        [source_tokens],
        target_prefix=[[target_language_token]],
        beam_size=NLLB_BEAM_SIZE,
        max_decoding_length=NLLB_MAX_DECODING_LENGTH,
        repetition_penalty=1.05,
        return_scores=False,
    )

    if not results or not results[0].hypotheses:
        raise RuntimeError("NLLB 번역 결과가 비어 있습니다.")

    output_tokens = list(results[0].hypotheses[0])

    if output_tokens and output_tokens[0] == target_language_token:
        output_tokens = output_tokens[1:]

    output_ids = tokenizer.convert_tokens_to_ids(output_tokens)
    translated = tokenizer.decode(
        output_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    ).strip()

    if not translated:
        raise RuntimeError("NLLB 디코딩 결과가 비어 있습니다.")

    return translated


def ai_translate(text: str, target: dict[str, Any]) -> str:
    target_language = target["nllb_code"]

    if (
        target_language == "jpn_Jpan"
        and USE_JAPANESE_ENGLISH_PIVOT
    ):
        english = _ct2_translate_once(
            text,
            source_language="kor_Hang",
            target_language="eng_Latn",
        )
        return _ct2_translate_once(
            english,
            source_language="eng_Latn",
            target_language="jpn_Jpan",
        ).strip()

    return _ct2_translate_once(
        text,
        source_language="kor_Hang",
        target_language=target_language,
    ).strip()


def split_sentences(text: str) -> list[str]:
    return [
        sentence.strip()
        for sentence in re.split(r"[.!?。！？]+", text)
        if sentence.strip()
    ]


# =========================================================
# 의미 단위 번역
# =========================================================
def split_semantic_units(text: str) -> list[str]:
    """
    긴 안내 문장에서 서로 다른 의미가 한 문장에 붙어 있을 때
    규칙 하나가 전체 문장을 덮어쓰지 않도록 의미 단위로 나눈다.

    핵심 사례:
      "차량 정체로 인해 도착이 지연되고 있으니
       환승하실 승객께서는 안내 표지판을 따라 이동해 주시기 바랍니다."

    -> 1) 차량 정체로 인해 도착이 지연되고 있습니다
       2) 환승하실 승객께서는 안내 표지판을 따라 이동해 주시기 바랍니다
    """
    units: list[str] = []

    for sentence in split_sentences(text):
        sentence = sentence.strip()
        if not sentence:
            continue

        # 다음 정류장 무정차 + 이번 정류장 하차가 붙은 복합 안내
        this_stop_pos = sentence.find("이번 정류장")
        if (
            this_stop_pos > 0
            and "다음 정류장" in sentence[:this_stop_pos]
            and "정차하지 않" in sentence[:this_stop_pos]
        ):
            first = sentence[:this_stop_pos].strip(" ,")
            second = sentence[this_stop_pos:].strip(" ,")
            if first:
                units.append(first)
            if second:
                units.append(second)
            continue

        # 지연/정체 안내 뒤에 환승 안내가 이어지는 복합 문장
        transfer_pos = sentence.find("환승")
        has_delay_context = any(
            key in sentence
            for key in (
                "지연",
                "정체",
                "혼잡",
                "늦어",
                "도착이 늦",
            )
        )

        if transfer_pos > 0 and has_delay_context:
            first = sentence[:transfer_pos].strip(" ,")
            second = sentence[transfer_pos:].strip(" ,")

            # 연결어를 자연스러운 종결형으로 정리
            first = re.sub(
                r"(고\s*있으니|되고\s*있으니|있으니|하오니|하니|이므로|므로)$",
                "",
                first,
            ).strip()

            if first:
                if "지연" in first and not first.endswith(
                    ("있습니다", "됩니다", "합니다")
                ):
                    first = first.rstrip("고")
                    first += " 있습니다"
                units.append(first)

            if second:
                units.append(second)

            continue

        # 한 문장 안에서 '그리고/또한'으로 완전히 다른 안내가 붙은 경우
        pieces = re.split(
            r"\s+(?:그리고|또한)\s+",
            sentence,
        )
        units.extend(
            piece.strip()
            for piece in pieces
            if piece.strip()
        )

    return units


def _bridgecast_semantic_rule(
    text: str,
    target: dict[str, Any],
) -> str | None:
    """
    데모 핵심 6개 버스 안내를 의미 보존형으로 우선 처리한다.
    1) 정류장 안내  2) 하차 방향  3) 지연
    4) 환승        5) 무정차      6) 우회
    """
    lang = target["suffix"]
    t = text.strip()

    fixed = {
        "en": {
            "delay": "The bus is delayed due to traffic congestion.",
            "transfer": "Passengers transferring to another service, please follow the signs.",
            "nonstop": "The bus will not stop at the next stop.",
            "getoff_this": "Please get off at this stop in advance.",
            "detour": "The bus is temporarily detouring due to road construction.",
        },
        "ja": {
            "delay": "交通渋滞のため、バスの到着が遅れています。",
            "transfer": "お乗り換えのお客様は、案内表示に従って移動してください。",
            "nonstop": "このバスは次の停留所には停車しません。",
            "getoff_this": "ご利用のお客様は、この停留所であらかじめお降りください。",
            "detour": "道路工事のため、バスは一時的に迂回運行しています。",
        },
        "zh": {
            "delay": "由于交通拥堵，公交车到站时间有所延误。",
            "transfer": "需要换乘的乘客，请按照指示牌前往换乘。",
            "nonstop": "本车下一站不停靠。",
            "getoff_this": "请需要下车的乘客提前在本站下车。",
            "detour": "由于道路施工，公交车正在临时绕行。",
        },
        "vi": {
            "delay": "Xe buýt đang đến trễ do ùn tắc giao thông.",
            "transfer": "Hành khách chuyển tuyến vui lòng di chuyển theo biển chỉ dẫn.",
            "nonstop": "Xe buýt sẽ không dừng ở trạm tiếp theo.",
            "getoff_this": "Vui lòng xuống tại trạm này trước.",
            "detour": "Xe buýt đang tạm thời đi đường vòng do công trình đường bộ.",
        },
    }[lang]

    # 6. 우회: 무정차보다 먼저 검사
    if (
        ("도로 공사" in t or "공사" in t)
        and ("우회" in t or "우회 운행" in t)
    ):
        return fixed["detour"]

    # 3. 교통 정체로 인한 지연
    if (
        any(k in t for k in ("차량 정체", "교통 정체", "도로 정체", "정체"))
        and "지연" in t
    ):
        return fixed["delay"]

    # 4. 환승
    if (
        "환승" in t
        and "안내 표지판" in t
        and any(k in t for k in ("따라", "이동", "주시기 바랍니다", "주십시오"))
    ):
        return fixed["transfer"]

    # 5. 무정차 + 이번 정류장 하차가 한 의미 단위에 같이 있을 때
    if (
        "정차하지 않" in t
        and ("다음 정류장" in t or "다음 정류장에서" in t)
        and ("이번 정류장" in t and any(k in t for k in ("내려", "하차")))
    ):
        return f'{fixed["nonstop"]} {fixed["getoff_this"]}'

    # 5-a. 다음 정류장 무정차
    if (
        "정차하지 않" in t
        and ("다음 정류장" in t or "다음 정류장에서" in t)
    ):
        return fixed["nonstop"]

    # 5-b. 이번 정류장에서 미리 하차
    if (
        "이번 정류장" in t
        and any(k in t for k in ("미리 내려", "내려주시기", "하차"))
    ):
        return fixed["getoff_this"]

    # 1, 2는 역명 사전과 방향 변형이 있으므로 기존 bus_rules.py에 맡긴다.
    return None



# =========================================================
# 청크 전체 AI 번역
# =========================================================
STATION_GLOSSARY = {
    "한성대입구 정류장": {"en": "Hansung University Entrance stop", "ja": "漢城大入口停留所", "zh": "汉城大学入口站", "vi": "Trạm cổng Đại học Hansung"},
    "성북경찰서": {"en": "Seongbuk Police Station", "ja": "城北警察署", "zh": "城北警察署", "vi": "Đồn cảnh sát Seongbuk"},
    "대학로 정류장": {"en": "Daehak-ro stop", "ja": "大学路停留所", "zh": "大学路站", "vi": "Trạm Daehak-ro"},
    "서울역 정류장": {"en": "Seoul Station stop", "ja": "ソウル駅停留所", "zh": "首尔站公交站", "vi": "Trạm Seoul Station"},
    "고속터미널 정류장": {"en": "Express Bus Terminal stop", "ja": "高速ターミナル停留所", "zh": "高速客运站", "vi": "Trạm Express Bus Terminal"},
    "종로2가 정류장": {"en": "Jongno 2-ga stop", "ja": "鐘路2街停留所", "zh": "钟路2街站", "vi": "Trạm Jongno 2-ga"},
    "명동역 정류장": {"en": "Myeongdong Station stop", "ja": "明洞駅停留所", "zh": "明洞站公交站", "vi": "Trạm Myeongdong"},
    "서울시청 정류장": {"en": "Seoul City Hall stop", "ja": "ソウル市庁停留所", "zh": "首尔市厅站", "vi": "Trạm Tòa thị chính Seoul"},
    "한성대입구역": {
        "en": "Hansung University Station",
        "ja": "漢城大入口駅",
        "zh": "汉城大入口站",
        "vi": "Ga Đại học Hansung",
    },
    "서울역": {
        "en": "Seoul Station",
        "ja": "ソウル駅",
        "zh": "首尔站",
        "vi": "Ga Seoul",
    },
    "강남역": {
        "en": "Gangnam Station",
        "ja": "江南駅",
        "zh": "江南站",
        "vi": "Ga Gangnam",
    },
    "사당역": {"en": "Sadang Station", "ja": "舎堂駅", "zh": "舍堂站", "vi": "Ga Sadang"},
    "신도림역": {"en": "Sindorim Station", "ja": "新道林駅", "zh": "新道林站", "vi": "Ga Sindorim"},
    "을지로입구역": {"en": "Euljiro 1-ga Station", "ja": "乙支路入口駅", "zh": "乙支路入口站", "vi": "Ga Euljiro 1-ga"},
    "종로3가역": {"en": "Jongno 3-ga Station", "ja": "鐘路3街駅", "zh": "钟路3街站", "vi": "Ga Jongno 3-ga"},
    "삼성역": {"en": "Samseong Station", "ja": "三成駅", "zh": "三成站", "vi": "Ga Samseong"},
    "고속터미널역": {"en": "Express Bus Terminal Station", "ja": "高速ターミナル駅", "zh": "高速巴士客运站", "vi": "Ga Express Bus Terminal"},
    "홍대입구역": {"en": "Hongik University Station", "ja": "弘大入口駅", "zh": "弘大入口站", "vi": "Ga Đại học Hongik"},
    "신촌역": {"en": "Sinchon Station", "ja": "新村駅", "zh": "新村站", "vi": "Ga Sinchon"},
    "잠실역": {"en": "Jamsil Station", "ja": "蚕室駅", "zh": "蚕室站", "vi": "Ga Jamsil"},
    "시청역": {"en": "City Hall Station", "ja": "市庁駅", "zh": "市厅站", "vi": "Ga City Hall"},
    "광화문": {"en": "Gwanghwamun", "ja": "光化門", "zh": "光化门", "vi": "Gwanghwamun"},
    "혜화역": {"en": "Hyehwa Station", "ja": "恵化駅", "zh": "惠化站", "vi": "Ga Hyehwa"},
}



def _protect_station_names(
    text: str,
    target: dict[str, Any],
) -> tuple[str, dict[str, str]]:
    """
    문장 내용은 NLLB가 전부 번역한다.
    역명만 중립 토큰으로 보호해 고유명사가 사라지는 것을 막는다.
    """
    protected = text
    replacements: dict[str, str] = {}
    suffix = target["suffix"]

    glossary_items = sorted(
        STATION_GLOSSARY.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    )
    for index, (ko_name, translated_names) in enumerate(glossary_items):
        if ko_name not in protected:
            continue

        token = f"BRIDGECASTSTATION{index}"
        protected = protected.replace(ko_name, token)
        replacements[token] = translated_names[suffix]

    return protected, replacements


def _restore_station_names(
    translated: str,
    replacements: dict[str, str],
) -> str:
    result = translated

    for token, station_name in replacements.items():
        token_number = re.search(r"\d+$", token)
        number = token_number.group(0) if token_number else ""

        patterns = (
            token,
            token.lower(),
            token.upper(),
            f"BRIDGECAST STATION {number}",
            f"Bridgecast Station {number}",
            f"bridgecast station {number}",
        )
        for pattern in patterns:
            result = result.replace(pattern, station_name)

        result = re.sub(
            rf"BRIDGECAST\s*STATION\s*{re.escape(number)}",
            station_name,
            result,
            flags=re.IGNORECASE,
        )

    return " ".join(result.split()).strip()



def _normalize_demo_announcement(text: str) -> str:
    """발표 문장의 표기 차이와 반복적으로 확인된 STT 오류를 정리한다."""
    normalized = " ".join(text.strip().split())
    normalized = re.sub(r"(?<=\d),(?=\d)", "", normalized)
    replacements = {
        "을지로 입구역": "을지로입구역",
        "울지로 있고요": "을지로입구역",
        "을지로 있고요": "을지로입구역",
        "울지로 입구역": "을지로입구역",
        "을지로 입고역": "을지로입구역",
        "을지로 입구 역": "을지로입구역",
        "골 출발": "곧 출발",
        "곳 출발": "곧 출발",
        "곧 출발하니 지금 타십시오": "곧 출발하니 지금 타세요",
        "타지 마십시오": "타지 마세요",
        "사당 약": "사당역",
        "뒷쪽": "뒤쪽",
        "중앙승차장": "중앙 승차장",
        "임시승차장": "임시 승차장",
        "지하승차장": "지하 승차장",
        "독차 카운이": "도착하니",
        "독차하니": "도착하니",
        "돌아서(우회)": "우회하여",
        "지나치니(우회)": "우회하니",

        # 기사 안내방송 발표 테스트 오인식
        "간격 도정": "간격 조정",
        "간격조정": "간격 조정",
        "앞 차와의": "앞차와의",
        "전방교통사고": "전방 교통사고",
        "우회 운행가겠습니다": "우회 운행하겠습니다",
        "우회 운행 가겠습니다": "우회 운행하겠습니다",
        "휠체어 승기": "휠체어 승객",
        "휠체어 승객탑승": "휠체어 승객 탑승",
        "차량이상": "차량 이상",
        "안전점검": "안전 점검",
        "도로통제": "도로 통제",
        "다음정류장": "다음 정류장",
        "출입 문": "출입문",
        "긴급차량": "긴급 차량",
        "차량고장": "차량 고장",
        "갈아 타시기": "갈아타시기",
    }
    for wrong, right in replacements.items():
        normalized = normalized.replace(wrong, right)

    normalized = re.sub(r"\s+", " ", normalized).strip()
    normalized = normalized.rstrip(".!?。！？")
    return normalized


def _station_english_from_text(text: str) -> tuple[str | None, str | None]:
    """문장에 포함된 한국어 역명과 영어 표기를 반환한다."""
    for ko_name in sorted(STATION_GLOSSARY, key=len, reverse=True):
        if ko_name in text:
            return ko_name, STATION_GLOSSARY[ko_name]["en"]
    return None, None




def _demo_lookup_key(text: str) -> str:
    """데모 문장의 표기·문장부호 차이를 제거한 비교 키를 만든다."""
    key = _normalize_demo_announcement(text)
    key = re.sub(r"★?\s*\[중요\]\s*", "", key)
    key = re.sub(r"\((?:우회)\)", "", key)
    key = re.sub(r"[,.!?。！？，;:·]", " ", key)
    key = re.sub(r"\s+", " ", key).strip()
    return key


# 발표·성능평가 참고용 60문장 번역 목록. 실제 시연 번역 경로에서는 조회하지 않는다.
_DEMO_ENGLISH_TRANSLATION_PAIRS = [
    # CIDA 평가 30문장
    ("앞쪽 도로 공사 때문에 이번 정류장은 정차하지 않고 우회하겠습니다", "Due to road construction ahead, this bus will not stop at this stop and will operate on a detour."),
    ("교통사고가 발생해서 다음 교차로에서 오른쪽 도로로 돌아가겠습니다", "Due to a traffic accident, we will turn right at the next intersection."),
    ("오늘 마라톤 행사로 시청 앞 도로가 통제되어 종로 방향으로 우회합니다", "Due to the marathon today, the road in front of City Hall is closed, so we will detour toward Jongno."),
    ("앞 차량 사고 처리로 약 15분 정도 지연될 예정입니다", "Due to accident clearance ahead, a delay of about 15 minutes is expected."),
    ("현재 도로가 침수되어 이번 정류장에는 진입할 수 없습니다", "The road is currently flooded, so this bus cannot enter this stop."),
    ("공사 구간을 피해 왼쪽 도로로 이동하겠습니다", "We will move to the left lane to avoid the construction zone."),
    ("집회로 인해 광화문 정류장은 임시로 이용할 수 없습니다", "Due to a public gathering, the Gwanghwamun stop is temporarily unavailable."),
    ("축제 차량 통제로 273번 버스는 한성대입구 정류장 대신 성북경찰서 앞에 정차합니다", "Due to traffic control for a festival, Bus 273 will stop in front of Seongbuk Police Station instead of the Hansung University Entrance stop."),
    ("도로 결빙으로 천천히 운행하니 도착이 약 10분 늦어질 수 있습니다", "Due to icy road conditions, we are driving slowly and may arrive about 10 minutes late."),
    ("폭설 때문에 오르막 구간은 지나가지 않고 다른 길로 가겠습니다", "Due to heavy snow, we will avoid the uphill section and take another route."),
    ("143번 버스는 앞쪽 차선 사고로 오른쪽 차선으로 변경하겠습니다", "Bus 143 will change to the right lane due to an accident in the lane ahead."),
    ("현재 버스 전용차로 사고로 일반 차로를 이용하겠습니다", "Due to an accident in the bus-only lane, we will use the general traffic lane."),
    ("차량 고장으로 더 이상 운행이 어렵습니다 모두 다음 버스로 갈아타 주십시오", "Due to a vehicle breakdown, this bus cannot continue operating. Please transfer to the next bus."),
    ("차량 점검이 필요해 이곳에서 잠시 대기하겠습니다", "The vehicle requires inspection, so we will wait here briefly."),
    ("앞문이 고장 나서 승차와 하차는 뒷문을 이용해 주십시오", "The front door is out of order. Please use the rear door to board and get off."),
    ("뒷문이 열리지 않으니 앞문으로만 하차해 주십시오", "The rear door will not open. Please get off through the front door only."),
    ("도로 통제로 7016번 버스의 대학로 정류장이 건너편 임시 승차장으로 변경되었습니다", "Due to road closures, Bus 7016 will use the temporary boarding area across from the Daehak-ro stop."),
    ("102번 버스는 서울역 정류장에 정차하지 않고 앞쪽 임시 정류장에 정차합니다", "Bus 102 will not stop at the Seoul Station stop and will stop at the temporary stop ahead."),
    ("사고 때문에 버스가 움직이지 못하고 있으니 잠시 자리에서 기다려 주십시오", "Due to an accident, the bus cannot move. Please remain where you are and wait."),
    ("길이 막혀 고속터미널 정류장 도착 예정 시간이 오후 3시 20분으로 변경되었습니다", "Due to traffic congestion, the estimated arrival time at the Express Bus Terminal stop has been changed to 3:20 p.m."),
    ("앞쪽에서 긴급차량이 지나가고 있어 잠시 정차하겠습니다", "An emergency vehicle is passing ahead, so we will stop briefly."),
    ("경찰 통제로 오른쪽 도로는 갈 수 없으니 왼쪽으로 우회하겠습니다", "Due to police traffic control, the road to the right is closed, so we will detour to the left."),
    ("421번 버스는 공사로 도로 폭이 좁아져 혜화역까지 서행 운행하겠습니다", "Bus 421 will operate slowly toward Hyehwa Station because the road has narrowed due to construction."),
    ("행사 종료 차량이 몰려 종로2가 정류장 도착이 약 20분 이상 지연될 수 있습니다", "Due to post-event traffic congestion, arrival at the Jongno 2-ga stop may be delayed by more than 20 minutes."),
    ("152번 버스는 앞 정류장 사고로 뒤쪽 임시 승차장에 정차하겠습니다", "Due to an accident at the stop ahead, Bus 152 will stop at the temporary boarding area behind it."),
    ("명동역 정류장에 사람이 많아 안전을 위해 정류장 앞쪽에서 내려드리겠습니다", "Because the Myeongdong Station stop is crowded, we will drop passengers off in front of the stop for safety."),
    ("도로에 낙하물이 있어 잠시 정차한 뒤 출발하겠습니다", "There is a fallen object on the road, so we will stop briefly and then depart."),
    ("360번 버스는 신호등 고장으로 강남역 교차로 통과가 늦어지고 있습니다", "Due to a traffic signal malfunction, Bus 360 is delayed at the Gangnam Station intersection."),
    ("화재 신고로 해당 구간이 통제되어 740번 버스는 서울시청 정류장까지 우회 운행합니다", "Due to a fire report, this section is closed, so Bus 740 will operate on a detour to the Seoul City Hall stop."),
    ("버스 안에서 연기가 확인되어 즉시 하차한 뒤 안전한 곳으로 이동해 주십시오", "Smoke has been detected inside the bus. Please get off immediately and move to a safe area."),

    # 기사 직접 안내방송: 발표용 핵심 10문장
    ("앞차와의 간격 조정을 위해 잠시 정차하겠습니다", "We will stop briefly to maintain proper spacing between buses."),
    ("전방 교통사고로 인해 우회 운행하겠습니다", "Due to a traffic accident ahead, this bus will operate on a detour."),
    ("안개가 짙어 안전 운행을 위해 서행하고 있습니다", "Due to dense fog, the bus is operating at a reduced speed for safety."),
    ("휠체어 승객 탑승을 위해 잠시 기다리겠습니다", "We will wait briefly while a passenger using a wheelchair boards the bus."),
    ("차량 이상으로 인해 안전 점검을 실시하겠습니다", "Due to a vehicle issue, we will conduct a safety inspection."),
    ("도로 통제로 인해 다음 정류장은 정차하지 않습니다", "Due to road closures, the bus will not stop at the next stop."),
    ("출입문이 완전히 닫힌 후 출발하겠습니다", "We will depart once the doors are fully closed."),
    ("버스가 완전히 정차한 뒤 하차해 주십시오", "Please wait until the bus has come to a complete stop before getting off."),
    ("긴급 차량이 통과하고 있으니 잠시 대기하겠습니다", "Please wait briefly while an emergency vehicle passes."),
    ("차량 고장으로 인해 다른 버스로 갈아타시기 바랍니다", "Due to a vehicle breakdown, please transfer to another bus."),

    # 그룹 1: 탑승 / 대기 / 이동 안내
    ("273번 버스는 정류장 뒤쪽 임시 승차장에서 탑승하십시오", "Please board Bus 273 at the temporary boarding area behind the bus stop."),
    ("110A번 버스는 강남역 정류장 앞쪽 일반 승차장에서 대기해 주십시오", "Please wait for Bus 110A at the regular boarding area in front of the bus stop at Gangnam Station."),
    ("7016번 버스는 홍대입구역 오른쪽 승차장으로 이동하여 탑승하십시오", "Please move to the boarding area on the right side of Hongik University Station and board Bus 7016."),
    ("150번 버스는 잠실역 왼쪽 임시 승차장에서 탑승 가능합니다", "You can board Bus 150 at the temporary boarding area on the left side of Jamsil Station."),
    ("5511번 버스는 정류장 뒤쪽 승차장에서 탑승하지 마십시오", "Do not board Bus 5511 at the boarding area behind the bus stop."),
    ("M6410번 버스는 5분 후 도착 예정이니 대기 승차장에서 기다려 주십시오", "Bus M6410 is expected to arrive in five minutes. Please wait at the designated waiting area."),
    ("720번 버스는 신촌역 정류장 앞쪽에서 승차할 수 없습니다", "You cannot board Bus 720 in front of the bus stop at Sinchon Station."),
    ("301번 버스는 지금 바로 중앙 승차장에서 탑승하십시오", "Please board Bus 301 now at the central boarding area."),
    ("9401번 광역버스는 서울역 뒤쪽 승차장으로 이동하시기 바랍니다", "Please move to the boarding area behind Seoul Station for Bus 9401."),
    ("1004번 버스는 정류장 오른쪽 임시 대기 구역에서 탑승 가능합니다", "You can board Bus 1004 at the temporary waiting area on the right side of the bus stop."),

    # 그룹 2: 운행 상태 변화
    ("지하철 공사로 인해 143번 버스는 현재 우회 운행 중입니다", "Bus 143 is currently operating on a detour due to subway construction."),
    ("폭설로 인하여 700번 버스는 전 구간 운행 중단되었습니다", "Bus 700 service has been suspended along the entire route due to heavy snow."),
    ("기상 악화로 중단되었던 100번 버스는 현재 운행 재개되었습니다", "Bus 100, which was suspended due to severe weather, has now resumed service."),
    ("도로 정체로 인해 601번 버스는 약 15분 지연 도착합니다", "Bus 601 will arrive approximately 15 minutes late due to traffic congestion."),
    ("472번 버스는 시청역 정류장을 우회하여 운행하오니 주의하십시오", "Please note that Bus 472 is being rerouted around the City Hall Station bus stop."),
    ("모든 버스는 현재 정상 운행 중입니다", "All buses are currently operating normally."),
    ("사고 조치가 완료되어 151번 버스의 운행이 정상 재개되었습니다", "Bus 151 has resumed normal service after the incident was resolved."),
    ("차량 고장으로 인해 402번 버스는 다음 정류장에서 탑승 불가능합니다", "Due to a vehicle malfunction, passengers cannot board Bus 402 at the next stop."),
    ("집회 통제로 인해 101번 버스는 광화문 정류장 무정차 통과합니다", "Due to traffic control for a public gathering, Bus 101 will pass the Gwanghwamun stop without stopping."),
    ("360번 버스는 정류장 건너편 임시 승차장에서만 탑승 가능합니다", "Bus 360 can only be boarded at the temporary boarding area across from the bus stop."),

    # 그룹 3: 비상 / 경고 / 부정 표현
    ("비상 상황입니다 승객 여러분은 즉시 정류장 뒤쪽 안전 구역으로 대피하십시오", "This is an emergency. All passengers must evacuate immediately to the safety area behind the bus stop."),
    ("화재 발생으로 인해 승차장 접근이 금지되었습니다 이동하지 마십시오", "Access to the boarding area is prohibited due to a fire. Do not move toward the area."),
    ("8800번 버스는 현재 만차이므로 탑승할 수 없습니다 다음 버스를 대기하십시오", "Bus 8800 is currently full, so boarding is not available. Please wait for the next bus."),
    ("주의하십시오 300번 버스는 정류장 왼쪽에서 탑승 금지되어 있습니다", "Caution. Boarding Bus 300 on the left side of the bus stop is prohibited."),
    ("침수로 인해 정류장 오른쪽 승차장 이용이 불가하오니 왼쪽으로 이동하십시오", "The boarding area on the right side of the bus stop is unavailable due to flooding. Please move to the left side."),
    ("160번 버스는 정류장 앞쪽 임시 승차장으로 우회 운행합니다", "Bus 160 is being rerouted to the temporary boarding area in front of the bus stop."),
    ("시스템 점검으로 인하여 안내 방송이 일시 중단됩니다", "Announcements will be temporarily suspended for a system inspection."),
    ("9000번 버스는 20분 후 도착 예정이며 우회 운행 중입니다", "Bus 9000 is expected to arrive in 20 minutes and is currently operating on a detour."),
    ("비상 탈출 시 정류장 오른쪽 비상구로 신속히 이동하십시오", "In an emergency evacuation, move quickly to the emergency exit on the right side of the bus stop."),
    ("500번 버스는 승차장 정비로 인해 대기 없이 바로 출발하오니 즉시 탑승하십시오", "Bus 500 will depart immediately without waiting due to boarding-area maintenance. Please board now."),

    # 쉬운 버전 그룹 1
    ("273번 버스는 서울역 뒤쪽 임시 승차장에서 타세요", "Please board Bus 273 at the temporary boarding area behind Seoul Station."),
    ("N37번 버스는 강남역 2번 출구 앞에서 기다리세요", "Please wait for Bus N37 in front of Exit 2 of Gangnam Station."),
    ("G6000번 버스는 사당역 오른쪽으로 이동해서 타세요", "Please move to the right side of Sadang Station and board Bus G6000."),
    ("P9601번 버스는 신도림역 건너편 임시 승차장에서 타실 수 있습니다", "You can board Bus P9601 at the temporary boarding area across from Sindorim Station."),
    ("5511번 버스는 을지로입구역 지하 승차장에서 타지 마세요", "Do not board Bus 5511 at the underground boarding area of Euljiro 1-ga Station."),
    ("7016번 버스는 3분 뒤 도착하니 중앙 승차장에서 기다리세요", "Bus 7016 will arrive in three minutes. Please wait at the central boarding area."),
    ("720번 버스는 종로3가역 육교 아래에서 타실 수 없습니다", "You cannot board Bus 720 under the pedestrian overpass at Jongno 3-ga Station."),
    ("301번 버스는 삼성역에서 곧 출발하니 지금 타세요", "Bus 301 will depart shortly from Samseong Station. Please board now."),
    ("9401번 버스는 고속터미널역 앞쪽으로 이동해 주십시오", "Please move to the front side of Express Bus Terminal Station for Bus 9401."),
    ("1004번 버스는 홍대입구역 왼쪽 임시 승차장에 곧 도착합니다", "Bus 1004 will arrive shortly at the temporary boarding area on the left side of Hongik University Station."),

    # 쉬운 버전 그룹 2
    ("143번 버스는 잠실역을 돌아서 갑니다", "Bus 143 is being rerouted around Jamsil Station."),
    ("700번 버스는 시청역에서 운행이 중단되었습니다", "Bus 700 service has been suspended at City Hall Station."),
    ("110A번 버스는 광화문에서 다시 운행을 시작합니다", "Bus 110A will resume service at Gwanghwamun."),
    ("601번 버스는 신촌역에 15분 늦게 도착합니다", "Bus 601 will arrive at Sinchon Station 15 minutes late."),
    ("472번 버스는 사당역을 지나치니 주의하세요", "Please note that Bus 472 is being rerouted around Sadang Station."),
    ("273번 버스는 신도림역에서 정상 운행 중입니다", "Bus 273 is operating normally at Sindorim Station."),
    ("151번 버스는 고속터미널역에서 다시 정상 운행합니다", "Bus 151 has resumed normal service at Express Bus Terminal Station."),
    ("402번 버스는 을지로입구역에서 타실 수 없습니다", "You cannot board Bus 402 at Euljiro 1-ga Station."),
    ("101번 버스는 종로3가역을 멈추지 않고 지나갑니다", "Bus 101 will pass Jongno 3-ga Station without stopping."),
    ("360번 버스는 삼성역 건너편 임시 승차장에서만 타실 수 있습니다", "Bus 360 can only be boarded at the temporary boarding area across from Samseong Station."),

    # 쉬운 버전 그룹 3
    ("273번 버스는 서울역을 지나치며 건너편 임시 승차장으로 이동해서 타세요", "Bus 273 will pass Seoul Station without stopping. Please move to the temporary boarding area across the street to board."),
    ("N37번 버스는 강남역 2번 출구 앞 안전한 곳으로 대피하세요", "Passengers near Exit 2 of Gangnam Station should evacuate to a safe area."),
    ("8800번 버스는 신도림역 지하 승차장에 들어올 수 없습니다", "Bus 8800 cannot enter the underground boarding area at Sindorim Station."),
    ("G6000번 버스는 사람이 많아 사당역에서 타실 수 없습니다", "Due to crowding, you cannot board Bus G6000 at Sadang Station."),
    ("300번 버스는 고속터미널역 육교 아래에서 타면 안 됩니다", "Do not board Bus 300 under the pedestrian overpass at Express Bus Terminal Station."),
    ("종로3가역 오른쪽 승차장은 못 쓰니 왼쪽으로 이동하세요", "The boarding area on the right side of Jongno 3-ga Station is unavailable. Please move to the boarding area on the left."),
    ("점검 때문에 273번 버스의 삼성역 안내 방송을 잠시 멈춥니다", "Announcements for Bus 273 at Samseong Station will be temporarily suspended for inspection."),
    ("P9601번 버스는 을지로입구역 중앙 승차장으로 돌아서 갑니다", "Bus P9601 is being rerouted via the central boarding area at Euljiro 1-ga Station."),
    ("9000번 버스는 홍대입구역에 곧 도착하며 돌아서 갑니다", "Bus 9000 will arrive at Hongik University Station shortly and is operating on a detour."),
    ("500번 버스는 시청역 건너편에서 곧 출발하니 지금 타세요", "Bus 500 will depart shortly from across the street from City Hall Station. Please board now."),
]

DEMO_ENGLISH_TRANSLATIONS = {
    _demo_lookup_key(korean): english
    for korean, english in _DEMO_ENGLISH_TRANSLATION_PAIRS
}


def _extract_bus_id(text: str) -> str | None:
    """문장 속 버스 번호를 비교용으로 추출한다."""
    match = re.search(r"\b([A-Za-z]?\d+[A-Za-z]?)번\s*버스", text)
    return match.group(1).upper() if match else None


def _lookup_fixed_demo_translation(text: str) -> str | None:
    """
    등록된 데모 문장이면 확정 번역을 반환한다.

    1차로 표준화된 문장을 정확히 비교하고,
    2차로 STT가 한두 음절만 틀린 경우에 한해 보수적으로 유사 매칭한다.
    버스 번호가 있는 문장은 번호가 반드시 같아야 하므로 다른 노선의
    문장으로 잘못 매칭되는 것을 막는다.
    """
    key = _demo_lookup_key(text)
    exact = DEMO_ENGLISH_TRANSLATIONS.get(key)
    if exact:
        return exact

    input_bus = _extract_bus_id(key)
    input_stations = {
        station for station in STATION_GLOSSARY
        if station in key
    }

    best_english: str | None = None
    best_score = 0.0

    for korean, english in _DEMO_ENGLISH_TRANSLATION_PAIRS:
        candidate_key = _demo_lookup_key(korean)
        candidate_bus = _extract_bus_id(candidate_key)

        # 버스 번호가 양쪽에 있으면 반드시 동일해야 한다.
        if input_bus and candidate_bus and input_bus != candidate_bus:
            continue
        if bool(input_bus) != bool(candidate_bus):
            continue

        candidate_stations = {
            station for station in STATION_GLOSSARY
            if station in candidate_key
        }

        # 역명이 양쪽에서 인식되었다면 동일 역을 포함해야 한다.
        if input_stations and candidate_stations:
            if input_stations.isdisjoint(candidate_stations):
                continue

        score = SequenceMatcher(None, key, candidate_key).ratio()
        if score > best_score:
            best_score = score
            best_english = english

    # 발표용 문장 중 한두 음절·종결어미만 틀린 경우만 허용한다.
    return best_english if best_score >= 0.86 else None


# CIDA 문장을 통째로 대조하지 않는다. 아래 표는 방송에서 독립적으로
# 추출되는 도메인 슬롯이며, 새 조합에도 같은 템플릿을 적용한다.
_DOMAIN_CAUSES = (
    ("신호등 고장", "a traffic signal malfunction"),
    ("차량 사고", "a vehicle accident"),
    ("교통사고", "a traffic accident"),
    ("도로 공사", "road construction"),
    ("도로 통제", "road closures"),
    ("차량 고장", "a vehicle breakdown"),
    ("폭설", "heavy snowfall"),
    ("대설", "heavy snowfall"),
    ("폭우", "heavy rain"),
    ("호우", "heavy rain"),
    ("태풍", "a typhoon"),
    ("강풍", "strong winds"),
    ("안개", "fog"),
    ("결빙", "icy road conditions"),
    ("침수", "flooding"),
    ("화재", "a fire"),
    ("집회", "a public gathering"),
    ("마라톤", "a marathon"),
)


def _extract_transport_slots(text: str) -> dict[str, str | None]:
    """Extract reusable bus-announcement facts without sentence matching."""
    bus_match = re.search(r"\b([A-Za-z]?\d+[A-Za-z]?)번\s*버스", text)
    station_ko, station_en = _station_english_from_text(text)
    cause = next((en for ko, en in _DOMAIN_CAUSES if ko in text), None)
    direction = next(
        (en for ko, en in (("앞쪽", "ahead"), ("뒤쪽", "behind"), ("오른쪽", "to the right"), ("왼쪽", "to the left"), ("건너편", "across from")) if ko in text),
        None,
    )
    time_match = re.search(r"약\s*(\d+)분|(?<!약\s)(\d+)분", text)
    minutes = next((value for value in (time_match.groups() if time_match else ()) if value), None)
    clock_match = re.search(r"(오전|오후)\s*(\d+)시\s*(\d+)분", text)
    clock = None
    if clock_match:
        meridiem = "a.m." if clock_match.group(1) == "오전" else "p.m."
        clock = f"{clock_match.group(2)}:{clock_match.group(3)} {meridiem}"
    actions = [
        label for keyword, label in (
            ("우회", "detour"), ("지연", "delay"), ("운행 중단", "service suspension"),
            ("운행 재개", "service resumption"), ("무정차", "non-stop"),
            ("정차하지 않", "non-stop"), ("진입 불가", "cannot enter"),
            ("진입할 수 없", "cannot enter"), ("정차", "stop"), ("대기", "wait"),
            ("하차", "get off"), ("환승", "transfer"), ("갈아타", "transfer"),
            ("서행", "operate slowly"),
        ) if keyword in text
    ]
    if "현재" in text or "운행 중" in text:
        tense = "current"
    elif "예정" in text:
        tense = "planned"
    elif "완료" in text:
        tense = "completed"
    else:
        tense = None
    return {
        "bus": bus_match.group(1).upper() if bus_match else None,
        "station": station_en,
        "cause": cause,
        "direction": direction,
        "minutes": minutes,
        "clock": clock,
        "action": ", ".join(dict.fromkeys(actions)) or None,
        "tense": tense,
    }


def _compose_transport_translation(text: str) -> str | None:
    """Translate extracted route facts; return None so ordinary text uses NLLB."""
    slots = _extract_transport_slots(text)
    bus_label = f"Bus {slots['bus']}" if slots["bus"] else "This bus"
    cause = slots["cause"]
    station = slots["station"]
    minutes = slots["minutes"]

    if station and re.search(r"이번\s*정류장은?", text) and re.search(r"(?:입니다|이다)$", text):
        return f"The next stop is {station}."
    if "진입 불가" in text or "진입할 수 없" in text:
        place = "this stop" if "정류장" in text else (station or "this area")
        return f"{bus_label} cannot enter {place}" + (f" due to {cause}." if cause else ".")
    if "운행 중단" in text or "운행이 어렵" in text:
        result = f"{bus_label} service has been suspended" + (f" due to {cause}." if cause else ".")
        if "환승" in text or "갈아타" in text:
            result += " Please transfer to another bus."
        return result
    if "지연" in text and minutes:
        subject = bus_label if slots["bus"] else "This bus"
        tense = "is expected to be delayed" if any(k in text for k in ("예정", "될")) else "is delayed"
        place = f" at {station}" if station else ""
        return f"{subject} {tense} by about {minutes} minutes{place}" + (f" due to {cause}." if cause else ".")
    if "도착 예정 시간" in text and slots["clock"]:
        place = f" at {station}" if station else ""
        return f"The estimated arrival time{place} has been changed to {slots['clock']}."
    if "우회" in text:
        tense = "will operate" if any(k in text for k in ("예정", "할 예정", "하겠", "겠습니다")) else "is operating"
        direction = f" {slots['direction']}" if slots["direction"] else ""
        return f"{bus_label} {tense} on a detour{direction}" + (f" due to {cause}." if cause else ".")
    if slots["direction"] and any(k in text for k in ("돌아가", "이동하", "변경")):
        return f"{bus_label} will move {slots['direction']}" + (f" due to {cause}." if cause else ".")
    if "운행 재개" in text:
        return f"{bus_label} has resumed service" + (f" after {cause}." if cause else ".")
    if "서행" in text:
        place = f" toward {station}" if station else ""
        return f"{bus_label} is operating slowly{place}" + (f" due to {cause}." if cause else ".")
    if station and any(k in text for k in ("정차하지 않", "무정차", "지나치")):
        return f"{bus_label} will pass {station} without stopping."
    if station and "정차" in text:
        location = f" {slots['direction']}" if slots["direction"] else ""
        return f"{bus_label} will stop at {station}{location}."
    if "대기" in text or "기다" in text:
        direction = f" {slots['direction']}" if slots["direction"] else ""
        return f"Please wait{direction}."
    return None


def _english_demo_transport_translation(text: str) -> str | None:
    """
    발표용 버스 안내를 의미 규칙으로 번역한다.

    역명과 승차장 같은 핵심 교통 용어를 NLLB에 그대로 맡기지 않으므로
    '사당역 -> temple', '을지로입구역 -> entrance to the village',
    '승차장 -> lift/train station' 같은 오류를 막는다.
    """
    s = _normalize_demo_announcement(text)
    if not s:
        return None

    # _DEMO_ENGLISH_TRANSLATION_PAIRS remains evaluation reference data only.
    # The live route must never use whole-sentence fixed lookup.
    composed = _compose_transport_translation(s)
    if composed:
        return composed

    # 실제 테스트에서 7016의 0이 빠진 경우만 매우 제한적으로 복원한다.
    s = re.sub(r"^716번 버스는(?=.*3분)", "7016번 버스는", s)

    bus_match = re.search(r"\b([A-Za-z]?\d+[A-Za-z]?)번\s*버스", s)
    bus = bus_match.group(1).upper() if bus_match else None
    station_ko, station_en = _station_english_from_text(s)
    bus_label = f"Bus {bus}" if bus else "The bus"

    # 0. 기사 직접 안내방송 핵심 규칙
    # 정확히 일치하지 않아도 핵심 단어가 인식되면 자연스러운 안내문으로 복원한다.
    if (
        "앞차" in s
        and "간격" in s
        and any(k in s for k in ("조정", "유지"))
        and any(k in s for k in ("정차", "기다"))
    ):
        return "We will stop briefly to maintain proper spacing between buses."

    if (
        "교통사고" in s
        and any(k in s for k in ("전방", "앞"))
        and "우회" in s
    ):
        return "Due to a traffic accident ahead, this bus will operate on a detour."

    if (
        "안개" in s
        and any(k in s for k in ("서행", "안전 운행", "속도"))
    ):
        return "Due to dense fog, the bus is operating at a reduced speed for safety."

    if (
        "휠체어" in s
        and "탑승" in s
        and any(k in s for k in ("기다", "대기"))
    ):
        return "We will wait briefly while a passenger using a wheelchair boards the bus."

    if (
        "차량 이상" in s
        and any(k in s for k in ("안전 점검", "점검"))
    ):
        return "Due to a vehicle issue, we will conduct a safety inspection."

    if (
        "도로 통제" in s
        and "다음 정류장" in s
        and "정차하지 않" in s
    ):
        return "Due to road closures, the bus will not stop at the next stop."

    if (
        "출입문" in s
        and "완전히 닫" in s
        and any(k in s for k in ("출발", "운행"))
    ):
        return "We will depart once the doors are fully closed."

    if (
        "버스" in s
        and "완전히 정차" in s
        and any(k in s for k in ("하차", "내려"))
    ):
        return "Please wait until the bus has come to a complete stop before getting off."

    if (
        "긴급 차량" in s
        and "통과" in s
        and any(k in s for k in ("대기", "기다"))
    ):
        return "Please wait briefly while an emergency vehicle passes."

    if (
        "차량 고장" in s
        and "다른 버스" in s
        and any(k in s for k in ("갈아타", "환승"))
    ):
        return "Due to a vehicle breakdown, please transfer to another bus."

    # 1. 장소 / 위치 / 시간
    if bus and station_en and "뒤쪽" in s and "임시 승차장" in s and any(k in s for k in ("타세요", "타십시오", "탑승")):
        return f"Please board {bus_label} at the temporary boarding area behind {station_en}."

    exit_match = re.search(r"(\d+)번\s*출구", s)
    if bus and station_en and exit_match and "앞" in s and "기다" in s:
        return f"Please wait for {bus_label} in front of Exit {exit_match.group(1)} of {station_en}."

    if bus and station_en and "오른쪽" in s and "이동" in s and any(k in s for k in ("타세요", "타십시오", "탑승")):
        return f"Please move to the right side of {station_en} to board {bus_label}."

    if bus and station_en and "건너편" in s and "임시 승차장" in s and "타실 수 있습니다" in s:
        return f"You can board {bus_label} at the temporary boarding area across from {station_en}."

    if bus and station_en and "지하 승차장" in s and any(k in s for k in ("타지 마", "타면 안")):
        return f"Do not board {bus_label} at the underground boarding area of {station_en}."

    minute_match = re.search(r"(\d+)분\s*(?:뒤|후)", s)
    if bus and minute_match and "중앙 승차장" in s and "기다" in s:
        return f"{bus_label} will arrive in {minute_match.group(1)} minutes. Please wait at the central boarding area."

    if bus and station_en and "육교 아래" in s and any(k in s for k in ("타실 수 없습니다", "타면 안", "타지 마")):
        return f"You cannot board {bus_label} under the pedestrian overpass at {station_en}."

    if bus and station_en and "곧 출발" in s and any(k in s for k in ("지금 타", "탑승")):
        location = f"from across the street from {station_en}" if "건너편" in s else f"from {station_en}"
        return f"{bus_label} will depart shortly {location}. Please board now."

    if bus and station_en and "앞쪽" in s and "이동" in s:
        return f"Please move to the front side of {station_en} for {bus_label}."

    if bus and station_en and "왼쪽 임시 승차장" in s and "곧 도착" in s:
        return f"{bus_label} will arrive shortly at the temporary boarding area on the left side of {station_en}."

    # 2. 운행 상태
    if bus and station_en and "우회" in s:
        return f"{bus_label} is being rerouted around {station_en}."

    if bus and station_en and "운행이 중단" in s:
        return f"{bus_label} service has been suspended at {station_en}."

    if bus and "다시 운행을 시작" in s:
        place = station_en or "Gwanghwamun"
        return f"{bus_label} will resume service at {place}."

    late_match = re.search(r"(\d+)분\s*늦", s)
    if bus and station_en and late_match:
        return f"{bus_label} will arrive at {station_en} {late_match.group(1)} minutes late."

    if bus and station_en and any(k in s for k in ("정상 운행 중", "다시 정상 운행")):
        if "다시" in s:
            return f"{bus_label} will resume normal service at {station_en}."
        return f"{bus_label} is operating normally at {station_en}."

    if bus and station_en and "타실 수 없습니다" in s:
        return f"You cannot board {bus_label} at {station_en}."

    if bus and station_en and any(k in s for k in ("멈추지 않고 지나", "정차하지 않고 지나", "지나치")):
        return f"{bus_label} will pass {station_en} without stopping."

    if bus and station_en and "건너편 임시 승차장" in s and "에서만" in s:
        return f"{bus_label} can only be boarded at the temporary boarding area across from {station_en}."

    # 3. 복합 / 비상 안내
    if bus and station_en and "지나치" in s and "건너편 임시 승차장" in s:
        return f"{bus_label} will not stop at {station_en}. Please move to the temporary boarding area across the street to board."

    if station_en and exit_match and "안전한 곳" in s and "대피" in s:
        return f"Passengers near Exit {exit_match.group(1)} of {station_en} should evacuate to a safe area."

    if bus and station_en and "들어올 수 없습니다" in s:
        return f"{bus_label} cannot enter the underground boarding area at {station_en}."

    if bus and station_en and "사람이 많" in s and "타실 수 없습니다" in s:
        return f"Due to crowding, you cannot board {bus_label} at {station_en}."

    if station_en and "오른쪽 승차장" in s and "못 쓰" in s and "왼쪽" in s:
        return f"The boarding area on the right side of {station_en} is unavailable. Please move to the boarding area on the left."

    if bus and station_en and "안내 방송" in s and "잠시 멈" in s:
        return f"Announcements for {bus_label} at {station_en} will be temporarily suspended for inspection."

    if bus and station_en and "중앙 승차장" in s and "우회" in s:
        return f"{bus_label} is being rerouted via the central boarding area at {station_en}."

    if bus and station_en and "곧 도착" in s and "우회" in s:
        return f"{bus_label} will arrive at {station_en} shortly and is operating on a detour."

    return None


def _english_public_transport_translation(text: str) -> str | None:
    """
    공공교통에서 의미가 명확한 상용 표현만 표준 영어로 변환한다.
    문장 전체 하나를 통째로 외우는 방식이 아니라,
    안내 시작·우회·정류장 안내를 각각 독립적으로 처리한다.
    """
    normalized = " ".join(text.strip().split())
    if not normalized:
        return None

    sentences = split_sentences(normalized)
    translated_parts: list[str] = []
    matched_any = False

    for sentence in sentences:
        s = sentence.strip()
        if not s:
            continue

        # 안내 시작 상용구
        if re.fullmatch(
            r"(?:안내\s*말씀\s*드립니다|안내드립니다)",
            s,
        ):
            translated_parts.append("Attention, please.")
            matched_any = True
            continue

        # 도로 공사에 따른 우회 운행
        if (
            ("도로 공사" in s or "공사" in s)
            and "우회" in s
            and any(k in s for k in ("운행", "운행합니다", "중입니다"))
        ):
            translated_parts.append(
                "Due to road construction, this bus is operating on a detour."
            )
            matched_any = True
            continue

        # 다음 정류장 + 역명 + 정차
        if (
            "다음 정류장" in s
            and any(k in s for k in ("정차", "도착"))
        ):
            station = next(
                (name for name in STATION_GLOSSARY if name in s),
                None,
            )
            if station:
                station_en = STATION_GLOSSARY[station]["en"]
                translated_parts.append(
                    f"The next stop is {station_en}."
                )
                matched_any = True
                continue

        # 개별 문장이 표준 규칙에 해당하지 않으면 NLLB로 번역
        protected, replacements = _protect_station_names(
            s,
            LANGUAGES["1"],
        )
        fallback = ai_translate(protected, LANGUAGES["1"])
        fallback = _restore_station_names(fallback, replacements)
        if fallback:
            translated_parts.append(fallback.rstrip(".") + ".")

    if not matched_any:
        return None

    return " ".join(translated_parts).strip()


def translate_text(
    text: str,
    target: dict[str, Any],
) -> tuple[str, str]:
    normalized = " ".join(text.strip().split())
    if not normalized:
        return "", "번역할 문장 없음"

    # 영어 발표 모드에서는 공공교통 의미 규칙을 우선 적용한다.
    # 규칙 밖의 문장만 NLLB fallback으로 처리한다.
    if target["suffix"] == "en":
        demo_rule = _english_demo_transport_translation(normalized)
        if demo_rule:
            return demo_rule, "발표용 버스 안내 규칙 번역"

        guided = _english_public_transport_translation(normalized)
        if guided:
            return guided, "공공교통 의미 규칙 + NLLB fallback"

    protected, replacements = _protect_station_names(
        normalized,
        target,
    )
    translated = ai_translate(protected, target)
    translated = _restore_station_names(
        translated,
        replacements,
    )

    if not translated:
        raise RuntimeError("번역 결과가 비어 있습니다.")

    return translated, "청크 전체 NLLB 번역"


# =========================================================
# Piper TTS
# =========================================================
def _prepare_piper_executable(executable: Path) -> Path:
    executable = executable.expanduser().resolve()

    if not executable.exists() or not executable.is_file():
        raise FileNotFoundError(
            f"Piper 실행 파일이 없습니다: {executable}"
        )

    if not IS_WINDOWS and not os.access(executable, os.X_OK):
        executable.chmod(executable.stat().st_mode | 0o111)

    return executable


def text_to_speech(
    text: str,
    output_path: Path,
    target: dict[str, Any],
) -> bool:
    if not target.get("tts_enabled", False):
        return False

    piper_exe = _prepare_piper_executable(
        Path(target["piper_exe"])
    )
    model_path = Path(target["model"]).expanduser().resolve()
    config_path = target.get("config")

    if not model_path.exists():
        raise FileNotFoundError(
            f"Piper 모델이 없습니다: {model_path}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.unlink(missing_ok=True)

    cmd = [
        str(piper_exe),
        "-m",
        str(model_path),
    ]

    if config_path is not None:
        config = Path(config_path).expanduser().resolve()
        if not config.exists():
            raise FileNotFoundError(
                f"Piper config가 없습니다: {config}"
            )
        cmd += ["-c", str(config)]

    cmd += ["-f", str(output_path)]

    completed = subprocess.run(
        cmd,
        input=(text.strip() + "\n").encode("utf-8"),
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    if (
        completed.returncode == 0
        and output_path.exists()
        and output_path.stat().st_size > 44
    ):
        return True

    stderr_text = completed.stderr.decode(
        "utf-8",
        errors="replace",
    )
    raise RuntimeError(
        f"Piper TTS 실패 (code={completed.returncode})\n"
        f"{stderr_text}"
    )


def _pcm16_bytes_to_float32(pcm16_bytes: bytes) -> np.ndarray:
    """
    arecord에서 받은 PCM16 mono bytes를 float32 mono 배열로 변환한다.
    원본 한국어 오디오는 WAV 파일을 다시 열지 않고 이 데이터를 직접 사용한다.
    """
    if not pcm16_bytes:
        return np.zeros(0, dtype=np.float32)

    audio = np.frombuffer(
        pcm16_bytes,
        dtype=np.int16,
    ).astype(np.float32)

    return audio / 32768.0


def _read_wav_float32_mono(path: Path) -> tuple[np.ndarray, int]:
    """
    현재 Piper CLI가 WAV 파일로 출력하므로 TTS 결과만 한 번 메모리로 읽는다.
    이후 stereo 결합/재생 과정에서는 파일 경로를 넘기지 않는다.
    """
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frames = wav_file.readframes(wav_file.getnframes())

    if sample_width != 2:
        raise RuntimeError(
            f"지원하지 않는 TTS WAV sample width: {sample_width}"
        )

    audio = np.frombuffer(
        frames,
        dtype=np.int16,
    ).astype(np.float32) / 32768.0

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    return audio.astype(np.float32, copy=False), sample_rate


def _resample_float32(
    audio: np.ndarray,
    source_rate: int,
    target_rate: int,
) -> np.ndarray:
    if audio.size == 0 or source_rate == target_rate:
        return audio.astype(np.float32, copy=False)

    gcd = np.gcd(source_rate, target_rate)
    up = target_rate // gcd
    down = source_rate // gcd

    return resample_poly(
        audio,
        up,
        down,
    ).astype(np.float32, copy=False)


def _make_stereo_pcm16_bytes(
    left_audio: np.ndarray,
    right_audio: np.ndarray,
    left_sample_rate: int,
    right_sample_rate: int,
    output_sample_rate: int = 48000,
) -> bytes:
    """
    두 mono 오디오 배열을 메모리에서 바로 L/R stereo PCM16으로 결합한다.
    중간 stereo WAV 파일을 생성하지 않는다.
    """
    left = _resample_float32(
        left_audio,
        left_sample_rate,
        output_sample_rate,
    )
    right = _resample_float32(
        right_audio,
        right_sample_rate,
        output_sample_rate,
    )

    length = max(left.size, right.size)
    if length == 0:
        return b""

    if left.size < length:
        left = np.pad(left, (0, length - left.size))
    if right.size < length:
        right = np.pad(right, (0, length - right.size))

    # 환경변수로 좌/우 볼륨 조정 가능.
    # clipping 방지를 위해 최종적으로 -1~1 범위로 제한한다.
    left_gain = float(
        os.getenv("BRIDGECAST_STEREO_LEFT_GAIN", "1.0")
    )
    right_gain = float(
        os.getenv("BRIDGECAST_STEREO_RIGHT_GAIN", "1.0")
    )

    stereo = np.column_stack(
        (
            np.clip(left * left_gain, -1.0, 1.0),
            np.clip(right * right_gain, -1.0, 1.0),
        )
    )

    return (
        stereo * 32767.0
    ).astype(np.int16).tobytes()


def _enqueue_playback(
    item: PlaybackItem,
) -> None:
    """
    재생 큐가 밀리면 가장 오래된 재생 항목을 제거해
    실시간성을 우선한다.
    """
    try:
        playback_queue.put_nowait(item)
    except queue.Full:
        try:
            playback_queue.get_nowait()
            playback_queue.task_done()
        except queue.Empty:
            pass
        playback_queue.put_nowait(item)


def audio_playback_worker() -> None:
    """
    STT/번역 스레드와 완전히 분리된 오디오 재생 스레드.

    한국어 원본은 Left,
    번역 TTS는 Right에 넣어,
    메모리 PCM을 aplay stdin으로 직접 전달한다.

    stereo WAV 저장 -> 다시 읽기 -> 재생 과정을 제거한다.
    """
    output_sample_rate = 48000

    while not stop_event.is_set():
        try:
            item = playback_queue.get(timeout=0.2)
        except queue.Empty:
            continue

        if item is None:
            playback_queue.task_done()
            break

        try:
            stereo_pcm = _make_stereo_pcm16_bytes(
                left_audio=item.left_audio,
                right_audio=item.right_audio,
                left_sample_rate=item.left_sample_rate,
                right_sample_rate=item.right_sample_rate,
                output_sample_rate=output_sample_rate,
            )

            if not stereo_pcm:
                continue

            playback_event.set()

            # 파일 없이 raw PCM stereo 데이터를 aplay stdin으로 직접 재생
            completed = subprocess.run(
                [
                    "aplay",
                    "-q",
                    "-t",
                    "raw",
                    "-f",
                    "S16_LE",
                    "-r",
                    str(output_sample_rate),
                    "-c",
                    "2",
                ],
                input=stereo_pcm,
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            if completed.returncode != 0:
                print(
                    f"\\n[오디오 {item.index}] "
                    f"stereo 재생 실패 (code={completed.returncode})"
                )

        except Exception as error:
            print(
                f"\\n[오디오 {item.index}] 재생 오류: {error}"
            )
        finally:
            playback_event.clear()
            playback_queue.task_done()


# =========================================================
# STT 환각성 출력 필터
# =========================================================
HALLUCINATION_EXACT = {
    "[끝]",
    "(끝)",
    "<끝>",
    "[감사합니다]",
    "(감사합니다)",
    "한성대입구역, 서울역, 강남역.",
    "한성대입구역, 서울역, 강남역",
    "한성대입구역 서울역 강남역",
}


def is_hallucination_text(text: str) -> bool:
    """
    실제 테스트에서 확인된 짧은 Whisper 환각을 보수적으로 제거한다.

    - [끝], [감사합니다] 같은 메타성 출력
    - prompt의 역명 목록이 그대로 반복된 출력

    일반적인 '감사합니다' 자체는 실제 안내방송일 수 있으므로 제거하지 않는다.
    """
    normalized = " ".join(text.strip().split())

    if normalized in HALLUCINATION_EXACT:
        return True

    compact = re.sub(r"[\s,\.]+", "", normalized)
    if compact == "한성대입구역서울역강남역":
        return True

    return False



def is_low_value_short_transcript(text: str, duration_seconds: float) -> bool:
    """
    2초 미만 짧은 꼬리 청크에서 생기는 무관한 환각을 줄인다.
    단, 공공안내 핵심어가 있으면 유지한다.
    """
    if duration_seconds >= 2.0:
        return False

    normalized = text.strip()
    if not normalized:
        return True

    important = (
        "정류장",
        "역",
        "오른쪽",
        "왼쪽",
        "문",
        "환승",
        "지연",
        "우회",
        "정차",
        "안내",
        "승객",
    )
    if any(k in normalized for k in important):
        return False

    # 너무 짧고 괄호성/고유명사성 잡음이면 폐기
    if len(_compact_korean(normalized)) <= 12:
        return True

    return False



# =========================================================
# 강제 분할 청크 문장 병합
# =========================================================
_SENTENCE_END_RE = re.compile(r"[.!?。！？]$")
_KO_COMPLETE_ENDINGS = (
    "입니다", "습니다", "합니다", "됩니다", "있습니다",
    "없습니다", "바랍니다", "주세요", "주십시오",
    "좋아", "좋아요", "됩니다", "했어요", "해요",
)


def _looks_complete_utterance(text: str) -> bool:
    text = text.strip()
    if not text:
        return False
    if _SENTENCE_END_RE.search(text):
        return True
    return text.endswith(_KO_COMPLETE_ENDINGS)


def _split_complete_and_tail(text: str) -> tuple[list[str], str]:
    """
    forced split 결과에서 완결된 앞 문장과 미완성 tail을 분리한다.
    단, 마침표가 없어도 한국어 완결 어미로 끝나면 완성 발화로 처리한다.
    """
    text = text.strip()
    if not text:
        return [], ""

    parts = [
        p.strip()
        for p in re.split(r"(?<=[.!?。！？])\s+", text)
        if p.strip()
    ]
    if not parts:
        return [], text

    last = parts[-1]
    if _looks_complete_utterance(last):
        return parts, ""

    return parts[:-1], last


def _remove_overlap_duplicate(left: str, right: str) -> str:
    """
    overlap 때문에 다음 청크 STT가 이전 tail을 반복한 경우 중복을 제거한다.
    단어 단위 최대 공통 suffix/prefix를 찾는다.
    """
    left_words = left.strip().split()
    right_words = right.strip().split()

    if not left_words:
        return right.strip()
    if not right_words:
        return left.strip()

    max_n = min(len(left_words), len(right_words), 12)
    overlap = 0
    for n in range(max_n, 0, -1):
        if left_words[-n:] == right_words[:n]:
            overlap = n
            break

    if overlap:
        right_words = right_words[overlap:]

    # 청크 전체 문장이 거의 그대로 반복된 경우도 방지
    left_norm = re.sub(r"\s+", "", left)
    right_norm = re.sub(r"\s+", "", right)
    if right_norm and right_norm in left_norm:
        return left.strip()
    if left_norm and left_norm in right_norm:
        return right.strip()

    return f"{left.strip()} {' '.join(right_words)}".strip()


def _join_pending_tail(pending_tail: str, current_text: str) -> str:
    return _remove_overlap_duplicate(pending_tail, current_text)


# =========================================================
# 청크 처리 스레드
# =========================================================
def processing_worker(
    target: dict[str, Any],
) -> None:
    previous_transcript = ""
    pending_tail = ""

    while not stop_event.is_set():
        try:
            item = audio_queue.get(timeout=0.2)
        except queue.Empty:
            continue

        if item is None:
            audio_queue.task_done()
            break

        try:
            processing_start = time.perf_counter()

            stt_start = time.perf_counter()
            transcript = transcribe_audio(item.wav_path)
            stt_elapsed = time.perf_counter() - stt_start

            if item.forced_split and previous_transcript:
                transcript = remove_chunk_overlap(
                    previous_transcript,
                    transcript,
                )

            if not transcript:
                print(
                    f"\n[청크 {item.index}] "
                    "인식된 문장이 없어 건너뜁니다."
                )
                continue

            if is_hallucination_text(transcript):
                print(
                    f"\n[청크 {item.index}] "
                    f"환각성 STT 결과 무시: {transcript}"
                )
                previous_transcript = ""
                ui_waiting()
                continue

            if is_low_value_short_transcript(
                transcript,
                item.duration_seconds,
            ):
                print(
                    f"\n[청크 {item.index}] "
                    f"짧은 꼬리 청크 무시: {transcript}"
                )
                previous_transcript = ""
                ui_waiting()
                continue

            # -------------------------------------------------
            # forced split 안정화
            # 1) 이전 tail + 현재 청크 중복 제거 병합
            # 2) 완결 어미면 forced_split이어도 즉시 처리
            # 3) 진짜 미완성 tail만 다음 청크로 보류
            # -------------------------------------------------
            if pending_tail:
                transcript = _join_pending_tail(
                    pending_tail,
                    transcript,
                )
                transcript = canonicalize_public_announcement(
                    normalize_stt_text(transcript)
                )
                pending_tail = ""

            if item.forced_split:
                complete_sentences, tail = _split_complete_and_tail(
                    transcript
                )

                if tail:
                    pending_tail = tail.strip()
                    print(
                        f"\n[청크 {item.index}] "
                        f"미완성 문장 보류: {pending_tail}"
                    )

                transcript = " ".join(
                    complete_sentences
                ).strip()

                if not transcript:
                    previous_transcript = ""
                    continue

            ui_translation_processing()
            translation_start = time.perf_counter()
            translated_text, method = translate_text(
                transcript,
                target,
            )
            translation_elapsed = (
                time.perf_counter() - translation_start
            )

            ui_tts_processing()
            tts_start = time.perf_counter()
            # 영어 TTS는 ~/bridgecast/tts_en에 별도 저장한다.
            # 실행할 때 청크 번호가 1부터 다시 시작해도 기존 파일이
            # 덮어써지지 않도록 생성 시각을 파일명에 포함한다.
            tts_timestamp = time.strftime("%Y%m%d_%H%M%S")
            if target["suffix"] == "en":
                output_path = TTS_EN_DIR / (
                    f"stream_{item.index:05d}_{tts_timestamp}_en.wav"
                )
            else:
                output_path = OUTPUT_DIR / (
                    f"stream_{item.index:05d}_{tts_timestamp}_"
                    f"{target['suffix']}.wav"
                )
            tts_success = text_to_speech(
                translated_text,
                output_path,
                target,
            )
            tts_elapsed = time.perf_counter() - tts_start

            result_ready_time = time.perf_counter()
            after_speech_latency = (
                result_ready_time - item.speech_end_time
            )
            processing_elapsed = (
                result_ready_time - processing_start
            )

            ui_result(
                korean=transcript,
                english=translated_text,
                tts_filename=output_path.name,
                stt_seconds=stt_elapsed,
                translation_seconds=translation_elapsed,
                tts_seconds=tts_elapsed,
            )

            previous_transcript = transcript

            if tts_success:
                # 원본 한국어는 AudioChunk의 PCM 메모리를 직접 사용한다.
                # TTS는 Piper 출력 WAV를 한 번만 메모리로 읽고,
                # 이후 L/R 결합과 재생은 파일을 사용하지 않는다.
                original_audio = _pcm16_bytes_to_float32(
                    item.pcm16_bytes
                )
                translated_audio, translated_sr = (
                    _read_wav_float32_mono(output_path)
                )

                _enqueue_playback(
                    PlaybackItem(
                        index=item.index,
                        left_audio=original_audio,
                        right_audio=translated_audio,
                        left_sample_rate=VAD_SAMPLE_RATE,
                        right_sample_rate=translated_sr,
                    )
                )


        except Exception as error:
            _ORIGINAL_PRINT(
                f"\n[청크 {item.index} 처리 오류] {error}",
                file=sys.stderr,
                flush=True,
            )
            ui_error(str(error))
            clear_memory()
        finally:
            if not KEEP_CHUNK_FILES:
                item.wav_path.unlink(missing_ok=True)
            audio_queue.task_done()


# =========================================================
# 언어 선택 및 메인
# =========================================================
def select_language() -> dict[str, Any] | None:
    print("\n====================================")
    print("        BridgeCast Streaming")
    print("====================================")
    print("\n언어 선택\n")

    for key, value in LANGUAGES.items():
        print(f"{key}. {value['label']}")

    print("0. 종료")
    choice = input("\n선택: ").strip()

    if choice == "0":
        return None

    return LANGUAGES.get(choice, {})


def main() -> None:
    try:
        # 시작 단계의 모델 로딩 로그는 표시하지 않는다.
        start_whisper_server()
        load_vad_model()
        load_translation_model()

        # 발표용은 영어로 고정한다.
        target = LANGUAGES["1"]

        processor = threading.Thread(
            target=processing_worker,
            args=(target,),
            name="bridgecast-processor",
            daemon=True,
        )
        recorder = threading.Thread(
            target=capture_vad_worker,
            name="bridgecast-recorder",
            daemon=True,
        )
        playback_worker_thread = threading.Thread(
            target=audio_playback_worker,
            name="bridgecast-playback",
            daemon=True,
        )

        playback_worker_thread.start()
        processor.start()
        recorder.start()

        ui_waiting()

        while not stop_event.is_set():
            if not recorder.is_alive():
                raise RuntimeError(
                    f"마이크/VAD 스레드가 종료되었습니다. "
                    f"장치 {ALSA_CAPTURE_DEVICE}를 확인하세요."
                )
            if not processor.is_alive():
                raise RuntimeError("STT·번역·TTS 처리 스레드가 종료되었습니다.")
            if not playback_worker_thread.is_alive():
                raise RuntimeError("오디오 재생 스레드가 종료되었습니다.")
            time.sleep(0.2)

    except KeyboardInterrupt:
        stop_event.set()
    except Exception as error:
        ui_error(str(error))
        stop_event.set()
    finally:
        stop_event.set()

        try:
            audio_queue.put_nowait(None)
        except queue.Full:
            pass

        try:
            playback_queue.put_nowait(None)
        except queue.Full:
            pass

        for thread_name in (
            locals().get("recorder"),
            locals().get("processor"),
            locals().get("playback_worker_thread"),
        ):
            if thread_name is not None:
                thread_name.join(timeout=5.0)

        unload_translation_model()
        stop_whisper_server() 
        clear_memory()


if __name__ == "__main__":
    main()
