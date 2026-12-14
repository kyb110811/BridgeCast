from __future__ import annotations

"""
BridgeCast CIDA Batch Processor
-------------------------------
실시간 마이크/VAD 없이, 저장된 한국어 WAV 파일을 일괄 처리합니다.

처리 흐름:
한국어 WAV -> Whisper.cpp STT -> NLLB 한국어→영어 번역 -> Piper 영어 TTS

입력 폴더 기본 구조:
cida_inputs/
├─ quiet/
├─ medium/
└─ noisy/

출력 폴더:
cida_outputs/
├─ quiet/
├─ medium/
├─ noisy/
└─ cida_batch_results.csv

중요:
- 문장 전체 직접 매핑을 사용하지 않습니다.
- 역명·정류장명 같은 고유명사만 보호한 뒤 NLLB가 문장 전체를 번역합니다.
- Whisper 서버와 NLLB 모델은 프로그램 시작 시 한 번만 로드합니다.
"""

import argparse
import csv
import gc
import http.client
import json
import os
import re
import subprocess
import time
import uuid
import wave
from pathlib import Path
from typing import Any

import ctranslate2
import torch
from transformers import AutoTokenizer


# =========================================================
# 기본 경로
# =========================================================
BASE_DIR = Path(__file__).resolve().parent

DEFAULT_INPUT_ROOT = BASE_DIR / "cida_inputs"
DEFAULT_OUTPUT_ROOT = BASE_DIR / "cida_outputs"

WHISPER_SERVER_EXE = Path(
    os.getenv(
        "BRIDGECAST_WHISPER_SERVER_EXE",
        str(BASE_DIR / "whisper.cpp" / "build" / "bin" / "whisper-server"),
    )
)

WHISPER_MODEL = Path(
    os.getenv(
        "BRIDGECAST_WHISPER_CPP_MODEL",
        str(BASE_DIR / "models" / "ggml-small.bin"),
    )
)

WHISPER_HOST = os.getenv("BRIDGECAST_WHISPER_SERVER_HOST", "127.0.0.1")
WHISPER_PORT = int(os.getenv("BRIDGECAST_WHISPER_SERVER_PORT", "8080"))
WHISPER_THREADS = int(os.getenv("BRIDGECAST_WHISPER_THREADS", "4"))
WHISPER_TIMEOUT = float(os.getenv("BRIDGECAST_WHISPER_SERVER_TIMEOUT", "120"))

NLLB_MODEL_NAME = "facebook/nllb-200-distilled-600M"
CT2_NLLB_MODEL_DIR = BASE_DIR / "models" / "nllb_600m_ct2_int8"

TRANSLATION_DEVICE = os.getenv(
    "BRIDGECAST_TRANSLATION_DEVICE",
    "cuda" if torch.cuda.is_available() else "cpu",
).strip().lower()

NLLB_BEAM_SIZE = int(os.getenv("BRIDGECAST_NLLB_BEAM_SIZE", "3"))
NLLB_MAX_DECODING_LENGTH = int(
    os.getenv("BRIDGECAST_NLLB_MAX_DECODING_LENGTH", "96")
)

PIPER_EXE = BASE_DIR / "piper_linux" / "piper" / "piper"
PIPER_MODEL = BASE_DIR / "piper_models" / "en_US-lessac-medium.onnx"

CONDITIONS = ("quiet", "medium", "noisy")


# =========================================================
# 고유명사 보호 사전
# 문장 전체 매핑이 아니라 NLLB 번역 중 고유명사 손실을 막는 용도입니다.
# =========================================================
PLACE_GLOSSARY = {
    "한성대입구역": "Hansung University Station",
    "서울역": "Seoul Station",
    "강남역": "Gangnam Station",
    "사당역": "Sadang Station",
    "신도림역": "Sindorim Station",
    "을지로입구역": "Euljiro 1-ga Station",
    "종로3가역": "Jongno 3-ga Station",
    "삼성역": "Samseong Station",
    "고속터미널역": "Express Bus Terminal Station",
    "홍대입구역": "Hongik University Station",
    "신촌역": "Sinchon Station",
    "잠실역": "Jamsil Station",
    "시청역": "City Hall Station",
    "혜화역": "Hyehwa Station",
    "성신여대입구역": "Sungshin Women's University Station",
    "광화문 정류장": "Gwanghwamun bus stop",
    "한성대입구 정류장": "Hansung University bus stop",
    "대학로 정류장": "Daehak-ro bus stop",
    "서울역 정류장": "Seoul Station bus stop",
    "고속터미널 정류장": "Express Bus Terminal bus stop",
    "종로2가 정류장": "Jongno 2-ga bus stop",
    "명동역 정류장": "Myeongdong Station bus stop",
    "서울시청 정류장": "Seoul City Hall bus stop",
    "성북경찰서 앞": "in front of Seongbuk Police Station",
    "시청 앞": "in front of City Hall",
    "강남역 교차로": "the Gangnam Station intersection",
    "광화문": "Gwanghwamun",
}


# =========================================================
# 최소 STT 표기 보정
# 의미를 바꾸는 문장 매핑은 하지 않습니다.
# =========================================================
STT_REPLACEMENTS = {
    "청유장": "정류장",
    "청류장": "정류장",
    "정유장": "정류장",
    "청차": "정차",
    "장체": "정체",
    "상체": "정체",
    "심객": "승객",
    "한성대 입구역": "한성대입구역",
    "한성대입구 역": "한성대입구역",
    "한 성대 입구역": "한성대입구역",
    "심도림역": "신도림역",
    "신도링역": "신도림역",
    "신도림 역": "신도림역",
    "을지로 입구역": "을지로입구역",
    "을지로 입구 역": "을지로입구역",
    "종로 3가역": "종로3가역",
    "고속 터미널역": "고속터미널역",
    "도로공사": "도로 공사",
    "차량정체": "차량 정체",
    "우회운행": "우회 운행",
    "안전 벨트": "안전벨트",
    "앞 쪽": "앞쪽",
    "뒤 쪽": "뒤쪽",
    "뒷쪽": "뒤쪽",
    "오른 쪽": "오른쪽",
    "왼 쪽": "왼쪽",
    "임시승차장": "임시 승차장",
    "중앙승차장": "중앙 승차장",
    "지하승차장": "지하 승차장",
    "차량고장": "차량 고장",
    "안전점검": "안전 점검",
    "도로통제": "도로 통제",
    "긴급차량": "긴급 차량",
}


translation_tokenizer: Any | None = None
translation_model: ctranslate2.Translator | None = None
whisper_process: subprocess.Popen[str] | None = None


def clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =========================================================
# Whisper 서버
# =========================================================
def validate_environment() -> None:
    required = (
        WHISPER_SERVER_EXE,
        WHISPER_MODEL,
        CT2_NLLB_MODEL_DIR / "model.bin",
        CT2_NLLB_MODEL_DIR / "config.json",
        PIPER_EXE,
        PIPER_MODEL,
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "필수 파일을 찾을 수 없습니다:\n- " + "\n- ".join(missing)
        )

    if not os.access(WHISPER_SERVER_EXE, os.X_OK):
        WHISPER_SERVER_EXE.chmod(WHISPER_SERVER_EXE.stat().st_mode | 0o111)
    if not os.access(PIPER_EXE, os.X_OK):
        PIPER_EXE.chmod(PIPER_EXE.stat().st_mode | 0o111)


def whisper_server_ready() -> bool:
    try:
        conn = http.client.HTTPConnection(WHISPER_HOST, WHISPER_PORT, timeout=1)
        conn.request("GET", "/")
        response = conn.getresponse()
        response.read()
        conn.close()
        return True
    except Exception:
        return False


def start_whisper_server() -> None:
    global whisper_process

    if whisper_process is not None and whisper_process.poll() is None:
        return

    cmd = [
        str(WHISPER_SERVER_EXE),
        "-m", str(WHISPER_MODEL),
        "-l", "ko",
        "-t", str(WHISPER_THREADS),
        "-bs", "5",
        "-bo", "5",
        "-fa",
        "--host", WHISPER_HOST,
        "--port", str(WHISPER_PORT),
    ]

    try:
        help_result = subprocess.run(
            [str(WHISPER_SERVER_EXE), "--help"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        help_text = (help_result.stdout or "") + (help_result.stderr or "")
        if "no-context" in help_text:
            cmd.append("--no-context")
    except Exception:
        pass

    print("[초기화] Whisper 서버 시작 중...")
    whisper_process = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )

    deadline = time.time() + 60
    while time.time() < deadline:
        if whisper_process.poll() is not None:
            detail = whisper_process.stderr.read() if whisper_process.stderr else ""
            raise RuntimeError(f"Whisper 서버 시작 실패:\n{detail}")
        if whisper_server_ready():
            print("[초기화] Whisper 서버 준비 완료")
            return
        time.sleep(0.25)

    stop_whisper_server()
    raise TimeoutError("Whisper 서버 시작 시간이 초과되었습니다.")


def stop_whisper_server() -> None:
    global whisper_process
    process = whisper_process
    whisper_process = None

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


def make_multipart_body(wav_path: Path) -> tuple[bytes, str]:
    boundary = f"----BridgeCast{uuid.uuid4().hex}"
    wav_bytes = wav_path.read_bytes()
    parts: list[bytes] = []

    def add_field(name: str, value: str) -> None:
        parts.extend(
            [
                f"--{boundary}\r\n".encode(),
                (
                    f'Content-Disposition: form-data; '
                    f'name="{name}"\r\n\r\n'
                ).encode(),
                value.encode("utf-8"),
                b"\r\n",
            ]
        )

    parts.extend(
        [
            f"--{boundary}\r\n".encode(),
            (
                f'Content-Disposition: form-data; '
                f'name="file"; filename="{wav_path.name}"\r\n'
            ).encode(),
            b"Content-Type: audio/wav\r\n\r\n",
            wav_bytes,
            b"\r\n",
        ]
    )
    add_field("temperature", "0.0")
    add_field("response_format", "json")
    parts.append(f"--{boundary}--\r\n".encode())

    return b"".join(parts), boundary


def normalize_stt_text(text: str) -> str:
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = " ".join(text.strip().split())

    for wrong, right in STT_REPLACEMENTS.items():
        text = text.replace(wrong, right)

    return re.sub(r"\s+", " ", text).strip()


def transcribe_wav(wav_path: Path) -> str:
    body, boundary = make_multipart_body(wav_path)

    conn = http.client.HTTPConnection(
        WHISPER_HOST,
        WHISPER_PORT,
        timeout=WHISPER_TIMEOUT,
    )
    try:
        conn.request(
            "POST",
            "/inference",
            body=body,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(len(body)),
            },
        )
        response = conn.getresponse()
        raw = response.read().decode("utf-8", errors="replace")
        if not 200 <= response.status < 300:
            raise RuntimeError(
                f"Whisper STT 실패 (HTTP {response.status}):\n{raw}"
            )
    finally:
        conn.close()

    try:
        payload = json.loads(raw)
        if isinstance(payload, dict):
            text = str(
                payload.get("text")
                or payload.get("transcription")
                or payload.get("transcript")
                or ""
            )
        else:
            text = str(payload)
    except json.JSONDecodeError:
        text = raw

    text = re.sub(r"\[[0-9:.\s]+-->[0-9:.\s]+\]", " ", text)
    return normalize_stt_text(text)


# =========================================================
# NLLB 번역
# =========================================================
def choose_compute_type(device: str) -> str:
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

    raise RuntimeError(f"{device}에서 사용할 번역 연산 형식을 찾지 못했습니다.")


def load_translation_model() -> None:
    global translation_tokenizer, translation_model

    if translation_tokenizer is not None and translation_model is not None:
        return

    compute_type = choose_compute_type(TRANSLATION_DEVICE)
    print(
        f"[초기화] NLLB 로드 중 "
        f"(device={TRANSLATION_DEVICE}, compute={compute_type})..."
    )

    translation_tokenizer = AutoTokenizer.from_pretrained(
        NLLB_MODEL_NAME,
        src_lang="kor_Hang",
    )
    translation_model = ctranslate2.Translator(
        str(CT2_NLLB_MODEL_DIR),
        device=TRANSLATION_DEVICE,
        device_index=0,
        compute_type=compute_type,
        inter_threads=1,
        intra_threads=4 if TRANSLATION_DEVICE == "cpu" else 2,
    )
    print("[초기화] NLLB 준비 완료")


def unload_translation_model() -> None:
    global translation_tokenizer, translation_model

    if translation_model is not None:
        try:
            translation_model.unload_model()
        except Exception:
            pass

    translation_model = None
    translation_tokenizer = None
    clear_memory()


def protect_places(text: str) -> tuple[str, dict[str, str]]:
    protected = text
    replacements: dict[str, str] = {}

    for index, ko_name in enumerate(
        sorted(PLACE_GLOSSARY, key=len, reverse=True)
    ):
        if ko_name not in protected:
            continue

        token = f"BRIDGECASTPLACE{index}"
        protected = protected.replace(ko_name, token)
        replacements[token] = PLACE_GLOSSARY[ko_name]

    return protected, replacements


def restore_places(text: str, replacements: dict[str, str]) -> str:
    result = text
    for token, place_name in replacements.items():
        number_match = re.search(r"\d+$", token)
        number = number_match.group(0) if number_match else ""

        patterns = (
            token,
            token.lower(),
            token.upper(),
            f"BRIDGECAST PLACE {number}",
            f"Bridgecast Place {number}",
            f"bridgecast place {number}",
        )
        for pattern in patterns:
            result = result.replace(pattern, place_name)

        result = re.sub(
            rf"BRIDGECAST\s*PLACE\s*{re.escape(number)}",
            place_name,
            result,
            flags=re.IGNORECASE,
        )

    return " ".join(result.split()).strip()


def translate_korean_to_english(text: str) -> str:
    if not text.strip():
        raise ValueError("번역할 한국어 문장이 비어 있습니다.")

    load_translation_model()
    assert translation_tokenizer is not None
    assert translation_model is not None

    protected, replacements = protect_places(text)
    translation_tokenizer.src_lang = "kor_Hang"

    encoded = translation_tokenizer(
        protected,
        add_special_tokens=True,
        truncation=True,
        max_length=256,
        return_attention_mask=False,
    )
    source_tokens = translation_tokenizer.convert_ids_to_tokens(
        encoded["input_ids"]
    )

    target_id = translation_tokenizer.convert_tokens_to_ids("eng_Latn")
    target_token = translation_tokenizer.convert_ids_to_tokens([target_id])[0]

    results = translation_model.translate_batch(
        [source_tokens],
        target_prefix=[[target_token]],
        beam_size=NLLB_BEAM_SIZE,
        max_decoding_length=NLLB_MAX_DECODING_LENGTH,
        repetition_penalty=1.05,
        return_scores=False,
    )

    if not results or not results[0].hypotheses:
        raise RuntimeError("NLLB 번역 결과가 비어 있습니다.")

    output_tokens = list(results[0].hypotheses[0])
    if output_tokens and output_tokens[0] == target_token:
        output_tokens = output_tokens[1:]

    output_ids = translation_tokenizer.convert_tokens_to_ids(output_tokens)
    translated = translation_tokenizer.decode(
        output_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    ).strip()

    translated = restore_places(translated, replacements)
    if not translated:
        raise RuntimeError("NLLB 디코딩 결과가 비어 있습니다.")

    return translated


# =========================================================
# Piper TTS
# =========================================================
def synthesize_english_tts(text: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.unlink(missing_ok=True)

    completed = subprocess.run(
        [
            str(PIPER_EXE),
            "-m", str(PIPER_MODEL),
            "-f", str(output_path),
        ],
        input=(text.strip() + "\n").encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    if (
        completed.returncode != 0
        or not output_path.exists()
        or output_path.stat().st_size <= 44
    ):
        stderr_text = completed.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Piper TTS 실패 (code={completed.returncode}):\n{stderr_text}"
        )


def get_wav_duration(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as wav_file:
            frames = wav_file.getnframes()
            rate = wav_file.getframerate()
        return frames / rate if rate else 0.0
    except Exception:
        return 0.0


# =========================================================
# 일괄 처리
# =========================================================
def discover_wav_files(input_root: Path) -> list[tuple[str, Path]]:
    items: list[tuple[str, Path]] = []

    for condition in CONDITIONS:
        condition_dir = input_root / condition
        if not condition_dir.exists():
            continue

        for wav_path in sorted(condition_dir.glob("*.wav")):
            items.append((condition, wav_path))

    return items


def process_one(
    condition: str,
    wav_path: Path,
    output_root: Path,
) -> dict[str, str | float]:
    print(f"\n[{condition}] {wav_path.name}")

    stt_start = time.perf_counter()
    korean_text = transcribe_wav(wav_path)
    stt_seconds = time.perf_counter() - stt_start

    translation_start = time.perf_counter()
    english_text = translate_korean_to_english(korean_text)
    translation_seconds = time.perf_counter() - translation_start

    output_dir = output_root / condition
    output_path = output_dir / f"{wav_path.stem}_en.wav"

    tts_start = time.perf_counter()
    synthesize_english_tts(english_text, output_path)
    tts_seconds = time.perf_counter() - tts_start

    print(f"  한국어 STT : {korean_text}")
    print(f"  영어 번역  : {english_text}")
    print(f"  영어 TTS   : {output_path}")
    print(
        f"  처리 시간  : STT {stt_seconds:.2f}s / "
        f"번역 {translation_seconds:.2f}s / "
        f"TTS {tts_seconds:.2f}s"
    )

    return {
        "condition": condition,
        "input_file": str(wav_path),
        "input_duration_sec": round(get_wav_duration(wav_path), 3),
        "korean_stt": korean_text,
        "english_translation": english_text,
        "output_tts_file": str(output_path),
        "stt_sec": round(stt_seconds, 4),
        "translation_sec": round(translation_seconds, 4),
        "tts_sec": round(tts_seconds, 4),
        "total_sec": round(stt_seconds + translation_seconds + tts_seconds, 4),
        "status": "success",
        "error": "",
    }


def write_results_csv(
    rows: list[dict[str, str | float]],
    output_root: Path,
) -> Path:
    csv_path = output_root / "cida_batch_results.csv"
    fieldnames = [
        "condition",
        "input_file",
        "input_duration_sec",
        "korean_stt",
        "english_translation",
        "output_tts_file",
        "stt_sec",
        "translation_sec",
        "tts_sec",
        "total_sec",
        "status",
        "error",
    ]

    with csv_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return csv_path


def create_input_folders(input_root: Path) -> None:
    for condition in CONDITIONS:
        (input_root / condition).mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "조용/중간소음/강한소음 환경의 한국어 WAV를 "
            "영어 TTS로 일괄 변환합니다."
        )
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=DEFAULT_INPUT_ROOT,
        help="quiet, medium, noisy 하위 폴더가 있는 입력 루트",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="영어 TTS와 CSV 결과를 저장할 출력 루트",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_root = args.input_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()

    create_input_folders(input_root)
    output_root.mkdir(parents=True, exist_ok=True)

    wav_items = discover_wav_files(input_root)
    if not wav_items:
        print("처리할 WAV 파일이 없습니다.")
        print(f"다음 폴더에 한국어 WAV를 넣어 주세요:")
        for condition in CONDITIONS:
            print(f"  {input_root / condition}")
        return

    validate_environment()
    rows: list[dict[str, str | float]] = []

    try:
        start_whisper_server()
        load_translation_model()

        print("\n==============================================")
        print("BridgeCast CIDA Batch Processing")
        print(f"입력 파일: {len(wav_items)}개")
        print("번역 방식: NLLB 전체 문장 번역 (직접 매핑 없음)")
        print("==============================================")

        for condition, wav_path in wav_items:
            try:
                rows.append(process_one(condition, wav_path, output_root))
            except Exception as error:
                print(f"  [오류] {error}")
                rows.append(
                    {
                        "condition": condition,
                        "input_file": str(wav_path),
                        "input_duration_sec": round(
                            get_wav_duration(wav_path), 3
                        ),
                        "korean_stt": "",
                        "english_translation": "",
                        "output_tts_file": "",
                        "stt_sec": 0.0,
                        "translation_sec": 0.0,
                        "tts_sec": 0.0,
                        "total_sec": 0.0,
                        "status": "error",
                        "error": str(error),
                    }
                )
                clear_memory()

        csv_path = write_results_csv(rows, output_root)
        success_count = sum(row["status"] == "success" for row in rows)

        print("\n==============================================")
        print(f"완료: {success_count}/{len(rows)}개 성공")
        print(f"영어 TTS 폴더: {output_root}")
        print(f"결과 CSV: {csv_path}")
        print("==============================================")

    finally:
        unload_translation_model()
        stop_whisper_server()
        clear_memory()


if __name__ == "__main__":
    main()
