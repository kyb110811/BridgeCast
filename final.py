from __future__ import annotations

"""BridgeCast competition web controller.

This deliberately reuses the established Whisper.cpp, Silero VAD, NLLB CT2,
Piper, and stereo PCM helpers from bridgecast_demo_final instead of replacing
the speech pipeline.  It records one complete Start-to-Stop utterance.
"""

import numpy as np
import atexit
import os
import subprocess
import threading
import time
import uuid
import wave
from pathlib import Path
from typing import Any

# General mode must not inject a bus-only Whisper prompt.  This is set before
# importing the existing pipeline because it reads its configuration at import.
os.environ.setdefault("BRIDGECAST_USE_WHISPER_PROMPT", "0")
os.environ.setdefault("BRIDGECAST_ENABLE_CIDA_REPLACEMENT", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("BRIDGECAST_TRANSLATION_DEVICE", "cpu")

from flask import Flask, jsonify

import bridgecast_demo_final as core
from bus_rules import rule_translate

# Keep the non-translation web pipeline references unchanged.
pipeline = core


BASE_DIR = Path(__file__).resolve().parent
WEB_RECORDING_DIR = BASE_DIR / "test_audio" / "web_recordings"
WEB_RECORDING_DIR.mkdir(parents=True, exist_ok=True)
NRF_ALSA_DEVICE = os.getenv("BRIDGECAST_NRF_ALSA_DEVICE", "default").strip()
CAPTURE_DEVICE = os.getenv(
    "BRIDGECAST_ALSA_CAPTURE_DEVICE", pipeline.ALSA_CAPTURE_DEVICE
).strip()
SAMPLE_RATE = pipeline.VAD_SAMPLE_RATE
ENGLISH = pipeline.LANGUAGES["1"]

# Whisper 환각 방지용 최소 입력 기준
MIN_AUDIO_RMS = float(os.getenv("BRIDGECAST_MIN_AUDIO_RMS", "120"))
MIN_AUDIO_PEAK = int(os.getenv("BRIDGECAST_MIN_AUDIO_PEAK", "500"))

# 무음·저음량 입력에서 Whisper가 자주 생성하는 대표 환각 문구
HALLUCINATION_PHRASES = (
    "구독과 좋아요",
    "구독 좋아요",
    "구독과 알림",
    "좋아요와 구독",
    "시청해 주셔서 감사합니다",
    "시청해주셔서 감사합니다",
    "자막 제공",
    "자막제공",
    "감사합니다 시청",
)

app = Flask(__name__)
_lock = threading.RLock()
_model_ready = threading.Event()
_recording_stop = threading.Event()
_capture_process: subprocess.Popen[bytes] | None = None
_capture_thread: threading.Thread | None = None
_processing_thread: threading.Thread | None = None
_playback_thread: threading.Thread | None = None
_frames: list[bytes] = []

_state: dict[str, Any] = {
    "status": "loading",
    "ready": False,
    "recording": False,
    "processing": False,
    "broadcasting": False,
    "korean": "",
    "english": "",
    "timings": {
        "stt": None,
        "translation": None,
        "tts": None,
        "english_generation": None,
        "broadcast_ready": None,
    },
    "error": "",
}


def _snapshot() -> dict[str, Any]:
    with _lock:
        return {
            **_state,
            "timings": dict(_state["timings"]),
            "start_enabled": (
                _state["ready"]
                and not _state["recording"]
                and not _state["processing"]
                and not _state["broadcasting"]
            ),
        }


def _set_state(**changes: Any) -> None:
    with _lock:
        _state.update(changes)


def _load_models_once() -> None:
    try:
        print(f"[BridgeCast] core engine: {Path(core.__file__).resolve()}")
        print(f"[BridgeCast] capture device: {CAPTURE_DEVICE}")
        print(f"[BridgeCast] output device: {NRF_ALSA_DEVICE}")
        print("[BridgeCast] translation: bus_rules first, NLLB fallback")

        pipeline.start_whisper_server()
        # Start/Stop 녹음 방식에서는 VAD 모델을 사용하지 않는다.
        # 불필요한 초기 로딩과 메모리 사용을 줄이기 위해 생략한다.
        pipeline.load_translation_model()

        _set_state(status="ready", ready=True, error="")
        _model_ready.set()
        print("[BridgeCast] all models are ready")
    except Exception as error:
        print(f"[BridgeCast] model loading failed: {error}")
        _set_state(status="error", ready=False, error=f"모델 로딩 실패: {error}")


def _capture_audio() -> None:
    global _capture_process
    command = [
        "arecord", "-D", CAPTURE_DEVICE, "-q", "-t", "raw", "-f", "S16_LE",
        "-r", str(SAMPLE_RATE), "-c", "1",
    ]
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        with _lock:
            _capture_process = process
        if process.stdout is None:
            raise RuntimeError("arecord stdout을 열 수 없습니다.")
        while not _recording_stop.is_set():
            data = process.stdout.read(4096)
            if not data:
                break
            with _lock:
                _frames.append(data)
    except Exception as error:
        _set_state(status="error", recording=False, error=f"마이크 녹음 실패: {error}")
    finally:
        with _lock:
            process = _capture_process
            _capture_process = None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()


def _write_recording(frames: list[bytes]) -> Path:
    path = WEB_RECORDING_DIR / f"web_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.wav"
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(SAMPLE_RATE)
        output.writeframes(b"".join(frames))
    return path


def _validate_audio_level(pcm16: bytes) -> tuple[float, int]:
    """무음 또는 지나치게 작은 입력을 STT에 넣지 않도록 검사한다."""
    if not pcm16:
        raise RuntimeError("녹음된 PCM 데이터가 비어 있습니다.")

    audio = np.frombuffer(pcm16, dtype=np.int16)
    if audio.size == 0:
        raise RuntimeError("녹음된 오디오 샘플이 없습니다.")

    audio64 = audio.astype(np.float64)
    rms = float(np.sqrt(np.mean(audio64 * audio64)))
    peak = int(np.max(np.abs(audio64)))

    print(f"[BridgeCast] input audio level: RMS={rms:.1f}, peak={peak}")

    if rms < MIN_AUDIO_RMS or peak < MIN_AUDIO_PEAK:
        raise RuntimeError(
            "음성이 너무 작거나 무음에 가깝습니다. "
            f"(RMS={rms:.1f}, peak={peak}) 마이크에 가까이 말한 뒤 다시 시도하세요."
        )

    return rms, peak


def _looks_like_whisper_hallucination(transcript: str) -> bool:
    """무음 입력에서 자주 발생하는 Whisper 환각 문구를 차단한다."""
    normalized = "".join(transcript.lower().split())
    return any(
        "".join(phrase.lower().split()) in normalized
        for phrase in HALLUCINATION_PHRASES
    )


def _translate(transcript: str) -> tuple[str, str]:
    """공공교통 규칙을 우선 적용하고, 미매칭 문장만 기존 NLLB로 처리한다."""
    normalized = transcript.strip()
    if not normalized:
        raise RuntimeError("번역할 한국어 문장이 비어 있습니다.")

    rule_result = rule_translate(normalized, ENGLISH)
    if rule_result is not None:
        return rule_result, "공공교통 규칙 번역"

    # 규칙에 없는 일반 문장은 기존 검증된 번역 경로를 그대로 사용한다.
    return core.translate_text(normalized, ENGLISH)


def _build_stereo_pcm(korean_pcm: bytes, tts_path: Path) -> bytes:
    """한국어 원음과 영어 TTS를 48 kHz stereo PCM으로 구성한다."""
    korean_audio = pipeline._pcm16_bytes_to_float32(korean_pcm)
    english_audio, english_rate = pipeline._read_wav_float32_mono(tts_path)

    # nRF로 출력되는 음량 조절
    korean_audio = np.clip(korean_audio * 6.0, -1.0, 1.0)
    english_audio = np.clip(english_audio * 1.2, -1.0, 1.0)

    stereo_pcm = pipeline._make_stereo_pcm16_bytes(
        left_audio=korean_audio,
        right_audio=english_audio,
        left_sample_rate=SAMPLE_RATE,
        right_sample_rate=english_rate,
    )

    if not stereo_pcm:
        raise RuntimeError("재생할 stereo PCM이 비어 있습니다.")

    return stereo_pcm


def _play_stereo_pcm(stereo_pcm: bytes) -> None:
    """준비된 stereo PCM을 ALSA 출력 장치로 송출한다."""
    completed = subprocess.run(
        [
            "aplay",
            "-D",
            NRF_ALSA_DEVICE,
            "-q",
            "-t",
            "raw",
            "-f",
            "S16_LE",
            "-r",
            "48000",
            "-c",
            "2",
        ],
        input=stereo_pcm,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"nRF5340 aplay 출력 실패 (code={completed.returncode}): {detail}"
        )


def _play_stereo_background(stereo_pcm: bytes) -> None:
    """오디오 재생을 AI 처리 스레드와 분리한다."""
    try:
        _play_stereo_pcm(stereo_pcm)
        _set_state(
            status="complete",
            broadcasting=False,
            error="",
        )
    except Exception as error:
        _set_state(
            status="error",
            broadcasting=False,
            error=f"오디오 송출 실패: {error}",
        )


def _process_recording(frames: list[bytes]) -> None:
    global _playback_thread

    processing_started = time.perf_counter()
    timings: dict[str, float | None] = {
        "stt": None,
        "translation": None,
        "tts": None,
        "english_generation": None,
        "broadcast_ready": None,
    }

    try:
        if not frames:
            raise RuntimeError(
                f"녹음된 음성이 없습니다. 마이크 장치({CAPTURE_DEVICE})와 "
                "BRIDGECAST_ALSA_CAPTURE_DEVICE 설정을 확인하세요."
            )

        korean_pcm = b"".join(frames)

        # 무음·저음량 입력은 Whisper에 전달하지 않아 환각을 예방한다.
        _validate_audio_level(korean_pcm)

        wav_path = _write_recording(frames)

        stt_started = time.perf_counter()
        transcript = pipeline.transcribe_audio(wav_path)
        timings["stt"] = time.perf_counter() - stt_started

        if not transcript:
            raise RuntimeError("STT 결과가 비어 있습니다.")

        if _looks_like_whisper_hallucination(transcript):
            print(f"[BridgeCast] rejected Whisper hallucination: {transcript!r}")
            raise RuntimeError(
                "음성이 명확하게 인식되지 않았습니다. "
                
            )

        translation_started = time.perf_counter()
        english, _method = _translate(transcript)
        timings["translation"] = time.perf_counter() - translation_started

        tts_path = pipeline.TTS_EN_DIR / (
            f"web_{time.strftime('%Y%m%d_%H%M%S')}_"
            f"{uuid.uuid4().hex[:8]}_en.wav"
        )

        tts_started = time.perf_counter()
        tts_result = pipeline.text_to_speech(english, tts_path, ENGLISH)
        timings["tts"] = time.perf_counter() - tts_started

        if tts_result is False or not tts_path.exists() or tts_path.stat().st_size <= 44:
            raise RuntimeError("영어 TTS 파일 생성에 실패했습니다.")

        timings["english_generation"] = (
            float(timings["translation"] or 0.0)
            + float(timings["tts"] or 0.0)
        )

        # 실제 송출에 필요한 stereo PCM까지 준비한 시점을 측정한다.
        stereo_pcm = _build_stereo_pcm(korean_pcm, tts_path)
        timings["broadcast_ready"] = time.perf_counter() - processing_started

        # 핵심 개선:
        # 오디오 재생이 끝나기 전에 자막과 처리 시간을 UI에 즉시 표시한다.
        _set_state(
            status="broadcasting",
            korean=transcript,
            english=english,
            timings=timings,
            processing=False,
            broadcasting=True,
            error="",
        )

        # 실제 음성 송출은 별도 스레드에서 수행한다.
        _playback_thread = threading.Thread(
            target=_play_stereo_background,
            args=(stereo_pcm,),
            name="bridgecast-web-playback",
            daemon=True,
        )
        _playback_thread.start()

    except Exception as error:
        if timings["broadcast_ready"] is None:
            timings["broadcast_ready"] = time.perf_counter() - processing_started
        _set_state(
            status="error",
            processing=False,
            broadcasting=False,
            timings=timings,
            error=str(error),
        )


@app.get("/")
def index() -> str:
    return """<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>BridgeCast</title>
<style>
:root{
  --bg:#f1f6fc;
  --card:#ffffff;
  --navy:#172e5c;
  --blue:#2365c8;
  --blue-dark:#154b98;
  --green:#6f914c;
  --green-dark:#45652f;
  --green-soft:#edf4e7;
  --yellow:#fff4cf;
  --text:#17233d;
  --muted:#6b7a90;
  --line:#d9e3ef;
  --danger:#bf3f4e;
}
*{box-sizing:border-box}
body{
  margin:0;
  min-height:100vh;
  background:
    radial-gradient(circle at 8% 0%, rgba(255,236,170,.42), transparent 30%),
    linear-gradient(180deg,#f8fafd 0%,#edf3fb 100%);
  color:var(--text);
  font-family:Arial,"Noto Sans KR",sans-serif;
}
main{
  width:min(1180px,calc(100% - 40px));
  margin:24px auto 36px;
}
.hero{
  display:grid;
  grid-template-columns:1fr auto;
  align-items:center;
  gap:28px;
  padding:26px 30px;
  border:1px solid #eadfb8;
  border-radius:24px;
  background:linear-gradient(135deg,#fff8df 0%,#fffdf7 58%,#edf5e8 100%);
  box-shadow:0 14px 34px rgba(31,56,100,.08);
}
.kicker{
  display:inline-flex;
  align-items:center;
  gap:9px;
  margin-bottom:10px;
  color:var(--green-dark);
  font-size:15px;
  font-weight:900;
}
.kicker::before{
  content:"H";
  display:grid;
  place-items:center;
  width:26px;
  height:26px;
  border-radius:6px;
  color:#fff;
  background:var(--navy);
  font-size:18px;
  font-weight:900;
}
.brand h1{
  margin:0;
  color:var(--navy);
  font-size:46px;
  letter-spacing:.3px;
}
.brand .title{
  margin:10px 0 0;
  color:#18233a;
  font-size:21px;
  line-height:1.45;
  font-weight:900;
}
.brand .description{
  margin:8px 0 0;
  color:var(--green-dark);
  font-size:16px;
  font-weight:800;
}
.mascot-button{
  min-width:0;
  padding:0;
  border:0;
  border-radius:0;
  color:inherit;
  background:transparent;
  box-shadow:none;
  cursor:pointer;
  font:inherit;
  line-height:0;
  appearance:none;
  -webkit-appearance:none;
}
.mascot-button:hover,
.mascot-button:active,
.mascot-button:focus,
.mascot-button:focus-visible,
.mascot-button:disabled{
  padding:0;
  border:0;
  background:transparent;
  box-shadow:none;
  opacity:1;
  transform:none;
  outline:none;
}
.mascot-button:disabled{
  cursor:default;
}
.mascot{
  display:block;
  width:220px;
  max-height:160px;
  object-fit:contain;
  filter:drop-shadow(0 8px 14px rgba(20,43,86,.12));
  user-select:none;
  pointer-events:none;
}
.status-row{
  display:flex;
  align-items:center;
  justify-content:space-between;
  gap:18px;
  margin:20px 0;
}
.status{
  flex:1;
  padding:15px 18px;
  border-radius:15px;
  border:1px solid #d5e2c7;
  background:var(--green-soft);
  color:var(--green-dark);
  font-size:17px;
  font-weight:900;
}
.tech{
  color:var(--muted);
  font-size:14px;
  font-weight:800;
  white-space:nowrap;
}
.panel{
  padding:28px;
  border:1px solid var(--line);
  border-radius:24px;
  background:var(--card);
  box-shadow:0 16px 38px rgba(31,56,100,.10);
}
.controls{
  display:flex;
  align-items:center;
  gap:18px;
  margin-bottom:26px;
}
button{
  min-width:220px;
  padding:17px 32px;
  border:0;
  border-radius:15px;
  color:#fff;
  background:linear-gradient(135deg,var(--blue),var(--blue-dark));
  box-shadow:0 9px 20px rgba(36,95,188,.24);
  font:800 20px inherit;
  cursor:pointer;
}
button:hover{transform:translateY(-1px)}
button:disabled{
  cursor:not-allowed;
  opacity:.52;
  transform:none;
}
.hint{
  color:var(--muted);
  font-size:16px;
  line-height:1.5;
}
.grid{
  display:grid;
  grid-template-columns:1fr 1fr;
  gap:20px;
}
.result-card{
  position:relative;
  min-height:225px;
  padding:24px;
  overflow:hidden;
  border:1px solid var(--line);
  border-radius:20px;
  background:#fbfdff;
}
.result-card::before{
  content:"";
  position:absolute;
  inset:0 auto 0 0;
  width:6px;
  background:var(--blue);
}
.result-card.english::before{background:var(--green)}
.label{
  margin-bottom:10px;
  color:var(--muted);
  font-size:13px;
  font-weight:900;
  letter-spacing:.08em;
}
.result-card h2{
  margin:0 0 17px;
  color:var(--navy);
  font-size:21px;
}
.result-text{
  white-space:pre-wrap;
  word-break:keep-all;
  font-size:25px;
  line-height:1.62;
}
.metrics{
  display:grid;
  grid-template-columns:repeat(3,1fr);
  gap:13px;
  margin-top:20px;
}
.metric{
  padding:17px;
  border:1px solid #e4eaf2;
  border-radius:16px;
  background:#f3f6fa;
  text-align:center;
}
.metric strong{
  display:block;
  margin-bottom:7px;
  color:var(--muted);
  font-size:14px;
}
.metric span{
  color:var(--navy);
  font-size:23px;
  font-weight:900;
}
.metric.total{
  border-color:#f0dfaa;
  background:var(--yellow);
}
.footer{
  margin-top:16px;
  color:var(--muted);
  font-size:13px;
  text-align:center;
}
@media (max-width:1050px){
  main{width:min(100% - 20px,1180px);margin:10px auto 20px}
  .hero{grid-template-columns:1fr;padding:22px}
  .brand h1{font-size:36px}
  .brand .title{font-size:18px}
  .status-row{display:block}
  .tech{margin-top:9px;white-space:normal}
  .grid{grid-template-columns:1fr}
  .metrics{grid-template-columns:1fr}
  .controls{align-items:stretch;flex-direction:column}
  button{width:100%}
}
</style>
</head>
<body>
<main>
  <header class="hero">
    <div class="brand">
      <div class="kicker">제13회 창의융합역량 경진대회</div>
      <h1>BridgeCast</h1>
      <p class="title">외국인 이용자와 청각약자를 위한<br>Edge AI 기반 Auracast 공공 안내 브릿지 시스템</p>
      <p class="description">실시간 한국어 안내방송을 인식·번역하고 한국어·영어 음성을 동시에 전달합니다.</p>
    </div>
    <button id="toggle" class="mascot-button" type="button" disabled aria-label="안내방송 시작">
      <img class="mascot" src="/static/Image.png" alt="BridgeCast 마스코트">
    </button>
  </header>

  <div class="status-row">
    <div id="status" class="status">● Loading — 모델을 불러오는 중입니다.</div>
    <div class="tech">Whisper.cpp · NLLB-200 · Piper · Auracast</div>
  </div>

  <section class="panel">
    <div class="grid">
      <article class="result-card">
        <div class="label">KOREAN</div>
        <h2>한국어 자막 · 청각약자용</h2>
        <div id="korean" class="result-text">안내방송을 기다리고 있습니다.</div>
      </article>

      <article class="result-card english">
        <div class="label">ENGLISH</div>
        <h2>English Translation · For International Users</h2>
        <div id="english" class="result-text">Waiting for an announcement.</div>
      </article>
    </div>

    <div class="metrics">
  <div class="metric">
    <strong>한국어 음성 인식</strong>
    <span id="stt">-</span>
  </div>

  <div class="metric">
    <strong>영어 안내 생성</strong>
    <span id="english-generation">-</span>
  </div>

  <div class="metric total">
    <strong>전체 처리 시간</strong>
    <span id="broadcast-ready">-</span>
  </div>
</div>

    <div class="footer">Jetson Orin Nano Edge AI Processing · Korean / English Auracast Broadcast</div>
  </section>
</main>

<script>
const button = document.querySelector('#toggle');
const statusBox = document.querySelector('#status');

function seconds(value, digits=2){
  return value == null ? '-' : `${Number(value).toFixed(digits)}초`;
}

async function refresh(){
  try{
    const state = await fetch('/api/state', {cache:'no-store'}).then(response => response.json());

    const labels = {
      loading: '● Loading — 모델을 불러오는 중입니다.',
      ready: '● Ready — 안내방송을 기다리고 있습니다.',
      recording: '● Listening — 안내방송을 수신하고 있습니다.',
      processing: '● Processing — 음성 인식 · 번역 · 영어 안내 생성을 처리하고 있습니다.',
      broadcasting: '● Broadcasting — 한국어·영어 안내를 송출하고 있습니다.',
      complete: '● Complete — 안내 송출이 완료되었습니다.',
      error: '● Error — 오류가 발생했습니다.'
    };

    statusBox.textContent = labels[state.status] || state.status;

    if(state.error){
      statusBox.textContent += ` — ${state.error}`;
      statusBox.style.color = 'var(--danger)';
      statusBox.style.background = '#fff0f2';
    }else{
      statusBox.style.color = '';
      statusBox.style.background = '';
    }

    button.disabled = !state.ready || state.processing || state.broadcasting;
    button.dataset.recording = state.recording ? 'true' : 'false';
    button.setAttribute(
      'aria-label',
      state.recording ? '안내방송 종료' : '안내방송 시작'
    );

    document.querySelector('#korean').textContent =
      state.korean || '안내방송을 기다리고 있습니다.';
    document.querySelector('#english').textContent =
      state.english || 'Waiting for an announcement.';

    document.querySelector('#stt').textContent =
      seconds(state.timings.stt, 2);
    document.querySelector('#english-generation').textContent =
      seconds(state.timings.english_generation, 2);
    document.querySelector('#broadcast-ready').textContent =
      seconds(state.timings.broadcast_ready, 2);
  }catch(error){
    statusBox.textContent = `● Server Error — ${error}`;
    statusBox.style.color = 'var(--danger)';
    statusBox.style.background = '#fff0f2';
  }
}

button.onclick = async () => {
  const endpoint = button.dataset.recording === 'true'
    ? '/api/stop'
    : '/api/start';

  await fetch(endpoint, {method:'POST'});
  await refresh();
};

setInterval(refresh, 350);
refresh();
</script>
</body>
</html>"""


@app.get("/api/state")
def api_state():
    return jsonify(_snapshot())


@app.post("/api/start")
def api_start():
    with _lock:
        if not _state["ready"]:
            return jsonify(error="모델 로딩이 아직 완료되지 않았습니다."), 409
        if _state["recording"] or _state["processing"] or _state["broadcasting"]:
            return jsonify(error="현재 작업이 진행 중입니다."), 409

        _frames.clear()
        _recording_stop.clear()
        _state.update(
            status="recording",
            recording=True,
            processing=False,
            broadcasting=False,
            error="",
            korean="",
            english="",
            timings={
                "stt": None,
                "translation": None,
                "tts": None,
                "english_generation": None,
                "broadcast_ready": None,
            },
        )

        global _capture_thread
        _capture_thread = threading.Thread(
            target=_capture_audio,
            name="bridgecast-web-capture",
            daemon=True,
        )
        _capture_thread.start()

    return jsonify(_snapshot())


@app.post("/api/stop")
def api_stop():
    global _processing_thread
    with _lock:
        if not _state["recording"]:
            return jsonify(error="녹음 중이 아닙니다."), 409
        _recording_stop.set()
        process = _capture_process
        _state.update(status="processing", recording=False, processing=True)
    if process is not None and process.poll() is None:
        process.terminate()
    if _capture_thread is not None:
        _capture_thread.join(timeout=3)
    with _lock:
        frames = list(_frames)
    _processing_thread = threading.Thread(
        target=_process_recording,
        args=(frames,),
        name="bridgecast-web-process",
        daemon=True,
    )
    _processing_thread.start()
    return jsonify(_snapshot())


def _shutdown() -> None:
    _recording_stop.set()
    pipeline.stop_whisper_server()


atexit.register(_shutdown)
threading.Thread(target=_load_models_once, name="bridgecast-model-loader", daemon=True).start()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True, use_reloader=False)
