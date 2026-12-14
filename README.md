# BridgeCast

**Edge AI 기반 Auracast 공공 안내방송 브릿지 시스템**

한국어 공공 안내방송을 인식하고 영어로 번역하여 자막과 음성으로 제공하는 공공 안내 접근성 프로토타입입니다. 외국인 이용자와 청각약자의 정보 접근성을 개선하는 것을 목표로 합니다.

## 최종 구현 구조

```text
USB Microphone
    → Jetson / Whisper.cpp (한국어 STT)
    → 규칙 기반 번역 (bus_rules.py) 또는 NLLB-200
    → Piper TTS (영어 음성)
    → 48 kHz stereo PCM (L: 한국어 원음 / R: 영어 음성)
    → ALSA USB Audio 출력 / nRF5340 Audio DK
    → Auracast 송출 구성
```

Flask 웹 UI는 녹음 시작·종료, 한국어 인식 결과, 영어 번역 결과, 단계별 처리 시간 및 송출 상태를 표시합니다. 최종 웹 데모는 Start–Stop 단위로 음성을 처리하며, 핵심 엔진에는 Silero VAD 기반 연속 입력 및 청크 처리 코드도 포함되어 있습니다. `make_broadcast.py`는 nRF5340에 UART 명령을 보내 KOR/ENG 방송을 구성하는 별도 참고 스크립트입니다.

## 저장소 구성

| 파일 | 역할 |
| --- | --- |
| `final.py` | 최종 Flask 웹 컨트롤러, 음성 입력/처리 제어, 무음 및 환각 필터, 지연시간 표시, ALSA 오디오 출력 |
| `bridgecast_demo_final.py` | Whisper.cpp, Silero VAD, NLLB-200, Piper, 오디오 처리 및 스트리밍 핵심 엔진 |
| `bus_rules.py` | 공공교통 안내방송 규칙 기반 번역 및 NLLB 대체 경로에 활용되는 규칙 |
| `make_broadcast.py` | nRF5340 UART 방송 설정 참고 스크립트 |
| `static/Image.png` | 최종 웹 UI 이미지 |
| `make_interleaved_audio.py` | 보조 개발 코드: 한국어/영어 좌우 채널 오디오 구성 및 재생 |
| `bridgecast_cida_batch.py` | 보조 시험평가 코드: quiet/medium/noisy 환경별 WAV 일괄 STT·번역·TTS 처리 및 CSV 결과 생성 |
| `docs/ORIGINAL_README.txt` | 기존 최종 폴더의 설명서 원문 |

보조 개발 및 시험평가 코드는 최종 웹 컨트롤러의 필수 의존성이 아닙니다. 기존 상대 경로 설정을 유지하기 위해 저장소 루트에 배치했습니다.

## 기술 및 환경

- Hardware: NVIDIA Jetson, nRF5340 Audio DK, USB microphone
- Software (기존 README 기록): Ubuntu 20.04, NVIDIA JetPack, CUDA 11.4, Python 3
- STT: Whisper.cpp / `ggml-small.bin`
- Translation: NLLB-200 distilled 600M / CTranslate2 INT8
- TTS: Piper / `en_US-lessac-medium`
- Audio: ALSA, 48 kHz stereo PCM; UART 방송 설정
- Web UI: Flask

## 보관 범위 및 실행 관련 참고

이 저장소는 프로젝트 최종 소스코드와 주요 보조 코드를 보관하기 위한 아카이브입니다. Python 소스는 원본 그대로 보존했습니다. AI 모델 및 가중치, Whisper.cpp/Piper 빌드 파일, 설치 라이브러리, nRF5340 펌웨어 소스, 원본 시험 음성 및 측정 결과는 포함하지 않습니다. 따라서 현재 파일만으로 완전한 실행 환경을 복원할 수는 없습니다.

원래 실행 진입점은 `python3 final.py`입니다. 실제 실행에는 별도의 하드웨어, 모델, 실행 파일, 라이브러리 및 장치 설정이 필요합니다. 기존 모델 경로와 실행 환경은 `docs/ORIGINAL_README.txt`를 참고하십시오.

최종 웹 데모의 언어는 한국어/영어입니다. 다른 언어, QR 기반 사용자 접속 및 보청기 연동 등 초기 기획상의 확장 기능은 이 저장소에서 구현·검증 완료된 것으로 간주하지 않습니다. 공개된 코드는 실제 하드웨어 성능이나 시험평가 결과를 증명하는 자료가 아닙니다.
