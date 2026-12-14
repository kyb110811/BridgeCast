==================================================
BridgeCast
Auracast 기반 실시간 다국어 안내방송 시스템
==================================================

1. 프로젝트 개요
--------------------------------------------------
BridgeCast는 한국어 안내방송을 실시간으로 인식하고 영어로
번역한 뒤, 음성으로 변환하여 Auracast를 통해 송출하는
Edge AI 기반 실시간 다국어 안내방송 시스템입니다.

주요 처리 과정은 다음과 같습니다.

한국어 음성 입력
 → Whisper.cpp 음성 인식(STT)
 → 규칙 기반 번역(bus_rules)
 → NLLB-200 번역
 → Piper 영어 TTS
 → 한국어/영어 오디오 구성
 → nRF5340 Audio DK
 → Auracast 송출


2. 주요 파일
--------------------------------------------------

[final.py]
최종 실행 파일입니다.
Flask 기반 웹 UI와 음성 녹음 시작/종료 및 전체 BridgeCast
처리 과정을 제어합니다.

[bridgecast_demo_final.py]
BridgeCast의 핵심 AI 처리 코드입니다.

주요 기능:
- Whisper.cpp 기반 한국어 STT
- NLLB-200 기반 한국어→영어 번역
- Piper 기반 영어 TTS
- 오디오 처리 및 출력

[bus_rules.py]
버스 안내방송에 자주 등장하는 정류장명, 교통 상황,
운행 관련 표현 등을 안정적으로 처리하기 위한
규칙 기반 번역 코드입니다.

규칙으로 처리되지 않는 일반 문장은 NLLB-200 번역 모델을
이용하도록 구성하였습니다.

[make_broadcast.py]
nRF5340 및 Auracast 송출 관련 참고 코드입니다.

[static/Image.png]
최종 웹 UI에서 사용하는 이미지 파일입니다.


3. 사용 AI 모델
--------------------------------------------------

[STT]
Whisper.cpp
Model: ggml-small.bin

실제 Jetson 모델 경로:
models/ggml-small.bin


[Translation]
NLLB-200 distilled 600M
CTranslate2 INT8 최적화 모델

실제 Jetson 모델 경로:
models/nllb_600m_ct2_int8/


[TTS]
Piper TTS
Model: en_US-lessac-medium

실제 Jetson 모델 경로:
piper_models/en_US-lessac-medium.onnx


4. 실행 환경
--------------------------------------------------

Hardware:
- NVIDIA Jetson
- nRF5340 Audio DK
- USB Microphone

Software:
- Ubuntu 20.04
- NVIDIA JetPack
- CUDA 11.4
- Python 3


5. 실제 실행 시 추가로 필요한 파일
--------------------------------------------------

본 전달 폴더는 소스코드 확인을 위한 버전으로,
용량이 큰 AI 모델 및 빌드 파일은 포함하지 않았습니다.

실제 Jetson에서 실행하려면 다음 파일 및 환경이 추가로
필요합니다.

[Whisper]
- models/ggml-small.bin
- whisper.cpp 빌드 환경
- whisper.cpp/build/bin/whisper-server

[NLLB]
- models/nllb_600m_ct2_int8/
  - model.bin
  - config.json
  - shared_vocabulary.json

[Piper]
- piper_linux/piper/piper
- Piper 관련 라이브러리
- piper_models/en_US-lessac-medium.onnx
- piper_models/en_US-lessac-medium.onnx.json


6. 실행 방법
--------------------------------------------------

프로젝트 디렉터리에서 다음과 같이 실행합니다.

python3 final.py

실행 시 Whisper 서버와 번역 모델을 준비한 뒤
Flask 기반 BridgeCast 웹 UI가 실행됩니다.


7. 전체 시스템 구성
--------------------------------------------------

USB Microphone
       |
       v
한국어 음성 입력
       |
       v
Whisper.cpp
한국어 STT
       |
       v
bus_rules.py
규칙 기반 번역
       |
       | 규칙 미적용
       v
NLLB-200
AI 번역
       |
       v
Piper TTS
영어 음성 생성
       |
       v
한국어 / 영어 오디오
       |
       v
nRF5340 Audio DK
       |
       v
Auracast 송출


※ 본 폴더에는 핵심 소스코드만
포함되어 있으며, 대용량 AI 모델 및 Jetson에서 빌드된
실행 파일은 제외되어 있습니다.
