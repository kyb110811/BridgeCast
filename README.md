# BridgeCast

**외국인 이용자와 청각약자를 위한 Edge AI 기반 Auracast 공공 안내 브릿지 시스템**

> 언어와 청취 환경의 차이를 넘어, 실시간 공공 안내를 모든 이용자에게 동등하게 전달합니다.

BridgeCast는 공공장소에서 발생하는 한국어 안내방송을 Edge AI 기반으로 인식·번역하고, 한국어 원음과 영어 합성 음성을 Auracast를 통해 전달하는 공공 안내 접근성 시스템입니다.

기존 스피커 중심의 안내방송을 개인 오디오 수신과 웹 자막으로 확장하여 외국인 이용자, 난청인 및 고령자의 정보 접근성을 개선하는 것을 목표로 개발했습니다.

- **Competition:** 제13회 창의융합역량 경진대회
- **University:** 한성대학교
- **Team:** BridgeCast
- **Field:** Embedded System · Edge AI · Bluetooth LE Audio · Accessibility

---

## 1. 프로젝트 개발 배경

버스, 지하철, 공항, 병원 등 공공장소에서는 이동 경로 변경, 운행 지연, 호출 및 긴급 상황과 관련된 정보를 음성 안내방송으로 전달합니다.

그러나 외국인 이용자는 언어 장벽으로 인해, 청각약자는 소음과 청취 환경의 제약으로 인해 중요한 안내를 놓칠 수 있습니다. 특히 돌발 안내방송은 전광판이나 모바일 애플리케이션에 즉시 반영되지 않는 경우가 있어 정보 접근성의 차이가 발생합니다.

기존 스마트폰 번역 서비스는 이용자가 직접 주변 음성을 수집하고 번역해야 하며, 이용자의 위치나 주변 소음에 따라 인식 결과가 달라질 수 있습니다.

BridgeCast는 이러한 문제를 개인 번역 서비스가 아닌 **공공 안내방송 체계의 접근성 문제**로 정의했습니다.

## 2. 핵심 해결 방식

공공 안내방송을 시스템이 직접 입력받아 음성 인식, 번역, 음성 합성을 수행하고, 처리된 안내를 여러 이용자가 자신의 수신 기기에서 선택하여 들을 수 있도록 구성했습니다.

| 기존 방식 | BridgeCast |
|---|---|
| 한국어 중심 안내방송 | 한국어·영어 안내방송 |
| 공용 스피커를 통한 정보 전달 | Auracast 기반 개인 오디오 수신 |
| 이용자별 음성 수집 및 번역 | Edge AI 장치에서 안내 음성 통합 처리 |
| 음성 중심 정보 전달 | 음성 및 웹 자막 제공 |
| 일반적인 문장 번역 | 공공교통 핵심정보 중심 번역 |

Auracast가 음성을 전달하는 통로라면, BridgeCast는 그 앞단에서 안내방송을 이용자가 이해할 수 있는 언어와 정보 형태로 변환하는 브릿지 역할을 수행합니다.

---

## 3. System Architecture

### 전체 시스템 구성

```mermaid
flowchart TD
    A[한국어 공공 안내방송] --> B[USB Microphone]
    B --> C[Jetson Orin Nano]
    C --> D[Whisper.cpp STT]
    D --> E[한국어 텍스트 정규화]
    E --> F{공공교통 번역 규칙 매칭}
    F -->|Matched| G[Rule-based Translation]
    F -->|Unmatched| H[NLLB-200 Translation]
    G --> I[English Text]
    H --> I
    I --> J[Piper TTS]
    E --> K[Flask Web UI]
    I --> K
    B --> L[한국어 원음]
    J --> M[영어 합성 음성]
    L --> N[48 kHz Stereo PCM]
    M --> N
    N --> O[nRF5340 Audio DK]
    O --> P[BIG 0 - KOR]
    O --> Q[BIG 1 - ENG]
    P --> R[Auracast Receiver]
    Q --> R
```

### 하드웨어 구성

| Hardware | Role |
|---|---|
| NVIDIA Jetson Orin Nano | STT, 번역, TTS 및 오디오 처리 |
| USB Microphone | 한국어 안내방송 입력 |
| nRF5340 Audio DK | Bluetooth LE Audio 기반 Auracast 송출 |
| Smartphone | Auracast 방송 검색 및 언어 선택 |
| Auracast Receiver | 선택된 언어의 안내방송 수신 |

Jetson과 nRF5340 Audio DK는 USB Audio 및 UART 기반 송출 구성으로 연동합니다.

---

## 4. AI Pipeline

### 4.1 Speech-to-Text

Whisper.cpp를 활용하여 한국어 안내방송을 텍스트로 변환합니다.

- `ggml-small.bin` 모델 적용
- Persistent Whisper Server 기반 모델 사전 로딩
- 한국어 STT 결과 정규화 및 중복 표현 처리
- 무음 및 저음량 입력 검사
- Whisper 환각 문구 필터링

모델을 발화마다 다시 로드하지 않고, 서버 실행 시 초기화한 뒤 반복적으로 활용하는 구조를 적용했습니다.

### 4.2 Hybrid Translation

공공교통 안내방송은 일반 문장과 달리 버스 번호, 정류장명, 운행 방향, 시간, 지연 원인 등의 정보가 정확하게 전달되어야 합니다.

이를 위해 규칙 기반 번역과 AI 번역을 결합한 Hybrid Translation 구조를 적용했습니다.

```text
한국어 STT 결과
       ↓
공공교통 표현 정규화
       ↓
핵심정보 추출
       ↓
규칙 기반 번역 매칭
       ├── 성공 → 영어 번역 결과
       └── 실패 → NLLB-200 기반 번역
                         ↓
                   영어 번역 결과
```

`bus_rules.py`에서는 다음 정보를 추출하고 조합하여 번역합니다.

- 버스 번호 및 노선 정보
- 역명 및 정류장명
- 운행 방향 및 위치
- 운행 지연 및 우회 원인
- 시간 및 대기 정보
- 승객에게 요구되는 행동

규칙에 해당하지 않는 일반 문장은 NLLB-200 기반 번역 경로에서 처리합니다.

NLLB-200 distilled 600M 모델에는 CTranslate2 INT8 변환 모델을 사용했습니다.

### 4.3 Text-to-Speech

번역된 영어 텍스트는 Piper TTS를 이용하여 영어 안내 음성으로 변환합니다.

| Item | Configuration |
|---|---|
| TTS Engine | Piper |
| Voice Model | en_US-lessac-medium |
| Output | English WAV |
| Audio Processing | Resampling · PCM Conversion |

생성된 영어 음성은 한국어 원음과 함께 nRF5340으로 전달할 수 있는 오디오 형식으로 변환합니다.

---

## 5. Auracast Audio Broadcasting

### 언어별 오디오 채널 분리

한국어 원음과 영어 합성 음성을 48 kHz Stereo PCM으로 구성하여 하나의 USB Audio 출력 경로로 전달합니다.

```text
             Jetson Orin Nano
                    │
          48 kHz Stereo PCM
                    │
           ┌────────┴────────┐
           │                 │
      Left Channel      Right Channel
       한국어 원음       영어 합성 음성
           │                 │
           └────────┬────────┘
                    │
            nRF5340 Audio DK
           ┌────────┴────────┐
           │                 │
         BIG 0             BIG 1
          KOR               ENG
           │                 │
           └────────┬────────┘
                    │
            Auracast Receiver
```

| Channel | Broadcast Name | Audio |
|---|---|---|
| Left | KOR | 한국어 원본 안내방송 |
| Right | ENG | 영어 번역 안내방송 |

`make_broadcast.py`는 UART를 통해 nRF5340 Audio DK의 방송 프리셋, BIS 구성, 방송 이름 및 시작 명령을 설정하는 별도 스크립트입니다.

최종 경진대회 시연에서는 KOR와 ENG 방송 검색 및 서로 다른 수신 기기를 통한 언어별 오디오 청취를 구현했습니다.

---

## 6. Web Monitoring UI

Flask 기반 웹 인터페이스를 통해 안내방송 처리 과정과 결과를 확인할 수 있도록 구성했습니다.

### 주요 기능

- 녹음 시작 및 종료
- 한국어 음성 인식 결과 표시
- 영어 번역 자막 표시
- STT 처리 시간 표시
- Translation 처리 시간 표시
- TTS 처리 시간 표시
- 오디오 송출 준비 시간 표시
- 처리 및 송출 상태 모니터링
- 입력 및 처리 오류 메시지 표시

최종 웹 데모는 Start–Stop 단위로 음성을 입력받아 처리합니다.

한국어 인식 및 영어 번역 결과는 오디오 재생이 끝나기 전에 웹 UI에 표시되며, 실제 오디오 출력은 별도 스레드에서 수행하도록 구성했습니다.

핵심 엔진에는 Silero VAD 기반 연속 음성 입력 및 청크 단위 처리 코드도 포함되어 있습니다. 해당 경로는 최종 Start–Stop 웹 데모와 구분됩니다.

---

## 7. Performance Evaluation

BridgeCast의 성능은 단순 음성 인식 정확도뿐만 아니라 실제 공공 안내방송에서 중요한 정보가 얼마나 정확하게 전달되는지, 안내 음성이 얼마나 빠르게 생성되는지, 생성된 음성의 품질이 적절한지를 중심으로 평가했습니다.

평가 지표는 다음 세 가지로 구성했습니다.

- CIDA: 핵심정보 전달 정확도
- AI Pipeline Latency: 음성 처리 지연시간
- DNSMOS: 생성된 TTS 음성 품질

아래 수치는 제13회 창의융합역량 경진대회 최종 발표 판넬에 기록된 시험평가 결과입니다.

### 7.1 Critical Information Delivery Accuracy (CIDA)

공공교통 안내방송에서 이동 및 안전과 관련된 핵심정보가 올바르게 전달되는지를 평가했습니다.

```text
CIDA (%) =
정확하게 전달된 핵심정보 수 / 전체 핵심정보 수 × 100
```

| Environment | SNR | Correct / Total | CIDA |
|---|---|---:|---:|
| Clean | 소음 없음 | 91 / 109 | **83.49%** |
| Medium | 10 dB | 78 / 109 | **71.56%** |
| High | 0 dB | 76 / 109 | **69.72%** |

소음 수준이 증가할수록 핵심정보 전달 정확도가 감소하는 경향을 확인했습니다.

강한 소음 환경에서도 약 70% 수준의 핵심정보 전달 정확도를 기록했으며, 향후 소음 환경에서의 STT 성능 및 번역 안정성을 개선할 필요가 있습니다.

CIDA는 핵심정보 항목 단위의 평가 지표이며, 일반적인 STT 문자 오류율이나 전체 문장 번역 정확도와는 구분됩니다.

### 7.2 AI Pipeline Latency

환경별 AI 처리 지연시간을 측정하고 평균, P50, P95를 비교했습니다.

| Environment | Mean | P50 | P95 |
|---|---:|---:|---:|
| Clean | **4.65 s** | 2.86 s | 8.36 s |
| Medium (10 dB) | 6.46 s | 6.18 s | 8.51 s |
| High (0 dB) | 6.44 s | 6.37 s | 8.36 s |

최종 발표 자료에 기록된 단계별 평균 처리시간은 다음과 같습니다.

| Processing Stage | Average Latency |
|---|---:|
| STT | 1.76 s |
| Translation | 4.81 s |
| TTS | 1.03 s |
| Interleave + Auracast | 0.08 s |

번역 단계에서 상대적으로 긴 처리시간이 발생했으며, 향후 실시간 안내방송의 응답성을 개선하기 위한 주요 최적화 대상으로 확인했습니다.

환경별 지연시간과 단계별 평균은 원본 집계 조건이 보존되어 있지 않으므로 단순 합산하거나 동일한 측정 구간으로 해석하지 않습니다. 수신 기기의 실제 청취 시점까지 포함한 지연시간은 별도로 검증하지 못했습니다.

### 7.3 DNSMOS — TTS Audio Quality

Jetson에서 생성한 영어 TTS WAV 파일을 대상으로 음성 품질을 평가했습니다.

| Environment | OVER | SIG | BAK |
|---|---:|---:|---:|
| Clean | 3.40 | 3.61 | 4.16 |
| Medium (10 dB) | 3.40 | 3.62 | 4.14 |
| High (0 dB) | 3.39 | 3.61 | 4.15 |

- OVER: 전체 음성 품질
- SIG: 음성 신호 품질
- BAK: 배경 소음 품질

DNSMOS 전체 품질 점수는 3.39~3.40 범위로, 시험한 입력 소음 조건에 따라 생성된 TTS 음성 품질이 크게 달라지지 않는 경향을 확인했습니다.

본 평가는 Auracast 송출 이전에 Jetson에서 생성된 영어 TTS 음성을 대상으로 수행했습니다. 무선 전송 이후 수신 음질을 평가한 결과는 아닙니다.

### 7.4 Evaluation Code

`bridgecast_cida_batch.py`는 소음 환경별 한국어 WAV 파일을 일괄 처리하는 시험평가 보조 코드입니다.

```text
cida_inputs/
├── quiet/
├── medium/
└── noisy/
```

각 입력 음성에 대해 다음 항목을 기록합니다.

- 한국어 STT 결과
- 영어 번역 결과
- 생성된 영어 TTS 파일
- STT 처리시간
- 번역 처리시간
- TTS 처리시간
- 전체 AI 처리시간
- 성공 여부 및 오류 내용

실행 결과는 `cida_batch_results.csv`로 저장됩니다.

해당 스크립트는 정류장명 등 고유명사를 보호한 NLLB 번역 경로를 사용하며, 최종 웹 데모의 규칙 기반 우선 번역 경로와는 구분됩니다.

현재 저장소에는 원본 시험 음성과 전체 측정 결과 파일이 포함되어 있지 않으므로, 발표 자료에 기록된 성능 수치를 동일한 조건에서 재현하거나 독립적으로 검증하기에는 한계가 있습니다.

---

## 8. 핵심 성과 및 기술적 차별점

| Feature | Description |
|---|---|
| Edge AI | Jetson에서 음성 인식·번역·합성 처리 |
| Hybrid Translation | 공공교통 규칙 기반 번역과 NLLB-200 결합 |
| Model Optimization | CTranslate2 INT8 번역 모델 적용 |
| Persistent Model Loading | 모델 사전 로딩을 통한 반복 초기화 방지 |
| Audio Processing | 48 kHz Stereo PCM 기반 언어별 오디오 구성 |
| Auracast | KOR·ENG 방송 분리 및 개인 수신 |
| Noise Evaluation | 소음 조건별 핵심정보 전달 정확도 비교 |
| Latency Evaluation | 처리 단계별 지연시간 측정 및 병목 분석 |
| Audio Quality Evaluation | DNSMOS 기반 TTS 음성 품질 평가 |
| Web Monitoring | 음성 처리 상태, 결과 및 시간 모니터링 |

BridgeCast는 AI 모델의 개별 기능 구현에 그치지 않고 음성 입력, 언어 처리, 임베디드 하드웨어, 무선 방송 및 사용자 인터페이스를 하나의 시스템으로 통합했다는 점에서 차별성을 가집니다.

---

## 9. Technology Stack

| Category | Technology |
|---|---|
| Edge Device | NVIDIA Jetson Orin Nano |
| OS | Ubuntu 20.04 |
| GPU Environment | NVIDIA JetPack · CUDA 11.4 |
| Language | Python 3 |
| Speech Recognition | Whisper.cpp |
| Voice Activity Detection | Silero VAD |
| Translation | NLLB-200 · CTranslate2 INT8 |
| Text-to-Speech | Piper TTS |
| Audio Processing | NumPy · SciPy · ALSA · PCM |
| Wireless Audio | nRF5340 Audio DK · Bluetooth LE Audio · Auracast |
| Communication | USB Audio · UART |
| Web Framework | Flask |
| Evaluation | CIDA · Latency · DNSMOS |

운영체제와 CUDA 버전은 기존 Jetson 실행 환경 기록을 기준으로 작성했습니다.

---

## 10. Repository Structure

```text
BridgeCast/
├── README.md
├── final.py
├── bridgecast_demo_final.py
├── bus_rules.py
├── make_broadcast.py
├── make_interleaved_audio.py
├── bridgecast_cida_batch.py
│
├── static/
│   └── Image.png
│
└── docs/
    └── ORIGINAL_README.txt
```

| File | Description |
|---|---|
| final.py | 최종 Flask 웹 실행 및 시스템 제어 |
| bridgecast_demo_final.py | STT, VAD, 번역, TTS 및 오디오 처리 핵심 엔진 |
| bus_rules.py | 공공교통 안내방송 특화 규칙 기반 번역 |
| make_broadcast.py | nRF5340 UART 방송 설정 참고 코드 |
| make_interleaved_audio.py | 한국어·영어 오디오 채널 구성 보조 코드 |
| bridgecast_cida_batch.py | 소음 환경별 일괄 처리 및 성능 측정 보조 코드 |
| static/Image.png | 최종 웹 UI 이미지 |
| docs/ORIGINAL_README.txt | 기존 실행 환경 및 모델 구성 기록 |

---

## 11. Execution

기존 Jetson 시연 환경의 최종 실행 명령어는 다음과 같습니다.

```bash
python3 final.py
```

Flask Web UI는 다음 주소에서 접속하도록 구성되어 있습니다.

```text
http://<JETSON_IP>:5000/
```

### Required Models and Dependencies

실제 시스템 실행에는 다음 모델 및 외부 실행 환경이 필요합니다.

```text
models/
├── ggml-small.bin
└── nllb_600m_ct2_int8/

whisper.cpp/
└── build/bin/whisper-server

piper_linux/
└── piper/piper

piper_models/
├── en_US-lessac-medium.onnx
└── en_US-lessac-medium.onnx.json
```

주요 Python 의존성은 Flask, NumPy, SciPy, PyTorch, Transformers, CTranslate2, Silero VAD 및 PySerial입니다.

마이크 입력 장치와 nRF5340 출력 장치는 실제 하드웨어 환경에 맞게 설정해야 합니다.

상세 모델 경로 및 기존 실행 환경은 [ORIGINAL_README.txt](docs/ORIGINAL_README.txt)를 참고하십시오.

---

## 12. Applications

BridgeCast는 음성 안내가 중요한 다양한 공공환경에 적용할 수 있는 접근성 시스템을 지향합니다.

| Application | Use Case |
|---|---|
| Bus | 정류장 변경, 우회 운행, 도착 지연 안내 |
| Subway | 운행 변경, 열차 지연, 환승 안내 |
| Airport | 탑승구 변경, 항공편 및 긴급 안내 |
| Hospital | 진료 순서 호출 및 검사실 이동 안내 |
| Public Facilities | 시설 이용 안내 및 긴급방송 |

기존 안내방송 시스템 전체를 교체하기보다는 Edge AI 처리 장치와 개인 오디오 송출 장치를 추가하여 안내 접근성을 개선하는 방향으로 확장할 수 있습니다.

---

## 13. Future Work

- 소음 환경에서의 음성 인식 및 핵심정보 전달 정확도 개선
- 번역 모델 최적화를 통한 처리 지연시간 단축
- 연속 음성 입력 기반 실시간 처리 안정화
- 중국어·일본어 등 지원 언어 확대
- QR 및 Wi-Fi 기반 이용자별 실시간 자막 서비스
- Auracast 지원 보청기 및 다양한 수신 기기 호환성 검증
- 무선 송출 이후 수신 음질 및 종단 지연시간 측정
- 실제 공공교통 환경에서의 장시간 운용 및 안정성 시험

---

## 14. Project Scope and Limitations

본 저장소는 제13회 창의융합역량 경진대회 BridgeCast 프로젝트의 최종 구현 소스코드와 주요 시험평가 보조 코드를 보존하기 위한 목적으로 정리했습니다.

최종 웹 데모의 실제 구현 언어는 한국어와 영어입니다. QR 기반 이용자별 자막 접속, 추가 언어 방송 및 보청기 직접 연동은 향후 확장 대상으로 구분합니다.

AI 모델 및 가중치, 외부 빌드 파일, 가상환경, nRF5340 펌웨어 소스, 원본 시험 음성 및 측정 결과 파일은 포함하지 않았습니다.

따라서 본 저장소만으로 전체 하드웨어 시스템을 즉시 실행하거나 발표 당시의 모든 시험 결과를 재현할 수는 없습니다.

외부 모델 및 라이브러리는 각각의 라이선스 정책을 따릅니다.

---

**BridgeCast — Bridging Language and Accessibility through Edge AI and Auracast.**
