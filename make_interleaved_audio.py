import sounddevice as sd
import soundfile as sf
import numpy as np
import librosa
import time


def make_and_play_stereo_wav(
    L_file,
    L_audio,
    L_vol,
    R_file,
    R_audio,
    R_vol,
    SR,
    play=True,
    output_file=None
):
    '''
    Parameters
    ----------
    L_file : str
        Left 채널에 사용할 WAV 파일 경로
        예) 한국어 음성 파일

    L_vol : float
        Left 채널 볼륨 배율
        1.0  = 원본 볼륨
        2.0  = 2배 증폭
        0.5  = 절반 볼륨

    R_file : str
        Right 채널에 사용할 WAV 파일 경로
        예) 영어 음성 파일

    R_vol : float
        Right 채널 볼륨 배율
        1.0  = 원본 볼륨
        2.0  = 2배 증폭
        0.5  = 절반 볼륨

    SR : int
        출력 WAV의 목표 샘플레이트
        입력 파일의 샘플레이트가 다르면 자동 변환됨
        예) 48000 = 48kHz

    output_file : str or None, optional
        생성된 Stereo WAV 저장 경로
        None이면 파일 저장하지 않음
        예) "kor_eng_stereo.wav"

    Returns
    -------
    stereo : numpy.ndarray
        생성된 Stereo 오디오 데이터
        shape = (samples, 2)

        Channel 0 (Left)  : L_file 음성
        Channel 1 (Right) : R_file 음성

    processing_time : 
    '''

    start_time = time.perf_counter()
    
    if L_file is not None:
        # WAV 읽기
        L, sr_L = sf.read(L_file)
        
    if R_file is not None:
        R, sr_R = sf.read(R_file)

    if L_audio is not None:
        L = L_audio
        sr_L = SR

    if R_audio is not None:
        R = R_audio
        sr_R = SR


    # mono 변환
    if L.ndim > 1:
        L = L[:, 0]

    if R.ndim > 1:
        R = R[:, 0]


    print("before")
    print("LEFT  sr:", sr_L)
    print("RIGHT sr:", sr_R)


    # 샘플레이트 변환
    if sr_L != SR:
        print(f"Resampling LEFT {sr_L}Hz -> {SR}Hz")

        L = librosa.resample(
            L,
            orig_sr=sr_L,
            target_sr=SR
        )


    if sr_R != SR:
        print(f"Resampling RIGHT {sr_R}Hz -> {SR}Hz")

        R = librosa.resample(
            R,
            orig_sr=sr_R,
            target_sr=SR
        )


    # 볼륨 조절
    L = L * L_vol
    R = R * R_vol


    # clipping 방지
    L = np.clip(L, -1.0, 1.0)
    R = np.clip(R, -1.0, 1.0)


    # 길이 맞추기
    length = max(
        len(L),
        len(R)
    )

    L = np.pad(
        L,
        (0, length - len(L))
    )

    R = np.pad(
        R,
        (0, length - len(R))
    )


    # Stereo 생성
    # L = 한국어
    # R = 영어
    stereo = np.stack(
        [
            L,
            R
        ],
        axis=1
    )

    if play:
        # 재생 장치 확인
        print(sd.query_devices())

        sd.play(
            stereo,
            samplerate=SR,
        )

        sd.wait()

    print("stereo shape:", stereo.shape)


    # 저장 (output_file 지정했을 때만)
    if output_file is not None:
        sf.write(
            output_file,
            stereo.astype(np.float32),
            SR,
            subtype="PCM_16"
        )

        print(f"saved: {output_file}")
    else:
        print("save skipped")
    
    end_time = time.perf_counter()
    processing_time = end_time - start_time

    print(f"processing time: {processing_time:.3f} sec")
    
    

    return stereo, processing_time


# 사용 예
if __name__ == "__main__":

    # 한국어(Left) + 영어(Right) Stereo WAV 생성
    stereo, processing_time = make_and_play_stereo_wav(
        L_file="test_audio/input1.wav",              # Left 파일: 한국어 / 미사용 시: None
        L_audio=None,                     # Left 오디오: 한국어 / 미사용 시: None
        L_vol=1.0,                       # Left 파일 볼륨 조절: 10.0배

        R_file="output_input1_en.wav",    # Right 파일: 영어 / 미사용 시: None
        R_audio=None,                     # Right 오디오: 영어 / 미사용 시: None
        R_vol=3.0,                        # Right 파일 볼륨 조절: 1.0배

        SR=48000,                         # SampleRate: 48000[Hz]

        play = True,                      # 재생여부: True
        output_file="kor_eng_stereo.wav"  # 저장파일 / None일 시 저장 안 함
    )