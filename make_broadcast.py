import serial # pip3 install pyserial
import time


try:
    ser = serial.Serial("/dev/ttyACM0",   # Jetson UART 포트 ls /dev/ttyACM* 또는 ls /dev/ttyUSB* 검색 후 ex)/dev/ttyACM0 사용
                        baudrate=115200,
                        timeout=1)

    if ser.is_open:
        print("nRF5340 Audio DK에 연결되었습니다.")

except serial.SerialException as e:
    print("연결 실패:", e)

commands = [
    'nac preset 48_4_2 0',
    'nac preset 48_4_2 1',
    'nac num_bises 1 0 0',
    'nac num_bises 1 1 0',
    'nac program_info "BridgeCast" 0 0',
    'nac program_info "BridgeCast" 1 0',
    'nac broadcast_name "KOR                  " 0',
    'nac broadcast_name "ENG                  " 1',
    'nac start'
]

for cmd in commands:
    print("Send:", cmd)
    ser.write((cmd + "\r\n").encode())   # 줄 끝 문자 중요
    time.sleep(1)

ser.close()
