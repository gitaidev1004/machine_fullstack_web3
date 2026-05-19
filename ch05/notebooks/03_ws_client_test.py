"""
notebooks/03_ws_client_test.py
WebSocket 스트리밍 이상 탐지 클라이언트 테스트

실행 전 준비:
    uvicorn api.main:app --reload --port 8000

실행:
    python notebooks/03_ws_client_test.py

동작:
    - 정상 센서 데이터 5건 전송
    - 이상 센서 데이터 3건 전송
    - 탐지 결과 출력
"""

import asyncio
import json
import random

try:
    import websockets
    WS_AVAILABLE = True
except ImportError:
    WS_AVAILABLE = False
    print('[오류] websockets 패키지가 없습니다.')
    print('설치: pip install websockets')


WS_URL    = 'ws://localhost:8000/api/v1/ws/detect'
DEVICE_ID = 'TEST_DEVICE_001'

# ── 테스트용 센서 데이터
NORMAL_SAMPLES = [
    {'temp': 50.2, 'pressure': 59.8, 'vibration': 39.5, 'current': 68.2, 'voltage': 54.1},
    {'temp': 53.1, 'pressure': 62.4, 'vibration': 41.3, 'current': 71.8, 'voltage': 57.3},
    {'temp': 48.9, 'pressure': 58.6, 'vibration': 38.2, 'current': 66.5, 'voltage': 52.8},
    {'temp': 51.7, 'pressure': 61.0, 'vibration': 40.8, 'current': 70.3, 'voltage': 55.9},
    {'temp': 52.3, 'pressure': 60.5, 'vibration': 39.9, 'current': 69.7, 'voltage': 56.4},
]

ANOMALY_SAMPLES = [
    {'temp': 118.5, 'pressure': 132.0, 'vibration': 101.2, 'current': 148.3, 'voltage': 118.7},
    {'temp': 95.3,  'pressure': 108.7, 'vibration': 87.6,  'current': 122.1, 'voltage': 98.4},
    {'temp': 105.8, 'pressure': 121.4, 'vibration': 94.3,  'current': 135.7, 'voltage': 108.2},
]


async def run_ws_test():
    """WebSocket 연결 및 이상 탐지 테스트 실행"""
    if not WS_AVAILABLE:
        return

    uri = f'{WS_URL}/{DEVICE_ID}'
    print(f'WebSocket 연결 중: {uri}\n')

    try:
        async with websockets.connect(uri) as ws:
            print('=' * 60)
            print('정상 센서 데이터 전송 (5건)')
            print('=' * 60)

            for i, sample in enumerate(NORMAL_SAMPLES, 1):
                await ws.send(json.dumps(sample))
                response = json.loads(await ws.recv())
                status = '🔴 이상' if response.get('is_anomaly') else '🟢 정상'
                print(
                    f'[{i}] {status} | '
                    f'AE={response.get("ae_score", 0):.4f} | '
                    f'Severity={response.get("severity", "-")}'
                )
                # 이상 탐지 시 추가 ALERT 메시지 수신
                if response.get('is_anomaly'):
                    alert = json.loads(await ws.recv())
                    print(f'    ⚠️  ALERT: {alert.get("message", "")}')
                await asyncio.sleep(0.3)

            print()
            print('=' * 60)
            print('이상 센서 데이터 전송 (3건)')
            print('=' * 60)

            for i, sample in enumerate(ANOMALY_SAMPLES, 1):
                await ws.send(json.dumps(sample))
                response = json.loads(await ws.recv())
                status = '🔴 이상' if response.get('is_anomaly') else '🟢 정상'
                print(
                    f'[{i}] {status} | '
                    f'AE={response.get("ae_score", 0):.4f} | '
                    f'Severity={response.get("severity", "-")}'
                )
                if response.get('is_anomaly'):
                    alert = json.loads(await ws.recv())
                    print(f'    ⚠️  ALERT: {alert.get("message", "")}')
                await asyncio.sleep(0.3)

            print('\nWebSocket 테스트 완료!')

    except ConnectionRefusedError:
        print('[오류] 서버에 연결할 수 없습니다.')
        print('먼저 다음 명령으로 서버를 실행하세요:')
        print('  uvicorn api.main:app --reload --port 8000')
    except Exception as e:
        print(f'[오류] {e}')


if __name__ == '__main__':
    asyncio.run(run_ws_test())
