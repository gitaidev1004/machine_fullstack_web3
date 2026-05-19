"""
notebooks/04_api_test.py
REST API 엔드포인트 통합 테스트 스크립트

실행 전 준비:
    uvicorn api.main:app --reload --port 8000

실행:
    python notebooks/04_api_test.py

테스트 항목:
    1. GET  /api/v1/health           - 서비스 상태
    2. POST /api/v1/detect           - 단일 탐지 (정상)
    3. POST /api/v1/detect           - 단일 탐지 (이상)
    4. POST /api/v1/detect/batch-list - 배치 탐지
    5. GET  /api/v1/anomalies        - 이력 조회
    6. GET  /api/v1/anomalies/stats  - 장치별 통계
    7. GET  /api/v1/anomalies/trend  - 시간대별 추이
"""

import json

try:
    import requests
    REQ_AVAILABLE = True
except ImportError:
    REQ_AVAILABLE = False
    print('[오류] requests 패키지가 없습니다.')
    print('설치: pip install requests')

BASE_URL = 'http://localhost:8000/api/v1'


def print_result(title: str, response):
    """응답 결과 출력 헬퍼"""
    print(f'\n{"─" * 55}')
    print(f'  {title}')
    print(f'  Status: {response.status_code}')
    try:
        data = response.json()
        print(json.dumps(data, ensure_ascii=False, indent=2)[:600])
        if len(json.dumps(data)) > 600:
            print('  ... (이하 생략)')
    except Exception:
        print(response.text[:300])


def test_all():
    if not REQ_AVAILABLE:
        return

    print('=' * 55)
    print('  이상 탐지 API 통합 테스트')
    print('=' * 55)

    # ── 1. 서비스 상태
    r = requests.get(f'{BASE_URL}/health')
    print_result('1. GET /health - 서비스 상태', r)

    # ── 2. 단일 탐지 (정상 범위)
    normal_payload = {
        'device_id':  'DEVICE_NORMAL',
        'temp':       52.3,
        'pressure':   61.8,
        'vibration':  40.1,
        'current':    72.4,
        'voltage':    56.9,
    }
    r = requests.post(f'{BASE_URL}/detect', json=normal_payload)
    print_result('2. POST /detect - 정상 데이터', r)

    # ── 3. 단일 탐지 (이상 범위)
    anomaly_payload = {
        'device_id':  'DEVICE_ANOMALY',
        'temp':       115.7,
        'pressure':   128.3,
        'vibration':  98.5,
        'current':    145.2,
        'voltage':    112.8,
    }
    r = requests.post(f'{BASE_URL}/detect', json=anomaly_payload)
    print_result('3. POST /detect - 이상 데이터', r)

    # ── 4. 배치 탐지
    batch_payload = {
        'device_id': 'DEVICE_BATCH',
        'data': [
            {'device_id':'DEVICE_BATCH','temp':50.1,'pressure':60.2,
             'vibration':39.8,'current':69.1,'voltage':55.0},
            {'device_id':'DEVICE_BATCH','temp':110.5,'pressure':125.0,
             'vibration':92.3,'current':138.7,'voltage':105.4},
            {'device_id':'DEVICE_BATCH','temp':51.8,'pressure':62.3,
             'vibration':41.0,'current':71.5,'voltage':57.2},
        ]
    }
    r = requests.post(f'{BASE_URL}/detect/batch-list', json=batch_payload)
    print_result('4. POST /detect/batch-list - 배치 탐지 (3건)', r)

    # ── 5. 이력 조회
    r = requests.get(f'{BASE_URL}/anomalies?limit=5')
    print_result('5. GET /anomalies - 이력 조회 (최근 5건)', r)

    # ── 6. 이상 건만 조회
    r = requests.get(f'{BASE_URL}/anomalies?only_anomaly=true&limit=5')
    print_result('6. GET /anomalies?only_anomaly=true - 이상 건만', r)

    # ── 7. 장치별 통계
    r = requests.get(f'{BASE_URL}/anomalies/stats')
    print_result('7. GET /anomalies/stats - 장치별 통계', r)

    # ── 8. 시간대별 추이
    r = requests.get(f'{BASE_URL}/anomalies/trend')
    print_result('8. GET /anomalies/trend - 시간대별 이상 추이', r)

    print('\n' + '=' * 55)
    print('  모든 테스트 완료!')
    print('=' * 55)


if __name__ == '__main__':
    try:
        test_all()
    except requests.exceptions.ConnectionError:
        print('\n[오류] 서버에 연결할 수 없습니다.')
        print('먼저 다음 명령으로 서버를 실행하세요:')
        print('  uvicorn api.main:app --reload --port 8000')
