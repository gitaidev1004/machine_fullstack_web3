"""
예측 API 통합 테스트
사전 조건: uvicorn api.main_v2:app --port 8000 실행 후 테스트
"""
import json
import requests

BASE_URL = 'http://localhost:8000'


def test_root():
    """루트 엔드포인트 확인"""
    r = requests.get(f'{BASE_URL}/')
    assert r.status_code == 200
    data = r.json()
    assert 'service' in data
    print(f'✓ Root: {data["service"]}')


def test_health():
    """서비스 상태 확인"""
    r = requests.get(f'{BASE_URL}/api/v2/forecast/health')
    assert r.status_code == 200
    data = r.json()
    print(f'✓ Health: {data}')


def test_sales_forecast():
    """매출 예측 API 테스트"""
    payload = {
        'periods':    7,
        'model_name': 'prophet',
        'include_ci': True,
    }
    r = requests.post(
        f'{BASE_URL}/api/v2/forecast/sales',
        json=payload,
    )
    assert r.status_code in (200, 503), (
        f'예상치 못한 상태코드: {r.status_code}')

    if r.status_code == 200:
        data = r.json()
        assert data['periods'] == 7
        assert len(data['forecast']) == 7
        print(f'✓ 매출 예측 {data["periods"]}일 반환')
        print(json.dumps(
            data['forecast'][:2],
            ensure_ascii=False, indent=2))
    else:
        print(f'⚠ 모델 미로드 (503): {r.json()["detail"]}')
        print('  → python service/sales_forecast_service.py 실행 후 재시도')


def test_retrain_trigger():
    """재학습 트리거 테스트"""
    r = requests.post(
        f'{BASE_URL}/api/v2/retrain',
        json={'model_name': 'prophet', 'days_history': 365},
    )
    assert r.status_code in (200, 409)
    print(f'✓ 재학습 요청: {r.json()}')


def test_retrain_status():
    """재학습 상태 확인"""
    r = requests.get(f'{BASE_URL}/api/v2/retrain/status')
    assert r.status_code == 200
    print(f'✓ 재학습 상태: {r.json()}')


if __name__ == '__main__':
    print('=== API 통합 테스트 시작 ===')
    print(f'대상 서버: {BASE_URL}')
    print()

    tests = [
        test_root,
        test_health,
        test_sales_forecast,
        test_retrain_trigger,
        test_retrain_status,
    ]

    passed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except AssertionError as e:
            print(f'✗ {t.__name__} FAILED: {e}')
        except requests.ConnectionError:
            print(f'✗ 서버에 연결할 수 없습니다: {BASE_URL}')
            print('  uvicorn api.main_v2:app --reload --port 8000 실행 확인')
            break
        print()

    print(f'=== {passed}/{len(tests)} 테스트 통과 ===')
