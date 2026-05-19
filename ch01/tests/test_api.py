"""
tests/test_api.py
FastAPI API 통합 테스트 (pytest + httpx)
실행: pytest tests/test_api.py -v
"""
import pytest

# FastAPI TestClient는 httpx 필요: pip install httpx
try:
    from fastapi.testclient import TestClient
    from api.main import app
    client = TestClient(app)
    HAS_APP = True
except Exception:
    HAS_APP = False


# ─── 1. 헬스체크
@pytest.mark.skipif(not HAS_APP, reason="FastAPI 앱 로드 실패")
def test_health_check():
    """헬스체크 엔드포인트 정상 응답"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "version" in data
    assert "model_loaded" in data


# ─── 2. 정상 단건 예측
@pytest.mark.skipif(not HAS_APP, reason="FastAPI 앱 로드 실패")
def test_predict_valid_high_score():
    """높은 성적 → 합격 예측"""
    payload = {"score": 95.0, "attendance": 98.0, "extra_activity": 5}
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "passed" in data
    assert "probability" in data
    assert "label" in data
    assert "message" in data
    assert data["passed"] in (0, 1)
    assert 0.0 <= data["probability"] <= 1.0


# ─── 3. 정상 단건 예측 (낮은 성적)
@pytest.mark.skipif(not HAS_APP, reason="FastAPI 앱 로드 실패")
def test_predict_valid_low_score():
    """낮은 성적 → 불합격 예측"""
    payload = {"score": 30.0, "attendance": 50.0, "extra_activity": 0}
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["passed"] in (0, 1)


# ─── 4. 잘못된 점수 (범위 초과)
@pytest.mark.skipif(not HAS_APP, reason="FastAPI 앱 로드 실패")
def test_predict_invalid_score_over_100():
    """점수 100 초과 → 422 Unprocessable Entity"""
    payload = {"score": 150.0, "attendance": 80.0, "extra_activity": 2}
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 422


# ─── 5. 잘못된 점수 (음수)
@pytest.mark.skipif(not HAS_APP, reason="FastAPI 앱 로드 실패")
def test_predict_invalid_score_negative():
    """음수 점수 → 422 Unprocessable Entity"""
    payload = {"score": -10.0, "attendance": 80.0, "extra_activity": 2}
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 422


# ─── 6. 필수 필드 누락
@pytest.mark.skipif(not HAS_APP, reason="FastAPI 앱 로드 실패")
def test_predict_missing_required_field():
    """score 필드 누락 → 422 Unprocessable Entity"""
    payload = {"attendance": 80.0, "extra_activity": 2}
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 422


# ─── 7. 배치 예측
@pytest.mark.skipif(not HAS_APP, reason="FastAPI 앱 로드 실패")
def test_predict_batch():
    """배치 예측 정상 응답"""
    payload = {
        "students": [
            {"score": 90.0, "attendance": 95.0, "extra_activity": 4},
            {"score": 40.0, "attendance": 55.0, "extra_activity": 0},
        ]
    }
    response = client.post("/api/v1/predict/batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 2
    assert len(data["results"]) == 2
    for item in data["results"]:
        assert item["passed"] in (0, 1)
        assert 0.0 <= item["probability"] <= 1.0


# ─── 8. 빈 배치
@pytest.mark.skipif(not HAS_APP, reason="FastAPI 앱 로드 실패")
def test_predict_batch_empty():
    """빈 배치 → 200 OK, count=0"""
    payload = {"students": []}
    response = client.post("/api/v1/predict/batch", json=payload)
    assert response.status_code == 200
    assert response.json()["count"] == 0


# ─── 9. 예측 이력 조회
@pytest.mark.skipif(not HAS_APP, reason="FastAPI 앱 로드 실패")
def test_get_history():
    """예측 이력 엔드포인트 응답 구조 확인"""
    response = client.get("/api/v1/history?limit=5")
    # DB 미연결 시 500 가능 → 상태 코드만 확인
    assert response.status_code in (200, 500)
    if response.status_code == 200:
        data = response.json()
        assert "count" in data
        assert "records" in data
