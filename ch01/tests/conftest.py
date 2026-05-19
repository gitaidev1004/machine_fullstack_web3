"""
tests/conftest.py
pytest 공통 픽스처 및 설정
"""
import pytest
import sys
import os

# ─── 프로젝트 루트를 sys.path에 추가
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(scope="session")
def sample_student_data():
    """테스트용 학생 데이터 픽스처"""
    return [
        {"score": 90.0, "attendance": 95.0, "extra_activity": 4, "expected_pass": 1},
        {"score": 85.0, "attendance": 88.0, "extra_activity": 3, "expected_pass": 1},
        {"score": 40.0, "attendance": 55.0, "extra_activity": 0, "expected_pass": 0},
        {"score": 30.0, "attendance": 45.0, "extra_activity": 0, "expected_pass": 0},
    ]


@pytest.fixture(scope="session")
def loaded_model():
    """학습된 모델 픽스처"""
    try:
        import joblib
        model = joblib.load("model/saved/student_pipe.joblib")
        return model
    except FileNotFoundError:
        pytest.skip("모델 파일 없음 — python model/train_student.py 먼저 실행")
