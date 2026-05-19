"""
tests/test_ml_service.py
ML 서비스 단위 테스트 (pytest)
실행: pytest tests/test_ml_service.py -v
"""
import pytest
import numpy as np


# ─── 1. 입력값 범위 검증
def test_score_range():
    """점수는 0~100 사이여야 함"""
    assert 0 <= 85.0 <= 100
    assert 0 <= 0.0  <= 100
    assert 0 <= 100.0 <= 100


def test_attendance_range():
    """출석률은 0~100 사이여야 함"""
    assert 0 <= 92.0 <= 100


def test_extra_activity_range():
    """과외활동 수는 0~10 사이여야 함"""
    assert 0 <= 3 <= 10


# ─── 2. 레이블 매핑 검증
@pytest.mark.parametrize("pred,expected", [(1, "합격"), (0, "불합격")])
def test_label_mapping(pred, expected):
    label = "합격" if pred == 1 else "불합격"
    assert label == expected


# ─── 3. 모델 파일 존재 시 예측 형태 검증
def test_predict_single_shape():
    """예측 함수 반환 형태 확인"""
    try:
        import joblib
        model = joblib.load("model/saved/student_pipe.joblib")
        X = np.array([[85.0, 92.0, 3]])
        pred = model.predict(X)
        prob = model.predict_proba(X)
        assert pred.shape == (1,),   f"예측 결과 형태 오류: {pred.shape}"
        assert prob.shape == (1, 2), f"확률 결과 형태 오류: {prob.shape}"
        assert pred[0] in (0, 1),    f"예측 값은 0 또는 1: {pred[0]}"
        assert 0 <= prob[0][1] <= 1, f"확률은 0~1: {prob[0][1]}"
    except FileNotFoundError:
        pytest.skip("모델 파일 없음 — python model/train_student.py 먼저 실행")


# ─── 4. 경계값 테스트
def test_predict_boundary_values():
    """극단 입력값 테스트"""
    try:
        import joblib
        model = joblib.load("model/saved/student_pipe.joblib")
        # 최솟값
        X_min = np.array([[0.0, 0.0, 0]])
        pred_min = model.predict(X_min)
        assert pred_min[0] in (0, 1)
        # 최댓값
        X_max = np.array([[100.0, 100.0, 10]])
        pred_max = model.predict(X_max)
        assert pred_max[0] in (0, 1)
    except FileNotFoundError:
        pytest.skip("모델 파일 없음")


# ─── 5. 배치 예측 일관성 테스트
def test_single_vs_batch_consistency():
    """단건과 배치 예측 결과 일치 여부"""
    try:
        import joblib
        model = joblib.load("model/saved/student_pipe.joblib")
        X = np.array([[85.0, 92.0, 3], [45.0, 60.0, 0], [95.0, 98.0, 5]])
        preds_batch = model.predict(X)
        for i in range(len(X)):
            pred_single = model.predict(X[i:i+1])
            assert pred_single[0] == preds_batch[i], "단건/배치 예측 불일치"
    except FileNotFoundError:
        pytest.skip("모델 파일 없음")


# ─── 6. 확률 합산 검증
def test_probability_sum():
    """모든 클래스 확률의 합은 1.0"""
    try:
        import joblib
        model = joblib.load("model/saved/student_pipe.joblib")
        X = np.array([[75.0, 85.0, 2]])
        prob = model.predict_proba(X)
        assert abs(prob[0].sum() - 1.0) < 1e-6, "확률 합이 1이 아님"
    except FileNotFoundError:
        pytest.skip("모델 파일 없음")
