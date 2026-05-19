import numpy as np


def ts_metrics(y_true: np.ndarray,
               y_pred: np.ndarray,
               y_naive: np.ndarray = None) -> dict:
    """시계열 예측 평가 지표 일괄 계산"""
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    eps    = 1e-9

    mae   = np.mean(np.abs(y_true - y_pred))
    rmse  = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mape  = np.mean(np.abs(
        (y_true - y_pred) / (np.abs(y_true) + eps))) * 100
    smape = np.mean(
        2 * np.abs(y_true - y_pred)
        / (np.abs(y_true) + np.abs(y_pred) + eps)) * 100

    metrics = {
        'MAE':   round(mae,   2),
        'RMSE':  round(rmse,  2),
        'MAPE':  round(mape,  2),
        'SMAPE': round(smape, 2),
    }

    # MASE: 순진 예측(1기 전 값) 대비 상대 오차
    if y_naive is not None:
        mae_naive = np.mean(np.abs(y_true - y_naive)) + eps
        metrics['MASE'] = round(mae / mae_naive, 3)

    return metrics


if __name__ == '__main__':
    y_true  = np.array([100, 120, 110, 130, 115])
    y_pred  = np.array([105, 118, 112, 125, 120])
    y_naive = np.array([100, 100, 120, 110, 130])  # shift(1)
    result = ts_metrics(y_true, y_pred, y_naive)
    for k, v in result.items():
        print(f'{k:6s}: {v}')
