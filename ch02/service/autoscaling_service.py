import numpy as np
from dataclasses import dataclass
from typing import List


@dataclass
class ScalingDecision:
    action:        str   # 'scale_up' / 'scale_down' / 'hold'
    current_count: int
    target_count:  int
    reason:        str


class AutoScalingService:
    """예측 기반 서버 Auto-scaling 의사결정 서비스"""

    VISITORS_PER_SERVER = 500    # 서버 1대당 처리 가능 방문자 수
    MIN_SERVERS         = 2      # 최소 서버 수
    MAX_SERVERS         = 20     # 최대 서버 수
    SCALE_UP_BUFFER     = 1.2    # 예측값의 120%로 서버 확보

    def decide(
        self,
        current_servers:    int,
        predicted_visitors: List[float],
    ) -> ScalingDecision:
        """다음 1시간 최대 트래픽 기준 스케일링 결정"""
        peak_pred = max(predicted_visitors[:1]) * self.SCALE_UP_BUFFER
        required  = int(np.ceil(
            peak_pred / self.VISITORS_PER_SERVER))
        required  = max(self.MIN_SERVERS,
                        min(self.MAX_SERVERS, required))

        if required > current_servers:
            action = 'scale_up'
            reason = (f'예측 피크 {peak_pred:.0f}명 → '
                      f'{required}대 필요 (현재 {current_servers}대)')
        elif required < current_servers - 1:
            action = 'scale_down'
            reason = (f'예측 트래픽 감소 → '
                      f'{required}대로 축소 (현재 {current_servers}대)')
        else:
            action = 'hold'
            reason = f'현재 {current_servers}대 유지'

        return ScalingDecision(
            action        = action,
            current_count = current_servers,
            target_count  = required,
            reason        = reason,
        )


if __name__ == '__main__':
    svc = AutoScalingService()
    decision = svc.decide(
        current_servers    = 4,
        predicted_visitors = [650, 700, 800, 600],
    )
    print(f'결정: {decision.action}')
    print(f'이유: {decision.reason}')
    print(f'목표 서버 수: {decision.target_count}')
