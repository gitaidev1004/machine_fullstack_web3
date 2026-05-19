"""
model/dqn_agent.py
Deep Q-Network (DQN) 에이전트 구현
- QNetwork  : Q 함수를 근사하는 3층 신경망
- ReplayBuffer : 경험 재생 버퍼
- DQNAgent  : ε-greedy 정책, 경험 저장, 네트워크 업데이트, 타깃 동기화
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
from typing import Tuple


# ── Q 네트워크 ──────────────────────────────────────
class QNetwork(nn.Module):
    """
    상태 벡터를 입력받아 각 행동의 Q값을 출력하는 심층 신경망.

    Args:
        state_dim  : 상태 벡터 차원 수
        action_dim : 행동 수 (출력 차원)
        hidden     : 은닉층 뉴런 수
    """

    def __init__(self, state_dim: int, action_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── 경험 재생 버퍼 ──────────────────────────────────
class ReplayBuffer:
    """
    (state, action, reward, next_state, done) 튜플을 저장하는 순환 버퍼.
    maxlen 초과 시 가장 오래된 경험이 자동으로 삭제됩니다.

    Args:
        capacity : 버퍼 최대 저장 용량
    """

    def __init__(self, capacity: int = 10_000):
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        state:      np.ndarray,
        action:     int,
        reward:     float,
        next_state: np.ndarray,
        done:       float,
    ) -> None:
        """경험 한 건을 버퍼에 추가합니다."""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple:
        """
        버퍼에서 batch_size개를 무작위 샘플링합니다.

        Returns:
            (states, actions, rewards, next_states, dones) 각각 numpy array
        """
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s_, d = zip(*batch)
        return (
            np.array(s,  dtype=np.float32),
            np.array(a,  dtype=np.int64),
            np.array(r,  dtype=np.float32),
            np.array(s_, dtype=np.float32),
            np.array(d,  dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


# ── DQN 에이전트 ────────────────────────────────────
class DQNAgent:
    """
    DQN 에이전트.
    - ε-greedy 정책으로 행동을 선택합니다.
    - 경험 재생 버퍼에서 미니배치를 샘플링해 Q 네트워크를 업데이트합니다.
    - target_update 스텝마다 타깃 네트워크를 동기화합니다.

    Args:
        state_dim     : 상태 벡터 차원
        action_dim    : 행동 수
        lr            : Adam 학습률
        gamma         : 할인율
        epsilon       : 초기 탐색률
        eps_decay     : 탐색률 감쇠 비율 (스텝마다 곱함)
        eps_min       : 최소 탐색률
        batch_size    : 미니배치 크기
        buffer_size   : 재생 버퍼 용량
        target_update : 타깃 네트워크 동기화 주기 (스텝 수)
        hidden        : Q 네트워크 은닉층 크기
    """

    def __init__(
        self,
        state_dim:     int,
        action_dim:    int,
        lr:            float = 1e-3,
        gamma:         float = 0.99,
        epsilon:       float = 1.0,
        eps_decay:     float = 0.995,
        eps_min:       float = 0.01,
        batch_size:    int   = 64,
        buffer_size:   int   = 10_000,
        target_update: int   = 10,
        hidden:        int   = 128,
    ):
        self.action_dim    = action_dim
        self.gamma         = gamma
        self.epsilon       = epsilon
        self.eps_decay     = eps_decay
        self.eps_min       = eps_min
        self.batch_size    = batch_size
        self.target_update = target_update
        self.step_count    = 0

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f'[DQNAgent] 디바이스: {self.device}')

        # Q 네트워크 & 타깃 네트워크
        self.q_net      = QNetwork(state_dim, action_dim, hidden).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim, hidden).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()  # 타깃 네트워크는 학습하지 않음

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.buffer    = ReplayBuffer(buffer_size)

    # ── 행동 선택 ─────────────────────────────────────
    def select_action(self, state: np.ndarray) -> int:
        """
        ε-greedy 정책으로 행동을 선택합니다.
        - ε 확률: 무작위 탐색
        - 1-ε 확률: Q값 최대 행동 선택
        """
        if np.random.rand() < self.epsilon:
            return random.randrange(self.action_dim)
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return self.q_net(state_t).argmax().item()

    # ── 네트워크 업데이트 ─────────────────────────────
    def update(self) -> float | None:
        """
        경험 재생 버퍼에서 미니배치를 샘플링해 Q 네트워크를 업데이트합니다.

        Returns:
            loss 값 (버퍼가 부족하면 None)
        """
        if len(self.buffer) < self.batch_size:
            return None

        s, a, r, s_, done = self.buffer.sample(self.batch_size)

        s    = torch.FloatTensor(s).to(self.device)
        a    = torch.LongTensor(a).to(self.device)
        r    = torch.FloatTensor(r).to(self.device)
        s_   = torch.FloatTensor(s_).to(self.device)
        done = torch.FloatTensor(done).to(self.device)

        # 현재 Q값: 실제로 선택한 행동의 Q값
        q_vals = self.q_net(s).gather(1, a.unsqueeze(1)).squeeze(1)

        # 타깃 Q값: R + γ * max_a' Q_target(s', a') * (1 - done)
        with torch.no_grad():
            next_q    = self.target_net(s_).max(1)[0]
            td_target = r + self.gamma * next_q * (1 - done)

        loss = nn.MSELoss()(q_vals, td_target)
        self.optimizer.zero_grad()
        loss.backward()
        # 그래디언트 클리핑 (학습 안정성)
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        # 탐색률 감쇠
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)

        # 타깃 네트워크 동기화
        self.step_count += 1
        if self.step_count % self.target_update == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        return loss.item()

    # ── 모델 저장/로드 ────────────────────────────────
    def save(self, path: str) -> None:
        """Q 네트워크 가중치를 파일로 저장합니다."""
        torch.save(self.q_net.state_dict(), path)
        print(f'✓ 모델 저장: {path}')

    def load(self, path: str) -> None:
        """저장된 가중치를 Q 네트워크와 타깃 네트워크에 로드합니다."""
        state_dict = torch.load(path, map_location=self.device)
        self.q_net.load_state_dict(state_dict)
        self.target_net.load_state_dict(state_dict)
        self.q_net.eval()
        self.target_net.eval()
        print(f'✓ 모델 로드: {path}')


# ── 단독 실행 테스트 ─────────────────────────────────
if __name__ == '__main__':
    agent = DQNAgent(state_dim=4, action_dim=2)
    dummy_state = np.random.randn(4).astype(np.float32)
    action = agent.select_action(dummy_state)
    print(f'선택된 행동: {action}  (ε={agent.epsilon:.3f})')

    # 임의 경험 삽입 후 업데이트 테스트
    for _ in range(100):
        s  = np.random.randn(4).astype(np.float32)
        a  = random.randint(0, 1)
        r  = float(np.random.randn())
        s_ = np.random.randn(4).astype(np.float32)
        agent.buffer.push(s, a, r, s_, 0.0)

    loss = agent.update()
    print(f'업데이트 loss: {loss:.6f}')
