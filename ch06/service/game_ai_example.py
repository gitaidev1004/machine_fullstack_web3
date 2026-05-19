"""
service/game_ai_example.py
커스텀 4×4 격자 게임 환경 — 강화학습 환경 직접 구현 예제
DQNAgent를 사용하여 보물찾기 게임을 학습합니다.
실행: python service/game_ai_example.py
"""

import numpy as np
import os
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.dqn_agent import DQNAgent


# ── 커스텀 게임 환경 ─────────────────────────────────
class SimpleGridGame:
    """
    4×4 격자 보물찾기 게임.

    맵 구조:
    ┌──────────────────┐
    │ P  .  .  .      │
    │ .  X  .  .      │
    │ .  .  X  .      │
    │ X  .  .  G      │
    └──────────────────┘
    P: 플레이어 시작 (0,0)
    G: 목표 지점    (3,3)  보상 +10
    X: 함정         (1,1),(2,2),(3,0)  보상 -5
    .: 일반 격자    보상 -0.1 (이동 비용)
    시간 초과(30스텝): 보상 -1

    상태 벡터 (4차원):
        [플레이어_행/3, 플레이어_열/3, (목표_행-플레이어_행)/3, (목표_열-플레이어_열)/3]

    행동 (4가지):
        0: 위  1: 아래  2: 왼쪽  3: 오른쪽
    """

    GRID_SIZE  = 4
    MAX_STEPS  = 30
    STATE_DIM  = 4
    ACTION_DIM = 4

    def __init__(self):
        self.traps    = [[1, 1], [2, 2], [3, 0]]
        self.goal_pos = [3, 3]
        self.reset()

    def reset(self):
        self.player_pos = [0, 0]
        self.steps      = 0
        return self._get_state()

    def _get_state(self) -> np.ndarray:
        px, py = self.player_pos
        gx, gy = self.goal_pos
        return np.array(
            [px / (self.GRID_SIZE - 1),
             py / (self.GRID_SIZE - 1),
             (gx - px) / (self.GRID_SIZE - 1),
             (gy - py) / (self.GRID_SIZE - 1)],
            dtype=np.float32,
        )

    def step(self, action: int):
        """
        행동을 수행하고 (next_state, reward, done) 반환

        Args:
            action: 0=위, 1=아래, 2=왼쪽, 3=오른쪽

        Returns:
            next_state : np.ndarray
            reward     : float
            done       : bool
        """
        moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        dr, dc = moves[action]

        self.player_pos[0] = int(np.clip(
            self.player_pos[0] + dr, 0, self.GRID_SIZE - 1
        ))
        self.player_pos[1] = int(np.clip(
            self.player_pos[1] + dc, 0, self.GRID_SIZE - 1
        ))
        self.steps += 1

        # 목표 도달
        if self.player_pos == self.goal_pos:
            return self._get_state(), 10.0, True

        # 함정
        if self.player_pos in self.traps:
            return self._get_state(), -5.0, True

        # 시간 초과
        if self.steps >= self.MAX_STEPS:
            return self._get_state(), -1.0, True

        # 이동 비용
        return self._get_state(), -0.1, False

    def render(self) -> str:
        """현재 게임 상태를 문자열로 표현합니다."""
        symbols = {
            tuple(self.player_pos): 'P',
            tuple(self.goal_pos):   'G',
        }
        for t in self.traps:
            symbols[tuple(t)] = 'X'

        lines = ['┌' + '──' * self.GRID_SIZE + '┐']
        for r in range(self.GRID_SIZE):
            row = '│'
            for c in range(self.GRID_SIZE):
                row += symbols.get((r, c), '.') + ' '
            lines.append(row + '│')
        lines.append('└' + '──' * self.GRID_SIZE + '┘')
        return '\n'.join(lines)


# ── 학습 ────────────────────────────────────────────
def train_grid_game(episodes: int = 2000) -> DQNAgent:
    env = SimpleGridGame()
    agent = DQNAgent(
        state_dim=SimpleGridGame.STATE_DIM,
        action_dim=SimpleGridGame.ACTION_DIM,
        lr=1e-3,
        gamma=0.95,
        epsilon=1.0,
        eps_decay=0.995,
        eps_min=0.01,
        batch_size=32,
        buffer_size=5_000,
        target_update=10,
        hidden=64,
    )

    rewards    = []
    successes  = []

    for ep in range(1, episodes + 1):
        state   = env.reset()
        total_r = 0.0
        success = False

        for _ in range(SimpleGridGame.MAX_STEPS):
            action = agent.select_action(state)
            next_state, reward, done = env.step(action)

            agent.buffer.push(state, action, reward, next_state, float(done))
            agent.update()

            state    = next_state
            total_r += reward

            if done:
                success = (reward == 10.0)
                break

        rewards.append(total_r)
        successes.append(float(success))

        if ep % 200 == 0:
            avg_r  = np.mean(rewards[-200:])
            avg_s  = np.mean(successes[-200:])
            print(
                f'Episode {ep:4d} | '
                f'Avg Reward: {avg_r:6.2f} | '
                f'성공률: {avg_s:.1%} | '
                f'ε: {agent.epsilon:.3f}'
            )

    return agent, rewards, successes


# ── 메인 ────────────────────────────────────────────
if __name__ == '__main__':
    print('=== 4×4 격자 게임 강화학습 ===')

    env = SimpleGridGame()
    print('\n초기 게임 맵:')
    print(env.render())

    agent, rewards, successes = train_grid_game(episodes=2000)

    # 학습 결과 시각화
    os.makedirs('notebooks', exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    window   = 100
    sm_r     = np.convolve(rewards,   np.ones(window)/window, mode='valid')
    sm_s     = np.convolve(successes, np.ones(window)/window, mode='valid')

    axes[0].plot(sm_r,  color='steelblue', linewidth=1.5)
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Avg Reward (100ep MA)')
    axes[0].set_title('Grid Game 학습 곡선')
    axes[0].grid(alpha=0.3)

    axes[1].plot(sm_s, color='green', linewidth=1.5)
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Success Rate (100ep MA)')
    axes[1].set_title('목표 도달 성공률')
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('notebooks/game_ai_curve.png', dpi=150)
    print('\n✓ 학습 곡선 저장: notebooks/game_ai_curve.png')

    # 학습된 정책 시험
    print('\n=== 학습된 에이전트 시험 플레이 ===')
    env   = SimpleGridGame()
    state = env.reset()
    dirs  = ['↑', '↓', '←', '→']

    for t in range(SimpleGridGame.MAX_STEPS):
        action = agent.select_action(state)
        print(f'Step {t+1:2d} | 행동: {dirs[action]} | 위치: {env.player_pos}')
        state, reward, done = env.step(action)
        if done:
            result = '🎯 목표 도달!' if reward > 0 else '💀 종료'
            print(f'{result} (보상: {reward})')
            break
