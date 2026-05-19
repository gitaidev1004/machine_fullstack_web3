"""
notebooks/rl_qlearning.py
Q-Learning 실습 — FrozenLake-v1 환경 (결정론적 모드)
실행: python notebooks/rl_qlearning.py
"""

import numpy as np
import gymnasium as gym
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs('notebooks', exist_ok=True)

# ── 환경 생성 ────────────────────────────────────────
# is_slippery=False: 선택한 방향으로 항상 이동 (결정론적)
env       = gym.make('FrozenLake-v1', is_slippery=False)
n_states  = env.observation_space.n   # 16 (4×4 격자)
n_actions = env.action_space.n        # 4  (상하좌우)

print(f'환경: FrozenLake-v1 (결정론적)')
print(f'  상태 수: {n_states}  |  행동 수: {n_actions}')

# ── Q 테이블 초기화 ─────────────────────────────────
Q = np.zeros((n_states, n_actions))   # Q[s, a] = 0으로 초기화

# ── 하이퍼파라미터 ──────────────────────────────────
EPISODES   = 10_000   # 총 학습 에피소드
ALPHA      = 0.8      # 학습률 (Learning Rate)
GAMMA      = 0.95     # 할인율 (Discount Factor)
EPSILON    = 1.0      # 초기 탐색률 (ε)
EPS_DECAY  = 0.995    # 탐색률 감쇠 비율
EPS_MIN    = 0.01     # 최소 탐색률
MAX_STEPS  = 100      # 에피소드당 최대 스텝

# ── 학습 루프 ───────────────────────────────────────
rewards_per_ep  = []
steps_per_ep    = []
success_count   = 0

for ep in range(EPISODES):
    state, _ = env.reset()
    total_r  = 0.0

    for step in range(MAX_STEPS):
        # ε-greedy 행동 선택
        if np.random.rand() < EPSILON:
            action = env.action_space.sample()   # 탐색: 무작위
        else:
            action = int(np.argmax(Q[state]))    # 활용: 최대 Q

        # 환경과 상호작용
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        # ── Q 테이블 업데이트 (벨만 방정식) ─────────
        # Q(s,a) ← Q(s,a) + α * [R + γ * max_a'Q(s',a') - Q(s,a)]
        td_target = reward + GAMMA * np.max(Q[next_state]) * (1 - int(done))
        td_error  = td_target - Q[state, action]
        Q[state, action] += ALPHA * td_error

        state    = next_state
        total_r += reward

        if done:
            if reward > 0:
                success_count += 1
            break

    # 탐색률 감쇠
    EPSILON = max(EPS_MIN, EPSILON * EPS_DECAY)

    rewards_per_ep.append(total_r)
    steps_per_ep.append(step + 1)

    if (ep + 1) % 1000 == 0:
        recent = np.mean(rewards_per_ep[-1000:])
        print(
            f'Episode {ep+1:5d} | '
            f'성공률(최근 1000): {recent:.1%} | '
            f'ε: {EPSILON:.4f}'
        )

print(f'\n전체 성공률: {success_count / EPISODES:.1%}')

# ── 학습된 정책 출력 ────────────────────────────────
policy = np.argmax(Q, axis=1)
dirs   = ['←', '↓', '→', '↑']

print('\n학습된 최적 정책 (4×4 격자):')
print('  S: 시작점  G: 목표  H: 구멍  F: 얼음판')
print('  ┌────────────────┐')
grid_labels = ['S', 'F', 'F', 'F',
                'F', 'H', 'F', 'H',
                'F', 'F', 'F', 'H',
                'H', 'F', 'F', 'G']
for row in range(4):
    row_str = '  │'
    for col in range(4):
        idx = row * 4 + col
        lbl = grid_labels[idx]
        if lbl in ('H', 'G'):
            row_str += f' {lbl} '
        else:
            row_str += f' {dirs[policy[idx]]} '
    row_str += '│'
    print(row_str)
print('  └────────────────┘')

# ── 학습 곡선 시각화 ────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 보상 이동 평균
window   = 200
smoothed = np.convolve(rewards_per_ep,
                       np.ones(window) / window, mode='valid')
axes[0].plot(smoothed, color='steelblue', linewidth=1.5)
axes[0].set_xlabel('Episode')
axes[0].set_ylabel('Success Rate (200ep MA)')
axes[0].set_title(f'Q-Learning 학습 곡선 (FrozenLake-v1)\n'
                  f'α={ALPHA}, γ={GAMMA}')
axes[0].set_ylim(0, 1.05)
axes[0].grid(alpha=0.3)

# Q값 히트맵 (최대 Q값 기준)
max_q = Q.max(axis=1).reshape(4, 4)
sns.heatmap(max_q, annot=True, fmt='.2f', cmap='YlOrRd',
            ax=axes[1], cbar=True, linewidths=0.5)
axes[1].set_title('상태별 최대 Q값 (4×4 격자)')
axes[1].set_xlabel('열(Column)')
axes[1].set_ylabel('행(Row)')

plt.tight_layout()
plt.savefig('notebooks/qlearning_curve.png', dpi=150)
print('\n✓ 학습 곡선 저장: notebooks/qlearning_curve.png')

# ── 행동별 Q값 히트맵 ───────────────────────────────
fig2, axes2 = plt.subplots(1, 4, figsize=(16, 4))
action_labels = ['← (좌)', '↓ (하)', '→ (우)', '↑ (상)']

for i, ax in enumerate(axes2):
    sns.heatmap(
        Q[:, i].reshape(4, 4),
        annot=True, fmt='.2f', cmap='Blues',
        ax=ax, cbar=False, linewidths=0.5,
        vmin=Q.min(), vmax=Q.max(),
    )
    ax.set_title(f'Q값: {action_labels[i]}')
    ax.set_xlabel('열')
    ax.set_ylabel('행')

plt.suptitle('행동별 Q값 분포 (FrozenLake 4×4)', fontsize=13)
plt.tight_layout()
plt.savefig('notebooks/qtable_heatmap.png', dpi=150)
print('✓ Q 테이블 히트맵 저장: notebooks/qtable_heatmap.png')

env.close()
