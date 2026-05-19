"""
model/dqn_train.py
DQN 학습 루프 — CartPole-v1 환경
실행: python model/dqn_train.py
"""

import gymnasium as gym
import torch
import numpy as np
import os
import sys
import matplotlib
matplotlib.use('Agg')   # GUI 없는 환경에서도 동작
import matplotlib.pyplot as plt

# 프로젝트 루트를 sys.path에 추가
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.dqn_agent import DQNAgent

# ── 환경 초기화 ─────────────────────────────────────
env = gym.make('CartPole-v1')
state_dim  = env.observation_space.shape[0]  # 4
action_dim = env.action_space.n              # 2

print(f'환경: CartPole-v1')
print(f'  상태 차원  : {state_dim}')
print(f'  행동 수    : {action_dim}')

# ── 에이전트 초기화 ─────────────────────────────────
agent = DQNAgent(
    state_dim=state_dim,
    action_dim=action_dim,
    lr=1e-3,
    gamma=0.99,
    epsilon=1.0,
    eps_decay=0.995,
    eps_min=0.01,
    batch_size=64,
    buffer_size=10_000,
    target_update=10,
    hidden=128,
)

# ── 학습 하이퍼파라미터 ─────────────────────────────
EPISODES     = 500
LOG_INTERVAL = 50
SOLVE_SCORE  = 195   # 이 점수 이상이면 CartPole 해결로 간주

# ── 학습 루프 ───────────────────────────────────────
rewards_history = []
losses_history  = []

for ep in range(1, EPISODES + 1):
    state, _ = env.reset()
    state    = np.array(state, dtype=np.float32)
    total_r  = 0.0

    for t in range(500):   # CartPole 최대 스텝
        action = agent.select_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        next_state = np.array(next_state, dtype=np.float32)
        done       = terminated or truncated

        agent.buffer.push(state, action, float(reward), next_state, float(done))
        loss = agent.update()
        if loss is not None:
            losses_history.append(loss)

        state    = next_state
        total_r += reward

        if done:
            break

    rewards_history.append(total_r)

    if ep % LOG_INTERVAL == 0:
        recent_avg = np.mean(rewards_history[-LOG_INTERVAL:])
        print(
            f'Episode {ep:4d}/{EPISODES} | '
            f'Avg Reward: {recent_avg:6.1f} | '
            f'ε: {agent.epsilon:.4f} | '
            f'Buffer: {len(agent.buffer):,}'
        )

        if recent_avg >= SOLVE_SCORE:
            print(f'\n🎉 CartPole 해결! (에피소드 {ep}, 평균 보상 {recent_avg:.1f})')
            break

# ── 모델 저장 ───────────────────────────────────────
os.makedirs('model/saved', exist_ok=True)
model_path = 'model/saved/dqn_cartpole.pth'
agent.save(model_path)

# ── 학습 곡선 저장 ──────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# 보상 곡선
window = min(50, len(rewards_history))
smoothed = np.convolve(rewards_history,
                       np.ones(window) / window, mode='valid')
axes[0].plot(rewards_history, alpha=0.3, color='steelblue', label='에피소드 보상')
axes[0].plot(range(window - 1, len(rewards_history)),
             smoothed, color='steelblue', linewidth=2, label=f'{window}ep 이동평균')
axes[0].axhline(SOLVE_SCORE, color='red', linestyle='--', label=f'해결 기준({SOLVE_SCORE})')
axes[0].set_xlabel('Episode')
axes[0].set_ylabel('Total Reward')
axes[0].set_title('DQN 학습 곡선 — CartPole-v1')
axes[0].legend()
axes[0].grid(alpha=0.3)

# 손실 곡선
if losses_history:
    loss_window = min(200, len(losses_history))
    smooth_loss = np.convolve(losses_history,
                               np.ones(loss_window) / loss_window, mode='valid')
    axes[1].plot(losses_history, alpha=0.2, color='orange')
    axes[1].plot(smooth_loss, color='orange', linewidth=2)
    axes[1].set_xlabel('Update Step')
    axes[1].set_ylabel('MSE Loss')
    axes[1].set_title('Q 네트워크 손실')
    axes[1].grid(alpha=0.3)

plt.tight_layout()
os.makedirs('notebooks', exist_ok=True)
plt.savefig('notebooks/dqn_training_curve.png', dpi=150)
print('✓ 학습 곡선 저장: notebooks/dqn_training_curve.png')

env.close()
print('\n=== 학습 완료 ===')
print(f'  총 에피소드  : {len(rewards_history)}')
print(f'  최종 평균 보상: {np.mean(rewards_history[-50:]):.1f}')
print(f'  최고 보상    : {max(rewards_history):.0f}')
