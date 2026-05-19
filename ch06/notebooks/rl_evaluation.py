"""
notebooks/rl_evaluation.py
학습된 DQN 모델 평가 및 성능 시각화
model/dqn_train.py 실행 후 사용하세요.
실행: python notebooks/rl_evaluation.py
"""

import os
import sys
import torch
import gymnasium as gym
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.dqn_agent import QNetwork

MODEL_PATH = 'model/saved/dqn_cartpole.pth'
N_EVAL_EP  = 100    # 평가 에피소드 수
RENDER     = False  # True로 바꾸면 GUI 렌더링 (로컬 환경 전용)

# ── 모델 로드 ────────────────────────────────────────
if not os.path.exists(MODEL_PATH):
    print(f'[오류] {MODEL_PATH} 파일이 없습니다.')
    print('  먼저 python model/dqn_train.py 를 실행하세요.')
    sys.exit(1)

env = gym.make('CartPole-v1', render_mode='human' if RENDER else None)
state_dim  = env.observation_space.shape[0]
action_dim = env.action_space.n

model = QNetwork(state_dim=state_dim, action_dim=action_dim)
model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
model.eval()
print(f'✓ 모델 로드 완료: {MODEL_PATH}')
print(f'  파라미터 수: {sum(p.numel() for p in model.parameters()):,}')

# ── 평가 루프 ───────────────────────────────────────
eval_rewards = []
eval_steps   = []

for ep in range(N_EVAL_EP):
    state, _ = env.reset()
    state    = np.array(state, dtype=np.float32)
    total_r  = 0.0

    for t in range(500):
        with torch.no_grad():
            s_t    = torch.FloatTensor(state).unsqueeze(0)
            action = model(s_t).argmax().item()

        state, r, terminated, truncated, _ = env.step(action)
        state = np.array(state, dtype=np.float32)
        total_r += r

        if terminated or truncated:
            break

    eval_rewards.append(total_r)
    eval_steps.append(t + 1)

env.close()

# ── 결과 출력 ───────────────────────────────────────
avg_r    = np.mean(eval_rewards)
std_r    = np.std(eval_rewards)
max_r    = np.max(eval_rewards)
min_r    = np.min(eval_rewards)
solve_r  = np.mean(np.array(eval_rewards) >= 195)

print(f'\n=== DQN 평가 결과 ({N_EVAL_EP} 에피소드) ===')
print(f'  평균 보상     : {avg_r:.1f} ± {std_r:.1f}')
print(f'  최대 보상     : {max_r:.0f}')
print(f'  최소 보상     : {min_r:.0f}')
print(f'  해결률 (≥195) : {solve_r:.1%}')

# ── 평가 결과 시각화 ────────────────────────────────
os.makedirs('notebooks', exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# 에피소드별 보상 분포
axes[0].bar(range(N_EVAL_EP), eval_rewards, color='steelblue', alpha=0.6)
axes[0].axhline(avg_r,  color='red',    linestyle='--', linewidth=1.5,
                label=f'평균 {avg_r:.1f}')
axes[0].axhline(195,    color='green',  linestyle='--', linewidth=1.5,
                label='해결 기준 195')
axes[0].set_xlabel('Evaluation Episode')
axes[0].set_ylabel('Total Reward')
axes[0].set_title('평가 에피소드별 보상')
axes[0].legend()
axes[0].grid(alpha=0.3)

# 보상 히스토그램
axes[1].hist(eval_rewards, bins=20, color='steelblue',
             alpha=0.7, edgecolor='white')
axes[1].axvline(avg_r, color='red',   linestyle='--',
                linewidth=1.5, label=f'평균 {avg_r:.1f}')
axes[1].axvline(195,   color='green', linestyle='--',
                linewidth=1.5, label='해결 기준 195')
axes[1].set_xlabel('Total Reward')
axes[1].set_ylabel('Count')
axes[1].set_title('보상 분포 히스토그램')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.suptitle(f'DQN CartPole-v1 평가 결과\n'
             f'평균 {avg_r:.1f} ± {std_r:.1f}  |  해결률 {solve_r:.1%}',
             fontsize=12)
plt.tight_layout()
plt.savefig('notebooks/dqn_evaluation.png', dpi=150)
print('✓ 평가 결과 저장: notebooks/dqn_evaluation.png')
