"""
HW2: Q-learning vs SARSA on Cliff Walking Environment
======================================================
比較兩種經典強化學習演算法在 Cliff Walking 環境中的表現。
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 設定中文字體
rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Arial Unicode MS']
rcParams['axes.unicode_minus'] = False


# ============================================================
# 環境定義：Cliff Walking (4x12 Grid)
# ============================================================
class CliffWalkingEnv:
    """
    4x12 格子世界環境
    - 起點: (3, 0) 左下角
    - 終點: (3, 11) 右下角
    - 懸崖: (3, 1) ~ (3, 10)
    """

    def __init__(self, rows=4, cols=12):
        self.rows = rows
        self.cols = cols
        self.start = (3, 0)
        self.goal = (3, 11)
        self.cliff = [(3, c) for c in range(1, 11)]
        self.action_space = 4  # 上(0), 下(1), 左(2), 右(3)
        self.state = self.start

    def reset(self):
        self.state = self.start
        return self.state

    def step(self, action):
        row, col = self.state
        if action == 0:    # 上
            row = max(row - 1, 0)
        elif action == 1:  # 下
            row = min(row + 1, self.rows - 1)
        elif action == 2:  # 左
            col = max(col - 1, 0)
        elif action == 3:  # 右
            col = min(col + 1, self.cols - 1)

        next_state = (row, col)

        if next_state in self.cliff:
            reward = -100
            next_state = self.start
            done = False
        elif next_state == self.goal:
            reward = -1
            done = True
        else:
            reward = -1
            done = False

        self.state = next_state
        return next_state, reward, done


# ============================================================
# ε-greedy 策略
# ============================================================
def epsilon_greedy(Q, state, epsilon, n_actions):
    if np.random.random() < epsilon:
        return np.random.randint(n_actions)
    else:
        return np.argmax(Q[state])


# ============================================================
# Q-learning (Off-policy)
# ============================================================
def q_learning(env, episodes=500, alpha=0.1, gamma=0.9, epsilon=0.1):
    Q = np.zeros((env.rows, env.cols, env.action_space))
    rewards_per_episode = []

    for ep in range(episodes):
        state = env.reset()
        total_reward = 0

        while True:
            action = epsilon_greedy(Q, state, epsilon, env.action_space)
            next_state, reward, done = env.step(action)
            total_reward += reward

            # Q-learning 更新：使用下一狀態的最大 Q 值
            best_next_action = np.argmax(Q[next_state])
            Q[state][action] += alpha * (
                reward + gamma * Q[next_state][best_next_action] - Q[state][action]
            )

            state = next_state
            if done:
                break

        rewards_per_episode.append(total_reward)

    return Q, rewards_per_episode


# ============================================================
# SARSA (On-policy)
# ============================================================
def sarsa(env, episodes=500, alpha=0.1, gamma=0.9, epsilon=0.1):
    Q = np.zeros((env.rows, env.cols, env.action_space))
    rewards_per_episode = []

    for ep in range(episodes):
        state = env.reset()
        action = epsilon_greedy(Q, state, epsilon, env.action_space)
        total_reward = 0

        while True:
            next_state, reward, done = env.step(action)
            total_reward += reward

            # SARSA 更新：使用實際採取的下一個動作
            next_action = epsilon_greedy(Q, next_state, epsilon, env.action_space)
            Q[state][action] += alpha * (
                reward + gamma * Q[next_state][next_action] - Q[state][action]
            )

            state = next_state
            action = next_action
            if done:
                break

        rewards_per_episode.append(total_reward)

    return Q, rewards_per_episode


# ============================================================
# 提取最優路徑
# ============================================================
def extract_optimal_path(Q, env):
    state = env.reset()
    path = [state]
    max_steps = 100

    for _ in range(max_steps):
        action = np.argmax(Q[state])
        next_state, _, done = env.step(action)
        path.append(next_state)
        state = next_state
        if done:
            break

    return path


# ============================================================
# 視覺化：學習曲線比較
# ============================================================
def plot_reward_curves(q_rewards, sarsa_rewards, window=20):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 原始獎勵曲線
    axes[0].plot(q_rewards, alpha=0.3, color='blue', label='Q-learning (原始)')
    axes[0].plot(sarsa_rewards, alpha=0.3, color='red', label='SARSA (原始)')

    # 移動平均
    q_smooth = np.convolve(q_rewards, np.ones(window)/window, mode='valid')
    sarsa_smooth = np.convolve(sarsa_rewards, np.ones(window)/window, mode='valid')
    axes[0].plot(range(window-1, len(q_rewards)), q_smooth, color='blue',
                 linewidth=2, label=f'Q-learning (MA-{window})')
    axes[0].plot(range(window-1, len(sarsa_rewards)), sarsa_smooth, color='red',
                 linewidth=2, label=f'SARSA (MA-{window})')

    axes[0].set_xlabel('回合 (Episode)')
    axes[0].set_ylabel('累積獎勵 (Total Reward)')
    axes[0].set_title('學習曲線比較')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 移動標準差（穩定性分析）
    q_std = [np.std(q_rewards[max(0,i-window):i+1]) for i in range(len(q_rewards))]
    sarsa_std = [np.std(sarsa_rewards[max(0,i-window):i+1]) for i in range(len(sarsa_rewards))]
    axes[1].plot(q_std, color='blue', alpha=0.7, label='Q-learning')
    axes[1].plot(sarsa_std, color='red', alpha=0.7, label='SARSA')
    axes[1].set_xlabel('回合 (Episode)')
    axes[1].set_ylabel('獎勵標準差 (滑動窗口)')
    axes[1].set_title('穩定性分析 (波動程度)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('reward_curves.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("圖表已儲存: reward_curves.png")


# ============================================================
# 視覺化：最終路徑
# ============================================================
def plot_paths(q_path, sarsa_path, env):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    titles = ['Q-learning 最終路徑', 'SARSA 最終路徑']
    paths = [q_path, sarsa_path]
    colors = ['blue', 'red']

    for ax, path, title, color in zip(axes, paths, titles, colors):
        # 繪製網格
        grid = np.zeros((env.rows, env.cols))
        for c in env.cliff:
            grid[c] = -1  # 懸崖

        ax.imshow(grid, cmap='RdYlGn', vmin=-1, vmax=1, alpha=0.3)

        # 標記起點、終點、懸崖
        ax.text(0, 3, 'S', ha='center', va='center', fontsize=14, fontweight='bold')
        ax.text(11, 3, 'G', ha='center', va='center', fontsize=14, fontweight='bold')
        for c in range(1, 11):
            ax.text(c, 3, 'X', ha='center', va='center', fontsize=12,
                    color='red', fontweight='bold')

        # 繪製路徑
        path_rows = [p[0] for p in path]
        path_cols = [p[1] for p in path]
        ax.plot(path_cols, path_rows, marker='o', color=color,
                linewidth=2, markersize=5, alpha=0.8)
        ax.plot(path_cols[0], path_rows[0], 'gs', markersize=12, alpha=0.5)
        ax.plot(path_cols[-1], path_rows[-1], 'r*', markersize=15, alpha=0.5)

        ax.set_xlim(-0.5, env.cols - 0.5)
        ax.set_ylim(env.rows - 0.5, -0.5)
        ax.set_xticks(range(env.cols))
        ax.set_yticks(range(env.rows))
        ax.grid(True, alpha=0.3)
        ax.set_title(title)
        ax.set_aspect('equal')

    plt.tight_layout()
    plt.savefig('optimal_paths.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("圖表已儲存: optimal_paths.png")


# ============================================================
# 視覺化：策略方向圖
# ============================================================
def plot_policy(Q, env, title, filename):
    action_arrows = {0: '↑', 1: '↓', 2: '←', 3: '→'}
    fig, ax = plt.subplots(figsize=(12, 4))

    grid = np.zeros((env.rows, env.cols))
    for c in env.cliff:
        grid[c] = -1

    ax.imshow(grid, cmap='RdYlGn', vmin=-1, vmax=1, alpha=0.3)

    for r in range(env.rows):
        for c in range(env.cols):
            if (r, c) in env.cliff:
                ax.text(c, r, 'X', ha='center', va='center', fontsize=12,
                        color='red', fontweight='bold')
            elif (r, c) == env.goal:
                ax.text(c, r, 'G', ha='center', va='center', fontsize=12, fontweight='bold')
            elif (r, c) == env.start:
                ax.text(c, r, 'S', ha='center', va='center', fontsize=12, fontweight='bold')
            else:
                best_action = np.argmax(Q[r, c])
                ax.text(c, r, action_arrows[best_action],
                        ha='center', va='center', fontsize=14)

    ax.set_xlim(-0.5, env.cols - 0.5)
    ax.set_ylim(env.rows - 0.5, -0.5)
    ax.set_xticks(range(env.cols))
    ax.set_yticks(range(env.rows))
    ax.grid(True, alpha=0.5)
    ax.set_title(title)
    ax.set_aspect('equal')

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"圖表已儲存: {filename}")


# ============================================================
# 主程式
# ============================================================
def main():
    # 參數設定
    EPISODES = 500
    ALPHA = 0.1
    GAMMA = 0.9
    EPSILON = 0.1
    NUM_RUNS = 50  # 多次實驗取平均

    print("=" * 60)
    print("HW2: Q-learning vs SARSA - Cliff Walking")
    print("=" * 60)
    print(f"參數設定:")
    print(f"  回合數 (Episodes): {EPISODES}")
    print(f"  學習率 (α): {ALPHA}")
    print(f"  折扣因子 (γ): {GAMMA}")
    print(f"  探索率 (ε): {EPSILON}")
    print(f"  實驗次數: {NUM_RUNS}")
    print("=" * 60)

    # 多次實驗取平均（更平滑的曲線）
    all_q_rewards = np.zeros((NUM_RUNS, EPISODES))
    all_sarsa_rewards = np.zeros((NUM_RUNS, EPISODES))

    for run in range(NUM_RUNS):
        env_q = CliffWalkingEnv()
        env_s = CliffWalkingEnv()

        _, q_rewards = q_learning(env_q, EPISODES, ALPHA, GAMMA, EPSILON)
        _, sarsa_rewards = sarsa(env_s, EPISODES, ALPHA, GAMMA, EPSILON)

        all_q_rewards[run] = q_rewards
        all_sarsa_rewards[run] = sarsa_rewards

        if (run + 1) % 10 == 0:
            print(f"  完成第 {run + 1}/{NUM_RUNS} 次實驗...")

    avg_q_rewards = np.mean(all_q_rewards, axis=0)
    avg_sarsa_rewards = np.mean(all_sarsa_rewards, axis=0)

    # 單次實驗取得最終 Q 表（用於路徑視覺化）
    env = CliffWalkingEnv()
    Q_q, _ = q_learning(env, EPISODES, ALPHA, GAMMA, EPSILON)

    env = CliffWalkingEnv()
    Q_sarsa, _ = sarsa(env, EPISODES, ALPHA, GAMMA, EPSILON)

    # 提取最優路徑
    env = CliffWalkingEnv()
    q_path = extract_optimal_path(Q_q, env)

    env = CliffWalkingEnv()
    sarsa_path = extract_optimal_path(Q_sarsa, env)

    # ========== 結果分析 ==========
    print("\n" + "=" * 60)
    print("結果分析")
    print("=" * 60)

    # 收斂速度分析
    threshold = -50
    q_converge = next((i for i, r in enumerate(avg_q_rewards) if r > threshold), EPISODES)
    sarsa_converge = next((i for i, r in enumerate(avg_sarsa_rewards) if r > threshold), EPISODES)
    print(f"\n[收斂速度] (平均獎勵首次超過 {threshold})")
    print(f"  Q-learning: 第 {q_converge} 回合")
    print(f"  SARSA:      第 {sarsa_converge} 回合")

    # 最終表現
    last_50_q = np.mean(avg_q_rewards[-50:])
    last_50_sarsa = np.mean(avg_sarsa_rewards[-50:])
    print(f"\n[最終表現] (最後 50 回合平均獎勵)")
    print(f"  Q-learning: {last_50_q:.2f}")
    print(f"  SARSA:      {last_50_sarsa:.2f}")

    # 穩定性分析
    std_q = np.std(all_q_rewards[:, -100:])
    std_sarsa = np.std(all_sarsa_rewards[:, -100:])
    print(f"\n[穩定性] (最後 100 回合獎勵標準差)")
    print(f"  Q-learning: {std_q:.2f}")
    print(f"  SARSA:      {std_sarsa:.2f}")

    # 路徑分析
    print(f"\n[路徑長度]")
    print(f"  Q-learning: {len(q_path) - 1} 步")
    print(f"  SARSA:      {len(sarsa_path) - 1} 步")

    print(f"\n[Q-learning 路徑]: {q_path}")
    print(f"[SARSA 路徑]:      {sarsa_path}")

    # ========== 視覺化 ==========
    print("\n" + "=" * 60)
    print("繪製圖表...")
    print("=" * 60)

    # 1. 學習曲線
    plot_reward_curves(avg_q_rewards.tolist(), avg_sarsa_rewards.tolist())

    # 2. 最終路徑
    plot_paths(q_path, sarsa_path, CliffWalkingEnv())

    # 3. 策略方向圖
    plot_policy(Q_q, CliffWalkingEnv(), 'Q-learning 策略方向圖', 'policy_qlearning.png')
    plot_policy(Q_sarsa, CliffWalkingEnv(), 'SARSA 策略方向圖', 'policy_sarsa.png')

    # ========== 理論討論 ==========
    print("\n" + "=" * 60)
    print("理論比較與討論")
    print("=" * 60)
    print("""
┌─────────────────────────────────────────────────────────────────┐
│                    Q-learning vs SARSA 比較                       │
├──────────────┬────────────────────┬─────────────────────────────┤
│     特性     │    Q-learning      │         SARSA               │
├──────────────┼────────────────────┼─────────────────────────────┤
│ 策略類型     │ Off-policy (離策略) │ On-policy (同策略)           │
│ 更新方式     │ max Q(s',a')       │ Q(s', a') (實際動作)         │
│ 學習目標     │ 最優策略           │ 當前策略下的價值              │
│ 路徑特性     │ 靠近懸崖 (冒險)    │ 遠離懸崖 (保守/安全)         │
│ 收斂表現     │ 較高的最終獎勵     │ 較穩定的學習過程              │
│ 適用情境     │ 離線學習/需最優策略 │ 線上學習/安全性重要           │
└──────────────┴────────────────────┴─────────────────────────────┘

【分析說明】
1. Q-learning 因為使用 max 操作更新，傾向學到沿懸崖邊緣行走的最短路徑，
   但在訓練過程中因 ε-greedy 探索可能掉入懸崖，導致獎勵波動較大。

2. SARSA 因為考慮了實際執行的動作（含探索），學到的策略會避開懸崖，
   選擇較上方的安全路徑，雖然路徑較長但訓練過程更穩定。

3. 收斂速度：SARSA 通常收斂較快且穩定，因為它的更新與實際行為一致。
   Q-learning 可能需要更多回合才能穩定，但最終策略理論上更優。

【結論】
- 需要最優策略且可容忍訓練風險 → 選擇 Q-learning
- 需要穩定學習且安全性重要 → 選擇 SARSA
- 在實際部署中（如機器人控制），SARSA 的保守策略可能更安全
- 在模擬環境中追求最優解，Q-learning 更適合
""")


if __name__ == "__main__":
    main()
