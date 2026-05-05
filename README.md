# HW2: Q-learning vs SARSA — Cliff Walking

比較兩種經典強化學習演算法（Q-learning 與 SARSA）在 Cliff Walking 環境中的學習行為與策略差異。

## 環境說明

```
┌───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┐
│   │   │   │   │   │   │   │   │   │   │   │   │  Row 0
├───┼───┼───┼───┼───┼───┼───┼───┼───┼───┼───┼───┤
│   │   │   │   │   │   │   │   │   │   │   │   │  Row 1
├───┼───┼───┼───┼───┼───┼───┼───┼───┼───┼───┼───┤
│   │   │   │   │   │   │   │   │   │   │   │   │  Row 2
├───┼───┼───┼───┼───┼───┼───┼───┼───┼───┼───┼───┤
│ S │ X │ X │ X │ X │ X │ X │ X │ X │ X │ X │ G │  Row 3
└───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┘
  0   1   2   3   4   5   6   7   8   9  10  11
```

- **S** = 起點 (3, 0)
- **G** = 終點 (3, 11)
- **X** = 懸崖（掉入 → -100 獎勵，回到起點）

## 快速開始

### 環境需求

- Python 3.8+
- NumPy
- Matplotlib

### 安裝依賴

```bash
pip install numpy matplotlib
```

### 執行

```bash
python cliff_walking.py
```

程式將自動執行 50 次實驗（每次 500 回合），輸出數值分析結果並產生圖表。

## 專案結構

```
HW2_CliffWalking/
├── cliff_walking.py       # 主程式（環境、演算法、視覺化）
├── REPORT.md              # 完整實驗報告
├── README.md              # 本檔案
├── reward_curves.png      # 學習曲線與穩定性分析圖
├── optimal_paths.png      # Q-learning vs SARSA 最終路徑圖
├── policy_qlearning.png   # Q-learning 策略方向圖
└── policy_sarsa.png       # SARSA 策略方向圖
```

## 參數設定

| 參數 | 值 |
|------|-----|
| 網格大小 | 4 × 12 |
| 學習率 (α) | 0.1 |
| 折扣因子 (γ) | 0.9 |
| 探索率 (ε) | 0.1 |
| 訓練回合數 | 500 |
| 實驗次數 | 50 |

## 實驗結果摘要

| 指標 | Q-learning | SARSA |
|------|-----------|-------|
| 收斂回合 | ~99 | ~83 |
| 最終平均獎勵 | -50.55 | -22.77 |
| 穩定性 (標準差) | 71.28 | 21.46 |
| 路徑長度 | 13 步 | 17 步 |
| 路徑風格 | 冒險（緊貼懸崖） | 保守（繞行上方） |

## 執行結果圖

### 學習曲線與穩定性分析

![學習曲線與穩定性分析](reward_curves.png)

### 最終路徑比較

![Q-learning vs SARSA 最終路徑](optimal_paths.png)

### 策略方向圖

| Q-learning | SARSA |
|:---:|:---:|
| ![Q-learning 策略](policy_qlearning.png) | ![SARSA 策略](policy_sarsa.png) |

## 核心結論

- **SARSA 收斂較快且更穩定**，因為 On-policy 更新與實際行為一致
- **Q-learning 學到理論最短路徑**，但在帶探索的執行中風險高
- 安全性關鍵場景選 SARSA；離線求最優解選 Q-learning

詳細分析請參閱 [REPORT.md](REPORT.md)。
