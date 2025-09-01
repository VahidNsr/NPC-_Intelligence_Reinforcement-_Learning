# NPC-_Intelligence_Reinforcement-_Learning
A collection of reinforcement learning approaches (Q-Learning, DQN, PPO, MARL) applied to Non-Player Characters (NPCs), demonstrating adaptive behavior in navigation, strategy, and game-like environments.

# NPC‑RL: Non‑Player Characters that Learn with Reinforcement Learning

Make NPCs smarter via classic and deep RL — from tabular Q‑learning in GridWorld up to PPO/MARL in richer arenas.

---

## 🎯 Project Goals

* Provide a **clear, reproducible** codebase showing multiple RL approaches for NPC behaviour.
* Compare methods (Q‑Learning, DQN, PPO; optional MARL like MADDPG) on **the same tasks**.
* Offer **clean baselines + visualisations** so results are easy to understand (great for a portfolio!).

## 🧰 Features (initial scope)

* **Environments**:

  * `GridWorld-Maze` (Gymnasium‑style) — navigation, obstacles, reward shaping.
  * `Tag-Arena` *(optional, later)* — chase/evade micro‑task for multi‑agent extensions.
* **Algorithms**:

  * `Q-Learning` (tabular baseline).
  * `DQN` (with replay buffer + target network).
  * `PPO` (stable on continuous/large state spaces).
  * `MADDPG` *(optional; for multi‑agent Tag-Arena)*.
* **Utilities**: training loops, logging (tensorboard/CSV), evaluation scripts, seed control.

## 🗂️ Repository Structure

```
NPC-RL/
├─ pyproject.toml              # or requirements.txt
├─ README.md
├─ LICENSE
├─ .gitignore
├─ .github/workflows/ci.yml    # lint + tests
├─ src/npc_rl/
│  ├─ __init__.py
│  ├─ envs/
│  │  ├─ __init__.py
│  │  └─ gridworld.py          # Gymnasium-compatible env
│  ├─ algos/
│  │  ├─ __init__.py
│  │  ├─ q_learning.py         # tabular baseline
│  │  ├─ dqn.py                # deep Q-network
│  │  ├─ ppo.py                # PPO (via torch or SB3)
│  │  └─ marl/
│  │     └─ maddpg.py          # optional
│  ├─ utils/
│  │  ├─ replay_buffer.py
│  │  ├─ logger.py
│  │  └─ common.py
│  └─ scripts/
│     ├─ train.py              # `python -m npc_rl.scripts.train ...`
│     └─ evaluate.py
├─ notebooks/
│  └─ exploration.ipynb        # quick EDA/visuals
└─ tests/
   ├─ test_gridworld.py
   └─ test_q_learning.py
```

## 🚀 Quickstart

### 1) Environment

Use Python 3.10+.

```bash
# venv
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install --upgrade pip

# deps via requirements.txt
pip install -r requirements.txt
# or via pyproject
pip install -e .
```

### 2) Train a baseline (GridWorld + Q‑Learning)

```bash
python -m npc_rl.scripts.train \
  --env gridworld \
  --algo q_learning \
  --episodes 2000 \
  --render_every 0 \
  --save_dir runs/gridworld/qlearning_seed0
```

### 3) Evaluate a saved policy

```bash
python -m npc_rl.scripts.evaluate \
  --env gridworld \
  --algo q_learning \
  --checkpoint runs/gridworld/qlearning_seed0/best.pkl \
  --episodes 20 --render
```

## 📦 Dependencies

Minimal set to keep it lean:

```text
# requirements.txt
gymnasium>=0.29
numpy>=1.26
torch>=2.2
tensorboard>=2.16
matplotlib>=3.8
# optional for PPO with stable-baselines3
stable-baselines3>=2.3
```

## 🧱 Minimal GridWorld (Gymnasium‑style)

```python
# src/npc_rl/envs/gridworld.py
from __future__ import annotations
import numpy as np
import gymnasium as gym
from gymnasium import spaces

class GridWorld(gym.Env):
    metadata = {"render_modes": ["ansi"], "render_fps": 4}
    def __init__(self, size: int = 5, seed: int | None = None):
        super().__init__()
        self.size = size
        self.observation_space = spaces.Box(low=0, high=size-1, shape=(2,), dtype=np.int32)
        self.action_space = spaces.Discrete(4)  # 0:up 1:down 2:left 3:right
        self.start = np.array([0, 0], dtype=np.int32)
        self.goal  = np.array([size-1, size-1], dtype=np.int32)
        self.obstacles = { (2,2) } if size >= 5 else set()
        self._rng = np.random.default_rng(seed)
        self.state = self.start.copy()

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        self.state = self.start.copy()
        return self.state.copy(), {}

    def step(self, action: int):
        x, y = self.state
        if action == 0:   y = min(y + 1, self.size - 1)
        elif action == 1: y = max(y - 1, 0)
        elif action == 2: x = max(x - 1, 0)
        elif action == 3: x = min(x + 1, self.size - 1)
        next_state = np.array([x, y], dtype=np.int32)

        reward = -0.05
        terminated = False
        if (x, y) in self.obstacles:
            reward = -1.0
        if x == self.goal[0] and y == self.goal[1]:
            reward = 1.0
            terminated = True

        self.state = next_state
        return next_state.copy(), reward, terminated, False, {}

    def render(self):
        grid = [[" . " for _ in range(self.size)] for _ in range(self.size)]
        for ox, oy in self.obstacles: grid[oy][ox] = " # "
        gx, gy = self.goal; grid[gy][gx] = " G "
        sx, sy = self.state; grid[sy][sx] = " A "
        return "\n".join("".join(r) for r in grid)
```

## 🔰 Tabular Q‑Learning Baseline

```python
# src/npc_rl/algos/q_learning.py
import numpy as np
from collections import defaultdict

class QLearning:
    def __init__(self, n_actions, lr=0.1, gamma=0.99, eps_start=1.0, eps_end=0.05, eps_decay=0.995):
        self.n_actions = n_actions
        self.lr = lr; self.gamma = gamma
        self.eps = eps_start; self.eps_end = eps_end; self.eps_decay = eps_decay
        self.Q = defaultdict(lambda: np.zeros(n_actions, dtype=np.float32))

    def select_action(self, s):
        if np.random.rand() < self.eps:
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.Q[tuple(s)]))

    def update(self, s, a, r, s_next, done):
        qsa = self.Q[tuple(s)][a]
        target = r if done else r + self.gamma * np.max(self.Q[tuple(s_next)])
        self.Q[tuple(s)][a] = qsa + self.lr * (target - qsa)

    def decay(self):
        self.eps = max(self.eps_end, self.eps * self.eps_decay)
```

## 🏃 Training Script (single‑file entry)

```python
# src/npc_rl/scripts/train.py
from npc_rl.envs.gridworld import GridWorld
from npc_rl.algos.q_learning import QLearning
import argparse, numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--env', default='gridworld')
parser.add_argument('--episodes', type=int, default=1000)
parser.add_argument('--algo', default='q_learning')
args = parser.parse_args()

env = GridWorld(size=5)
agent = QLearning(n_actions=env.action_space.n)

for ep in range(args.episodes):
    s, _ = env.reset()
    ep_ret = 0.0
    while True:
        a = agent.select_action(s)
        s2, r, term, trunc, _ = env.step(a)
        agent.update(s, a, r, s2, term or trunc)
        s = s2; ep_ret += r
        if term or trunc: break
    agent.decay()
    if (ep+1) % 100 == 0:
        print(f"Episode {ep+1}: return={ep_ret:.2f} eps={agent.eps:.3f}")
```

## 📈 Results & Reporting

* Save learning curves to `runs/<env>/<algo>/metrics.csv`.
* Plot: average reward per 100 episodes; success rate; steps‑to‑goal.
* Add GIFs of trained agents in `docs/media/` and embed in README.

## 🧪 CI & Quality

* **CI** (`.github/workflows/ci.yml`): run `flake8`, `pytest` on push/PR.
* **Tests**: basic env step/reset invariants; Q‑table update shape; reproducible seeds.

## 🗺️ Roadmap

* [ ] Add DQN (target net, ε‑greedy, replay buffer).
* [ ] Add PPO (either custom Torch or Stable‑Baselines3 wrapper).
* [ ] Add multi‑agent Tag‑Arena + MADDPG.
* [ ] Add TensorBoard logging and videos.
* [ ] Hyperparameter sweeps (Weights & Biases optional).

## 🤝 Contributing

PRs welcome! Please open an issue first for major changes. Run tests locally before submitting.

## 📄 License

MIT — see `LICENSE`.

## 🙏 Acknowledgements

Inspired by Gymnasium, Stable‑Baselines3, PettingZoo, and the RL research community.

