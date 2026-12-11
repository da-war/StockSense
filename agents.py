"""
Three agents of increasing intelligence (course taxonomy):

  RuleAgent      - simple reflex agent: fixed order every day
  AverageAgent   - model-based agent: keeps a per-weekday sales average + safety margin
  QLearningAgent - learning agent: tabular Q-learning over (weekday, sales level) -> order
"""
import numpy as np
from env import MAX_ORDER


class RuleAgent:
    """Simple reflex: ignores everything, always orders the same amount (the cafe's habit)."""
    name = "Rule (fixed)"

    def __init__(self, n_products, fixed=12):
        self.fixed = np.full(n_products, fixed)

    def act(self, obs):
        return self.fixed

    def learn(self, *args):
        pass


class AverageAgent:
    """Model-based: remembers sales per weekday and orders the average plus a margin."""
    name = "Average + margin"

    def __init__(self, n_products, margin=2):
        self.margin = margin
        self.memory = [[[] for _ in range(7)] for _ in range(n_products)]
        self.n = n_products

    def act(self, obs):
        wd = obs["weekday"]
        orders = []
        for i in range(self.n):
            hist = self.memory[i][wd]
            orders.append(int(np.mean(hist)) + self.margin if hist else 12)
        return np.array(orders)

    def learn(self, obs, orders, reward, next_obs, info):
        wd = obs["weekday"]
        for i in range(self.n):
            self.memory[i][wd].append(next_obs["last_sales"][i])


class QLearningAgent:
    """
    Learning agent. State = (weekday, bucket of yesterday's sales) per product.
    Action = order quantity 0..MAX_ORDER. Reward = that product's daily profit.
    """
    name = "StockSense (Q-learning)"
    BUCKETS = 3  # low / medium / high recent sales

    def __init__(self, n_products, alpha=0.15, gamma=0.3, eps=1.0, eps_min=0.02, eps_decay=0.995):
        self.n = n_products
        self.alpha, self.gamma = alpha, gamma
        self.eps, self.eps_min, self.eps_decay = eps, eps_min, eps_decay
        self.Q = np.zeros((n_products, 7, self.BUCKETS, MAX_ORDER + 1))
        self.rng = np.random.default_rng(42)

    def bucket(self, sales):
        return int(min(self.BUCKETS - 1, sales // 7))  # 0-6 low, 7-13 mid, 14+ high

    def state(self, obs, i):
        return obs["weekday"], self.bucket(obs["last_sales"][i])

    def act(self, obs):
        orders = []
        for i in range(self.n):
            wd, b = self.state(obs, i)
            if self.rng.random() < self.eps:
                orders.append(self.rng.integers(0, MAX_ORDER + 1))
            else:
                orders.append(int(np.argmax(self.Q[i, wd, b])))
        return np.array(orders)

    def learn(self, obs, orders, reward, next_obs, info):
        # per-product reward split keeps credit assignment simple
        for i in range(self.n):
            wd, b = self.state(obs, i)
            nwd, nb = self.state(next_obs, i)
            r = info["product_profit"][i]
            best_next = np.max(self.Q[i, nwd, nb])
            self.Q[i, wd, b, orders[i]] += self.alpha * (r + self.gamma * best_next - self.Q[i, wd, b, orders[i]])

    def end_episode(self):
        self.eps = max(self.eps_min, self.eps * self.eps_decay)

    def greedy(self):
        """Switch off exploration for evaluation."""
        self.eps = 0.0
