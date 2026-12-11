"""
StockSense - simulated campus cafe environment.

One cafe, a few perishable products, 30 days per episode.
Every morning the agent chooses an order quantity per product.
Customers buy min(stock, demand); unsold units are wasted at closing.
"""
import numpy as np

# ---- Products: name, unit cost, selling price, mean demand per weekday (Mon..Sun) ----
PRODUCTS = [
    {"name": "Croissant", "cost": 0.8, "price": 2.0, "mean": [14, 15, 16, 15, 12, 7, 5]},
    {"name": "Sandwich",  "cost": 1.5, "price": 3.5, "mean": [10, 11, 12, 11, 9, 4, 3]},
]

MAX_ORDER = 20          # agent may order 0..MAX_ORDER units per product
DAYS = 30               # length of one episode
STOCKOUT_PENALTY = 1.0  # lost goodwill per unit of unmet demand (~ one wasted unit)
NOISE = 0.25            # relative std-dev of daily demand


class CafeEnv:
    """A small stochastic, sequential, partially observable environment."""

    def __init__(self, seed=0, products=PRODUCTS):
        self.rng = np.random.default_rng(seed)
        self.products = products
        self.n = len(products)
        self.reset()

    def reset(self):
        self.day = 0
        self.last_sales = np.zeros(self.n)          # what the agent can observe
        return self.observe()

    def weekday(self):
        return self.day % 7                           # 0 = Monday

    def observe(self):
        """What the cafe realistically knows each morning."""
        return {"weekday": self.weekday(), "last_sales": self.last_sales.copy()}

    def step(self, orders):
        """orders: array of ints, one per product. Returns (obs, reward, done, info)."""
        orders = np.clip(np.asarray(orders, dtype=int), 0, MAX_ORDER)
        wd = self.weekday()
        profit, waste, stockouts = 0.0, 0, 0
        product_profit = []
        for i, p in enumerate(self.products):
            mean = p["mean"][wd]
            demand = max(0, int(round(self.rng.normal(mean, NOISE * mean))))
            sold = min(orders[i], demand)
            unsold = orders[i] - sold
            unmet = demand - sold
            pp = sold * p["price"] - orders[i] * p["cost"] - unmet * STOCKOUT_PENALTY
            product_profit.append(pp)
            profit += pp
            waste += unsold
            stockouts += 1 if unmet > 0 else 0
            self.last_sales[i] = sold
        self.day += 1
        done = self.day >= DAYS
        info = {"waste": waste, "stockouts": stockouts, "profit": profit,
                "product_profit": product_profit}
        return self.observe(), profit, done, info
