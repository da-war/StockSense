"""
StockSense - the morning recommendation (the hero scene for the demo video).

What the shift lead sees at 6:30 am: today's weekday, yesterday's sales,
and one recommended order per product - compared with the usual habit.

Usage:  python recommend.py            (Saturday, after a normal Friday)
        python recommend.py --day 2    (Wednesday)
"""
import sys
import numpy as np
from env import CafeEnv, PRODUCTS, MAX_ORDER, NOISE
from run import train_q_agent, N_PRODUCTS

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
HABIT = 12  # what the cafe orders today, every day, for every product

day = int(sys.argv[sys.argv.index("--day") + 1]) if "--day" in sys.argv else 5

print("Training StockSense on the cafe's sales history ...", flush=True)
agent, _ = train_q_agent()

# Yesterday's sales = typical for that weekday (what the shift lead would type in)
yesterday = [p["mean"][(day - 1) % 7] for p in PRODUCTS]
obs = {"weekday": day, "last_sales": np.array(yesterday, dtype=float)}
orders = agent.act(obs)

print(f"\n  Good morning. Today is {DAYS[day]}.")
print(f"  Yesterday you sold: " + ", ".join(f"{s} {p['name'].lower()}{'es' if p['name'].endswith('h') else 's'}" for s, p in zip(yesterday, PRODUCTS)))
print("\n  StockSense recommends ordering:\n")
print(f"  {'Product':12s} {'Recommended':>12s} {'Your habit':>12s}")
for i, p in enumerate(PRODUCTS):
    print(f"  {p['name']:12s} {orders[i]:12d} {HABIT:12d}")

# Expected outcome of both choices today (average over many possible days)
rng = np.random.default_rng(7)
def expected(order_vec):
    waste = profit = 0.0
    for _ in range(2000):
        for i, p in enumerate(PRODUCTS):
            d = max(0, int(round(rng.normal(p["mean"][day], NOISE * p["mean"][day]))))
            sold = min(order_vec[i], d)
            waste += order_vec[i] - sold
            profit += sold * p["price"] - order_vec[i] * p["cost"] - (d - sold) * 1.0
    return waste / 2000, profit / 2000

w_ss, p_ss = expected(orders)
w_h, p_h = expected([HABIT] * N_PRODUCTS)
print(f"\n  Expected today      StockSense      Habit")
print(f"  wasted units        {w_ss:10.1f} {w_h:10.1f}")
print(f"  profit (EUR)        {p_ss:10.1f} {p_h:10.1f}")
if w_ss < w_h:
    print(f"\n  Following StockSense today saves about {w_h - w_ss:.0f} units of food"
          f" and earns about {p_ss - p_h:.0f} EUR more.\n")
else:
    print(f"\n  Busy day: StockSense orders more so you do not sell out before lunch,"
          f" earning about {p_ss - p_h:.0f} EUR more than your habit.\n")
