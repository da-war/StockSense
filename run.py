"""
StockSense - train the learning agent, then evaluate all three agents
on the SAME 100 random 30-day scenarios. Prints a table and saves results.png.

Usage:  python run.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env import CafeEnv, PRODUCTS, DAYS
from agents import RuleAgent, AverageAgent, QLearningAgent

N_PRODUCTS = len(PRODUCTS)
TRAIN_EPISODES = 1500
EVAL_SEEDS = range(1000, 1100)   # 100 evaluation scenarios, identical for every agent


def run_episode(env, agent, learn=True):
    obs = env.reset()
    totals = {"profit": 0.0, "waste": 0, "stockouts": 0}
    done = False
    while not done:
        orders = agent.act(obs)
        next_obs, reward, done, info = env.step(orders)
        if learn:
            agent.learn(obs, orders, reward, next_obs, info)
        for k in totals:
            totals[k] += info[k]
        obs = next_obs
    return totals


def train_q_agent():
    agent = QLearningAgent(N_PRODUCTS)
    curve = []
    for ep in range(TRAIN_EPISODES):
        env = CafeEnv(seed=ep)
        t = run_episode(env, agent, learn=True)
        agent.end_episode()
        curve.append(t["profit"])
    agent.greedy()
    return agent, curve


def evaluate(agent, learn):
    """learn=True lets the Average agent build its memory inside each scenario
    (as a real cafe would); the trained Q agent is frozen (greedy)."""
    rows = []
    for seed in EVAL_SEEDS:
        env = CafeEnv(seed=seed)
        if learn:                      # Average agent starts each scenario fresh
            agent.__init__(N_PRODUCTS)
        rows.append(run_episode(env, agent, learn=learn))
    return {k: (np.mean([r[k] for r in rows]), np.std([r[k] for r in rows])) for k in rows[0]}


def main():
    print(f"Training the Q-learning agent for {TRAIN_EPISODES} episodes ...")
    q_agent, curve = train_q_agent()

    agents = [
        (RuleAgent(N_PRODUCTS), False),
        (AverageAgent(N_PRODUCTS), True),
        (q_agent, False),
    ]
    results = {}
    for agent, learn in agents:
        results[agent.name] = evaluate(agent, learn)

    # ---- table ----
    print(f"\nResults over {len(EVAL_SEEDS)} scenarios x {DAYS} days  (mean +/- std)\n")
    print(f"{'Agent':26s} {'Profit':>16s} {'Waste (units)':>16s} {'Stock-out days':>16s}")
    for name, r in results.items():
        print(f"{name:26s} {r['profit'][0]:8.1f} +/-{r['profit'][1]:5.1f} "
              f"{r['waste'][0]:8.1f} +/-{r['waste'][1]:5.1f} "
              f"{r['stockouts'][0]:8.1f} +/-{r['stockouts'][1]:5.1f}")

    base = results[RuleAgent.name]
    best = results[QLearningAgent.name]
    print("\nStockSense vs fixed rule:")
    print(f"  profit     {100*(best['profit'][0]/base['profit'][0]-1):+6.1f} %")
    print(f"  waste      {100*(best['waste'][0]/base['waste'][0]-1):+6.1f} %")
    print(f"  stock-outs {100*(best['stockouts'][0]/base['stockouts'][0]-1):+6.1f} %")

    # ---- chart ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    names = list(results)
    short = ["Rule", "Average", "StockSense"]
    colors = ["#9AA5B1", "#5B8DEF", "#0B4EA2"]
    metrics = [("profit", "Total profit (EUR / 30 days)"), ("waste", "Wasted units / 30 days")]
    ax = axes[0]
    x = np.arange(len(names))
    w = 0.38
    ax.bar(x - w/2, [results[n]["profit"][0] for n in names], w, color=colors, label="Profit")
    ax.set_xticks(x); ax.set_xticklabels(short); ax.set_ylabel("Profit (EUR)")
    ax2 = ax.twinx()
    ax2.bar(x + w/2, [results[n]["waste"][0] for n in names], w, color=colors, alpha=0.45, hatch="//", label="Waste")
    ax2.set_ylabel("Wasted units")
    ax.set_title("Three agents on the same 100 scenarios")
    ax.spines["top"].set_visible(False); ax2.spines["top"].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#0B4EA2", label="Profit (left axis)"),
                       Patch(facecolor="#0B4EA2", alpha=0.45, hatch="//", label="Waste (right axis)")],
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)

    ax = axes[1]
    window = 50
    smooth = np.convolve(curve, np.ones(window)/window, mode="valid")
    ax.plot(smooth, color="#0B4EA2")
    ax.axhline(base["profit"][0], color="#9AA5B1", ls="--", label="Fixed rule")
    ax.set_xlabel("Training episode"); ax.set_ylabel("Profit per episode (EUR)")
    ax.set_title("StockSense learns over time")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig("results.png", dpi=150)
    print("\nChart saved to results.png")

    # ---- what the agent actually learned (demo-friendly) ----
    print("\nLearned policy: order quantity per weekday (given typical sales the day before):")
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    for i, p in enumerate(PRODUCTS):
        row = []
        for wd in range(7):
            typical_prev = p["mean"][(wd - 1) % 7]           # what yesterday usually sold
            b = q_agent.bucket(typical_prev)
            row.append(int(np.argmax(q_agent.Q[i, wd, b])))
        print(f"  {p['name']:10s} " + "  ".join(f"{d}:{q:2d}" for d, q in zip(days, row)))
    print("  (fixed rule orders 12 of everything, every day)")


if __name__ == "__main__":
    main()
