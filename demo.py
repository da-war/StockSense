"""
StockSense - live demo for the presentation.
Trains the agent quickly, then plays ONE week day by day, printing what
StockSense orders, what the fixed rule would have ordered, and what happened.

Usage:  python demo.py
"""
from env import CafeEnv, PRODUCTS
from agents import RuleAgent
from run import train_q_agent, N_PRODUCTS

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

print("Training StockSense (about 3 seconds) ...")
agent, _ = train_q_agent()
rule = RuleAgent(N_PRODUCTS)

# Two copies of the same cafe (same seed) -> identical customer demand every day,
# so we can compare the two agents on exactly the same week.
env, env_rule = CafeEnv(seed=2026), CafeEnv(seed=2026)
obs = env.reset(); env_rule.reset()
tot = {"ss": 0.0, "rule": 0.0, "ss_waste": 0, "rule_waste": 0}
print("\nOne week at the cafe  (order -> sold | wasted)\n")
print(f"{'Day':4s} {'Product':10s} {'StockSense':>18s} {'Fixed rule':>18s}")
for d in range(7):
    orders = agent.act(obs)
    rule_orders = rule.act(obs)
    _, _, _, info = env.step(orders)
    _, _, _, info_r = env_rule.step(rule_orders)
    for i, p in enumerate(PRODUCTS):
        sold = int(env.last_sales[i]); sold_r = int(env_rule.last_sales[i])
        print(f"{DAYS[d]:4s} {p['name']:10s} {orders[i]:4d} -> {sold:2d} | waste {orders[i]-sold:2d}"
              f"   {rule_orders[i]:4d} -> {sold_r:2d} | waste {rule_orders[i]-sold_r:2d}")
    obs = env.observe()
    tot["ss"] += info["profit"]; tot["rule"] += info_r["profit"]
    tot["ss_waste"] += info["waste"]; tot["rule_waste"] += info_r["waste"]
print(f"\nWeek profit: StockSense {tot['ss']:.0f} EUR  vs  fixed rule {tot['rule']:.0f} EUR")
print(f"Week waste:  StockSense {tot['ss_waste']} units  vs  fixed rule {tot['rule_waste']} units")
