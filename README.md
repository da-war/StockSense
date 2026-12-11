# StockSense – a learning agent for daily ordering in a campus café

Semester project · Artificial Intelligence · MENDELU FBE · Lecturer: Ing. Michael Štencl, Ph.D.
Team: Rana Dawar Abdullah, Victor Faracine, Rai Fakhar E Alam

## The problem
Small cafés order fresh food every morning by habit. Order too much and it is thrown away;
order too little and it sells out before lunch. Nobody records what happened yesterday.

## The idea
A simulated café with uncertain, weekday-dependent demand, and three agents that decide
the daily order for each product. We compare them on **waste, stock-out days and profit**
over the **same 100 random 30-day scenarios**.

| Agent | Course type | What it does |
|---|---|---|
| Rule | Simple reflex | Orders 12 of everything, every day (the café's habit) |
| Average | Model-based | Remembers sales per weekday, orders the average + 2 |
| **StockSense** | **Learning (Q-learning)** | Learns the best order for each (weekday, recent-sales level) from profit |

## Setup (2 minutes)
```bash
git clone <your-repo-url>   # or unzip the folder
cd stocksense
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run
```bash
python recommend.py   # the morning recommendation a shift lead would see (hero demo)
python demo.py        # plays one week day by day: StockSense vs the fixed rule
python run.py         # trains the agent (~3 s), evaluates all 3 agents, saves results.png
```

## Results (100 scenarios × 30 days, mean ± std)
| Agent | Profit (EUR) | Waste (units) | Stock-out days |
|---|---|---|---|
| Rule (fixed) | 560.9 ± 36.1 | 172.4 ± 12.5 | 20.4 ± 2.9 |
| Average + margin | 657.0 ± 43.8 | 117.3 ± 11.5 | 19.5 ± 2.9 |
| **StockSense (Q-learning)** | **737.3 ± 39.6** | **90.7 ± 15.4** | 20.4 ± 3.6 |

StockSense vs fixed rule: **+31 % profit, −47 % waste, stock-outs unchanged.**
Proposal thresholds were +15 % / −25 % / not worse → all met.

![results](results.png)

## Project structure
```
env.py      the simulated café (states, actions, transition, reward)
agents.py   RuleAgent, AverageAgent, QLearningAgent
run.py      training + evaluation + chart
demo.py     one-week live demo for the presentation
recommend.py  one morning's recommendation vs the habit, with expected waste and profit
```

## How it maps to the course
- **Problem formulation**: initial state (day 1, no stock), actions (order 0–20 per product),
  transition (sell min(stock, demand), waste the rest), goal (max profit over 30 days),
  success criterion (profit − waste cost − stock-out penalty), constraints (perishable, max order).
- **Environment properties**: partially observable, stochastic, sequential, semi-dynamic, discrete.
- **Agent types**: simple reflex → model-based → learning agent.
- **Evaluation**: identical scenarios for every agent, mean ± std, learning curve.

## Honest limitations
- Demand is simulated, not real café data. Parameters are plausible, not measured.
- Tabular Q-learning with a small state space; it would not scale to dozens of products as is.
- The stock-out penalty (1.0 EUR/unit) is an assumption; with a lower penalty the agent
  learns to accept more stock-outs in exchange for less waste – the agent optimises what you reward.

## Tools
Python 3.10+, NumPy, Matplotlib. AI assistants were used for code review and documentation.
