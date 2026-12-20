"""Steps 6 and 7: tabular Q-learning with starter.simulate, and monthly budget allocation."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from starter import simulate, COST, ACTIONS      # supplied simulator (unchanged)

OUT, MODELS = ROOT / "outputs", ROOT / "models"
STEPS = 6                       # six monthly decisions
ALPHA = 0.002                   # learning rate (small, because rewards are lumpy: 0 or 4,500)
GAMMA = 0.95                    # discount factor
EPS_START, EPS_MIN, EPS_DECAY = 1.0, 0.05, 0.99999  # exploration: epsilon = max(0.05, 0.99999**episode)
EPISODES = 600000
SEEDS = [0, 1, 2]


def train_q(start_risks, seed, episodes=EPISODES):
    """Q[risk, remaining_steps, action]. Remaining steps run from 6 down to 1.
    Update:  Q(s,a) <- Q(s,a) + alpha * (reward + gamma * max Q(s',a') - Q(s,a))
    After the last step there is no future, so the continuation value is 0."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((3, STEPS + 1, 6))
    episode_rewards = []
    for ep in range(episodes):
        epsilon = max(EPS_MIN, EPS_START * EPS_DECAY ** ep)
        risk = int(rng.choice(start_risks))            # start from a real predicted customer risk
        total = 0.0
        for remaining in range(STEPS, 0, -1):
            if rng.random() < epsilon:
                action = int(rng.integers(6))          # explore
            else:
                action = int(Q[risk, remaining].argmax())   # exploit
            next_risk, reward = simulate(risk, action, rng)
            if remaining == 1:
                future = 0.0                            # zero continuation after the final step
            else:
                future = Q[next_risk, remaining - 1].max()
            Q[risk, remaining, action] += ALPHA * (reward + GAMMA * future - Q[risk, remaining, action])
            total += reward
            risk = next_risk
        episode_rewards.append(total)
    return Q, np.array(episode_rewards)


def q_update_example(Q):
    """Show ONE Q update with real numbers (high risk, 6 steps left, action SMS)."""
    rng = np.random.default_rng(123)
    risk, remaining, action = 2, STEPS, 2
    old = Q[risk, remaining, action]
    next_risk, reward = simulate(risk, action, rng)
    future = Q[next_risk, remaining - 1].max()
    target = reward + GAMMA * future
    new = old + ALPHA * (target - old)
    text = (f"State: risk=high(2), remaining={remaining}; action={ACTIONS[action]}\n"
            f"Old Q = {old:.2f}; reward = {reward:.2f}; next risk = {next_risk}; max Q(next) = {future:.2f}\n"
            f"Target = reward + gamma*max Q(next) = {reward:.2f} + {GAMMA}*{future:.2f} = {target:.2f}\n"
            f"New Q = old + alpha*(target - old) = {old:.2f} + {ALPHA}*({target:.2f} - {old:.2f}) = {new:.2f}")
    return text


def allocate_budget(risk, remaining, Q, budget, costs=None, rank_by="ratio"):
    """Monthly budget rule (a greedy heuristic):
    1. advantage = Q(action) - Q(wait) for every customer and action
    2. keep only positive advantages that are affordable
    3. rank customer-action pairs by advantage per rupee
    4. give at most ONE action per customer until the budget is used up
    costs: optional new action costs. The advantage is adjusted by the cost change
    (the cost is paid immediately, so a higher cost lowers the advantage rupee-for-rupee)."""
    base = COST.astype(float)
    costs = base if costs is None else np.asarray(costs, dtype=float)
    n = len(risk)
    q_now = Q[risk, remaining, :]                                  # [customers, 6]
    advantage = q_now - q_now[:, [0]] - (costs - base)             # cost adjustment
    actions = np.zeros(n, dtype=int)                               # 0 = wait
    # candidate pairs (skip wait, keep positive advantage)
    cust_idx, act_idx = np.where(advantage[:, 1:] > 0)
    act_idx = act_idx + 1
    cand_cost = costs[act_idx]
    cand_adv = advantage[cust_idx, act_idx]
    ok = (cand_cost > 0) & (cand_cost <= budget)
    cust_idx, act_idx, cand_cost, cand_adv = cust_idx[ok], act_idx[ok], cand_cost[ok], cand_adv[ok]
    ratio = cand_adv / cand_cost                                   # advantage per rupee
    key = ratio if rank_by == "ratio" else cand_adv                 # 'advantage' = extra comparison rule
    order = np.argsort(-key, kind="stable")                        # best first, ties by customer ID
    left = float(budget)
    taken = np.zeros(n, dtype=bool)
    for i in order:
        c, a, cost = cust_idx[i], act_idx[i], cand_cost[i]
        if taken[c] or cost > left:
            continue
        actions[c] = a
        taken[c] = True
        left -= cost
        if left < cand_cost.min():
            break
    return actions, advantage, budget - left


def choose_actions(policy, risk, remaining, Q, budget):
    if policy == "wait":
        return np.zeros(len(risk), dtype=int)
    if policy == "sms_high":                                       # SMS to high risk, same budget cap
        actions = np.zeros(len(risk), dtype=int)
        max_customers = len(risk) if np.isinf(budget) else int(budget // COST[2])
        high = np.where(risk == 2)[0][:max_customers]
        actions[high] = 2
        return actions
    if policy == "q_greedy":                                       # learned policy, no budget limit
        return Q[risk, remaining, :].argmax(axis=1)
    rank_by = "advantage" if policy == "q_budget_value" else "ratio"
    actions, _, _ = allocate_budget(risk, remaining, Q, budget, rank_by=rank_by)   # "q_budget" (brief's rule)
    return actions


def run_policy(policy, start_risk, Q, budget, seed):
    """Simulate 6 months for all customers. One random draw per customer per month,
    in customer ID order (also when waiting), using the SAME seed for every policy."""
    rng = np.random.default_rng(seed)
    risk = start_risk.copy()
    spend, net = 0.0, 0.0
    for month in range(STEPS):
        remaining = STEPS - month
        actions = choose_actions(policy, risk, remaining, Q, budget)
        new_risk = risk.copy()
        for i in range(len(risk)):
            new_risk[i], reward = simulate(int(risk[i]), int(actions[i]), rng)
            net += reward
        spend += COST[actions].sum()
        risk = new_risk
    incremental = net + spend
    roi = 100 * net / spend if spend > 0 else np.nan
    return dict(spend=spend, incremental_contribution=incremental, net_benefit=net, roi_percent=roi)


def evaluate_policies(start_risk, Q, budget, runs=20, first_seed=100):
    rows = []
    for policy in ["q_budget", "q_budget_value", "wait", "sms_high"]:
        for r in range(runs):
            res = run_policy(policy, start_risk, Q, budget, first_seed + r)
            rows.append(dict(policy=policy, budget=budget, run=r, **res))
    return pd.DataFrame(rows)


def summarize(runs_df):
    g = runs_df.groupby(["policy", "budget"])
    out = g[["spend", "incremental_contribution", "net_benefit", "roi_percent"]].agg(["mean", "std"])
    out.columns = [a + "_" + b for a, b in out.columns]
    n = g.size()
    out["ci95_net_benefit"] = 1.96 * out["net_benefit_std"] / np.sqrt(n)
    return out.reset_index()


def main():
    scores = pd.read_csv(OUT / "scores_month22.csv")
    start_risk = scores["risk"].to_numpy(dtype=int)

    # ---- Q-learning with three seeds ----
    tables, curves = [], {}
    for seed in SEEDS:
        Q, rewards = train_q(start_risk, seed)
        tables.append(Q)
        curves[seed] = rewards
        print("seed", seed, "mean reward last 1000 episodes:", rewards[-1000:].mean().round(1))
    Q = np.mean(tables, axis=0)                                    # final agent = average of the 3 seeds
    np.save(MODELS / "q_table.npy", Q)
    np.save(MODELS / "q_tables_by_seed.npy", np.array(tables))
    np.save(OUT / "q_learning_curves.npy", np.array([curves[s] for s in SEEDS]))
    plt.figure(figsize=(8, 4))
    for seed in SEEDS:
        smooth = pd.Series(curves[seed]).rolling(500).mean()
        plt.plot(smooth, label=f"seed {seed}")
    plt.xlabel("training episode"); plt.ylabel("reward per episode (500-episode average)")
    plt.title("Q-learning learning curves"); plt.legend(); plt.tight_layout()
    plt.savefig(OUT / "fig_learning_curves.png", dpi=110); plt.close()
    (OUT / "q_update_example.txt").write_text(q_update_example(Q))
    print(q_update_example(Q))

    # greedy policy table
    pol = []
    for remaining in range(STEPS, 0, -1):
        for risk in range(3):
            pol.append(dict(remaining=remaining, risk=["low", "medium", "high"][risk],
                            best_action=ACTIONS[int(Q[risk, remaining].argmax())],
                            **{ACTIONS[a]: round(Q[risk, remaining, a], 1) for a in range(6)}))
    pd.DataFrame(pol).to_csv(OUT / "q_policy_table.csv", index=False)

    # ---- unconstrained comparison (same start states, same random draws) ----
    rows = []
    for policy in ["q_greedy", "sms_high", "wait"]:
        for r in range(20):
            rows.append(dict(policy=policy, budget=np.inf, run=r, **run_policy(policy, start_risk, Q, np.inf, 100 + r)))
    unc = summarize(pd.DataFrame(rows))
    unc.to_csv(OUT / "policy_unconstrained.csv", index=False)
    print(unc.round(1).to_string())

    # ---- budget-limited comparison: PKR 500,000 and 40% less ----
    all_runs = []
    for budget in [500000, 300000, 20000]:      # 20,000 = stress test where the budget really binds
        all_runs.append(evaluate_policies(start_risk, Q, budget, runs=20))
    runs_df = pd.concat(all_runs)
    runs_df.to_csv(OUT / "policy_runs.csv", index=False)
    summary = summarize(runs_df)
    summary.to_csv(OUT / "policy_results.csv", index=False)
    print(summary.round(1).to_string())

    # month-1 allocation check: budget must never be exceeded
    actions, _, used = allocate_budget(start_risk, STEPS, Q, 500000)
    print("Month 1 allocation: spent", used, " customers treated", int((actions > 0).sum()),
          " actions:", np.bincount(actions, minlength=6))


if __name__ == "__main__":
    main()
