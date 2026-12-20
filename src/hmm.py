"""Hidden Markov Model (3 states) with the fixed numbers from Data_Dictionary.md.
States: 0 = engaged, 1 = neutral, 2 = at risk.   Signals: L=0, M=1, H=2."""
import numpy as np

STATES = ["engaged", "neutral", "at_risk"]
START = np.array([0.55, 0.30, 0.15])
TRANS = np.array([[0.78, 0.18, 0.04],
                  [0.18, 0.62, 0.20],
                  [0.06, 0.19, 0.75]])
EMIT = np.array([[0.08, 0.25, 0.67],    # columns are L, M, H
                 [0.30, 0.48, 0.22],
                 [0.74, 0.21, 0.05]])
SIGNAL_CODE = {"L": 0, "M": 1, "H": 2}


def forward_scaled(obs):
    """Scaled forward algorithm for ONE customer.
    obs = list of signal codes (0,1,2). Returns filtered probabilities and log-likelihood.
    Filtered probability at time t = P(state_t | signals up to t)  (no future signals)."""
    n = len(obs)
    filtered = np.zeros((n, 3))
    loglik = 0.0
    for t in range(n):
        if t == 0:
            alpha = START * EMIT[:, obs[0]]          # initial distribution before 1st signal
        else:
            alpha = (filtered[t - 1] @ TRANS) * EMIT[:, obs[t]]
        scale = alpha.sum()                          # scaling stops numbers becoming 0
        filtered[t] = alpha / scale
        loglik += np.log(scale)
    return filtered, loglik


def forward_many(obs_matrix):
    """Same filter, but for many customers at once (rows = customers, columns = months).
    Returns array [customers, months, 3] of filtered probabilities."""
    n_cust, n_months = obs_matrix.shape
    out = np.zeros((n_cust, n_months, 3))
    for t in range(n_months):
        emit_t = EMIT[:, obs_matrix[:, t]].T         # shape [customers, 3]
        if t == 0:
            alpha = START * emit_t
        else:
            alpha = (out[:, t - 1, :] @ TRANS) * emit_t
        out[:, t, :] = alpha / alpha.sum(axis=1, keepdims=True)
    return out


def greedy_path(obs):
    """Greedy decoding: at every month pick the most likely state given signals so far."""
    filtered, _ = forward_scaled(obs)
    return filtered.argmax(axis=1)


def viterbi_path(obs):
    """Viterbi decoding (log scale): the single most likely whole state sequence."""
    n = len(obs)
    score = np.zeros((n, 3))
    back = np.zeros((n, 3), dtype=int)
    score[0] = np.log(START) + np.log(EMIT[:, obs[0]])
    for t in range(1, n):
        for s in range(3):
            options = score[t - 1] + np.log(TRANS[:, s])
            back[t, s] = options.argmax()
            score[t, s] = options.max() + np.log(EMIT[s, obs[t]])
    path = np.zeros(n, dtype=int)
    path[-1] = score[-1].argmax()
    for t in range(n - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]
    return path


if __name__ == "__main__":
    # numerical check: one forward step by hand for signals L, M
    obs = [0, 1]
    a1 = START * EMIT[:, 0]
    print("Step 1 unscaled alpha:", a1.round(4), " scale:", a1.sum().round(4))
    f1 = a1 / a1.sum()
    a2 = (f1 @ TRANS) * EMIT[:, 1]
    print("Step 2 filtered:", (a2 / a2.sum()).round(4))
    f, ll = forward_scaled(obs)
    print("Code result    :", f[1].round(4), " loglik:", round(ll, 4))
