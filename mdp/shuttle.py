"""Shuttle dispatching MDP and three exact solvers.

Model (assumptions stated in the report):
  state      s in {0, ..., S_MAX} = customers waiting at the decision epoch (S_MAX = 200)
  action     a in {0 = wait, 1 = dispatch}
  cost       c(s, a) = cf * a + ch * max(s - K * a, 0)
             (the holding cost is charged on the customers still waiting after the decision)
  transition s' = min(max(s - K * a, 0) + A_t, S_MAX), A_t ~ Unif{1..5}
             (arrivals that would push the queue above S_MAX are turned away)
  objective  minimise expected discounted cost, gamma = 0.95; reward = -cost.
Values are reported as expected discounted COST (lower is better).
Ties in Q are broken toward "wait" (a = 0), the cheaper action to take.
"""
import numpy as np


class ShuttleMDP:
    def __init__(self, K=15, cf=100.0, ch=2.0, arrivals=(1, 2, 3, 4, 5), probs=None, s_max=200,
                 gamma=0.95):
        self.K, self.cf, self.ch, self.gamma, self.s_max = K, float(cf), float(ch), gamma, s_max
        self.arr = np.asarray(arrivals)
        self.p_arr = np.full(len(self.arr), 1 / len(self.arr)) if probs is None else np.asarray(probs)
        self.S = s_max + 1
        self.states = np.arange(self.S)
        # cost[s, a] and transition P[a, s, s']
        self.cost = np.zeros((self.S, 2))
        self.P = np.zeros((2, self.S, self.S))
        for a in (0, 1):
            rem = np.maximum(self.states - self.K * a, 0)
            self.cost[:, a] = self.cf * a + self.ch * rem
            for x, p in zip(self.arr, self.p_arr):
                self.P[a, self.states, np.minimum(rem + x, s_max)] += p
        assert np.allclose(self.P.sum(2), 1.0)

    def q_values(self, V):
        return self.cost + self.gamma * np.stack([self.P[a] @ V for a in (0, 1)], axis=1)

    def greedy(self, V):
        Q = self.q_values(V)
        return (Q[:, 1] < Q[:, 0] - 1e-12).astype(int), Q  # tie -> wait

    def evaluate(self, policy):
        """Exact policy evaluation: solve (I - gamma P_pi) V = c_pi."""
        P = self.P[policy, self.states]
        c = self.cost[self.states, policy]
        return np.linalg.solve(np.eye(self.S) - self.gamma * P, c)


def enumerate_finite(mdp, T=500):
    """Backward induction over T periods with zero terminal cost.

    Returns V[t, s] for t = 0..T and the (time-dependent) optimal policy pi[t, s].
    """
    V = np.zeros((T + 1, mdp.S))
    pi = np.zeros((T, mdp.S), dtype=int)
    for t in range(T - 1, -1, -1):
        pi[t], Q = mdp.greedy(V[t + 1])
        V[t] = Q[mdp.states, pi[t]]
    return V, pi


def value_iteration(mdp, eps=1e-8, max_iter=100_000, V0=None):
    """V_{k+1} = min_a Q_k. Stops when ||V_{k+1} - V_k|| < eps (1 - gamma) / (2 gamma),
    which guarantees the greedy policy is eps-optimal (Puterman Thm 6.3.1)."""
    V = np.zeros(mdp.S) if V0 is None else V0.copy()
    tol = eps * (1 - mdp.gamma) / (2 * mdp.gamma)
    hist = [V.copy()]
    for k in range(max_iter):
        pi, Q = mdp.greedy(V)
        Vn = Q[mdp.states, pi]
        hist.append(Vn.copy())
        if np.max(np.abs(Vn - V)) < tol:
            V = Vn
            break
        V = Vn
    pi, _ = mdp.greedy(V)
    return V, pi, k + 1, hist


def policy_iteration(mdp, pi0=None, max_iter=1000):
    """Exact evaluation + greedy improvement until the policy is stable."""
    pi = np.zeros(mdp.S, dtype=int) if pi0 is None else pi0.copy()
    trace = []
    for k in range(max_iter):
        V = mdp.evaluate(pi)
        new_pi, _ = mdp.greedy(V)
        trace.append({"iteration": k, "n_dispatch_states": int(new_pi.sum()),
                      "threshold": threshold_of(new_pi), "V0": float(V[0]),
                      "changed": int((new_pi != pi).sum())})
        if np.array_equal(new_pi, pi):
            return V, pi, k + 1, trace
        pi = new_pi
    raise RuntimeError("policy iteration did not converge")


def threshold_of(pi):
    """Smallest s at which the policy dispatches, or None if it never dispatches."""
    idx = np.flatnonzero(pi)
    return int(idx[0]) if len(idx) else None


def is_threshold_policy(pi):
    """True if pi is 0 below some s* and 1 from s* on (monotone)."""
    return bool(np.all(np.diff(pi) >= 0))


def simulate(mdp, policy, s0, T, rng):
    """Discounted cost of one T-period trajectory (Monte Carlo check of V)."""
    s, tot, disc = s0, 0.0, 1.0
    for _ in range(T):
        a = policy[s]
        rem = max(s - mdp.K * a, 0)
        tot += disc * (mdp.cf * a + mdp.ch * rem)
        s = min(rem + rng.choice(mdp.arr, p=mdp.p_arr), mdp.s_max)
        disc *= mdp.gamma
    return tot
