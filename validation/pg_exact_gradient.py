"""PG1: Is our REINFORCE estimator an unbiased estimate of the true gradient,
and does a baseline reduce its variance without biasing it?

Test problem with a closed-form objective: a 2-step decision problem with the
same policy network and loss code used for CartPole. State s0 (fixed vector),
action a0 in {0, 1}; then state s1 = one of two fixed vectors depending on a0,
action a1 in {0, 1}; rewards r(s, a) fixed, gamma = 0.95. The expected discounted
return J(theta) = sum over the 4 action sequences of prob * return is computed
exactly and differentiated with autograd: that is the TRUE gradient.
Predictions:
  1. The average of N REINFORCE gradient samples converges to the true gradient,
     with error shrinking like 1/sqrt(N), for b = 0, a constant baseline and the
     exact state-value baseline V_pi(s).
  2. The per-sample variance is lowest with b = V_pi(s), and higher with b = 0;
     because all rewards here are positive, b = 0 is the worst.
  3. Control: a baseline that depends on the ACTION (b = r(s, a)) is biased,
     and the test must detect it.
  4. The exact gradient of the discounted objective weights step t by gamma^t G_t.
     The usual implementation (and our CartPole/Pong training) drops gamma^t and
     uses G_t alone; that estimator is slightly biased (Thomas 2014). The test
     must show the bias for it and none for the gamma^t-weighted estimator.

Run: python -m validation.pg_exact_gradient
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from pg.core import CategoricalPolicy, discounted_returns

OUT = "results/validation"
G = 0.95
S0 = torch.tensor([1.0, 0.0, 0.5, -0.5])
S1 = [torch.tensor([0.0, 1.0, -0.5, 0.5]), torch.tensor([0.5, 0.5, 1.0, 0.0])]
R0 = [1.0, 2.0]                 # r(s0, a0)
R1 = [[3.0, 1.0], [0.5, 2.5]]   # r(s1[a0], a1)


def flat_grad(pol, loss):
    pol.zero_grad()
    loss.backward()
    return torch.cat([p.grad.flatten() for p in pol.parameters()]).clone()


def exact(pol):
    p0 = pol.dist(S0).probs
    J = 0.0
    V1 = []
    for a0 in (0, 1):
        p1 = pol.dist(S1[a0]).probs
        v1 = sum(p1[a1] * R1[a0][a1] for a1 in (0, 1))
        V1.append(v1.item())
        J = J + p0[a0] * (R0[a0] + G * v1)
    V0 = J.item()
    return J, V0, V1


def sample_grad(pol, rng, mode, V0, V1, gamma_t=True):
    a0 = int(rng.random() < pol.dist(S0).probs[1].item())
    a1 = int(rng.random() < pol.dist(S1[a0]).probs[1].item())
    r = [R0[a0], R1[a0][a1]]
    Gt = torch.as_tensor(discounted_returns(np.array(r, np.float32), G))
    if mode == "none":
        b = torch.zeros(2)
    elif mode == "constant":
        b = torch.full((2,), 2.5)
    elif mode == "value":
        b = torch.tensor([V0, V1[a0]])
    else:  # action-dependent (biased) control
        b = torch.tensor(r)
    logp = torch.stack([pol.dist(S0).log_prob(torch.tensor(a0)), pol.dist(S1[a0]).log_prob(torch.tensor(a1))])
    w = torch.tensor([1.0, G]) if gamma_t else torch.ones(2)   # gamma^t weighting of step t
    return flat_grad(pol, -(w * logp * (Gt - b)).sum())


def main():
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(3)
    pol = CategoricalPolicy(4, 2, hidden=16)
    J, V0, V1 = exact(pol)
    true_g = -flat_grad(pol, J) * -1  # gradient of J (ascent direction)
    true_g = -true_g  # our loss is -J-style, so compare with grad of -J
    rng = np.random.default_rng(0)
    N = 20000
    res, curves = {"true_grad_norm": float(true_g.norm())}, {}
    for mode in ["none", "constant", "value", "action_dependent", "none_practical"]:
        m_ = "none" if mode == "none_practical" else mode
        gs = torch.stack([sample_grad(pol, rng, m_, V0, V1, gamma_t=(mode != "none_practical"))
                          for _ in range(N)])
        mean = gs.mean(0)
        se = gs.std(0) / np.sqrt(N)
        rel_err = float((mean - true_g).norm() / true_g.norm())
        z = ((mean - true_g) / (se + 1e-12)).abs()
        ns = np.unique(np.logspace(1.5, np.log10(N), 20).astype(int))
        curves[mode] = [float((gs[:n].mean(0) - true_g).norm() / true_g.norm()) for n in ns]
        res[mode] = {"relative_error_of_mean": rel_err,
                     "max_abs_z_score": float(z.max()), "frac_params_|z|>3": float((z > 3).float().mean()),
                     "total_variance": float(gs.var(0).sum()),
                     "cosine_mean_vs_true": float(torch.nn.functional.cosine_similarity(mean, true_g, 0))}
    base = res["none"]["total_variance"]
    for mode in ["constant", "value", "action_dependent", "none_practical"]:
        res[mode]["variance_vs_no_baseline"] = res[mode]["total_variance"] / base
    res["pass"] = all(res[m]["frac_params_|z|>3"] < 0.03 for m in ["none", "constant", "value"]) and \
        res["action_dependent"]["frac_params_|z|>3"] > 0.2 and res["none_practical"]["frac_params_|z|>3"] > 0.03 and \
        res["value"]["total_variance"] < res["constant"]["total_variance"] < res["none"]["total_variance"]
    with open(f"{OUT}/pg_exact_gradient.json", "w") as f:
        json.dump(res, f, indent=1)
    fig, ax = plt.subplots(figsize=(7, 4))
    for mode, col in [("none", "#e76f51"), ("constant", "#e9c46a"), ("value", "#2a9d8f"),
                      ("action_dependent", "#6d597a"), ("none_practical", "#264653")]:
        ax.loglog(ns, curves[mode], "o-", ms=3, color=col, label={"none": "no baseline", "constant": "constant baseline", "value": "value baseline V(s)",
                     "action_dependent": "action-dependent baseline (biased control)",
                     "none_practical": "no baseline, without the gamma^t factor"}[mode])
    ax.loglog(ns, curves["none"][0] * np.sqrt(ns[0] / ns), "k--", lw=1, label="1/sqrt(N) reference")
    ax.set_xlabel("number of sampled episodes N"); ax.set_ylabel("||mean estimate - true grad|| / ||true grad||")
    ax.set_title("REINFORCE converges to the exact gradient (except the biased control)")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/pg_exact_gradient.png", dpi=150)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
