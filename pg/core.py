"""Shared REINFORCE pieces: policies, value baselines, discounted returns, the loss.

Objective (handout): maximise the expected discounted reward of an episode. Its
gradient (REINFORCE, with causality) is
    grad J = E[ sum_t grad log pi(a_t | s_t) * (G_t - b(s_t)) ],
    G_t = sum_{k >= t} gamma^(k - t) r_k        (discounted return-to-go)
Part 1 uses b = 0. Part 2 uses a learned state-value baseline b(s) = V_phi(s),
fitted by regression on G_t. Any b that does not depend on the action leaves the
gradient unbiased, because E_a[grad log pi(a|s)] = 0; validation/ checks both
the unbiasedness and the variance reduction numerically.
Returns are NOT normalised in Part 1: subtracting the batch mean would itself be
a (constant) baseline, which would blur the Part 1 / Part 2 comparison.
"""
import numpy as np
import torch
import torch.nn as nn


def discounted_returns(rewards, gamma, reset_at_nonzero=False):
    """G_t = r_t + gamma * G_{t+1}, computed backwards over one episode.

    reset_at_nonzero: Pong only. Each point ends a rally that is independent of
    the next one, so the return is restarted after every nonzero reward
    (Karpathy 2016); otherwise the -1 for losing point 5 would be credited to
    actions taken during point 4.
    """
    G = np.zeros(len(rewards), dtype=np.float32)
    acc = 0.0
    for t in reversed(range(len(rewards))):
        if reset_at_nonzero and rewards[t] != 0:
            acc = 0.0
        acc = rewards[t] + gamma * acc
        G[t] = acc
    return G


class CategoricalPolicy(nn.Module):
    """CartPole: state (4) -> hidden -> logits over actions."""

    def __init__(self, obs_dim, n_actions, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_actions))

    def dist(self, obs):
        return torch.distributions.Categorical(logits=self.net(obs))


class BernoulliFramePolicy(nn.Module):
    """Pong: 80x80 frame difference (6400) -> 200 ReLU -> P(action = RIGHT).

    Two actions only (RIGHT = env action 2, LEFT = env action 3), so a single
    sigmoid output is the full policy. Weights are Xavier-initialised and the
    output bias starts at 0, so the initial policy is close to 50/50.
    """

    def __init__(self, in_dim=6400, hidden=200):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, 1)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)

    def dist(self, x):
        return torch.distributions.Bernoulli(logits=self.fc2(torch.relu(self.fc1(x))).squeeze(-1))


class ValueNet(nn.Module):
    """State-value baseline V(s), same body shape as the policy."""

    def __init__(self, in_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def pg_loss(logp, returns, baseline=None):
    """Mean over steps of -log pi(a|s) * (G - b). The baseline is detached."""
    adv = returns if baseline is None else returns - baseline.detach()
    return -(logp * adv).mean(), adv


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
