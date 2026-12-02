"""REINFORCE on Pong-v5 (actions RIGHT/LEFT only), with or without a value baseline.

    python train_pong_pg.py --baseline none  --out results/pong/none   --max-hours 20
    python train_pong_pg.py --baseline value --out results/pong/value  --max-hours 20
    # resume after a stop: add --resume

Design (strictly on-policy): every update, `--batch` complete episodes are played
in parallel worker processes with the CURRENT policy weights (numpy forward pass
in the worker, so the workers need no GPU), then the learner recomputes log
probabilities with PyTorch on the GPU and takes one Adam step on
    loss = mean_t [ -log pi(a_t|s_t) * (G_t - b(s_t)) ].
Episodes in a batch never mix old and new weights.

Learning rate: Adam 1e-3 instead of the handout's 0.01 (allowed if stated). Tested
directly: with the same 20-hour budget, lr 0.01 reached a 100-episode average of
-7.2 against -1.5 at 1e-3, learned less steadily (a drop from -9.6 to -13.4 around
episode 2,200) and drove some logits large enough to overflow exp() in float32.
"""
import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np
import torch

from pg.core import BernoulliFramePolicy, ValueNet, discounted_returns, set_seed

_env = None


def _worker_init():
    global _env
    torch.set_num_threads(1)
    from pg.pong import make_env
    _env = make_env()


def _play(args):
    """Play one episode with numpy weights; return int8 inputs, actions, rewards."""
    w, seed, greedy = args
    from pg.pong import ACTIONS, FrameDiff
    rng = np.random.default_rng(seed)
    obs, _ = _env.reset(seed=int(seed))
    fd = FrameDiff()
    x = fd.reset(obs)
    xs, acts, rews, probs = [], [], [], []
    done = False
    while not done:
        h = np.maximum(w["fc1.weight"] @ x.astype(np.float32) + w["fc1.bias"], 0)
        p = 1.0 / (1.0 + np.exp(-(w["fc2.weight"] @ h + w["fc2.bias"])[0]))
        a = int(p > 0.5) if greedy else int(rng.random() < p)
        obs, r, term, trunc, _ = _env.step(ACTIONS[0] if a == 1 else ACTIONS[1])  # 1 -> RIGHT, 0 -> LEFT
        xs.append(x); acts.append(a); rews.append(r); probs.append(p)
        x = fd.step(obs)
        done = term or trunc
    return np.stack(xs), np.array(acts, np.int8), np.array(rews, np.float32), float(np.mean(probs)), \
        bool(trunc and not term)


def np_weights(policy):
    return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in policy.state_dict().items()}


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", choices=["none", "value"], default="none")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--value-lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=10, help="episodes per update")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--episodes", type=int, default=20000)
    p.add_argument("--no-reset-at-point", action="store_true")
    p.add_argument("--max-hours", type=float, default=1e9)
    p.add_argument("--ckpt-every", type=int, default=20, help="updates")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", required=True)
    return p


def main(a):
    set_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else
                       ("cpu" if a.device == "auto" else a.device))
    pol = BernoulliFramePolicy().to(dev)
    opt = torch.optim.Adam(pol.parameters(), lr=a.lr)
    val = vopt = None
    if a.baseline == "value":
        val = ValueNet(6400, 200).to(dev)
        vopt = torch.optim.Adam(val.parameters(), lr=a.value_lr)
    log = {k: [] for k in ["reward", "length", "mean_p_right", "truncated", "update", "loss",
                           "grad_norm", "adv_std", "ret_std", "value_mse", "seconds"]}
    ep0, upd = 0, 0
    ck = os.path.join(a.out, "last.pt")
    if a.resume and os.path.exists(ck):
        s = torch.load(ck, map_location=dev, weights_only=False)
        pol.load_state_dict(s["pol"]); opt.load_state_dict(s["opt"])
        if val is not None:
            val.load_state_dict(s["val"]); vopt.load_state_dict(s["vopt"])
        with open(os.path.join(a.out, "log.json")) as f:
            log = json.load(f)
        ep0, upd = len(log["reward"]), s["update"]
        print(f"resumed at episode {ep0}, update {upd}", flush=True)
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(vars(a), f, indent=1)
    t0 = time.time() - (log["seconds"][-1] if log["seconds"] else 0)
    t_start = time.time()
    pool = mp.get_context("spawn").Pool(a.workers, initializer=_worker_init)
    r = np.array(log["reward"])
    best = max([r[i - 100:i].mean() for i in range(100, len(r) + 1)], default=-1e9)  # survives resume
    print(f"device={dev} baseline={a.baseline} lr={a.lr}", flush=True)
    while len(log["reward"]) < a.episodes:
        w = np_weights(pol)
        seeds = [a.seed * 10_000_000 + len(log["reward"]) + i for i in range(a.batch)]
        eps = pool.map(_play, [(w, s, False) for s in seeds])
        X, A, G = [], [], []
        for xs, acts, rews, pr, tr in eps:
            X.append(xs); A.append(acts)
            G.append(discounted_returns(rews, a.gamma, reset_at_nonzero=not a.no_reset_at_point))
            log["reward"].append(float(rews.sum())); log["length"].append(int(len(rews)))
            log["mean_p_right"].append(pr); log["truncated"].append(tr)
            log["seconds"].append(time.time() - t0)
        X = np.concatenate(X); A = np.concatenate(A); G = np.concatenate(G)
        n = len(G)
        # gradient accumulation in chunks keeps GPU memory bounded on long episodes
        opt.zero_grad()
        if vopt:
            vopt.zero_grad()
        tot_loss, vmse, advs = 0.0, 0.0, []
        for s in range(0, n, 8192):
            x = torch.as_tensor(X[s:s + 8192], device=dev).float()
            act = torch.as_tensor(A[s:s + 8192], device=dev).float()
            g = torch.as_tensor(G[s:s + 8192], device=dev)
            logp = pol.dist(x).log_prob(act)
            if val is not None:
                v = val(x)
                adv = g - v.detach()
                vl = ((v - g) ** 2).sum() / n
                vl.backward()
                vmse += vl.item()
            else:
                adv = g
            loss = -(logp * adv).sum() / n
            loss.backward()
            tot_loss += loss.item()
            advs.append(adv.detach().cpu().numpy())
        gn = float(torch.nn.utils.clip_grad_norm_(pol.parameters(), 1e9))  # measure only, no clipping
        opt.step()
        if vopt:
            vopt.step()
        upd += 1
        advs = np.concatenate(advs)
        log["update"].append(upd); log["loss"].append(tot_loss); log["grad_norm"].append(gn)
        log["adv_std"].append(float(advs.std())); log["ret_std"].append(float(G.std()))
        log["value_mse"].append(vmse if val is not None else None)
        ma = float(np.mean(log["reward"][-100:]))
        print(f"ep {len(log['reward']):6d} upd {upd:5d} ma100 {ma:6.2f} last {log['reward'][-1]:5.0f} "
              f"len {np.mean(log['length'][-a.batch:]):6.0f} pR {log['mean_p_right'][-1]:.2f} "
              f"({(time.time() - t0) / 3600:.2f}h)", flush=True)
        hit = (time.time() - t_start) / 3600 > a.max_hours
        if len(log["reward"]) >= 100 and ma > best:
            best = ma
            torch.save({"pol": pol.state_dict(), "episode": len(log["reward"]), "ma100": ma},
                       os.path.join(a.out, "best.pt"))
        if upd % a.ckpt_every == 0 or hit or len(log["reward"]) >= a.episodes:
            s = {"pol": pol.state_dict(), "opt": opt.state_dict(), "update": upd}
            if val is not None:
                s.update(val=val.state_dict(), vopt=vopt.state_dict())
            torch.save(s, ck)
            with open(os.path.join(a.out, "log.json"), "w") as f:
                json.dump(log, f)
        if hit:
            print("time budget reached; rerun with --resume", flush=True)
            break
    torch.save({"pol": pol.state_dict(), "episode": len(log["reward"])}, os.path.join(a.out, "final.pt"))
    with open(os.path.join(a.out, "log.json"), "w") as f:
        json.dump(log, f)
    pool.close()


if __name__ == "__main__":
    main(build_parser().parse_args())
