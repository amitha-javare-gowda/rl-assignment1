"""Section content for make_report.py (text, tables, validation write-ups)."""
import os

import numpy as np


def M():
    import make_report as m
    return m


def edge_shuttle():
    return [["Edge case", "Why it matters", "How it is handled / verified"]] + [
        ["Queue cap at 200", "Arrivals at s = 200 have nowhere to go; a model that lets s exceed 200 has a different state space.",
         "Arrivals beyond 200 are turned away (stated). Rerunning with a cap of 400 gives an identical policy and values for s <= 150 (S8)."],
        ["Dispatch from s = 0", "An empty shuttle costs 100 and helps nobody.", "Allowed by the model but never chosen: Q(0, dispatch) - Q(0, wait) = +100."],
        ["Partly full shuttle (s < K)", "The optimal threshold could be anywhere below K.", "Allowed; the optimum is s* = 13 < K, and S2 confirms no other threshold is better."],
        ["Ties between actions", "Policy plots would flicker between equal actions.", "Ties broken toward 'wait'; no exact ties occur at the optimum."],
        ["Order of cost and arrivals", "Charging holding cost before or after arrivals changes V.", "Holding cost on the customers left after the dispatch, before arrivals (handout); stated as assumption 1."],
        ["Finite-horizon end effects", "With T = 500 the last periods should behave differently.", "Enumeration keeps a time-dependent policy; Figure 4 shows no dispatch in the last 3 periods."],
        ["Stopping rule of value iteration", "Stopping on a small change does not by itself bound the policy's error.", "Uses the epsilon(1 - gamma)/(2 gamma) rule, which guarantees an epsilon-optimal policy; checked against exact PI (S1)."],
        ["Policy iteration cycling", "With inexact evaluation or ties PI can cycle.", "Exact linear-solve evaluation, deterministic tie-break; converges in 6 iterations, V(0) falls every time."],
        ["gamma = 0 and T = 1", "Degenerate cases must reduce to myopic decisions.", "Both give 'never dispatch' (saving at most 30 < 100), as predicted (S5)."],
    ]


def shuttle_validation(v):
    m = M()
    P, table, fig, bullets = m.P, m.table, m.fig, m.bullets
    if not v:
        return [P("<i>[shuttle_checks.json missing]</i>")]
    s1, s2, s3, s4, s5, s6, s7, s8 = (v[k] for k in ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"])
    out = [P("Run with <font face='Courier'>python -m validation.shuttle_checks</font>. Each test was written down with "
             "its expected outcome before running it; all of them passed.")]
    out += [table([["Test", "Prediction", "Result"],
                   ["S1 agreement", "VI from V = 0 for 500 sweeps is the same computation as enumeration with T = 500; both match PI within the VI tolerance",
                    f"enumeration vs 500 VI sweeps: {s1['enum_T500_vs_VI_500_sweeps']:.0e}; VI vs PI: {s1['VI_vs_PI']:.0e} (truncation bound {s1['truncation_bound']:.0e}); policies identical: {s1['policies_equal']}"],
                   ["S2 brute force", "Evaluating all 202 threshold policies exactly, the best is PI's, and none beats V*",
                    f"best threshold {s2['best_threshold_by_brute_force']}; best at every state: {s2['best_is_best_at_every_state']}; thresholds 11 and 15 cost {s2['cost_of_k_minus_2_at_s0']:.1f} and {s2['cost_of_k_plus_2_at_s0']:.1f} more from s = 0"],
                   ["S3 Monte Carlo", "Simulated discounted cost of the optimal policy matches V*(s0) within the 95% CI",
                    "; ".join(f"s0 = {k}: {d['mc_mean']:.1f} &plusmn; {d['ci95']:.1f} vs {d['V_star']:.1f}" for k, d in s3.items())],
                   ["S4 exact identity", "For s >= 13 with s - 15 < 13: V*(s) - V*(s - 15) = cf = 100",
                    f"holds for s = {s4['states'][0]}..{s4['states'][-1]}, largest deviation {s4['max_abs_dev_from_cf']:.0e}"],
                   ["S5 limiting cases", "cf = 0: dispatch for s >= 1; ch = 0: never; gamma = 0 and T = 1: never; A = 15 always: V(15) = cf/(1 - gamma) = 2000",
                    f"cf = 0: s >= {s5['cf0_threshold']}; ch = 0: {s5['ch0_threshold'] or 'never'}; gamma = 0: {s5['gamma0_threshold'] or 'never'}; T = 1: {s5['T1_threshold'] or 'never'}; V(15) = {s5['det15_V15']:.2f}"],
                   ["S6 comparative statics", "s* rises with cf and K, falls with ch",
                    "cf 25/50/100/200/400: " + "/".join(str(t) for _, t in s6["cf"]) + "; ch 0.5/1/2/4/8: " +
                    "/".join(str(t) for _, t in s6["ch"]) + "; K 5/10/15/20/30: " + "/".join(str(t) for _, t in s6["K"])],
                   ["S7 contraction", "||V_k - V*|| <= gamma^k ||V_0 - V*||",
                    f"bound holds at every sweep; measured rate {s7['empirical_rate_last_100']:.4f} per sweep (gamma = 0.95)"],
                   ["S8 state cap", "A cap of 400 instead of 200 changes nothing the policy visits",
                    f"same policy: {s8['same_policy_all_200']}; max |V difference| for s <= 150: {s8['max_abs_V_diff_s_le_150']:.0e}"]],
                  [1.1, 2.6, 3.1], font=7.6)]
    out += fig(f"{m.V}/shuttle_threshold_bruteforce.png", "Figure 5. S2: exact value from s = 0 of every threshold policy "
               "'dispatch iff s >= k'; the minimum is at k = 13, the policy found by all three solvers.", 5.4)
    out += fig(f"{m.V}/shuttle_vi_contraction.png", "Figure 6. S7: value iteration error against the gamma^k bound.", 5.4)
    rows = [["t", "s", "action", "cost", "arrivals", "next s", "V(s)", "Q(dispatch) - Q(wait)"]] + \
        [[r["t"], r["s"], r["action"], r["cost"], r["arrivals"], r["next_s"], r["V(s)"], r["Q_dispatch_minus_Q_wait"]]
         for r in v["S9"]]
    out += [P("<b>S9 First 10 steps</b> of a simulated trajectory under the optimal policy, starting empty:"),
            table(rows, [0.4, 0.5, 0.8, 0.6, 0.7, 0.6, 0.9, 1.5], font=7.6),
            P("The queue grows by the arrivals while Q(dispatch) &minus; Q(wait) is positive and shrinks toward 0 as "
              "customers accumulate; the first dispatch happens exactly when s reaches 13 or more and the gap turns "
              "negative, after which the queue is emptied (or reduced by 15) and the cycle restarts.")]
    out += [P("<b>Why the solution is right, in one paragraph.</b> Three independent algorithms agree to 5e-9; an "
              "exhaustive search over the policy class the solution belongs to finds the same policy; simulation, which "
              "shares no code with the linear algebra, reproduces the values; an exact algebraic identity of the problem "
              "holds to 1e-13; and every limiting case and parameter change moves the answer in the direction the "
              "economics of the problem predicts.")]
    return out


def cartpole_section():
    m = M()
    P, H1, H2, table, fig, f = m.P, m.H1, m.H2, m.table, m.fig, m.f
    s = m.J(f"{m.R}/cartpole/summary.json")
    out = [m.PageBreak(), P("4. CartPole-v1 (&gamma; = 0.95)", H1)]
    if not s:
        return out + [P("<i>[CartPole results missing]</i>")]

    def tab(b):
        return table([["Seed", "best MA-100", "final MA-100", "first episode MA-100 >= 475",
                       "500 rollouts, best checkpoint", "500 rollouts, final model"]] +
                     [[r["seed"], f(r["best_ma100"], 1), f(r["final_ma100"], 1), r["first_ep_ma100_475"] or "never",
                       f"{f(r['eval_best_mean'], 1)} &plusmn; {f(r['eval_best_std'], 1)}",
                       f"{f(r['eval_final_mean'], 1)} &plusmn; {f(r['eval_final_std'], 1)}"] for r in s[b]],
                     [0.5, 0.9, 0.9, 1.5, 1.5, 1.5], font=7.8)
    n0 = s["none"][0]
    out += [P("4.1 Part 1: no baseline", H2),
            P(f"Five seeds, Adam lr 0.01 (handout), one update per episode, 1,500 episodes. Seed 0 is shown below; the "
              f"table lists every seed. For each run two models are rolled out for 500 episodes: the checkpoint with the "
              f"best 100-episode training average, and the final model.")]
    out += fig(f"{m.F}/cartpole_none_seed0.png", "Figure 7 (Part 1). CartPole, no baseline, seed 0: episode reward and "
               "its 100-episode moving average.", 6.2)
    out += fig(f"{m.R}/cartpole/none_seed0/eval_best/eval_hist_sampled.png",
               f"Figure 8 (Part 1). 500 rollouts of the best checkpoint of seed 0: mean {f(n0['eval_best_mean'])}, "
               f"std {f(n0['eval_best_std'])}.", 4.4)
    out += [tab("none"),
            P("<b>Discussion.</b> Basic REINFORCE can solve CartPole: seeds 0 and 2 reach a 100-episode average of 500, and "
              "their best checkpoints score 500 &plusmn; 0 on all 500 rollouts. But <b>every seed eventually collapses</b> to "
              "about 9 steps per episode, the length of an episode in which the cart is pushed the same way every step, and "
              "never recovers; three seeds collapse before ever solving the task. The final models therefore score ~9.3 on "
              "the rollouts. This is the high-variance problem the handout describes, in its most extreme form: every "
              "return is positive, so every sampled action is reinforced, and once the policy becomes deterministic it "
              "stops exploring and the gradient vanishes. Section 7 (PG3) tests this explanation against two alternatives.")]
    v0 = s["value"][0]
    out += [P("4.2 Part 2: value baseline", H2)]
    out += fig(f"{m.F}/cartpole_value_seed0.png", "Figure 9 (Part 2). CartPole, value baseline, seed 0: episode reward "
               "and its 100-episode moving average.", 6.2)
    out += fig(f"{m.R}/cartpole/value_seed0/eval_final/eval_hist_sampled.png",
               f"Figure 10 (Part 2). 500 rollouts of the final model of seed 0: mean {f(v0['eval_final_mean'])}, "
               f"std {f(v0['eval_final_std'])}.", 4.4)
    out += [tab("value")]
    out += fig(f"{m.F}/cartpole_all_seeds.png", "Figure 11 (non-standard). 100-episode moving average for every seed "
               "of each variant.", 6.9)
    fin = [r["eval_final_mean"] for r in s["value"]]
    hits = [r["first_ep_ma100_475"] for r in s["value"]]
    out += [P(f"<b>Discussion.</b> With the value baseline <b>all 5 seeds solve the task and none collapses</b>: the "
              f"100-episode average first reaches 475 after {min(hits)} to {max(hits)} episodes, and the final models score "
              f"{min(fin):.1f} to {max(fin):.1f} on 500 rollouts (Part 1: 9.3). Training is not perfectly smooth: averages "
              "occasionally dip to 300-400 and recover, because a policy that balances for 500 steps is still updated on "
              "single episodes with a noisy advantage. The constant baseline (moving average of returns) also prevents the "
              "collapse, but its final models are less reliable (one seed ends at 328), because a constant cannot tell an "
              "episode that is going well from one that is about to fail; V(s) can. The variance reduction itself is measured "
              "on identical episodes in PG2 (92-98% once V is trained).")]
    return out


def pong_section():
    m = M()
    P, H1, H2, table, fig, f = m.P, m.H1, m.H2, m.table, m.fig, m.f
    s = m.J(f"{m.R}/pong/summary.json")
    out = [m.PageBreak(), P("5. Pong-v5 (&gamma; = 0.99)", H1)]
    rnd = m.J(f"{m.V}/pg_trace_pong_checks.json")
    if not s:
        return out + [P("<font color='#c0392b'><b>[Pong results pending: copy results/pong from deepdish and rerun "
                        "plots_pg.py and make_report.py.]</b></font>")]
    out += [P(PONG_TEXT["setup"])]
    fno = iter(range(12, 20))
    for b, fn, ttl in [("none", "Part 1", "no baseline"), ("value", "Part 2", "value baseline")]:
        if b not in s:
            continue
        ev = m.J(f"{m.R}/pong/{b}/eval_sampled.json")
        out += [P(f"5.{1 if b == 'none' else 2} {fn}: {ttl}", H2),
                P(f"{s[b]['episodes']:,} training episodes in {s[b]['hours']:.1f} hours; best 100-episode average "
                  f"{f(s[b]['best_ma100'], 1)}, final {f(s[b]['final_ma100'], 1)}." +
                  (f" 500 rollouts of the best checkpoint: <b>mean {ev['mean']:.2f}, std {ev['std']:.2f}</b>, "
                   f"{100 * ev['frac_win']:.0f}% of games won (random policy: {rnd['PG5_d_random']['mean']:.1f})."
                   if ev and rnd else ""))]
        out += fig(f"{m.F}/pong_{b}.png", f"Figure {next(fno)}. Pong-v5 ({fn}), {ttl}: episode reward and its 100-episode moving average.", 6.2)
        out += fig(f"{m.R}/pong/{b}/eval_hist_sampled.png", f"Figure {next(fno)}. Pong-v5, {ttl}: histogram of 500 evaluation episodes.", 4.4)
    out += fig(f"{m.F}/pong_compare.png", "Figure 16 (non-standard). Pong-v5. Left: learning speed with and without the baseline. "
               "Right: in the value-baseline run, the spread of the returns G_t and of the advantages G_t - V(s_t) "
               "on the same batches.", 6.9)
    out += [P(PONG_TEXT["discussion"])]
    return out


PONG_TEXT = {
    "setup": "Each run had one GTX 1080 card on deepdish and a 20-hour wall-clock budget; 10 episodes are collected in "
             "parallel worker processes per update, all with the current weights. Throughput falls as the agent improves "
             "because games get longer (about 1,000 steps when losing 21-0, about 4,000 when the score is close), so the "
             "budget bought 2,170 to 2,570 episodes per run rather than the 12,000 the scripts allow. Both main runs were "
             "still improving when the budget ended. The evaluation uses the best checkpoint (the latest one in both runs). "
             "A random policy scores about -20.6.",
    "discussion": "<b>Discussion.</b> Both versions learn Pong from pixels, and the value baseline learns markedly faster. "
                  "Measured by when the 100-episode average first passes a level: -15 at episode 1,437 with the baseline vs "
                  "2,011 without; -10 at 1,595 vs 2,263; 0 (winning as often as losing) at 1,989 with the baseline, never "
                  "without. At equal episodes the gap is large (about -3 vs -17 at episode 1,800). After the full 20 hours "
                  "the baseline run averages +1.7 and wins 58% of its last 100 games; the run without baseline averages "
                  "-1.7 and wins 40%, with 400 more episodes. All three runs spend roughly the first 1,000 episodes near "
                  "-20: rewards are sparse, and the policy must first learn to return the ball at all before any rally is "
                  "won. The right-hand panel shows why the baseline helps once learning starts: on identical batches, the "
                  "spread of the raw returns grows to 0.62 as rallies get longer and outcomes more varied, while the "
                  "advantages G<sub>t</sub> &minus; V(s<sub>t</sub>) stay near 0.40, about 35% less. In the first ~50 updates, "
                  "while V is still untrained, the advantages are actually noisier than the returns, which matches PG2 on "
                  "CartPole (an untrained baseline does not help).<br/><br/>"
                  "<b>Learning rate.</b> The handout's Adam lr 0.01 was run for the same 20 hours (no baseline). It learns, but "
                  "more slowly and less steadily: best 100-episode average -7.2 vs -1.5 at lr 0.001, with a collapse from -9.6 "
                  "to -13.4 around episode 2,200, and some output logits grew large enough to overflow exp() in the numpy "
                  "worker (the sigmoid then returns exactly 0 or 1). With a 1.3M-parameter network, 0.01 moves every weight "
                  "too far per update. Hence lr 0.001 for both reported runs.",
}


def edge_pg():
    return [["Edge case", "Why it matters", "How it is handled / verified"]] + [
        ["All returns positive (CartPole)", "Without a baseline every sampled action is reinforced; a deterministic policy stops exploring.",
         "Observed (all 5 seeds collapse); explained and fixed by the baseline (PG3)."],
        ["Time-limit truncation at 500", "Treating step 500 as a failure would teach the agent that balancing is bad.",
         "With gamma = 0.95 a return 500 steps out is weighted 0.95^500 ~ 0, so G_t is unaffected; truncation is logged separately."],
        ["gamma^t factor", "The exact gradient of the discounted objective weights step t by gamma^t; most code drops it.",
         "Kept the standard estimator (otherwise late steps get no learning signal) and measured its bias (PG1)."],
        ["Per-episode averaging", "Averaging over steps weights short and long episodes equally (a bias).", "Tested against summing over steps (PG3)."],
        ["Baseline leakage", "If V is fitted on the same returns before the advantage is computed, or receives policy gradients, the update is biased.",
         "Advantage uses V from before its update, detached; V has its own optimiser (PG1 shows no bias)."],
        ["Action-dependent baseline", "Would bias the gradient.", "Not used; PG1 shows the bias such a baseline would cause."],
        ["Pong: first frame", "No previous frame for the difference; using the raw frame looks like a jump.", "First input is all zeros (PG5b)."],
        ["Pong: credit across points", "A loss in rally 5 should not be blamed on actions in rally 4.", "Return restarted after every point (PG5c)."],
        ["Pong: restricted action set", "The network must choose only RIGHT/LEFT; NOOP/FIRE must never be sent.",
         "One sigmoid output mapped to env actions 2/3, checked against the env's own action meanings (PG5e)."],
        ["Pong: long episodes in memory", "A good agent's games last 5,000+ steps; 10 of them as float32 frames is ~2 GB.",
         "Frame differences stored as int8 ({-1, 0, 1}), gradients accumulated in chunks of 8,192 steps."],
        ["Pong: on-policy batches", "Mixing episodes from old and new weights biases REINFORCE.", "Each update collects 10 complete episodes with the current weights only."],
        ["Pong: run interrupted", "Multi-hour jobs on a shared server.", "Checkpoint every 20 updates, --max-hours, --resume (tested)."],
        ["GPU compatibility", "Default PyTorch has no kernels for deepdish's GTX 1080 (sm_61).", "setup_env.sh installs the CUDA 12.6 build when it detects a 1080."],
        ["Evaluation leakage", "Re-using training seeds would overstate performance.", "Evaluation seeds start at 900,000,000, disjoint from training."],
    ]


def pg_validation():
    m = M()
    P, H2, table, fig, bullets, f = m.P, m.H2, m.table, m.fig, m.bullets, m.f
    out = []
    e = m.J(f"{m.V}/pg_exact_gradient.json")
    out += [P("7.1 PG1: REINFORCE estimates the exact gradient; baselines are unbiased and reduce variance", H2),
            P("A two-step problem whose expected discounted return J(&theta;) has a closed form, using the same policy class "
              "and loss code. The true gradient is obtained by differentiating J exactly; 20,000 REINFORCE samples per "
              "estimator are compared with it. Predictions: unbiased for b = 0, constant b and b = V(s) (|z| &lt; 3 for "
              "every parameter), variance lowest with V(s), a deliberately action-dependent baseline is biased, and dropping "
              "the &gamma;<sup>t</sup> factor introduces a small bias.")]
    if e:
        out += [table([["Estimator", "relative error of the mean", "parameters with |z| > 3", "total variance", "vs no baseline"]] +
                      [[n, f(e[k]["relative_error_of_mean"], 3), f"{100 * e[k]['frac_params_|z|>3']:.0f}%",
                        f(e[k]["total_variance"], 2), f(e[k].get("variance_vs_no_baseline", 1.0), 3)]
                       for k, n in [("none", "no baseline"), ("constant", "constant baseline"), ("value", "value baseline V(s)"),
                                    ("action_dependent", "action-dependent (control)"),
                                    ("none_practical", "no baseline, without gamma^t")]],
                      [2.0, 1.4, 1.3, 1.0, 1.0]),
                P("All predictions hold. The three valid estimators are unbiased (no parameter beyond 3 standard errors), and "
                  f"V(s) cuts the variance to {100 * e['value']['variance_vs_no_baseline']:.0f}% of the no-baseline value "
                  f"(constant: {100 * e['constant']['variance_vs_no_baseline']:.0f}%). The action-dependent baseline points "
                  "the wrong way (cosine &minus;0.78 with the true gradient). Dropping &gamma;<sup>t</sup>, as the training code does, "
                  "biases 9% of parameters beyond 3 standard errors while keeping the direction (cosine 0.999); this is the "
                  "known price of the standard estimator, accepted because with &gamma;<sup>t</sup> a CartPole step 100 steps "
                  "into an episode would get weight 0.006.")]
    out += fig(f"{m.V}/pg_exact_gradient.png", "Figure 17. PG1: error of the averaged REINFORCE gradient against the "
               "exact gradient as the number of samples grows.", 5.4)
    v = m.J(f"{m.V}/pg_cartpole_variance.json")
    out += [P("7.2 PG2: gradient variance on real CartPole policies", H2),
            P("Snapshots of a value-baseline run (episodes 1, 250, 500, 1000) are frozen; 300 episodes are sampled from each "
              "and the per-episode gradient is computed with no baseline, a leave-one-out constant baseline and the "
              "snapshot's own V(s), on the same episodes. Prediction: the value baseline gives the lowest variance once V is "
              "trained, and almost no reduction at episode 1, when V is still random.")]
    if v:
        out += [table([["Snapshot", "mean episode length", "variance ratio, constant / none", "variance ratio, V(s) / none"]] +
                      [[k, f"{r['mean_length']:.0f}", f(r["constant"]["variance_ratio_vs_none"], 3),
                        f(r["value"]["variance_ratio_vs_none"], 3)] for k, r in v.items()], [1.0, 1.5, 2.0, 2.0]),
                P("As predicted: at episode 1 the untrained V removes only 7% of the variance (the constant removes 42%); "
                  "from episode 250 on V(s) removes 92-98%. Near the optimum V and the constant perform alike because the "
                  "return from almost every state is ~20.")]
    c = m.J(f"{m.V}/pg_collapse.json")
    out += [P("7.3 PG3: why does REINFORCE without a baseline collapse?", H2),
            P("Three hypotheses, each tested by changing one thing (collapse = final 100-episode average below 20): "
              "H1 Adam's normalised steps keep pushing a nearly deterministic policy (test: plain SGD); H2 averaging over "
              "the steps of an episode gives a 9-step failure the same weight as a 500-step success (test: sum instead); "
              "H3 with only positive weights every sampled action is reinforced and a deterministic policy is absorbing "
              "(test: baselines).")]
    if c:
        out += [table([["Variant", "seeds collapsed", "final MA-100 per seed"]] +
                      [[k, f"{d['collapsed']} / {d['seeds']}", ", ".join(f"{x:.0f}" for x in d["final_ma100"])]
                       for k, d in c.items()], [3.0, 1.1, 2.6]),
                P("H1 is refuted: SGD collapses in 3 of 3 seeds, so it is not an artefact of Adam. H2 explains part of it: "
                  "summing over steps collapses in 2 of 5 seeds instead of 5 of 5, but those runs also learn slowly and none "
                  "solves the task. H3 is supported: with either baseline 0 of 10 runs collapse, and the right panel of "
                  "Figure 18 shows the mechanism, the policy at the upright state staying stochastic with a baseline and "
                  "being driven to probability 1e-6 without one.")]
    out += fig(f"{m.V}/pg_collapse.png", "Figure 18 (non-standard). PG3: learning curves of every run (left) and how close "
               "the policy is to deterministic at the upright state (right, log scale).", 6.9)
    t = m.J(f"{m.V}/pg_trace_pong_checks.json")
    out += [P("7.4 PG4: the first 10 steps", H2)]
    if t:
        for k, nm in [("start", "untrained (episode 1)"), ("end", "trained (episode 1,500)")]:
            tr = t["PG4"][k]
            out += [P(f"<b>{nm}</b>, same start state; episode length {tr['length']}; G<sub>t</sub> matches "
                      f"(1 &minus; &gamma;<sup>T&minus;t</sup>)/(1 &minus; &gamma;) to {tr['max_abs_G_minus_closed_form']:.0e}."),
                    table([["t", "angle", "ang. vel.", "P(left)", "action", "r", "G_t", "V(s_t)", "G_t - V"]] +
                          [[r["t"], r["theta"], r["theta_dot"], r["P_left"], r["action"], r["reward"], r["G_t"], r["V"], r["adv"]]
                           for r in tr["rows"]], [0.3, 0.7, 0.8, 0.7, 0.6, 0.4, 0.7, 0.7, 0.7], font=7.6)]
        out += [P("Untrained: P(left) &asymp; 0.43 everywhere, V &asymp; 0.1 and the advantage is essentially the return. Trained: "
                  "the episode lasts all 500 steps, G<sub>t</sub> = 20.0 (the discounted value of surviving indefinitely), "
                  "V predicts 20.3-21.0 (slightly optimistic), advantages are small and negative, and the policy reacts to the "
                  "pole: each time the angular velocity swings strongly left (&le; &minus;0.6) it pushes left with probability "
                  "0.95-1.0, and when the swing is checked it switches back.")]
        out += [P("7.5 PG5: Pong pipeline", H2)]
        out += bullets([
            f"Action mapping read from the environment: policy output 1 &rarr; {t['PG5_e_mapping']['policy_1']}, 0 &rarr; "
            f"{t['PG5_e_mapping']['policy_0']}; the other four actions are never sent.",
            f"Preprocessing: {tuple(t['PG5_a']['shape'])}, values {t['PG5_a']['values']}, {t['PG5_a']['nonzero_pixels']} "
            "non-zero pixels in a mid-game frame (two paddles and the ball; background fully erased).",
            f"Frame difference: first input of an episode all zeros: {t['PG5_b']['first_input_all_zero']}; later values "
            f"{t['PG5_b']['values_later']}.",
            f"Return restarted at every point: exact in all rallies of 20 games: {t['PG5_c_return_reset_exact_in_all_rallies']}.",
            f"Random policy over 20 games: {t['PG5_d_random']['mean']:.1f} &plusmn; {t['PG5_d_random']['std']:.1f} "
            f"(about {t['PG5_d_random']['mean_length']:.0f} steps per game): the level a trained agent must clearly beat."])
        out += fig(f"{m.V}/pong_preprocess.png", "Figure 19. Pong preprocessing: raw frame, preprocessed frame, next "
                   "frame, and the frame difference fed to the policy (red +1, blue &minus;1).", 6.6)
    return out + PONG_VALIDATION


PONG_VALIDATION = []


def future():
    return [
        "<b>More seeds and confidence intervals</b> everywhere (20 seeds for CartPole, 3+ for Pong), reporting "
        "interquartile means and the fraction of runs that collapse, so differences between variants can be called significant.",
        "<b>Learning-rate and batch-size sweeps</b> for both baselines, to map where REINFORCE without a baseline stops "
        "collapsing, and entropy regularisation as a direct fix for the absorbing deterministic policies found in PG3.",
        "<b>Better baselines and estimators</b>: generalised advantage estimation, the variance-optimal baseline, and "
        "actor-critic (bootstrapped) targets, each measured with the PG1/PG2 variance tests.",
        "<b>Pong to convergence</b> (30k+ episodes) with a small CNN on stacked frames instead of the frame difference, and "
        "a comparison with the MLP at equal compute.",
        "<b>Exact-gradient tests at scale</b>: compare the REINFORCE gradient with a very-large-batch Monte Carlo gradient "
        "on CartPole itself, and test the gamma^t-weighted estimator in training.",
        "<b>Shuttle MDP extensions</b>: random arrivals with other distributions (Poisson, bursty), several shuttles, "
        "and a proof-style check that the threshold structure holds for every parameter combination on a grid.",
        "<b>Robustness of the learned policies</b>: CartPole with changed pole length or noise on the observations, Pong "
        "against the opponent at other difficulty settings and without sticky actions.",
    ]
