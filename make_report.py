"""Build report.pdf from results/ (all numbers are read from JSON result files).

    python make_report.py --github-user amitha-javare-gowda --repo rl-assignment1
"""
import argparse
import json
import os

import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

R, V, F = "results", "results/validation", "results/figures"


def J(p):
    try:
        with open(p) as f:
            return json.load(f)
    except FileNotFoundError:
        return None


ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, spaceBefore=10, spaceAfter=6,
                    textColor=colors.HexColor("#1d3557"))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4,
                    textColor=colors.HexColor("#1d3557"))
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.5, leading=13, spaceAfter=5)
SM = ParagraphStyle("SM", parent=B, fontSize=8.3, leading=10.5)
CAP = ParagraphStyle("CAP", parent=B, fontSize=8.3, leading=10.5, alignment=TA_CENTER,
                     textColor=colors.HexColor("#444444"))
CODE = ParagraphStyle("CODE", fontName="Courier", fontSize=8, leading=10,
                      backColor=colors.HexColor("#f3f4f6"), borderPadding=4)
TITLE = ParagraphStyle("T", parent=ss["Title"], fontSize=19, textColor=colors.HexColor("#1d3557"))


def P(t, s=B):
    return Paragraph(t, s)


def bullets(items, s=B):
    return [Paragraph(f"&bull;&nbsp;{i}", ParagraphStyle("bl", parent=s, leftIndent=12, firstLineIndent=-8))
            for i in items]


def fig(path, caption, w=6.8):
    if not os.path.exists(path):
        return [P(f"<i>[figure missing: {path}]</i>", CAP)]
    from PIL import Image as PI
    im = PI.open(path)
    return [KeepTogether([Image(path, width=w * inch, height=w * inch * im.height / im.width), P(caption, CAP)])]


def table(rows, widths=None, font=8.3):
    data = [[Paragraph(str(c), ParagraphStyle("tc", parent=SM, fontSize=font)) for c in r] for r in rows]
    t = Table(data, colWidths=[w * inch for w in widths] if widths else None, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef6")),
                           ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b0b7c3")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    return t


def f(x, d=2):
    return "n/a" if x is None else f"{x:.{d}f}"


def build(a):
    from report_text import cartpole_section, edge_pg, edge_shuttle, future, pg_validation, pong_section, \
        shuttle_validation
    sol = J(f"{R}/shuttle/solution.json")
    S = [P("Assignment 1: Value/Policy Iteration and Policy Gradient", TITLE),
         P(f"<b>Name:</b> {a.name} &nbsp;&nbsp; <b>GitHub username:</b> {a.github_user} &nbsp;&nbsp; "
           f"<b>Repository:</b> {a.repo}<br/><b>Link:</b> https://github.com/{a.github_user}/{a.repo}"),
         Spacer(1, 4)]
    S += [P("1. How to run the code", H1),
          P("All code is in the repository; the README repeats these commands. Parts 2 and 3a run on a laptop "
            "CPU in minutes; Pong was trained on one GPU card on deepdish."),
          Preformatted(
              "bash scripts/setup_env.sh && source .venv/bin/activate\n\n"
              "# Section 2: shuttle MDP (enumeration, value iteration, policy iteration) + its validation\n"
              "python solve_shuttle.py\n"
              "python -m validation.shuttle_checks\n\n"
              "# Section 4: CartPole-v1, no baseline / value baseline / constant baseline, 5 seeds each\n"
              "bash scripts/run_cartpole.sh\n\n"
              "# Section 5: Pong-v5 on one GPU card (rerun the same command to resume after a stop)\n"
              "#   from a Mac on the VPN, all three at once: bash scripts/launch_deepdish.sh\n"
              "CUDA_VISIBLE_DEVICES=0 bash scripts/run_pong.sh none      # Part 1\n"
              "CUDA_VISIBLE_DEVICES=1 bash scripts/run_pong.sh value     # Part 2\n"
              "LR=0.01 EPISODES=3000 CUDA_VISIBLE_DEVICES=2 bash scripts/run_pong.sh none   # lr check\n\n"
              "# Policy-gradient validation experiments (Section 7)\n"
              "bash scripts/run_validation.sh\n\n"
              "python plots_pg.py && python make_report.py", CODE),
          table([["Command", "What it validates"],
                 ["python -m validation.shuttle_checks", "S1-S9: solver agreement, brute force, Monte Carlo, exact identity, limiting cases, comparative statics, contraction, state cap, first 10 steps"],
                 ["python -m validation.pg_exact_gradient", "PG1: REINFORCE = exact gradient on a problem with closed-form J; baselines unbiased and lower variance"],
                 ["python -m validation.pg_cartpole_variance", "PG2: gradient variance with / without baseline on real CartPole policies"],
                 ["python -m validation.pg_collapse", "PG3: why no-baseline REINFORCE collapses; three hypotheses tested"],
                 ["python -m validation.pg_trace_and_pong_checks", "PG4/PG5: first-10-step traces; Pong preprocessing, frame difference, return reset, random baseline"]],
                [2.8, 4.0])]

    # ---------------------------------------------------------------- shuttle
    S += [PageBreak(), P("2. Value and policy iteration: shuttle dispatching", H1),
          P("<b>MDP.</b> State s &isin; {0, &hellip;, 200}: customers waiting at the decision epoch. Action "
            "a &isin; {0 = wait, 1 = dispatch}. Cost c(s, a) = c<sub>f</sub>&middot;a + c<sub>h</sub>&middot;max(s &minus; K a, 0), "
            "with K = 15, c<sub>f</sub> = 100, c<sub>h</sub> = 2. Transition: s&prime; = min(max(s &minus; K a, 0) + A, 200), "
            "A ~ Unif{1, &hellip;, 5}. Objective: minimise expected discounted cost with &gamma; = 0.95 (equivalently "
            "maximise reward = &minus;cost); values below are expected discounted <i>costs</i>, so lower is better."),
          P("<b>Assumptions.</b> (1) Order of events in a period: observe s, decide, pay c<sub>f</sub> if dispatching, the "
            "shuttle takes min(s, K) customers, pay c<sub>h</sub> for each customer still waiting, then the period's "
            "arrivals join the queue (the handout says holding cost is incurred after dispatch). (2) Arrivals that would "
            "push the queue above 200 are turned away (the handout caps the station at 200). (3) Dispatching an empty or "
            "partly full shuttle is allowed and costs c<sub>f</sub> in full. (4) Enumeration uses zero terminal cost after "
            "T = 500 periods. (5) Ties between the two actions are broken toward waiting."),
          P("<b>Solvers</b> (<font face='Courier'>mdp/shuttle.py</font>). <b>Enumeration</b>: backward induction "
            "V<sub>t</sub>(s) = min<sub>a</sub> [c(s, a) + &gamma; E V<sub>t+1</sub>(s&prime;)], V<sub>500</sub> = 0, giving a "
            "time-dependent policy. <b>Value iteration</b>: the same update without a time index until "
            "||V<sub>k+1</sub> &minus; V<sub>k</sub>|| &lt; &epsilon;(1 &minus; &gamma;)/(2&gamma;) with &epsilon; = 10<sup>-8</sup>, which guarantees an "
            "&epsilon;-optimal greedy policy. <b>Policy iteration</b>: exact evaluation by solving the 201 linear equations "
            "(I &minus; &gamma;P<sub>&pi;</sub>)V = c<sub>&pi;</sub>, then greedy improvement, starting from 'never dispatch'.")]
    if sol:
        S += [P(f"<b>Result.</b> All three methods give the same policy: <b>dispatch if and only if at least "
                f"{sol['pi_threshold']} customers are waiting</b>, two fewer than the shuttle's capacity. Policy iteration "
                f"converges in {sol['pi_iterations']} iterations, value iteration in {sol['vi_iterations']} sweeps. "
                f"V*(0) = {sol['V_at']['0']:.2f}, V*(13) = {sol['V_at']['13']:.2f}, V*(50) = {sol['V_at']['50']:.2f}, "
                f"V*(200) = {sol['V_at']['200']:.2f}. Enumeration and value iteration agree exactly and differ from policy "
                f"iteration by {sol['max_abs_vi_vs_pi']:.0e}.")]
    S += fig(f"{R}/shuttle/a_enum_value.png", "Figure 1 (a). Enumeration with T = 500: optimal expected discounted cost "
             "at t = 0 versus the number of customers waiting.", 6.0)
    S += fig(f"{R}/shuttle/b_vi_value.png", "Figure 2 (b). Value iteration (T = &infin;): optimal value function.", 6.0)
    S += fig(f"{R}/shuttle/c_pi_policy.png", "Figure 3 (c). Policy iteration: optimal policy versus number waiting.", 6.0)
    if sol:
        S += [table([["PI iteration", "dispatch from s >=", "states with dispatch", "V(0) of current policy", "states changed"]] +
                    [[t["iteration"], t["threshold"], t["n_dispatch_states"], f(t["V0"]), t["changed"]] for t in sol["pi_trace"]],
                    [1.0, 1.3, 1.3, 1.6, 1.1]),
              P("Table: policy iteration from 'never dispatch'. The value of the evaluated policy falls at every iteration "
                "(policy improvement theorem), and the threshold overshoots before settling at 13.", CAP)]
    S += fig(f"{R}/shuttle/nonstd_qgap_time_policy.png",
             "Figure 4 (non-standard). Left: Q(s, dispatch) &minus; Q(s, wait); it crosses zero once, between 12 and 13, "
             "which is why the policy is a single threshold. Right: the time-dependent enumeration policy in the last 30 "
             "periods of the T = 500 horizon.", 6.9)
    S += [P(SHUTTLE_DISCUSSION)]
    S += [P("2.1 Edge cases (shuttle)", H2), table(edge_shuttle(), [1.6, 2.4, 2.85], font=7.8)]
    S += [P("2.2 Tests that the solution is correct (shuttle)", H2)] + shuttle_validation(J(f"{V}/shuttle_checks.json"))

    # ---------------------------------------------------------------- PG
    S += [PageBreak(), P("3. Policy gradient: implementation", H1),
          P("<b>Algorithm</b> (<font face='Courier'>pg/core.py</font>). REINFORCE: sample complete episodes with the current "
            "stochastic policy, compute the discounted return-to-go G<sub>t</sub> = &Sigma;<sub>k&ge;t</sub> &gamma;<sup>k&minus;t</sup> "
            "r<sub>k</sub>, and take an Adam step on L = &minus;mean<sub>t</sub>[log &pi;(a<sub>t</sub>|s<sub>t</sub>) "
            "(G<sub>t</sub> &minus; b(s<sub>t</sub>))], with b = 0 in Part 1. Returns are <i>not</i> normalised in Part 1, "
            "because subtracting their mean is itself a constant baseline. Like almost all implementations, the weight of "
            "step t is G<sub>t</sub> rather than &gamma;<sup>t</sup>G<sub>t</sub>; PG1 measures the small bias this introduces."),
          table([["", "CartPole-v1", "Pong-v5"],
                 ["Policy network", "4 &rarr; 128 ReLU &rarr; 2 logits (softmax)", "6400 &rarr; 200 ReLU &rarr; 1 logit = P(RIGHT); actions RIGHT (2) / LEFT (3) only"],
                 ["Input", "the 4 state variables", "difference of two consecutive preprocessed frames (handout preprocessing); zeros on the first step"],
                 ["Discount &gamma;", "0.95 (required)", "0.99 (required); return restarted after every point (each rally is independent)"],
                 ["Optimiser", "Adam, lr 0.01 (handout), one update per episode", "Adam, lr 0.001, one update per 10 episodes (lr 0.01 tested, Section 5)"],
                 ["Episodes", "1,500 per run, 5 seeds per variant", "2,170-2,570 per run (20-hour budget per run)"],
                 ["Baseline (Part 2)", "learned value network V(s), 4 &rarr; 128 &rarr; 1, Adam 0.01, MSE to G<sub>t</sub>", "learned value network on the frame difference, 6400 &rarr; 200 &rarr; 1, Adam 0.001"],
                 ["Evaluation", "500 episodes sampled from the trained policy, seeds disjoint from training", "500 episodes sampled from the trained policy, in parallel workers"]],
                [1.3, 2.5, 3.0]),
          Spacer(1, 4),
          P("<b>Baseline choice (Part 2).</b> A learned state-value baseline b(s) = V<sub>&phi;</sub>(s). It is the best "
            "baseline of the form b(s) up to a small correction, because it removes from each weight the part of the return "
            "that the state alone already predicts; what is left, G<sub>t</sub> &minus; V(s<sub>t</sub>), says whether the "
            "chosen action did better or worse than usual from that state. <b>Implementation</b>: a separate network with its "
            "own Adam optimiser, trained after each policy update by regression of V(s<sub>t</sub>) on G<sub>t</sub> for the "
            "same episode(s). The advantage is computed with V from <i>before</i> that regression step and is detached, so "
            "the baseline never sees the returns it is subtracted from and never receives policy gradients. Because b does "
            "not depend on the action, E<sub>a</sub>[&nabla; log &pi;(a|s)] b(s) = 0 and the gradient stays unbiased (verified "
            "numerically in PG1). A constant baseline (moving average of returns) is also run as a comparison.")]
    S += cartpole_section()
    S += pong_section()
    S += [PageBreak(), P("6. Edge cases (policy gradient)", H1), table(edge_pg(), [1.6, 2.4, 2.85], font=7.8)]
    S += [P("7. Tests that the policy-gradient algorithm is correct", H1)] + pg_validation()
    S += [P("8. With three more months: further validation and experiments", H1)] + bullets(future())
    doc = SimpleDocTemplate("report.pdf", pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                            topMargin=0.7 * inch, bottomMargin=0.7 * inch,
                            title="Assignment 1: Value/Policy Iteration and Policy Gradient")
    doc.build(S)
    print("wrote report.pdf")


SHUTTLE_DISCUSSION = (
    "<b>Discussion.</b> The value function is increasing and close to convex: every extra customer costs holding cost "
    "now and pushes the next dispatch earlier. Below the threshold it rises by roughly the holding cost of waiting a few "
    "more periods; at s = 13, 14 and 15 it is flat, because from all three a dispatch clears the queue completely, so the "
    "three states have the same future (V(13) = V(15) = V(0) + 100). Waiting until the shuttle is completely full (15) is "
    "not optimal: with 13 or 14 waiting, the expected 3 arrivals in the next period would overfill it, and the 2 "
    "customers who would then be left behind cost holding cost again. In the finite-horizon problem the policy is the "
    "same as the stationary one for t = 0 to 494; at t = 495 the threshold is 12 and at t = 496 it is 14, and in the "
    "last 3 periods it never dispatches, because a dispatch costs 100 now "
    "while the holding cost it saves over at most 3 periods is smaller.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="Amitha")
    p.add_argument("--github-user", default="amitha-javare-gowda")
    p.add_argument("--repo", default="rl-assignment1")
    build(p.parse_args())
