"""Vibration trend classifier.

Reads one JSON line {"timestamps": [...], "values": [...]} from a .in file in
MAKEFUN_INPUT_DIR and writes {"label", "onset_time"} to the matching .out
file in MAKEFUN_OUTPUT_DIR.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Pure Python 3.13 stdlib, deterministic, one file.
Set VIB_DEBUG=1 to print internals to stderr.
"""
import json
import math
import os
from bisect import bisect_left, insort

DBG = os.environ.get("VIB_DEBUG") == "1"


def log(*a):
    if DBG:
        print(*a, file=os.sys.stderr)


def med(a):
    s = sorted(a)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def mean(a):
    return sum(a) / len(a) if a else 0.0


def floor_threshold(v, t):
    """Split off low inactive (floor) readings, or None if there is no floor.

    Two detectors: the largest multiplicative gap in the sorted values
    (>=3 readings on each side), and a low 10th percentile far below the
    median.  A lone deep glitch must not trigger a split.

    A >=3x gap can also be a step (one clean split) or a spike
    (low-high-low), so the temporal block pattern must confirm a floor:
    high-low-high, or interleaved with the low group in the minority.
    """
    sv = sorted(v)
    n = len(sv)
    md = med(v)
    bg, bt = 1.0, None
    for i in range(n - 1):
        a, b = sv[i], sv[i + 1]
        if a <= 0 or i + 1 < 3 or n - i - 1 < 3:
            continue
        r = b / a
        if r > bg:
            bg, bt = r, math.sqrt(a * b)
    if bg >= 3.0:
        thr = bt
    else:
        p10 = sv[max(0, n // 10 - 1)]
        if p10 > 0 and md / p10 >= 2.5:
            thr = math.sqrt(p10 * md)
        else:
            return None
    grp = [0 if x < thr else 1 for x in v]
    runs = []
    for g in grp:
        if not runs or runs[-1] != g:
            runs.append(g)
    if len(runs) == 2:
        # One clean split.  A step is a modest jump (dev steps <=2.1x);
        # an inactive floor sits far below the active level (dev floors
        # 5-35x).  Only a >=5x split is treated as a floor here.
        return thr if bg >= 5.0 else None
    if len(runs) == 3 and runs[1] == 1:
        return None  # low-high-low: a spike, not a floor
    if len(runs) >= 4 and sum(1 for g in grp if g == 0) * 2 >= n:
        return None  # low is the majority: baseline with excursions
    return thr


def walk_back(ta, z, bk, lim):
    """First elevated index after the last 3-reading baseline run < bk.

    Returns (s, onset midpoint), or (bk, ta[bk]) if no baseline run found.
    A 3-long run (not 2) so a brief dip inside the departure cannot stop it.
    """
    for i in range(bk - 1, 1, -1):
        if z[i] <= lim and z[i - 1] <= lim and z[i - 2] <= lim:
            return i + 1, 0.5 * (ta[i] + ta[i + 1])
    return bk, ta[bk]


def analyze(ta, z, bk, sig):
    """Classify the departure around split bk.  Returns (label, onset)."""
    m = len(ta)
    pre0 = med(z[:max(6, min(12, bk))])
    pre = mean(z[max(0, bk - 15):bk])
    post_e = mean(z[bk:bk + 7])
    # Falling edge (a spike's return): move bk to the elevated run's start.
    if post_e < pre - max(3 * sig, 0.15):
        lim = post_e + 2 * sig
        j = bk - 1
        while j > 0 and not (z[j] <= lim and z[j - 1] <= lim):
            j -= 1
        bk = j + 1
        pre = mean(z[max(0, bk - 15):bk])
        post_e = mean(z[bk:bk + 7])
    post_l = mean(z[-7:])
    log("bk", bk, "pre", round(pre, 3), "post_e", round(post_e, 3),
        "post_l", round(post_l, 3), "sig", round(sig, 3))
    # A departure must be clearly above the noise floor.
    if max(abs(post_e - pre), abs(post_l - pre)) < 0.15:
        return "no_change", None
    # Shape: recovered / abrupt plateau / still rising / drift.
    recovered = abs(post_l - pre) < max(2.5 * sig, 0.35 * abs(post_e - pre))
    lo20 = pre + 0.2 * (post_l - pre)
    lo80 = pre + 0.8 * (post_l - pre)
    t20 = t80 = None
    for i in range(bk, m):
        if t20 is None and z[i] >= lo20:
            t20 = ta[i]
        if t80 is None and z[i] >= lo80:
            t80 = ta[i]
        if t20 is not None and t80 is not None:
            break
    abrupt = t20 is not None and t80 is not None and t80 - t20 < 10.0
    if recovered:
        shape = "spike"
    elif abrupt and post_l - post_e <= max(2 * sig, 0.10):
        shape = "step"
    elif post_l - pre > 0.3:
        shape = "rise"
    else:
        return "no_change", None
    log("shape", shape, "abrupt", abrupt, "t20", t20, "t80", t80)
    # Refine the onset: a step sits exactly on the split; a rise or a
    # spike is walked back to where the series left the baseline.
    if shape == "step":
        s, on = bk, 0.5 * (ta[bk - 1] + ta[bk])
    elif shape == "spike":
        s, on = walk_back(ta, z, bk, pre0 + 0.3 * (post_e - pre0))
    else:
        # A rise leaves the baseline: threshold = the baseline's upper
        # band (from its own spread), not a fraction of the total rise --
        # the end level can sit far above the departure.
        w0 = z[:max(6, min(12, bk))]
        s0 = sorted(abs(x - pre0) for x in w0)
        spread0 = 1.4826 * s0[len(s0) // 2]
        lim = pre0 + max(2 * spread0, 2 * sig)
        if lim >= post_l:
            lim = pre0 + 0.25 * (post_l - pre0)
        s, on = walk_back(ta, z, bk, lim)
    log("onset idx", s, "on", round(on, 3))
    # A post level already seen before the onset is a return to an
    # earlier regime, not a new change (only when pre is clearly bimodal).
    if s >= 10:
        ps = sorted(z[:s])
        q25 = ps[len(ps) // 4]
        q75 = ps[(3 * len(ps)) // 4]
        if q75 - q25 > 3 * sig and min(abs(post_e - q25),
                                       abs(post_e - q75)) < 1.5 * sig:
            return None, None
    # Restart transient: short decaying tail right after a long gap.
    if m - s <= 5 and s > 0 and ta[s] - ta[s - 1] > 7.0 and z[-1] < z[s] - sig:
        return None, None
    # Confirmation: >=6 before spanning >=10d, >=7 at/after spanning >=14d.
    if s < 6 or m - s < 7 or ta[s - 1] - ta[0] < 10.0 or ta[-1] - ta[s] < 14.0:
        return "insufficient_data", None
    if shape == "spike":
        # The elevation itself must be multi-reading and multi-day.
        r = s
        while r < m - 1 and not (z[r] <= pre + 2 * sig
                                 and z[r + 1] <= pre + 2 * sig):
            r += 1
        if r - s < 3 or ta[r - 1] - ta[s] < 1.0:
            return None, None
        return "spike_recovery", on
    if shape == "step":
        return "step_stable", on
    return "sustained_rise", on


def spike_scan(ta, z, sig):
    """Fallback: find a bump over a sliding baseline of non-elevated reads."""
    m = len(ta)
    base = []          # sorted recent non-elevated values
    order = []         # same values in arrival order
    run = None         # [start, excess_sum, count]
    best = None        # (score, start, end)
    for i in range(m):
        b = med(base) if base else z[i]
        ex = z[i] - b
        if ex > 3 * sig:
            if run is None:
                run = [i, 0.0, 0]
            run[1] += ex
            run[2] += 1
        else:
            if run is not None:
                a = run[0]
                if run[2] >= 3 and ta[i - 1] - ta[a] >= 1.0:
                    pre = med(z[max(0, a - 7):a]) if a > 0 else z[0]
                    mag = run[1] / run[2]
                    rec = med(z[i:i + 7]) if i < m else None
                    if mag > max(3 * sig, 0.15) and rec is not None \
                            and abs(rec - pre) < 2.5 * sig:
                        sc = run[2] * mag
                        if best is None or sc > best[0]:
                            best = (sc, a, i - 1)
                run = None
            insort(base, z[i])
            order.append(z[i])
            if len(order) > 12:
                old = order.pop(0)
                del base[bisect_left(base, old)]
    if run is not None:
        a = run[0]
        if run[2] >= 3 and ta[-1] - ta[a] >= 1.0:
            pre = med(z[max(0, a - 7):a]) if a > 0 else z[0]
            mag = run[1] / run[2]
            if mag > max(3 * sig, 0.15):
                sc = run[2] * mag
                if best is None or sc > best[0]:
                    best = (sc, a, m - 1)
    if best is None:
        return None, None
    _, a, _ = best
    on = 0.5 * (ta[a - 1] + ta[a]) if a > 0 else ta[0]
    if m - a < 7 or ta[-1] - ta[a] < 14.0:
        return None, None
    return "spike_recovery", on


def slow_rise(ta, z, sig):
    """Gradual rise missed by the split scan, else no change."""
    m = len(ta)
    q = m // 4
    fq = med(z[:q])
    mq = med(z[q:3 * q])
    lq = med(z[3 * q:])
    if lq - fq > 0.3 and mq - fq > 0.25 * (lq - fq) \
            and lq - mq > 0.25 * (lq - fq):
        thr = fq + 2 * sig
        s = -1
        for i in range(m - 1):
            if z[i] > thr and z[i + 1] > thr:
                s = i
                break
        if s <= 0:
            return "no_change", None
        on = 0.5 * (ta[s - 1] + ta[s])
        if s >= 6 and m - s >= 7 and ta[s - 1] - ta[0] >= 10.0 \
                and ta[-1] - ta[s] >= 14.0:
            return "sustained_rise", on
        return "insufficient_data", None
    return "no_change", None


def solve(t, v):
    n = len(t)
    y = [math.log(x if x > 0 else 1e-300) for x in v]
    thr = floor_threshold(v, t)
    act = [i for i in range(n) if thr is None or v[i] > thr]
    ta = [t[i] for i in act]
    ya = [y[i] for i in act]
    m = len(ta)
    log("n", n, "active", m, "floor_thr", thr)
    # Rules A / B: too few active readings, or too short an active span.
    if m < 15 or ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    # Glitch-robust series: median of 3 neighbours.
    z = []
    for i in range(m):
        a = ya[i - 1] if i > 0 else ya[i]
        c = ya[i + 1] if i < m - 1 else ya[i]
        z.append(med([a, ya[i], c]))
    # Noise from first differences (robust to slow trends).
    dd = sorted(abs(z[i + 1] - z[i]) for i in range(m - 1))
    sig = 1.4826 * dd[len(dd) // 2] / 1.4142 if dd else 0.05
    if sig <= 0:
        sig = 0.05
    log("sig", round(sig, 4))
    # Best single split by standardised mean difference (prefix sums).
    P = [0.0]
    for w in z:
        P.append(P[-1] + w)
    bk, best = -1, 0.0
    for k in range(6, m - 6):
        d = abs((P[m] - P[k]) / (m - k) - P[k] / k) \
            / (sig * math.sqrt(1.0 / k + 1.0 / (m - k)))
        if d > best:
            best, bk = d, k
    log("best split", bk, "D", round(best, 2), "t=", ta[bk] if bk > 0 else None)
    if best >= 5.5:
        lab, on = analyze(ta, z, bk, sig)
        if lab is not None:
            return lab, on
        log("analyze returned None -> fall through")
    lab, on = spike_scan(ta, z, sig)
    if lab is not None:
        return lab, on
    return slow_rise(ta, z, sig)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    name = names[0]
    with open(os.path.join(in_dir, name), encoding="utf-8") as f:
        d = json.load(f)
    label, onset = solve(d["timestamps"], d["values"])
    os.makedirs(out_dir, exist_ok=True)
    out = {"label": label,
           "onset_time": round(onset, 4) if onset is not None else None}
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w",
              encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
