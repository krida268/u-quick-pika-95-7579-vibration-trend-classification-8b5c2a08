"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from each .in file
in MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).

Pipeline (pure standard library):
  1. remove isolated sensor glitches (single readings far from neighbours),
  2. remove low inactive-floor readings (a tight low cluster separated by a
     large multiplicative gap from the active values),
  3. apply the insufficient-data rules (too few active readings / too short
     an active span / a departure too close to the end to confirm),
  4. detect a sustained upward departure from the early baseline,
  5. tell a spike (peak then recovery) from a rise (still climbing at the
     end) and a step (jump then plateau) by comparing least-squares models,
     and refine the onset with a change-point fit.
"""

import json
import math
import os


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def find_glitches(vs):
    """Isolated readings far from their neighbours (single-point spikes/dips)."""
    n = len(vs)
    bad = [False] * n
    for i in range(n):
        nb = [vs[j] for j in range(max(0, i - 4), min(n, i + 5)) if j != i]
        if len(nb) < 3:
            continue
        m = median(nb)
        if m > 0 and (vs[i] < 0.2 * m or vs[i] > 5.0 * m):
            bad[i] = True
    return bad


def find_floor(ts, vs, glitch):
    """Low inactive-floor readings: a low cluster separated from the active
    values by a large multiplicative gap in the sorted values.

    Uses the LARGEST ratio gap between consecutive sorted non-glitch values
    below the overall median (a floor cluster can sit close to the active
    level when its tail bridges the gap).  The split is accepted only if the
    lower cluster holds under half the readings and its median is under half
    the upper cluster's median, so a genuine bimodal baseline is not eaten.
    A leading block of low values entirely before every higher value is the
    initial baseline, not floor.
    """
    n = len(vs)
    floor = [False] * n
    vals = sorted(v for v, g in zip(vs, glitch) if not g)
    if len(vals) < 4:
        return floor
    med_all = median(vals)
    best_gap = 1.4
    cut = None
    for j in range(len(vals) - 1):
        lo, hi = vals[j], vals[j + 1]
        if lo > 0 and lo < med_all and hi / lo > best_gap:
            best_gap = hi / lo
            cut = hi
    if cut is None:
        return floor
    low = [v for v in vals if v < cut]
    high = [v for v in vals if v >= cut]
    if len(low) >= len(vals) // 2:
        return floor
    if median(low) >= 0.5 * median(high):
        return floor
    floor_idx = [i for i in range(n) if not glitch[i] and vs[i] < cut]
    rest_idx = [i for i in range(n) if not glitch[i] and vs[i] >= cut]
    if not floor_idx or not rest_idx:
        return floor
    # Leading block entirely before every higher value: initial baseline.
    if max(ts[i] for i in floor_idx) < min(ts[i] for i in rest_idx):
        return floor
    for i in floor_idx:
        floor[i] = True
    return floor


def rolling_median(vals, w):
    """Centred rolling median with window w (odd)."""
    n = len(vals)
    half = w // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(median(vals[lo:hi]))
    return out


def fit_step(ts, ys):
    """Best single step (level shift in log space) over split index k.

    Returns (k, sse, pre_mean, post_mean) or None.
    """
    m = len(ys)
    if m < 13:
        return None
    pref = [0.0] * (m + 1)
    pref2 = [0.0] * (m + 1)
    for i, y in enumerate(ys):
        pref[i + 1] = pref[i] + y
        pref2[i + 1] = pref2[i] + y * y

    def sse(a, b):
        cnt = b - a
        if cnt <= 0:
            return 0.0
        s = pref[b] - pref[a]
        s2 = pref2[b] - pref2[a]
        return s2 - s * s / cnt

    best = None
    for k in range(6, m - 6):
        pre_mean = (pref[k] - pref[0]) / k
        post_mean = (pref[m] - pref[k]) / (m - k)
        if post_mean - pre_mean < math.log(1.15):
            continue
        total = sse(0, k) + sse(k, m)
        if best is None or total < best[1]:
            best = (k, total, pre_mean, post_mean)
    return best


def fit_rise(ts, ys):
    """Best two-line model in log space: a line before the split, a steeper
    line after it.  Uses prefix sums, so it is O(n).

    Returns (k, sse, pre_intercept, pre_slope, post_intercept, post_slope,
    pre_residual_sd) or None.  A candidate needs a post slope that is both
    steeper than the pre slope and over 1% per day.
    """
    m = len(ys)
    if m < 13:
        return None
    pt = [0.0] * (m + 1)
    pt2 = [0.0] * (m + 1)
    py = [0.0] * (m + 1)
    py2 = [0.0] * (m + 1)
    pty = [0.0] * (m + 1)
    for i in range(m):
        t = ts[i]
        y = ys[i]
        pt[i + 1] = pt[i] + t
        pt2[i + 1] = pt2[i] + t * t
        py[i + 1] = py[i] + y
        py2[i + 1] = py2[i] + y * y
        pty[i + 1] = pty[i] + t * y

    def line_stats(a, b):
        cnt = b - a
        if cnt <= 0:
            return 0.0, 0.0, 0.0
        st = pt[b] - pt[a]
        stt = pt2[b] - pt2[a]
        sy = py[b] - py[a]
        sty = pty[b] - pty[a]
        syy = py2[b] - py2[a]
        denom = cnt * stt - st * st
        if denom <= 0:
            return sy / cnt, 0.0, max(0.0, syy - sy * sy / cnt)
        slope = (cnt * sty - st * sy) / denom
        inter = (sy - slope * st) / cnt
        base = syy - sy * sy / cnt
        cov = sty - st * sy / cnt
        var = stt - st * st / cnt
        sse = max(0.0, base - cov * cov / var) if var > 0 else max(0.0, base)
        return inter, slope, sse

    best = None
    for k in range(6, m - 6):
        a1, b1, sse1 = line_stats(0, k)
        a2, b2, sse2 = line_stats(k, m)
        if b2 <= b1 or b2 <= 0.01:
            continue
        total = sse1 + sse2
        if best is None or total < best[1]:
            sd = math.sqrt(sse1 / k) if k > 0 else 0.0
            best = (k, total, a1, b1, a2, b2, sd)
    return best


def classify(ts, vs):
    n = len(ts)
    if n < 4:
        return "insufficient_data", None
    glitch = find_glitches(vs)
    floor = find_floor(ts, vs, glitch)

    # Active readings: everything that is not a low floor reading.
    # Glitches during active periods count as active readings.
    act = [(ts[i], vs[i]) for i in range(n) if not floor[i]]
    # Analysis series: active readings without glitches (for level work).
    ana = [(ts[i], vs[i]) for i in range(n) if not floor[i] and not glitch[i]]
    if len(ana) < 4:
        ana = list(act)

    # Rule A: fewer than 15 active readings.
    if len(act) < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days.
    if act[-1][0] - act[0][0] < 14.0:
        return "insufficient_data", None

    m = len(ana)
    at = [p[0] for p in ana]
    av = [p[1] for p in ana]

    # Baseline: the early level (robust to an early change contaminating
    # the first quarter, and to a brief restart transient in the first
    # few readings).  Also take the median of the lower half of all values:
    # for a late step the early level is the most common one, and a transient
    # can inflate the first-quarter median above the true baseline.
    q = max(6, m // 4)
    med_all = median(av)
    lower_half = [v for v in av if v < med_all]
    base_candidates = [median(av[:q]), median(av[: min(10, m)])]
    if lower_half:
        base_candidates.append(median(lower_half))
    base = min(base_candidates)
    if base <= 0:
        return "no_change", None

    # Rolling-median level (window 7, so a brief restart transient of a few
    # readings cannot define the peak) for peak / end behaviour.
    roll = rolling_median(av, 7)
    peak = max(roll)
    # End level: median of values in the last 15% of the active span.
    t_end = at[-1]
    t_start = at[0]
    span = t_end - t_start
    tail = [v for t, v in ana if t >= t_end - 0.15 * span]
    if len(tail) < 3:
        tail = av[-3:]
    end_level = median(tail)

    # No sustained upward departure: no change.
    if peak <= base * 1.20:
        return "no_change", None

    # Shape: spike (peak then recovery) vs rise vs step.
    recovery = (peak - end_level) / (peak - base) if peak > base else 0.0
    ys = [math.log(v) if v > 0 else 0.0 for v in av]
    if recovery > 0.5:
        shape = "spike_recovery"
    else:
        fs = fit_step(at, ys)
        fr = fit_rise(at, ys)
        # Post-change growth: compare the first and last thirds of the
        # post-change segment (split at the step fit's change point).  A
        # step plateaus (ratio ~1.0); a rise keeps climbing (ratio well
        # above 1).  This is space-agnostic, so it also catches rises that
        # are linear in value rather than log-linear.
        post_growth = 0.0
        if fs is not None:
            k0 = fs[0]
            onset_step = 0.5 * (at[k0 - 1] + at[k0])
            post = [(t, v) for t, v in ana if t >= onset_step]
            if len(post) >= 9:
                third = len(post) // 3
                first_med = median([v for _, v in post[:third]])
                last_med = median([v for _, v in post[-third:]])
                if first_med > 0:
                    post_growth = last_med / first_med
        sse_rise = (
            fr is not None
            and fs is not None
            and fr[1] < 0.75 * fs[1]
            and fr[5] > 0.01
        )
        if post_growth > 1.25 or sse_rise:
            shape = "sustained_rise"
        else:
            shape = "step_stable"

    # --- Onset refinement ---
    onset = None
    if shape == "spike_recovery":
        # First sustained crossing of base * 1.25 on the rolling median.
        thr = base * 1.25
        for i in range(m):
            if roll[i] > thr:
                # Refine: midpoint between the last reading below
                # base * 1.15 and the first above base * 1.25 nearby.
                j = i
                while j > 0 and av[j - 1] > base * 1.15:
                    j -= 1
                lo_t = at[j - 1] if j > 0 else at[0]
                hi_t = at[i]
                onset = 0.5 * (lo_t + hi_t)
                break
        if onset is None:
            onset = at[roll.index(peak)]
    elif shape == "sustained_rise":
        fr = fit_rise(at, ys)
        if fr is not None:
            _, _, a1, b1, a2, b2, sd = fr
            if b2 > b1:
                # Onset = where the rising line has clearly departed from
                # the baseline trend: the two fitted lines' intersection,
                # plus the time for the steeper line to outrun the baseline
                # trend by max(20%, two pre-segment residual sigmas).
                t_int = (a1 - a2) / (b2 - b1)
                gap = max(math.log(1.2), 2.0 * sd)
                onset = t_int + gap / (b2 - b1)
    else:
        fs = fit_step(at, ys)
        if fs is not None:
            k = fs[0]
            onset = 0.5 * (at[k - 1] + at[k])

    if onset is None:
        # Fallback: first rolling-median crossing of base * 1.15.
        for i in range(m):
            if roll[i] > base * 1.15:
                onset = at[i]
                break
    if onset is None:
        return "no_change", None
    onset = min(max(onset, at[0]), at[-1])

    # --- Confirmation criteria (against active readings, glitches count) ---
    def confirms(t_on):
        pre = [t for t, _ in act if t < t_on]
        post = [t for t, _ in act if t >= t_on]
        if len(pre) < 6 or (pre and pre[-1] - pre[0] < 10.0):
            return False
        if len(post) < 7 or (post and post[-1] - post[0] < 14.0):
            return False
        return True

    if not confirms(onset):
        # A rise fit can land on a degenerate onset near the end of the
        # series (a log-space fit of a value-linear rise).  Fall back to
        # the step fit's change point, which still marks the departure.
        if shape == "sustained_rise":
            fs = fit_step(at, ys)
            if fs is not None:
                alt = 0.5 * (at[fs[0] - 1] + at[fs[0]])
                if confirms(alt):
                    onset = alt
                    return shape, onset
        return "insufficient_data", None

    return shape, onset


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    ts = [float(x) for x in data["timestamps"]]
    vs = [float(x) for x in data["values"]]
    label, onset = classify(ts, vs)
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        stem = fn[:-3]
        process_file(os.path.join(in_dir, fn), os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()
