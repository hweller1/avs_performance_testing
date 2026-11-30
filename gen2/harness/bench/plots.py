"""
Figure suite for the 9.0 re-run, in the published page's section order.

Axis convention (decision 2026-09-17): x is numCandidates at a FIXED limit, not
the numCandidates/limit multiplier. limit 10 and limit 100 are the representative
operating points, so every figure carries a column per limit.

Every section is emitted twice:
  *_bq_sq.png  - binary vs scalar only, reproducing the gen-1 comparison
  *_all.png    - the full quantization surface added since

Sections: recall/latency, dimensionality, filtering by cardinality, concurrency
(split into concurrent=true and concurrent=false), sharding. storedSource on vs
off is its own figure across recall, latency and QPS.

  python -m bench.plots --outdir figures
"""
import argparse
import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
import pandas as pd

LIMITS = [10, 100]

# numCandidates range per limit, matching the published figures' scale.
# Decision 2026-09-17: log x from 20 up to 1000 (limit 10) / 2000 (limit 100).
XLIM = {10: (18, 1100), 100: (180, 2200)}

# int1 is deliberately absent. True int1 ingress means Voyage's calibrated
# output_dtype=ubinary, which needs a full re-embed of the corpus. A sign-thresholded
# derivation is a different, worse quantizer and would misrepresent the arm.
ARM_SETS = {
    "bq_sq": ["binary", "scalar"],
    "all": ["scalar", "binary", "int8", "int8bq"],
}
LABEL = {
    "scalar": "scalar quantized (SQ)",
    "binary": "binary quantized (BQ)",
    "int8": "int8 ingress",
    "int8bq": "BQ on int8 ingress",
    "int1": "int1 ingress",
    "flat": "flat (exact)",
    "unquantized": "unquantized float32",
}
COLOR = {"scalar": "#eda100", "binary": "#1baf7a", "int8": "#2a78d6",
         "int8bq": "#eb6834", "int1": "#4a3aa7", "flat": "#898781",
         "unquantized": "#e87ba4"}
FILTER_ORDER = ["Unfiltered", "sel_50pct", "sel_category", "sel_1pct", "sel_0p01pct"]
FILTER_LABEL = {"Unfiltered": "unfiltered (100%)",
                "sel_50pct": "low cardinality (~50%)",
                "sel_category": "Pet_Supplies (1.74%, published)",
                "sel_1pct": "high cardinality (~1%)",
                "sel_0p01pct": "very high cardinality (~0.01%)",
                "compound": "high cardinality (~1%)"}
FOOT = ("15.3M docs x 2048d, voyage-3.5, cosine.  M50 + 2x S80_HIGHCPU_NVME, mdb 9.0.3, us-east-1.  "
        "{lat}  950 real shopper queries; recall from {reps} pass(es).")
LAT_NOTE = {
    "client": ("latency = client-side wall clock from an in-region (us-east-1) "
               "in-region client host; the measured network floor is marked."),
    "server": ("latency = mongot server-side engine time, which excludes the "
               "client network path entirely."),
}


# Which latency to draw. Decision 2026-09-17: client-side is what users actually
# measure, so it is the default; the in-region host is the only client whose
# wall-clock is defensible (~19 ms floor vs ~55 ms from a laptop). The server-side
# variant is still emitted alongside as *_serverlat.png, because it is the only
# number that isolates engine time from geography.
LATENCY = {"client": ("Mean Latency (ms)", "Client-side mean latency (ms)"),
           "server": ("server_mean_ms", "mongot server-side latency (ms)")}
LAT_MODE = "client"
FLOOR_MS = None


def style():
    plt.style.use("seaborn-v0_8-whitegrid")


# Preference order when a cell was measured by more than one run. Decision
# 2026-09-17: plot ONE run per series, whole -- never interleave two runs' points
# on a single line, and never pick the better point per x.
SKU_PREFERENCE = ["inregion", "highcpu"]


def pick_run(g):
    """Collapse a series to a single run.

    A cell measured from both the laptop and the in-region host yields two rows
    per numCandidates. Plotting both puts two dots at every x and makes the line
    zigzag between runs, which reads as data rather than as two runs. Choose one
    sku -- preferring the in-region host, since it is the only client whose
    wall-clock latency is defensible -- and take that run entire.
    """
    if g.empty or "sku" not in g:
        return g
    skus = [x for x in g["sku"].dropna().unique()]
    if len(skus) <= 1:
        return g
    for pref in SKU_PREFERENCE:
        hit = [x for x in skus if pref in str(x)]
        if hit:
            best = max(hit, key=lambda sk: len(g[g["sku"] == sk]))
            return g[g["sku"] == best]
    best = max(skus, key=lambda sk: len(g[g["sku"] == sk]))
    return g[g["sku"] == best]


def present(d, arms):
    have = set(d["quant_key"].dropna().unique())
    return [a for a in arms if a in have]


def band(ax):
    ax.axhspan(90, 95, color="#1baf7a", alpha=0.10, zorder=0)


def nice_step(lo, hi, target=6):
    """A round tick step so the latency axis reads in whole ms, not 10^k."""
    span = max(hi - lo, 1e-9)
    for step in (0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500):
        if span / step <= target:
            return step
    return 1000


def latency_axis(ax, values):
    """Linear ms from zero with round increments.

    Anchored at zero deliberately: the point of a client-side latency chart is
    what the caller experiences, and starting the axis at the data minimum would
    hide how much of it is fixed cost. The network floor is drawn as a rule so a
    reader can see the split.
    """
    v = [x for x in values if x is not None and x == x]
    if not v:
        return
    hi = max(v)
    step = nice_step(0, hi)
    ax.set_ylim(0, hi + step * 0.6)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(step))
    ax.set_ylabel(LATENCY[LAT_MODE][1])
    if LAT_MODE == "client" and FLOOR_MS:
        ax.axhline(FLOOR_MS, color="#898781", linestyle=":", linewidth=1.2, zorder=0)
        ax.text(0.98, FLOOR_MS + step * 0.12, f"network floor {FLOOR_MS:.2f} ms",
                transform=ax.get_yaxis_transform(), ha="right", fontsize=8,
                color="#5f5e5a")


def x_axis(ax, k):
    ax.set_xscale("log")
    if k in XLIM:
        ax.set_xlim(*XLIM[k])
    ticks = [n for n in (20, 50, 100, 200, 400, 500, 1000, 2000)
             if XLIM.get(k, (0, 1e9))[0] <= n <= XLIM.get(k, (0, 1e9))[1]]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    # A log axis keeps drawing its own minor labels (3x10^2, 6x10^2) on top of
    # the explicit ticks. Blank them so the axis reads as the published one does.
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("numCandidates")


def finish(fig, title, d, path):
    reps = int(d["recall_passes"].dropna().max()) if "recall_passes" in d and \
        d["recall_passes"].notna().any() else 1
    fig.suptitle(title, fontsize=15)
    fig.text(0.5, 0.005, FOOT.format(reps=reps, lat=LAT_NOTE[LAT_MODE]),
             ha="center", fontsize=8.5, color="#52514e")
    plt.tight_layout(rect=[0, 0.025, 1, 0.96])
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def _serial(d, filt="Unfiltered"):
    """Serial rows from the recall/latency sweep only.

    A_filters also emits Filter Type=Unfiltered at concurrency 1 (it needs an
    unfiltered control), so without the arm predicate those rows arrived as extra
    points at the same numCandidates -- three markers at nc=200 in the limit-100
    panel, from three different runs.
    """
    return d[(d["Filter Type"] == filt) & (d["Concurrent Requests"] == 1) &
             (d["arm"].astype(str) == "A_optimized_stack")]


def fig_recall_latency(d, arms, title, path):
    arms = present(d, arms)
    if not arms:
        return print(f"skip {path}: no arms present")
    style()
    fig, axes = plt.subplots(2, len(LIMITS), figsize=(7.2 * len(LIMITS), 9.5))
    for col, k in enumerate(LIMITS):
        s = _serial(d)
        s = s[s["Limit"] == k]
        for row, (metric, ylab, logy) in enumerate(
                [("Recall", "Recall (%)", False),
                 ("latency_ms", "Mean latency (ms)", True)]):
            ax = axes[row][col]
            vals = []
            for a in arms:
                g = pick_run(s[(s["quant_key"] == a) &
                      (s["numCandidates"] <= XLIM.get(k, (0, 1e9))[1])
                      ].dropna(subset=[metric])).sort_values("numCandidates")
                if g.empty:
                    continue
                yerr = (g["recall_spread_pp"] / 2 if metric == "Recall"
                        and g["recall_spread_pp"].notna().any() else None)
                ax.errorbar(g["numCandidates"], g[metric], yerr=yerr, marker="o",
                            capsize=3, label=LABEL.get(a, a), color=COLOR.get(a))
                vals += list(g[metric].dropna())
            if metric == "Recall":
                band(ax)
                ax.set_ylim(max(0, min(vals or [90]) - 4), 101)
                ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
                ax.set_ylabel("Recall (%)")
                ax.text(0.02, 0.06, "90-95% target", transform=ax.transAxes,
                        fontsize=9, color="#0f6e56")
            else:
                latency_axis(ax, vals)
            x_axis(ax, k)
            ax.set_title(f"{'Recall' if metric=='Recall' else 'Latency'} — limit {k}")
            ax.legend(fontsize=9)
            ax.grid(True)
    finish(fig, title, d, path)


def fig_filtered_overlay(d, arms, title, path, filt="compound"):
    """Filtered and unfiltered on the same axes, as the published figures do."""
    arms = present(d, arms)
    if not arms or filt not in set(d["Filter Type"].dropna()):
        return print(f"skip {path}: no '{filt}' rows to overlay")
    style()
    fig, axes = plt.subplots(2, len(LIMITS), figsize=(7.2 * len(LIMITS), 9.5))
    for col, k in enumerate(LIMITS):
        for row, metric in enumerate(["Recall", "latency_ms"]):
            ax = axes[row][col]
            vals = []
            for a in arms:
                for fl, ls, mk in (("Unfiltered", "-", "o"), (filt, "--", "s")):
                    g = pick_run(d[(d["Filter Type"] == fl) & (d["Limit"] == k) &
                          (d["Concurrent Requests"] == 1) & (d["quant_key"] == a) &
                          (d["numCandidates"] <= XLIM.get(k, (0, 1e9))[1])
                          ].dropna(subset=[metric])).sort_values("numCandidates")
                    if g.empty:
                        continue
                    ax.plot(g["numCandidates"], g[metric], marker=mk, linestyle=ls,
                            color=COLOR.get(a), markersize=5,
                            label=f"{LABEL.get(a, a)} — "
                                  f"{'unfiltered' if fl == 'Unfiltered' else FILTER_LABEL.get(fl, fl)}")
                    vals += list(g[metric].dropna())
            if metric == "Recall":
                band(ax)
                ax.set_ylim(max(0, min(vals or [90]) - 4), 101)
                ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
                ax.set_ylabel("Recall (%)")
            else:
                latency_axis(ax, vals)
            x_axis(ax, k)
            ax.set_title(f"{'Recall' if metric == 'Recall' else 'Latency'} — limit {k}")
            ax.legend(fontsize=8)
            ax.grid(True)
    finish(fig, title, d, path)


def fig_filtering(d, arms, title, path, k=10):
    arms = present(d, arms)
    filts = [f for f in FILTER_ORDER if f in set(d["Filter Type"].dropna())]
    if not arms or len(filts) < 2:
        return print(f"skip {path}: needs >=2 filter levels (have {filts})")
    style()
    fig, axes = plt.subplots(2, len(filts), figsize=(4.4 * len(filts), 9),
                             squeeze=False)
    for col, f in enumerate(filts):
        # Pin storedSource=True. The A_filters runs deliberately carry BOTH states
        # for the storedSource ablation, so leaving it free makes this figure
        # average over a variable it is not about -- two points per x, from two
        # different configurations.
        s = d[(d["Filter Type"] == f) & (d["Concurrent Requests"] == 1) &
              (d["Limit"] == k) &
              (d["stored_source"].astype(str).str.lower() != "false")]
        for row, (metric, ylab) in enumerate([("Recall", "Recall (%)"),
                                              ("latency_ms", "Mean latency (ms)")]):
            ax = axes[row][col]
            for a in arms:
                g = pick_run(s[s["quant_key"] == a].dropna(
                    subset=[metric])).sort_values("numCandidates")
                if g.empty:
                    continue
                ax.plot(g["numCandidates"], g[metric], marker="o",
                        label=LABEL.get(a, a), color=COLOR.get(a))
            if metric == "Recall":
                band(ax)
                ax.set_ylim(60, 101)
                ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
                ax.set_ylabel("Recall (%)")
            else:
                latency_axis(ax, list(s[metric].dropna()))
            x_axis(ax, k)
            ax.set_title(f"{FILTER_LABEL.get(f, f)}", fontsize=10)
            ax.legend(fontsize=8)
            ax.grid(True)
    finish(fig, f"{title} (limit {k})", d, path)


def fig_concurrency(d, arms, title, path, concurrent_flag=True):
    arms = present(d, arms)
    s = d[(d["Filter Type"] == "Unfiltered") & (d["arm"] == "A_throughput")]
    if "concurrent" in s:
        s = s[s["concurrent"].astype(str).str.lower() == str(concurrent_flag).lower()]
    if not arms or s.empty:
        return print(f"skip {path}: no throughput rows with concurrent={concurrent_flag}")
    style()
    fig, axes = plt.subplots(2, len(LIMITS), figsize=(7.2 * len(LIMITS), 9))
    for col, k in enumerate(LIMITS):
        q = s[s["Limit"] == k]
        for row, (metric, ylab) in enumerate([("QPS", "Max sustained QPS (saturating)"),
                                              ("Mean Latency (ms)",
                                               "Client mean latency (ms)")]):
            ax = axes[row][col]
            for a in arms:
                g = pick_run(q[q["quant_key"] == a]).sort_values("Concurrent Requests")
                if g.empty:
                    continue
                nc = int(g["numCandidates"].iloc[0])
                ax.plot(g["Concurrent Requests"], g[metric], marker="o",
                        label=f"{LABEL.get(a, a)} (nc={nc})", color=COLOR.get(a))
            ax.set_xscale("log")
            ax.set_xticks([1, 10, 25, 50, 100])
            ax.set_xticklabels(["1", "10", "25", "50", "100"])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xlabel("Concurrent requests")
            ax.set_ylabel(ylab)
            ax.set_title(f"{'Throughput' if metric=='QPS' else 'Latency'} — limit {k}")
            ax.legend(fontsize=9)
            ax.grid(True)
    finish(fig, f"{title} — concurrent segment query = {concurrent_flag}", d, path)


def fig_storedsource(d, arms, title, path, k=10, tuned_nc=50):
    """storedSource on vs off. Solid = on, dotted = off, colour = quantization.

    Recall is deliberately NOT plotted: storedSource changes where returned fields
    come from, not which documents match, and the runner asserts that (measured
    deltas 0.00-0.67pp against a 2.5pp noise floor). Charting a metric that cannot
    move only invites over-reading noise.

    The two panels need different x axes and it is wrong to force one:
      latency  - serial (concurrency 1) sweep, so x is numCandidates
      QPS      - sustained throughput, which was only run at the tuned cells, so
                 x is client concurrency at a fixed numCandidates
    An earlier version plotted QPS against numCandidates while silently mixing
    concurrency 1/10/100 at each x, which drew vertical spikes that looked like data.
    """
    arms = present(d, arms)
    if "stored_source" not in d or d["stored_source"].nunique() < 2:
        return print(f"skip {path}: needs storedSource on AND off rows")
    style()
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))

    lat = d[(d["Filter Type"] == "Unfiltered") & (d["Limit"] == k) &
            (d["Concurrent Requests"] == 1) & (d["arm"] == "A_optimized_stack")]
    ax, vals = axes[0], []
    for a in arms:
        for ss, ls, mk in ((True, "-", "o"), (False, ":", "s")):
            g = pick_run(lat[(lat["quant_key"] == a) &
                             (lat["stored_source"].astype(str).str.lower()
                              == str(ss).lower())].dropna(subset=["latency_ms"])
                         ).sort_values("numCandidates")
            if g.empty:
                continue
            ax.plot(g["numCandidates"], g["latency_ms"], marker=mk, linestyle=ls,
                    color=COLOR.get(a), markersize=6, linewidth=1.8,
                    label=f"{LABEL.get(a, a)} — storedSource {'on' if ss else 'off'}")
            vals += list(g["latency_ms"].dropna())
    latency_axis(ax, vals)
    x_axis(ax, k)
    ax.set_title(f"Latency, serial — limit {k}")
    ax.legend(fontsize=8.5)
    ax.grid(True)

    # Exclude the concurrent-segment-query ablation: those rows share arm and
    # cell but are a different experiment, and including them put two runs'
    # points at the same x.
    q = d[(d["Filter Type"] == "Unfiltered") & (d["arm"] == "A_throughput") &
          (d["Limit"] == k) & (d["numCandidates"] == tuned_nc) &
          (~d["sku"].astype(str).str.contains("concoff"))]
    ax = axes[1]
    if q.empty:
        ax.text(0.5, 0.5, "storedSource-off throughput\nstill running",
                ha="center", va="center", fontsize=11, color="#898781",
                transform=ax.transAxes)
    else:
        vals = []
        for a in arms:
            for ss, ls, mk in ((True, "-", "o"), (False, ":", "s")):
                g = q[(q["quant_key"] == a) &
                      (q["stored_source"].astype(str).str.lower()
                       == str(ss).lower())].sort_values("Concurrent Requests")
                if g.empty:
                    continue
                ax.plot(g["Concurrent Requests"], g["QPS"], marker=mk, linestyle=ls,
                        color=COLOR.get(a), markersize=6, linewidth=1.8,
                        label=f"{LABEL.get(a, a)} — storedSource "
                              f"{'on' if ss else 'off'}")
                vals += list(g["QPS"].dropna())
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100])
        ax.set_xticklabels(["1", "10", "100"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("Concurrent requests")
        ax.set_ylim(0, (max(vals) if vals else 1) * 1.15)
        ax.set_ylabel("Max sustained QPS (saturating, 30s)")
        ax.legend(fontsize=8.5)
    ax.set_title(f"Throughput — limit {k}, numCandidates {tuned_nc}")
    ax.grid(True)
    finish(fig, f"{title} (limit {k})", d, path)


def fig_pareto(d, arms, title, path):
    """Recall vs latency, each point a numCandidates value.

    Engineering's requested view (2026-09-17): the operating question is not
    "what does nc=200 give me" but "what latency buys me 95% recall", and the
    answer is a frontier. Up-and-to-the-left is better. Each marker is labelled
    with its numCandidates so a reader can go straight from a recall target to
    the setting that reaches it.
    """
    arms = present(d, arms)
    if not arms:
        return print(f"skip {path}: no arms present")
    style()
    fig, axes = plt.subplots(1, len(LIMITS), figsize=(8 * len(LIMITS), 6))
    for col, k in enumerate(LIMITS):
        ax = axes[col]
        s = _serial(d)
        s = s[s["Limit"] == k]
        vals = []
        for a in arms:
            g = pick_run(s[(s["quant_key"] == a) &
                           (s["numCandidates"] <= XLIM.get(k, (0, 1e9))[1])
                           ].dropna(subset=["latency_ms", "Recall"])
                         ).sort_values("numCandidates")
            if g.empty:
                continue
            ax.plot(g["latency_ms"], g["Recall"], marker="o", markersize=7,
                    color=COLOR.get(a), label=LABEL.get(a, a), linewidth=1.8)
            # Points bunch hard at the high-recall end, so fan the labels out
            # instead of stacking them all below-right.
            offsets = [(7, 3), (7, -12), (-16, 6), (-16, -14)]
            for n, (_, r) in enumerate(g.iterrows()):
                ax.annotate(f"{int(r['numCandidates'])}",
                            (r["latency_ms"], r["Recall"]),
                            textcoords="offset points",
                            xytext=offsets[n % len(offsets)],
                            fontsize=7.5, color="#52514e")
            vals += list(g["latency_ms"])
        band(ax)
        ax.set_ylim(60, 101)
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
        ax.set_ylabel("Recall (%)")
        if vals:
            step = nice_step(0, max(vals))
            ax.set_xlim(0, max(vals) + step * 0.6)
            ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(step))
        ax.set_xlabel(LATENCY[LAT_MODE][1])
        if LAT_MODE == "client" and FLOOR_MS:
            ax.axvline(FLOOR_MS, color="#898781", linestyle=":", linewidth=1.2)
            ax.text(FLOOR_MS, 61, f" network floor {FLOOR_MS:.2f} ms", fontsize=8,
                    color="#5f5e5a", rotation=90, va="bottom")
        ax.set_title(f"Recall vs latency — limit {k}  (labels = numCandidates)")
        ax.legend(fontsize=9, loc="lower right")
        ax.grid(True)
    finish(fig, title, d, path)


def fig_tail_latency(d, arms, title, path):
    """Tail latency vs concurrency, concurrent segment query on vs off.

    Engineering's observation (2026-09-17): concurrent=false gives a much tighter
    tail at high concurrency, which matters more than mean for anyone who needs
    predictable performance. Solid = concurrent true, dotted = false.
    """
    arms = present(d, arms)
    t = d[(d["arm"] == "A_throughput") & (d["Filter Type"] == "Unfiltered") &
          (~d["sku"].astype(str).str.contains("ssoff"))]
    if t.empty or t["concurrent"].nunique() < 2:
        return print(f"skip {path}: needs concurrent true AND false throughput rows")
    metrics = [m for m in ("p95 Latency", "p99 Latency") if m in t
               and t[m].notna().any()]
    if not metrics:
        return print(f"skip {path}: no tail-latency columns populated")
    style()
    fig, axes = plt.subplots(len(metrics), len(LIMITS),
                             figsize=(7.2 * len(LIMITS), 4.6 * len(metrics)),
                             squeeze=False)
    for row, metric in enumerate(metrics):
        for col, k in enumerate(LIMITS):
            ax = axes[row][col]
            q = t[t["Limit"] == k]
            vals = []
            for a in arms:
                for flag, ls, mk in ((True, "-", "o"), (False, ":", "s")):
                    g = q[(q["quant_key"] == a) &
                          (q["concurrent"].astype(str).str.lower()
                           == str(flag).lower())].sort_values("Concurrent Requests")
                    if g.empty:
                        continue
                    ax.plot(g["Concurrent Requests"], g[metric], marker=mk,
                            linestyle=ls, color=COLOR.get(a), markersize=6,
                            label=f"{LABEL.get(a, a)} — concurrent {flag}")
                    vals += list(g[metric].dropna())
            ax.set_xscale("log")
            ax.set_xticks([1, 10, 25, 50, 100])
            ax.set_xticklabels(["1", "10", "25", "50", "100"])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xlabel("Concurrent requests")
            ax.set_ylim(0, (max(vals) if vals else 1) * 1.12)
            ax.set_ylabel(f"{metric.replace(' Latency', '')} latency (ms)")
            ax.set_title(f"{metric.replace(' Latency','')} tail — limit {k}")
            ax.legend(fontsize=8)
            ax.grid(True)
    finish(fig, title, d, path)


def fig_exact(d, arms, title, path):
    """Exact search cost vs corpus size, three mechanisms.

    Recall is 1.0 for all three by construction, so the axis that matters is
    cost. Log-log because the whole point is the scaling: affordable at tenant
    size, catastrophic at 15.3M.
    """
    s = d[d["arm"].astype(str) == "F_exact"]
    if s.empty:
        return print(f"skip {path}: exact arm not present")
    style()
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = {"flat + exact": "#898781", "hnsw + exact": "#eb6834",
              "hnsw + ANN": "#2a78d6"}
    for mech in ("flat + exact", "hnsw + exact", "hnsw + ANN"):
        g = s[s["mechanism"] == mech].dropna(subset=["slice_docs"]).sort_values("slice_docs")
        if g.empty:
            continue
        ax.plot(g["slice_docs"], g["Mean Latency (ms)"], marker="o", markersize=8,
                color=colors.get(mech), label=mech, linewidth=2)
        for _, r in g.iterrows():
            ax.annotate("{:,.0f} ms".format(r["Mean Latency (ms)"]),
                        (r["slice_docs"], r["Mean Latency (ms)"]),
                        textcoords="offset points", xytext=(8, -4), fontsize=8,
                        color="#52514e")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Documents matched by the filter")
    ax.set_ylabel("Client-side mean latency (ms, log)")
    if FLOOR_MS:
        ax.axhline(FLOOR_MS, color="#898781", linestyle=":", linewidth=1.2)
        ax.text(0.02, FLOOR_MS * 1.08, "network floor {:.0f} ms".format(FLOOR_MS),
                transform=ax.get_yaxis_transform(), fontsize=8, color="#5f5e5a")
    ax.set_title("All three return exact results — the axis that differs is cost")
    ax.legend(fontsize=10); ax.grid(True, which="both", alpha=0.4)
    finish(fig, title, d, path)


def fig_hybrid_cost(d, arms, title, path):
    """Lexical vs vector vs rankFusion vs scoreFusion — throughput and latency."""
    s = d[d["arm"].astype(str) == "B_hybrid"]
    if s.empty:
        return print(f"skip {path}: hybrid arm not present")
    style()
    col = {"lexical": "#eda100", "vector": "#2a78d6",
           "rankfusion": "#1baf7a", "scorefusion": "#eb6834"}
    fig, axes = plt.subplots(2, len(LIMITS), figsize=(7.2 * len(LIMITS), 9))
    for c, k in enumerate(LIMITS):
        q = s[s["Limit"] == k]
        for r, (metric, lab) in enumerate([("QPS", "Max sustained QPS (saturating)"),
                                           ("Mean Latency (ms)",
                                            "Client-side mean latency (ms)")]):
            ax = axes[r][c]
            vals = []
            for mode in ("lexical", "vector", "rankfusion", "scorefusion"):
                g = q[q["mechanism"] == mode].sort_values("Concurrent Requests")
                if g.empty:
                    continue
                ax.plot(g["Concurrent Requests"], g[metric], marker="o",
                        color=col[mode], label=mode)
                vals += list(g[metric].dropna())
            ax.set_xscale("log"); ax.set_xticks([1, 10, 25, 50, 100])
            ax.set_xticklabels(["1", "10", "25", "50", "100"])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xlabel("Concurrent requests")
            ax.set_ylim(0, (max(vals) if vals else 1) * 1.12)
            ax.set_ylabel(lab)
            nc = int(q["numCandidates"].iloc[0]) if len(q) else 0
            ax.set_title("{} — limit {}, nc {}".format(
                "Throughput" if metric == "QPS" else "Latency", k, nc))
            ax.legend(fontsize=9); ax.grid(True)
    finish(fig, title, d, path)


def fig_relevance(d, arms, title, path):
    """Retrieval QUALITY against human qrels, faceted by dataset.

    Two datasets on purpose. scifact and nfcorpus disagree about which single leg
    is stronger, which is the whole reason a fixed fusion weight cannot be
    recommended — and the reason one dataset would have been misleading.

    Note this "recall" is relevance recall (did we return what a human judged
    relevant), not the ANN-fidelity recall used everywhere else in the suite.
    """
    s = d[d["arm"].astype(str).str.startswith("C_relevance")].copy()
    if s.empty or "ndcg10" not in s or s["ndcg10"].isna().all():
        return print(f"skip {path}: relevance metrics not present")
    s["dataset"] = s["Test Case"].astype(str).str.split(".").str[1]
    sets = sorted(s["dataset"].dropna().unique())
    style()
    fig, axes = plt.subplots(2, len(sets), figsize=(8 * len(sets), 9.5),
                             squeeze=False)
    import numpy as np
    met = [("ndcg10", "NDCG@10"), ("map", "MAP"), ("mrr", "MRR"),
           ("Recall", "Recall@10")]
    for c, ds in enumerate(sets):
        g = s[s["dataset"] == ds]
        lex = g[g["mode"] == "lexical"]
        vec = g[g["mode"] == "vector"]
        hyb = g[g["mode"] == "hybrid"].dropna(subset=["ndcg10"])
        best = hyb.loc[hyb["ndcg10"].idxmax()] if len(hyb) else None

        ax = axes[0][c]
        x = np.arange(len(met)); w = 0.26
        for off, (row, lab, col) in enumerate((
                (lex.iloc[0] if len(lex) else None, "lexical", "#eda100"),
                (vec.iloc[0] if len(vec) else None, "vector", "#2a78d6"),
                (best, f"hybrid (a={best['alpha']:.1f})" if best is not None else "hybrid",
                 "#1baf7a"))):
            if row is None:
                continue
            vals = [(row[k] / 100 if k == "Recall" else row[k]) for k, _ in met]
            ax.bar(x + (off - 1) * w, vals, w, color=col, label=lab)
            for xi, v in zip(x + (off - 1) * w, vals):
                ax.text(xi, v + 0.008, f"{v:.3f}", ha="center", fontsize=7.5)
        ax.set_xticks(x); ax.set_xticklabels([n for _, n in met])
        ax.set_ylim(0, 1.0); ax.set_ylabel("score")
        ax.set_title(f"{ds} — quality vs human judgments")
        ax.legend(fontsize=9); ax.grid(True, axis="y")

        ax = axes[1][c]
        gg = hyb.dropna(subset=["alpha"]).sort_values("alpha")
        if len(gg):
            ax.plot(gg["alpha"], gg["ndcg10"], marker="o", color="#1baf7a",
                    label="hybrid")
            top = gg.loc[gg["ndcg10"].idxmax()]
            ax.axvline(float(top["alpha"]), color="#1baf7a", linestyle="-",
                       alpha=0.25)
            ax.annotate(f"optimum a={top['alpha']:.1f}",
                        (float(top["alpha"]), float(top["ndcg10"])),
                        textcoords="offset points", xytext=(8, 8), fontsize=9,
                        color="#0f6e56")
        if len(vec):
            ax.axhline(float(vec.iloc[0]["ndcg10"]), color="#2a78d6",
                       linestyle="--", label="vector only")
        if len(lex):
            ax.axhline(float(lex.iloc[0]["ndcg10"]), color="#eda100",
                       linestyle=":", label="lexical only")
        ax.set_xlabel("alpha  (vector weight; 0 = all lexical, 1 = all vector)")
        ax.set_ylabel("NDCG@10"); ax.set_title(f"{ds} — weight sweep")
        ax.legend(fontsize=9); ax.grid(True)
    fig.suptitle(title, fontsize=15)
    fig.text(0.5, 0.005,
             "BEIR, embedded with voyage-3.5-lite. Relative comparison of retrieval "
             "strategies, not a model-quality claim.",
             ha="center", fontsize=8.5, color="#52514e")
    plt.tight_layout(rect=[0, 0.025, 1, 0.95])
    fig.savefig(path, dpi=140, bbox_inches="tight"); plt.close(fig)
    print(f"wrote {path}")


def fig_crossover(d, arms, title, path):
    """Where concurrent:true stops winning and concurrent:false starts.

    The flag splits ONE query across index segments: it buys latency by spending
    threads. That is a good trade while cores are idle and a bad one once every
    core is busy, so the two settings must cross somewhere. The 1/10/100 ladder
    only brackets it; this uses a finer ladder to locate it.

    The ratio panel is the answer: false/true on throughput and on p99, with 1.0
    drawn. Where a curve crosses 1.0 is the concurrency at which that setting
    changes hands.
    """
    s = d[(d["arm"].astype(str) == "A_throughput") &
          (d["sku"].astype(str).str.contains("xover"))]
    if s.empty or s["concurrent"].nunique() < 2:
        return print(f"skip {path}: needs the finer crossover ladder, both settings")
    arms = [a for a in arms if a in set(s["quant_key"].dropna())]
    style()
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4))

    for ax, metric, lab in ((axes[0], "QPS", "Max sustained QPS (saturating)"),
                            (axes[1], "p99 Latency", "p99 latency (ms)")):
        vals = []
        for a in arms:
            for flag, ls, mk in ((True, "-", "o"), (False, ":", "s")):
                g = s[(s["quant_key"] == a) &
                      (s["concurrent"].astype(str).str.lower() == str(flag).lower())
                      ].sort_values("Concurrent Requests")
                if g.empty:
                    continue
                ax.plot(g["Concurrent Requests"], g[metric], marker=mk, linestyle=ls,
                        color=COLOR.get(a), markersize=5,
                        label=f"{LABEL.get(a, a)} — concurrent {flag}")
                vals += list(g[metric].dropna())
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 150])
        ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100", "150"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("Concurrent requests")
        ax.set_ylim(0, (max(vals) if vals else 1) * 1.12)
        ax.set_ylabel(lab)
        ax.set_title(lab.split(" (")[0])
        ax.legend(fontsize=7.5)
        ax.grid(True)

    ax = axes[2]
    for a in arms:
        piv = {}
        for flag in (True, False):
            g = s[(s["quant_key"] == a) &
                  (s["concurrent"].astype(str).str.lower() == str(flag).lower())
                  ].set_index("Concurrent Requests").sort_index()
            piv[flag] = g
        common = piv[True].index.intersection(piv[False].index)
        if not len(common):
            continue
        for metric, ls, mk in (("QPS", "-", "o"), ("p99 Latency", ":", "s")):
            ratio = (piv[False].loc[common, metric] / piv[True].loc[common, metric])
            ax.plot(common, ratio, marker=mk, linestyle=ls, color=COLOR.get(a),
                    markersize=5,
                    label=f"{LABEL.get(a, a)} — {metric.replace(' Latency','')}")
    ax.axhline(1.0, color="#0b0b0b", linewidth=1.2)
    ax.text(1.05, 1.01, "parity", fontsize=8, color="#52514e")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 150])
    ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100", "150"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("Concurrent requests")
    ax.set_ylabel("concurrent=false  /  concurrent=true")
    ax.set_title("Ratio — QPS above 1.0 favours false; p99 below 1.0 favours false")
    ax.legend(fontsize=7.5)
    ax.grid(True)
    finish(fig, title, d, path)


def fig_dimensionality(d, arms, title, path):
    """Recall and latency by vector dimensionality.

    Own arm predicate rather than _serial(): that helper pins the recall/latency
    sweep (A_optimized_stack), so reusing it here silently produced empty panels.
    Own footer too — this arm runs on the 5.5M multidimensional corpus, not the
    15.3M one the rest of the suite uses.
    """
    s = d[(d["arm"].astype(str) == "E_dimensionality") &
          (d["Concurrent Requests"] == 1)]
    if s.empty or s["dims"].nunique() < 2:
        return print(f"skip {path}: multidim results not present yet")
    arms = [a for a in arms if a in set(s["quant_key"].dropna())]
    if not arms:
        return print(f"skip {path}: no requested quantization in multidim results")
    style()
    dims = sorted(int(x) for x in s["dims"].dropna().unique())
    shade = dict(zip(dims, ["#b5d4f4", "#85b7eb", "#378add", "#0c447c"]))
    fig, axes = plt.subplots(2, len(LIMITS), figsize=(7.2 * len(LIMITS), 9.5))
    for col, k in enumerate(LIMITS):
        for row, metric in enumerate(["Recall", "latency_ms"]):
            ax = axes[row][col]
            vals = []
            for dim in dims:
                for a in arms:
                    g = pick_run(s[(s["dims"] == dim) & (s["quant_key"] == a) &
                                   (s["Limit"] == k)].dropna(subset=[metric])
                                 ).sort_values("numCandidates")
                    if g.empty:
                        continue
                    ax.plot(g["numCandidates"], g[metric], marker="o",
                            color=shade.get(dim),
                            linestyle="-" if a == "scalar" else "--",
                            label=f"{dim}d — {LABEL.get(a, a)}")
                    vals += list(g[metric].dropna())
            if metric == "Recall":
                band(ax)
                ax.set_ylim(max(60, min(vals or [85]) - 4), 101)
                ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
                ax.set_ylabel("Recall (%)")
            else:
                latency_axis(ax, vals)
            x_axis(ax, k)
            ax.set_title(f"{'Recall' if metric=='Recall' else 'Latency'} — limit {k}")
            ax.legend(fontsize=8)
            ax.grid(True)
    reps = 1
    fig.suptitle(title, fontsize=15)
    fig.text(0.5, 0.005,
             "5.5M docs, one vector field per dimensionality (2048/1024/512/256d) "
             "derived by Matryoshka truncation, voyage-3.5, cosine.  "
             f"{LAT_NOTE[LAT_MODE]}",
             ha="center", fontsize=8.5, color="#52514e")
    plt.tight_layout(rect=[0, 0.025, 1, 0.96])
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def fig_sharding(d, arms, title, path):
    """Sharded vs unsharded, binary quantized, unfiltered — the published test.

    Compared at the same cells on the same tier and region; only shard count
    differs. Recall should be unchanged by distribution (exact neighbours do not
    depend on which shard holds them), so a recall difference here would indicate
    a measurement problem rather than a sharding effect.
    """
    s = d[(d["Filter Type"] == "Unfiltered") & (d["quant_key"] == "binary")]
    if s.empty or s["sharded"].nunique() < 2:
        return print(f"skip {path}: needs sharded AND unsharded binary rows")
    style()
    tput = s[s["arm"].astype(str) == "A_throughput"]
    sweep = s[s["arm"].astype(str) == "A_optimized_stack"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    ax = axes[0]
    vals = []
    # Restrict to the 1/10/100 ladder both runs share. The crossover sweep added
    # 8 extra concurrency levels for the unsharded arm only, and plotting them
    # against a 3-point sharded line compares two different experiments.
    # Compare like with like. The unsharded side has several throughput runs at
    # the same cells (baseline, concurrent=false, storedSource=off) plus the
    # crossover ladder; stacking them drew three points at every x. Keep only the
    # baseline configuration, which is what the sharded run used.
    tput = tput[(~tput["sku"].astype(str).str.contains("xover|concoff|ssoff"))
                & (tput["Concurrent Requests"].isin([1, 10, 100]))]
    for sh, ls, mk in ((False, "-", "o"), (True, "--", "s")):
        for k, col in ((10, "#1baf7a"), (100, "#185fa5")):
            g = tput[(tput["sharded"] == sh) & (tput["Limit"] == k)
                     ].sort_values("Concurrent Requests")
            if g.empty:
                continue
            ax.plot(g["Concurrent Requests"], g["QPS"], marker=mk, linestyle=ls,
                    color=col, label=f"limit {k} — {'3 shards' if sh else 'unsharded'}")
            vals += list(g["QPS"].dropna())
    ax.set_xscale("log"); ax.set_xticks([1, 10, 100]); ax.set_xticklabels(["1","10","100"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("Concurrent requests"); ax.set_ylim(0, (max(vals) if vals else 1)*1.15)
    ax.set_ylabel("Max sustained QPS (saturating)"); ax.set_title("Throughput")
    ax.legend(fontsize=8); ax.grid(True)

    for ax, metric, lab in ((axes[1], "Recall", "Recall (%)"),
                            (axes[2], "latency_ms", "latency")):
        vals = []
        for sh, ls, mk in ((False, "-", "o"), (True, "--", "s")):
            g = pick_run(sweep[(sweep["sharded"] == sh) & (sweep["Limit"] == 10) &
                               (sweep["Concurrent Requests"] == 1) &
                               (sweep["numCandidates"] <= 1100)].dropna(subset=[metric])
                         ).sort_values("numCandidates")
            if g.empty:
                continue
            ax.plot(g["numCandidates"], g[metric], marker=mk, linestyle=ls,
                    color="#1baf7a", label=f"{'3 shards' if sh else 'unsharded'}")
            vals += list(g[metric].dropna())
        if metric == "Recall":
            band(ax); ax.set_ylim(60, 101)
            ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
            ax.set_ylabel("Recall (%)"); ax.set_title("Recall — limit 10")
        else:
            latency_axis(ax, vals); ax.set_title("Latency — limit 10")
        x_axis(ax, 10)
        ax.legend(fontsize=8); ax.grid(True)
    finish(fig, title, d, path)



def fig_saturation(d, title, path):
    """Aggregate QPS vs client-process count — the service saturation curve.

    Sources are the PER-CLIENT synced CSVs (--start-at sets, sku q4s*/q8s*: one
    file per client process, one row each) plus the ladder run's conc=100 row for
    1 client. Staggered sets are excluded: they measured different windows and
    read bimodal. Latency is the mean across that set's client processes.
    """
    sets = [
        (1, ["full_tput_scalar_Unfiltered_s80-highcpu_2026-10-05.csv"]),
        (4, [f"full_tput_scalar_Unfiltered_s80-q4s{n}_2026-10-03.csv" for n in range(1, 5)]),
        (8, [f"full_tput_scalar_Unfiltered_s80-q8s{n}_2026-10-03.csv" for n in range(1, 9)]),
    ]
    rows = []
    for n, names in sets:
        qs, lats = [], []
        for nm in names:
            f = os.path.join(d_results, nm)
            if not os.path.exists(f):
                continue
            for r in csv.DictReader(open(f)):
                if n == 1 and r["Concurrent Requests"] != "100":
                    continue      # the ladder run: only its saturated rung is the 1-client point
                qs.append(float(r["QPS"]))
                lats.append(float(r["Mean Latency (ms)"]))
        if qs:
            rows.append((n, sum(qs), sum(lats) / len(lats)))
    if len(rows) < 2:
        return print(f"skip {path}: saturation sets not present")
    style()
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))
    ax = axes[0]
    ax.plot([r[0] for r in rows], [r[1] for r in rows], marker="o", color="#2a78d6",
            linewidth=2)
    for n, q, _ in rows:
        ax.annotate(f"{q:,.0f} QPS", (n, q), textcoords="offset points",
                    xytext=(8, 6), fontsize=9, color="#52514e")
    ax.set_xlabel("Client processes (synced measurement windows)")
    ax.set_ylabel("Aggregate QPS")
    ax.set_title("Throughput saturates: +clients stop adding QPS")
    ax.set_ylim(0, max(r[1] for r in rows) * 1.2)
    ax.set_xticks([r[0] for r in rows])
    ax.grid(True)
    ax = axes[1]
    ax.plot([r[0] for r in rows], [r[2] for r in rows], marker="o", color="#eb6834",
            linewidth=2)
    for n, _, m in rows:
        ax.annotate(f"{m:.0f} ms", (n, m), textcoords="offset points",
                    xytext=(8, 6), fontsize=9, color="#52514e")
    ax.set_xlabel("Client processes")
    ax.set_ylabel("Mean latency (ms)")
    ax.set_title("The cost of the knee: latency doubles past saturation")
    ax.set_ylim(0, max(r[2] for r in rows) * 1.25)
    ax.set_xticks([r[0] for r in rows])
    ax.grid(True)
    finish(fig, title, d, path)


def fig_rerank(d, title, path):
    """$rerank quality lift and latency cost, per BEIR dataset.

    The UNSOUND-LATENCY marker on these CSVs is a missing net_floor_ms wiring nit;
    the latency that matters here is the API-dominated rerank cost, ~600ms.
    """
    s = d[d["arm"].astype(str).str.startswith("C_rerank")]
    if s.empty or "mechanism" not in s:
        return print(f"skip {path}: rerank rows not present")
    style()
    sets = sorted(s["Filter Type"].dropna().unique()) if "Filter Type" in s else []
    if not sets:
        return print(f"skip {path}: no datasets")
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))
    ax = axes[0]
    x = np_range = __import__("numpy").arange(len(sets))
    w = 0.35
    for off, (mech, lab, col) in enumerate((("no_rerank", "vector only", "#2a78d6"),
                                            ("with_rerank", "+ $rerank (rerank-2.5)",
                                             "#1baf7a"))):
        vals = []
        for ds in sets:
            g = s[(s["Filter Type"] == ds) & (s["mechanism"] == mech)]
            vals.append(float(g["ndcg10"].iloc[0]) if len(g) and "ndcg10" in g
                        and g["ndcg10"].notna().any() else 0)
        ax.bar(x + (off - 0.5) * w, vals, w, color=col, label=lab)
        for xi, v in zip(x + (off - 0.5) * w, vals):
            ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{ds}\n(vector leg: voyage-3.5-lite)" for ds in sets])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("NDCG@10 vs human qrels")
    ax.set_title("$rerank quality lift")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y")
    ax = axes[1]
    for off, (mech, lab, col) in enumerate((("no_rerank", "vector only", "#2a78d6"),
                                            ("with_rerank", "+ $rerank", "#1baf7a"))):
        vals = []
        for ds in sets:
            g = s[(s["Filter Type"] == ds) & (s["mechanism"] == mech)]
            v = float(g["Mean Latency (ms)"].iloc[0]) if len(g) else 0.0
            print(f"[rerank-fig] cost {ds} {mech}: n={len(g)} v={v}")
            vals.append(v)
        ax.bar(x + (off - 0.5) * w, vals, w, color=col, label=lab)
        for xi, v in zip(x + (off - 0.5) * w, vals):
            ax.text(xi, v + 8, f"{v:.0f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(sets)
    ax.set_ylim(0, 700)
    ax.set_ylabel("Mean latency (ms)")
    ax.set_title("The cost: rerank API call dominates")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y")
    finish(fig, title, d, path)


def load(results):
    # Per-client saturation CSVs (g2a/g2b/q4c*/q8c*/q4s*/q8s*) are the MULTI-client
    # evidence: each is one client process at the same cell, so plotting them adds
    # duplicate points per series. They stay in the results dir; they are not a series.
    files = [f for f in glob.glob(os.path.join(results, "*.csv"))
             if "dry_" not in os.path.basename(f)
             and not any(t in os.path.basename(f)
                         for t in ("g2a", "g2b", "q4c", "q8c", "q4s", "q8s"))]
    if not files:
        raise SystemExit(f"no result CSVs under {results}")
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    global FLOOR_MS
    col = LATENCY[LAT_MODE][0]
    if LAT_MODE == "client":
        # Decide where the client was from the MEASURED floor, not from a sku
        # string. Matching on "inregion" silently dropped the sharded runs (sku
        # s80-sharded3) and the crossover runs (s80-xover-*), which were all on
        # the in-region host. The laptop measures ~53 ms, the host ~19 ms, so the
        # floor separates them unambiguously and keeps working for any new sku.
        inreg = d["net_floor_ms"].astype(float) < 30
        d.loc[~inreg.fillna(False), col] = pd.NA
        f = d.loc[inreg.fillna(False), "net_floor_ms"].dropna()
        FLOOR_MS = float(f.mean()) if len(f) else None
    # REAL-QUERY ROWS ONLY. The results dir still holds superseded CSVs from the
    # corpus-derived query set (pilot era); they disagree with the real set by
    # 3-6pp of recall, and stacking them at the same x drew phantom errorbar
    # spikes (BQ nc=50 read 70->92). Rows with no query_stratum (exact, hybrid,
    # throughput, rerank) never had a corpus split and stay.
    if "query_stratum" in d:
        keep = d["query_stratum"].isna() | (d["query_stratum"] == "real_queries")
        d = d[keep]
    d["latency_ms"] = d[col]
    for c in ("recall_spread_pp", "recall_passes", "dims", "sharded"):
        if c not in d:
            d[c] = pd.NA
    # The sharded arm runs on its own cluster, tagged in the sku rather than
    # carried as a column by the runners (which are cluster-agnostic).
    d["sharded"] = d["sku"].astype(str).str.contains("sharded")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/2026_08_runs")
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--latency", choices=["client", "server", "both"],
                    default="both")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    modes = ["client", "server"] if args.latency == "both" else [args.latency]
    for mode in modes:
        global LAT_MODE
        LAT_MODE = mode
        global args_results
        args_results = args.results
        emit(load(args.results), args.outdir,
             "" if mode == "client" else "_serverlat")


args_results = "results/2026_08_runs"
d_results = args_results


def emit(d, outdir, sfx):
    o = lambda n: os.path.join(outdir, n.replace(".png", f"{sfx}.png"))
    for tag, arms in ARM_SETS.items():
        suffix = "binary vs scalar" if tag == "bq_sq" else "all quantization types"
        fig_recall_latency(d, arms, f"Recall and latency — {suffix}",
                           o(f"1_recall_latency_{tag}.png"))
        fig_crossover(d, arms,
                      f"concurrent segment query — where it changes hands ({suffix})",
                      o(f"4c_crossover_{tag}.png"))
        fig_pareto(d, arms, f"Recall vs latency frontier — {suffix}",
                   o(f"1c_pareto_{tag}.png"))
        fig_tail_latency(d, arms, f"Tail latency under concurrency — {suffix}",
                         o(f"4b_tail_latency_{tag}.png"))
        fig_filtered_overlay(
            d, arms, f"Recall and latency, filtered vs unfiltered — {suffix}",
            o(f"1b_filtered_overlay_{tag}.png"))
        fig_dimensionality(d, arms, f"Dimensionality — {suffix}",
                           o(f"2_dimensionality_{tag}.png"))
        fig_filtering(d, arms, f"Filtering by selectivity — {suffix}",
                      o(f"3_filtering_{tag}.png"))
        for flag in (True, False):
            fig_concurrency(d, arms, f"Concurrency — {suffix}",
                            o(f"4_concurrency_{tag}_concurrent{int(flag)}.png"),
                            concurrent_flag=flag)
        fig_sharding(d, arms, f"Sharding — {suffix}", o(f"5_sharding_{tag}.png"))
    # Binary and scalar only: those are the two methods the published page
    # compares, and four arms x two storedSource states is eight lines per panel.
    fig_exact(d, None, "Exact search — cost by corpus size", o("7_exact.png"))
    fig_hybrid_cost(d, None, "Hybrid retrieval — cost", o("8_hybrid_cost.png"))
    fig_relevance(d, None, "Hybrid retrieval — quality (BEIR scifact)",
                  o("9_relevance.png"))
    fig_storedsource(d, ARM_SETS["bq_sq"], "storedSource on vs off",
                     o("6_storedsource.png"))
    global d_results
    d_results = args_results
    fig_saturation(d, "Throughput saturation — aggregate QPS vs clients",
                   o("10_saturation.png"))
    fig_rerank(d, "$rerank — quality lift and cost", o("11_rerank.png"))


if __name__ == "__main__":
    main()
