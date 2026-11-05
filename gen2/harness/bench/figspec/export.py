"""Run-2 results -> one tidy long-format artifact (points.csv) + manifest.json.

The dashboard renders this file and nothing else. Every selection decision that
plots.py made implicitly (which run, which stratum, which rows are trustworthy)
is made HERE, explicitly, so the browser never has to re-implement it.

Selection is by PINNED FILE with a stated reason -- not "newest wins". Newest-wins
is how run 1 drew two storedSource modes as one series (the vertical spikes in the
old PNGs) and how corpus-derived and real-query rows got mixed.

Usage:  python -m bench.dashboard export
"""
import csv
import json
import math
import os
import re
from pathlib import Path

import config

RESULTS = Path(config.RESULTS)
OUT = Path(config.ROOT) / "dashboard_out"

FLOOR_MAX_MS = 3.0          # G1/G5 absolute gate; a row above it is not published

# ── Series identity ───────────────────────────────────────────────────────────────────
# color_key indexes the validated categorical order (blue, orange, aqua, yellow).
# `ref` records what recall is scored against. int8 arms are scored against exact
# search in INT8 space, scalar/binary against float32: the two references measure
# different things (int8's quantization loss is excluded from its recall), so the
# renderer dashes the int8 family and says so. Putting them on one axis unmarked is
# what made int8 look like it "dominates".
QUANT = {
    "scalar": dict(label="Scalar quantized (SQ)", color_key=1, marker="square",
                   dash="solid", ref="float32"),
    "binary": dict(label="Binary quantized (BQ)", color_key=2, marker="triangle-up",
                   dash="solid", ref="float32"),
    "int8":   dict(label="int8 ingress", color_key=3, marker="circle",
                   dash="dashed", ref="int8"),
    "int8bq": dict(label="BQ on int8 ingress", color_key=4, marker="triangle-down",
                   dash="dashed", ref="int8"),
}

# ── Pinned sources ────────────────────────────────────────────────────────────────────
# EVERY file must be one server build AND one mongot build (read() enforces both). Decision 2026-10-06: one
# build for the whole page. Run 2 = 9.0.4 / 1.76.0. Run 3's builds come
# from the environment (set them from results/build_probe_*.json) rather than being guessed here.
#   AVS_RUN=run3 AVS_REQUIRED_SERVER=9.0.x AVS_REQUIRED_MONGOT=1.79.0 python -m bench.dashboard export
RUN = os.environ.get("AVS_RUN", "run2")
_RUN_BUILDS = {"run2": ("9.0.4", "1.76.0")}
if RUN in _RUN_BUILDS:
    REQUIRED_VERSION, REQUIRED_MONGOT = _RUN_BUILDS[RUN]
else:
    try:
        REQUIRED_VERSION, REQUIRED_MONGOT = os.environ["AVS_REQUIRED_SERVER"], os.environ["AVS_REQUIRED_MONGOT"]
    except KeyError as e:
        raise SystemExit(f"AVS_RUN={RUN}: set {e.args[0]} from the build probes before exporting")
# Files allowed to carry a different mongot build, each with its reason. Empty for every
# published run.
PROVISIONAL_MONGOT = {}   # {"<file>.csv": ("<mongot build>", "<reason>")}
PERF_GLOB = "full_armA_{q}_real_queries_s80-highcpu_ssoff_*_warmcell.csv"          # per-cell full warm pass
MULTIDIM_FILES = {"scalar": "multidim_scalar_s80-highcpu_2026-10-07.csv",           # per-cell full warm pass
                  "binary": "multidim_binary_s80-highcpu_2026-10-07.csv"}
EXACT_SIZES = "exact_sizes_s80-highcpu_2026-10-07_thorough.csv"
EXACT_FULL_FILES = ("exact_full_s80-highcpu_2026-10-07_hnswfw.csv", "exact_full_s80-highcpu_2026-10-07_flatfw.csv")
# ONE deliberate exception to the 9.0.4-only rule (decision 2026-10-08): the 15.3M HNSW+ANN latency. The 9.0.4 re-run read 5 ms, but it
# repeats the same 50 queries after a full warm pass (cache-flattered); the 9.0.3 run timed 50 DISTINCT queries after a light warm and is the
# honest figure for "ANN over the full corpus". The cluster that produced it no longer exists, so it cannot be re-measured on 9.0.4.
ANN_15M_OLD = ("exact_s80-highcpu_2026-10-03.csv", "9.0.3")
EXACT_QPS_SIZES = "exact_qps_s80-highcpu_2026-10-07.csv"
EXACT_QPS_15M_GLOB = "exact_qps_s80-highcpu_*_hnsw15m.csv"
FILTERS_GLOB = "filters_{q}_real_queries_s80-highcpu_ssoff_*.csv"
QUALITY_GLOB = "quality_scifact_s80-highcpu_*.csv"
TPUT_PERF_GLOB = "full_tput_{q}_Unfiltered_s80-highcpu_ssoff_*_perf.csv"
TPUT_FILT_GLOB = "full_tput_{q}_excl_50_*_ssoff_*_filt.csv"
TPUT_SS_GLOB = "full_tput_{q}_Unfiltered_s80-highcpu_ss{m}_*_{t}.csv"
STOREDSOURCE_RERUN_GLOB = "full_armA_scalar_real_queries_s80-highcpu_ss{m}_2026-10-05_rerun{n}.csv"
LADDER_SCALAR = "full_tput_scalar_Unfiltered_s80-highcpu_ssoff_2026-10-05_perf.csv"   # throughput tab ladder
SAT_GLOB = "full_tput_scalar_Unfiltered_s80-sat{n}s{i}_ssoff_*_sat{n}c.csv"            # synced --start-at windows


# ── Helpers ───────────────────────────────────────────────────────────────────────────
def read(name, allow_version=None):
    """Read a pinned file. Refuses any server build other than REQUIRED_VERSION unless this exact file was named in an
    explicit, documented exception (allow_version)."""
    p = RESULTS / name
    if not p.exists():
        raise FileNotFoundError(f"pinned source missing: {name}")
    with open(p, newline="") as f:
        rows = list(csv.DictReader(f))
    ok = {REQUIRED_VERSION} | ({allow_version} if allow_version else set())
    bad = {r.get("server_version") for r in rows if r.get("server_version") not in (None, "") and r.get("server_version") not in ok}
    if bad:
        raise ValueError(f"{name}: server {sorted(bad)} != {REQUIRED_VERSION}. The page is one build only; "
                         f"re-measure on {REQUIRED_VERSION} or do not use this file.")
    # mongot gate. Before run 3 this didn't exist, so a file measured on another mongot build exported silently.
    # A missing or "unrecorded" value fails too: an unlabelled row is exactly the one that can't be trusted.
    # allow_version exceptions are run-2-era files (one server build back) and keep the run-2 mongot label.
    ok_m = {REQUIRED_MONGOT} | ({PROVISIONAL_MONGOT[name][0]} if name in PROVISIONAL_MONGOT else set())
    if allow_version:
        ok_m |= {r.get("mongot_version") for r in rows}
    bad_m = {r.get("mongot_version") or "unrecorded" for r in rows} - ok_m
    if bad_m:
        raise ValueError(f"{name}: mongot {sorted(bad_m)} != {REQUIRED_MONGOT}. Mixed mongot builds can't share a page; "
                         f"re-measure, or list the file in PROVISIONAL_MONGOT with its reason.")
    return rows


def num(v):
    try:
        x = float(v)
        return None if math.isnan(x) else x
    except (TypeError, ValueError):
        return None


def rule_gate(rows, name):
    """Refuse a file that failed the run-2 gates. A row that cannot be trusted is
    omitted loudly rather than drawn: floor above the absolute bar means the client is
    not in-region; n_failed_queries>0 means a broken config reads as low QPS."""
    for r in rows:
        fl = num(r.get("net_floor_ms"))
        if fl is None or fl > FLOOR_MAX_MS:
            raise ValueError(f"{name}: net_floor_ms={fl} fails the {FLOOR_MAX_MS} ms gate")
        if (num(r.get("n_failed_queries")) or 0) > 0:
            raise ValueError(f"{name}: has failed queries")
    return rows


def rule_real_queries_only(rows, name):
    """Drop every row not from the 950-phrase real query set. Decided 2026-10-02
    that it REPLACES the corpus-derived set; mixing them drew phantom errorbar spikes."""
    keep = [r for r in rows if r.get("query_stratum") == "real_queries"]
    if len(keep) != len(rows):
        raise ValueError(f"{name}: contains non-real-query rows -- wrong pinned file")
    return keep


def rule_serial_only(rows):
    """Latency percentiles come from concurrency==1 rows only."""
    return [r for r in rows if r.get("Concurrent Requests") == "1"]


def prov(r, source, why):
    return dict(
        source_file=source, pin_reason=why, run_date=r.get("run_date", ""),
        server_version=r.get("server_version", ""), mongot_version=r.get("mongot_version", ""),
        sku=r.get("sku", ""), net_floor_ms=r.get("net_floor_ms", ""),
        query_stratum=r.get("query_stratum", ""), enn_encoding=r.get("enn_encoding", ""),
        corpus=r.get("corpus_coll", ""), stored_source=r.get("stored_source", ""),
    )


POINTS = []


def emit(**kw):
    base = dict(section="", facet="", series_id="", series_label="", color_key="", marker="",
                dash="", x_name="", x_value="", label="", metric="", value="", n_samples="",
                regime="serial", note="")
    base.update(kw)
    if base["value"] in ("", None):
        return
    POINTS.append(base)


LAT = (("p99_ms", "p99 Latency"),)      # p99 only (decision 2026-10-06): p95 and mean are not shown anywhere


def n_samples(r):
    return int(float(r["Num Test Queries"]) * float(r.get("recall_passes") or 1))


# ── Sections ──────────────────────────────────────────────────────────────────────────
def ladder_cells(name):
    """Group a run_throughput file into cells: peak QPS across the concurrency ladder, the conc=1 rung,
    and whether the peak landed on the top rung (then it is a lower bound, not a located peak)."""
    rows = rule_gate(read(name), name)
    cells = {}
    for r in rows:
        cells.setdefault((r["Filter Type"], r["Limit"], int(r["numCandidates"])), []).append(r)
    out = []
    for (flt, k, nc), rs in cells.items():
        peak = max(rs, key=lambda r: num(r["QPS"]))
        top = max(int(r["Concurrent Requests"]) for r in rs)
        one = next((r for r in rs if int(r["Concurrent Requests"]) == 1), None)
        out.append(dict(filter=flt, k=k, nc=nc, peak=peak, one=one, rungs=len(rs),
                        pinned=int(peak["Concurrent Requests"]) == top, recall=num(rs[0].get("Recall")),
                        n=int(peak["Num Test Queries"])))
    return out


def qps_note(c):
    base = ("peak landed on the top rung (concurrency 100): a lower bound, not a located peak"
            if c["pinned"] else f"peak at concurrency {c['peak']['Concurrent Requests']}")
    return base + "; one client process (client-bound near ~2,500 QPS; the service itself saturates near ~7,200 with several clients)"


def sec_perf_recall():
    recall_by_cell = {}
    for q in ("scalar", "binary"):
        name = newest(PERF_GLOB.format(q=q))
        if name is None:
            PENDING.append(f"perf_recall: {q} sweep not yet available")
            continue
        m = QUANT[q]
        for r in rule_serial_only(rule_real_queries_only(rule_gate(read(name), name), name)):
            k, nc, rec = r["Limit"], int(r["numCandidates"]), num(r["Recall"])
            recall_by_cell[(q, k, nc)] = rec
            for metric, col in LAT:
                emit(section="perf_recall", facet=f"limit={k}", series_id=q, series_label=m["label"],
                     color_key=m["color_key"], marker=m["marker"], dash=m["dash"],
                     x_name="recall_ann", x_value=rec, label=nc, metric=metric,
                     value=num(r[col]), n_samples=n_samples(r),
                     note="untimed full warm pass at each cell's numCandidates before timing",
                     **prov(r, name, "per-cell-warm sweep"))
    for q in ("scalar", "binary"):
        name = newest(TPUT_PERF_GLOB.format(q=q))
        if name is None:
            PENDING.append(f"perf_recall: QPS ladder for {q} not yet available")
            continue
        m = QUANT[q]
        for c in ladder_cells(name):
            rec = recall_by_cell.get((q, c["k"], c["nc"]))
            if rec is None:
                continue
            emit(section="perf_recall", facet=f"limit={c['k']}", series_id=q, series_label=m["label"],
                 color_key=m["color_key"], marker=m["marker"], dash=m["dash"], x_name="recall_ann",
                 x_value=rec, label=c["nc"], metric="qps_peak", value=num(c["peak"]["QPS"]),
                 n_samples=c["n"], regime="ladder_peak", note=qps_note(c) + "; storedSource off",
                 **prov(c["peak"], name, "run-2 concurrency ladder"))


import glob as _glob

PENDING = []


def newest(pattern):
    """The single newest file matching a glob, by the date embedded in the name (sorted)."""
    hits = sorted(_glob.glob(str(RESULTS / pattern)))
    return Path(hits[-1]).name if hits else None


SCALEOUT_CONFIGS = {   # label -> (series label, color_key, marker)
    "unsh": ("Unsharded", 1, "circle"),
    "hash": ("Sharded, hashed _id", 2, "square"),            # the filter field is NOT the shard key here
    "rng":  ("Sharded, range on filter field", 3, "triangle-up"),   # the filter field IS the shard key here
}
SCALEOUT_SCENARIOS = {   # filter name -> label. Only these two are shown (the 67% and 0.01% filters stay in results/ and the scope doc).
    "Unfiltered":    "No filter",
    "shard_lte3333": "Filter <= 3333 (33% of corpus = the data on one shard)",
}


def sec_scaleout():
    """Backend saturation: N synced client processes against one (cluster, collection), per scenario. Aggregate QPS is the
    SUM over clients; p99 is the MEAN of the per-client p99s. Binary quantization, limit 10, storedSource off, 9.0.4."""
    for label, (lab, ck, mk) in SCALEOUT_CONFIGS.items():
        for n in (1, 4, 8, 12, 16):
            files = []
            for i in range(1, n + 1):
                f = newest(f"full_tput_binary_*_s80-{label}-n{n}c{i}_ssoff_*_{label}n{n}.csv")
                if f is None:
                    break
                files.append(f)
            if len(files) < n:
                if n <= 8 or files:      # 12/16 are an optional extension: absent is fine, partial is a problem
                    PENDING.append(f"scaleout: {label} with {n} clients incomplete ({len(files)}/{n} files)")
                continue
            agg = {}
            for f in files:
                for r in rule_gate(read(f), f):
                    key = (r["Filter Type"], int(r["numCandidates"]))
                    a = agg.setdefault(key, dict(qps=0.0, p99=[], n=0, docs=r.get("slice_docs"), row=r, file=f))
                    a["qps"] += num(r["QPS"]); a["p99"].append(num(r["p99 Latency"])); a["n"] += int(r["Num Test Queries"])
            for (flt, nc), a in agg.items():
                if flt not in SCALEOUT_SCENARIOS or nc not in (50, 1000):
                    continue
                docs = f"{int(float(a['docs'])):,} documents pass; " if a["docs"] else ""
                for metric, val in (("qps_peak", a["qps"]), ("p99_ms", sum(a["p99"]) / len(a["p99"]))):
                    emit(section=f"scaleout_nc{nc}", facet=SCALEOUT_SCENARIOS[flt], series_id=label, series_label=lab,
                         color_key=ck, marker=mk, dash="solid", x_name="client_processes", x_value=n, label=n,
                         metric=metric, value=round(val, 3), n_samples=a["n"], regime="saturation",
                         note=f"{docs}{n} synced client process(es), 100 in flight each; limit 10, numCandidates {nc}; "
                              + {"unsh": "replica set", "hash": "3 shards, filter field is NOT the shard key (matches spread over every shard)",
                                 "rng": "3 shards, filter field IS the shard key (matches contiguous on one or two shards)"}[label] + "; "
                              "binary quantization, storedSource off; QPS = sum over clients, p99 = mean of per-client p99",
                         **prov(a["row"], a["file"], "synchronised scale-out windows"))


def sec_sharding():
    """Binary quantization only. Same index definition, same server build (9.0.4), measured back to back."""
    arms = {"unsharded": ("Unsharded", 1, "circle", "solid"),
            "sharded": ("Sharded, hashed _id", 2, "square", "solid")}
    for w, (lab, ck, mk, dash) in arms.items():
        sw = newest(f"full_armA_binary_real_queries_s80-highcpu_ssoff_*_{w}.csv")
        tp = newest(f"full_tput_binary_Unfiltered_s80-highcpu-{w}_ssoff_*_{w}.csv")
        if not (sw and tp):
            PENDING.append(f"sharding: {w} files not yet available")
            continue
        note = ("binary quantization; 3 shards, ~6 search-node entries vs 2 unsharded (about 3x the search hardware); "
                "storedSource off") if w == "sharded" else "binary quantization; 1 replica set, 2 search nodes; storedSource off"
        for r in rule_serial_only(rule_real_queries_only(rule_gate(read(sw), sw), sw)):
            k, nc = r["Limit"], int(r["numCandidates"])
            for metric, col in (("recall_ann", "Recall"), ("p99_ms", "p99 Latency")):
                emit(section="sharding", facet=f"limit={k}", series_id=w, series_label=lab, color_key=ck, marker=mk,
                     dash=dash, x_name="numCandidates", x_value=nc, label=nc, metric=metric, value=num(r[col]),
                     n_samples=n_samples(r), note=note, **prov(r, sw, "sharding sweep"))
        for c in ladder_cells(tp):
            emit(section="sharding", facet=f"limit={c['k']}", series_id=w, series_label=lab, color_key=ck, marker=mk,
                 dash=dash, x_name="numCandidates", x_value=c["nc"], label=c["nc"], metric="qps_peak",
                 value=num(c["peak"]["QPS"]), n_samples=c["n"], regime="ladder_peak",
                 note=note + "; " + qps_note(c), **prov(c["peak"], tp, "sharding concurrency ladder"))


def sec_dimensionality():
    """Scalar AND binary on the 5.5M Matryoshka corpus. Series label = '<dim>d <SQ|BQ>': colour = dimensionality,
    marker = quantization (square SQ, triangle BQ), the encoding in the original brief."""
    short = {"scalar": ("SQ", "square", "solid"), "binary": ("BQ", "triangle-up", "dashed")}
    for q, name in MULTIDIM_FILES.items():
        if not (RESULTS / name).exists():
            PENDING.append(f"dimensionality: {q} file not yet available")
            continue
        tag, mk, dash = short[q]
        for r in rule_serial_only(rule_real_queries_only(rule_gate(read(name), name), name)):
            d, k, nc = int(r["dims"]), r["Limit"], int(r["numCandidates"])
            for metric, col in (("recall_ann", "Recall"),) + LAT:
                emit(section="dimensionality", facet=f"limit={k}", series_id=f"{q}-{d}",
                     series_label=f"{d}d {tag}", color_key=d, marker=mk, dash=dash,
                     x_name="numCandidates", x_value=nc, label=nc, metric=metric,
                     value=num(r[col]), n_samples=n_samples(r),
                     note="5.5M-doc Matryoshka-derived corpus; untimed full warm pass per cell",
                     **prov(r, name, "per-cell-warm multidim run"))


def leg_agreement():
    """Max relative p99 difference between the two interleaved legs (first cell of each limit excluded,
    since that is where cold-start shows). Recorded in the note so showing ONE leg is a stated choice."""
    worst = 0.0
    for mode in ("on", "off"):
        n1, n2 = (STOREDSOURCE_RERUN_GLOB.format(m=mode, n=i) for i in (1, 2))
        if not ((RESULTS / n1).exists() and (RESULTS / n2).exists()):
            return None
        r1 = {(r["Limit"], int(r["numCandidates"])): num(r["p99 Latency"]) for r in read(n1)}
        r2 = {(r["Limit"], int(r["numCandidates"])): num(r["p99 Latency"]) for r in read(n2)}
        first = {}
        for (k, nc) in r2:
            first[k] = min(first.get(k, nc), nc)
        for key in r2:
            if key[1] != first[key[0]] and r1.get(key) and r2[key]:
                worst = max(worst, abs(r1[key] - r2[key]) / r2[key])
    return worst


def sec_storedsource():
    """ON vs OFF on the real query set, ONE series per mode: the second leg of an interleaved
    ON,OFF,ON,OFF run, i.e. both modes already warm. Emitted for two views: vs recall, vs numCandidates."""
    agree = leg_agreement()
    found = 0
    for mode in ("on", "off"):
        name = STOREDSOURCE_RERUN_GLOB.format(m=mode, n=2)
        if not (RESULTS / name).exists():
            continue
        found += 1
        for r in rule_serial_only(rule_real_queries_only(rule_gate(read(name), name), name)):
            k, nc, rec = r["Limit"], int(r["numCandidates"]), num(r["Recall"])
            common = dict(facet=f"limit={k}", series_id=f"ss-{mode}", series_label=f"storedSource {mode.upper()}",
                          color_key=1 if mode == "off" else 2, marker="circle" if mode == "off" else "square",
                          dash="solid", label=nc, n_samples=n_samples(r),
                          note="scalar, 9.0.4; second leg of an interleaved ON,OFF,ON,OFF run (both modes warm)"
                               + (f"; first leg agrees within {agree:.0%} on p99 (first cell of each limit excluded)"
                                  if agree is not None else ""))
            for metric, col in (("recall_ann", "Recall"),) + LAT:
                emit(section="storedsource_nc", x_name="numCandidates", x_value=nc, metric=metric,
                     value=num(r[col]), **common, **prov(r, name, "interleaved rerun, second leg"))
            for metric, col in LAT:
                emit(section="storedsource_recall", x_name="recall_ann", x_value=rec, metric=metric,
                     value=num(r[col]), **common, **prov(r, name, "interleaved rerun, second leg"))
    if found < 2:
        PENDING.append("storedsource: interleaved rerun not yet available")


def sec_storedsource_limit():
    """x = limit 10/25/50/100 at numCandidates = 10 x limit (settled), scalar and binary, ON vs OFF.
    Ladder QPS plus the conc=1 rung's latency. Legs a1/b1 are the two halves of an ABBA order."""
    got = 0
    for q in ("scalar", "binary"):
        for mode in ("on", "off"):
            for t, leg in (("b1", 2),):      # second leg of the ABBA order: both modes already warm
                name = newest(TPUT_SS_GLOB.format(q=q, m=mode, t=t))
                if name is None:
                    continue
                got += 1
                for c in ladder_cells(name):
                    k = int(c["k"])
                    common = dict(section="storedsource_limit", facet=f"quant={q}", series_id=f"ss-{mode}",
                                  series_label=f"storedSource {mode.upper()}", color_key=1 if mode == "off" else 2,
                                  marker="circle" if mode == "off" else "square", dash="solid",
                                  x_name="limit", x_value=k, label=f"limit {k}, nc {c['nc']}")
                    emit(metric="qps_peak", value=num(c["peak"]["QPS"]), n_samples=c["n"], regime="ladder_peak",
                         note=qps_note(c), **common, **prov(c["peak"], name, "limit sweep, ladder"))
                    if c["one"]:
                        for metric, col in (("p99_ms", "p99 Latency"),):
                            emit(metric=metric, value=num(c["one"][col]), n_samples=int(c["one"]["Num Test Queries"]),
                                 note="one request in flight (concurrency 1 rung)", **common,
                                 **prov(c["one"], name, "limit sweep, ladder"))
    if got == 0:
        PENDING.append("storedsource: limit sweep (QPS) not yet available")


def sec_exact():
    """p99 and QPS vs collection size on 9.0.4. 1k..1M = physical collections (100 queries, full warm pass).
    15.3M = the full corpus (50 queries, full warm pass); QPS there is approximate (see notes)."""
    mech = {"hnsw + ANN": ("hnsw-ann", "HNSW + ANN", 1, "circle"),
            "hnsw + exact": ("hnsw-exact", "HNSW + exact:true", 2, "square"),
            "flat + exact": ("flat", "Flat index (exact)", 3, "triangle-up")}

    def put(r, src, why, docs, metric, col_or_val, n, note, regime="serial"):
        sid, lab, ck, mk = mech[r["mechanism"]]
        emit(section="exact", facet="all", series_id=sid, series_label=lab, color_key=ck, marker=mk, dash="solid",
             x_name="corpus_docs", x_value=docs, label=f"{docs:,} docs", metric=metric,
             value=num(r[col_or_val]) if isinstance(col_or_val, str) else col_or_val,
             n_samples=n, regime=regime, note=note, **prov(r, src, why))

    for r in rule_gate(read(EXACT_SIZES), EXACT_SIZES):
        put(r, EXACT_SIZES, "physical-collection sweep", int(float(r["slice_docs"])), "p99_ms", "p99 Latency",
            int(r["Num Test Queries"]), "physical collection; scalar-quantized HNSW / unquantized flat; 100 queries, full warm pass")
    for fname in EXACT_FULL_FILES:
        if not (RESULTS / fname).exists():
            PENDING.append(f"exact: {fname} not yet available")
            continue
        for r in rule_gate(read(fname), fname):
            if r["mechanism"] == "hnsw + ANN":
                continue          # replaced below by the 9.0.3 figure (see ANN_15M_OLD)
            put(r, fname, "full 15.3M corpus", 15313970, "p99_ms", "p99 Latency", int(r["Num Test Queries"]),
                "full corpus; 50 queries, full warm pass")
    old_name, old_ver = ANN_15M_OLD
    for r in rule_gate(read(old_name, allow_version=old_ver), old_name):
        if r["Filter Type"] == "full_15.3M" and r["mechanism"] == "hnsw + ANN":
            put(r, old_name, "EXCEPTION: 9.0.3 figure, see ANN_15M_OLD", 15313970, "p99_ms", "p99 Latency", int(r["Num Test Queries"]),
                "MongoDB 9.0.3 build (the only non-9.0.4 point on the page): 50 distinct queries, light warm-up. A 9.0.4 re-run read ~5 ms "
                "but repeated the same 50 queries after a full warm pass, which flatters ANN; this is the honest figure for ANN over 15.3M")
    # QPS: peak across the concurrency ladder, per (size, mechanism)
    def qps_rows(fname, why, extra):
        groups = {}
        for r in rule_gate(read(fname), fname):
            groups.setdefault((int(float(r["slice_docs"])), r["mechanism"]), []).append(r)
        for (docs, mname), rs in groups.items():
            peak = max(rs, key=lambda r: num(r["QPS"]))
            top = max(int(r["Concurrent Requests"]) for r in rs)
            put(peak, fname, why, docs, "qps_peak", "QPS", int(peak["Num Test Queries"]),
                f"peak at concurrency {peak['Concurrent Requests']} of {sorted({int(r['Concurrent Requests']) for r in rs})}; "
                "one client process" + extra, regime="ladder_peak")
    if (RESULTS / EXACT_QPS_SIZES).exists():
        qps_rows(EXACT_QPS_SIZES, "exact QPS ladder, physical collections", "")
    else:
        PENDING.append("exact: size QPS ladder not yet available")
    f15 = newest(EXACT_QPS_15M_GLOB)
    if f15:
        qps_rows(f15, "15.3M QPS", "; at 15.3M the exact mechanisms ran concurrency 1 and 10 only with 20-minute windows "
                 "(one query takes 1-2 minutes), so those QPS values are approximate")
    else:
        PENDING.append("exact: 15.3M QPS not yet available")


FILTER_NC = 100   # = limit x 10 at limit 10 (the VDBBench MongoDB client's default ratio); also what mongot's source resolves an
                  # omitted numCandidates to, clamp(8 x limit, 100, 10000) -- not available on the 9.0.4 build we ran.


def sec_filtering():
    levels = {"excl_50": 50, "excl_80": 80, "excl_90": 90, "excl_99": 99, "excl_99p9": 99.9}
    # All four quantization types (original brief). The int8 family's recall is scored against exact
    # search in INT8 space, scalar/binary against float32 -- drawn dashed and noted on every point.
    qmeta = {q: QUANT[q] for q in ("scalar", "binary", "int8", "int8bq")}
    got = 0
    for q, m in qmeta.items():
        name = newest(FILTERS_GLOB.format(q=q))
        if name is None:
            continue
        got += 1
        for r in rule_serial_only(rule_real_queries_only(rule_gate(read(name), name), name)):
            pct = levels[r["Filter Type"]]
            nc = int(r["numCandidates"])
            if nc != FILTER_NC:
                continue
            for metric, col in (("recall_ann", "Recall"),) + LAT:
                emit(section="filtering", facet=f"excl={pct}", series_id=q, series_label=m["label"],
                     color_key=m["color_key"], marker=m["marker"], dash="solid", x_name="filter_excluded_pct",
                     x_value=pct, label=f"{pct}%", metric=metric, value=num(r[col]), n_samples=n_samples(r),
                     note=(f"numCandidates {nc}; {pct}% excluded = {int(float(r['slice_docs'])):,} docs pass; limit 10, storedSource off"
                           + ("; recall scored against exact search in int8 space (not float32)" if m["ref"] == "int8" else "")),
                     **prov(r, name, "run-2 filtered sweep"))
    if got < 4:
        PENDING.append(f"filtering: {4-got} of 4 quantization files not yet available")
    for q, m in qmeta.items():
        name = newest(TPUT_FILT_GLOB.format(q=q))
        if name is None:
            PENDING.append(f"filtering: QPS ladder for {q} not yet available")
            continue
        for c in ladder_cells(name):
            if c["nc"] != FILTER_NC:
                continue
            pct = levels[c["filter"]]
            emit(section="filtering", facet=f"excl={pct}", series_id=q, series_label=m["label"],
                 color_key=m["color_key"], marker=m["marker"], dash="solid", x_name="filter_excluded_pct",
                 x_value=pct, label=f"{pct}%", metric="qps_peak", value=num(c["peak"]["QPS"]),
                 n_samples=c["n"], regime="ladder_peak", note=qps_note(c) + f"; {pct}% excluded",
                 **prov(c["peak"], name, "filtered concurrency ladder"))


def sec_throughput():
    """9.0.4, storedSource OFF. Ladder = one client process; clients = synced multi-process windows."""
    rows = rule_gate(read(LADDER_SCALAR), LADDER_SCALAR)
    for r in rows:
        k, nc, c = r["Limit"], int(r["numCandidates"]), int(r["Concurrent Requests"])
        if (k, nc) not in (("10", 50), ("100", 200)):
            continue
        for metric, col in (("qps_peak", "QPS"), ("p99_ms", "p99 Latency")):
            emit(section="throughput", facet="ladder", series_id=f"lim{k}-nc{nc}",
                 series_label=f"limit {k}, numCandidates {nc}",
                 color_key=1 if k == "10" else 2, marker="circle" if k == "10" else "square",
                 dash="solid", x_name="concurrency", x_value=c, label=c, metric=metric,
                 value=num(r[col]), n_samples=int(r["Num Test Queries"]), regime="ladder",
                 note="storedSource OFF, scalar, one client process", **prov(r, LADDER_SCALAR, "9.0.4 ladder"))
    one = next(r for r in rows if r["Limit"] == "10" and int(r["numCandidates"]) == 50 and r["Concurrent Requests"] == "100")
    pts = {1: ([num(one["QPS"])], [num(one["p99 Latency"])], one, LADDER_SCALAR)}
    for n in (4, 8):
        qs, ps, last = [], [], None
        for i in range(1, n + 1):
            fn = newest(SAT_GLOB.format(n=n, i=i))
            if fn is None:
                PENDING.append(f"throughput: {n}-client set incomplete")
                qs = None
                break
            r = rule_gate(read(fn), fn)[0]
            qs.append(num(r["QPS"])); ps.append(num(r["p99 Latency"])); last = r
        if qs:
            pts[n] = (qs, ps, last, f"{n} synced client processes")
    for n, (qs, ps, r, fn) in sorted(pts.items()):
        for metric, v in (("qps_peak", sum(qs)), ("p99_ms", sum(ps) / len(ps))):
            emit(section="throughput", facet="clients", series_id="aggregate",
                 series_label="Aggregate across client processes", color_key=1, marker="circle",
                 dash="solid", x_name="client_processes", x_value=n, label=n,
                 metric=metric, value=round(v, 3), n_samples=len(qs), regime="saturation",
                 note="storedSource OFF, limit 10, nc 50, concurrency 100 per client; QPS = sum over clients, "
                      "p99 = mean of the per-client p99s", **prov(r, fn, "synced --start-at windows"))


def sec_quality():
    """scifact only (decision 2026-10-05: nfcorpus inverts lexical vs vector, and the point of this
    section is the progression). One run, one metric implementation for every system."""
    name = newest(QUALITY_GLOB)
    if name is None:
        PENDING.append("quality: run_quality not yet available")
        return
    rows = read(name)
    by = {r["mode"]: r for r in rows}
    base = [("lexical", "Lexical", 1, "lexical"), ("vector", "Vector", 2, "vector"),
            ("hybrid", "Hybrid", 3, "hybrid (cv alpha)")]
    for depth in (10, 50):
        facet = f"rerank_depth={depth}"
        systems = list(base) + [("vector-rerank", "Vector + rerank", 4, f"vector + rerank @{depth}"),
                                ("hybrid-rerank", "Hybrid + rerank", 5, f"hybrid + rerank @{depth}")]
        for sid, lab, ck, key in systems:
            r = by.get(key)
            if r is None:
                PENDING.append(f"quality: {key} missing (hybrid -> $rerank may have failed)")
                continue
            note = ""
            if sid == "hybrid":
                note = "alpha chosen by 2-fold cross-validation, scored on held-out queries"
            if "rerank" in sid:
                note = (f"{r['mechanism']}; numDocsToRerank={depth}" +
                        (" = limit: can only reorder the top 10, so Recall@10 is unchanged" if depth == 10 else ""))
            for metric, col in (("ndcg10", "ndcg10"), ("map", "map"), ("mrr", "mrr")):
                emit(section="quality", facet=facet, series_id=sid, series_label=lab, color_key=ck,
                     marker="circle", dash="solid", x_name="system", x_value=lab, label=lab,
                     metric=metric, value=num(r[col]), n_samples=int(r["Num Test Queries"]),
                     regime="quality", note=note, **prov(r, name, "run-2 quality run"))


# Sections the spec asks for that have NO run-2 data. Declared, not silently dropped.
WAIVED = {
    "sharding": "No run-2 sharded measurement. Run-1 sharded files predate the in-region client.",
}
GAPS = [
    "every section is MongoDB 9.0.4 and build mixing fails the export, with ONE labelled exception: the 15.3M HNSW + ANN p99 (9.0.3, 50 distinct queries) on the Exact Search tab",
    "perf_recall: scalar and binary only; points under 90% recall fall outside the zoomed axis",
    "storedSource: limits 10 and 100 in the sweep views; scalar for the recall views",
    "exact: scalar-quantized HNSW and unquantized flat; flat-index QPS at 15.3M was not measured",
    "quality: scifact only; MAP/MRR computed for every system by one runner",
]


def invariants():
    """(section, facet, series_id, metric, x_name, x_value) must be unique -- the direct
    negation of every duplicate-series artifact in the run-1 incident log."""
    seen = {}
    for p in POINTS:
        key = (p["section"], p["facet"], p["series_id"], p["metric"], p["x_name"], str(p["x_value"]))
        if key in seen:
            raise AssertionError(f"duplicate point {key} from {p['source_file']} and {seen[key]}")
        seen[key] = p["source_file"]
    bad = [p for p in POINTS if p["metric"] == "qps_peak" and p["regime"] == "serial"]
    if bad:
        raise AssertionError("a serial row was labelled as QPS")


def main():
    POINTS.clear()
    PENDING.clear()
    for fn in (sec_perf_recall, sec_dimensionality, sec_filtering, sec_sharding, sec_scaleout, sec_storedsource, sec_storedsource_limit, sec_exact,
               sec_throughput, sec_quality):
        fn()
    invariants()
    OUT.mkdir(exist_ok=True)
    cols = list(POINTS[0].keys())
    with open(OUT / "points.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(POINTS)
    counts = {}
    for p in POINTS:
        counts[p["section"]] = counts.get(p["section"], 0) + 1
    (OUT / "manifest.json").write_text(json.dumps(
        dict(points=len(POINTS), by_section=counts, waived=WAIVED, gaps=GAPS, pending=list(PENDING)), indent=2))
    print(f"[export] {len(POINTS)} points -> {OUT/'points.csv'}  {counts}")
    for pnd in PENDING:
        print(f"[export] PENDING: {pnd}")
    return POINTS


if __name__ == "__main__":
    main()
