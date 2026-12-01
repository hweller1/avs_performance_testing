"""Gen 2 results -> one tidy long-format artifact (points.csv) + manifest.json.

The dashboard renders this file and nothing else. Every selection decision that
the old figure scripts made implicitly (which run, which stratum, which rows are trustworthy)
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

RESULTS = Path(os.environ.get("AVS_RESULTS", config.RESULTS))       # e.g. ../results/run3/raw
OUT = Path(os.environ.get("AVS_DASH_OUT", Path(config.ROOT) / "dashboard_out"))

FLOOR_MAX_MS = 3.0          # G1/G5 absolute gate; a row above it is not published

# ── Series identity ───────────────────────────────────────────────────────────────────
# color_key indexes the validated categorical order (blue, orange, aqua, yellow).
# `ref` records what recall is scored against: exact search over the float32 vectors.
QUANT = {
    "scalar": dict(label="Scalar quantized (SQ)", color_key=1, marker="square",
                   dash="solid", ref="float32"),
    "binary": dict(label="Binary quantized (BQ)", color_key=2, marker="triangle-up",
                   dash="solid", ref="float32"),
}

# ── Pinned sources ────────────────────────────────────────────────────────────────────
# EVERY file must be one server build AND one mongot build (read() enforces both): one build for the whole page.
# Set AVS_REQUIRED_MONGOT to the build bench.probe_build reported to refuse any file measured on another mongot build.
REQUIRED_VERSION = os.environ.get("AVS_REQUIRED_SERVER", "9.0.7")
REQUIRED_MONGOT = os.environ.get("AVS_REQUIRED_MONGOT")
# Files allowed to carry a different mongot build, each with its reason. Empty for run 3.
PROVISIONAL_MONGOT = {}   # {"<file>.csv": ("<mongot build>", "<reason>")}
RUN_DATE = "_2026-11-"
# Steady state: one untimed pass of the whole series, then the timed pass, with every warm query also run on each
# replica-set member (core.warm_members).
MULTIDIM_FILES = {"scalar": "multidim_scalar_s80-highcpu_2026-11-05.csv", "binary": "multidim_binary_s80-highcpu_2026-11-05.csv"}
EXACT_SIZES = "exact_sizes_s80-highcpu_2026-11-07_timed.csv"
# 15.3M hnsw + exact and flat from the dedicated exact cluster. ANN at 15.3M comes from binscalar, where the graph is
# memory-resident; on the exact cluster it would share memory with the size collections and a flat 15.3M index.
EXACT_FULL_FILES = ("exact_full_s80-highcpu_2026-11-05_hnsw.csv", "exact_full_s80-highcpu_2026-11-06_flat.csv")
ANN_15M = ("exact_full_s80-highcpu_2026-11-06_ann.csv", None, None,
           "graph memory-resident; 50 queries after a full untimed warm pass over the same 50 (as at the smaller sizes)")
EXACT_QPS_SIZES = "exact_qps_s80-highcpu_2026-11-07_sizes.csv"
EXACT_QPS_15M = "exact_qps_s80-highcpu_2026-11-06_hnsw15m.csv"
LADDER_SCALAR = "full_tput_scalar_Unfiltered_s80-highcpu_ssoff_2026-11-05_perf.csv"
QUALITY = "quality_scifact_s80-highcpu_2026-11-06.csv"
PERF_GLOB = "full_armA_{q}_real_queries_s80-highcpu_ssoff_*_warmcell.csv"          # per-cell full warm pass
FILTERS_GLOB = "filters_{q}_real_queries_s80-highcpu_ssoff_*.csv"
TPUT_PERF_GLOB = "full_tput_{q}_Unfiltered_s80-highcpu_ssoff_*_perf.csv"
TPUT_FILT_GLOB = "full_tput_{q}_excl_50_*_ssoff_*_filt.csv"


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
    if not REQUIRED_MONGOT:
        return rows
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
    """Refuse a file that failed the publication gates. A row that cannot be trusted is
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
    return base + "; one client process (client-bound near ~2,500 QPS)"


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
                 **prov(c["peak"], name, "concurrency ladder"))


import glob as _glob

PENDING = []


def newest(pattern):
    """The single newest file matching a glob, by the date embedded in the name (sorted)."""
    hits = sorted(h for h in _glob.glob(str(RESULTS / pattern)) if RUN_DATE in Path(h).name)
    return Path(hits[-1]).name if hits else None


def sec_sharding():
    """Binary quantization only. Same index definition, same server build, measured back to back."""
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


def sec_exact():
    """p99 and QPS vs collection size. 1k..1M = physical collections (100 queries, full warm pass).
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
                continue          # replaced below by ANN_15M
            put(r, fname, "full 15.3M corpus", 15313970, "p99_ms", "p99 Latency", int(r["Num Test Queries"]),
                "full corpus; 50 queries, full warm pass")
    a_name, a_ver, a_filter, a_note = ANN_15M
    for r in rule_gate(read(a_name, allow_version=a_ver), a_name):
        if r["mechanism"] == "hnsw + ANN" and (a_filter is None or r["Filter Type"] == a_filter):
            put(r, a_name, "15.3M HNSW + ANN, see ANN_15M", 15313970, "p99_ms", "p99 Latency", int(r["Num Test Queries"]), a_note)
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
    f15 = EXACT_QPS_15M if (RESULTS / EXACT_QPS_15M).exists() else None
    if f15:
        qps_rows(f15, "15.3M QPS", "; at 15.3M the exact mechanisms ran concurrency 1 and 10 only with 20-minute windows "
                 "(one query takes 1-2 minutes), so those QPS values are approximate")
    else:
        PENDING.append("exact: 15.3M QPS not yet available")


FILTER_NC = 100   # = limit x 10 at limit 10 (the VDBBench MongoDB client's default ratio); also what mongot's source resolves an
                  # omitted numCandidates to, clamp(8 x limit, 100, 10000) -- set explicitly here so every level uses the same value.


def sec_filtering():
    levels = {"excl_50": 50, "excl_80": 80, "excl_90": 90, "excl_99": 99, "excl_99p9": 99.9}
    qmeta = {q: QUANT[q] for q in ("scalar", "binary")}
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
                     note=f"numCandidates {nc}; {pct}% excluded = {int(float(r['slice_docs'])):,} docs pass; limit 10, storedSource off",
                     **prov(r, name, "filtered sweep"))
    if got < 2:
        PENDING.append(f"filtering: {2-got} of 2 quantization files not yet available")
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
    """storedSource OFF. One client process, requests in flight 1 to 100."""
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
                 note="storedSource OFF, scalar, one client process", **prov(r, LADDER_SCALAR, "concurrency ladder"))


def sec_quality():
    """scifact only (decision 2026-10-05: nfcorpus inverts lexical vs vector, and the point of this
    section is the progression). One run, one metric implementation for every system."""
    name = QUALITY if (RESULTS / QUALITY).exists() else None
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
                     regime="quality", note=note, **prov(r, name, "quality run"))


WAIVED = {}
GAPS = [
    f"every section is MongoDB {REQUIRED_VERSION}; mixing server builds fails the export",
    "perf_recall: scalar and binary only; points under 90% recall fall outside the zoomed axis",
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
    for fn in (sec_perf_recall, sec_dimensionality, sec_filtering, sec_sharding, sec_exact, sec_throughput, sec_quality):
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
