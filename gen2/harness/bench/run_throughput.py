"""
Throughput at the published numCandidates ratios, under sustained load.

Two corrections over the grid sweep:

1. RATIO. The grid's concurrency cells ran at nc = 100x limit. Gen 1 tuned to the
   90-95% recall target instead: limit 10 / nc 50 (5x) and limit 100 / nc 200 (2x).
   At nc=1000 we were doing ~20x the work the target needs, so the published QPS
   was measuring the wrong operating point.

2. SUSTAINED LOAD. QPS was computed over a single pass of the 50 published
   queries. You cannot hold 100 requests in flight with 50 queries, so
   concurrency 100 measured ramp-up and ramp-down, not steady state. Here each
   cell drives the query set on a loop for --seconds, and only completions inside
   the measurement window count.

Recall is still reported, taken from a serial pass over the 50 queries against the
same per-arm ENN cache, so a tuned ratio can be shown to actually land in the band.

  AVS_BENCH_URI="$AVS_URI_INT8" python -m bench.run_throughput --quant int8 --sku s80-inregion
"""
import argparse
import json
import itertools
import threading
import time

import numpy as np

import config
from bench import core

# (limit, numCandidates) — the gen-1 published ratios, chosen for 90-95% recall.
CELLS = [(10, 50), (100, 200)]
# 1,10,100 was too coarse: the concurrent-segment-query crossover sits somewhere
# between 10 and 100, and 25/50 bracket it. Peak-at-100 also cannot be told apart
# from "still climbing" -- the verify gate below flags that, but only a rung past
# the peak can answer it.
CONCURRENCY = [1, 10, 25, 50, 100]


def count_matches(coll, clause):
    """Index-only match count via the `count` command (COUNT_SCAN over idx_highcard).

    count_documents() runs an aggregation ($match + $group) that, on the sharded cluster, FETCHED every matching
    8 KB document: counting 10M matches stalled a run for 13+ minutes. The count command reads the index alone.
    Falls back to count_documents only if the command is refused."""
    try:
        r = coll.database.command("count", coll.name, query=clause, hint=config.FILTER_MONGOD_INDEX,
                                  maxTimeMS=900000)
        return int(r["n"])
    except Exception as e:
        print(f"[tput] count command failed ({type(e).__name__}); falling back to count_documents", flush=True)
        return coll.count_documents(clause, maxTimeMS=900000, hint=config.FILTER_MONGOD_INDEX)


def sustained(coll, index, embeddings, k, candidates, concurrency, seconds,
              encoding="float", filter_clause=None, path=None, exact=False):
    """Drive the query set on a loop for `seconds`. Returns (qps, latencies, n_failed).

    filter_clause and path are REQUIRED for filtered and multidim throughput:
    without them this function can only ever measure the unfiltered single-field
    case, and no filtered/multidim throughput cell can be produced at all.
    """
    stop = threading.Event()
    lat_lock = threading.Lock()
    lats, done, failed = [], [0], [0]

    def worker(start_offset):
        local = []
        for i in itertools.count(start_offset):
            if stop.is_set():
                break
            emb = embeddings[i % len(embeddings)]
            pipeline = [
                core.vector_search_stage(index, emb, k, candidates,
                                         filter_clause=filter_clause,
                                         encoding=encoding, path=path, exact=exact),
                {"$project": {path or config.VECTOR_FIELD: 0}},
            ]
            t0 = time.time()
            try:
                core.run_titles_query(coll, pipeline, k)
            except Exception as e:
                # No silent continue: run 1's throughput worker swallowed a hard
                # ModuleNotFoundError this way and logged the cell as a success.
                # Count and surface every failure; a cell whose failures are
                # non-zero is refused downstream, not averaged in.
                with lat_lock:
                    failed[0] += 1
                print(f"[tput] worker query failed: {type(e).__name__}: "
                      f"{str(e)[:120]}", flush=True)
                continue
            local.append(time.time() - t0)
        with lat_lock:
            lats.extend(local)
            done[0] += len(local)

    threads = [threading.Thread(target=worker, args=(n,), daemon=True)
               for n in range(concurrency)]
    t_start = time.time()
    for t in threads:
        t.start()
    time.sleep(seconds)
    stop.set()
    for t in threads:
        t.join(timeout=30)
    elapsed = time.time() - t_start
    return done[0] / elapsed, lats, failed[0]


MIN_SAMPLES = 100      # fewer sustained completions than this and the cell measured
                       # ramp-up, not steady state


def verify_throughput(rows, levels):
    """Sanity gates on the throughput table before anything publishes.

    Hard failures raise; the peak-pinned check only warns, because "QPS still
    climbing at the top rung" needs a rung above it to prove, not a guess.
    """
    problems = []
    for r in rows:
        # A cell whose worker queries failed is not a measurement — the failure
        # path skips the latency sample, so both QPS and the percentiles are
        # computed over a survivor-biased subset.
        if r["n_failed_queries"]:
            problems.append(f"{r['Test Case']}: {r['n_failed_queries']} failed queries")
        if (r["Num Test Queries"] or 0) < MIN_SAMPLES:
            problems.append(f"{r['Test Case']}: only {r['Num Test Queries']} samples "
                            f"< {MIN_SAMPLES} — measured ramp-up, not steady state")
        # At concurrency > 1 a MEASURED QPS must beat the serial 1000/mean
        # (that is the whole point of concurrency). Equality within 1% means the
        # number was derived from the latency set, not measured against a clock.
        qps, mean = r["QPS"], r["Mean Latency (ms)"]
        if qps and mean and r["Concurrent Requests"] > 1:
            derived = 1000.0 / mean
            if abs(qps - derived) / derived < 0.01:
                problems.append(f"{r['Test Case']}: QPS {qps:,.0f} == 1000/mean "
                                f"({derived:,.0f}) — derived, not measured")
    # Peak pinned to the top rung: cannot distinguish "peak" from "still climbing"
    # without a rung above the observed peak.
    top = max(levels)
    for r in rows:
        if r["Concurrent Requests"] != top:
            continue
        peers = [x for x in rows
                 if x["Limit"] == r["Limit"] and x["numCandidates"] == r["numCandidates"]
                 and x["Filter Type"] == r["Filter Type"]]
        if peers and r["QPS"] == max(x["QPS"] or 0 for x in peers):
            print(f"[tput] WARN peak QPS at k={r['Limit']} nc={r['numCandidates']} "
                  f"({r['Filter Type']}) sits on the TOP rung (conc={top}) — "
                  f"add a rung above to prove it is a peak, not a climb")
            break
    if problems:
        raise SystemExit("[tput] VERIFY GATES FAILED:\n  " + "\n  ".join(problems))
    print("[tput] verify gates ok: no failed queries, all cells sustained, "
          "QPS measured (not derived)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", choices=list(config.VECTOR_INDEXES), required=True)
    ap.add_argument("--sku", required=True)
    ap.add_argument("--seconds", type=int, default=30)
    ap.add_argument("--concurrency", default=None,
                    help="comma-separated levels; default 1,10,100. Use a finer "
                         "ladder to locate the concurrent-segment-query crossover, "
                         "which sits somewhere between 10 and 100.")
    ap.add_argument("--cells", default=None,
                    help="comma-separated k:nc pairs, e.g. 10:50")
    ap.add_argument("--start-at", type=float, default=None,
                    help="unix epoch to sleep to BEFORE the sustained cells (after "
                         "local warmup). Gives multi-client runs a common "
                         "measurement window -- staggered windows made the 8-client "
                         "per-client numbers bimodal (measured 2026-10-03).")
    ap.add_argument("--tag", default="", help="filename suffix, e.g. a1 / b1 for ABBA legs")
    ap.add_argument("--known-counts", default=None,
                    help="JSON {filter: matched_docs}. Use these instead of counting. Needed for a HASHED-shard-key "
                         "collection, where counting a filter forces a fetch of every matching 8 KB document (shard "
                         "ownership check) and takes many minutes. Valid only because the corpus is identical.")
    ap.add_argument("--verify-counts", action="store_true",
                    help="with --known-counts: ALSO measure the count and refuse to run if it differs")
    ap.add_argument("--collection", default=None, help="override the collection (sharded experiment: the range-sharded copy)")
    ap.add_argument("--skip-recall", action="store_true",
                    help="no serial recall pass and no ENN artifact: for throughput-only experiments on filters we "
                         "have no ground truth for. Recall column is empty.")
    ap.add_argument("--slot", type=float, default=None,
                    help="with --start-at: window i starts at start_at + i*slot. Every client process runs the same "
                         "sequence, so all clients are inside the same window at the same time for EVERY cell, not "
                         "just the first (staggered windows overstate aggregate QPS).")
    ap.add_argument("--filters", default="Unfiltered",
                    help="comma-separated keys from config.FILTER_SWEEP; each key "
                         "becomes its own set of cells (measured selectivity is "
                         "counted and stamped per level)")
    args = ap.parse_args()

    levels = ([int(x) for x in args.concurrency.split(",")]
              if args.concurrency else CONCURRENCY)
    cells = ([tuple(int(y) for y in c.split(":")) for c in args.cells.split(",")]
             if args.cells else CELLS)
    index = config.VECTOR_INDEXES[args.quant]
    encoding = config.QUERY_ENCODING.get(args.quant, "float")
    config.require_model_for(args.quant)
    filter_names = [f.strip() for f in args.filters.split(",") if f.strip()]
    coll = core.get_collection(args.collection or config.collection_for(args.quant))
    # Run-2 query set + batched ENN artifact, same as run_sweep: the legacy
    # per-query exact:true path costs ~45 min per arm and the batched artifact
    # is already built. 950 corpus-derived queries also make conc=100 genuinely
    # sustained -- 50 queries cannot hold 100 requests in flight.
    embeddings, embeddings_rows = core.load_query_set(stratum="real_queries")
    floor = core.measure_floor()
    prov = core.provenance(index, arm="A_throughput", sku=args.sku,
                           net_floor_ms=floor, coll=coll, quant_key=args.quant,
                           enn_source_index=index)
    needed = tuple(filter_names)
    enn, _enn_meta = (({}, {}) if args.skip_recall else
                      core.load_batched_enn(coll, field=config.VECTOR_FIELD, encoding=encoding,
                                            metric=config.SIMILARITY, filters=needed))
    if enn is None:
        raise SystemExit(
            f"[tput] no batched ENN artifact covering {needed} for "
            f"{coll.name}/{config.VECTOR_FIELD} encoding={encoding}. Build it "
            f"first: python -m bench.enn_build --encoding {encoding} "
            f"--filters {','.join(needed)}")
    warm = core.warmup_until_stable(coll, index, embeddings, encoding=encoding)
    # Everything slow happens BEFORE the synchronised clock starts: filter match counts (a count over millions of
    # documents) and one untimed full pass per (filter, cell). Doing either between windows would make some
    # windows start late on some clients.
    counts = {}
    for fname in filter_names:
        clause = None if fname == "Unfiltered" else config.FILTER_SWEEP.get(fname)
        if clause is None:
            continue
        known = json.load(open(args.known_counts)).get(fname) if args.known_counts else None
        if known is not None and not args.verify_counts:
            counts[fname] = int(known)
        else:
            counts[fname] = count_matches(coll, clause)
            if known is not None and counts[fname] != int(known):
                raise SystemExit(f"[tput] {fname}: measured {counts[fname]:,} != known {int(known):,} -- the collection "
                                 "does not hold the same data as the reference")
        print(f"[tput] {fname}: {counts[fname]:,} documents pass", flush=True)
        for k, nc in cells:
            core.warmup(coll, index, embeddings, clause, k=k, candidates=nc, encoding=encoding, n=len(embeddings))
    if args.start_at:
        wait = args.start_at - time.time()
        if wait > 0:
            print(f"[tput] warmed; holding until T0 in {wait:.0f}s", flush=True)
            time.sleep(wait)

    rows = []
    idlook_before = core.idlookup_counters(coll)
    for fname in filter_names:
        clause = None if fname == "Unfiltered" else config.FILTER_SWEEP.get(fname)
        if fname != "Unfiltered" and clause is None:
            raise SystemExit(f"[tput] unknown filter {fname!r}; known: "
                            f"{sorted(config.FILTER_SWEEP)}")
        # Measured selectivity gate: we were burned once by an ASSUMED
        # selectivity (the published "~3%" that measured 1.74%), so a filtered
        # cell publishes only against a counted, within-tolerance level.
        if clause is not None:
            n = counts.get(fname)
            if n is None:
                n = coll.count_documents(clause, maxTimeMS=600000, hint=config.FILTER_MONGOD_INDEX)
            nominal = config.RUN2_FILTER_MEASURED.get(fname, {}).get("matched")
            if nominal and abs(n - nominal) / nominal > 0.01:
                raise SystemExit(
                    f"[tput] {fname}: counted {n:,} docs vs nominal {nominal:,} "
                    f"(>1%) — the cluster's data is not what the level assumes")
            print(f"[tput] {fname}: {n:,} docs pass the filter "
                  f"(nominal {nominal:,})" if nominal else f"[tput] {fname}: {n:,} docs pass the filter (measured)")
        exact_lists = ([None] * len(embeddings) if args.skip_recall
                       else core.enn_lists_for(enn, embeddings_rows, fname))
        for k, nc in cells:
            # Recall once per (k, nc): it does not depend on client concurrency.
            if args.skip_recall:
                serial = {"Recall": None}
            else:
                serial = core.run_cell(coll, index, embeddings, k, nc, 1, clause,
                                       exact_lists, encoding, with_explain=True)
            if args.slot and args.start_at:
                # window index counts every sustained window this process has run
                tgt = args.start_at + len(rows) * args.slot
                delta = tgt - time.time()
                if delta > 0:
                    time.sleep(delta)
                elif -delta > 2.0:     # a few hundred ms late is normal; only warn when a window is genuinely missed
                    print(f"[tput] WARN window {len(rows)} is {-delta:.0f}s late; slot {args.slot}s is too short "
                          f"for this cell", flush=True)
            for conc in levels:
                print(f"[tput] {args.quant} {fname} k={k} nc={nc} conc={conc} "
                      f"({args.seconds}s sustained)")
                qps, lats, n_failed = sustained(coll, index, embeddings, k, nc,
                                                conc, args.seconds, encoding,
                                                filter_clause=clause)
                rows.append({
                    "Test Case": (f"15.3M.{config.DIMS}.k{k}.candidates{nc}."
                                  f"sustained{args.seconds}s.concurrency{conc}."
                                  f"test_queries{len(embeddings)}"),
                    "Dimensions": config.DIMS, "Limit": k, "numCandidates": nc,
                    "Concurrent Requests": conc,
                    "Num Test Queries": len(lats),
                    "Filter Type": fname,
                    "Recall": serial["Recall"],
                    "Mean Latency (ms)": float(np.mean(lats)) * 1000 if lats else None,
                    "p95 Latency": float(np.percentile(lats, 95)) * 1000 if lats else None,
                    "p99 Latency": float(np.percentile(lats, 99)) * 1000 if lats else None,
                    "QPS": qps,
                    "n_failed_queries": n_failed,
                    "slice_docs": counts.get(fname),
                    "server_mean_ms": serial.get("server_mean_ms"),
                    "server_p50_ms": serial.get("server_p50_ms"),
                    "server_p99_ms": serial.get("server_p99_ms"),
                    "warmup_passes": warm,
                    **prov,
                })
                print(f"       -> {qps:,.0f} QPS  recall {(serial['Recall'] if serial['Recall'] is not None else float('nan')):.1f}%  "
                      f"mean {np.mean(lats)*1000:.1f}ms  n={len(lats):,} "
                      f"failed={n_failed}")

    # idLookup path gate: every measured query must take the SAME execution
    # path. A non-zero notHandled delta means some queries silently fell back
    # to the legacy path and the cell mixes two executions (storedSource ON
    # legitimately bypasses idLookup entirely — all deltas zero either way).
    idlook_after = core.idlookup_counters(coll)
    for k in ("sbe.notHandled", "aggregation.notHandled"):
        delta = idlook_after.get(k, 0) - idlook_before.get(k, 0)
        if delta:
            raise SystemExit(f"[tput] idLookup {k} moved +{delta} during the run — "
                             "mixed execution paths; the cell is not one measurement")

    verify_throughput(rows, levels)

    tag = "_".join(filter_names)
    ss = "on" if config.RETURN_STORED_SOURCE else "off"
    core.write_results(rows,
                       f"full_tput_{args.quant}_{tag}_{args.sku}_ss{ss}_{prov['run_date']}"
                       f"{('_' + args.tag) if args.tag else ''}.csv")


if __name__ == "__main__":
    main()
