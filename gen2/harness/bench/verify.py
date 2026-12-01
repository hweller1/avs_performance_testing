"""
Soundness gate for a results CSV. Run after every arm.

Exists because two independent defects invalidated a full day of measurements on
2026-09-15 and neither was visible in the output: one shared ENN cache across seven
arms (built by an index that was later dropped), and a network floor of 56.7-70.0 ms
under an ~87 ms mean. Both would have been caught by checks 4 and 6 below.

  python -m bench.verify results/2026_08_runs/full_armA_scalar_*.csv
"""
import argparse
import glob
import sys

import pandas as pd

import config

EXPECTED_PUBLISHED_CELLS = 100   # k=5 -> 10, k=10 -> 9, k=100 -> 6 cells, x 4 tests


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    return ok


# Which checks apply to which arm. The gate was written for the published grid
# sweep and then run across every file, so it failed loudly on arms that are not
# grids: throughput is 6 cells by design, the crossover ladder is 11, sustained
# load reports completion counts that necessarily vary with concurrency, and the
# exact arm deliberately spans two clusters. Those were all false alarms, and a
# gate that cries wolf stops being read.
GRID_ARMS = {"A_optimized_stack"}
MULTI_CLUSTER_ARMS = {"F_exact"}
# Arms that deliberately vary one configuration field within a file: F_exact
# sweeps index_name across mechanisms, A_filters sweeps stored_source for the
# ablation. Several distinct provenance tuples is the POINT there. The defect this
# check guards -- two runs indistinguishable from their own metadata -- is still
# covered, because the varying field is recorded on every row.
ABLATION_ARMS = {"F_exact", "A_filters"}
SUSTAINED_ARMS = {"A_throughput", "B_hybrid"}
# The relevance arm scores retrieval quality against human qrels. It has no
# numCandidates axis to be monotonic in, its "Recall" column is relevance recall
# rather than ANN fidelity, and it does not measure a network floor because its
# latency is not the claim. Sweep-shaped checks do not apply to it.
QUALITY_PREFIX = "C_relevance"


def _is_quality(arms):
    return any(a.startswith(QUALITY_PREFIX) for a in arms)


def _arms(d):
    return set(d["arm"].dropna().astype(str)) if "arm" in d else set()


def verify(path):
    d = pd.read_csv(path)
    arms = _arms(d)
    print(f"\n{path}  ({len(d)} rows, arm {'/'.join(sorted(arms)) or '?'})")
    results = []

    # 1. Published header preserved, byte-exact, in order.
    head = list(d.columns[:11])
    results.append(check(
        "published CSV header preserved", head == config.CSV_COLUMNS[:11],
        "" if head == config.CSV_COLUMNS[:11] else f"got {head}"))

    # 2. Grid completeness — a cell erroring out silently shows up here.
    if arms & GRID_ARMS:
        results.append(check("full published grid (100 cells)",
                             len(d) == EXPECTED_PUBLISHED_CELLS,
                             f"{len(d)} rows"))

    # 3. Recall non-degenerate. All-zero means the recall key is broken (a missing
    #    _id stringifies to "None" and collapses the set to one element); all-100
    #    means an ENN cache collision or an accidental exact path.
    r = d["Recall"].dropna()
    if len(r):
        results.append(check("recall not all-zero", r.max() > 1.0,
                             f"max {r.max():.2f}"))
        results.append(check("recall not uniformly 100", not (r.min() == 100.0),
                             f"min {r.min():.2f}"))

    # 4. ENN provenance — the 2026-09-15 defect. The ground truth must come from the
    #    index being measured, not from whichever arm happened to write the cache.
    if "enn_source_index" in d and "index_name" in d:
        same = (d["enn_source_index"].astype(str) == d["index_name"].astype(str)).all()
        results.append(check("ENN source matches the measured index", same,
                             "" if same else "ground truth came from another index"))
    else:
        results.append(check("ENN provenance recorded", False,
                             "enn_source_index column absent — pre-fix file"))

    # 5. Provenance uniquely identifies the arm. full_armA_flat and
    #    full_armA_unquantized were previously indistinguishable from their metadata.
    keys = [c for c in ("cluster_host", "index_name", "quant_key", "similarity",
                        "stored_source", "concurrent", "embedding_model")
            if c in d]
    if keys:
        n = d[keys].astype(str).drop_duplicates().shape[0]
        if arms & ABLATION_ARMS:
            results.append(check(
                "ablation arm: varying field recorded on every row",
                n > 1 and d[["index_name", "stored_source"]].notna().all().all(),
                f"{n} distinct tuples, as intended for this arm"))
        else:
            results.append(check("one provenance tuple per file", n == 1,
                                 f"{n} distinct"))

    # 6. Floor gate — the other 2026-09-15 defect.
    if "net_floor_ms" in d:
        f = d["net_floor_ms"].dropna()
        means = d["Mean Latency (ms)"].dropna()
        if len(f) == 0:
            if not _is_quality(arms):
                results.append(check("network floor recorded", False,
                                     "column empty"))
        elif len(means):
            frac = f.max() / means.min()
            results.append(check(
                "floor <= 30% of smallest mean latency", frac <= 0.30,
                f"floor {f.max():.1f}ms vs smallest mean {means.min():.1f}ms "
                f"({frac:.0%}) — latency unusable above 30%"))

    # 7. Result-set size. Recall is computed over ground truth truncated to k, so a
    #    short result set silently depresses it.
    # Sustained-load arms report COMPLETIONS here, which necessarily rise with
    # concurrency, so a constant count would actually be the bug.
    if ({"Limit", "Num Test Queries"} <= set(d.columns)
            and not (arms & SUSTAINED_ARMS)):
        results.append(check("query count constant across cells",
                             d["Num Test Queries"].nunique() == 1,
                             f"{sorted(d['Num Test Queries'].unique())}"))

    # 8. Recall should rise with numCandidates within a (test, limit) group.
    if ({"numCandidates", "Limit", "Filter Type"} <= set(d.columns)
            and len(r) and not _is_quality(arms)):
        bad = []
        # Group by dims too when present: the dimensionality arm carries four
        # vector widths in one file, so grouping without it compares 2048d at a
        # low numCandidates against 256d at a high one and reads as a drop.
        keys = ["Filter Type", "Limit"] + (
            ["dims"] if "dims" in d and d["dims"].notna().any() else [])
        for _, g in d.groupby(keys):
            s = g.sort_values("numCandidates")["Recall"].dropna().tolist()
            if len(s) > 2 and s[-1] < s[0] - 1.0:
                bad.append(f"{s[0]:.1f}->{s[-1]:.1f}")
        results.append(check("recall non-decreasing in numCandidates", not bad,
                             "; ".join(bad)))

    return all(results)


def verify_upstream_preservation():
    """Assert we still match upstream where we promised to, rather than trusting it.

    legacy/ holds the gen-1 scripts unmodified, so these compare against the real thing.
    """
    import ast
    import re
    print("\nupstream preservation")
    results = []
    try:
        h = open("legacy/run_amazon_ecommerce_voyage_15m.py").read()
        hq = ast.literal_eval(re.search(r"searches = (\[.*?\])", h, re.S).group(1))
        results.append(check("50 queries byte-identical to upstream",
                             hq == config.SEARCHES, f"{len(hq)} queries"))
    except FileNotFoundError:
        results.append(check("legacy/ reference present", False,
                             "run from the repo root"))
    published = ["Test Case", "Dimensions", "Limit", "numCandidates",
                 "Concurrent Requests", "Num Test Queries", "Filter Type", "Recall",
                 "Mean Latency (ms)", "p99 Latency", "QPS"]
    results.append(check("published CSV header preserved in order",
                         config.CSV_COLUMNS[:11] == published))
    probe = "15.3M.2048.k10.candidates1000.no_filter.concurrency1.test_queries50"
    results.append(check("test-case key parses upstream's .k<int>. token",
                         probe.split(".k")[1].split(".")[0] == "10"))
    return all(results)


def verify_live_indexes(clusters=None):
    """Assert the deployed index definitions are what we decided, on the cluster.

    Added 2026-09-16 after auditing live definitions found four defects that config.py
    could not have shown: three indexes still dotProduct (splitting the Factor 1 ladder
    across two distance functions), no v3 index declaring `category`/`price` (so Factor
    3's continuity-with-published cell could not execute), both v4 indexes omitting
    `_id` from storedSource, and int1 on cosine when packed-bit requires euclidean.

    Also runs the P3 probe: an index whose storedSource omits _id returns the literal
    "None" for every hit, collapsing the result set to one element and surfacing as
    recall ~0-2% that reads like a bad arm rather than a broken measurement.
    """
    import os
    import pymongo
    from bench import rebuild_indexes as rb

    print("\nlive index definitions")
    results = []
    for cluster in (clusters or ["BINSCALAR", "INT8", "UNQUANT"]):
        c = pymongo.MongoClient(os.environ[f"AVS_URI_{cluster}"],
                                serverSelectionTimeoutMS=20000)
        db = c[config.DB_NAME]
        for coll, name, quant, method, sim in rb.PLAN[cluster]:
            live = rb.current(db, coll, name)
            if live is None:
                results.append(check(f"{cluster}/{name} exists", False))
                continue
            want = rb.definition(quant, method, sim)
            stale = rb.diff(live, want)
            results.append(check(f"{cluster}/{name} definition matches decision",
                                 stale is None, stale or ""))
            # An in-place rebuild keeps queryable=True while the OLD definition still
            # serves, so READY is the only safe gate before a timed cell.
            results.append(check(f"{cluster}/{name} status READY",
                                 live.get("status") == "READY",
                                 str(live.get("status"))))
            if live.get("status") != "READY" or stale is not None:
                continue
            # P3 probe — 10 docs, all _id present and distinct.
            embeddings = core_embeddings()
            enc = config.QUERY_ENCODING.get(
                next((q for q, i in config.VECTOR_INDEXES.items() if i == name), "float"),
                "float")
            from bench import core
            pipeline = [core.vector_search_stage(name, embeddings[0], 10, 1000,
                                                 encoding=enc)]
            docs = list(db[coll].aggregate(pipeline))
            ids = [d.get(config.RECALL_FIELD) for d in docs]
            results.append(check(f"{cluster}/{name} probe returns k=10",
                                 len(docs) == 10, f"n={len(docs)}"))
            results.append(check(f"{cluster}/{name} probe _id non-null and distinct",
                                 len(docs) > 0 and all(i is not None for i in ids)
                                 and len(set(map(str, ids))) == len(ids),
                                 f"{len(set(map(str, ids)))} distinct of {len(ids)}"))
    return all(results)


def core_embeddings():
    from bench import core
    return core.query_embeddings()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*",
                    help="result CSVs; omit to run only the preservation checks")
    ap.add_argument("--live", action="store_true",
                    help="also check the deployed index definitions on the clusters")
    ap.add_argument("--cluster", action="append",
                    help="limit --live to these clusters (repeatable)")
    args = ap.parse_args()
    ok = verify_upstream_preservation()
    if args.live:
        ok = verify_live_indexes(args.cluster) and ok
    files = [f for p in args.paths for f in glob.glob(p)]
    if args.paths and not files:
        sys.exit("no files matched")
    ok = all([ok] + [verify(f) for f in files])
    print(f"\n{'ALL CHECKS PASSED' if ok else 'FAILURES PRESENT — see above'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
