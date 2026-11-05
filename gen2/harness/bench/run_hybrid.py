"""
Hybrid retrieval — the COST half: latency and throughput.

Four modes on the Amazon corpus: lexical-only, vector-only, $rankFusion,
$scoreFusion. Measured the same way as the rest of the suite — sustained load at
the tuned numCandidates, client-side wall clock from an in-region host.

Recall is deliberately NOT reported here. The ENN ground truth is the *vector*
answer, so vector-only scores ~100% by construction and any fusion that admits
lexical results scores worse; earlier hybrid numbers of 60-70% measured dilution,
not quality. Retrieval quality needs human relevance labels and is measured
separately on BEIR (bench/run_relevance.py).

storedSource is off in the fusion legs because $rankFusion/$scoreFusion reject
returnStoredSource inside a $vectorSearch subpipeline ("input pipelines must not
contain $vectorSearch because it modifies or transforms the input documents").
To keep the four modes comparable, the standalone legs run it off too.

  AVS_BENCH_URI="$AVS_URI_BINSCALAR" python -m bench.run_hybrid --sku s80-inregion
"""
import argparse
import itertools
import threading
import time

import numpy as np

import config
from bench import core

MODES = ["lexical", "vector", "rankfusion", "scorefusion"]
CELLS = [(10, 50), (100, 200)]          # the published tuned ratios
CONCURRENCY = [1, 10, 100]


def lexical_stage(text, n):
    return [{"$search": {"index": config.TEXT_INDEX,
                         "text": {"query": text, "path": config.TITLE_FIELD}}},
            {"$limit": n}]


def vector_stage(index, emb, k, nc):
    return [core.vector_search_stage(index, emb, k, nc, stored=False)]


def build(mode, index, text, emb, k, nc):
    if mode == "lexical":
        return lexical_stage(text, k) + [{"$project": {config.VECTOR_FIELD: 0}}]
    if mode == "vector":
        return vector_stage(index, emb, k, nc) + [{"$project": {config.VECTOR_FIELD: 0}}]
    pipes = {"vectorPipeline": vector_stage(index, emb, k, nc),
             "textPipeline": lexical_stage(text, nc)}
    if mode == "scorefusion":
        spec = {"input": {"pipelines": pipes, "normalization": "sigmoid"},
                "combination": {"method": "avg"}}
        stage = {"$scoreFusion": spec}
    else:
        stage = {"$rankFusion": {"input": {"pipelines": pipes}}}
    return [stage, {"$limit": k}, {"$project": {config.VECTOR_FIELD: 0}}]


def sustained(coll, mode, index, texts, embs, k, nc, concurrency, seconds):
    stop = threading.Event()
    lock = threading.Lock()
    lats, done, failed = [], [0], [0]

    def worker(off):
        local = []
        for i in itertools.count(off):
            if stop.is_set():
                break
            j = i % len(embs)
            p = build(mode, index, texts[j], embs[j], k, nc)
            t0 = time.time()
            try:
                core.run_titles_query(coll, p, k)
            except Exception as e:
                # no silent continue: failures bias the latency set
                with lock:
                    failed[0] += 1
                print(f"[hybrid] worker query failed: {type(e).__name__}: "
                      f"{str(e)[:120]}", flush=True)
                continue
            local.append(time.time() - t0)
        with lock:
            lats.extend(local); done[0] += len(local)

    ts = [threading.Thread(target=worker, args=(n,), daemon=True)
          for n in range(concurrency)]
    t0 = time.time()
    for t in ts:
        t.start()
    time.sleep(seconds)
    stop.set()
    for t in ts:
        t.join(timeout=30)
    return done[0] / (time.time() - t0), lats, failed[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sku", default="s80-inregion")
    ap.add_argument("--seconds", type=int, default=30)
    ap.add_argument("--quant", default="scalar")
    args = ap.parse_args()

    index = config.VECTOR_INDEXES[args.quant]
    coll = core.get_collection()
    # Real query set only (decision 2026-10-02): phrases and their embeddings come
    # from the same meta file, so text and vector legs stay paired by construction.
    embs, rows_meta = core.load_query_set(stratum="real_queries")
    texts = [r["text"] for r in rows_meta]
    floor = core.measure_floor()
    prov = core.provenance(index, arm="B_hybrid", sku=args.sku, net_floor_ms=floor,
                           coll=coll, quant_key=args.quant, enn_source_index=index)

    # storedSource off across all four modes so they are comparable; the fusion
    # stages reject it in their subpipelines regardless.
    prev = config.RETURN_STORED_SOURCE
    config.RETURN_STORED_SOURCE = False
    rows = []
    try:
        for mode in MODES:
            for k, nc in CELLS:
                core.warmup_until_stable(coll, index, embs, k=k, candidates=nc)
                for conc in CONCURRENCY:
                    qps, lats, n_failed = sustained(coll, mode, index, texts,
                                                    embs, k, nc, conc, args.seconds)
                    if not lats:
                        print(f"[hybrid] {mode} k={k} nc={nc} conc={conc}: NO "
                              f"successful queries — check the stage is supported",
                              flush=True)
                        continue
                    mean = float(np.mean(lats)) * 1000
                    print(f"[hybrid] {mode:<12} k={k:<4} nc={nc:<4} conc={conc:<4} "
                          f"-> {qps:7.1f} QPS  mean {mean:6.1f} ms  n={len(lats):,}",
                          flush=True)
                    rows.append({
                        "Test Case": (f"15.3M.{config.DIMS}.k{k}.candidates{nc}."
                                      f"hybrid_{mode}.concurrency{conc}."
                                      f"test_queries{len(embs)}"),
                        "Dimensions": config.DIMS, "Limit": k, "numCandidates": nc,
                        "Concurrent Requests": conc, "Num Test Queries": len(lats),
                        "Filter Type": "Unfiltered", "Recall": None,
                        "Mean Latency (ms)": mean,
                        "p95 Latency": float(np.percentile(lats, 95)) * 1000,
                        "p99 Latency": float(np.percentile(lats, 99)) * 1000,
                        "QPS": qps, "mechanism": mode,
                        "n_failed_queries": n_failed,
                        **prov,
                    })
    finally:
        config.RETURN_STORED_SOURCE = prev
    core.write_results(rows, f"hybrid_{args.sku}_{prov['run_date']}.csv")


if __name__ == "__main__":
    main()
