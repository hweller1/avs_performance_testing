"""
Diagnose the client-to-cluster network floor rather than just re-measuring it.

Why this exists: the 2026-09-15 runs recorded net_floor_ms of 56.7-70.0 ms while a
separate ad-hoc measurement the same day, after Cloudflare WARP was disabled, showed
~20 ms. A 3x unexplained gap is not something to paper over with a re-run — with an
~87 ms mean latency, a floor that varies 13 ms across arms is comparable to the entire
inter-arm difference, so the arm *ranking* is in question, not just the absolutes.

Three MongoDB measurement methods plus a raw TCP baseline, so a discrepancy points at
a cause instead of just existing:

  default-rp   MongoClient with no readPreference   (what measure_floor used to do)
  nearest      readPreference=nearest               (what get_collection does)
  shared       reuse the exact client the queries use
  tcp          raw socket connect to the seed host  (no MongoDB in the path at all)

If default-rp and nearest disagree, the floor was being measured against a different
node than the queries hit. If tcp is much lower than all three, the cost is in the
driver/server path, not the network.

  AVS_BENCH_URI="$AVS_URI_BINSCALAR" python -m bench.floor_triage --label binscalar
"""
import argparse
import re
import socket
import statistics
import time

import pymongo

import config

REPS = 25


def _ping_series(client, reps=REPS):
    db = client[config.DB_NAME]
    db.command("ping")                      # discard: connection setup + auth
    out = []
    for _ in range(reps):
        t0 = time.time()
        db.command("ping")
        out.append((time.time() - t0) * 1000)
    return out


def _tcp_series(address, reps=REPS):
    """Raw TCP connect time to the node the driver actually selected.

    Takes the connected client's .address rather than parsing the URI: for a
    mongodb+srv:// URI the host after @ is the SRV record name, which does not
    listen on 27017 at all, so parsing it yielded zero samples and silently
    removed the only measurement with no MongoDB in the path.
    """
    if not address:
        return []
    host, port = address
    out = []
    for _ in range(reps):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(5)
        t0 = time.time()
        try:
            s.connect((host, port))
            out.append((time.time() - t0) * 1000)
        except Exception:
            pass
        finally:
            s.close()
    return out


def summarize(label, samples):
    if not samples:
        return f"  {label:12s} (no samples)"
    return (f"  {label:12s} p50 {statistics.median(samples):6.1f}  "
            f"min {min(samples):6.1f}  max {max(samples):6.1f}  "
            f"n={len(samples)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="cluster")
    args = ap.parse_args()

    uri = config.MONGODB_URI
    print(f"[triage] {args.label}")

    from bench import core
    methods, clients = {}, []
    try:
        c_default = pymongo.MongoClient(uri)
        clients.append(c_default)
        methods["default-rp"] = _ping_series(c_default)

        c_near = pymongo.MongoClient(uri, readPreference="nearest")
        clients.append(c_near)
        methods["nearest"] = _ping_series(c_near)

        coll = core.get_collection()
        methods["shared"] = _ping_series(coll.database.client)

        # The node the queries actually hit, not whatever the URI spells.
        address = coll.database.client.address
        print(f"[triage] selected node {address[0]}:{address[1]}")
        methods["tcp"] = _tcp_series(address)
    finally:
        for c in clients:
            c.close()

    for name, samples in methods.items():
        print(summarize(name, samples))

    mongo_medians = [statistics.median(v) for k, v in methods.items()
                     if v and k != "tcp"]
    if mongo_medians:
        spread = max(mongo_medians) - min(mongo_medians)
        print(f"  -> mongo methods agree within {spread:.1f} ms "
              f"({'PASS' if spread <= 5 else 'FAIL: measured against different nodes?'})")
        best = min(mongo_medians)
        print(f"  -> floor p50 {best:.1f} ms "
              f"({'PASS' if best <= 25 else 'FAIL: >25ms, absolute latency unpublishable'})")
    if methods["tcp"] and mongo_medians:
        tcp, mongo = statistics.median(methods["tcp"]), min(mongo_medians)
        if tcp >= mongo:
            # A TCP rep pays a fresh 3-way handshake; a mongo ping rides a pooled
            # connection. tcp >= mongo therefore means there is NO measurable
            # driver/server overhead — the floor is pure network RTT.
            print(f"  -> tcp {tcp:.1f} ms >= mongo {mongo:.1f} ms — no driver/server "
                  f"overhead; the floor is pure network RTT (tcp pays a fresh "
                  f"handshake per rep, mongo reuses a pooled connection)")
        else:
            print(f"  -> tcp {tcp:.1f} ms < mongo {mongo:.1f} ms — the "
                  f"{mongo - tcp:.1f} ms difference is driver/server path, "
                  f"not network")


if __name__ == "__main__":
    main()
