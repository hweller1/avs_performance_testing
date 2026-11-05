"""
Record which mongot build a cluster is actually serving, and which flags it evaluates.

Why this exists: the mongot version is not exposed by any driver command, Atlas's
mms conf files don't pin it, and run 2 recorded it as a static env label
(AVS_MONGOT_VERSION). The only authoritative source is the feature-flag evaluation
block inside a `$vectorSearch` explain, which carries `mongotVersion` plus one entry
per flag mongot evaluated on that query (featureFlag / evaluationResult / decisiveField).

Writes results/build_probe_<label>.json. core.provenance() reads it when
AVS_BUILD_PROBE points at it, so every CSV row carries the probed version.

  AVS_BENCH_URI=... python -m bench.probe_build --label binscalar --index scalar-quantized
  AVS_BENCH_URI=... python -m bench.probe_build --label int8 --index int8-unquantized \
      --encoding int8 --expect-mongot 1.79.0

Exit status is non-zero if the probe can't find a mongot version, if --expect-mongot
doesn't match, or if a --require-flag didn't evaluate true. Run it on every cluster
before timing anything, and again right before launch. Then check they all agree:

  python -m bench.probe_build --compare binscalar,int8,unquant,exact,sharded
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pymongo

import config
from bench import core

NATIVE_SCALAR_FLAG = "mongot.featureFlag.enableNativeScalarVectorScoring"
IDLOOKUP_PARAM = "featureFlagSearchOptimizedIdLookup"


def _walk(node, out_versions, out_flags):
    """Collect every mongotVersion value and every flag-evaluation dict, wherever they sit."""
    if isinstance(node, dict):
        if "mongotVersion" in node:
            out_versions.add(str(node["mongotVersion"]))
        if "featureFlag" in node:
            out_flags.append({k: node.get(k) for k in
                              ("featureFlag", "evaluationResult", "decisiveField") if k in node})
        for v in node.values():
            _walk(v, out_versions, out_flags)
    elif isinstance(node, list):
        for v in node:
            _walk(v, out_versions, out_flags)


def _index_fields(coll, index_name):
    for i in coll.list_search_indexes():
        if i.get("name") == index_name:
            d = i.get("latestDefinition") or {}
            vec = next((f for f in d.get("fields", []) if f.get("type") in ("vector", "autoEmbed")), None)
            return i.get("status"), vec
    return None, None


def _idlookup_state(client):
    if client.admin.command("hello").get("msg") == "isdbgrid":
        # the flag lives on the shard mongods; mongos can't report it. Verify those via the admin UI args.
        return {"mongos": True}
    try:
        r = client.admin.command({"getParameter": 1, IDLOOKUP_PARAM: 1})
        v = r.get(IDLOOKUP_PARAM)
        if isinstance(v, dict):
            return {"value": v.get("value"), "currentlyEnabled": v.get("currentlyEnabled")}
        return {"value": v}
    except Exception as e:  # recorded, not fatal: some roles can't read parameters
        return {"error": str(e)[:200]}


def _ver(v):
    """'1.78.0' -> (1, 78, 0); anything after the numeric triple (pinned-build suffixes) is ignored."""
    import re
    m = re.match(r"v?(\d+)\.(\d+)\.(\d+)", v or "")
    return tuple(int(x) for x in m.groups()) if m else None


def probe(uri, label, index, coll_name, encoding, expect_mongot=None, require_flags=(),
          require_idlookup=False, min_mongot=None, exact=False):
    client = pymongo.MongoClient(uri, serverSelectionTimeoutMS=30000)
    db = client[config.DB_NAME]
    coll = db[coll_name]

    status, vec = _index_fields(coll, index)
    if vec is None:
        raise SystemExit(f"index {index!r} not found on {coll_name} (or has no vector field)")
    dims = int(vec["numDimensions"])

    rng = np.random.default_rng(7)
    q = rng.standard_normal(dims).astype(np.float32)
    q /= np.linalg.norm(q)
    stage = {"index": index, "path": vec["path"],
             "queryVector": core.encode_query(q.tolist(), encoding),
             "limit": 10}
    # Flags are reported only when the query path evaluates them, so the exact-search bulk-scoring flag
    # shows up only in an exact:true explain.
    if exact:
        stage["exact"] = True
    else:
        stage["numCandidates"] = 100
    ex = db.command("explain", {"aggregate": coll_name, "pipeline": [{"$vectorSearch": stage}],
                                "cursor": {}}, verbosity="executionStats")

    versions, flags = set(), []
    _walk(ex, versions, flags)
    dedup = {f["featureFlag"]: f for f in flags if f.get("featureFlag")}

    rec = {
        "label": label,
        "probed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cluster_host": core._client_host(client),
        "server_version": client.server_info().get("version"),
        "mongot_versions": sorted(versions),
        "mongot_version": next(iter(versions)) if len(versions) == 1 else None,
        "index": index, "index_status": status,
        "similarity": vec.get("similarity"), "quantization": vec.get("quantization"),
        "indexing_method": vec.get("indexingMethod"),
        "feature_flags": sorted(dedup.values(), key=lambda f: f["featureFlag"]),
        "idlookup": _idlookup_state(client),
    }

    problems = []
    if rec["mongot_version"] is None:
        problems.append(f"mongotVersion not uniquely determined: {rec['mongot_versions'] or 'absent'}")
    if expect_mongot and rec["mongot_version"] != expect_mongot:
        problems.append(f"mongot {rec['mongot_version']} != expected {expect_mongot}")
    if min_mongot:
        have = _ver(rec["mongot_version"])
        if have is None or have < _ver(min_mongot):
            problems.append(f"mongot {rec['mongot_version']} is below the {min_mongot} floor")
    rec["probe_mode"] = "exact" if exact else "ann"
    for flag in require_flags:
        ev = dedup.get(flag, {}).get("evaluationResult")
        if ev is not True:
            problems.append(f"{flag} evaluated {ev!r}, not true")
    if require_idlookup and not rec["idlookup"].get("mongos") and rec["idlookup"].get("value") is not True:
        problems.append(f"{IDLOOKUP_PARAM} is {rec['idlookup']}, not enabled")
    if status != "READY":
        problems.append(f"index status {status!r}, not READY")
    rec["problems"] = problems
    return rec


def compare(out_dir, labels=None):
    """All probed clusters must agree on server build, mongot build and idLookup state.
    A stray flag on two of three clusters already invalidated a run-2 comparison."""
    recs = {}
    for f in sorted(Path(out_dir).glob("build_probe_*.json")):
        r = json.loads(f.read_text())
        if labels is None or r["label"] in labels:
            recs[r["label"]] = r
    if labels:
        missing = set(labels) - set(recs)
        if missing:
            print(f"[compare] FAIL: no probe for {sorted(missing)}")
            return 1
    keys = {"server_version": lambda r: r.get("server_version"),
            "mongot_version": lambda r: r.get("mongot_version"),
            "idlookup": lambda r: (r.get("idlookup") or {}).get("value")}
    skip_idl = {lbl for lbl, r in recs.items() if (r.get("idlookup") or {}).get("mongos")}
    rc = 0
    for k, get in keys.items():
        vals = {lbl: get(r) for lbl, r in recs.items() if not (k == "idlookup" and lbl in skip_idl)}
        same = len(set(map(str, vals.values()))) == 1
        print(f"[compare] {'PASS' if same else 'FAIL'} {k}: {vals}")
        rc |= 0 if same else 1
    for lbl, r in recs.items():
        if r.get("problems"):
            print(f"[compare] FAIL {lbl}: {r['problems']}")
            rc = 1
    return rc


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--compare":
        labels = sys.argv[2].split(",") if len(sys.argv) > 2 else None
        sys.exit(compare(config.RESULTS, labels))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True, help="cluster label, e.g. binscalar / int8 / unquant / exact")
    ap.add_argument("--index", required=True)
    ap.add_argument("--collection", default=config.COLL_NAME)
    ap.add_argument("--encoding", default="float", choices=["float", "int8", "packed_bit"])
    ap.add_argument("--expect-mongot", default=None)
    ap.add_argument("--require-flag", action="append", default=None,
                    help=f"flag that must evaluate true (default: {NATIVE_SCALAR_FLAG} for scalar indexes)")
    ap.add_argument("--require-idlookup", action="store_true",
                    help=f"fail unless {IDLOOKUP_PARAM} reads true (run 3 default: on, as in run 2)")
    ap.add_argument("--min-mongot", default=os.environ.get("AVS_MIN_MONGOT"),
                    help="version floor, e.g. 1.78.0 (first release with bulk scalar scoring, the change)")
    ap.add_argument("--exact", action="store_true",
                    help="probe with exact:true, so the exact-search path's flags are evaluated and reported")
    ap.add_argument("--out-dir", default=config.RESULTS)
    a = ap.parse_args()

    if not config.MONGODB_URI:
        raise SystemExit("AVS_BENCH_URI is not set")
    req = a.require_flag
    if req is None:
        req = [NATIVE_SCALAR_FLAG] if "scalar" in a.index else []

    rec = probe(config.MONGODB_URI, a.label, a.index, a.collection, a.encoding, a.expect_mongot, req,
                a.require_idlookup, a.min_mongot, a.exact)
    out = Path(a.out_dir) / f"build_probe_{a.label}.json"
    out.write_text(json.dumps(rec, indent=2, default=str) + "\n")

    print(f"{a.label}: server {rec['server_version']}  mongot {rec['mongot_version']}  "
          f"index {a.index} [{rec['index_status']}]  idLookup {rec['idlookup']}")
    for f in rec["feature_flags"]:
        print(f"    {f.get('featureFlag')}: {f.get('evaluationResult')} ({f.get('decisiveField')})")
    print(f"  -> {out}")
    if rec["problems"]:
        for p in rec["problems"]:
            print(f"  [FAIL] {p}")
        sys.exit(1)
    print("  [PASS]")


if __name__ == "__main__":
    main()
