"""
Prove every query in a step took the optimized idLookup path, not a mix of two paths.

serverStatus().metrics.search.idLookup carries sbe.{found,notFound,notHandled} and
aggregation.{found,notFound,notHandled}. Measured 2026-09-30: with the server flag on,
storedSource-off queries move only sbe.found / enrichBatchesStarted. Any growth in
sbe.notHandled or aggregation.found means some queries fell back to the legacy path,
so the cell timed two execution paths at once.

  python -m bench.idlookup_check snap  /tmp/idl_<step>.json      # before a step
  python -m bench.idlookup_check check /tmp/idl_<step>.json      # after: exit 1 on fallback

Reads AVS_BENCH_URI. Each mongod keeps its own counters, so this connects to every
replica-set member it can see and sums them. Through mongos (sharded) the counters
aren't reachable; `snap` records that, and `check` passes with a warning rather than
claiming a result it can't see.
"""
import json
import sys

import pymongo

import config


def _counters(client):
    m = client.admin.command("serverStatus").get("metrics", {}).get("search", {}).get("idLookup")
    if not m:
        return None
    pick = lambda d: {k: int(v) for k, v in d.items() if isinstance(v, (int, float))} if isinstance(d, dict) else {}
    return {"sbe": pick(m.get("sbe")), "aggregation": pick(m.get("aggregation")),
            "enrichBatchesStarted": int(m.get("enrichBatchesStarted", 0))}


def _member_client(host, parsed):
    """Direct connection to one replica-set member, reusing the URI's credentials."""
    h, port = host.rsplit(":", 1)
    return pymongo.MongoClient(host=h, port=int(port), directConnection=True, tls=True,
                               username=parsed.get("username"), password=parsed.get("password"),
                               authSource=parsed["options"].get("authSource", "admin"),
                               serverSelectionTimeoutMS=15000)


def snapshot():
    from pymongo import uri_parser
    client = pymongo.MongoClient(config.MONGODB_URI, serverSelectionTimeoutMS=30000)
    hello = client.admin.command("hello")
    if hello.get("msg") == "isdbgrid":
        return {"mode": "mongos", "members": {}}
    parsed = uri_parser.parse_uri(config.MONGODB_URI)
    members = {}
    for host in hello.get("hosts", []) + hello.get("passives", []):
        try:
            members[host] = _counters(_member_client(host, parsed))
        except Exception as e:
            members[host] = {"error": str(e)[:160]}
    return {"mode": "replset", "members": members}


def _sum(snap, group, key):
    return sum((m or {}).get(group, {}).get(key, 0) for m in snap["members"].values()
               if isinstance(m, dict) and "error" not in m)


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("snap", "check"):
        raise SystemExit(__doc__)
    cmd, path = sys.argv[1:]
    if cmd == "snap":
        json.dump(snapshot(), open(path, "w"))
        return
    before, after = json.load(open(path)), snapshot()
    if before["mode"] == "mongos" or after["mode"] == "mongos":
        print("[idlookup] WARN: mongos connection; per-shard counters not reachable, not asserted")
        return
    errs = [h for h, m in after["members"].items() if isinstance(m, dict) and "error" in m]
    if errs:
        print(f"[idlookup] WARN: couldn't read {len(errs)} member(s): {errs}")
    d = lambda g, k: _sum(after, g, k) - _sum(before, g, k)
    found, not_handled, agg_found = d("sbe", "found"), d("sbe", "notHandled"), d("aggregation", "found")
    print(f"[idlookup] delta sbe.found={found} sbe.notHandled={not_handled} aggregation.found={agg_found}")
    if not_handled or agg_found:
        print("[idlookup] FAIL: some queries took the legacy lookup path; this step mixed two execution paths")
        sys.exit(1)
    if found == 0:
        print("[idlookup] note: no optimized lookups (expected only for storedSource-on steps)")


if __name__ == "__main__":
    main()
