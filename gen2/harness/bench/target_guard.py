"""
Refuse to run a destructive operation against the wrong cluster.

Why this exists: on 2026-09-18 a sharded-cluster load derived its URI with
`re.sub(r'@[^/]+/', '@<new-host>/', uri)`. The source URI had no '/' after the
host, so the substitution matched nothing and returned the URI UNCHANGED — still
pointing at the cluster that held the shared source corpus. The script then called
`collection.drop()`. Only an unrelated failure of that drop prevented destroying
15.3M documents and the index built on them.

The lesson is not "write a better regex". It is that a destructive call must state
which host it believes it is talking to and be refused when that is wrong.
"""
import pymongo


def connected_host(client):
    """Host the driver is actually talking to, sharded-safe.

    `client.address` raises InvalidOperation when load-balancing across mongoses,
    so a sharded target must fall back to `client.nodes`.
    """
    try:
        addr = client.address
        if addr:
            return addr[0]
    except Exception:
        pass
    try:
        nodes = sorted(client.nodes)
        if nodes:
            return nodes[0][0]
    except Exception:
        pass
    return "unknown"


def assert_target(client, must_contain, action="destructive operation"):
    """Raise unless the live connection is to a host containing `must_contain`.

    Checks the host the driver actually connected to, not the URI it was handed —
    a wrong URI is exactly the failure being guarded against.
    """
    host = connected_host(client)
    if must_contain not in host:
        raise SystemExit(
            f"REFUSING {action}: connected to {host!r}, which does not contain "
            f"{must_contain!r}. The URI does not point where this script assumes.")
    return host


def assert_mongos(client):
    """Raise unless this is a sharded cluster's router."""
    hello = client.admin.command("hello")
    if hello.get("msg") != "isdbgrid":
        raise SystemExit(
            f"REFUSING: expected a mongos (hello.msg == 'isdbgrid') but got "
            f"{hello.get('msg')!r} — this is not a sharded cluster endpoint, so "
            f"sharding commands would silently not apply.")
    return True


def sharded_uri(source_uri, target_host):
    """Swap the host in a mongodb+srv URI, verifying the swap actually happened."""
    import re
    m = re.match(r'^(mongodb(?:\+srv)?://[^@]+@)([^/?]+)(.*)$', source_uri)
    if not m:
        raise SystemExit("could not parse source URI to swap its host")
    out = f"{m.group(1)}{target_host}{m.group(3)}"
    if target_host not in out or m.group(2) == target_host:
        raise SystemExit(f"host swap did not take effect (still {m.group(2)})")
    return out
