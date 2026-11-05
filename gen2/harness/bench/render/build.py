"""points.csv -> Vega-Lite specs (one per toggle state) -> single offline HTML + PNGs.

Same spec feeds both outputs, so the page and the static image cannot drift. Toggles pick a
pre-resolved state; series visibility filters rows in the browser. Nothing here selects runs or
recomputes series identity -- that is export.py's job.
"""
import csv
import json
from pathlib import Path

import vl_convert as vlc

import config

OUT = Path(config.ROOT) / "dashboard_out"
VL = "6.4"
SCHEMA = "https://vega.github.io/schema/vega-lite/v6.json"

CAT = {1: "#2a78d6", 2: "#eb6834", 3: "#1baf7a", 4: "#eda100", 5: "#e87ba4"}
DIMS = {"256d": "#86b6ef", "512d": "#3987e5", "1024d": "#1c5cab", "2048d": "#0d366b"}
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e8e7e3", "#fcfcfb"
GLYPH = {"square": "■", "triangle-up": "▲", "circle": "●", "triangle-down": "▼", "diamond": "◆"}

METRIC_TITLE = {
    "recall_ann": "Recall (%)", "p99_ms": "p99 latency, client-side (ms)",
    "p95_ms": "p95 latency, client-side (ms)", "mean_ms": "Mean latency, client-side (ms)",
    "qps_peak": "Peak QPS (sustained)", "ndcg10": "NDCG@10", "map": "MAP", "mrr": "MRR",
}
METRIC_BTN = {"recall_ann": "Recall", "p99_ms": "p99", "p95_ms": "p95", "mean_ms": "Mean",
              "qps_peak": "QPS", "ndcg10": "NDCG@10", "map": "MAP", "mrr": "MRR"}
NC_TICKS = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
LAT_TICKS = [2, 3, 5, 10, 20, 50, 100, 200]

CONFIG = {
    "background": SURFACE, "view": {"stroke": None},
    "font": "Inter, -apple-system, Helvetica, Arial, sans-serif",
    "axis": {"gridColor": GRID, "domainColor": GRID, "tickColor": GRID, "labelColor": INK2,
             "titleColor": INK2, "labelFontSize": 11, "titleFontSize": 12, "titleFontWeight": 500,
             "titlePadding": 10},
    "legend": {"labelColor": INK2, "titleColor": INK2, "labelFontSize": 11, "symbolSize": 90,
               "orient": "bottom", "columns": 4},
    "header": {"labelColor": INK, "labelFontSize": 13, "labelFontWeight": 600, "title": None},
    "title": {"color": INK, "fontSize": 15, "fontWeight": 600, "subtitleColor": INK2,
              "subtitleFontSize": 11, "anchor": "start", "offset": 10},
}


def load():
    with open(OUT / "points.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("x_value", "value"):
            try:
                r[k] = float(r[k])
            except ValueError:
                pass
        if isinstance(r["label"], str) and r["label"].replace(".", "").isdigit():
            r["label"] = float(r["label"])
    return rows


def slim(r):
    keep = ("facet", "series_id", "series_label", "x_value", "label", "value", "n_samples", "regime",
            "note", "source_file", "run_date", "server_version", "mongot_version", "x_name",
            "marker", "dash")
    return {k: r[k] for k in keep}


def tip(extra=()):
    return ([{"field": "series_label", "title": "Series"}] + list(extra) +
            [{"field": "value", "title": "Value", "format": ",.3~f"},
             {"field": "n_samples", "title": "Samples"},
             {"field": "server_version", "title": "Server"},
             {"field": "source_file", "title": "Source"}])


def identity(rows, ordinal=False):
    """(labels, colors, shapes, dashes, glyphs) from the exporter's own color_key/marker/dash."""
    seen = {}
    for r in rows:
        seen.setdefault(r["series_label"], r)
    labels = list(seen)
    if ordinal:
        labels = sorted(labels, key=lambda s: int(s[:-1]))
        colors = [DIMS[l] for l in labels]
    else:
        colors = [CAT[int(seen[l]["color_key"])] for l in labels]
    return (labels, colors, [seen[l]["marker"] for l in labels],
            [[6, 4] if seen[l]["dash"] == "dashed" else [1, 0] for l in labels],
            [GLYPH.get(seen[l]["marker"], "●") for l in labels])


def y_enc(metric):
    if metric == "recall_ann":
        return {"scale": {"domain": [50, 100], "zero": False},
                "axis": {"title": METRIC_TITLE[metric], "format": ".0f"}}
    if metric in ("p99_ms", "p95_ms", "mean_ms"):
        return {"scale": {"type": "log", "domain": [2, 200]},
                "axis": {"title": METRIC_TITLE[metric], "values": LAT_TICKS, "format": "~g"}}
    if metric in ("ndcg10", "map", "mrr"):
        return {"scale": {"domain": [0, 1]}, "axis": {"title": METRIC_TITLE[metric], "format": ".1f"}}
    return {"scale": {"zero": True}, "axis": {"title": METRIC_TITLE[metric], "format": ",.0f"}}


def series_enc(labels, colors, shapes, dashes, legend=True):
    lg = {"title": None} if legend else None
    mk = lambda rng: {"field": "series_label", "type": "nominal",
                      "scale": {"domain": labels, "range": rng}, "legend": lg}
    return {"color": mk(colors), "shape": mk(shapes), "strokeDash": mk(dashes)}


HOVER = {"name": "hov", "select": {"type": "point", "on": "pointerover", "fields": ["series_label"],
                                    "clear": "pointerout"}}
DIM = {"condition": {"param": "hov", "empty": True, "value": 1}, "value": 0.22}


def line_layers(enc, labels=False):
    """line + marker (+ sparse nc labels). Hovering a series dims the others."""
    pt_enc = {k: v for k, v in enc.items() if k != "strokeDash"}
    layers = [
        {"params": [HOVER], "mark": {"type": "line", "strokeWidth": 2},
         "encoding": {**enc, "order": {"field": "x_value", "type": "quantitative"}, "opacity": DIM}},
        {"mark": {"type": "point", "filled": True, "size": 80, "stroke": SURFACE, "strokeWidth": 2},
         "encoding": {**pt_enc, "strokeDash": {"value": [1, 0]}, "opacity": DIM}},
    ]
    if labels:
        layers.append({"transform": [{"filter": "indexof([20,100,400,2000,10000,200,1000,4000], datum.label) >= 0"}],
                       "mark": {"type": "text", "dy": -10, "fontSize": 9.5, "color": MUTED},
                       "encoding": {"text": {"field": "label", "type": "nominal"}, "color": {"value": MUTED}}})
    return layers


def faceted(rows, title, subtitle, x, y, enc, tips, order, header_expr, labels=False,
            width=400, height=330, columns=None):
    facet = {"field": "facet", "type": "nominal", "sort": order,
             "header": {"labelExpr": header_expr, "title": None}}
    spec = {"$schema": SCHEMA, "config": CONFIG, "data": {"values": rows},
            "title": {"text": title, "subtitle": subtitle},
            "facet": facet if columns else {"column": facet},
            "spec": {"width": width, "height": height, "encoding": {"x": x, "y": y, "tooltip": tips},
                     "layer": line_layers(enc, labels)},
            "resolve": {"scale": {"x": "independent"}}}
    if columns:
        spec["columns"] = columns
    return spec


LIMIT_HDR = "replace(datum.label,'limit=','Limit ')"
EXCL_HDR = "replace(datum.label,'excl=','') + '% excluded'"


def present(rows, sec, wanted):
    have = {r["metric"] for r in rows if r["section"] == sec}
    return [m for m in wanted if m in have]


def build_states(rows, manifest=None):
    manifest = manifest or {}
    pending = manifest.get("pending", [])
    sections = []
    by = lambda sec: [r for r in rows if r["section"] == sec]

    def pick(sec, **flt):
        return [slim(r) for r in rows if r["section"] == sec and all(r[k] == v for k, v in flt.items())]

    def sect(key, title, blurb, **kw):
        s = dict(key=key, title=title, blurb=blurb, states={}, series=[], series_colors={},
                 series_glyphs={}, views=None, view_labels={}, metrics=[])
        s.update(kw)
        sections.append(s)
        return s

    def fill(s, sec_rows, ordinal=False):
        labels, colors, shapes, dashes, glyphs = identity(sec_rows, ordinal)
        s["series"], s["series_colors"] = labels, dict(zip(labels, colors))
        s["series_glyphs"] = dict(zip(labels, glyphs))
        return labels, colors, shapes, dashes

    def pending_card(key, title, why):
        """Unfinished sections are OMITTED -- no tab, no placeholder (decision 2026-10-05)."""
        return None

    def pend(prefix):
        m = [p for p in pending if p.startswith(prefix)]
        return "; ".join(m) if m else None

    # 1 Dimensionality ------------------------------------------------------------------
    d_rows = by("dimensionality")
    if d_rows:
        s = sect("dimensionality", "Dimensionality",
                 "Recall and p99 latency as the embedding is truncated from 2048 to 256 dimensions (Matryoshka, "
                 "truncate-then-renormalise), for scalar (squares, solid) and binary (triangles, dashed) quantization. "
                 "Darker blue = more dimensions. 5.5M documents. Binary needs dimensions: at 256d it recovers far less recall than "
                 "scalar, but at 2048d it overtakes scalar's quantization ceiling.",
                 metrics=["recall_ann", "p99_ms"])
        seen = {}
        for r in d_rows:
            seen.setdefault(r["series_label"], r)
        labels = sorted(seen, key=lambda l: (int(l.split("d ")[0]), l))
        colors = [DIMS[l.split(" ")[0]] for l in labels]
        shapes = [seen[l]["marker"] for l in labels]
        dashes = [[6, 4] if seen[l]["dash"] == "dashed" else [1, 0] for l in labels]
        s["series"], s["series_colors"] = labels, dict(zip(labels, colors))
        s["series_glyphs"] = {l: GLYPH.get(seen[l]["marker"], "\u25cf") for l in labels}
        enc = series_enc(labels, colors, shapes, dashes)
        xmax = max(r["x_value"] for r in d_rows)
        for m in s["metrics"]:
            d = pick("dimensionality", metric=m)
            order = sorted({r["facet"] for r in d}, key=lambda f: int(f.split("=")[1]))
            x = {"field": "x_value", "type": "quantitative", "scale": {"type": "log", "domain": [15, max(3000, xmax * 1.25)]},
                 "axis": {"title": "numCandidates (log)", "values": [v for v in NC_TICKS if v <= xmax * 1.3], "format": "~g"}}
            y = {"field": "value", "type": "quantitative", **y_enc(m)}
            if m == "recall_ann":      # binary at low dimensions recovers far less than the 50% floor used elsewhere
                lo = int(min(r["value"] for r in d) // 10 * 10)
                y["scale"] = {"domain": [lo, 100], "zero": False}
            s["states"][m] = faceted(d, "Dimensionality", "scalar (SQ) and binary (BQ) quantization - client-side, serial - 950 real queries x 3 passes",
                                     x, y, enc, tip([{"field": "x_value", "title": "numCandidates"}]), order, LIMIT_HDR)
            for layer in s["states"][m]["spec"]["layer"]:
                layer["mark"] = dict(layer["mark"], clip=True)
    else:
        pending_card("dimensionality", "Dimensionality", pend("dimensionality") or "no data")

    # 2 Performance vs recall -----------------------------------------------------------
    p_rows = by("perf_recall")
    s = sect("perf_recall", "Performance vs Recall",
             "Each point is one numCandidates value. Up and to the left is better. Axis is zoomed to 90-100% recall: "
             "low-numCandidates points below 90% (binary starts at 53%) are off the chart but present in the table view.",
             metrics=present(rows, "perf_recall", ["p99_ms", "qps_peak"]))
    labels, colors, shapes, dashes = fill(s, p_rows)
    for m in s["metrics"]:
        d = pick("perf_recall", metric=m)
        order = sorted({r["facet"] for r in d}, key=lambda f: int(f.split("=")[1]))
        x = {"field": "x_value", "type": "quantitative", "scale": {"domain": [90, 100], "zero": False, "nice": False, "clamp": False},
             "axis": {"title": "Recall (%)", "format": ".0f", "values": list(range(90, 101, 2))}}
        sub = ("scalar vs binary quantization - client-side, serial, 950 real queries x 3 passes - server 9.0.4"
               if m != "qps_peak" else
               "peak QPS, one client process, up to 100 concurrent requests (storedSource off, 9.0.4); recall from the serial sweep")
        spec = faceted(d, "Performance vs Recall", sub,
                       x, {"field": "value", "type": "quantitative", **y_enc(m)}, series_enc(labels, colors, shapes, dashes),
                       tip([{"field": "label", "title": "numCandidates"}, {"field": "x_value", "title": "Recall %", "format": ".1f"}]),
                       order, LIMIT_HDR, labels=True)
        for layer in spec["spec"]["layer"]:
            layer["mark"] = dict(layer["mark"], clip=True)
        s["states"][m] = spec

    # 3 Filtering -----------------------------------------------------------------------
    f_rows = by("filtering")
    if f_rows:
        s = sect("filtering", "Filtering",
                 "Recall, p99 latency and peak QPS as the filter excludes 50 / 80 / 90 / 99 / 99.9% of the 15.3M corpus, all four quantization "
                 "types on one graph. Limit 10, numCandidates 100, storedSource off. numCandidates 100 is limit x 10, the ratio the VDBBench "
                 "MongoDB client uses by default, and the same value mongot's source resolves an omitted numCandidates to "
                 "(clamp(8 x limit, 100, 10000)) - that automatic option was not available on the 9.0.4 build we measured. At 99% and 99.9% "
                 "only ~150k / ~15k documents survive and the engine falls back to exact search when graph traversal would visit more than the "
                 "filter admits, so recall pinning there is a finding, not a win. Dashed lines (int8 ingress, int8 + BQ) are scored against exact "
                 "search in int8 space - not the same reference as the solid lines.",
                 metrics=present(rows, "filtering", ["recall_ann", "p99_ms", "qps_peak"]),
                 explain=("Why QPS dips in the middle and p99 peaks there. A filtered graph search has to keep walking until it has found "
                          "enough neighbours that PASS the filter, so it visits roughly (results wanted) / (share that passes) nodes: about 2x as "
                          "many at 50% excluded, 5x at 80%, 10x at 90%. That is why cost climbs from 50% to 90%. At 99% and 99.9% so few "
                          "documents pass (about 150k and 15k) that the engine stops walking the graph and scans just those documents "
                          "exactly, which is cheap again - so QPS recovers and p99 falls. The signature of that fallback is in the recall view: "
                          "at 99-99.9% recall no longer depends on numCandidates. (This is the expected Lucene behaviour; we have not "
                          "confirmed the fallback with an explain plan.)"))
        labels, colors, shapes, dashes = fill(s, f_rows)
        enc = series_enc(labels, colors, shapes, dashes)
        lvl = ["50%", "80%", "90%", "99%", "99.9%"]
        for m in s["metrics"]:
            d = pick("filtering", metric=m)
            x = {"field": "label", "type": "ordinal", "sort": lvl,
                 "axis": {"title": "Filtering ratio (share of the corpus excluded)", "labelAngle": 0}}
            y = {"field": "value", "type": "quantitative", **y_enc(m)}
            if m == "recall_ann":
                y["scale"] = {"domain": [50, 100], "zero": False}
            layers = line_layers(enc)
            s["states"][m] = {"$schema": SCHEMA, "config": CONFIG, "data": {"values": d},
                              "title": {"text": "Filtering", "subtitle": "limit 10, numCandidates 100 - storedSource off - client-side, serial"
                                        if m != "qps_peak" else "limit 10, numCandidates 100 - storedSource off - peak QPS, one client process, up to 100 concurrent requests"},
                              "width": 760, "height": 360,
                              "encoding": {"x": x, "y": y, "tooltip": tip([{"field": "label", "title": "Filtered out"}, {"field": "note", "title": "Filter"}])},
                              "layer": layers}
    else:
        pending_card("filtering", "Filtering", pend("filtering") or "no data")

    # 4 Sharding (the original unfiltered sweep, unchanged) ---------------------------------
    sh_rows = by("sharding")
    if sh_rows:
        s = sect("sharding", "Sharding",
                 "Binary quantization, sharded (3 shards) vs unsharded, same index definition and server build (9.0.4), measured back to back. "
                 "Read with care: the sharded cluster has about 3x the search hardware, and each shard returns numCandidates candidates, so equal "
                 "numCandidates examines more candidates in total - which is why sharded recall is higher at equal numCandidates. Peak QPS here "
                 "comes from a single client process, which tops out near 2,500 QPS; see Sharding v2 for the multi-client saturation test.",
                 metrics=present(rows, "sharding", ["recall_ann", "p99_ms", "qps_peak"]))
        labels, colors, shapes, dashes = fill(s, sh_rows)
        enc = series_enc(labels, colors, shapes, dashes)
        for m in s["metrics"]:
            d = pick("sharding", metric=m)
            order = sorted({r["facet"] for r in d}, key=lambda f: int(f.split("=")[1]))
            x = {"field": "x_value", "type": "quantitative", "scale": {"type": "log", "domain": [15, 13000]},
                 "axis": {"title": "numCandidates (log)", "values": NC_TICKS, "format": "~g"}}
            y = {"field": "value", "type": "quantitative", **y_enc(m)}
            s["states"][m] = faceted(d, "Sharding", "binary quantization - client-side - storedSource off - server 9.0.4",
                                     x, y, enc, tip([{"field": "x_value", "title": "numCandidates"}]), order, LIMIT_HDR)

    # 4b Sharding v2: multi-client scale-out, filters on / off the shard key ------------------
    so_rows = {50: by("scaleout_nc50"), 1000: by("scaleout_nc1000")}
    if any(so_rows.values()):
        views = [f"scaleout{nc}" for nc in (50, 1000) if so_rows[nc]]
        vl = {f"scaleout{nc}": f"numCandidates {nc}" for nc in (50, 1000)}
        s = sect("sharding_v2", "Sharding v2",
                 "Backend saturation: whole client processes (each holding 100 requests in flight) added in synchronised windows, from 1 up to 16, "
                 "against the unsharded replica set and two 3-shard copies of the corpus: one sharded on a hashed _id, one range-sharded on the "
                 "filter field (so the filter IS the shard key). Two scenarios: no filter, and a filter matching one third of the corpus - exactly "
                 "the data held by one shard on the range collection. The leftmost point (1 client process) is what a single-process benchmark "
                 "sees; the rest is what the backend does under load. numCandidates 50 vs 1000 shows how per-query cost changes the picture. "
                 "Limit 10, binary quantization, storedSource off, 9.0.4. The sharded cluster has about 3x the search hardware. mongos sends every "
                 "$vectorSearch to every shard whatever the filter. QPS is the sum over clients, p99 the mean of the per-client p99s. "
                 "Recall was not measured here.",
                 metrics=["qps_peak", "p99_ms"], views=views, view_labels=vl,
                 explain=("How to read it. When each query does little work (numCandidates 50), the unsharded replica set saturates far higher "
                          "(about 13-14k QPS unfiltered) because every query on the sharded cluster pays a fixed fan-out cost on all three shards; sharded "
                          "throughput peaks around 4 clients and then declines as clients are added. When each query does a lot of work "
                          "(numCandidates 1000) splitting the data pays off: about 2x unsharded unfiltered, and with the one-third filter on the range-sharded "
                          "collection about 4x, because two shards have no matches and the third sees every document as a match. The same filter on the "
                          "hashed collection is about 2x. Host CPU stayed under about 55% even at 16 clients, so these limits belong to the backend, not the "
                          "client machine. The cause of the decline under load was not isolated (the router was not instrumented). Latency note: with 100 "
                          "requests in flight per client, p99 is dominated by queueing at saturation, so it is NOT comparable with the serial p99 on the "
                          "other tabs; compare configurations with each other."))
        allr = so_rows[50] + so_rows[1000]
        labels, colors, shapes, dashes = fill(s, allr)
        enc = series_enc(labels, colors, shapes, dashes)
        order = ["No filter", "Filter <= 3333 (33% of corpus = the data on one shard)"]
        for v in views:
            nc = int(v.replace("scaleout", ""))
            for m in s["metrics"]:
                d = pick(f"scaleout_nc{nc}", metric=m)
                xs = sorted({r["x_value"] for r in d})
                x = {"field": "x_value", "type": "quantitative", "scale": {"domain": [0.5, max(xs) + 0.5]},
                     "axis": {"title": "Client processes (synchronised windows)", "values": [int(v2) for v2 in xs], "format": "d"}}
                y = {"field": "value", "type": "quantitative", **y_enc(m)}
                if m == "p99_ms":
                    y["scale"] = {"type": "log", "domain": [60, 4500]}
                    y["axis"] = {**y["axis"], "values": [100, 300, 1000, 3000]}
                s["states"][f"{v}|{m}"] = faceted(
                    d, "Sharding v2", f"limit 10, numCandidates {nc} - binary - storedSource off - 100 in flight per client",
                    x, y, enc, tip([{"field": "label", "title": "Clients"}]), order, "datum.label",
                    width=470, height=340, columns=2)

    # 5 storedSource --------------------------------------------------------------------
    nc_rows, rc_rows, lim_rows = by("storedsource_nc"), by("storedsource_recall"), by("storedsource_limit")
    all_ss = nc_rows + rc_rows + lim_rows
    if all_ss:
        views = ([("vs_recall", "vs recall")] if rc_rows else []) + ([("vs_nc", "vs numCandidates")] if nc_rows else []) \
            + ([("vs_limit", "vs limit (10-100)")] if lim_rows else [])
        mb = {"vs_recall": ["p99_ms"], "vs_nc": ["p99_ms"],
              "vs_limit": present(rows, "storedsource_limit", ["qps_peak", "p99_ms"])}
        s = sect("storedsource", "storedSource",
                 "returnStoredSource OFF (default) vs ON on the same index. The runs were interleaved (ON, OFF, ON, OFF) so neither mode "
                 "always inherits a cold cache; the line shown for each mode is the second leg, when both are warm, and the first leg "
                 "agrees within a few percent (see the notes under the chart). Recall is identical by construction - storedSource "
                 "changes where fields come from, not which documents match - so the 'vs recall' view overlays the two."
                 + (" The limit view runs at numCandidates = 10 x limit." if lim_rows else ""),
                 metrics=mb[views[0][0]], views=[v for v, _ in views], view_labels=dict(views),
                 metrics_by_view={v: mb[v] for v, _ in views})
        labels, colors, shapes, dashes = fill(s, all_ss)
        enc = series_enc(labels, colors, shapes, dashes)
        for v, _ in views:
            for m in mb[v]:
                if v == "vs_recall":
                    d = pick("storedsource_recall", metric=m)
                    order = sorted({r["facet"] for r in d}, key=lambda f: int(f.split("=")[1]))
                    x = {"field": "x_value", "type": "quantitative", "scale": {"domain": [90, 100], "zero": False, "nice": False},
                         "axis": {"title": "Recall (%)", "format": ".0f", "values": list(range(90, 101, 2))}}
                    spec = faceted(d, "storedSource off vs on", "scalar quantization - client-side, serial - second leg of an interleaved ON/OFF run",
                                   x, {"field": "value", "type": "quantitative", **y_enc(m)}, enc,
                                   tip([{"field": "label", "title": "numCandidates"}]), order, LIMIT_HDR, labels=True)
                    for layer in spec["spec"]["layer"]:
                        layer["mark"] = dict(layer["mark"], clip=True)
                elif v == "vs_nc":
                    d = pick("storedsource_nc", metric=m)
                    order = sorted({r["facet"] for r in d}, key=lambda f: int(f.split("=")[1]))
                    x = {"field": "x_value", "type": "quantitative", "scale": {"type": "log", "domain": [15, 12000]},
                         "axis": {"title": "numCandidates (log)", "values": NC_TICKS, "format": "~g"}}
                    spec = faceted(d, "storedSource off vs on", "scalar quantization - client-side, serial - second leg of an interleaved ON/OFF run",
                                   x, {"field": "value", "type": "quantitative", **y_enc(m)}, enc,
                                   tip([{"field": "x_value", "title": "numCandidates"}]), order, LIMIT_HDR)
                else:
                    d = pick("storedsource_limit", metric=m)
                    order = ["quant=scalar", "quant=binary"]
                    x = {"field": "x_value", "type": "quantitative", "scale": {"domain": [5, 105], "zero": False},
                         "axis": {"title": "Limit (numCandidates = 10 x limit)", "values": [10, 25, 50, 100], "format": "d"}}
                    sub = ("peak sustained QPS across the concurrency ladder" if m == "qps_peak"
                           else "one request in flight (concurrency-1 rung of the ladder run)")
                    spec = faceted(d, "storedSource off vs on", sub + " - ABBA leg order", x,
                                   {"field": "value", "type": "quantitative", **y_enc(m)}, enc,
                                   tip([{"field": "label", "title": "Cell"}]), order,
                                   "replace(datum.label,'quant=','') + ' quantization'")
                s["states"][f"{v}|{m}"] = spec
    else:
        pending_card("storedsource", "storedSource", pend("storedsource") or "no data")

    # 6 Exact ----------------------------------------------------------------------------
    e_rows = by("exact")
    if e_rows:
        s = sect("exact", "Exact Search",
                 "p99 latency and peak QPS as the collection grows from 1k documents to the full 15.3M corpus, on logarithmic axes. Up to roughly 30k "
                 "documents HNSW + exact:true and the flat index cost about the same as approximate (ANN) search; past that, exact cost grows with the data "
                 "while ANN stays flat. Every size up to 1M is its own physical collection with its own flat and HNSW indexes (not a filtered slice of the big "
                 "one); 15.3M is the full corpus. Scalar-quantized HNSW; unquantized flat.",
                 metrics=present(rows, "exact", ["p99_ms", "qps_peak"]),
                 explain=("Why the 15.3M points sit so far above the trend. Up to 1M documents, exact search cost grows almost linearly (flat about 0.38 s "
                          "per million). Extrapolated to 15.3M that predicts about 6 s, but we measured about 80 s (flat) and 111 s (HNSW exact): 14x to 27x "
                          "more. At that size the full-precision vectors (about 122 GiB) no longer fit in the search nodes' RAM (about 128 GiB), so scans "
                          "become disk-bound and the timing depends on what happened to be cached. Two runs on different builds (9.0.3 and 9.0.4) disagreed "
                          "by up to 2x for the same reason or because of the build; the cause was not isolated. Treat the 15.3M exact numbers as an order of "
                          "magnitude, not a precise figure. The 15.3M ANN point (about 190 ms p99) is from the earlier 9.0.3 run, the only non-9.0.4 number on the page: it timed 50 distinct queries "
                          "after a light warm-up. A 9.0.4 re-run read about 5 ms but repeated the same 50 queries after a full warm pass, which flatters ANN, so it is not used."))
        labels, colors, shapes, dashes = fill(s, e_rows)
        enc = series_enc(labels, colors, shapes, dashes)
        for v in ["full"]:
            for m in s["metrics"]:
                d = pick("exact", metric=m)
                if v == "zoom":
                    x = {"field": "x_value", "type": "quantitative", "scale": {"type": "log", "domain": [800, 420000]},
                         "axis": {"title": "Documents in collection (log)", "values": [1000, 3000, 10000, 30000, 100000, 300000],
                                  "labelExpr": "datum.value >= 1000000 ? (datum.value/1000000)+'M' : (datum.value/1000)+'k'"}}
                    y = ({"field": "value", "type": "quantitative", "scale": {"domain": [0, 200], "zero": True},
                          "axis": {"title": METRIC_TITLE[m], "format": ",.0f"}} if m == "p99_ms" else
                         {"field": "value", "type": "quantitative", "scale": {"domain": [0, 3000], "zero": True},
                          "axis": {"title": "Peak QPS", "format": ",.0f"}})
                    layers = line_layers(enc)
                    for layer in layers:
                        layer["mark"] = dict(layer["mark"], clip=True)
                    sub = ("client-side, serial - 100 queries per size, full warm pass" if m == "p99_ms" else
                           "peak QPS, one client process, up to 100 concurrent requests (about 2,500 is the single-client ceiling)")
                    width = 760
                else:
                    x = {"field": "x_value", "type": "quantitative", "scale": {"type": "log", "domain": [600, 30000000]},
                         "axis": {"title": "Documents in collection (log)", "values": [1000, 10000, 100000, 1000000, 10000000],
                                  "labelExpr": "datum.value >= 1000000 ? (datum.value/1000000)+'M' : (datum.value/1000)+'k'"}}
                    if m == "p99_ms":
                        y = {"field": "value", "type": "quantitative", "scale": {"type": "log", "domain": [2, 300000]},
                             "axis": {"title": METRIC_TITLE[m], "values": [3, 10, 100, 1000, 10000, 100000], "format": ",~g"}}
                        sub = "client-side, serial - 100 queries per size (50 at 15.3M), full warm pass - p99 of that few samples sits near the maximum"
                    else:
                        y = {"field": "value", "type": "quantitative", "scale": {"type": "log", "domain": [0.005, 6000]},
                             "axis": {"title": "Peak QPS (log)", "values": [0.01, 0.1, 1, 10, 100, 1000], "format": "~g"}}
                        sub = "peak QPS, one client process, up to 100 concurrent requests - at 15.3M the exact mechanisms ran concurrency 1 and 10 only (approximate)"
                    layers = line_layers(enc)
                    fmt = ",.2~f" if m == "qps_peak" else ",.0f"
                    # one label per 15.3M point, placed so they cannot overlap: HNSW + exact below its marker, the others above
                    for flt, dy in (("datum.series_label != 'HNSW + exact:true'", -13), ("datum.series_label == 'HNSW + exact:true'", 18)):
                        layers.append({"transform": [{"filter": "datum.x_value > 1000000 && " + flt}],
                                       "mark": {"type": "text", "dy": dy, "fontSize": 11, "color": INK2},
                                       "encoding": {"text": {"field": "value", "type": "quantitative", "format": fmt},
                                                    "color": {"value": INK2}}})
                    width = 760
                s["states"][m] = {"$schema": SCHEMA, "config": CONFIG, "data": {"values": d},
                                           "title": {"text": "Exact search vs collection size", "subtitle": sub},
                                           "width": width, "height": 340,
                                           "encoding": {"x": x, "y": y, "tooltip": tip([{"field": "label", "title": "Collection"}])},
                                           "layer": layers}
    else:
        pending_card("exact", "Exact Search", pend("exact") or "no data")

    # 7 Hybrid + rerank -------------------------------------------------------------------
    q_rows = by("quality")
    if q_rows:
        s = sect("quality", "Hybrid Search + Rerank",
                 "Relevance against human judgments (BEIR SciFact) - NDCG, MAP and MRR measured by one runner for every system, "
                 "so they are directly comparable. Hybrid's alpha is chosen by cross-validation (picked on half the queries, "
                 "scored on the other half). Rerank depth 10 equals the result limit, so it can only reorder the top 10; depth 50 "
                 "lets it pull relevant documents up from below the cut.",
                 metrics=["ndcg10", "map", "mrr"], views=["rerank_depth=10", "rerank_depth=50"],
                 view_labels={"rerank_depth=10": "Rerank 10 (= limit)", "rerank_depth=50": "Rerank 50"})
        labels, colors, shapes, dashes, glyphs = identity(q_rows)
        s["series"], s["series_colors"] = labels, dict(zip(labels, colors))
        s["series_glyphs"] = {l: "■" for l in labels}
        for v in s["views"]:
            for m in s["metrics"]:
                d = [slim(r) for r in q_rows if r["facet"] == v and r["metric"] == m]
                doms = [l for l in labels if any(r["series_label"] == l for r in d)]
                x = {"field": "series_label", "type": "nominal", "sort": labels,
                     "axis": {"title": None, "labelAngle": 0, "labelLimit": 130}}
                enc = {"color": {"field": "series_label", "type": "nominal",
                                 "scale": {"domain": labels, "range": colors}, "legend": None}}
                s["states"][f"{v}|{m}"] = {
                    "$schema": SCHEMA, "config": CONFIG, "data": {"values": d},
                    "title": {"text": f"{METRIC_TITLE[m]} - SciFact", "subtitle": "BEIR relevance, human qrels - not ANN recall"},
                    "width": 760, "height": 340,
                    "encoding": {"x": x, "y": {"field": "value", "type": "quantitative", **y_enc(m)}, "tooltip": tip([])},
                    "layer": [{"params": [HOVER], "mark": {"type": "bar", "cornerRadiusTopLeft": 4, "cornerRadiusTopRight": 4, "size": 70},
                               "encoding": {**enc, "opacity": DIM}},
                              {"mark": {"type": "text", "dy": -9, "fontSize": 11, "fontWeight": 600, "color": INK},
                               "encoding": {"text": {"field": "value", "type": "quantitative", "format": ".3f"}, "color": {"value": INK}}}]}
    else:
        pending_card("quality", "Hybrid Search + Rerank", pend("quality") or "no data")

    # + Throughput -------------------------------------------------------------------------
    t_rows = by("throughput")
    s = sect("throughput", "Throughput & saturation",
             "How QPS behaves under load, on 9.0.4 with storedSource off. The ladder is one client process raising its in-flight requests "
             "(the standard peak-QPS method); client scaling adds whole client processes in synchronised windows to find where the service "
             "itself saturates - a different measurement from the peak QPS shown on other tabs, which is capped by a single client.",
             metrics=["qps_peak", "p99_ms"], views=["ladder", "clients"],
             view_labels={"ladder": "Concurrency ladder", "clients": "Client scaling"})
    lad = [r for r in t_rows if r["facet"] == "ladder"]
    labels, colors, shapes, dashes = fill(s, lad)
    for v in s["views"]:
        for m in s["metrics"]:
            d = [slim(r) for r in t_rows if r["facet"] == v and r["metric"] == m]
            if v == "ladder":
                xe = {"field": "x_value", "type": "quantitative", "scale": {"type": "log", "domain": [0.8, 130]},
                      "axis": {"title": "Concurrent requests in flight (log)", "values": [1, 10, 25, 50, 100], "format": "~g"}}
                enc = series_enc(labels, colors, shapes, dashes)
                sub = "scalar - storedSource OFF - one client process - 9.0.4"
            else:
                xe = {"field": "x_value", "type": "quantitative", "scale": {"domain": [0.5, 8.5]},
                      "axis": {"title": "Client processes (synced measurement windows)", "values": [1, 4, 8], "format": "d"}}
                enc = series_enc(["Aggregate across client processes"], [CAT[1]], ["circle"], [[1, 0]], legend=False)
                sub = "scalar - storedSource OFF - 100 in flight per client - 9.0.4 - synchronised windows (staggered windows overstate)"
            ye = {"field": "value", "type": "quantitative", **y_enc(m)}
            if m == "p99_ms":
                ye["scale"] = {"type": "log", "domain": [2, 1000]}
                ye["axis"] = {**ye["axis"], "values": [3, 10, 30, 100, 300, 1000]}
            s["states"][f"{v}|{m}"] = {
                "$schema": SCHEMA, "config": CONFIG, "data": {"values": d},
                "title": {"text": "Throughput - " + ("concurrency ladder" if v == "ladder" else "client scaling"), "subtitle": sub},
                "width": 760, "height": 340,
                "encoding": {"x": xe, "y": ye, "tooltip": tip([{"field": "label", "title": "x"}])},
                "layer": line_layers(enc) + [{"mark": {"type": "text", "dy": -11, "fontSize": 10, "color": INK2},
                                              "encoding": {"text": {"field": "value", "type": "quantitative", "format": ",.0f"},
                                                           "color": {"value": INK2}}}]}
    order = ["dimensionality", "perf_recall", "filtering", "sharding", "sharding_v2", "storedsource", "exact", "quality", "throughput"]
    return sorted(sections, key=lambda s: order.index(s["key"]))


def manifest():
    return json.loads((OUT / "manifest.json").read_text())


def write_png():
    rows = load()
    (OUT / "png").mkdir(exist_ok=True)
    for old in (OUT / "png").glob("*.png"):
        old.unlink()
    for sec in build_states(rows, manifest()):
        for st, spec in sec["states"].items():
            name = f"{sec['key']}__{st.replace('|', '__')}.png"
            (OUT / "png" / name).write_bytes(vlc.vegalite_to_png(spec, vl_version=VL, scale=2))
    print(f"[png] wrote {len(list((OUT/'png').glob('*.png')))} files -> {OUT/'png'}")


def write_html():
    from bench.render.shell import render_html
    rows = load()
    mf = manifest()
    html = render_html(build_states(rows, mf), mf, vlc.javascript_bundle(vl_version=VL))
    (OUT / "dashboard.html").write_text(html)
    (OUT / "index.html").write_text(html)
    print(f"[html] {OUT/'index.html'} ({len(html)/1e6:.1f} MB)")
