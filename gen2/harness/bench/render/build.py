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

import os
OUT = Path(os.environ.get("AVS_DASH_OUT") or Path(config.ROOT) / "dashboard_out")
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
    keep = ("facet", "series_id", "series_label", "x_value", "label", "value", "x_name", "marker", "dash")
    return {k: r[k] for k in keep}


def tip(extra=()):
    return ([{"field": "series_label", "title": "Series"}] + list(extra) +
            [{"field": "value", "title": "Value", "format": ",.3~f"}])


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
                 "Recall and p99 latency as the embedding is truncated from 2048 to 256 dimensions (Matryoshka truncation, "
                 "renormalized), for scalar (squares, solid) and binary (triangles, dashed) quantization. "
                 "Darker blue means more dimensions. 5.5M documents.",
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
            s["states"][m] = faceted(d, "Dimensionality", "scalar (SQ) and binary (BQ) quantization - 5.5M documents",
                                     x, y, enc, tip([{"field": "x_value", "title": "numCandidates"}]), order, LIMIT_HDR)
            for layer in s["states"][m]["spec"]["layer"]:
                layer["mark"] = dict(layer["mark"], clip=True)
    else:
        pending_card("dimensionality", "Dimensionality", pend("dimensionality") or "no data")

    # 2 Performance vs recall -----------------------------------------------------------
    p_rows = by("perf_recall")
    s = sect("perf_recall", "Performance vs Recall",
             "Each point is one numCandidates value. For latency, lower and to the right is better; for QPS, higher and to the right. "
             "The recall axis is zoomed to 90-100%: low-numCandidates points below 90% are off the chart but present in the table view.",
             metrics=present(rows, "perf_recall", ["p99_ms", "qps_peak"]))
    labels, colors, shapes, dashes = fill(s, p_rows)
    for m in s["metrics"]:
        d = pick("perf_recall", metric=m)
        order = sorted({r["facet"] for r in d}, key=lambda f: int(f.split("=")[1]))
        x = {"field": "x_value", "type": "quantitative", "scale": {"domain": [90, 100], "zero": False, "nice": False, "clamp": False},
             "axis": {"title": "Recall (%)", "format": ".0f", "values": list(range(90, 101, 2))}}
        sub = ("scalar vs binary quantization - 15.3M documents" if m != "qps_peak" else
               "scalar vs binary quantization - 15.3M documents - peak QPS, one client process")
        spec = faceted(d, "Performance vs Recall", sub,
                       x, {"field": "value", "type": "quantitative", **y_enc(m)}, series_enc(labels, colors, shapes, dashes),
                       tip([{"field": "label", "title": "numCandidates"}, {"field": "x_value", "title": "Recall %", "format": ".1f"}]),
                       order, LIMIT_HDR, labels=True)
        for layer in spec["spec"]["layer"]:
            layer["mark"] = dict(layer["mark"], clip=True)
        s["states"][m] = spec

    # 3 Filtering -----------------------------------------------------------------------
    f_rows = by("filtering")
    f_rows = [r for r in f_rows if r["series_id"] in ("scalar", "binary")]
    if f_rows:
        s = sect("filtering", "Filtering",
                 ("Recall, p99 latency and peak QPS as the filter excludes 50 / 80 / 90 / 99 / 99.9% of the 15.3M corpus, for scalar and "
                  "binary quantization. Limit 10, numCandidates 100."),
                 metrics=present(rows, "filtering", ["recall_ann", "p99_ms", "qps_peak"]),
                 explain=("Why cost rises and then falls. A filtered graph search keeps walking the graph until it has found enough "
                          "neighbors that pass the filter, so the more the filter excludes, the more of the graph it visits. When very few "
                          "documents pass, the engine skips the graph and compares just the matching documents directly, which is cheap again. "
                          "Near the switch-over point it can do both: it starts walking the graph, finds too few matches, and then compares "
                          "the matching documents directly. That is why queries are slowest just before the most selective filter."))
        labels, colors, shapes, dashes = fill(s, f_rows)
        enc = series_enc(labels, colors, shapes, dashes)
        lvl = ["50%", "80%", "90%", "99%", "99.9%"]
        for m in s["metrics"]:
            d = [r for r in pick("filtering", metric=m) if r["series_id"] in ("scalar", "binary")]
            x = {"field": "label", "type": "ordinal", "sort": lvl,
                 "axis": {"title": "Filtering ratio (share of the corpus excluded)", "labelAngle": 0}}
            y = {"field": "value", "type": "quantitative", **y_enc(m)}
            if m == "recall_ann":
                y["scale"] = {"domain": [50, 100], "zero": False}
            layers = line_layers(enc)
            s["states"][m] = {"$schema": SCHEMA, "config": CONFIG, "data": {"values": d},
                              "title": {"text": "Filtering", "subtitle": "limit 10, numCandidates 100 - 15.3M documents"
                                        if m != "qps_peak" else "limit 10, numCandidates 100 - 15.3M documents - peak QPS, one client process"},
                              "width": 760, "height": 360,
                              "encoding": {"x": x, "y": y, "tooltip": tip([{"field": "label", "title": "Filtered out"}, {"field": "note", "title": "Filter"}])},
                              "layer": layers}
    else:
        pending_card("filtering", "Filtering", pend("filtering") or "no data")

    # 4 Sharding (the original unfiltered sweep, unchanged) ---------------------------------
    sh_rows = by("sharding")
    if sh_rows:
        s = sect("sharding", "Sharding",
                 "Binary quantization, 3 shards vs unsharded, same index definition. The sharded cluster has about 3x the search hardware, "
                 "and each shard returns numCandidates candidates, so at equal numCandidates it examines more candidates in total, which is "
                 "why sharded recall is higher at equal numCandidates. Peak QPS here comes from a single client process"
                 + ".",
                 metrics=present(rows, "sharding", ["recall_ann", "p99_ms", "qps_peak"]))
        labels, colors, shapes, dashes = fill(s, sh_rows)
        enc = series_enc(labels, colors, shapes, dashes)
        for m in s["metrics"]:
            d = pick("sharding", metric=m)
            order = sorted({r["facet"] for r in d}, key=lambda f: int(f.split("=")[1]))
            x = {"field": "x_value", "type": "quantitative", "scale": {"type": "log", "domain": [15, 13000]},
                 "axis": {"title": "numCandidates (log)", "values": NC_TICKS, "format": "~g"}}
            y = {"field": "value", "type": "quantitative", **y_enc(m)}
            s["states"][m] = faceted(d, "Sharding", "binary quantization - 3 shards vs unsharded",
                                     x, y, enc, tip([{"field": "x_value", "title": "numCandidates"}]), order, LIMIT_HDR)

    # 6 Exact ----------------------------------------------------------------------------
    e_rows = by("exact")
    if e_rows:
        s = sect("exact", "Exact Search",
                 "p99 latency and peak QPS as the collection grows from 1k documents to the full 15.3M corpus, on logarithmic axes, for a flat index, "
                 "HNSW with exact: true, and approximate (ANN) HNSW search. Every size up to 1M is its own collection with its own flat and HNSW "
                 "indexes (not a filtered slice of the big one); 15.3M is the full corpus. Scalar-quantized HNSW; unquantized flat.",
                 metrics=present(rows, "exact", ["p99_ms", "qps_peak"]),
                 explain=("Why the 15.3M exact points sit above the trend. At that size the full-precision vectors (about 122 GiB) no "
                          "longer fit in the search nodes' memory (about 128 GiB), so exact scans read from disk and the timing depends on what "
                          "is cached. Treat the 15.3M exact points as an order of magnitude, not a precise figure."))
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
                    sub = ("p99 latency" if m == "p99_ms" else "peak QPS, one client process")
                    width = 760
                else:
                    x = {"field": "x_value", "type": "quantitative", "scale": {"type": "log", "domain": [600, 30000000]},
                         "axis": {"title": "Documents in collection (log)", "values": [1000, 10000, 100000, 1000000, 10000000],
                                  "labelExpr": "datum.value >= 1000000 ? (datum.value/1000000)+'M' : (datum.value/1000)+'k'"}}
                    if m == "p99_ms":
                        y = {"field": "value", "type": "quantitative", "scale": {"type": "log", "domain": [2, 300000]},
                             "axis": {"title": METRIC_TITLE[m], "values": [3, 10, 100, 1000, 10000, 100000], "format": ",~g"}}
                        sub = "flat vs HNSW exact vs HNSW approximate - p99 latency"
                    else:
                        y = {"field": "value", "type": "quantitative", "scale": {"type": "log", "domain": [0.005, 6000]},
                             "axis": {"title": "Peak QPS (log)", "values": [0.01, 0.1, 1, 10, 100, 1000], "format": "~g"}}
                        sub = "flat vs HNSW exact vs HNSW approximate - peak QPS, one client process"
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
                 "Relevance against human judgments (BEIR SciFact): NDCG@10, MAP and MRR, computed the same way for every system, "
                 "so they are directly comparable. Hybrid's alpha is chosen by cross-validation. Rerank depth 10 equals the result limit, so it can only reorder the top 10; depth 50 "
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
                    "title": {"text": f"{METRIC_TITLE[m]} - SciFact", "subtitle": "BEIR relevance against human judgments - not ANN recall"},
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
    s = sect("throughput", "Concurrency",
             ("One client process raises its requests in flight from 1 to 100. Throughput rises until the client saturates, then "
              "holds flat while latency keeps climbing."),
             metrics=["qps_peak", "p99_ms"], views=["ladder"],
             view_labels={"ladder": "Concurrency ladder"})
    lad = [r for r in t_rows if r["facet"] == "ladder"]
    labels, colors, shapes, dashes = fill(s, lad)
    for v in s["views"]:
        for m in s["metrics"]:
            d = [slim(r) for r in t_rows if r["facet"] == v and r["metric"] == m]
            xe = {"field": "x_value", "type": "quantitative", "scale": {"type": "log", "domain": [0.8, 130]},
                  "axis": {"title": "Concurrent requests in flight (log)", "values": [1, 10, 25, 50, 100], "format": "~g"}}
            enc = series_enc(labels, colors, shapes, dashes)
            sub = "scalar quantization - one client process"
            ye = {"field": "value", "type": "quantitative", **y_enc(m)}
            if m == "p99_ms":
                ye["scale"] = {"type": "log", "domain": [2, 1000]}
                ye["axis"] = {**ye["axis"], "values": [3, 10, 30, 100, 300, 1000]}
            s["states"][f"{v}|{m}"] = {
                "$schema": SCHEMA, "config": CONFIG, "data": {"values": d},
                "title": {"text": "Throughput - concurrency ladder", "subtitle": sub},
                "width": 760, "height": 340,
                "encoding": {"x": xe, "y": ye, "tooltip": tip([{"field": "label", "title": "x"}])},
                "layer": line_layers(enc) + [{"mark": {"type": "text", "dy": -11, "fontSize": 10, "color": INK2},
                                              "encoding": {"text": {"field": "value", "type": "quantitative", "format": ",.0f"},
                                                           "color": {"value": INK2}}}]}
    order = ["dimensionality", "perf_recall", "filtering", "sharding", "exact", "quality", "throughput"]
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
