"""HTML shell: tabs, sidebar series overlays, metric/view toggles, hover, table view, URL-hash state.
Fully offline -- the Vega runtime is inlined; no CDN reference exists in the output."""
import html
import json

CSS = """
:root{--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#8a8984;--line:#e8e7e3;--accent:#2a78d6;--warn:#b25a00;--card:#fff}
*{box-sizing:border-box}body{margin:0;background:var(--surface);color:var(--ink);font:14px/1.5 Inter,-apple-system,Helvetica,Arial,sans-serif}
header{padding:20px 28px 8px}h1{font-size:20px;margin:0 0 4px}header p{margin:0;color:var(--ink2);max-width:1000px;font-size:13px}
nav{display:flex;flex-wrap:wrap;gap:2px;padding:12px 28px 0;border-bottom:1px solid var(--line)}
nav button{border:0;background:none;padding:9px 13px;font:inherit;color:var(--ink2);cursor:pointer;border-bottom:2px solid transparent}
nav button[aria-selected=true]{color:var(--ink);border-bottom-color:var(--accent);font-weight:600}nav button.na{color:var(--muted)}
button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.layout{display:grid;grid-template-columns:230px minmax(0,1fr);gap:24px;padding:18px 28px 60px;max-width:1500px}
aside{position:sticky;top:12px;align-self:start}aside h3{margin:0 0 8px;font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--ink2)}
.chip{display:flex;align-items:center;gap:8px;width:100%;text-align:left;border:1px solid var(--line);border-radius:8px;background:var(--card);padding:7px 10px;margin-bottom:6px;font:inherit;font-size:13px;color:var(--ink);cursor:pointer}
.chip .g{font-size:13px;width:14px;text-align:center}.chip[aria-pressed=false]{color:var(--muted);background:transparent}.chip[aria-pressed=false] .g{opacity:.3}
.chip:hover{border-color:#c9c8c2}.mini{display:flex;gap:6px;margin-top:4px}.mini button{border:0;background:none;color:var(--accent);cursor:pointer;font:inherit;font-size:12px;padding:2px 4px}
.hint{color:var(--muted);font-size:11.5px;margin-top:10px;line-height:1.4}
.blurb{color:var(--ink2);max-width:980px;margin:0 0 12px}
.controls{display:flex;flex-wrap:wrap;gap:12px 26px;align-items:center;margin-bottom:12px}
.ctl{display:flex;align-items:center;gap:8px}.ctl>span{font-size:12px;color:var(--ink2)}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden;background:var(--card)}
.seg button{border:0;border-right:1px solid var(--line);background:none;padding:6px 13px;font:inherit;font-size:13px;color:var(--ink2);cursor:pointer}
.seg button:last-child{border-right:0}.seg button[aria-pressed=true]{background:#e9f1fc;color:#184f95;font-weight:600}
.chart{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 10px 6px;overflow-x:auto;min-height:300px}
.note{margin-top:10px;color:var(--ink2);font-size:12.5px}.note b{color:var(--ink)}
.banner{border-left:3px solid var(--warn);background:#fff6ea;padding:9px 12px;margin:0 0 12px;font-size:13px;color:#5a3300;border-radius:0 6px 6px 0}
.waived{background:var(--card);border:1px dashed #c9c8c2;border-radius:10px;padding:26px 28px;max-width:760px}.waived h2{margin:0 0 6px;font-size:17px}
details{margin-top:12px;font-size:12.5px}.explain{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 14px}.explain summary{font-weight:600;color:var(--ink)}.explain p{margin:8px 0 2px;color:var(--ink2);max-width:960px}summary{cursor:pointer;color:var(--ink2)}
table{border-collapse:collapse;margin-top:8px;font-size:12px}th,td{border-bottom:1px solid var(--line);padding:3px 10px;text-align:right}th:first-child,td:first-child{text-align:left}
th{color:var(--ink2);font-weight:600;position:sticky;top:0;background:var(--surface)}.tw{max-height:320px;overflow:auto}
footer{padding:0 28px 40px;color:var(--ink2);font-size:12.5px}footer li{margin:2px 0}a{color:var(--accent)}
@media(max-width:900px){.layout{grid-template-columns:1fr}aside{position:static}}
"""

JS = r"""
(function () {
'use strict';
const D = JSON.parse(document.getElementById('data').textContent);
const MB = D.metric_btn;
const $ = (s, r=document) => r.querySelector(s);
const el = (t, a={}, ...kids) => { const e = document.createElement(t); for (const [k,v] of Object.entries(a)) { if (k==='class') e.className=v; else if (k==='text') e.textContent=v; else e.setAttribute(k,v); } kids.forEach(k => e.append(k)); return e; };
const stateKey = s => s.views ? `${s.view}|${s.metric}` : s.metric;
let current = null;

function init() {
  const nav = $('nav');
  D.sections.forEach((s, i) => {
    const b = el('button', {role:'tab', 'aria-selected':'false', class: s.waived ? 'na' : '',
      text: s.title});
    b.onclick = () => { location.hash = s.key; }; s.btn = b; nav.append(b);
    if (!s.waived) { s.metric = s.metrics[0]; s.view = s.views ? s.views[0] : null; s.hidden = new Set(); }
  });
  window.addEventListener('hashchange', fromHash); fromHash();
}

function fromHash() {
  const [k, a, b] = location.hash.replace('#','').split('/');
  const s = D.sections.find(x => x.key === k) || D.sections[0];
  if (!s.waived) {
    if (s.views && a && s.views.includes(a)) s.view = a;
    const m = s.views ? b : a; if (m && (s.metrics_by_view ? s.metrics_by_view[s.view] : s.metrics).includes(m)) s.metric = m;
  }
  show(s);
}
function setHash() { const p = [current.key]; if (current.views) p.push(current.view); p.push(current.metric); history.replaceState(null,'','#'+p.join('/')); }

function show(s) {
  current = s;
  D.sections.forEach(x => x.btn.setAttribute('aria-selected', x === s));
  const side = $('aside'), main = $('main'); side.replaceChildren(); main.replaceChildren();
  if (s.waived) { side.style.visibility = 'hidden'; renderWaived(main); return; }
  side.style.visibility = 'visible';
  main.append(el('p', {class:'blurb', text: s.blurb}));
  const c = el('div', {class:'controls'});
  const ms = s.metrics_by_view ? s.metrics_by_view[s.view] : s.metrics;
  if (!ms.includes(s.metric)) s.metric = ms[0];
  if (s.views) c.append(group('View', s.views, s.view_labels, s.view, v => { s.view = v; if (s.metrics_by_view && !s.metrics_by_view[v].includes(s.metric)) s.metric = s.metrics_by_view[v][0]; show(s); }));
  c.append(group('Metric', ms, MB, s.metric, v => { s.metric = v; draw(); }));
  main.append(c, el('div', {class:'chart', id:'chart'}));
  if (s.explain) { const ex = el('details', {class:'explain'}, el('summary', {text:"What's happening here"}), el('p', {text: s.explain})); main.append(ex); }
  main.append(el('div', {class:'note', id:'note'}), el('details', {id:'tbl'}));
  sidebar(side); draw();
}

function sidebar(side) {
  const s = current;
  side.append(el('h3', {text:'Series'}));
  const chips = [];
  const refresh = () => chips.forEach(([b, name]) => b.setAttribute('aria-pressed', !s.hidden.has(name)));
  s.series.forEach(name => {
    const g = el('span', {class:'g', text: s.series_glyphs[name] || '●'}); g.style.color = s.series_colors[name] || '#999';
    const b = el('button', {class:'chip', 'aria-pressed':'true', title:'Click to show/hide. Double-click to show only this series.'}, g, document.createTextNode(name));
    b.onclick = () => { s.hidden.has(name) ? s.hidden.delete(name) : s.hidden.add(name); refresh(); draw(); };
    b.ondblclick = () => { s.series.forEach(n => n === name ? s.hidden.delete(n) : s.hidden.add(n)); refresh(); draw(); };
    chips.push([b, name]); side.append(b);
  });
  const all = el('button', {text:'show all'}), none = el('button', {text:'hide all'});
  all.onclick = () => { s.hidden.clear(); refresh(); draw(); };
  none.onclick = () => { s.series.forEach(n => s.hidden.add(n)); refresh(); draw(); };
  side.append(el('div', {class:'mini'}, all, none));
  side.append(el('div', {class:'hint', text:'Hover a line or bar to isolate it. Click a series to hide it; colours never change when you do.'}));
}

function group(label, ids, labels, cur, on) {
  const seg = el('div', {class:'seg', role:'group'});
  ids.forEach(id => { const b = el('button', {'aria-pressed': id===cur, text: (labels||{})[id] || MB[id] || id}); b.onclick = () => { seg.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', x===b)); on(id); }; seg.append(b); });
  return el('div', {class:'ctl'}, el('span', {text: label}), seg);
}

function draw() {
  const s = current, base = s.states[stateKey(s)];
  setHash();
  const spec = JSON.parse(JSON.stringify(base));
  delete spec.title;
  spec.data.values = spec.data.values.filter(r => !s.hidden.has(r.series_label));
  vegaEmbed('#chart', spec, {actions:{export:true, source:false, compiled:false, editor:false}, renderer:'svg'})
    .catch(e => { $('#chart').textContent = 'Render error: ' + e; console.error(e); });
  const vals = base.data.values, uniq = f => [...new Set(vals.map(r => r[f]).filter(Boolean))];
  const n = Math.max(...vals.map(r => +r.n_samples || 0));
  const note = $('#note'); note.replaceChildren(el('b', {text:'Provenance: '}), document.createTextNode(
    `server ${uniq('server_version').join(', ')} - mongot ${uniq('mongot_version').join(', ') || 'n/a'} - runs ${uniq('run_date').join(', ')} - up to ${n.toLocaleString()} samples per point - ${uniq('source_file').join('; ')}`));
  const notes = uniq('note'); if (notes.length) note.append(el('br'), el('b', {text:'Notes: '}), document.createTextNode(notes.join(' | ')));
  const t = $('#tbl'); t.replaceChildren(el('summary', {text:'Table view - the rows behind this chart'}));
  const cols = ['series_label','facet','x_value','label','value','n_samples'];
  const tab = el('table'); tab.append(el('tr', {}, ...cols.map(c => el('th', {text:c}))));
  vals.filter(r => !s.hidden.has(r.series_label)).forEach(r => tab.append(el('tr', {}, ...cols.map(c => el('td', {text: typeof r[c]==='number' ? String(+r[c].toFixed(3)) : (r[c] ?? '')})))));
  t.append(el('div', {class:'tw'}, tab));
}

function renderWaived(m) {
  const w = current.reason || (D.manifest.waived || {})[current.key] || 'not available';
  m.append(el('div', {class:'waived'}, el('h2', {text: current.title + ' - not available'}), el('p', {text: w}),
    el('p', {class:'note', text:'Shown as a gap rather than back-filled from an older run that used a different query set and network floor.'})));
}
init();
})();
"""


def render_html(sections, manifest, bundle_js):
    from bench.render.build import METRIC_BTN
    payload = dict(sections=sections, manifest=manifest, metric_btn=METRIC_BTN)
    data = json.dumps(payload).replace("</", "<\\/")
    gaps = "".join(f"<li>{html.escape(g)}</li>" for g in manifest["gaps"])
    pend_html = ""   # unfinished work is never shown on the page
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Atlas Vector Search benchmark - run 2</title><style>{CSS}</style></head><body>
<header><h1>Atlas Vector Search benchmark - run 2</h1>
<p>15.3M documents x 2048d (voyage-3.5, cosine) - MongoDB 9.0, mongot 1.76 - M50 + 2x S80_HIGHCPU_NVME - us-east-1 client in-region
(network floor 0.3-0.6 ms) - 950 real shopper queries. Latency is client-side. Each metric is an independent measurement.</p></header>
<nav role="tablist"></nav>
<div class="layout"><aside></aside><main></main></div>
<footer>{pend_html}<b>Scope notes</b><ul>{gaps}</ul>
<p>Data: <a href="points.csv">points.csv</a> - this page renders that file and nothing else.</p></footer>
<script type="application/json" id="data">{data}</script>
<script>{bundle_js}</script>
<script>{JS}</script></body></html>"""
