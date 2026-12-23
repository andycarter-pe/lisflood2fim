# ************************************************************
# LISFLOOD-FP to FIM
# Utility - view_pmtiles
#
# Interactive browser map of the PMTiles from build_pmtiles_06.  Serves the
# viewer page and the tiles from one local process, then opens the browser.
#
#  - slider through every rainfall intensity
#  - depth under the cursor
#  - click the map for a rating curve (depth vs. rainfall intensity)
#
# -i can be one 06_pmtiles folder, or the <out_root_folder> that holds many
# catchments (<out_root_folder>/<catchment>/06_pmtiles); with more than one
# catchment the page shows a catchment list.
#
# The same tiles can be used in QGIS as an XYZ connection (zoom 3 to 15,
# Interpretation = "Terrarium Terrain RGB"):
#     http://localhost:<port>/tiles/<file name without .pmtiles>/{z}/{x}/{y}.png
#
# Requires: pmtiles (and internet access for the basemap and Leaflet)
# ************************************************************

# ************************************************************
import os
import glob
import json
import re
import sys
import threading
import webbrowser

from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import unquote
from pmtiles.reader import Reader, MmapSource

import argparse
# ************************************************************

STR_PAGE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LISFLOOD2FIM PMtile Viewer</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
  integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=" crossorigin="">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Montserrat:wght@900&display=swap">
<style>
* { box-sizing:border-box; margin:0; padding:0; }
body { font-family:Arial,Helvetica,sans-serif; background:#1a1a2e; color:#e0e0e0; display:flex; flex-direction:column; height:100vh; height:100dvh; overflow:hidden; }
.hidden { display:none !important; }

/* header / title bar / footer */
#header { background:#1E1E1E; box-shadow:0 2px 8px rgba(0,0,0,.25); padding:0 20px; display:flex; align-items:center; flex-shrink:0; height:70px; z-index:1000; }
#brand { font-family:'Montserrat',Arial,sans-serif; font-weight:900; font-size:32px; letter-spacing:-.03em; line-height:1; white-space:nowrap; text-shadow:1px 1px 3px #000; padding-right:20px; border-right:1px solid #333; }
#brand .g { color:#AEDC2A; } #brand .b { color:#1CA3EC; }
#header p { padding-left:20px; font-size:17px; font-weight:600; color:#fff; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
#title-bar { background:#2a5278; border-bottom:1px solid #3d6b8e; padding:0 20px; height:40px; display:flex; align-items:center; gap:14px; flex-shrink:0; }
#title-bar h2 { font-size:15px; font-weight:600; color:#fff; white-space:nowrap; }
#active { font-size:13px; color:#a8c8e0; border-left:1px solid rgba(255,255,255,.2); padding-left:14px; margin-left:auto; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
#active strong { color:#fff; }
#side-toggle { flex:none; width:30px; height:30px; display:grid; place-items:center; background:transparent; border:1px solid rgba(255,255,255,.28); border-radius:5px; color:#fff; cursor:pointer; }
#side-toggle:hover { background:rgba(255,255,255,.12); }
#footer { background:#1E1E1E; min-height:70px; display:flex; align-items:center; gap:16px; padding:8px 20px; flex-shrink:0; }
#footer img { max-height:50px; width:auto; display:block; }
#footer .copy { font-size:.92rem; color:#fff; line-height:1.4; }
#footer a { color:#1CA3EC; text-decoration:none; } #footer a:hover { text-decoration:underline; }
#footer .grant { display:block; font-size:.72rem; color:#8aa6bf; margin-top:2px; }

/* sidebar */
#app { flex:1; display:flex; min-height:0; position:relative; overflow:hidden; }
#side { width:270px; flex-shrink:0; height:100%; overflow-y:auto; background:#1E1E1E; border-right:1px solid #3d6b8e; display:flex; flex-direction:column; transition:margin-left .22s ease; }
body.collapsed #side { margin-left:-270px; visibility:hidden; }
.sec { padding:11px 12px; border-bottom:1px solid #2a2a3a; }
.label { font-size:10px; font-weight:400; color:#a8c8e0; text-transform:uppercase; letter-spacing:.08em; text-align:center; padding-bottom:4px; border-bottom:1px solid #3d6b8e; margin-bottom:6px; }
.bm-btn { display:block; width:100%; background:transparent; border:1px solid transparent; border-radius:3px; cursor:pointer; color:#cdd8e0; font-size:12px; font-family:'Segoe UI',Arial,sans-serif; text-align:left; padding:4px 8px; margin-bottom:2px; }
.bm-btn:hover { background:rgba(255,255,255,.1); color:#fff; }
.bm-btn.active { background:#2980b9; border-color:#1CA3EC; color:#fff; font-weight:600; }
.readout { display:flex; align-items:center; gap:11px; margin-bottom:10px; }
.play { flex:none; width:38px; height:38px; border-radius:50%; border:1px solid #1CA3EC; background:#16222d; color:#7cd0f5; cursor:pointer; display:grid; place-items:center; }
.play:hover { background:#1d3444; }
.big { font-family:'Courier New',monospace; font-size:24px; font-weight:700; line-height:1; color:#fff; }
.big small { font-size:12px; color:#a8c8e0; font-weight:400; margin-left:4px; }
.subval { font-family:'Courier New',monospace; font-size:11px; color:#8aa6bf; margin-top:4px; }
.field { margin-top:12px; }
.flabel { display:flex; justify-content:space-between; align-items:baseline; font-size:11.5px; color:#a8c8e0; margin-bottom:7px; }
.flabel b { font-family:'Courier New',monospace; font-weight:600; color:#fff; }
input[type=range] { -webkit-appearance:none; appearance:none; display:block; width:100%; height:4px; background:#2f3a4a; border-radius:3px; }
input[type=range]::-webkit-slider-thumb { -webkit-appearance:none; width:15px; height:15px; border-radius:50%; background:#1CA3EC; cursor:pointer; border:2px solid #1E1E1E; }
input[type=range]::-moz-range-thumb { width:12px; height:12px; border-radius:50%; background:#1CA3EC; cursor:pointer; border:2px solid #1E1E1E; }
.ticks-h { display:flex; justify-content:space-between; margin-top:9px; padding:0 7px; height:7px; }
.ticks-h i { width:1px; height:5px; background:#3d6b8e; }
.ticks-h i.on { background:#1CA3EC; height:7px; } .ticks-h i.u { background:#ff8c1a; width:2px; } .ticks-h i.u.on { background:#ffb04d; }
.unst { color:#ff9f3d; font-weight:600; }
.steplabel { font-family:'Courier New',monospace; font-size:10.5px; color:#8aa6bf; text-align:right; margin-top:6px; }
#rampbar { width:100%; height:14px; border-radius:4px; border:1px solid #2a2a3a; }
.ticks-v { display:flex; justify-content:space-between; font-family:'Courier New',monospace; font-size:10.5px; color:#a8c8e0; margin-top:6px; }
details.sec { padding:0; }
details summary { list-style:none; cursor:pointer; padding:11px 12px; font-size:10px; color:#a8c8e0; text-transform:uppercase; letter-spacing:.08em; text-align:center; }
details summary::-webkit-details-marker { display:none; }
details summary::before { content:'\25B8'; margin-right:6px; } details[open] summary::before { content:'\25BE'; }
details summary:hover { color:#fff; }
.dbody { padding:10px 12px 12px; border-top:1px solid #3d6b8e; }
#cat { width:100%; background:#16222d; color:#e0e0e0; border:1px solid #3d6b8e; border-radius:4px; padding:6px; font-size:12px; margin-bottom:8px; }
.meta { display:grid; grid-template-columns:auto 1fr; gap:4px 10px; font-size:11.5px; }
.meta dt { color:#8aa6bf; } .meta dd { font-family:'Courier New',monospace; text-align:right; overflow-wrap:anywhere; }
.chk { display:flex; align-items:center; gap:8px; font-size:12px; color:#cdd8e0; cursor:pointer; user-select:none; }
.chk input { accent-color:#38bdf8; width:14px; height:14px; cursor:pointer; }
.nfhl-sw { width:12px; height:12px; border-radius:2px; border:2px solid #ff00ff; flex:none; }
.nfhl-legend { display:flex; flex-wrap:wrap; gap:4px 12px; font-size:10.5px; color:#a8c8e0; margin:6px 0 0 22px; }
.nfhl-legend.off { opacity:.45; }
.nfhl-legend i { display:inline-block; width:16px; height:0; margin-right:4px; vertical-align:3px; border-top:2px solid; }
.nfhl-legend i.fw { height:10px; border:1px solid #ff3b30; vertical-align:-1px; background:repeating-linear-gradient(45deg,#ff3b30 0 1.5px,transparent 1.5px 4px); }
.note { font-size:11px; color:#8aa6bf; margin-top:6px; line-height:1.35; } .note.warn { color:#ff9f3d; }
#telem { margin-top:auto; padding:12px; border-top:1px solid #3d6b8e; background:#171724; font-family:'Courier New',monospace; min-height:80px; }
#telem .lab { font-family:Arial,sans-serif; font-size:11px; color:#8aa6bf; margin-bottom:4px; }
#t-depth { font-size:16px; color:#7cd0f5; font-weight:700; } #t-depth.dry { color:#8aa6bf; font-size:13px; font-weight:400; }
#t-ll { color:#a8c8e0; font-size:11px; margin-top:4px; }

/* map */
#mapwrap { flex:1; position:relative; min-width:0; }
#map { position:absolute; inset:0; background:#232326; font:inherit; }
.depth canvas { image-rendering:pixelated; }
.leaflet-container .leaflet-control-attribution { font-size:10px; }
#zoomcat { position:absolute; top:10px; right:54px; z-index:700; background:rgba(22,34,45,.92); color:#a8c8e0; border:1px solid #3d6b8e; border-radius:4px; font-size:11px; padding:6px 10px; cursor:pointer; box-shadow:0 2px 8px rgba(0,0,0,.4); }
#zoomcat:hover { color:#fff; border-color:#1CA3EC; }
.px-marker { border:2px solid #ffd400; border-radius:2px; box-shadow:0 0 0 1px #000,0 0 6px rgba(0,0,0,.7); }
#mini { position:absolute; left:50%; transform:translateX(-50%); bottom:10px; z-index:560; display:flex; align-items:center; gap:10px; background:rgba(22,34,45,.95); border:1px solid #3d6b8e; border-radius:12px; padding:7px 12px; width:min(460px,calc(100% - 20px)); }
body:not(.collapsed) #mini { display:none; }
#mini b { font-family:'Courier New',monospace; color:#fff; font-size:15px; white-space:nowrap; }
body.collapsed .leaflet-bottom { bottom:58px; } body.collapsed #rc { bottom:98px; }

/* rating-curve inset */
#rc { position:absolute; left:10px; bottom:56px; z-index:750; width:595px; max-width:calc(100% - 20px); background:rgba(30,30,30,.94); border:1px solid #3d6b8e; border-radius:6px; box-shadow:0 6px 24px rgba(0,0,0,.5); }
#rc-head { display:flex; align-items:center; gap:12px; padding:10px 12px 9px 18px; border-bottom:1px solid #2a2a3a; }
#rc-head .t { font-size:18px; font-weight:600; color:#fff; flex:1; min-width:0; }
#rc-head .t span { display:block; font-family:'Courier New',monospace; font-size:13px; font-weight:400; color:#8aa6bf; margin-top:3px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
#rc-log { display:flex; align-items:center; gap:6px; font-size:13px; color:#a8c8e0; cursor:pointer; user-select:none; }
#rc-log input { accent-color:#ffd400; width:14px; height:14px; }
#rc-close { width:36px; height:36px; border:1px solid transparent; border-radius:4px; background:transparent; color:#a8c8e0; font-size:26px; line-height:1; cursor:pointer; }
#rc-close:hover { background:rgba(255,255,255,.1); color:#fff; border-color:#3d6b8e; }
#rc svg { display:block; width:100%; height:auto; max-height:46vh; }
#rc .axis { stroke:#3d6b8e; } #rc .grid { stroke:#2a2a3a; }
#rc .tick { fill:#8aa6bf; font-size:10px; font-family:'Courier New',monospace; } #rc .alab { fill:#a8c8e0; font-size:10.5px; }
#rc .curve { fill:none; stroke:#1CA3EC; stroke-width:2; }
#rc .minline { stroke:#ffc23d; stroke-dasharray:4 3; opacity:.8; }
#rc .pt { fill:#16222d; stroke:#1CA3EC; stroke-width:1.6; }
#rc .pt.dry { stroke:#5d6b7a; } #rc .pt.u { stroke:#ff8c1a; stroke-dasharray:2 1.5; } #rc .pt.on { fill:#ffd400; stroke:#ffd400; }
#rc g[data-i] { cursor:pointer; } #rc g[data-i]:hover .pt:not(.on) { fill:#1CA3EC; } #rc .hit { fill:transparent; }
#rc-tip { padding:0 18px 12px; font-family:'Courier New',monospace; font-size:15px; color:#a8c8e0; min-height:29px; } #rc-tip b { color:#fff; }
button:focus-visible, input:focus-visible, select:focus-visible, summary:focus-visible { outline:2px solid #ffd400; outline-offset:2px; }
@media (max-width:900px) { #header p { display:none; } #brand { border:0; padding:0; font-size:clamp(17px,5vw,32px); } }
@media (max-width:700px) { #header { height:52px; } #title-bar { padding:0 12px; } #title-bar h2 { display:none; } #side { position:absolute; z-index:900; left:0; } #footer { padding:6px 12px; } #footer .copy { font-size:.75rem; } #footer .grant { font-size:.65rem; } }
</style>
</head>
<body>
<div id="header">
  <h1 id="brand"><span class="g">LISFLOOD2FIM</span> <span class="b">PMtile Viewer</span></h1>
  <p>Flood depth per rainfall intensity</p>
</div>
<div id="title-bar">
  <button id="side-toggle" aria-label="Show or hide the side panel" aria-expanded="true" title="Show / hide panel"><svg width="16" height="16" viewBox="0 0 16 16" stroke="currentColor" stroke-width="2"><path d="M2 4h12M2 8h12M2 12h12"/></svg></button>
  <h2>Inundation Depth Viewer</h2>
  <div id="active"></div>
</div>
<div id="app">
  <aside id="side">
    <div class="sec"><h3 class="label">Basemap</h3><div id="bases"></div></div>
    <div class="sec">
      <h3 class="label">Rainfall Intensity</h3>
      <div class="readout">
        <button class="play" aria-label="Play"></button>
        <div><div class="big"><span id="r-in"></span><small>in/hr</small></div><div class="subval"><span id="r-mm"></span> mm/hr</div></div>
      </div>
      <input class="lev" id="islider" type="range" min="0" step="1" aria-label="Rainfall intensity level">
      <div class="ticks-h" id="iticks"></div>
      <div class="steplabel">level <b id="r-step"></b> / <span id="r-total"></span> <span id="r-stab" class="unst"></span></div>
    </div>
    <div class="sec">
      <h3 class="label">Depth (ft)</h3>
      <div id="rampbar"></div>
      <div class="ticks-v"><b>0.0</b><span>2.5</span><span>5.0</span><span>7.5</span><b>10.0+</b></div>
      <div class="field"><div class="flabel"><label for="mindepth">Minimum shown depth</label><b><span id="r-min">0.1</span> ft</b></div>
        <input id="mindepth" type="range" min="0.1" max="5" step="0.1" value="0.1"></div>
      <div class="field"><div class="flabel"><label for="opacity">Opacity</label><b><span id="r-op">85</span>%</b></div>
        <input id="opacity" type="range" min="0" max="100" step="1" value="85"></div>
    </div>
    <details class="sec" open>
      <summary>Catchment</summary>
      <div class="dbody">
        <select id="cat" aria-label="Catchment"></select>
        <dl class="meta"><dt>Catchment</dt><dd id="m-id"></dd><dt>Intensities</dt><dd id="m-n"></dd><dt>Unstable runs</dt><dd id="m-u"></dd></dl>
      </div>
    </details>
    <details class="sec">
      <summary>FEMA flood zones</summary>
      <div class="dbody">
        <label class="chk"><input type="checkbox" id="nfhl-chk"><span class="nfhl-sw"></span><span>NFHL flood hazard zones</span></label>
        <div class="nfhl-legend off" id="nfhl-legend"><span><i style="border-color:#ff00ff"></i>1% (SFHA)</span><span><i class="fw"></i>floodway</span><span><i style="border-color:#ffa500;border-top-style:dashed"></i>0.2% / shaded X</span><span><i style="border-color:#ffeb3b;border-top-style:dotted"></i>D</span></div>
        <div class="note" id="nfhl-note"></div>
      </div>
    </details>
    <div id="telem"><div class="lab">Sampled depth</div><div id="t-depth" class="dry">move over the map</div><div id="t-ll"></div></div>
  </aside>
  <div id="mapwrap">
    <div id="map"></div>
    <button id="zoomcat">Zoom to catchment</button>
    <div id="mini"><button class="play" aria-label="Play"></button><b><span id="mini-in"></span> in/hr</b><input class="lev" type="range" min="0" step="1" aria-label="Rainfall intensity level"></div>
    <div id="rc" class="hidden" role="dialog" aria-label="Rating curve">
      <div id="rc-head"><div class="t">Rating curve<span id="rc-sub"></span></div>
        <label id="rc-log"><input type="checkbox" id="logx"> log x</label>
        <button id="rc-close" aria-label="Close rating curve" title="Close (Esc)">&times;</button></div>
      <svg id="rc-svg" viewBox="0 0 340 210"></svg>
      <div id="rc-tip"></div>
    </div>
  </div>
</div>
<div id="footer">
  <a href="https://cwe.engr.utexas.edu/" target="_blank" rel="noopener"><img src="https://wilcoflood.org/images/cwe_logo.png" alt="Center for Water and the Environment" onerror="this.parentNode.remove()"></a>
  <span class="copy">&copy; 2026 &mdash; Developed by the <a href="https://cwe.engr.utexas.edu/" target="_blank" rel="noopener">Center for Water and the Environment</a>, The University of Texas at Austin
  <span class="grant">Developed in support of the National Weather Service (Research Project NA22NWS4320003 / A25-0366-S018)</span></span>
</div>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
  integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=" crossorigin=""></script>
<script>
const $ = id => document.getElementById(id);
const all = q => document.querySelectorAll(q);
const FT = 3.280839895, MAX_FT = 10;
const RAMP = [[0,'#eaf7fb'],[.14,'#a9e0ef'],[.34,'#57b8e0'],[.55,'#2f7fc4'],[.76,'#2b4ea0'],[1,'#22246e']];
let cat, layer, map, level = 0, minFt = 0.1, rc = null, marker = null, ptSeq = 0, hoverSeq = 0, lastLL = null, playTimer = null;

const LUT = (() => {
  const c = document.createElement('canvas'); c.width = 256; c.height = 1;
  const g = c.getContext('2d'), gr = g.createLinearGradient(0, 0, 256, 0);
  RAMP.forEach(s => gr.addColorStop(s[0], s[1]));
  g.fillStyle = gr; g.fillRect(0, 0, 256, 1);
  return g.getImageData(0, 0, 256, 1).data;
})();

// ---- tiles -> depth in meters; null = whole tile dry ----
const cache = new Map();
function loadDepth(name, z, x, y) {
  const key = name + '/' + z + '/' + x + '/' + y;
  let p = cache.get(key);
  if (p) { cache.delete(key); cache.set(key, p); return p; }
  p = (async () => {
    const r = await fetch('/tiles/' + encodeURIComponent(name) + '/' + z + '/' + x + '/' + y + '.png');
    if (r.status === 204) return null;
    if (!r.ok) throw new Error('tile ' + r.status);
    const bmp = await createImageBitmap(await r.blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
    const c = document.createElement('canvas'); c.width = c.height = 256;
    const g = c.getContext('2d', { willReadFrequently: true });
    g.drawImage(bmp, 0, 0);
    const d = g.getImageData(0, 0, 256, 256).data, out = new Float32Array(65536);
    for (let i = 0, j = 0; i < 65536; i++, j += 4)
      out[i] = d[j + 3] ? d[j] * 256 + d[j + 1] + d[j + 2] / 256 - 32768 : 0;
    return out;
  })();
  p.catch(() => cache.delete(key));
  cache.set(key, p);
  if (cache.size > 400) cache.delete(cache.keys().next().value);
  return p;
}

function paint(cv, depth) {
  const g = cv.getContext('2d');
  if (!depth) { g.clearRect(0, 0, 256, 256); return; }
  const im = g.createImageData(256, 256), o = im.data, minM = minFt / FT, k0 = 255 * FT / MAX_FT;
  for (let i = 0, j = 0; i < 65536; i++, j += 4) {
    const v = depth[i];
    if (v <= 0 || v < minM) continue;
    const k = Math.min(255, Math.round(v * k0)) * 4;
    o[j] = LUT[k]; o[j + 1] = LUT[k + 1]; o[j + 2] = LUT[k + 2]; o[j + 3] = 255;
  }
  g.putImageData(im, 0, 0);
}

const DepthLayer = L.GridLayer.extend({
  createTile(co, done) {
    const cv = document.createElement('canvas'); cv.width = cv.height = 256;
    this.fill(cv, co).then(() => done(null, cv), e => done(e, cv));
    return cv;
  },
  async fill(cv, co) {
    const tok = cv.tok = (cv.tok || 0) + 1;
    const d = await loadDepth(cat.layers[level].name, co.z, co.x, co.y);
    if (cv.tok === tok) paint(cv, d);      // ignore a slower, older request
  },
  repaint() { for (const t of Object.values(this._tiles)) this.fill(t.el, t.coords).catch(() => {}); }
});

// depth (ft) at a point, always from the most detailed zoom
async function depthAt(ll, i) {
  const z = cat.max_zoom, p = map.project(ll, z), x = Math.floor(p.x / 256), y = Math.floor(p.y / 256), b = cat.bounds;
  if (ll.lng < b[0] || ll.lng > b[2] || ll.lat < b[1] || ll.lat > b[3]) return 0;
  const d = await loadDepth(cat.layers[i].name, z, x, y);
  return d ? d[Math.floor(p.y - y * 256) * 256 + Math.floor(p.x - x * 256)] * FT : 0;
}

// ---- FEMA NFHL flood hazard zones: live ArcGIS map export, layer 28 ----
// Outlines over the depth grid. Unshaded Zone X (minimal hazard) is not requested.
const NFHL_URL = 'https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/export', NFHL_MINZ = 10;
const NFHL_LAYERS = (() => {
  const ln = (color, width, style) => ({ type: 'esriSLS', style: style || 'esriSLSSolid', color, width });
  const sym = (style, color, outline) => ({ type: 'simple', symbol: { type: 'esriSFS', style, color, outline } });
  const hollow = o => sym('esriSFSNull', [0, 0, 0, 0], o);
  // minScale / maxScale 0 lifts the service's 1:36k limit
  const lyr = (id, where, renderer) => ({ id, source: { type: 'mapLayer', mapLayerId: 28 }, definitionExpression: where, minScale: 0, maxScale: 0, drawingInfo: { renderer, showLabels: false } });
  return JSON.stringify([
    lyr(101, "SFHA_TF = 'T'", hollow(ln([255, 0, 255, 255], 2.5))),
    lyr(102, "FLD_ZONE = 'X' AND ZONE_SUBTY IS NOT NULL AND ZONE_SUBTY <> 'AREA OF MINIMAL FLOOD HAZARD'", hollow(ln([255, 165, 0, 255], 2, 'esriSLSDash'))),
    lyr(103, "FLD_ZONE = 'D'", hollow(ln([255, 235, 59, 255], 2, 'esriSLSDot'))),
    lyr(104, "ZONE_SUBTY LIKE '%FLOODWAY%'", sym('esriSFSForwardDiagonal', [255, 59, 48, 255], ln([255, 59, 48, 255], 1)))]);
})();
const NfhlLayer = L.TileLayer.extend({
  getTileUrl(co) {
    const w = 40075016.685578488 / 2 ** co.z * (this.getTileSize().x / 256), h = 20037508.342789244;
    const box = [co.x * w - h, h - (co.y + 1) * w, (co.x + 1) * w - h, h - co.y * w];
    return NFHL_URL + '?' + new URLSearchParams({ bbox: box.join(','), bboxSR: 3857, imageSR: 3857, size: '512,512', format: 'png32', transparent: true, dynamicLayers: NFHL_LAYERS, f: 'image' });
  }
});
let nfhl = null, nfhlBad = false;
function nfhlNote() {
  const on = $('nfhl-chk').checked, far = on && map.getZoom() < NFHL_MINZ;
  $('nfhl-note').textContent = far ? 'Zoom in to see flood zones.' : on && nfhlBad ? 'FEMA\u2019s map service is not responding for some of this view. Pan or zoom to retry.'
    : 'Unshaded Zone X (minimal hazard) not shown. Source: FEMA National Flood Hazard Layer.';
  $('nfhl-note').classList.toggle('warn', far || (on && nfhlBad));
}
function toggleNfhl(on) {
  if (!nfhl) {
    nfhl = new NfhlLayer('', { tileSize: 512, minZoom: NFHL_MINZ, maxZoom: 21, zIndex: 20, noWrap: true, updateWhenZooming: false, attribution: 'FEMA NFHL' });
    nfhl.on('loading', () => { nfhlBad = false; nfhlNote(); });
    nfhl.on('tileerror', () => { nfhlBad = true; nfhlNote(); });
  }
  if (on) nfhl.addTo(map); else nfhl.remove();
  $('nfhl-legend').classList.toggle('off', !on); nfhlNote();
}

// ---- rating curve ----
const RC_TIP = 'Click a point to load that intensity';
function niceStep(range, target) { const raw = range / target, p = 10 ** Math.floor(Math.log10(raw)), m = raw / p; return (m < 1.5 ? 1 : m < 3 ? 2 : m < 7 ? 5 : 10) * p; }
function svgEl(tag, a, parent, txt) { const n = document.createElementNS('http://www.w3.org/2000/svg', tag); for (const k in a) n.setAttribute(k, a[k]); if (txt != null) n.textContent = txt; parent.appendChild(n); return n; }

function drawRating() {
  if (!rc) return;
  const svg = $('rc-svg'); svg.textContent = ''; $('rc-tip').textContent = RC_TIP;
  const W = 340, H = 210, l = 46, r = 14, t = 12, b = 38, pw = W - l - r, ph = H - t - b, xs = cat.layers.map(d => d.in_hr), dep = rc.depths;
  const xmin = Math.max(Math.min(...xs), 0.001), xmax0 = Math.max(...xs, 0.01);
  let sx, xt = [];
  if ($('logx').checked) {
    const lo = Math.log(xmin), hi = Math.log(xmax0); sx = v => l + (Math.log(Math.max(v, xmin)) - lo) / (hi - lo || 1) * pw;
    for (let e = -3; e <= 3; e++) for (const m of [1, 2, 5]) { const v = m * 10 ** e; if (v >= xmin * 0.999 && v <= xmax0 * 1.001) xt.push(v); }
  } else {
    const s = niceStep(xmax0, 5), xm = Math.ceil(xmax0 / s - 1e-9) * s; sx = v => l + v / xm * pw;
    for (let v = 0; v <= xm + 1e-9; v += s) xt.push(v);
  }
  const dmax = Math.max(...dep, minFt, 0.5), ys = niceStep(dmax, 4), ymax = Math.ceil(dmax / ys - 1e-9) * ys, sy = d => t + ph - d / ymax * ph;
  for (let v = 0; v <= ymax + 1e-9; v += ys) { svgEl('line', { x1: l, x2: l + pw, y1: sy(v), y2: sy(v), class: 'grid' }, svg); svgEl('text', { x: l - 6, y: sy(v) + 3.5, 'text-anchor': 'end', class: 'tick' }, svg, v.toFixed(ys < 1 ? 1 : 0)); }
  xt.forEach(v => { svgEl('line', { x1: sx(v), x2: sx(v), y1: t, y2: t + ph, class: 'grid' }, svg); svgEl('text', { x: sx(v), y: t + ph + 13, 'text-anchor': 'middle', class: 'tick' }, svg, +v.toPrecision(2)); });
  svgEl('line', { x1: l, x2: l, y1: t, y2: t + ph, class: 'axis' }, svg); svgEl('line', { x1: l, x2: l + pw, y1: t + ph, y2: t + ph, class: 'axis' }, svg);
  svgEl('text', { x: 12, y: t + ph / 2, 'text-anchor': 'middle', class: 'alab', transform: `rotate(-90 12 ${t + ph / 2})` }, svg, 'Depth (ft)');
  svgEl('text', { x: l + pw / 2, y: H - 6, 'text-anchor': 'middle', class: 'alab' }, svg, 'Rainfall intensity (in/hr)');
  svgEl('line', { x1: l, x2: l + pw, y1: sy(minFt), y2: sy(minFt), class: 'minline' }, svg);
  svgEl('polyline', { points: xs.map((v, i) => sx(v).toFixed(1) + ',' + sy(dep[i]).toFixed(1)).join(' '), class: 'curve' }, svg);
  xs.forEach((v, i) => {
    const g = svgEl('g', { 'data-i': i }, svg), c = { cx: sx(v), cy: sy(dep[i]) }, un = cat.layers[i].stable === 0;
    svgEl('circle', { ...c, r: 4.2, class: 'pt' + (dep[i] > 0 ? '' : ' dry') + (un ? ' u' : '') + (i === level ? ' on' : '') }, g);
    svgEl('circle', { ...c, r: 10, class: 'hit' }, g);
    g.onmouseenter = () => { $('rc-tip').innerHTML = `<b>${v.toFixed(2)}</b> in/hr &middot; <b>${dep[i].toFixed(1)}</b> ft${dep[i] > 0 ? '' : ' (dry)'}${un ? ' &middot; <span class="unst">unstable</span>' : ''}`; };
    g.onmouseleave = () => { $('rc-tip').textContent = RC_TIP; };
    g.onclick = () => { stopPlay(); setLevel(i); };
  });
}
function closeRating() { ptSeq++; rc = null; $('rc').classList.add('hidden'); if (marker) { marker.remove(); marker = null; } }
async function pickPoint(ll) {
  closeRating();
  const seq = ptSeq;
  marker = L.marker(ll, { interactive: false, keyboard: false, icon: L.divIcon({ className: 'px-marker', iconSize: [14, 14] }) }).addTo(map);
  try {
    const d = await Promise.all(cat.layers.map((_, i) => depthAt(ll, i)));
    if (seq !== ptSeq) return;
    $('rc-sub').textContent = ll.lat.toFixed(5) + ', ' + ll.lng.toFixed(5) + ' \u00b7 ' + cat.id;
    rc = { depths: d }; $('rc').classList.remove('hidden');
    drawRating();
    if (!d.some(v => v > 0)) $('rc-tip').textContent = 'Dry at every intensity';
  } catch (e) { if (seq === ptSeq) { closeRating(); showDepth('tiles not available \u2014 is view_pmtiles.py running?'); } }
}

// ---- controls ----
const ICO = { play: 'M4 2.5v11l9-5.5z', pause: 'M4 3h3.2v10H4zM8.8 3H12v10H8.8z' };
function playIcon(on) { all('.play').forEach(b => { b.innerHTML = `<svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor"><path d="${on ? ICO.pause : ICO.play}"/></svg>`; b.setAttribute('aria-label', on ? 'Pause' : 'Play'); }); }
function stopPlay() { clearInterval(playTimer); playTimer = null; playIcon(false); }
function togglePlay() { if (playTimer) return stopPlay(); playIcon(true); playTimer = setInterval(() => setLevel(level + 1), 900); }

function showDepth(v) {
  const wet = typeof v === 'number' && v > 0;
  $('t-depth').className = wet ? '' : 'dry';
  $('t-depth').textContent = wet ? v.toFixed(2) + ' ft' : typeof v === 'string' ? v : 'dry';
}
async function hover() {
  const seq = ++hoverSeq;
  if (!lastLL) { $('t-ll').textContent = ''; return showDepth('move over the map'); }
  $('t-ll').textContent = lastLL.lat.toFixed(5) + ', ' + lastLL.lng.toFixed(5);
  try { const d = await depthAt(lastLL, level); if (seq === hoverSeq) showDepth(d); } catch (e) {}
}

function setLevel(i) {
  const n = cat.layers.length; level = ((i % n) + n) % n;
  const d = cat.layers[level], inhr = d.in_hr.toFixed(2);
  all('.lev').forEach(s => { s.value = level; s.setAttribute('aria-valuetext', inhr + ' inches per hour'); });
  $('r-in').textContent = $('mini-in').textContent = inhr;
  $('r-mm').textContent = (d.in_hr * 25.4).toFixed(1);
  $('r-step').textContent = level + 1; $('r-total').textContent = n;
  $('r-stab').textContent = d.stable === 0 ? 'unstable' : '';
  [...$('iticks').children].forEach((t, k) => t.classList.toggle('on', k === level));
  $('active').textContent = cat.id + ' \u00b7 ';
  $('active').append(Object.assign(document.createElement('strong'), { textContent: inhr + ' in/hr' }));
  if (layer) layer.repaint();
  drawRating(); hover();
}

function fit() { const b = cat.bounds; map.fitBounds([[b[1], b[0]], [b[3], b[2]]], { padding: [20, 20] }); }

function setCatchment(c) {
  stopPlay(); closeRating();
  if (layer) { layer.remove(); layer = null; }
  cat = c;
  const nu = c.layers.filter(d => d.stable === 0).length;
  $('m-id').textContent = c.id; $('m-n').textContent = c.layers.length; $('m-u').textContent = nu; $('m-u').className = nu ? 'unst' : '';
  $('iticks').replaceChildren(...c.layers.map(d => Object.assign(document.createElement('i'), { className: d.stable === 0 ? 'u' : '' })));
  all('.lev').forEach(s => s.max = c.layers.length - 1);
  setLevel(Math.floor(c.layers.length / 2));
  fit();
  const b = c.bounds;
  layer = new DepthLayer({ className: 'depth', opacity: $('opacity').value / 100, minNativeZoom: c.min_zoom, maxNativeZoom: c.max_zoom,
    maxZoom: 21, noWrap: true, zIndex: 10, bounds: [[b[1], b[0]], [b[3], b[2]]] }).addTo(map);
}

function setSide(open) {
  document.body.classList.toggle('collapsed', !open); $('side-toggle').setAttribute('aria-expanded', open);
  setTimeout(() => map.invalidateSize(), 250);
}

(async () => {
  playIcon(false);
  $('rampbar').style.background = 'linear-gradient(to right,' + RAMP.map(s => s[1] + ' ' + s[0] * 100 + '%').join(',') + ')';
  const cats = await (await fetch('/catalog')).json();
  if (innerWidth <= 700) document.body.classList.add('collapsed');
  map = L.map('map', { maxZoom: 21, zoomControl: false, keyboard: false });
  L.control.zoom({ position: 'topright' }).addTo(map); L.control.scale().addTo(map);
  const esri = n => L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/' + n + '/MapServer/tile/{z}/{y}/{x}', { maxZoom: 21, maxNativeZoom: 16, attribution: '&copy; Esri' });
  const goog = t => L.tileLayer('https://mt{s}.google.com/vt/lyrs=' + t + '&x={x}&y={y}&z={z}', { subdomains: '0123', maxZoom: 21, attribution: '&copy; Google' });
  const bases = { 'ESRI Dark': esri('World_Dark_Gray_Base'), 'Grayscale': esri('World_Light_Gray_Base'), 'Google Aerial': goog('s'), 'Google Maps': goog('m'), 'Google Hybrid': goog('y') };
  let base = bases['ESRI Dark'].addTo(map);
  for (const n in bases) {
    const bt = Object.assign(document.createElement('button'), { className: 'bm-btn' + (bases[n] === base ? ' active' : ''), textContent: n });
    bt.onclick = () => { base.remove(); base = bases[n].addTo(map); all('.bm-btn').forEach(q => q.classList.toggle('active', q === bt)); };
    $('bases').append(bt);
  }
  cats.forEach((c, i) => $('cat').add(new Option(c.id, i)));
  $('cat').classList.toggle('hidden', cats.length < 2);
  $('cat').onchange = e => setCatchment(cats[e.target.value]);
  all('.lev').forEach(s => s.oninput = () => { stopPlay(); setLevel(+s.value); });
  all('.play').forEach(b => b.onclick = togglePlay);
  $('mindepth').oninput = e => { minFt = +e.target.value; $('r-min').textContent = minFt.toFixed(1); layer.repaint(); drawRating(); };
  $('opacity').oninput = e => { $('r-op').textContent = e.target.value; layer.setOpacity(e.target.value / 100); };
  $('nfhl-chk').onchange = e => toggleNfhl(e.target.checked);
  $('logx').onchange = drawRating; $('rc-close').onclick = closeRating; $('zoomcat').onclick = fit;
  $('side-toggle').onclick = () => setSide(document.body.classList.contains('collapsed'));
  addEventListener('keydown', e => {
    if (e.key === 'Escape') return closeRating();
    if (/INPUT|SELECT/.test(e.target.tagName)) return;
    if (e.key === 'ArrowRight') { stopPlay(); setLevel(level + 1); } else if (e.key === 'ArrowLeft') { stopPlay(); setLevel(level - 1); }
  });
  map.on('mousemove', e => { lastLL = e.latlng; hover(); });
  map.on('mouseout', () => { lastLL = null; hover(); });
  map.on('click', e => pickPoint(e.latlng));
  setCatchment(cats[0]);
  map.on('zoomend', nfhlNote); nfhlNote();
})();
</script>
</body>
</html>
'''


# --------------------------------------------------
def fn_find_pmtiles(str_folder):
    # *.pmtiles in the folder, else in every <catchment>/06_pmtiles below it
    str_root = glob.escape(str_folder)
    list_paths = glob.glob(os.path.join(str_root, '*.pmtiles'))
    if not list_paths:
        list_paths = glob.glob(os.path.join(str_root, '06_pmtiles', '*.pmtiles'))
    if not list_paths:
        list_paths = glob.glob(os.path.join(str_root, '*', '06_pmtiles', '*.pmtiles'))
    return sorted(list_paths)
# --------------------------------------------------


# --------------------------------------------------
def fn_open_catalog(list_paths):
    # Returns {name: Reader} and the list of catchments for the page.  All of
    # it is read from the PMTiles headers / metadata.
    dict_readers = {}
    dict_cats = {}

    for str_path in list_paths:
        str_name = os.path.splitext(os.path.basename(str_path))[0]
        try:
            with open(str_path, 'rb') as file_in:
                reader = Reader(MmapSource(file_in))    # the map outlives the file handle
            dict_head = reader.header()
            dict_meta = reader.metadata()
        except Exception as exc:
            print(f" -- WARNING: skipped {str_path} ({type(exc).__name__}: {exc})")
            continue

        flt_inhr = dict_meta.get('intensity_in_hr')
        if flt_inhr is None:
            match = re.search(r'_(\d+(?:\.\d+)?)inhr$', str_name)
            if not match:
                print(f" -- WARNING: skipped {str_path} (no rainfall intensity)")
                continue
            flt_inhr = float(match.group(1))

        str_cat = str(dict_meta.get('catchment_id') or dict_meta.get('huc12')
                      or re.sub(r'^depth_|_i\d+_[\d.]+inhr$', '', str_name))
        list_b = [dict_head[k] / 1e7 for k in ('min_lon_e7', 'min_lat_e7', 'max_lon_e7', 'max_lat_e7')]

        dict_cat = dict_cats.setdefault(str_cat, {'id': str_cat, 'bounds': list_b,
                                                  'min_zoom': dict_head['min_zoom'],
                                                  'max_zoom': dict_head['max_zoom'], 'layers': []})
        dict_cat['bounds'] = [min(dict_cat['bounds'][0], list_b[0]), min(dict_cat['bounds'][1], list_b[1]),
                              max(dict_cat['bounds'][2], list_b[2]), max(dict_cat['bounds'][3], list_b[3])]
        dict_cat['layers'].append({'name': str_name, 'in_hr': float(flt_inhr),
                                   'stable': dict_meta.get('stable_flag', -1)})
        dict_readers[str_name] = reader

    for dict_cat in dict_cats.values():
        dict_cat['layers'].sort(key=lambda d: d['in_hr'])
    return dict_readers, [dict_cats[k] for k in sorted(dict_cats)]
# --------------------------------------------------


# --------------------------------------------------
def fn_make_handler(dict_readers, list_cats):

    regex_tile = re.compile(r'^/tiles/([^/]+)/(\d{1,2})/(\d+)/(\d+)\.png$')
    bytes_page = STR_PAGE.encode('utf-8')
    bytes_catalog = json.dumps(list_cats).encode('utf-8')

    class ViewHandler(BaseHTTPRequestHandler):

        def fn_send(self, int_code, str_type='text/plain', bytes_body=b''):
            self.send_response(int_code)
            if int_code != 204:
                self.send_header('Content-Type', str_type)
                self.send_header('Content-Length', str(len(bytes_body)))
            self.send_header('Cache-Control', 'no-store')    # a re-run keeps the same file names
            self.end_headers()
            self.wfile.write(bytes_body)

        def do_GET(self):
            str_path = self.path.split('?')[0]
            if str_path in ('/', '/index.html'):
                return self.fn_send(200, 'text/html; charset=utf-8', bytes_page)
            if str_path == '/catalog':
                return self.fn_send(200, 'application/json', bytes_catalog)

            match = regex_tile.match(str_path)
            reader = dict_readers.get(unquote(match.group(1))) if match else None
            if reader is None:
                return self.fn_send(404, bytes_body=b'not found')

            int_z, int_x, int_y = (int(match.group(i)) for i in (2, 3, 4))
            if int_z > 26 or int_x >= 2 ** int_z or int_y >= 2 ** int_z:
                return self.fn_send(404, bytes_body=b'not found')
            bytes_tile = reader.get(int_z, int_x, int_y)
            if bytes_tile is None:
                return self.fn_send(204)    # dry tiles are not stored
            self.fn_send(200, 'image/png', bytes_tile)

        def log_message(self, format, *args):
            pass    # quiet; one line per tile is too much

    return ViewHandler
# --------------------------------------------------


class ViewServer(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows, address reuse lets two programs share one port silently
    allow_reuse_address = os.name != 'nt'

    def handle_error(self, request, client_address):
        # the browser drops tile requests it no longer needs
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='========= VIEW PMTILES IN A BROWSER MAP =========')

    parser.add_argument('-i',
                        dest = "str_folder",
                        help=r'REQUIRED: 06_pmtiles folder, or the output root holding many catchments',
                        required=True,
                        metavar='DIR')

    parser.add_argument('-p',
                        dest = "int_port",
                        help=r'OPTIONAL: port Default: 8080',
                        required=False,
                        default=8080,
                        type=int)

    parser.add_argument('-n',
                        dest = "b_no_browser",
                        help=r'OPTIONAL: do not open the browser',
                        action='store_true')

    args = vars(parser.parse_args())

    dict_readers, list_cats = fn_open_catalog(fn_find_pmtiles(args['str_folder']))
    if not list_cats:
        sys.exit(f"No usable .pmtiles found in {args['str_folder']}")

    try:
        server = ViewServer(('127.0.0.1', args['int_port']), fn_make_handler(dict_readers, list_cats))
    except OSError as exc:
        sys.exit(f"Could not use port {args['int_port']} ({exc}). Try another, e.g. -p {args['int_port'] + 1}")

    str_url = f"http://localhost:{args['int_port']}/"
    print(f" -- {len(list_cats)} catchment(s), {len(dict_readers)} intensity layer(s)")
    print(f" -- Viewer: {str_url}")
    print(f" -- XYZ tiles for QGIS: {str_url}tiles/<file name without .pmtiles>/{{z}}/{{x}}/{{y}}.png")
    print(" -- Ctrl+C to stop")

    if not args['b_no_browser']:
        threading.Timer(0.5, webbrowser.open, [str_url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
