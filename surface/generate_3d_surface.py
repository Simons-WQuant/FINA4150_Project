"""Generate a self-contained interactive 3D volatility surface viewer."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np

from ssvi_surface import build_surface as build_ssvi
from vol_surface import DEFAULT_INPUT, METHODS, build_surface


HTML_TEMPLATE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SPX Volatility Surface 3D</title>
<style>
:root{color-scheme:dark;font-family:Inter,Segoe UI,Arial,sans-serif;background:#0b1220;color:#e5eefb}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 50% -10%,#1c3153 0,#0b1220 58%);min-height:100vh}
header{padding:22px 28px 8px;max-width:1400px;margin:auto}h1{font-size:22px;margin:0 0 6px;letter-spacing:.2px}header p{color:#9db0ca;margin:0;font-size:13px}
.layout{max-width:1400px;margin:0 auto;padding:14px 22px 24px;display:grid;grid-template-columns:minmax(0,1fr) 260px;gap:16px}
.card{background:#101b2d;border:1px solid #263854;border-radius:14px;box-shadow:0 16px 50px #0005;overflow:hidden}.chart{position:relative;min-height:610px}
canvas{width:100%;height:610px;display:block;touch-action:none;cursor:grab}canvas:active{cursor:grabbing}
.controls{padding:18px}.controls h2{font-size:14px;margin:0 0 16px}.controls label{display:block;color:#a9bbd3;font-size:12px;margin:14px 0 6px}
select,button{background:#172640;color:#e5eefb;border:1px solid #344b6c;border-radius:8px;padding:10px 11px;font:inherit;width:100%}
button{cursor:pointer;margin-top:14px}button:hover,select:hover{border-color:#6ba5ff}.hint{font-size:12px;color:#91a5c1;line-height:1.55;margin-top:18px}
.pill{display:inline-block;border:1px solid #345074;border-radius:20px;padding:5px 9px;font-size:11px;color:#aecdff;margin-top:12px}
.footer{max-width:1400px;margin:-8px auto 0;padding:0 24px 20px;color:#7186a3;font-size:11px}
@media(max-width:850px){.layout{grid-template-columns:1fr;padding:12px}.chart{min-height:480px}canvas{height:480px}.controls{display:grid;grid-template-columns:1fr 1fr;gap:0 12px}.controls h2,.hint,.pill,button{grid-column:1/-1}}
</style></head><body>
<header><h1>SPX Volatility Surface</h1><p id="subtitle">Interactive 3D view · drag to rotate · scroll to zoom</p></header>
<main class="layout"><section class="card chart"><canvas id="surface"></canvas></section>
<aside class="card controls"><h2>Surface controls</h2>
<label for="method">Maturity interpolation</label><select id="method"><option value="ssvi">Constrained SSVI</option><option value="pchip">PCHIP</option><option value="cubic_spline">Cubic spline</option></select>
<label for="metric">Surface height</label><select id="metric"><option value="iv">Implied volatility</option><option value="lv">Local volatility</option></select>
<button id="reset">Reset view</button><div class="pill">Quote set: __QUOTE_SET__</div>
<p class="hint">The moneyness axis starts at 0 (at-the-money forward) and extends to 0.25, covering the upper barrier wing. Gray gaps mark invalid local variance.</p>
<p class="hint">This is a calibration diagnostic. Invalid local-vol regions must be resolved before Monte Carlo pricing. Check the comparison report for calendar and convexity results.</p></aside></main>
<div class="footer">Source quotes: __SOURCE__ · rate / dividend yield: __RATE__ / __DIVIDEND__</div>
<script>
const DATA=__DATA__;
const canvas=document.getElementById('surface'),ctx=canvas.getContext('2d');
const methodSel=document.getElementById('method'),metricSel=document.getElementById('metric');
let yaw=-0.72,pitch=0.88,zoom=1.0,drag=null;
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
function resize(){const dpr=window.devicePixelRatio||1,r=canvas.getBoundingClientRect();canvas.width=Math.round(r.width*dpr);canvas.height=Math.round(r.height*dpr);ctx.setTransform(dpr,0,0,dpr,0,0);draw()}
function project(x,y,z,w,h){
  const Y=y*Math.cos(yaw)-x*Math.sin(yaw),X=x*Math.cos(yaw)+y*Math.sin(yaw);
  const Z=z*Math.cos(pitch)-Y*Math.sin(pitch),V=z*Math.sin(pitch)+Y*Math.cos(pitch);
  const cam=4.6/zoom,scale=Math.min(w,h)*.86/(cam-V);
  return {x:w*.49+X*scale,y:h*.58-Z*scale,d:V};
}
function color(v,min,max){let q=clamp((v-min)/(max-min||1),0,1);let stops=[[37,99,235],[14,165,233],[34,197,94],[250,204,21],[249,115,22],[239,68,68]];let u=q*(stops.length-1),i=Math.min(stops.length-2,Math.floor(u)),f=u-i;let c=stops[i].map((a,j)=>Math.round(a*(1-f)+stops[i+1][j]*f));return `rgb(${c.join(',')})`}
function line(a,b,color='#8395ae',width=1){ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke()}
function draw(){
 const w=canvas.clientWidth,h=canvas.clientHeight;if(!w||!h)return;ctx.clearRect(0,0,w,h);
 const method=methodSel.value,metric=metricSel.value,grid=DATA[method][metric],ny=grid.values.length,nx=grid.values[0].length;
 const vals=grid.values.flat().filter(Number.isFinite),lo=metric==='iv'?0.12:0.10,hi=metric==='iv'?0.46:0.55;
 const zmin=Math.min(...vals),zmax=Math.max(...vals),zs=metric==='iv'?[0.12,0.46]:[0.10,0.55];
 const point=(i,j)=>{const xx=-1+2*j/(nx-1),yy=-1+2*i/(ny-1),v=grid.values[i][j];return {p:project(xx,yy,Number.isFinite(v)?(v-zs[0])/(zs[1]-zs[0])*1.15:NaN,w,h),v}};
 let faces=[];
 for(let i=0;i<ny-1;i++)for(let j=0;j<nx-1;j++){
  const a=point(i,j),b=point(i,j+1),c=point(i+1,j+1),d=point(i+1,j);
  for(const tri of [[a,b,c],[a,c,d]])if(tri.every(q=>Number.isFinite(q.v))){faces.push({tri,depth:tri.reduce((s,q)=>s+q.p.d,0)/3,value:tri.reduce((s,q)=>s+q.v,0)/3})}
 }
 faces.sort((a,b)=>a.depth-b.depth);
 for(const f of faces){ctx.beginPath();ctx.moveTo(f.tri[0].p.x,f.tri[0].p.y);ctx.lineTo(f.tri[1].p.x,f.tri[1].p.y);ctx.lineTo(f.tri[2].p.x,f.tri[2].p.y);ctx.closePath();ctx.fillStyle=color(f.value,zs[0],zs[1]);ctx.fill();ctx.strokeStyle='rgba(7,17,31,.22)';ctx.lineWidth=.45;ctx.stroke()}
 const origin=project(-1,-1,0,w,h),xend=project(1,-1,0,w,h),yend=project(-1,1,0,w,h),zend=project(-1,-1,1.18,w,h);
 line(origin,xend);line(origin,yend);line(origin,zend);
 ctx.fillStyle='#c4d2e5';ctx.font='12px Segoe UI,Arial';ctx.textAlign='center';ctx.fillText('Log-forward moneyness  y = ln(K/F)',(origin.x+xend.x)/2+18,(origin.y+xend.y)/2+24);
 ctx.fillText('Maturity  T (years)',(origin.x+yend.x)/2-8,(origin.y+yend.y)/2+22);
 ctx.save();ctx.translate(zend.x-15,zend.y);ctx.rotate(-pitch*.7);ctx.fillText(metric==='iv'?'Implied volatility':'Local volatility',0,0);ctx.restore();
 for(let k=0;k<=4;k++){let q=k/4,p=project(-1+2*q,-1,0,w,h);ctx.fillStyle='#8fa2bd';ctx.font='10px Segoe UI,Arial';ctx.fillText((q*.25).toFixed(2),p.x,p.y+14);let pt=project(-1,-1+2*q,0,w,h);ctx.fillText((q*DATA.maxT).toFixed(2),pt.x-14,pt.y+3)}
 ctx.fillStyle='#d7e3f3';ctx.fillText('0%',w-56,34);ctx.fillStyle='#f87171';ctx.fillRect(w-42,24,12,12);ctx.fillStyle='#d7e3f3';ctx.fillText(metric==='iv'?'Vol (%)':'Local vol (%)',w-70,54);
 ctx.fillStyle='#93a8c3';ctx.textAlign='left';ctx.fillText(`${method==='ssvi'?'SSVI':method==='pchip'?'PCHIP':'Cubic spline'} · ${ny} × ${nx} grid · drag to rotate`,16,h-16);
}
canvas.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY};canvas.setPointerCapture(e.pointerId)});
canvas.addEventListener('pointermove',e=>{if(!drag)return;let dx=e.clientX-drag.x,dy=e.clientY-drag.y;drag={x:e.clientX,y:e.clientY};yaw+=dx*.008;pitch=clamp(pitch+dy*.008,.18,1.42);draw()});
canvas.addEventListener('pointerup',()=>drag=null);canvas.addEventListener('pointercancel',()=>drag=null);
canvas.addEventListener('wheel',e=>{e.preventDefault();zoom=clamp(zoom*Math.exp(-e.deltaY*.001),.55,2.4);draw()},{passive:false});
methodSel.addEventListener('change',draw);metricSel.addEventListener('change',draw);
document.getElementById('reset').addEventListener('click',()=>{yaw=-.72;pitch=.88;zoom=1;draw()});window.addEventListener('resize',resize);resize();
</script></body></html>'''


def make_data(csv_path: Path) -> dict[str, object]:
    built: dict[str, object] = {}
    max_t = 0.0
    times = np.linspace(0.001, 0.504, 48)
    ys = np.linspace(0.0, 0.25, 64)
    tt, yy = np.meshgrid(times, ys, indexing="ij")
    for method in (*METHODS, "ssvi"):
        surface = build_ssvi(csv_path) if method == "ssvi" else build_surface(csv_path, method=method)
        max_t = surface.max_maturity
        tgrid = np.linspace(0.001, surface.max_maturity, len(times))
        tmesh, ymesh = np.meshgrid(tgrid, ys, indexing="ij")
        iv = np.asarray(surface.implied_vol(tmesh, ymesh))
        lv2 = np.asarray(surface.local_variance(tmesh, ymesh))
        lv = np.sqrt(np.where(np.isfinite(lv2) & (lv2 > 0), lv2, np.nan))
        built[method] = {"iv": {"values": np.round(iv, 6).tolist()},
                         "lv": {"values": [[None if not np.isfinite(v) else round(float(v), 6) for v in row] for row in lv]}}
    built["maxT"] = max_t
    built["rate"] = surface.rate
    built["dividend"] = surface.dividend
    return built


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("vol_surface_3d_current.html"))
    args = parser.parse_args()
    data = make_data(args.input)
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    html_text = HTML_TEMPLATE.replace("__DATA__", payload)
    html_text = html_text.replace("__QUOTE_SET__", html.escape(args.input.stem) + " · diagnostic")
    html_text = html_text.replace("__SOURCE__", html.escape(args.input.name))
    html_text = html_text.replace("__RATE__", f"{100*data['rate']:.4f}%")
    html_text = html_text.replace("__DIVIDEND__", f"{100*data['dividend']:.4f}%")
    args.output.write_text(html_text, encoding="utf-8")
    print(f"Wrote interactive 3D surface: {args.output.resolve()}")


if __name__ == "__main__":
    main()

