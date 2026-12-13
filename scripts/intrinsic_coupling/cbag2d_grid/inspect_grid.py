# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Create an offline, dependency-free inspector for matched direct pulls."""

from __future__ import annotations

import json
from pathlib import Path


def write_inspector(out: Path, rows: list[dict], calibration: list[dict], evaluation: list[dict]) -> None:
    """Write explore.html, keeping the three experimental cohorts separate."""
    datasets = []
    for trial_rows in (rows, calibration, evaluation):
        group = []
        for r in trial_rows:
            group.append([
                int(r["x"]),
                int(r["z"]),
                r["level"],
                int(r["seed"]),
                str(r["outcome"]),
                None if r.get("fz") is None else float(r["fz"]),
                str(r.get("id", "")),
            ])
        datasets.append(group)
    payload = json.dumps(datasets, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    document = _HTML
    if not calibration:
        start, end = document.index("<nav "), document.index("</nav>") + 6
        document = document[:start] + document[end:]
    if not (calibration or evaluation):
        document = document.replace("各批次使用不同的场景布局，分开统计。", "")
    (out / "explore.html").write_text(document.replace("##TRIAL_DATA##", payload), encoding="utf-8")


_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>CBAG · 柠檬抓取位置图</title>
<style>
*{box-sizing:border-box}
:root{--ink:#163635;--sub:#526a6e;--line:#dce6e3;--green:#006c5a;--soft:#eaf5ef}
body{margin:0;background:#f4f7f5;color:var(--ink);
    font:15px/1.6 system-ui,"PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif;
    font-variant-numeric:tabular-nums}
main{max-width:1210px;margin:0 auto;padding:24px 30px}
header,.title,nav,.summary,.key,.key span,.result,.case-head,.example,.ref .line{display:flex;align-items:center}
header,.summary,.case-head{justify-content:space-between;gap:12px}
.title{gap:14px}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(21px,2.1vw,29px);letter-spacing:.02em;line-height:1.26}
.title p{font-size:14px;color:var(--sub);margin-top:5px}
nav{background:#e3ece8;padding:4px;border-radius:10px;gap:4px;flex-shrink:0}
button{border:0;border-radius:7px;background:transparent;
    cursor:pointer;font:inherit;color:var(--sub);font-weight:600;padding:8px 16px;white-space:nowrap}
button[aria-pressed="true"]{color:white;background:var(--green)}
button:not([aria-pressed="true"]):hover{background:#f8fffc;color:var(--green)}
button:focus-visible{outline:3px solid #ca9307;outline-offset:2px}
section{display:grid;grid-template-columns:minmax(0,1.45fr) minmax(345px,1fr);
    align-items:start;gap:18px;margin-top:20px}
article,.case,.guide{border:1px solid var(--line);border-radius:16px;background:#fff}
article{padding:16px 21px 15px}
h2{font-size:19px;line-height:1.45}
.summary div{color:var(--sub);font-size:14px;text-align:right}
.summary b{color:var(--green)}
.key{gap:3px 18px;flex-wrap:wrap;font-size:14px;margin-top:10px}
.key span,.result{gap:5px;white-space:nowrap}
.mark{width:16px;height:16px;display:inline-block;vertical-align:-2px;flex-shrink:0}
#map{width:100%;display:block;max-height:calc(100svh - 278px);
    min-height:420px;margin:6px auto 0;touch-action:manipulation}
#map text{fill:var(--sub);font-weight:500;font-size:16px}
#map text.axis{font-size:17px;fill:var(--ink);font-weight:650}
#map text.pending{font-size:14px;fill:#416D91}
#map text.active{font-weight:800;fill:#005d4d}
.cell{cursor:pointer;outline:0}
.cell .outline{fill:white;stroke-width:2.9;stroke:transparent}
.cell:hover .outline,.cell:focus-visible .outline{stroke:#b98205;fill:#fffbe9}
.cell[aria-pressed=true] .outline{stroke:var(--ink);fill:#f3f9f7}
.gridhelp{font-size:13px;line-height:1.75;color:var(--sub);border-top:1px solid var(--line);padding-top:10px}
aside{display:grid;gap:14px}
.case,.guide{padding:19px 22px}
.case-head span{font-size:13px;white-space:nowrap;color:var(--sub)}
#coord{font-size:21px;font-weight:750;letter-spacing:.01em}
#pose{color:var(--sub);font-size:14px;margin-top:5px}
#score{margin:14px 0 10px;border-top:1px solid var(--line);padding-top:12px}
#score b{font-size:20px;color:var(--green)}
#score p{color:var(--sub);font-size:14px;margin-top:3px}
table{width:100%;border-collapse:collapse;text-align:left;font-size:14px;margin-top:10px}
th,td{padding:8px 5px;border-bottom:1px solid #e8efec}
th{color:var(--sub);font-weight:550;background:#f5f8f7}
th:last-child,td:last-child{text-align:right}
.help{color:var(--sub);font-size:13px;line-height:1.6;margin-top:11px}
.guide{background:#f9fcfa}
h3{font-size:16px}
.example{margin-top:10px;gap:7px;flex-wrap:wrap}
.example button{border:1px solid #b6d6c9;background:white;color:var(--green);flex-grow:1;font-size:14px;padding:7px}
.example button[aria-pressed="true"]{color:white;background:var(--green)}
.guide p,.ref p{font-size:14px;color:var(--sub);margin-top:8px}
.ref{border-left:3px solid #cf9c26;padding:7px 0 8px 12px;margin-top:14px}
footer{font-size:13px;color:var(--sub);margin:11px 2px}
@media(max-width:900px){main{padding:18px 14px}
header{flex-wrap:wrap}
section{grid-template-columns:1fr;max-width:730px;margin:14px auto 0}
aside{display:grid;grid-template-columns:1fr 1fr}
#map{min-height:0;max-height:620px}
.case,.guide,article{padding:16px}
.title svg{width:44px}}
@media(max-width:630px){aside{grid-template-columns:1fr}
nav{width:100%}
nav button{flex:1;padding:7px 2px}
main{padding:14px 9px}
section{gap:10px}
.summary{align-items:start;flex-direction:column;gap:1px}
.key{font-size:12px;gap:2px 10px;margin-top:4px}
article{padding:11px 10px}
#map text{font-size:19px}
#map text.axis{font-size:20px}
.title p{font-size:12px}
.title{gap:7px}
.case,.guide{padding:15px}
.gridhelp{font-size:12px;padding-top:5px}
#coord{font-size:18px}}
@media print{main{padding:0}
nav button:not([aria-pressed=true]){display:none}
#map{max-height:none;min-height:0}
section{grid-template-columns:1.45fr 1fr}
aside{display:block}
.guide{margin-top:12px}}
</style>
</head>
<body>
<main>
<header>
<div class="title">
<svg aria-hidden="true" width="54" height="58" viewBox="0 0 54 58">
<path d="M28 15Q28 8 24 5" stroke="#557735" stroke-width="3" fill="none"/>
<path d="M27 10Q34 -3 51 5Q45 17 27 10" fill="#337954"/>
<path d="M27 12C30 12 30 15 35 16C52 22 47 47 34 50C30 51 31 55
    27 55C23 55 23 51 19 50C5 46 3 21 19 16C24 15 24 12 27 12Z" fill="#ffda62" stroke="#db9c23" stroke-width="1.6"/>
<path d="M15 29Q16 23 22 21" stroke="#fff3ba" stroke-width="3" stroke-linecap="round" fill="none"/>
<path d="M1 30H10V40H1M53 30H44V40H53" fill="#365761"/>
</svg>
<div><h1>柠檬抓取位置图</h1><p>AM-Bench 树枝场景　夹爪首次闭合后直接回拉，全程不重抓。</p></div>
</div>
<nav aria-label="切换试验批次">
<button id="b0" type="button">边界扫描</button>
<button id="b1" type="button">早期标定</button>
</nav>
</header>
<section>
<article>
<div class="summary"><h2 id="batch"></h2><div id="coverage"></div></div>
<div class="key" id="legend"></div>
<svg id="map" viewBox="0 -24 660 636" role="group" aria-label="按真实毫米间距排列的抓取位置。选择一个位置查看试验明细，可用方向键移动。"></svg>
<div class="gridhelp">每个符号对应一次试抓。上排是近距，下排是远距。每排从左到右对应两个场景编号。点选任一位置，或用方向键移动。坐标间距按毫米等比例绘制。</div>
</article>
<aside>
<div class="case" aria-live="polite">
<div class="case-head"><h2 id="coord"></h2><span>单位 mm</span></div>
<p id="pose"></p>
<div id="score"></div>
<div id="observations"></div>
<div id="reference"></div>
</div>
<div class="guide">
<h3 id="trial-title"></h3>
<div class="example" id="example"></div>
<p id="contrast"></p>
</div>
</aside>
</section>
<footer>横轴 X 表示相对预设伸入深度的偏移，向右伸得更深。纵轴 Z 表示相对果实包围盒中心的高度偏移，向上夹得更高。各批次使用不同的场景布局，分开统计。</footer>
</main>
<script id="data" type="application/json">##TRIAL_DATA##</script>
<script>
'use strict';
const $=id=>document.getElementById(id);
const axis=(start,step)=>Array.from({length:7},(_,i)=>start+i*step);
const grids=[
 {xs:[-45,-40,-35,-20,0,5,10],zs:[-25,-20,-15,0,15,20,25],seeds:[7801,7806],name:'边界扫描',focus:[-40,-15],pair:[-40,-20,-15]},
 {xs:axis(-60,10),zs:axis(-45,15),seeds:[7700,7701],name:'早期标定',focus:[-20,15],pair:[-20,15,30]}
];
const datasets=JSON.parse($('data').textContent);
// A trial is [x, z, level, seed, outcome, verticalForce, trialId].
const at = (batch, x, z) => datasets[batch].filter(r => r[0] === x && r[1] === z);
const keys=['夹稳','留枝','掉果','未夹住','碰果梗','中止','无效','未夹稳','待测'];
const colors=['#007867','#B84238','#DC8006','#65548C','#2773B0','#882E68','#687788','#986727','#416D91'];
const shapes=[
 '<circle r="6.7"/>','<rect x="-6.3" y="-6.3" width="12.6" height="12.6" rx="1"/>',
 '<path d="M0 7.9L-7.8 -6H7.8Z"/>','<path d="M-7 -4L-4 -7L0 -3L4 -7L7 -4L3 0L7 4L4 7L0 3L-4 7L-7 4L-3 0Z"/>',
 '<path d="M0 -8L8 0L0 8L-8 0Z"/>','<path d="M-7 -3L-3 -7H3L7 -3V3L3 7H-3L-7 3Z"/>',
 '<circle r="6.2" fill="none" stroke="currentColor" stroke-width="2"/>' +
    '<path d="M-5 5L5 -5" stroke="currentColor" stroke-width="2"/>',
 '<path d="M0 -7.9L7.8 6H-7.8Z"/>',
 '<circle r="6.4" fill="white" stroke="currentColor" stroke-width="1.9" stroke-dasharray="3.0,2.3"/>'
];
[shapes[1],shapes[3]]=[shapes[3],shapes[1]];
function symbol(t,x=0,y=0,scale=1){
 const k=keys.includes(t)?keys.indexOf(t):7;
 return '<g transform="translate('+x+' '+y+') scale('+scale+')"' +
    ' color="'+colors[k]+'" fill="'+colors[k]+'">'+shapes[k]+'</g>';
}
const mark=t=>'<svg aria-hidden="true" class="mark" viewBox="-9 -9 18 18">'+symbol(t)+'</svg>';
const fmt=n=>n<0?'−'+Math.abs(n):n===0?'0':'+'+n;
const success=a=>a.filter(r=>r[4]==='夹稳').length;
const valid=a=>a.filter(r=>!['中止','无效'].includes(r[4]));
const hp=(n,t)=>n===0?t[0]:t[n>0?1:2]+' '+Math.abs(n)+' mm';
const words={
 '留枝':'柠檬还在枝上','掉果':'已经摘下，随后滑落','夹稳':'摘下并一直夹住','未夹住':'夹爪未夹住果实',
 '碰果梗':'碰到果梗','中止':'保护中止，结果未确定','无效':'本次试验无效','未夹稳':'回拉后未夹稳','待测':'尚无本批次记录'
};
const escape=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;')
    .replaceAll('>','&gt;').replaceAll('"','&quot;');
let batch=0,x=-40,z=-15;
// Preserve distances on both axes; the grid is not uniformly sampled.
function plot(){
 const d=grids[batch],xs=d.xs,zs=d.zs;
 const scale=Math.min(548/(xs[6]-xs[0]),494/(zs[6]-zs[0]));
 const X=v=>350+scale*(v-(xs[6]+xs[0])/2),Z=v=>282-scale*(v-(zs[6]+zs[0])/2);
 const xl=X(xs[0]),xr=X(xs[6]),yt=Z(zs[6]),yb=Z(zs[0]);
 const font=(x,y,t,cls='',anchor='middle')=>
     '<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" class="'+cls+'">'+t+'</text>';
 let svg=font(350,-2,'高度偏差 Z（毫米）↑','axis');
 const
    stroke=(x1,y1,x2,y2,on)=>'<line x1="'+x1+'" x2="'+x2+'" y1="'+y1+'" y2="'+y2+'"' +
    ' stroke="'+(on?'#b3c7c4':'#dce7e4')+'" stroke-width="'+(on?1.8:1.2)+'"/>';
 for(const a of xs)svg+=stroke(X(a),yt,X(a),yb,a===0)+font(X(a),yb+41,fmt(a),x===a?'active':'');
 for(const b of zs)svg+=stroke(xl,Z(b),xr,Z(b),b===0)+font(xl-30,Z(b)+6,fmt(b),z===b?'active':'','end');
 svg+=font(350,602,'深度偏差 X（毫米）→','axis');
 let done=0;
 for(const b of zs.slice().reverse())for(const a of xs){
   const trials=at(batch,a,b),selected=x===a&&z===b;
   const label='X '+fmt(a)+'，Z '+fmt(b)+'，'+(trials.length?valid(trials).length+' 次有效拉取，夹稳 '+success(trials)+' 次':'待测');
   let symbols='';
   if(valid(trials).length===4)done++;
   if (!trials.length) symbols = font(0, 5, '待测', 'pending');
   else for(let i=0;i<4;i++){
     const r=trials.find(r=>r[2]===(i<2?'near':'far')&&r[3]===d.seeds[i%2]);
     symbols+=symbol(r?r[4]:'待测',i%2?8.3:-8.3,i<2?-8.3:8.3);
   }
   svg += '<g class="cell" data-x="'+a+'" data-z="'+b+'" tabindex="'+(selected?'0':'-1')+'"'
       + ' role="button" aria-pressed="'+selected+'" aria-label="'+label+'"'
       + ' transform="translate('+X(a)+' '+Z(b)+')"><title>'+label+'</title>'
       + '<rect x="-20" y="-20" width="40" height="40" rx="9" class="outline"/>'+symbols+'</g>';
 }
 $('map').innerHTML=svg;
 $('batch').textContent=d.name+' · 直接拉取';
 $('coverage').innerHTML='<b>'+done+' / 49</b> 个位置已测齐　'+datasets[batch].length+' 条记录';
 const seen=new Set(datasets[batch].map(r=>r[4]));
 if(datasets[batch].length<196)seen.add('待测');
 $('legend').innerHTML = keys.filter(k => seen.has(k)).map(k =>
    k === '待测' ? '<span>待测 = 本轮暂无记录</span>' : '<span title="'+words[k]+'">'+mark(k)+k+'</span>'
 ).join('');
}
function detail(){
 const d=grids[batch],a=at(batch,x,z);
 $('coord').textContent='X '+fmt(x)+'　Z '+fmt(z);
 $('pose').textContent=hp(x,['预设深度','比预设深','比预设浅'])+'，'+hp(z,['与果心等高','高于果心','低于果心'])+'。';
 const counts=keys.slice(0,-1).map(k=>[k,a.filter(r=>r[4]===k).length]).filter(p=>p[1]);
 const details = counts.filter(([k]) => k !== '夹稳').map(([k,n]) => words[k]+' '+n+' 次');
 $('score').innerHTML = a.length
   ? '<b>'+valid(a).length+' 次有效拉取，夹稳 '+success(a)+' 次</b>'
       + (details.length ? '<p>'+details.join('，')+'。</p>' : '')
   : '<b>这个位置还没测</b><p>本批次没有试验数据，无法判断能否夹稳。</p>';
 const ordered=a.slice().sort((p,q)=>(p[2]===q[2]?p[3]-q[3]:p[2]==='near'?-1:1));
 const fz=a.some(r=>Number.isFinite(r[5]));
 const tr = ordered.map(r => {
   const force = Number.isFinite(r[5]) ? (r[5]>0 ? '+' : '')+r[5].toFixed(3).replace('-','−') : '—';
   return '<tr title="'+escape(r[6])+'"><td>'+(r[2]==='near'?'近':'远')+'</td><td>'+r[3]+'</td>'
     + '<td><span class="result">'+mark(r[4])+escape(r[4])+'</span></td>'
     + (fz ? '<td>'+force+'</td>' : '') + '</tr>';
 }).join('');
 const help = fz ? 'Fz 为首次闭合末尾 0.15 秒内双指竖直合力的中位数。正值向上，负值向下。'
   : '本组记录未提供双指竖直合力 Fz。';
 $('observations').innerHTML = a.length
   ? '<table><thead><tr><th>距离</th><th>场景编号</th><th>结果</th>'+(fz?'<th>Fz（N）</th>':'')+'</tr></thead>'
     +'<tbody>'+tr+'</tbody></table><p class="help">'+help+'</p>'
   : '';
 $('reference').innerHTML='';
 if(batch===0 && !a.length){
    let lines=[];
    for(const j of [1,2]){
      const ref = valid(at(j, x, z));
      if(ref.length)lines.push((j===1?'早期标定':'正式评测直接拉取组')+'在相同设定位置试了 '+ref.length+' 次，其中 '+success(ref)+' 次夹稳。');
    }
    if(lines.length)$('reference').innerHTML=
        '<div class="ref"><strong>其他布局的参考结果</strong><p>'+lines.join('')+'场景编号不同，未计入边界扫描。</p></div>';
 }
 const [xp,a1,a2]=d.pair;
 $('trial-title').textContent='固定 X = '+fmt(xp)+' mm，改变高度';
 $('example').innerHTML=[a1,a2].map(b=>
   '<button type="button" data-z="'+b+'" aria-pressed="'+(x===xp&&z===b)+'">Z = '+fmt(b)+' mm</button>').join('');
 $('contrast').textContent=[a1,a2].map(b=>{
   const t=at(batch,xp,b);
   if(!t.length)return 'Z = '+fmt(b)+' mm 时还没有记录。';
   if(valid(t).length<t.length)return 'Z = '+fmt(b)+' mm 时，有效拉取 '+valid(t).length+' 次，夹稳 '+success(t)+' 次。';
   const same=t.every(r=>r[4]===t[0][4]);
   return 'Z = '+fmt(b)+' mm 时，'+t.length+' 次'+(same?'都'+words[t[0][4]]:'中有 '+success(t)+' 次夹稳')+'。';
 }).join('');
}
function choose(a,b,focus=false){
 x=a;z=b;plot();detail();
 if(focus)$('map').querySelector('[aria-pressed=true]').focus({preventScroll:true});
}
function switchBatch(index){
 if (!datasets[index].length) return;
 batch = index;
 for (let i = 0; i < 2; i++) $('b'+i)?.setAttribute('aria-pressed',String(i===batch));
 choose(...grids[batch].focus);
}
for (let i = 0; i < 2; i++) {
 const button = $('b' + i);
 if (button) button.onclick = () => switchBatch(i);
}
$('map').onclick=e=>{
 const g=e.target.closest('.cell');if(g)choose(+g.dataset.x,+g.dataset.z,true);
};
$('map').onkeydown=e=>{
 if(!['ArrowUp','ArrowDown','ArrowLeft','ArrowRight'].includes(e.key))return;
 e.preventDefault();
 const d=grids[batch],i=d.xs.indexOf(x),j=d.zs.indexOf(z);
 const limit=k=>Math.max(0,Math.min(k,6));
 const dx = e.key === 'ArrowLeft' ? -1 : e.key === 'ArrowRight' ? 1 : 0;
 const dz = e.key === 'ArrowDown' ? -1 : e.key === 'ArrowUp' ? 1 : 0;
 choose(d.xs[limit(i+dx)], d.zs[limit(j+dz)], true);
};
$('example').onclick=e=>{
 const btn = e.target.closest('button');
 if (btn) {
   choose(grids[batch].pair[0], +btn.dataset.z);
   $('example').querySelector('[aria-pressed=true]').focus({preventScroll:true});
 }
};
switchBatch(0);
</script>
</body>
</html>
"""
