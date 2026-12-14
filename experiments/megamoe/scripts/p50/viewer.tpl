<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FlexBal · 核内时间线</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#152f41;font:14px system-ui,"Microsoft Yahei",sans-serif;background:#f2f6f9;font-variant-numeric:tabular-nums}main{margin:auto;max-width:2000px}header{background:#122f44;color:white;padding:16px 2%}h1{font-size:22px;margin:0 0 6px}header div{color:#c5d8e4;font-size:13px}section{padding:10px 2%;background:white;box-shadow:0 1px 7px #0a33531a;position:sticky;top:0;z-index:2}.bar{display:flex;align-items:center;gap:7px;flex-wrap:wrap}button,select,a{font:inherit;border:1px solid #ccdbe4;padding:4px 8px;border-radius:6px;background:white;cursor:pointer;color:#244555;text-decoration:none}button:hover,a:hover,button.active{background:#16556f;color:white}#ranks{display:grid;grid-template-columns:repeat(32,1fr);gap:3px;margin-bottom:9px}#ranks button{font:13px Consolas,monospace;padding:5px 0}#legend{font-size:12px;margin:9px 0 4px;gap:12px}#legend i{display:inline-block;width:10px;height:10px;margin-right:4px;border-radius:2px}#help{font-size:12px;color:#4d6575;margin:6px 0}canvas{width:100%;display:block}#hover{position:fixed;pointer-events:none;z-index:5;background:#122f44f5;color:#fff;padding:10px 14px;border-radius:7px;line-height:1.55;white-space:pre;max-height:72vh;overflow:hidden;display:none}#scroll{margin:0 2%;background:white}#lanes{cursor:crosshair;touch-action:pan-y}footer{padding:12px 2%;color:#536c7f}strong{color:#08746b}#state{margin-left:auto;font-size:13px}#axis{height:24px}@media(max-width:1070px){#ranks{grid-template-columns:repeat(16,1fr)}.bar{font-size:12px}}
#origin{color:#b1e7e2;font:12px Consolas,monospace;margin-left:auto}
#highlight{max-width:min(335px,75vw)}#state{margin-left:0}#legend{gap:8px 14px}#flex.active{background:#9e4860;border-color:#9e4860}
#axis{touch-action:none}#hover{max-width:98vw;white-space:pre-wrap;word-break:break-word}
#scroll{position:relative}#selection{display:none;pointer-events:none;position:absolute;top:0;bottom:0;background:#4f87da21;border-inline:1px solid #6489c4}
@media(max-width:720px){header{padding-block:10px}section{position:relative}#ranks{grid-template-columns:repeat(8,1fr)}#help{line-height:1.65}#origin{margin-left:0}h1{font-size:18px}}
</style>
<main><header><div class="bar"><h1 id="title"></h1><span id="origin"></span></div>
<div>FlexBal · P50corr · EP32 · M4096 · H3584 · F1792 · Top8 · MXFP8</div></header>
<section><div id="ranks"></div><div class="bar"><select id="mode"><option value="all">全部 96 轨</option><option value="cube">AIC</option><option value="vec">AIV</option><option value="v0">AIV0</option><option value="v1">AIV1</option></select>
<select id="highlight"><option value="">全部阶段</option></select>
<select id="wave" aria-label="Wave"></select><select id="expert" aria-label="专家"></select>
<button id="flex" aria-pressed="false" title="高亮副本、Guest、Owner 和 Planner 相关区间">FlexBal 高亮</button>
<button id="clear">清除筛选</button></div>
<div class="bar" style="margin-top:7px"><button id="reset">全程</button><button id="main">只看主核</button>
<button id="tail">末 500 µs</button><button id="undo">返回</button><span id="state"></span></div>
<div class="bar" id="legend"></div>
<div id="help">拖动框选时间段，双击复位。悬停查看行列范围、Wave、对端与标记。各 rank 的时间原点独立，不能直接跨卡相减。<span id="note"></span></div><canvas id="axis"></canvas></section>
<div id="scroll"><canvas id="lanes"></canvas><div id="selection"></div></div><footer id="foot"></footer><div id="hover"></div></main>
<script type="application/json" id="data">__DATA__</script>
<script>
const $=id=>document.getElementById(id),D=JSON.parse($('data').textContent),T=$('lanes'),A=$('axis'),H=$('hover');
const direction=D.direction==='forward'?'前向':'反向';
document.title=$('title').textContent=direction+'核内时间线 · '+(D.full?'完整区间':'隐藏等待区间');
$('note').textContent=D.full?'嵌套区间的耗时不能相加。':'已隐藏等待，时间轴保留原来的空隙。';
const col=['#2659ad','#0c9285','#8961be','#df8829','#c04d6e','#59748b','#5f98b9','#aabac7','#7d9142','#8a9eb1'],
      lab=['GMM / dHP','dX','dW','通信 / 副本','梯度归主','共享专家','向量','等待','Planner','其他'];
const isFlex=D.names.map(n=>/REPLICA|OWNER|GUEST|PLANNER|FLEXBAL|BALANCE|PREFETCH_W|WEIGHT_PULL/.test(n));
const valid=n=>Number.isInteger(n)&&n>=0&&n<0xffffffff;
function fill(id,label,vals){
 const box=$(id),prev=box.value;box.replaceChildren(new Option('全部'+label,''));
 for(const v of [...vals].sort((a,b)=>a-b))box.add(new Option(label+' '+v,String(v)));
 if(prev!==''&&vals.has(Number(prev)))box.value=prev;
 box.disabled=!vals.size;
}
const category=D.names.map(n=>/WAIT/.test(n)?7:/OWNER_DW/.test(n)?4:/SHARED/.test(n)?5:/PUT|DISPATCH|COMBINE|REPLICA|OWNER|SEND|REDISPATCH/.test(n)?3:/^AIC.*DX/.test(n)?1:/^AIC.*DW/.test(n)?2:/GMM|AIC.*DHP/.test(n)?0:/^AIV/.test(n)?6:/^AIC/.test(n)?9:8);
$('legend').innerHTML=lab.map((l,i)=>'<span><i style="background:'+col[i]+'"></i>'+l+'</span>').join('');
let rank,raw,vis,from,to,left=102,scale,end,st,stop,drag=null,seq=0,hist=[],step=23,flex=false;
const us=t=>(t/1000).toFixed(3), lane=id=>'G'+String(Math.floor(id/3)).padStart(2,'0')+' '+['AIC','AIV0','AIV1'][id%3];
for(let i=0;i<D.blocks.length;i++){let b=document.createElement('button');b.textContent='R'+i;b.onclick=()=>load(i).catch(fail);$('ranks').appendChild(b)}
D.names.slice().sort().forEach(n=>{if(n!=='KERNEL_TIMING')$('highlight').add(new Option(n,n))});
function fail(error){$('state').textContent='轨迹加载失败 · '+error.message}
async function load(i){
 const stamp=++seq,b=Uint8Array.from(atob(D.blocks[i]),c=>c.charCodeAt(0));
 $('state').textContent='正在载入 R'+i+'…';
 const stream=new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'));
 const arr=await new Response(stream).json();
 if(stamp!==seq)return;
 rank=i;raw=arr;hist=[];end=0;st=Infinity;stop=0;let n=0;
 const waves=new Set(),experts=new Set();
 for(const row of arr)for(const [s,v,k,x,,,w] of row){
  end=Math.max(end,s+v);n++;
  if(D.names[k]==='KERNEL_TIMING'){st=Math.min(s,st);stop=Math.max(stop,s+v)}
  if(valid(w))waves.add(w);
  if(valid(x))experts.add(x);
 }
 end=Math.max(end,1);
 if(!stop){stop=end;st=0}
 fill('wave','Wave',waves);fill('expert','专家',experts);
 $('origin').textContent='R'+i+' · 本地时间原点 '+D.origins[i]+' ns';
 $('foot').textContent='R'+i+' 共 '+n.toLocaleString()+' 个区间，'+D.blocks.length+' 卡合计 '+D.n.toLocaleString()+' 个区间。KERNEL_TIMING 标记主核边界。FlexBal 高亮依据副本、Guest、Owner 和规划阶段名称。';
 Array.from($('ranks').children).forEach((b,j)=>b.classList.toggle('active',i===j));from=0;to=end;draw()
}
function setup(c,h){const w=c.clientWidth,ratio=Math.min(2,devicePixelRatio||1);c.width=w*ratio;c.height=h*ratio;c.style.height=h+'px';let g=c.getContext('2d');g.scale(ratio,ratio);g.font='12px Consolas, monospace';return g}
function draw(){if(!raw)return;H.style.display='none';let m=$('mode').value,f=$('highlight').value;
 const wave=$('wave').value,expert=$('expert').value,emphasize=flex||!!f;
 vis=raw.map((_,i)=>i).filter(i=>m==='all'||(m==='cube'?i%3===0:m==='vec'?i%3!==0:m==='v0'?i%3===1:i%3===2));
 const g=setup(T,vis.length*step),a=setup(A,24),w=T.clientWidth,z=w-left-12;
 scale=z/(to-from);let cnt=Math.max(2,Math.floor(z/119));a.fillStyle='#254358';a.fillText('R'+rank+'  /  µs',6,17);
 for(let i=0;i<=cnt;i++){let x=left+i*z/cnt;a.textAlign=i===cnt?'right':i===0?'left':'center';a.fillText(us(from+i*(to-from)/cnt),x,17)}
 let matches=0;
 vis.forEach((id,j)=>{
  let y=j*step;
  g.fillStyle=Math.floor(id/3)%2?'#f1f6fa':'#fafcfd';g.fillRect(0,y,w,step-1);
  g.fillStyle='#2e455b';g.fillText(lane(id),7,y+15);
  g.fillStyle='#dbe4ec';for(let i=0;i<=cnt;i++)g.fillRect(left+i*z/cnt,y,1,step);
  for(let pass=0;pass<(emphasize?2:1);pass++)for(const [s,v,k,x,,,waveId] of raw[id]){
   const name=D.names[k];
   if(s>to||s+v<from||name==='KERNEL_TIMING'||(wave!==''&&waveId!==Number(wave))||
      (expert!==''&&x!==Number(expert)))continue;
   const hit=(!f||name===f)&&(!flex||isFlex[k]);
   if(emphasize&&Number(hit)!==pass)continue;
   if(hit)matches++;
   g.fillStyle=!hit?'#e1e7ed':flex?'#b53d62':col[category[k]];
   const start=left+scale*(Math.max(s,from)-from),len=Math.max(.6,scale*(Math.min(s+v,to)-Math.max(s,from)));
   g.fillRect(start,y+2,len,step-5);
   if(hit&&len>name.length*7.3+10){
    g.fillStyle=category[k]===7?'#152f41':'white';g.fillText(name,start+4,y+15)
   }
  }
 });
 $('state').innerHTML='<strong>R'+rank+'</strong>　主核 '+us(stop-st)+' µs　视窗 '+us(to-from)+' µs　匹配 '+matches.toLocaleString()+' 段';
 $('undo').disabled=!hist.length;
}
function zoom(a,b){if(b-a<10)return;hist.push([from,to]);from=a;to=b;draw()}
$('reset').onclick=()=>zoom(0,end);$('main').onclick=()=>zoom(st,stop);$('tail').onclick=()=>zoom(Math.max(st,stop-500000),stop);
$('undo').onclick=()=>{if(hist.length){[from,to]=hist.pop();draw()}};
$('mode').onchange=$('highlight').onchange=$('wave').onchange=$('expert').onchange=draw;
function toggleFlex(value){flex=value;$('flex').classList.toggle('active',value);$('flex').setAttribute('aria-pressed',String(value));draw()}
$('flex').onclick=()=>toggleFlex(!flex);
$('clear').onclick=()=>{for(const key of ['highlight','wave','expert'])$(key).value='';toggleFlex(false)};
T.ondblclick=$('reset').onclick;
const coord=x=>Math.min(to,Math.max(from,from+(x-left)/scale));
T.onpointerdown=e=>{if(e.button===0&&e.offsetX>left){drag=coord(e.offsetX);T.setPointerCapture(e.pointerId)}};
T.onpointerup=e=>{if(drag===null)return;let u=coord(e.offsetX);if(Math.abs(drag-u)*scale>5)zoom(Math.min(drag,u),Math.max(drag,u));drag=null;$('selection').style.display='none';H.style.display='none'};
T.onpointercancel=()=>{drag=null;$('selection').style.display='none'};T.onpointerleave=()=>H.style.display='none';
T.onpointermove=e=>{
 let id=vis[Math.floor(e.offsetY/step)],u=coord(e.offsetX);if(id===undefined||e.offsetX<left)return H.style.display='none';
 if(drag!==null){
  Object.assign($('selection').style,{display:'block',left:(left+(Math.min(u,drag)-from)*scale)+'px',width:Math.abs(u-drag)*scale+'px'});
 }
 const wave=$('wave').value,expert=$('expert').value;
 const ev=raw[id].filter(([s,v,k,x,,,w])=>s<=u&&s+v>=u&&D.names[k]!=='KERNEL_TIMING'&&
     (wave===''||w===Number(wave))&&(expert===''||x===Number(expert))).sort((a,b)=>a[1]-b[1]);
 const field=(name,v)=>valid(v)?name+' '+v:'';
 const range=(name,start,count)=>valid(start)&&count>0?name+' '+start+'–'+(start+count-1):'';
 const rows=ev.map(([s,v,k,x,a,b,w,p,l,flags,col,n,depth])=>[
  D.names[k]+'   '+us(v)+' µs',us(s)+' → '+us(s+v)+' µs',
  [field('专家',x),field('Wave',w),field('Peer',p),field('Slot',l)].filter(Boolean).join('　'),
  [range('行',a,b),range('列',col,n),depth>0?field('K',depth):''].filter(Boolean).join('　'),
  valid(flags)?'flags 0x'+flags.toString(16).padStart(8,'0'):''
 ].filter(Boolean).join('\n'));
 H.textContent=drag!==null?'框选 '+us(Math.abs(drag-u))+' µs':'R'+rank+'　'+lane(id)+'　'+us(u)+' µs\n'+(rows.join('\n\n')||'无区间记录');
 H.style.display='block';H.style.left=Math.max(0,Math.min(innerWidth-H.offsetWidth-6,e.clientX+14))+'px';H.style.top=Math.max(0,Math.min(innerHeight-H.offsetHeight-6,e.clientY+16))+'px';
};
window.onresize=draw;load(0).catch(fail)
</script></html>
