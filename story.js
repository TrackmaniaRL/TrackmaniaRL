(()=>{
 const $=s=>document.querySelector(s),all=s=>[...document.querySelectorAll(s)];
 const reduced=matchMedia('(prefers-reduced-motion: reduce)');
 const once=(el,callback)=>{
  const obs=new IntersectionObserver(([e])=>{
   if(!e.isIntersecting)return;
   obs.disconnect();callback();
  },{threshold:.55});
  obs.observe(el);
 };
 const stages=all('#headToHead button');
 let inspected=false;
 function rank(stage){
  const game=stage==='game';
  stages.forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.stage===stage)));
  const laps=all('[data-runner]').map(el=>{
   const n=el.dataset.runner;
   return {el,n,t:game?Math.min(...TM.models.find(m=>m.name===n).game.times):(n==='IQN'?33.80:33.70)};
  }).sort((a,b)=>a.t-b.t);
  laps.forEach(({el,t},i)=>{
   el.dataset.place=i+1;
   el.style.setProperty('--lead',(t-33.65)/.4*100+'%');
   el.querySelector('strong').textContent=t.toFixed(2)+' s';
  });
  $('#headToHead figcaption').textContent=laps[0].n+' led by '+(laps[1].t-laps[0].t).toFixed(2)+' seconds '+(game?'in the game.':'during training.');
 }
 $('.contest').insertAdjacentHTML('afterend','<div class="contest-scale"><span>33.65 s</span><span>33.85 s</span><span>34.05 s</span></div>');
 rank('training');
 stages.forEach(b=>b.onclick=()=>{inspected=true;rank(b.dataset.stage)});
 once($('#headToHead'),()=>{if(!reduced.matches)setTimeout(()=>{if(!inspected)rank('game')},1600)});
 const mirror=all('.mirror svg').map((svg,index)=>{
  const route=svg.querySelector('path');
  const path=route.cloneNode();path.setAttribute('class','progress-path');
  svg.append(path);
  const marker=document.createElementNS(svg.namespaceURI,'circle');
  marker.setAttribute('fill','#c5f336');marker.setAttribute('r',9);
  if(index)marker.setAttribute('transform',route.getAttribute('transform'));
  svg.append(marker);
  const pts=TM.track.slice(1).trim().split(/\s+/).map(s=>s.split(',').map(Number));
  const len=route.getTotalLength(),limit=index ? .00507 : 1;
  return f=>{
   const ratio=Math.min(limit,f),p=route.getPointAtLength(ratio*len);
   const coords=pts.slice(0,Math.floor(ratio*(pts.length-1))+1);
   coords.push([p.x,p.y]);
   path.setAttribute('d','M'+coords.join(' '));
   marker.setAttribute('cx',p.x);marker.setAttribute('cy',p.y);
  };
 });
 mirror.forEach(p=>p(0));
 once($('.mirror'),()=>{
  const start=performance.now();
  function draw(now){
   const f=reduced.matches?1:Math.min(1,Math.max(0,(now-start)/2100));
   mirror.forEach(p=>p(f));
   if(f<1)requestAnimationFrame(draw);
  }
  requestAnimationFrame(draw);
 });
})();
// Compare elapsed times at the same projected distance. Both sets of
// coordinates remain in world metres, with positive Z down in the map.
(async()=>{
 const root=document.querySelector('#lines');
 const $=s=>root.querySelector(s),all=s=>[...root.querySelectorAll(s)];
 const slider=$('#t-slider'),chart=$('#t-chart'),plot=$('#t-plot');
 let data;
 try{
  const response=await fetch('assets/telemetry.csv');
  if(!response.ok)throw Error('Missing data');
  data=(await response.text()).trim().split(/\r?\n/).slice(1).map(row=>row.split(',').slice(1).map(Number));
  if(data.length!==501||data.some(r=>r.length!==14||!r.every(Number.isFinite)))throw Error('Bad data');
 }catch{
  $('.telemetry').textContent='The lap comparison could not load. The aligned samples are available in the CSV below.';
  $('figcaption').hidden=true;return;
 }
 const path=(values,j=0)=>'M'+values.map(p=>p[j]+','+p[j+1]).join(' ');
 const at=(el,x,y)=>{el.setAttribute('cx',x);el.setAttribute('cy',y)};
 const size=500,end=data[size][4],finish=data[size][8], white='#f6f7f8', lime='#c5f336';
 const preset=all('[data-pos]'),options=all('[data-view]'),play=$('#t-play');
 let index=+slider.value,anim,view='speed',running=false;
 let x, y, width, left, right;
 const zoom=plotZoom(plot,chart,()=>drawChart(),true);
 const controls=$('.t-controls');
 const trends=document.createElement('details');
 trends.id='telemetryCharts';
 trends.innerHTML='<summary>Speed and gap charts</summary>';
 controls.before(trends);
 trends.append($('.t-axis'),zoom.controls,plot);
 const read=document.createElement('div');read.className='t-read phone-only';trends.append(read);
 controls.insertAdjacentHTML('beforeend','<input class="phone-only" id="seekLaps" type="range" min="0" max="36.035" step="0.001" aria-label="Seek lap comparison"><output class="phone-only" id="lapTime"></output>');
 const seek=$('#seekLaps');
 let from=0,to=end,analysis=false,rate=1;
 function layout(){
  trends.open=!phoneLayout.matches;
  if(phoneLayout.matches)controls.after(trends);else controls.before(trends);
 }
 layout();
 phoneLayout.addEventListener('change',()=>{layout();drawChart()});
 trends.ontoggle=()=>{if(trends.open)drawChart();else{zoom.clear();drawChart()}};
 const raceEnd=()=>analysis?100:end;
 const clock=pos=>{
  const i=Math.min(size-1,Math.floor(pos));
  return data[i][8]+(pos-i)*(data[i+1][8]-data[i][8]);
 };
 $('.t-bend').setAttribute('d',path(data.slice(400,426)));
 $('.t-field').setAttribute('d',path(data));
 $('.t-pavement').setAttribute('d',path(data,10)+'L'+path([...data].reverse(),12).slice(1)+'Z');
 $('.t-human').setAttribute('d',path(data,2));
 $('.t-qr').setAttribute('d',path(data,6));
 function drawChart(){
  width=plot.clientWidth||Math.max(260,root.clientWidth-48);
  const compact=width<570,speed=view==='speed',max=speed?340:2.1,min=speed?0:-.16;
  const top=10,bottom=trends.closest('.chart-room')?viewerHeight(plot,26,52):phoneLayout.matches?197:compact?113:130,h=bottom+30;
  left=compact?(speed?46:50):56;right=width-(compact?15:19);
  const win=zoom.frame({left,right,top,bottom,xmin:0,xmax:raceEnd(),ymin:min,ymax:max},view+analysis);
  from=win.xmin;to=win.xmax;
  slider.min=from;slider.max=to;
  x=t=>left+(right-left)*(t-from)/(to-from);
  y=v=>bottom-(v-win.ymin)/(win.ymax-win.ymin)*(bottom-top);
  const levels=win.zoomed?zoomTicks(win.ymin,win.ymax,4):speed?[0,100,200,300]:[0,.5,1,1.5,2];
  const ticks=win.zoomed?zoomTicks(from,to,compact?3:7):analysis?(compact?[0,25,50,75,100]:[0,10,20,30,40,50,60,70,80,90,100]):compact?[0,9,18,27,36]:[0,4,8,12,16,20,24,28,32,36];
  chart.setAttribute('viewBox','0 0 '+width+' '+h);
  chart.setAttribute('aria-label',(speed?'Speeds in kilometres per hour':'QR-DQN lead in seconds')+(analysis?' by course progress':' by elapsed time'));
  chart.style.height=h+'px';
  const traces=speed?[[white,r=>r[5],r=>r[4]],[lime,r=>r[9],r=>r[8]]]:[[lime,r=>r[4]-r[8],r=>Math.max(r[4],r[8])]];
  const curve=(fn,time)=>'M'+data.map((r,i)=>x(analysis?i/5:time(r)).toFixed(2)+','+y(fn(r)).toFixed(2)).join(' ');
  const band=analysis?[80,85]:[finish,end];
  let html=win.defs+'<g '+win.clip+'><rect fill="#c5f336" opacity=".09" x="'+x(band[0])+'" y="'+top+'" width="'+(x(band[1])-x(band[0]))+'" height="'+(bottom-top)+'"/>';
  html+='</g>';
  for(const n of levels){
   html+='<path d="M'+left+' '+y(n)+'H'+right+'" stroke="#ffffff26"/><text text-anchor="end" x="'+(left-9)+'" y="'+(y(n)+4)+'">'+n+'</text>';
  }
  for(const n of ticks){
   html+='<text x="'+x(n)+'" text-anchor="'+(x(n)>right-30?'end':'middle')+'" y="'+(bottom+22)+'">'+n+(analysis?'%':' s')+'</text>';
  }
  html+='<g '+win.clip+'>';
  for(const [color,fn,time] of traces){
   html+='<path d="'+curve(fn,time)+'" stroke="'+color+'" stroke-width="2.1" stroke-linejoin="round" fill="none"/>';
  }
  html+='<line id="t-marker" y1="'+top+'" y2="'+bottom+'" stroke="white" opacity=".65"/>';
  html+=traces.map(([color])=>'<circle r="4.6" stroke="#181a1d" stroke-width="1.8" fill="'+color+'"/>').join('');
  chart.innerHTML=html+'</g>';
  Object.assign(slider.style,{left:left-10+'px',width:right-left+20+'px'});
  update(index);
 }
 function sample(time,col){
  if(time>=data[size][col])return {r:data[size],pos:size};
  let a=0,b=size;
  while(b-a>1){const mid=(a+b)>>1;if(data[mid][col]<=time)a=mid;else b=mid}
  const f=(time-data[a][col])/(data[b][col]-data[a][col]);
  return {r:data[a].map((v,j)=>v+f*(data[b][j]-v)),pos:a+f};
 }
 function target(b){return b.dataset.pos==='end'?raceEnd():analysis?+b.dataset.pos/5:data[+b.dataset.pos][8]}
 function update(t){
  index=Math.max(from,Math.min(to,t));
  const q=sample(analysis?clock(index*5):index,8),h=analysis?q:sample(index,4);
  const a=h.r,b=q.r,shared=h.pos<q.pos?a:b,lead=shared[4]-shared[8];
  const done=index>=raceEnd(),arrived=analysis?done:index>=finish;
  slider.value=index;
  seek.max=raceEnd();seek.value=index;
  seek.style.setProperty('--p',100*index/raceEnd()+'%');
  $('#t-leader').textContent=arrived?'Final margin':Math.abs(lead)<.0005?'Level':lead>0?'QR-DQN leads by':'Human leads by';
  $('#t-gap').textContent=(arrived?end-finish:Math.abs(lead)).toFixed(3);
  $('#t-progress').textContent=analysis?index.toFixed(1)+'%':index.toFixed(3)+' s';
  $('#lapTime').textContent=analysis?index.toFixed(1)+'%':index.toFixed(2)+' s';
  seek.setAttribute('aria-valuetext',$('#t-progress').textContent);
  read.innerHTML=view==='gap'?'<span>Gap at shared distance</span><b>'+(lead>0?'+':'')+lead.toFixed(3)+' s</b>':'<span>Human · '+(done?'Finished':Math.round(a[5])+' km/h')+'</span><span>QR-DQN · '+(arrived?'Finished':Math.round(b[9])+' km/h')+'</span>';
  $('#h-speed').textContent=done?'Finished':Math.round(a[5]);
  $('#q-speed').textContent=arrived?'Finished':Math.round(b[9]);
  $('#h-speed + span').hidden=done; $('#q-speed + span').hidden=arrived;
  $('#h-time').textContent=done?'36.035 s ✓':analysis?a[4].toFixed(3)+' s':(h.pos/5).toFixed(1)+'%';
  $('#q-time').textContent=arrived?'34.228 s ✓':analysis?b[8].toFixed(3)+' s':(q.pos/5).toFixed(1)+'%';
  const diff=Math.round(b[9]-a[5]);
  $('#speed-diff').textContent=arrived?(done?'Both finished':'QR-DQN finished'):!diff?'Equal speed':(diff>0?'QR-DQN':'Human')+' +'+Math.abs(diff)+' km/h';
  slider.setAttribute('aria-valuetext',$('#t-progress').textContent+', human '+$('#h-time').textContent+', QR-DQN '+$('#q-time').textContent);
  const cx=(a[2]+b[6])/2,cy=(a[3]+b[7])/2;
  const bounds=$('#detail').getBoundingClientRect();
  const aspect=bounds.height?bounds.width/bounds.height:116/96;
  const scale=Math.max(1,Math.abs(a[2]-b[6])/(71*aspect),Math.abs(a[3]-b[7])/71);
  const box=[cx-48*aspect*scale,cy-48*scale,96*aspect*scale,96*scale];
  $('#detail').setAttribute('viewBox',box.join(' '));
  ['x','y','width','height'].forEach((key,j)=>$('#region').setAttribute(key,box[j]));
  at($('#position'),b[6],b[7]);at($('#humanMap'),a[2],a[3]);
  at($('#h-pos'),a[2],a[3]);at($('#q-pos'),b[6],b[7]);
  for(const id of ['#h-pos','#q-pos'])$(id).setAttribute('r',2.1*scale);
  $('.t-complete').setAttribute('d',path(data.slice(0,Math.floor(q.pos)+1).concat([b])));
  const marker=$('#t-marker');
  if(marker){
   marker.setAttribute('x1',x(index));marker.setAttribute('x2',x(index));
   const values=view==='speed'?[a[5],b[9]]:[lead];
   all('#t-chart circle').forEach((el,j)=>at(el,x(j&&!analysis?Math.min(index,finish):index),y(values[j])));
  }
  preset.forEach(el=>el.setAttribute('aria-pressed',String(Math.abs(target(el)-index)<.0005)));
 }
 function pause(){
  cancelAnimationFrame(anim);running=false;
  play.classList.remove('running');play.setAttribute('aria-label','Play lap comparison');
 }
 function start(){
  if(index>=to)update(from);
  running=true;play.classList.add('running');play.setAttribute('aria-label','Pause lap comparison');
  const begin=performance.now(),offset=analysis?clock(index*5):index;
  function tick(now){
   const t=offset+Math.max(0,now-begin)*rate/1000;
   update(analysis?sample(t,8).pos/5:t);
   if(index>=to)pause();else anim=requestAnimationFrame(tick);
  }
  anim=requestAnimationFrame(tick);
 }
 function switchMode(mode,position){
  pause();
  const next=mode==='analysis';
  if(next!==analysis)index=next?sample(index,8).pos/5:index===100?end:clock(index*5);
  analysis=next;
  if(position!==undefined)index=position;
  zoom.clear();
  root.classList.toggle('analysis',analysis);
  all('[data-sync]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.sync===mode)));
  $('[data-pos="500"]').hidden=analysis;
  slider.setAttribute('aria-label',analysis?'Course progress in percent':'Race clock in seconds');
  $('#sync-label').textContent=analysis?'Same distance · separate clocks':'Same clock · independent positions';
  $('#t-context').textContent=analysis?'Entry and Exit mark 80% and 85% of the course. A positive gap puts QR-DQN ahead.':'The gap compares arrival times at the last shared point. At AI finish, the display switches to the final margin.';
  drawChart();
 }
 all('[data-sync]').forEach(b=>b.onclick=()=>switchMode(b.dataset.sync));
 document.querySelector('#analyseBend').onclick=()=>{switchMode('analysis',80);root.scrollIntoView({block:'start'})};
 $('#rate').onclick=()=>{
  const resume=running;pause();
  rate=rate===1 ? .5 : rate===.5 ? .25 : 1;
  $('#rate').textContent=rate+'×';
  $('#rate').setAttribute('aria-label','Playback speed '+rate+'×');
  if(resume)start();
 };
 $('#detailOnly').onclick=()=>{
  const on=root.classList.toggle('detail-only');
  $('#detailOnly').setAttribute('aria-pressed',String(on));
  $('#detailOnly').textContent=on?'Full track':'Enlarge map';
  update(index);
 };
 new ResizeObserver(()=>update(index)).observe($('.t-zoom'));
 play.onclick=()=>running?pause():start();
 preset.forEach(b=>b.onclick=()=>{pause();zoom.clear();drawChart();update(target(b))});
 seek.onpointerdown=pause;
 seek.oninput=()=>{
  pause();const value=+seek.value;
  if(value<from||value>to){zoom.clear();drawChart()}
  update(value);
 };
 plot.addEventListener('touchstart',pause,{passive:true});
 slider.onpointerdown=pause;
 slider.onkeydown=e=>{if(['ArrowRight','ArrowLeft'].includes(e.key)){e.preventDefault();pause();update(index+(e.key==='ArrowRight'?1:-1)*(e.shiftKey?1:.05))}};
 slider.oninput=()=>{pause();update(+slider.value)};
 options.forEach(b=>b.onclick=()=>{
  view=b.dataset.view;
  options.forEach(el=>el.setAttribute('aria-pressed',String(el===b)));
  drawChart();
 });
 $('#inspectHere').onclick=()=>{
  pause();document.querySelector('#inspect').dispatchEvent(new CustomEvent('inspect-time',{detail:analysis?clock(index*5):Math.min(index,finish)}));
 };
 new ResizeObserver(()=>{if(plot.clientWidth&&plot.clientWidth!==width)drawChart()}).observe(plot);
 new IntersectionObserver(([e])=>{if(!e.isIntersecting)pause()}).observe(root);
 document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});
 switchMode('race');
})();
