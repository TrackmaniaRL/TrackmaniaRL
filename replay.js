(()=>{
const $=s=>document.querySelector(s),all=s=>[...document.querySelectorAll(s)];
const pressed=(el,on)=>el.setAttribute('aria-pressed',String(on));
const fill=el=>el.style.setProperty('--p',100*(el.value-el.min)/(el.max-el.min)+'%');
const turn=v=>v===0?'Straight':Math.round(Math.abs(v)*100)+'% '+(v>0?'right':'left');
const line=pts=>'M'+pts.map(([x,y])=>x.toFixed(2)+','+y.toFixed(2)).join('L');
// Use the measured position of the same IQN decision as the video, not the old QR lap.
const sampleIndex=new Map(TMStudy.frames.map((f,i)=>[f,i]));
function locateCar(t,frame){
 const i=sampleIndex.get(frame),next=TMStudy.frames[i+1];
 const fraction=next?Math.max(0,Math.min(1,(t-frame.t)/(next.t-frame.t))):0;
 const a=frame.mapPos,b=next?.mapPos??a;
 $('#liveCar').setAttribute('cx',a[0]+fraction*(b[0]-a[0]));
 $('#liveCar').setAttribute('cy',a[1]+fraction*(b[1]-a[1]));
}
let lastMap;
function renderRoad(t){
 const frame=TMStudy.at(t);
 if(!frame)return;
 locateCar(t,frame);
 if(lastMap===frame)return;
 lastMap=frame;
 const {road,recorded}=frame;
 const raw=road.flat().concat([[0,0]]);
 const X=raw.map(p=>p[0]),Y=raw.map(p=>p[1]);
 const x0=Math.min(...X),x1=Math.max(...X),y0=Math.min(...Y),y1=Math.max(...Y);
 const s=Math.min(447/(x1-x0),254/(y1-y0));
 const project=([x,y])=>[280+(x-(x0+x1)/2)*s,179-(y-(y0+y1)/2)*s];
 const lanes=road.map(a=>a.map(project)),car=project([0,0]);
 const [left,centre,right]=lanes;
 let out='<path fill="#f3f5ff" fill-opacity=".09" d="'+line(left.concat(right.slice().reverse()))+'Z"/>';
 for(let i=0;i<recorded;i++){
  out+='<path d="'+line([left[i],right[i]])+'" stroke="#ffffff" opacity=".14" fill="none"/>';
 }
 lanes.forEach((lane,k)=>{
  const colour=k===1?'#c6ef42':'#fcfcfc';
  out+='<path fill="none" stroke="#82868c" stroke-width="1.5" d="'+line(lane)+'"/>';
  if(recorded>1)out+='<path fill="none" stroke="'+colour+'" stroke-width="1.75" d="'+line(lane.slice(0,recorded))+'"/>';
  lane.slice(0,recorded).forEach(([x,y])=>out+='<circle cx="'+x+'" cy="'+y+'" r="2.5" fill="'+colour+'"/>');
 });
 $('#map').innerHTML=out+'<g transform="translate('+car.join(' ')+')"><circle r="19" fill="#141518" opacity=".76"/><path d="M0 -14 10 11 0 7 -10 11Z" fill="#c6ef42"/></g>';
 $('#turn').textContent='Steering '+turn(frame.steer);
 $('#demo').dispatchEvent(new CustomEvent('driveframe',{detail:frame}));
}
const film=$('#inspect video'),pedals=['Coast','Brake','Tap brake','Gas','Both pedals','Gas and tap'];
let selected=null,frame;
const cells=Array.from({length:78},(_,i)=>{
 const b=document.createElement('button');
 b.style.cssText='grid-row:'+(i%6+1)+';grid-column:'+(Math.floor(i/6)+1);
 b.setAttribute('aria-label',turn(Math.floor(i/6)/6-1)+', '+pedals[i%6]);
 b.onclick=()=>{inspector.pause();selected=i;readScore()};
 b.onkeydown=e=>{
  const delta={ArrowLeft:-6,ArrowRight:6,ArrowUp:-1,ArrowDown:1}[e.key];
  if(delta===undefined)return;
  e.preventDefault();if((delta===1&&i%6===5)||(delta===-1&&i%6===0))return;const next=cells[i+delta];if(next){next.focus();next.click()}
 };
 return $('#cells').appendChild(b);
});
const moments=all('#moments button');
const captions={
 57:'IQN holds full left steering and accelerates as it enters the turn.',
 60:'At two-thirds left steering, the chosen throttle-and-brake action scores 80.952. Throttle alone scores 80.644.',
 170:'IQN applies a timed brake tap while accelerating and steering fully right.',
 670:'IQN holds full right steering and full throttle approaching the finish.'
};
const pedalBtns=pedals.map((name,i)=>{
 const b=document.createElement('button');b.textContent=name;
 b.onclick=()=>cells[Math.floor((selected??frame.action)/6)*6+i].click();
 return $('#pedalKey').appendChild(b);
});
let gapMode=false;
function shade(){
 const hi=Math.max(...frame.q),lo=Math.min(...frame.q);
 const base=gapMode?hi-1:lo;
 $('#q-range').innerHTML='<span>'+(gapMode?'−1 or less':lo.toFixed(3))+'</span><i></i><span>'+(gapMode?'Best (0)':hi.toFixed(3))+'</span>';
 cells.forEach((b,i)=>{
  const v=Math.round(231-200*Math.max(0,frame.q[i]-base)/(hi-base||1));
  b.style.backgroundColor='rgb('+v+','+(v+2)+','+(v+5)+')';
  b.classList.toggle('chosen',i===frame.action);
  b.title=turn(Math.floor(i/6)/6-1)+', '+pedals[i%6]+', '+(gapMode?'Δ '+(frame.q[i]-hi).toFixed(3):'Q '+frame.q[i].toFixed(3));
 });
}
all('[data-score]').forEach(btn=>btn.onclick=()=>{
 viewState.save('inspect',{score:btn.dataset.score});
 gapMode=btn.dataset.score==='diff';all('[data-score]').forEach(b=>pressed(b,b===btn));shade();readScore();
});
function readScore(){
 const i=selected??frame.action;
 $('#choice').textContent=turn(Math.floor(i/6)/6-1)+', '+pedals[i%6];
 pedalBtns.forEach((b,j)=>pressed(b,i%6===j));
 $('#steerLeft').disabled=i<6;$('#steerRight').disabled=i>=72;
 const diff=frame.q[i]-Math.max(...frame.q);
 $('#score').textContent=gapMode?'Δ '+diff.toFixed(3):'Q '+frame.q[i].toFixed(3);
 $('#follow').disabled=selected===null;
 cells.forEach((c,j)=>{c.classList.toggle('selected',j===selected&&i!==frame.action);c.tabIndex=j===i?0:-1});
}
function renderActions(t){
 const f=TM.at(t);
 if(frame===f)return;
 frame=f;
 const note=captions[frame.decision]||'Select a move to see its score. A negative gap means IQN expected less reward from that move.';
 if($('#decisionNote').textContent!==note)$('#decisionNote').textContent=note;
 moments.forEach(b=>pressed(b,+b.dataset.step===frame.decision));
 $('#prev').disabled=f.decision===0;$('#next').disabled=f.decision===TM.frames.length-1;
 $('#number').textContent='Decision '+(frame.decision+1)+' of '+TM.frames.length;
 shade();
 readScore();
}
for(const [id,d] of [['steerLeft',-6],['steerRight',6]]){
 $('#'+id).onclick=()=>cells[(selected??frame.action)+d]?.click();
}
$('#follow').onclick=()=>{selected=null;readScore()};
film.addEventListener('play',()=>{selected=null;readScore()});
// Start with a low-bandwidth adaptive stream; the inspector can seek directly
// in a compact, fast-start MP4 using ordinary HTTP byte-range requests.
let hlsLibrary;
function loadHls(){
 if(window.Hls)return Promise.resolve(window.Hls);
 if(!hlsLibrary)hlsLibrary=new Promise((resolve,reject)=>{
  const script=document.createElement('script');
  script.onload=()=>window.Hls?resolve(window.Hls):reject(Error('HLS unavailable'));
  script.onerror=()=>{script.remove();reject(Error('HLS unavailable'))};
  script.src='assets/hls.min.js';document.head.appendChild(script);
 }).catch(e=>{hlsLibrary=null;throw e});
 return hlsLibrary;
}
function player(root,render){
 const v=root.querySelector('video'), btn=root.querySelector('.play'), slider=root.querySelector('input'), label=btn.getAttribute('aria-label');
 const hero=root.id==='demo', status=document.createElement('div');
 status.className='video-status';status.setAttribute('role','status');status.hidden=true;
 if(hero)v.parentElement.append(status);
 else{const wrap=document.createElement('div');wrap.className='footage';v.replaceWith(wrap);wrap.append(v,status)}
 const reduced=matchMedia('(prefers-reduced-motion: reduce)');
 const connection=navigator.connection, save=connection?.saveData;
 const slow=save||['slow-2g','2g','3g'].includes(connection?.effectiveType);
 // Use native HLS on Safari, HLS.js elsewhere, and never fetch the entire
 // original recording into a blob. All renditions have identical frame times.
 const adaptive={type:'hls',url:v.dataset.playlist};
 const low={type:'mp4',url:v.dataset.low};
 const standard={type:'mp4',url:v.dataset.src};
 const compact=slow||window.phoneLayout?.matches;
 const sources=(hero?(save?[low,standard,adaptive]:[adaptive,low,standard]):(compact?[low,adaptive,standard]:[standard,adaptive,low])).filter(s=>s.url);
 let raf,wanted=+slider.value,playing=hero&&!reduced.matches&&!save&&!location.hash&&!document.hidden;
 let loaded=false,loading=false,stream,failed=false,visible=false,index=-1,epoch=0,timer,seekTimer;
 let pendingSeek=wanted>0?wanted:null;
 function message(text=''){status.hidden=!text;status.textContent=text}
 function refresh(t){
  slider.value=t;fill(slider);render(t);root.querySelector('output').textContent=t.toFixed(2)+' s';
 }
 function run(){
  if(!v.seeking&&pendingSeek===null){wanted=v.currentTime;refresh(wanted)}
  if(!v.paused)raf=requestAnimationFrame(run)
 }
 function paint(){
  btn.classList.toggle('running',playing);
  btn.setAttribute('aria-label',playing?label.replace('Play','Pause'):label);
 }
 function clearWatch(){clearTimeout(timer);timer=undefined}
 function watch(){
  clearWatch();
  const generation=epoch;
  timer=setTimeout(()=>{if(generation===epoch)fail()},15000);
 }
 function stopStream(){
  clearWatch();clearTimeout(seekTimer);seekTimer=undefined;stream?.destroy();stream=null;
 }
 function pause(){playing=false;v.pause();paint();if(loaded&&pendingSeek===null&&!v.seeking&&v.readyState>=2)clearWatch()}
 function play(){
  playing=true;paint();
  if(!loaded){load();return}
  if(pendingSeek!==null){applySeek();return}
  v.play().catch(e=>{if(loaded&&v.paused&&e.name!=='AbortError'){playing=false;paint()}});
 }
 // Some WebKit engines ignore a seek issued at loadedmetadata. Keep the
 // requested decision until the decoded frame actually reaches it.
 function applySeek(){
  if(!loaded||pendingSeek===null)return;
  clearTimeout(seekTimer);seekTimer=undefined;
  const target=Math.min(pendingSeek,v.duration);
  if(!v.seeking&&v.readyState>=2&&Math.abs(v.currentTime-target)<=.025){
   pendingSeek=null;wanted=v.currentTime;refresh(wanted);message();clearWatch();
   if(playing&&visible&&!document.hidden)play();
   return;
  }
  if(timer===undefined)watch();
  if(!v.seeking&&v.readyState>=2&&v.seekable.length){
   try{v.currentTime=target}catch{}
  }
  const generation=epoch;
  seekTimer=setTimeout(()=>{if(generation===epoch)applySeek()},400);
 }
 function ready(){
  if(!Number.isFinite(v.duration)||v.duration<=0||loaded||failed)return;
  loaded=true;loading=false;slider.max=v.duration;
  if(Math.abs(wanted-v.currentTime)>.009)pendingSeek=wanted;
  if(pendingSeek!==null)applySeek();
  else{
   if(playing&&visible&&!document.hidden)play();
   if(v.readyState>=2&&!v.seeking){message();clearWatch()}
  }
 }
 function seek(t){
  pause();wanted=t;pendingSeek=t;refresh(t);
  if(loaded){watch();applySeek()}else load();
 }
 function fail(){
  if(failed)return;
  if(index+1<sources.length){openSource(index+1);return}
  stopStream();failed=true;loading=false;loaded=false;pause();
  message('Recording unavailable. Press play to retry.');
 }
 async function openSource(i){
  const generation=++epoch;
  index=i;loaded=false;loading=true;failed=false;pendingSeek=wanted>0?wanted:null;
  stopStream();v.pause();v.removeAttribute('src');v.load();
  if(v.dataset.poster)v.poster=v.dataset.poster;
  v.preload='auto';
  const source=sources[i];message(i?'Loading recording…':'Loading replay…');watch();
  try{
   if(source.type==='mp4'){v.src=source.url;return}
   // WebKit can play HLS natively even when MediaSource exists.
   if(v.canPlayType('application/vnd.apple.mpegurl')){v.src=source.url;return}
   const Hls=await loadHls();
   if(generation!==epoch)return;
   if(!Hls.isSupported()){fail();return}
   stream=new Hls({startLevel:0,maxBufferLength:8,maxMaxBufferLength:14,backBufferLength:8,capLevelToPlayerSize:true});
   stream.on(Hls.Events.ERROR,(_,data)=>{if(generation===epoch&&data.fatal)fail()});
   stream.loadSource(source.url);stream.attachMedia(v);
  }catch{if(generation===epoch)fail()}
 }
 function load(){
  if(loading||loaded)return;
  if(!sources.length){failed=true;pause();message('Recording unavailable.');return}
  openSource(0);
 }
 v.addEventListener('loadedmetadata',ready);
 v.addEventListener('durationchange',()=>{if(v.readyState>=1&&v.duration>0)ready()});
 v.addEventListener('error',()=>{if(v.error)fail()});
 function playable(){if(!loaded)return;if(pendingSeek!==null){applySeek();return}if(!v.seeking){message();clearWatch()}}
 v.addEventListener('loadeddata',playable);
 v.addEventListener('canplay',playable);
 function stalled(){if(!failed&&(playing||v.seeking||v.readyState<2)){message('Loading recording…');if(timer===undefined)watch()}}
 v.addEventListener('waiting',stalled);
 v.addEventListener('stalled',stalled);
 v.addEventListener('seeked',()=>{if(!loaded||v.seeking)return;if(pendingSeek!==null){applySeek();return}if(v.readyState>=2){message();clearWatch()}else if(timer===undefined)watch();wanted=v.currentTime;refresh(wanted)});
 v.addEventListener('playing',()=>{message();clearWatch();playing=true;paint();cancelAnimationFrame(raf);run()});
 v.addEventListener('pause',()=>{cancelAnimationFrame(raf);if(loaded&&v.paused&&pendingSeek===null){playing=false;paint()}});
 v.addEventListener('ended',pause);
 btn.onclick=v.onclick=()=>playing?pause():play();
 slider.oninput=()=>{if(!hero)selected=null;seek(+slider.value)};
 refresh(wanted);paint();
 const preload=new IntersectionObserver(([entry])=>{
  if(!entry.isIntersecting)return;
  preload.disconnect();
  if(!save&&(!hero||!reduced.matches))load();
 },{rootMargin:'150px 0px'});
 preload.observe(root);
 new IntersectionObserver(([e])=>{
  visible=e.isIntersecting;
  if(!visible){if(loaded||index>=0)pause()}
  else if(playing&&loaded&&!document.hidden)play();
 }).observe(root);
 reduced.addEventListener('change',()=>{if(reduced.matches)pause()});
 document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});
 return {play,pause,seek};
}
const demo=$('#demo'), movie=$('#demo video');
const main=player(demo,renderRoad),inspector=player($('#inspect'),renderActions);
const sounds=all('.sound'),videos=[movie,film];
function setSound(on){
 videos.forEach(v=>v.muted=!on);
 sounds.forEach(b=>{b.textContent=on?'Sound on':'Sound off';pressed(b,on);b.setAttribute('aria-label',on?'Mute game sound':'Unmute game sound')});
}
sounds.forEach(b=>b.onclick=()=>setSound(movie.muted));
movie.addEventListener('play',()=>inspector.pause());
film.addEventListener('play',()=>main.pause());
setSound(false);
function jump(n){
 const i=TM.frameToDecision.indexOf(n);if(i<0)return;
 selected=null;
 inspector.seek((i+.08)/TM.fps);readScore();
}
if(viewState.read('score',['q','diff'])==='diff'){
 gapMode=true;all('[data-score]').forEach(b=>pressed(b,b.dataset.score==='diff'));shade();readScore();
}
const moment=viewState.read('moment',moments.map(b=>+b.dataset.step),60);
if(moment!==60)jump(moment);
moments.forEach(b=>b.onclick=()=>{jump(+b.dataset.step);viewState.save('inspect',{moment:b.dataset.step})});
for(const [id,direction] of [['prev',-1],['next',1]])$('#'+id).onclick=()=>jump(frame.decision+direction);
$('#inspect').addEventListener('inspect-time',e=>{
 $('#backToLines').hidden=false;
 const target=TM.frames.findIndex(r=>r.t>=e.detail-.025);
 jump(target<0?TM.frames.length-1:target);
});
$('.restart').onclick=()=>{main.seek(0);main.play()};
$('.speed').onclick=e=>{
 const speeds=[1,.5,.25];
 movie.playbackRate=speeds[(speeds.indexOf(movie.playbackRate)+1)%3];e.currentTarget.textContent=movie.playbackRate+'×';
};
$('.expand').onclick=()=>{
 if(document.fullscreenElement)document.exitFullscreen();
 else if(demo.requestFullscreen)demo.requestFullscreen().catch(()=>movie.webkitEnterFullscreen?.());
 else if(movie.webkitEnterFullscreen)movie.webkitEnterFullscreen();
 else movie.controls=true;
};
document.addEventListener('fullscreenchange',()=>$('.expand').setAttribute('aria-label',document.fullscreenElement?'Exit full screen':'Full screen'));
})();
