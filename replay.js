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
 60:'At two-thirds left steering, the chosen throttle-and-brake action scores 80.952; throttle alone scores 80.644.',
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
// The host may ignore byte-range requests. Use segments for the opening film
// and a fully seekable blob for the frame-by-frame inspector.
let replayBlob;
async function getReplayBlob(url){
 if(!replayBlob)replayBlob=fetch(url).then(r=>{if(!r.ok)throw Error('Recording');return r.blob()}).catch(e=>{replayBlob=null;throw e});
 return replayBlob;
}
function player(root,render){
 const v=root.querySelector('video'), btn=root.querySelector('.play'), slider=root.querySelector('input'), label=btn.getAttribute('aria-label');
 const hero=root.id==='demo', status=document.createElement('div');
 status.className='video-status';status.setAttribute('role','status');status.hidden=true;
 if(hero)v.parentElement.append(status);
 else{const wrap=document.createElement('div');wrap.className='footage';v.replaceWith(wrap);wrap.append(v,status)}
 const reduced=matchMedia('(prefers-reduced-motion: reduce)');
 const save=navigator.connection?.saveData;
 let raf,wanted=+slider.value,playing=hero&&!reduced.matches&&!save&&!location.hash&&!document.hidden;
 let loaded=false,loading=false,blobURL,stream,fallback=false,failed=false,visible=false;
 function message(text=''){status.hidden=!text;status.textContent=text}
 function refresh(t){
  slider.value=t;fill(slider);render(t);root.querySelector('output').textContent=t.toFixed(2)+' s';
 }
 function run(){
  if(!v.seeking){wanted=v.currentTime;refresh(wanted)}
  if(!v.paused)raf=requestAnimationFrame(run)
 }
 function paint(){
  btn.classList.toggle('running',playing);
  btn.setAttribute('aria-label',playing?label.replace('Play','Pause'):label);
 }
 function pause(){playing=false;v.pause();paint()}
 function play(){
  playing=true;paint();
  if(!loaded){load();return}
  v.play().catch(()=>{if(loaded&&v.paused){playing=false;paint()}});
 }
 function ready(){
  if(!Number.isFinite(v.duration)||loaded)return;
  loaded=true;loading=false;slider.max=v.duration;
  if(wanted>0)v.currentTime=Math.min(wanted,v.duration);
  if(playing&&visible&&!document.hidden)play();else pause();
 }
 function seek(t){
  pause();wanted=t;refresh(t);
  if(loaded)v.currentTime=t;else load();
 }
 function fail(){
  if(failed)return;
  if(!fallback){localFile();return}
  // Some WebKit players can decode the MP4 only from its original URL.
  if(blobURL&&v.src===blobURL){
   URL.revokeObjectURL(blobURL);blobURL=null;
   loaded=false;loading=true;v.preload='auto';v.src=v.dataset.src;
   return;
  }
  failed=true;loading=false;loaded=false;pause();
  message('Recording unavailable. Press play to retry.');
 }
 async function localFile(){
  if(fallback&&!failed)return;
  fallback=true;failed=false;loaded=false;loading=true;
  stream?.destroy();stream=null;
  message('Loading recording…');
  try{
   const blob=await getReplayBlob(v.dataset.src);
   if(blobURL)URL.revokeObjectURL(blobURL);
   blobURL=URL.createObjectURL(blob);
   v.src=blobURL;v.preload='auto';
  }catch{fail()}
 }
 async function load(){
  if(loading||loaded)return;
  loading=true;
  if(v.dataset.poster)v.poster=v.dataset.poster;
  if(!v.dataset.playlist||save||fallback){localFile();return}
  message('Loading replay…');
  const playlist=v.dataset.playlist;
  if(!window.MediaSource&&v.canPlayType('application/vnd.apple.mpegurl')){
   v.preload='auto';v.src=playlist;
  }else{
   try{
    if(!window.Hls)await new Promise((ok,no)=>{
     const script=document.createElement('script');script.onload=ok;script.onerror=no;script.src='assets/hls.min.js';document.head.appendChild(script);
    });
    if(!window.Hls?.isSupported()){
     if(v.canPlayType('application/vnd.apple.mpegurl')){v.preload='auto';v.src=playlist}
     else localFile();
     return;
    }
    stream=new Hls({maxBufferLength:6,maxMaxBufferLength:12,backBufferLength:8});
    stream.on(Hls.Events.ERROR,(_,data)=>{if(data.fatal&&!fallback)localFile()});
    stream.loadSource(playlist);stream.attachMedia(v);
   }catch{localFile()}
  }
 }
 v.addEventListener('loadedmetadata',ready);
 v.addEventListener('durationchange',()=>{if(v.readyState>=1&&v.duration>0)ready()});
 v.addEventListener('error',fail);
 v.addEventListener('canplay',()=>message());
 v.addEventListener('waiting',()=>{if(!failed)message('Loading recording…')});
 v.addEventListener('seeked',()=>{if(!v.seeking){message();refresh(v.currentTime)}});
 v.addEventListener('playing',()=>{message();playing=true;paint();cancelAnimationFrame(raf);run()});
 v.addEventListener('pause',()=>{cancelAnimationFrame(raf);if(loaded&&v.paused){playing=false;paint()}});
 v.addEventListener('ended',pause);
 btn.onclick=v.onclick=()=>playing?pause():play();
 slider.oninput=()=>{if(!hero)selected=null;seek(+slider.value)};
 refresh(wanted);paint();
 const preload=new IntersectionObserver(([entry])=>{
  if(!entry.isIntersecting)return;
  preload.disconnect();
  if(!save&&(!hero||!reduced.matches))load();
 },{rootMargin:'350px 0px'});
 preload.observe(root);
 new IntersectionObserver(([e])=>{
  visible=e.isIntersecting;
  if(!visible)pause();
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
