(()=>{
const $=s=>document.querySelector(s),all=s=>[...document.querySelectorAll(s)];
const pressed=(el,on)=>el.setAttribute('aria-pressed',String(on));
const fill=el=>el.style.setProperty('--p',100*(el.value-el.min)/(el.max-el.min)+'%');
const turn=v=>v===0?'Straight':Math.round(Math.abs(v)*100)+'% '+(v>0?'right':'left');
const line=pts=>'M'+pts.map(([x,y])=>x.toFixed(2)+','+y.toFixed(2)).join('L');
// Centreline sample matched to each recorded local road observation.
const trackSamples=[0,0,0,0,0,0,0,0,0,0,0,0,1,1,2,2,3,3,4,4,5,6,7,8,8,9,10,11,12,13,14,15,17,18,19,20,21,23,24,26,27,28,30,31,32,34,35,37,38,40,41,43,45,46,48,50,51,53,55,57,59,60,62,64,66,67,69,71,72,74,75,77,78,80,82,85,87,90,95,100,104,110,115,118,120,123,124,126,127,129,130,132,134,136,138,141,143,146,149,152,155,158,161,164,167,170,173,177,180,183,186,189,192,195,198,201,203,206,208,211,213,216,219,222,225,228,231,234,238,241,245,248,252,255,259,262,266,269,272,275,278,281,284,287,290,293,296,299,303,307,314,317,321,325,329,331,336,340,344,346,351,355,359,363,366,371,374,379,382,388,393,395,399,402,407,411,415,419,422,426,432,435,438,442,447,451,455,460,464,467,470,475,480,482,488,490,496,499,504,508,511,516,520,524,528,533,535,541,545,550,554,558,563,567,571,576,580,584,589,593,597,602,606,610,615,619,623,627,631,636,652,655,659,663,668,673,678,683,688,694,699,705,710,715,720,725,729,732,736,740,743,747,751,755,758,762,765,768,772,775,778,781,783,786,789,791,793,796,798,800,802,804,806,809,812,816,820,823,826,829,831,833,834,836,838,840,841,843,845,847,849,851,853,854,856,858,859,860,862,863,865,867,869,873,877,883,888,894,898,900,903,905,907,908,910,911,912,913,915,917,917,920,921,923,925,928,930,933,935,938,940,943,945,948,951,953,956,958,961,964,966,969,972,975,977,980,983,986,989,992,995,998,1001,1004,1007,1010,1013,1016,1019,1022,1025,1028,1031,1035,1039,1041,1045,1045,1049,1053,1054,1058,1061,1065,1069,1072,1074,1077,1082,1082,1088,1090,1093,1096,1099,1103,1106,1109,1112,1116,1119,1122,1125,1129,1132,1135,1139,1142,1146,1149,1152,1156,1159,1163,1166,1170,1174,1177,1181,1184,1188,1191,1195,1198,1201,1204,1208,1211,1214,1218,1221,1225,1229,1233,1237,1241,1245,1249,1254,1258,1263,1267,1271,1276,1280,1283,1287,1291,1295,1299,1303,1307,1311,1314,1318,1322,1326,1329,1333,1337,1340,1344,1348,1351,1355,1359,1363,1366,1370,1374,1377,1381,1385,1388,1392,1395,1398,1404,1416,1423,1427,1429,1432,1436,1439,1443,1448,1453,1458,1463,1468,1473,1478,1483,1488,1493,1497,1501,1504,1508,1512,1517,1522,1527,1532,1537,1543,1548,1554,1559,1565,1569,1574,1578,1581,1585,1589,1592,1596,1600,1604,1608,1612,1616,1619,1623,1627,1630,1633,1637,1640,1643,1646,1650,1653,1656,1659,1663,1666,1670,1673,1676,1680,1683,1687,1690,1694,1697,1700,1703,1706,1709,1712,1715,1717,1719,1721,1723,1724,1726,1727,1728,1730,1731,1733,1735,1739,1743,1749,1755,1762,1766,1769,1772,1774,1775,1777,1778,1779,1781,1783,1784,1786,1788,1790,1792,1794,1797,1799,1801,1803,1806,1808,1810,1813,1815,1818,1820,1823,1825,1828,1830,1833,1835,1838,1840,1843,1845,1848,1851,1853,1857,1859,1862,1865,1867,1870,1874,1878,1880,1883,1886,1890,1893,1895,1900,1903,1907,1910,1913,1919,1920,1925,1929,1932,1936,1940,1944,1948,1951,1955,1959,1964,1966,1970,1974,1978,1982,1986,1990,1993,1997,2001,2005,2009,2013,2017,2021,2025,2029,2033,2037,2041,2045,2049,2053,2057,2061,2065,2069,2073,2077,2081,2085,2088,2091,2095,2098,2102,2106,2110,2114,2119,2124,2128,2133,2139,2144,2149,2154,2159,2163,2168];
const sampleIndex=new Map(TMStudy.frames.map((f,i)=>[f,i]));
const miniRoute=TM.track.slice(1).trim().split(/\s+/).map(s=>s.split(',').map(Number));
function locateCar(t,frame){
 const i=sampleIndex.get(frame),next=TMStudy.frames[i+1];
 const fraction=next?Math.max(0,Math.min(1,(t-frame.t)/(next.t-frame.t))):0;
 const m=trackSamples[i]+fraction*((trackSamples[i+1]??trackSamples[i])-trackSamples[i]);
 const k=Math.min(miniRoute.length-2,Math.floor(m/5)),a=miniRoute[k],b=miniRoute[k+1];
 const u=(m-k*5)/Math.min(5,2168-k*5);
 $('#liveCar').setAttribute('cx',a[0]+u*(b[0]-a[0]));
 $('#liveCar').setAttribute('cy',a[1]+u*(b[1]-a[1]));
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
 52:'QR-DQN holds the accelerator and steers two thirds of the way left. Four decisions later it reaches full lock.',
 62:'At full left lock, the score was 83.661 on the throttle alone and 83.797 with the brake on too.',
 142:'With the wheel straight and the accelerator down, QR-DQN taps the brake three decisions in a row.',
 670:'With less than a second to go, QR-DQN holds full right lock and keeps accelerating.'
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
 const note=captions[frame.decision]||'Select a move to see its score. A negative gap means QR-DQN expected less reward from that move.';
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
   const response=await fetch(v.dataset.src);
   if(!response.ok)throw Error('Recording');
   const blob=await response.blob();
   if(blobURL)URL.revokeObjectURL(blobURL);
   blobURL=URL.createObjectURL(blob);
   v.src=blobURL;v.preload='auto';
  }catch{fail()}
 }
 async function load(){
  if(loading||loaded)return;
  loading=true;
  if(v.dataset.poster)v.poster=v.dataset.poster;
  if(!hero||save||fallback){localFile();return}
  message('Loading replay…');
  const playlist='assets/drive/index.m3u8';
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
function jump(n){
 const i=TM.frameToDecision.indexOf(n);if(i<0)return;
 selected=null;
 inspector.seek((i+.08)/TM.fps);readScore();
}
if(viewState.read('score',['q','diff'])==='diff'){
 gapMode=true;all('[data-score]').forEach(b=>pressed(b,b.dataset.score==='diff'));shade();readScore();
}
const moment=viewState.read('moment',moments.map(b=>+b.dataset.step),62);
if(moment!==62)jump(moment);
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
