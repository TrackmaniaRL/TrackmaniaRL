(()=>{
const $=s=>document.querySelector(s),all=s=>[...document.querySelectorAll(s)];
const pressed=(el,on)=>el.setAttribute('aria-pressed',String(on));
const fill=el=>el.style.setProperty('--p',100*(el.value-el.min)/(el.max-el.min)+'%');

const menu=$('#menu'), menuBtn=$('#menuBtn');
function toggleMenu(open){
 menu.classList.toggle('open',open);menuBtn.setAttribute('aria-expanded',String(open));
}
menuBtn.onclick=()=>toggleMenu(!menu.classList.contains('open'));
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&menu.classList.contains('open')){toggleMenu(false);menuBtn.focus()}});
document.addEventListener('click',e=>{if(!menuBtn.contains(e.target))toggleMenu(false)});
const nav=all('nav a[href^="#"]');
menu.insertAdjacentHTML('beforeend','<a class="phone-only" href="'+$('.repo').href+'">GitHub</a>');
function track(){
 const y=scrollY, ratio=y/Math.max(1,document.documentElement.scrollHeight-innerHeight);
 $('#progress').style.transform='scaleX('+Math.min(1,ratio)+')';
 let active;
 for(const link of nav){if($(link.hash).getBoundingClientRect().top<=Math.max(145,Math.min(innerHeight*.3,210))) active=link}
 nav.forEach(link=>{if(active===link)link.setAttribute('aria-current','location');else link.removeAttribute('aria-current')});
}
addEventListener('scroll',track,{passive:true});track();
all('.circuit').forEach(el=>el.setAttribute('d',TM.track));
const route=TM.track.slice(1).trim().split(/\s+/);
function trace(fraction){
 const i=Math.round((route.length-1)*fraction);
 $('#trace').setAttribute('d','M'+route.slice(0,i+1).join(' '));
 const [cx,cy]=route[i].split(',');
 $('#finishDot').setAttribute('cx',cx);$('#finishDot').setAttribute('cy',cy);
}
trace(1);
const observer=new IntersectionObserver(entries=>{
 if(!entries[0].isIntersecting)return;
 observer.disconnect();
 if(matchMedia('(prefers-reduced-motion: reduce)').matches)return;
 const start=performance.now();
 function draw(now){const f=Math.max(0,Math.min(1,(now-start)/1700));trace(1-(1-f)**2);if(f<1)requestAnimationFrame(draw)}
 requestAnimationFrame(draw);
},{threshold:.25});
observer.observe($('.finish'));
document.addEventListener('click',async event=>{
 const btn=event.target.closest('[data-copy]');
 if(!btn)return;
 const node=$('#'+btn.dataset.copy);
 const original=btn.dataset.copy==='sample'?'Copy code':'Copy';
 try{
  await navigator.clipboard.writeText(node.textContent);
  btn.textContent='Copied';
 }catch{
  const range=new Range();range.selectNodeContents(node);
  const sel=getSelection();sel.removeAllRanges();sel.addRange(range);
  btn.textContent='Press Ctrl+C';
 }
 setTimeout(()=>btn.textContent=original,1800);
});
const params=[{"label":"Training target (transitions)","values":{"DSAC":"7168000","IQN":"7168000","QR-DQN":"7168000","FQF":"7168000","Q":"7168000","PPO":"7168000","TQC":"7168000","SAC":"7168000","REDQ":"7168000"},"note":"Configured target. Final counts can overshoot."},{"label":"Discount factor γ","values":{"DSAC":"0.995","IQN":"0.995","QR-DQN":"0.995","FQF":"0.995","Q":"0.995","PPO":"0.995","TQC":"0.995","SAC":"0.995","REDQ":"0.995"},"note":""},{"label":"Learning rate","values":{"DSAC":"0.0003","IQN":"0.0001","QR-DQN":"0.0001","FQF":"0.0001","Q":"0.0001","PPO":"0.0003","TQC":"0.0003","SAC":"0.0003","REDQ":"0.0003"},"note":""},{"label":"Batch / rollout","values":{"DSAC":"256 × 1","IQN":"256 × 1","QR-DQN":"256 × 1","FQF":"256 × 1","Q":"256 × 1","PPO":"1 × 2048, minibatch 256","TQC":"256 × 1","SAC":"256 × 1","REDQ":"256 × 1"},"note":"PPO batch and sequence specify its on-policy rollout, not the optimization minibatch."},{"label":"Warm-up transitions","values":{"DSAC":"10000","IQN":"10000","QR-DQN":"10000","FQF":"10000","Q":"10000","PPO":"0","TQC":"10000","SAC":"10000","REDQ":"10000"},"note":""},{"label":"N-step return","values":{"DSAC":"1","IQN":"1","QR-DQN":"1","FQF":"1","Q":"1","PPO":"Not applicable: PPO uses GAE","TQC":"1","SAC":"1","REDQ":"1"},"note":""},{"label":"Replay / buffer capacity","values":{"DSAC":"Replay: 1000000","IQN":"Replay: 1000000","QR-DQN":"Replay: 1000000","FQF":"Replay: 1000000","Q":"Replay: 1000000","PPO":"On-policy buffer: 2048","TQC":"Replay: 1000000","SAC":"Replay: 1000000","REDQ":"Replay: 1000000"},"note":""},{"label":"Updates per transition (configured)","values":{"DSAC":"0.25","IQN":"0.25","QR-DQN":"0.25","FQF":"0.25","Q":"0.25","PPO":"Not applicable: on-policy","TQC":"0.25","SAC":"0.25","REDQ":"0.25"},"note":"The PPO field is not presented as an off-policy update ratio."},{"label":"Actor ε schedule (configured)","values":{"DSAC":"Not applicable","IQN":"0.3 → 0.01 / 500000","QR-DQN":"0.3 → 0.01 / 500000","FQF":"0.3 → 0.01 / 500000","Q":"0.3 → 0.01 / 500000","PPO":"Not applicable","TQC":"Not applicable","SAC":"Not applicable","REDQ":"Not applicable"},"note":"For discrete value agents only. Actor-side configuration, not final evaluation exploration."},{"label":"Target update","values":{"DSAC":"τ = 0.005","IQN":"Every 1000 updates","QR-DQN":"Every 1000 updates","FQF":"Every 1000 updates","Q":"Every 1000 updates","PPO":"Not applicable","TQC":"τ = 0.005","SAC":"τ = 0.005","REDQ":"τ = 0.005"},"note":""},{"label":"PPO clip / GAE λ","values":{"DSAC":"Not applicable","IQN":"Not applicable","QR-DQN":"Not applicable","FQF":"Not applicable","Q":"Not applicable","PPO":"0.2 / 0.95","TQC":"Not applicable","SAC":"Not applicable","REDQ":"Not applicable"},"note":""},{"label":"PPO update epochs","values":{"DSAC":"Not applicable","IQN":"Not applicable","QR-DQN":"Not applicable","FQF":"Not applicable","Q":"Not applicable","PPO":"10","TQC":"Not applicable","SAC":"Not applicable","REDQ":"Not applicable"},"note":""},{"label":"Distributional head","values":{"DSAC":"Not applicable","IQN":"Train / target / eval: 64 / 64 / 32","QR-DQN":"Fixed quantiles: 64","FQF":"Learned fractions: 64","Q":"Not applicable","PPO":"Not applicable","TQC":"Drop per critic: 2, quantile count unverified","SAC":"Not applicable","REDQ":"Not applicable"},"note":""},{"label":"PPO entropy / value coefficient","values":{"DSAC":"Not applicable","IQN":"Not applicable","QR-DQN":"Not applicable","FQF":"Not applicable","Q":"Not applicable","PPO":"0.01 / 0.5","TQC":"Not applicable","SAC":"Not applicable","REDQ":"Not applicable"},"note":""},{"label":"PPO max gradient norm","values":{"DSAC":"Not applicable","IQN":"Not applicable","QR-DQN":"Not applicable","FQF":"Not applicable","Q":"Not applicable","PPO":"0.5","TQC":"Not applicable","SAC":"Not applicable","REDQ":"Not applicable"},"note":""},{"label":"Number of critics","values":{"DSAC":"2","IQN":"Not applicable","QR-DQN":"Not applicable","FQF":"Not applicable","Q":"Not applicable","PPO":"Not applicable","TQC":"2","SAC":"2","REDQ":"10"},"note":""},{"label":"Initial temperature α","values":{"DSAC":"0.2","IQN":"Not applicable","QR-DQN":"Not applicable","FQF":"Not applicable","Q":"Not applicable","PPO":"Not applicable","TQC":"0.2","SAC":"0.2","REDQ":"Fixed: steering 0.2; gas/brake 0.002"},"note":""},{"label":"Target entropy","values":{"DSAC":"0.98 × ln(78)","IQN":"Not applicable","QR-DQN":"Not applicable","FQF":"Not applicable","Q":"Not applicable","PPO":"Not applicable","TQC":"-3.0","SAC":"-3","REDQ":"Not applicable: fixed weights"},"note":""},{"label":"DSAC critic clip / entropy penalty","values":{"DSAC":"0.5 / 0.5","IQN":"Not applicable","QR-DQN":"Not applicable","FQF":"Not applicable","Q":"Not applicable","PPO":"Not applicable","TQC":"Not applicable","SAC":"Not applicable","REDQ":"Not applicable"},"note":""},{"label":"REDQ target critic subset","values":{"DSAC":"Not applicable","IQN":"Not applicable","QR-DQN":"Not applicable","FQF":"Not applicable","Q":"Not applicable","PPO":"Not applicable","TQC":"Not applicable","SAC":"Not applicable","REDQ":"2"},"note":""},{"label":"REDQ policy update interval","values":{"DSAC":"Not applicable","IQN":"Not applicable","QR-DQN":"Not applicable","FQF":"Not applicable","Q":"Not applicable","PPO":"Not applicable","TQC":"Not applicable","SAC":"Not applicable","REDQ":"20 critic updates"},"note":""}];
TM.finalTransitions=Object.freeze({'IQN':7168014,'QR-DQN':7168071,'FQF*':7168098,'Q':7168120,'PPO':7168000,'DSAC':7169236,'TQC':7169210,'SAC':7169223,'REDQ':7168020});
params.splice(1,0,{label:'Final transitions',values:Object.fromEntries(Object.entries(TM.finalTransitions).map(([name,n])=>[name.replace('*',''),n.toLocaleString('en-US')]))});
const selectors=[$('#configA'),$('#configB')];
const configName=name=>name.replace('*','');
function compare(){
 const [a,b]=selectors.map(el=>el.value);
 $('#aName').textContent=a;
 $('#bName').textContent=b;
 $('#params').innerHTML=params.map(p=>{
  const av=p.values[configName(a)],bv=p.values[configName(b)];
  if([av,bv].every(t=>!t||t==='Not applicable'))return '';
  return '<tr><td>'+p.label+'</td><td>'+(av||'—')+'</td><td>'+(bv||'—')+'</td></tr>';
 }).join('');
}
selectors.forEach((s,i)=>{
 TM.models.forEach(m=>s.add(new Option(m.name,m.name)));
 s.value=viewState.read(s.id,TM.models.map(m=>m.name),i?'QR-DQN':'IQN');
 s.onchange=()=>{compare();viewState.save('settings',{[s.id]:s.value})};
});compare();
let lastWidth;
new ResizeObserver(([e])=>{if(lastWidth!==e.contentRect.width){lastWidth=e.contentRect.width;$('#swarm').draw?.()}}).observe($('#swarm'));
let selected=viewState.read('agent',TM.models.map(m=>m.name),'IQN');
let mode=viewState.read('controls',['all','discrete','continuous']);
const initialEnv=viewState.read('test',['game','headless']);
all('[data-mode]').forEach(b=>pressed(b,b.dataset.mode===mode));
const continuous=new Set(['PPO','SAC','TQC','REDQ']);
const control=name=>continuous.has(name)?'continuous':'discrete';
function results(env,restore=false){
 all('[data-env]').forEach(b=>pressed(b,b.dataset.env===env));
 const x=t=>6+(t-33)*24;
 const swarm=$('#swarm'),distribution=$('.distribution');
 $('#times').after(distribution);distribution.hidden=phoneLayout.matches;
 const rows=TM.models.filter(m=>mode==='all'||mode===control(m.name)).map(m=>{
  const a=m[env].times;
  return {name:m.name,a,best:Math.min(...a),mean:a.reduce((s,n)=>s+n,0)/a.length};
 }).sort((a,b)=>a.mean-b.mean);
 $('#times').innerHTML=rows.map(({name,a,best,mean})=>'<button class="tab" data-agent="'+name+'"><span>'+name+'</span><span>'+a.length+'/30</span><svg aria-hidden="true" class="spread" preserveAspectRatio="none" viewBox="0 0 340 24"><path d="M6 12H334" stroke="#dedfe0"/>'+a.map(t=>'<rect x="'+(x(t)-3)+'" y="9" width="6" height="6" fill="#435563" opacity=".65"/>').join('')+'<path d="M'+x(mean)+' 5v14" stroke="#171819" stroke-width="3"/>'+(env==='game'?'<path d="M'+x(35.2)+' 2v20" stroke="#748d15" stroke-width="2"/>':'')+'</svg><span>'+best.toFixed(2)+' s</span><span>'+mean.toFixed(3)+' s</span></button>').join('');
 const agents=all('#times button');
 function inspect(i,expand=false){
  if(phoneLayout.matches&&(expand||restore)){
   const wasOpen=!distribution.hidden&&distribution.previousElementSibling===agents[i];
   distribution.hidden=wasOpen;
   if(!wasOpen)agents[i].after(distribution);
   $('#all-times').open=false;
   if(expand&&!wasOpen)requestAnimationFrame(()=>{
    const r=agents[i].getBoundingClientRect();
    if(r.top<70||distribution.getBoundingClientRect().bottom>innerHeight-20)agents[i].scrollIntoView({block:'start'});
   });
  }
  agents.forEach((b,j)=>{
   if(phoneLayout.matches)b.setAttribute('aria-expanded',String(j===i&&!distribution.hidden));
   else b.removeAttribute('aria-expanded');
  });
  const row=rows[i];selected=row.name;
  if(expand)viewState.save('ranking',{agent:distribution.hidden?null:selected});
  agents.forEach((el,j)=>pressed(el,j===i));
  const times=row.a.slice().sort((a,b)=>a-b);
  $('#distHead').textContent=selected+' lap times';
  $('#distNote').textContent=env==='game'?times.filter(t=>t<35.2).length+' of 30 attempts beat 35.20 s':'Times rounded to 50 ms';
  const mid=Math.floor(times.length/2), median=times.length%2?times[mid]:(times[mid-1]+times[mid])/2;
  const sd=Math.sqrt(times.reduce((acc,t)=>acc+(t-row.mean)**2,0)/times.length);
  $('#dist-summary').innerHTML=[['Median',median.toFixed(3)+' s'],['Std. dev.',sd.toFixed(3)+' s'],['Slowest',times.at(-1).toFixed(2)+' s'],['DNF',30-times.length]].map(([label,value])=>'<span>'+label+' <b>'+value+'</b></span>').join('');
  function drawSwarm(){
   const w=swarm.clientWidth;
   if(!w)return;
   const lo=Math.min(times[0],env==='game'?35.20:times[0]),hi=Math.max(times.at(-1),env==='game'?35.20:times.at(-1));
   const span=Math.max(.4,hi-lo),start=(lo+hi)/2-.6*span,end=start+1.2*span;
   const px=t=>22+(w-44)*(t-start)/(end-start);
   const piles=[],dots=[];
   const flat=times[0]===times.at(-1);
   const r=w<520?4:5;
   times.forEach(t=>{
    let x=px(t),lane=0;
    while(piles[lane]!==undefined&&x-piles[lane]<2*r+2)lane++;
    piles[lane]=x;dots.push({x,lane,t});
   });
   const baseline=flat?61:Math.max(82,40+piles.length*(2*r+2));
   const markers=flat?'<rect x="'+(px(times[0])-6)+'" y="29" width="12" height="12" fill="#526919"/><text x="'+(px(times[0])+15)+'" y="40">'+times.length+' laps</text>':dots.map(({x,lane,t})=>'<rect x="'+(x-r)+'" y="'+(baseline-10-lane*(r*2+2)-r)+'" fill="'+(t<35.2?'#627d1c':'#353b40')+'" width="'+(2*r)+'" height="'+(2*r)+'"><title>'+t.toFixed(2)+' s</title></rect>').join('');
   const ref=env==='game'?'<path d="M'+px(35.2)+' 24V'+baseline+'" stroke="#748d15" stroke-width="1.7"/><text y="16" text-anchor="'+(px(35.2)>w/2?'end':'start')+'" x="'+px(35.2)+'">My best 35.20 s</text>':'';
   const ticks=flat?[times[0]]:zoomTicks(start,end,w<520?3:7);
   swarm.innerHTML='<svg viewBox="0 0 '+w+' '+(baseline+32)+'" role="img" aria-label="'+selected+' '+times.length+' finishes from '+times[0].toFixed(2)+' to '+times.at(-1).toFixed(2)+' seconds"><path stroke="#bfc4c7" d="M10 '+baseline+'H'+(w-10)+'"/>'+ref+markers+ticks.map(t=>'<text x="'+px(t)+'" y="'+(baseline+22)+'" text-anchor="middle">'+t.toFixed(2)+' s</text>').join('')+'</svg>';
  }
  swarm.draw=drawSwarm;drawSwarm();
  $('#dots').innerHTML=Array.from({length:30},(_,j)=>{
   const t=times[j];
   return '<span class="'+(!t?'miss':t===row.best?'best':'')+'">'+(t?t.toFixed(2):'DNF')+'</span>';
  }).join('');
 }
 agents.forEach((b,i)=>b.onclick=()=>inspect(i,true));
 inspect(Math.max(0,rows.findIndex(m=>m.name===selected)));

}
all('[data-mode]').forEach(b=>b.onclick=()=>{
 mode=b.dataset.mode;
 all('[data-mode]').forEach(el=>pressed(el,el===b));
 results($('[data-env][aria-pressed=true]').dataset.env);
 viewState.save('ranking',{controls:mode,agent:null});
});
all('[data-env]').forEach(b=>b.onclick=()=>{results(b.dataset.env);viewState.save('ranking',{test:b.dataset.env,agent:phoneLayout.matches?null:selected})});
results(initialEnv,!!new URLSearchParams(location.search).get('agent'));
phoneLayout.addEventListener('change',()=>results($('[data-env][aria-pressed=true]').dataset.env));
})();
