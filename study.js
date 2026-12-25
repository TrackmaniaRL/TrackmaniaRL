(()=>{
'use strict';
const $=s=>document.querySelector(s),all=s=>[...document.querySelectorAll(s)];
const press=(el,on)=>el.setAttribute('aria-pressed',String(on));
const fill=el=>el.style.setProperty('--p',100*(el.value-el.min)/(el.max-el.min)+'%');
const fmt=n=>n.toLocaleString('en-US');
const source='https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/';
const install='python -m pip install trackmaniarl==1.5.2';
const lessons={
 cpu:{
   file:'first_run.py',title:'Train a DQN on your CPU',
   text:'The model learns to pick the lit position out of three. Install the library, download the file and run <code>python first_run.py</code> in a fresh directory.',
   code:"from trackmaniarl import (\n    cpu_dqn, evaluate, fit, initial_policy, load_policy,\n)\nfrom trackmaniarl.recipes.cpu import CueEnvironment\n\nspec = cpu_dqn()\nprint(evaluate(initial_policy(spec), CueEnvironment()))\n\nrun = fit(spec, directory=\"first-run\")\nprint(run.last_checkpoint)\n\nactor = load_policy(run.policy_path)\nprint(evaluate(actor, CueEnvironment()))",
   groups:[[0,'Set a baseline','The untrained model plays four episodes of 12 decisions each. A hit earns two points and a miss costs one.'],[7,'Train the policy','After 192 steps and 180 updates, the example saves a checkpoint and a policy.'],[10,'Test the saved policy','The script loads the saved policy and tests it on four fresh episodes. With the default seed, the average score went from 0 to 24 out of 24.']]
 },
 train:{
   file:'Terminal',title:'Train on your own track',
   text:'Open your map in Trackmania and run these commands from your <a href="#connect">project directory</a>. Both the test and training take control of the car.',
   code:'uv run trackmaniarl validate run.yaml\nuv run trackmaniarl track check --config run.yaml\n\nuv run trackmaniarl smoke run.yaml --transitions 100\n\nuv run trackmaniarl train run.yaml',
   groups:[[0,'Check the setup','Check run.yaml, the connection to the game and the ID of the loaded map.'],[3,'Try 100 steps','Make sure the car responds to commands and the agent receives observations.'],[5,'Start training','Set the training budget in run.yaml. Keep the file and the matching code version with your checkpoints.']]
 },
 eval:{
   file:'Terminal',title:'Test a saved agent',
   text:'Replace RUN and CHECKPOINT with your run folder and saved checkpoint name. Use the same configuration and map as in training.',
   code:'uv run trackmaniarl benchmark run.yaml artifacts/RUN/checkpoints/CHECKPOINT.pt --trials 30 --min-finish-rate 1',
   groups:[[0,'Read the result','This check passes only if the agent finishes all 30 attempts. Open evaluation.json for individual results. Only finishes count towards the mean and median.']]
 }
};
function example(key,restore=false){
 const {file,title,text,code,groups}=lessons[key];
 const cpu=key==='cpu';
 all('[data-example]').forEach(b=>press(b,b.dataset.example===key));
 $('#lesson').innerHTML='<h4>'+title+'</h4><p>'+text+'</p>'+(cpu?'<div class="install"><code id="pip"></code><button data-copy="pip" aria-label="Copy install command">Copy</button></div>':'')+'<div class="code-guide">'+groups.map(([,label,note],i)=>'<button data-group="'+i+'">'+label+'</button><p>'+note+'</p>').join('')+'</div>';
 if(cpu)$('#pip').textContent=install;
 $('#filename').textContent=file;
 $('#sample').innerHTML=code.split('\n').map((line,i)=>'<span class="code-line" data-part="'+groups.findLastIndex(([n])=>n<=i)+'">'+line.replace(/\b(import|from|print|uv run trackmaniarl)\b/g,'<b>$1</b>')+'</span>').join('\n');
 $('#sample').parentElement.scrollLeft=0;
 $('#fileDownload').hidden=!cpu;
 $('#exampleGuide').href=source+(cpu?'readme/python-quickstart.md':'readme/quickstart.md'+(key==='eval'?'#evaluate-a-checkpoint':'#train-and-resume'));
 $('#exampleGuide').textContent=cpu?'Python guide':'Game setup guide';
 const buttons=all('#lesson button[data-group]');
 function highlight(b){
  buttons.forEach(a=>press(a,a===b));
  all('.code-line').forEach(line=>line.classList.toggle('current',line.dataset.part===b.dataset.group&&line.textContent.length>0));
  }
 buttons.forEach(b=>b.onclick=()=>{highlight(b);viewState.save('quickstart',{example:key,step:+b.dataset.group+1})});
 highlight(buttons[restore?viewState.read('step',buttons.map((_,i)=>i+1))-1:0]);
}
example(viewState.read('example',Object.keys(lessons)),true);
all('[data-example]').forEach(b=>b.onclick=()=>{example(b.dataset.example);viewState.save('quickstart',{example:b.dataset.example,step:null})});
document.addEventListener('click',e=>{if(e.target.closest('a[href="#connect"]'))$('#connect').open=true});
const time=$('#time'),weight=$('#weight');
viewState.restoreRange('bonus',weight);
viewState.restoreRange('time',time);
const saveBonus=()=>viewState.save('rewards',{bonus:weight.value,time:time.value});
weight.onchange=time.onchange=saveBonus;
const bonus=(t,k)=>Math.max(0,70+k*(35-t));
function recalc(){
 const t=+time.value,k=+weight.value;
 fill(time);fill(weight);
 all('[data-t]').forEach(b=>press(b,+b.dataset.t===t));
 all('[data-weight]').forEach(b=>press(b,+b.dataset.weight===k));
 $('#weight-value').textContent=k.toFixed(1)+' pts/s';
 $('#secs').textContent=t.toFixed(2)+' s';
 $('#pts').textContent=bonus(t,k).toFixed(2)+' pts';
 $('#math').textContent=!k?'The original rule gives every finish 70 points.':!bonus(t,k)?'The bonus has reached its floor of zero.':t===35?'At 35 seconds the adjustment is zero.':'70 '+(t>35?'−':'+')+' '+k.toFixed(1)+' × '+Math.abs(t-35).toFixed(2)+' = '+bonus(t,k).toFixed(2)+' points';
}
time.oninput=recalc;
all('[data-t]').forEach(b=>b.onclick=()=>{time.value=b.dataset.t;recalc();saveBonus()});
recalc();
async function rewardStudy(){
 const response=await fetch('assets/rewards.csv');
 const laps=(await response.text()).trim().split(/\r?\n/).slice(1).map(s=>s.split(',').map(Number)).sort((a,b)=>a[1]-b[1]);
 if(!response.ok||laps.length!==200)throw Error('Reward data unavailable');
 const f=laps.find(a=>a[0]===875),s=laps.find(a=>a[0]===884);
 const chart=$('#waterfall');
 function update(){
  recalc();
  const k=+weight.value,score=r=>r[2]-70+bonus(r[1],k);
  const pts=laps.map(score);
  let count=0,wins=0;
  for(let i=0;i<laps.length;i++)for(let j=i+1;j<laps.length;j++){
    if(laps[i][1]===laps[j][1])continue;
    count++;if(pts[i]>pts[j])wins++;
  }
  $('#agreement').textContent=(100*wins/count).toFixed(1)+'%';
  $('#pairs').textContent=fmt(wins)+' of '+fmt(count)+' pairs with different times';
  const base=s[2]-f[2],motion=s[3]-f[3],delta=score(s)-score(f);
  const rows=[['Forward motion',0,motion],['Time cost',motion,base],['Collisions',base,base],['Finish bonus',base,delta],['Net difference',0,delta]];
  const signed=v=>(v>0?'+':v<0?'−':'')+Math.abs(v).toFixed(2);
  const min=Math.min(-4,Math.floor(delta)),max=4,x=v=>100*(v-min)/(max-min);
  chart.innerHTML='<small>39.39 s lap minus 37.18 s lap, in points</small>'+rows.map(([label,a,b])=>{
   const style='--left:'+x(Math.min(a,b))+'%;--width:'+Math.abs(x(a)-x(b))+'%;--zero:'+x(0)+'%';
   return '<div class="effect" style="'+style+'"><span>'+label+'</span><i class="'+(b<a?'loss':'gain')+'"></i><b>'+signed(b-a)+'</b></div>';
  }).join('');
  chart.setAttribute('aria-label','Slower minus faster lap, in points. '+rows.map(([label,a,b])=>label+' '+signed(b-a)).join(', '));
  $('#r-fast').textContent=score(f).toFixed(2)+' pts';$('#r-slow').textContent=score(s).toFixed(2)+' pts';
  $('#verdict').textContent='The '+(delta>0?'slower':'faster')+' lap wins by '+Math.abs(delta).toFixed(2)+' points.';
 }
 weight.oninput=update;
 all('[data-weight]').forEach(b=>b.onclick=()=>{weight.value=b.dataset.weight;update();saveBonus()});
 update();
}
rewardStudy().catch(()=>{$('#pairs').textContent='Saved scores unavailable. Reload to try again.';weight.disabled=true;$('#verdict').textContent='The recorded laps are linked below.'});
})();
(()=>{
 const $=s=>document.querySelector(s),all=s=>[...document.querySelectorAll(s)];
 all('[data-open="cpu"]').forEach(a=>a.onclick=()=>$('[data-example="cpu"]').click());
 const screen=$('#demo .screen'),enlarge=$('#enlarge');
 function expand(on){
  screen.classList.toggle('more-space',on);
  enlarge.setAttribute('aria-pressed',String(on));
  enlarge.setAttribute('aria-label',on?'Show drive beside network':'Enlarge network activity');
  enlarge.textContent=on?'Show drive':'Enlarge network';
 }
 enlarge.onclick=()=>expand(!screen.classList.contains('more-space'));
 document.addEventListener('keydown',e=>{if(e.key==='Escape')expand(false)});
 new MutationObserver(()=>{if(screen.dataset.step!=='2')expand(false)}).observe(screen,{attributes:true,attributeFilter:['data-step']});
 const example=TMStudy.frames[51];
 function mirror(flip){
  all('[data-flip]').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.flip===flip)));
  const lanes=flip?example.road.slice().reverse().map(l=>l.map(([x,y])=>[-x,y])):example.road;
  const raw=lanes.flat().concat([[0,0]]),X=raw.map(p=>p[0]),Y=raw.map(p=>p[1]);
  const x0=Math.min(...X),x1=Math.max(...X),y0=Math.min(...Y),y1=Math.max(...Y);
  const s=Math.min(310/(x1-x0),175/(y1-y0));
  const project=([x,y])=>[(180+(x-(x0+x1)/2)*s).toFixed(2),(112-(y-(y0+y1)/2)*s).toFixed(2)];
  const [a,b,c]=lanes.map(l=>l.map(project));
  const path=ps=>'M'+ps.join(' ');
  const action=flip?(12-Math.floor(example.action/6))*6+example.action%6:example.action;
  const steer=(flip?-1:1)*example.steer;
  const display=(steer>0?'+':'−')+Math.abs(steer).toFixed(3);
  $('#aug-road').innerHTML='<path fill="#ffffff0e" d="'+path(a.concat(c.slice().reverse()))+'Z"/>'+
   [a,b,c].map((l,i)=>'<path d="'+path(l)+'" fill="none" stroke="'+(i===1?'#c5f336':'#c3c6c9')+'" stroke-width="1.3"/>'+l.map(([x,y])=>'<circle cx="'+x+'" cy="'+y+'" r="1.7" fill="'+(i===1?'#c5f336':'white')+'"/>').join('')).join('')+
   '<g transform="translate('+project([0,0]).join(' ')+')"><circle r="13" fill="#141619"/><path d="M0 -10 7 8 0 5 -7 8Z" fill="#c5f336"/></g>';
  $('#aug-road').setAttribute('aria-label',(flip?'Mirrored right':'Recorded left')+' turn');
  $('#aug-action').innerHTML='<small>Action '+action+' turns '+(flip?'right':'left')+'</small><b>'+display+'</b><span>Steering</span><div>Gas 100% &nbsp; Brake 0%</div>';
 }
 all('[data-flip]').forEach(b=>b.onclick=()=>{mirror(+b.dataset.flip);viewState.save('augment',{corner:+b.dataset.flip?'mirrored':'original'})});mirror(viewState.read('corner',['original','mirrored'])==='mirrored'?1:0);
 async function snapshots(){
  const response=await fetch('assets/checkpoints.json');
  if(!response.ok)throw Error('Missing checkpoint data');
  const data=await response.json(),seek=$('#snap-seek'),play=$('#snap-play');
  $('#snap-data').innerHTML=data.map(r=>'<div class="snap-row"><span>'+r.updates.toLocaleString('en-US')+' updates</span><i></i><b></b></div>').join('');
  const rows=all('.snap-row'),playbackRate=1.5;
  let handle;
  function paint(){
   const tick=Math.round(+seek.value*20);
   $('#snap-time').textContent=(tick/20).toFixed(2)+' s';
   seek.style.setProperty('--p',100*seek.value/seek.max+'%');
   data.forEach((s,i)=>{
    const end=s.progress.length-1,done=tick>=end;
    const pos=s.progress[Math.min(tick,end)];
    rows[i].style.setProperty('--pos',pos+'%');
    rows[i].querySelector('b').textContent=done?(s.finish?(end/20).toFixed(2)+' s':'Stopped at '+pos.toFixed(1)+'%'):pos.toFixed(1)+'%';
   });
  }
  function stop(){
   cancelAnimationFrame(handle);handle=null;
   play.classList.remove('running');play.setAttribute('aria-label','Play checkpoint comparison');
  }
  play.onclick=()=>{
   if(handle){stop();return}
   const offset=+seek.value>=+seek.max?0:+seek.value,begin=performance.now();
   play.classList.add('running');play.setAttribute('aria-label','Pause checkpoint comparison');
   function next(now){
    seek.value=offset+Math.max(0,now-begin)*playbackRate/1000;paint();
    if(+seek.value>=+seek.max)stop();else handle=requestAnimationFrame(next);
   }
   handle=requestAnimationFrame(next);
  };
  seek.oninput=()=>{stop();paint()};
  $('#snap-end').onclick=()=>{stop();seek.value=seek.max;paint()};
  new IntersectionObserver(([e])=>{if(!e.isIntersecting)stop()}).observe($('#snapshots'));
  document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});paint();
 }
 snapshots().catch(()=>{$('#snapshots .controls').hidden=true;$('#snap-data').textContent='The three runs are available in the linked file.'});
})();
