(()=>{
 const $=selector=>document.querySelector(selector);
 const all=selector=>Array.from(document.querySelectorAll(selector));
 const reduced=matchMedia('(prefers-reduced-motion: reduce)');
 const story=$('.story'), demo=$('#demo'), steps=$('#steps');
 const layers=all('.layer'), buttons=all('#steps button'), notes=all('#demo figcaption > span');
 const strokes=Array.from({length:40},()=>$('.shutter').appendChild(document.createElement('i')));
 let panel=0,latest=TMStudy.at($('#demo video').currentTime);
 const pad=$('#pad'),controller=new Image();
 controller.onload=paint;
 controller.src='assets/xbox360-controller.svg';
 function paint(){
  if(!latest)return;
  if(panel===2){
   drawNetwork(latest);
  }else if(panel===3){
   if(controller.naturalWidth)paintControls(pad,controller,latest);
  }
 }
 demo.addEventListener('driveframe',event=>{latest=event.detail;paint()});
 const ease='cubic-bezier(.22,.74,.28,1)';
 function bands(direction){
  strokes.forEach((bar,i)=>{
   const delay=(11*i%17)*5+Math.sin(i*.22)*32+33;
   bar.getAnimations().forEach(a=>a.cancel());
   bar.animate([
    {transform:'translateX('+(-103*direction)+'%)',opacity:0},
    {transform:'translateX('+(-40*direction)+'%)',opacity:i%4===0?.85:.22,offset:.36},
    {transform:'translateX('+(104*direction)+'%)',opacity:0}
   ],{duration:380,delay,easing:'ease-in-out'});
  });
 }
 function choose(index){
  if(panel===index)return;
  $('.screen').classList.toggle('more-space',phoneLayout.matches&&index===2);
  if(index===2&&phoneLayout.matches){
   const b=$('#enlarge');b.textContent='Show drive';b.setAttribute('aria-pressed','true');b.setAttribute('aria-label','Show drive beside network');
  }
  const direction=index>panel?1:-1;
  panel=index;
  $('.screen').dataset.step=panel;
  $('.road').setAttribute('aria-hidden',String(panel===0));
  layers.forEach((el,i)=>el.hidden=i+1!==panel);
  buttons.forEach((button,i)=>{
   notes[i].hidden=i!==panel;
   buttons[i].setAttribute('aria-pressed',String(i===panel));
  });
  steps.style.setProperty('--offset',panel*100+'%');
  paint();
  if(reduced.matches)return;
  if(panel)bands(direction);
  if(panel)layers[panel-1].animate([{opacity:0,transform:'translateX('+direction*24+'px)'},{opacity:1,transform:'none'}],{duration:490,easing:ease});
  $('#demo figcaption').animate([{opacity:.15,transform:'translateY(6px)'},{opacity:1,transform:'none'}],{duration:350,easing:ease});
 }
 let pin=0,travel=0,zone=0,scheduled=false;
 function onScroll(){
  scheduled=false;
  if(!travel||document.fullscreenElement)return;
  const progress=(pin-story.getBoundingClientRect().top)/travel;
  const current=progress<.17?0:progress<.49?1:progress<.81?2:3;
  if(current!==zone){zone=current;choose(current)}
 }
 function measure(){
  if(document.fullscreenElement)return;
  const bar=$('.mast').offsetHeight;
  const space=innerHeight-demo.offsetHeight-bar;
  const canPin=!phoneLayout.matches&&!reduced.matches&&space>=10&&demo.offsetWidth>0;
  pin=bar+Math.max(4,Math.min(space/2,innerHeight*.19));
  travel=canPin?Math.round(Math.min(1800,innerHeight*1.72)):0;
  story.style.setProperty('--travel',travel+'px');
  story.style.setProperty('--pin',pin+'px');
  story.classList.toggle('pin',canPin);
  if(!canPin)zone=0;
  onScroll();
 }
 const views=['replay','road','network','controls'];
 buttons.forEach((b,i)=>b.onclick=()=>{
  viewState.save('demo',{replay:views[i]});
  choose(i);
  if(!travel||document.fullscreenElement)return;
  const delta=story.getBoundingClientRect().top-pin;
  // Align the control and the scroll position while the camera is stationary.
  if(delta<=1&&delta>=-travel-1){
   zone=i;
   window.scrollBy({top:delta+travel*(.045+i*.303),behavior:'instant'});
  }
 });
 const surface=$('.screen');
 // Keep the taller road and controls views within reach when a reader changes tabs.
 const keepVisible=()=>{
  if(!phoneLayout.matches||document.fullscreenElement)return;
  const top=surface.getBoundingClientRect().top, bottom=steps.getBoundingClientRect().bottom;
  const bar=$('.mast').getBoundingClientRect().bottom+10;
  if(top>=innerHeight||bottom<=bar)return;
  if(bottom>innerHeight-8||top<bar-5)window.scrollBy({top:top-bar,behavior:reduced.matches?'instant':'smooth'});
 };
 new MutationObserver(()=>requestAnimationFrame(keepVisible)).observe(surface,{attributes:true,attributeFilter:['class','data-step']});
 let origin,swiped=false;
 surface.addEventListener('touchstart',e=>{
  origin=e.touches.length===1&&!e.target.closest('button')?e.touches[0]:null;swiped=false;
 },{passive:true});
 surface.addEventListener('touchmove',e=>{if(e.touches.length>1)origin=null},{passive:true});
 surface.addEventListener('touchend',e=>{
  if(!phoneLayout.matches||!origin)return;
  const dx=e.changedTouches[0].clientX-origin.clientX,dy=e.changedTouches[0].clientY-origin.clientY;
  origin=null;
  if(Math.abs(dx)<42||Math.abs(dx)<1.5*Math.abs(dy))return;
  swiped=true;choose(Math.max(0,Math.min(3,panel+(dx<0?1:-1))));viewState.save('demo',{replay:views[panel]});
 },{passive:true});
 surface.addEventListener('click',e=>{if(swiped){e.preventDefault();e.stopPropagation();swiped=false}},true);
 phoneLayout.addEventListener('change',measure);
 $('.road').setAttribute('aria-hidden','true');
 document.addEventListener('fullscreenchange',()=>requestAnimationFrame(measure));
 addEventListener('scroll',()=>{if(!scheduled&&travel){scheduled=true;requestAnimationFrame(onScroll)}},{passive:true});
 addEventListener('resize',measure);
 reduced.addEventListener('change',measure);
 new ResizeObserver(measure).observe(demo);
 measure();
 const initial=views.indexOf(viewState.read('replay',views));
 if(initial){
  choose(initial);
  if(location.hash==='#demo')addEventListener('load',()=>requestAnimationFrame(()=>{
    if(location.hash!=='#demo')return;
    if(travel){
      zone=initial;
      window.scrollBy({top:story.getBoundingClientRect().top-pin+travel*(.045+initial*.303),behavior:'instant'});
    }
    choose(initial);
  }),{once:true});
 }

 // Leave content legible during fast scrolling and when the page is opened at a section link.
 const enter=new IntersectionObserver(entries=>{
  for(const entry of entries){
   if(!entry.isIntersecting)continue;
   const el=entry.target;
   enter.unobserve(el);
   if(reduced.matches||entry.boundingClientRect.top<0)continue;
   const rows=el.matches('#ranking')?el.querySelectorAll('.tab'):null;
   el.animate([{opacity:.12,transform:'translateY(23px)'},{opacity:1,transform:'none'}],{duration:600,easing:ease});
   if(rows)rows.forEach((row,i)=>row.animate([{opacity:.1,transform:'translateY(12px)'},{opacity:1,transform:'none'}],{duration:370,delay:35*i,fill:'backwards',easing:ease}));
  }
 },{threshold:.04});
 all('main>section h2,main>section>.text>p,#inspect,.duel,.calculator,#ranking,.lab,.stages,.mirror').forEach(el=>enter.observe(el));
})();


