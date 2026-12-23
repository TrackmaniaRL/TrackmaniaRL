(()=>{
let serial=0;
window.plotZoom=(plot,svg,redraw,optIn=false)=>{
 const id='window-'+(++serial);
 const tools=document.createElement('div');
 tools.className='zoom-tools';
 tools.innerHTML='<span>Drag a rectangle to zoom</span><button type="button" class="box-mode" aria-pressed="false">Box zoom</button><button type="button" class="unzoom" disabled>Reset zoom</button>';
 plot.before(tools);
 const toggle=tools.querySelector('.box-mode'),reset=tools.querySelector('.unzoom');
 let box,range,area,mode,gesture,domain,pinch,pending;
 reset.setAttribute('aria-label','Reset zoom');
 reset.innerHTML='<span>Reset zoom</span><svg class="phone-only" width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M3 4v6h6M3 10a9 9 0 1 1 1 7"/></svg>';
 const full=document.createElement('button');
 full.type='button';full.className='expand-plot phone-only';
 full.setAttribute('aria-label','Expand chart');
 full.innerHTML='<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6"/></svg>';
 tools.append(full);
 full.onclick=()=>{
  const host=plot.closest('#learning-chart,#loss-chart,#telemetryCharts');
  if(!host)return;
  const title=host.id==='learning-chart'?'Best training lap':host.id==='loss-chart'?'Training loss':'Lap telemetry';
  window.openViewer(host,title,()=>{cancel();redraw(true)});
 };
 const coarse=matchMedia('(pointer:coarse)');
 let enabled=false;
 function resetTool(){
  const touch=coarse.matches||phoneLayout.matches;
  enabled=!optIn&&!touch;
  toggle.hidden=!optIn&&!touch;tools.firstChild.hidden=optIn||touch;
  sync();
 }
 const sync=()=>{
  plot.classList.toggle('box-enabled',enabled);
  toggle.setAttribute('aria-pressed',String(enabled));reset.disabled=!range;
 };
 const clear=()=>{range=null;if(!toggle.hidden)enabled=false;sync()};
 function restore(){cancel();clear();redraw()}
 function cancel(){
  if(!gesture)return;
  gesture=null;box.remove();
 }
 toggle.onclick=()=>{cancel();enabled=!enabled;sync()};
 reset.onclick=restore;
 plot.addEventListener('contextmenu',e=>{if(range||gesture){e.preventDefault();restore()}});
 plot.addEventListener('dblclick',()=>{if(range)restore()});
 const clamp=(n,max)=>Math.max(0,Math.min(n,max));
 function point(e){
  const pt=new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse());
  return [clamp(pt.x-area.left,area.right-area.left)+area.left,clamp(pt.y-area.top,area.bottom-area.top)+area.top];
 }
 plot.addEventListener('pointerdown',e=>{
  if(pinch||!e.isPrimary){e.stopImmediatePropagation();return}
  if(!enabled||!area||e.button!==0)return;
  const [x,y]=point(e);
  if(x===area.left||x===area.right||y===area.top||y===area.bottom)return;
  box=document.createElementNS(svg.namespaceURI,'rect');box.setAttribute('class','zoom-selection');
  gesture={x,y,id:e.pointerId};
  plot.setPointerCapture(e.pointerId);
  if(optIn){e.preventDefault();e.stopImmediatePropagation()}
 },true);
 function selection(e){
  const [a,b]=point(e),{x,y}=gesture;
  const left=Math.min(x,a),top=Math.min(y,b),width=Math.abs(a-x),height=Math.abs(b-y);
  return {x:left,y:top,width,height};
 }
 plot.addEventListener('pointermove',e=>{
  if(pinch){e.stopImmediatePropagation();return}
  if(!gesture||gesture.id!==e.pointerId)return;
  const rect=selection(e);
  if(rect.width<5&&rect.height<5)return;
  e.stopImmediatePropagation();if(!box.isConnected)svg.append(box);
  for(const [k,v] of Object.entries(rect))box.setAttribute(k,v);
 },true);
 plot.addEventListener('pointerup',e=>{
  if(!gesture||gesture.id!==e.pointerId)return;
  const {x,y,width,height}=selection(e);cancel();
  if(width<8||height<8)return;
  const {left,right,top,bottom,xmin,xmax,ymin,ymax}=area;
  const X=v=>xmin+(v-left)/(right-left)*(xmax-xmin);
  const Y=v=>ymax-(v-top)/(bottom-top)*(ymax-ymin);
  if(X(x+width)-X(x)<area.minX||Y(y)-Y(y+height)<area.minY)return;
  range={xmin:X(x),xmax:X(x+width),ymin:Y(y+height),ymax:Y(y)};
  if(!toggle.hidden)enabled=false;
  sync();redraw();
 },true);
 plot.addEventListener('pointercancel',cancel);plot.addEventListener('lostpointercapture',cancel);
 document.addEventListener('keydown',e=>{if(e.key==='Escape'){if(gesture)cancel();else if(range&&plot.matches(':hover,:focus-within'))restore()}});
 // Touch zoom only owns two-finger gestures. Leave a single vertical swipe to the page.
 function pair(touches){
  const [a,b]=touches;
  return {x:(a.clientX+b.clientX)/2,y:(a.clientY+b.clientY)/2,
          distance:Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY)};
 }
 function flush(){
  if(!pending)return;
  const {xmin,xmax,ymin,ymax}=pending;pending=null;
  range=xmin===domain.xmin&&xmax===domain.xmax&&ymin===domain.ymin&&ymax===domain.ymax
    ?null:{xmin,xmax,ymin,ymax};
  sync();redraw();
 }
 plot.addEventListener('touchstart',e=>{
  if(e.touches.length!==2||!area||!domain)return;
  if(e.cancelable)e.preventDefault();
  cancel();if(!toggle.hidden)enabled=false;
  const rect=svg.getBoundingClientRect();
  const start=pair(e.touches);
  pinch={start,frame:area,rect};
  sync();
 },{passive:false});
 plot.addEventListener('touchmove',e=>{
  if(!pinch||e.touches.length!==2)return;
  if(e.cancelable)e.preventDefault();
  const {start,frame:f,rect}=pinch,now=pair(e.touches);
  const factor=Math.max(.02,now.distance/Math.max(1,start.distance));
  const axis=(low,high,lo,hi,min,anchor,current)=>{
    const span=Math.max(min,Math.min(hi-lo,(high-low)/factor));
    if(span>=hi-lo)return [lo,hi];
    const pos=Math.max(lo,Math.min(hi-span,low+anchor*(high-low)-current*span));
    return [pos,pos+span];
  };
  const X=p=>Math.max(0,Math.min(1,(p.x-rect.left-f.left)/(f.right-f.left)));
  const Y=p=>Math.max(0,Math.min(1,(f.bottom-p.y+rect.top)/(f.bottom-f.top)));
  const [xmin,xmax]=axis(f.xmin,f.xmax,domain.xmin,domain.xmax,f.minX,X(start),X(now));
  const [ymin,ymax]=axis(f.ymin,f.ymax,domain.ymin,domain.ymax,f.minY,Y(start),Y(now));
  if(!pending)requestAnimationFrame(flush);
  pending={xmin,xmax,ymin,ymax};
 },{passive:false});
 const finishPinch=()=>{if(pinch){flush();pinch=null}};
 plot.addEventListener('touchend',finishPinch);
 plot.addEventListener('touchcancel',finishPinch);
 phoneLayout.addEventListener('change',resetTool);
 resetTool();
 return {
  controls:tools,clear,
  frame(bounds,signature){
   if(mode!==signature)clear();
   mode=signature;domain=bounds;
   area={...bounds,...range,minX:(bounds.xmax-bounds.xmin)/5000,minY:(bounds.ymax-bounds.ymin)/2000};
   const {left,right,top,bottom}=area;
   return {...area,zoomed:!!range,clip:'clip-path="url(#'+id+')"',defs:'<defs><clipPath id="'+id+'"><rect x="'+left+'" y="'+top+'" width="'+(right-left)+'" height="'+(bottom-top)+'"/></clipPath></defs>'};
  }
 };
};
window.zoomTicks=(min,max,n=5)=>{
 const raw=(max-min)/n,unit=10**Math.floor(Math.log10(raw));
 const step=[1,2,2.5,5,10].find(v=>v*unit>=raw)*unit;
 return Array.from({length:n+1},(_,i)=>+((Math.ceil(min/step)+i)*step).toPrecision(10)).filter(v=>v<=max);
};
})();
