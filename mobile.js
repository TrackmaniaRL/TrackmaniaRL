(()=>{
 'use strict';
 const $=s=>document.querySelector(s),all=s=>[...document.querySelectorAll(s)];
 // Fit the chart between its controls and the readout, even after rotation.
 window.viewerHeight=(plot,readout,padding=16)=>{
  const room=plot.closest('.chart-room');
  const top=plot.getBoundingClientRect().top-room.getBoundingClientRect().top+room.scrollTop;
  const bottom=parseFloat(getComputedStyle(room).paddingBottom)||0;
  return Math.max(164,Math.floor(room.clientHeight-top-bottom-readout-padding));
 };
 // Keep the original SVG, its selection and the gesture handlers in the expanded view.
 window.openViewer=(host,title,repaint)=>{
  const room=document.createElement('dialog'),spacer=document.createElement('div');
  room.className='chart-room';room.setAttribute('aria-label',title);
  room.innerHTML='<div class="room-top"><strong>'+title+'</strong><button autofocus>Done</button></div>';
  spacer.style.height=host.offsetHeight+'px';
  host.before(spacer,room);
  room.append(host);room.showModal();
  const fit=()=>requestAnimationFrame(()=>{if(room.open)repaint()});
  addEventListener('resize',fit);
  const close=()=>room.close();
  room.querySelector('button').onclick=close;
  room.addEventListener('close',()=>{
   removeEventListener('resize',fit);
   spacer.replaceWith(host);room.remove();
   repaint();
   host.querySelector('.expand-plot')?.focus({preventScroll:true});
  },{once:true});
  fit();
 };
 $('#enlarge-actions').onclick=()=>{
  $('#inspect video').pause();
  const actions=$('#inspect .actions');
  openViewer(actions,'Action scores',()=>{
   if(!actions.closest('dialog'))return;
   const cell=$('#cells .selected')||$('#cells .chosen');
   if(cell)cell.scrollIntoView({block:'nearest',inline:'center',behavior:'instant'});
  });
 };
 // Reparent only the article blocks that change reading order. Restore them on desktop.
 const undo=[];
 function move(node,place){
  const origin=document.createComment('article position');
  node.before(origin);place(node);
  undo.push(()=>origin.replaceWith(node));
 }
 function fold(nodes,title,insert){
  const panel=document.createElement('details');
  panel.className='mobile-fold';
  const heading=document.createElement('summary');heading.textContent=title;
  panel.append(heading);insert(panel);
  undo.push(()=>panel.remove());
  for(const node of nodes)move(node,n=>panel.append(n));
  return panel;
 }
 function mount(){
  const start=$('#quickstart'),setup=start.nextElementSibling;
  const guide=fold([start],'Python examples',d=>$('#build .links').before(d));
  guide.id='tryCode';
  move(setup,n=>guide.after(n));
  // Keep the algorithm picker and its SVGs inside the scoped #system styles.
  fold([$('.sys-compare')],'Compare the nine algorithms',d=>$('#system').append(d));
  const bonus=$('#bonus');
  for(const node of [$('#time').previousElementSibling,$('#time'),$('.presets'),$('#math')]){
   move(node,n=>bonus.querySelector('.bonus-controls').append(n));
  }
  const records=fold([$('.record-timeline')],$('.milestone-header h3').textContent,d=>$('#learning-chart').after(d));
  records.id='milestones';
  const training=$('#training .data-section');
  fold([training.nextElementSibling],'Compare three IQN checkpoints',d=>training.append(d));
  for(const el of all('.mobile-fold'))if(!el.closest('.text,.calculator,.data-section'))el.classList.add('text');
  reveal(location.hash);
 }
 function reveal(hash){
  if(!hash||hash.length<2)return;
  let el=document.getElementById(hash.slice(1));
  if(!el)return;
  while(el){
   if(el.tagName==='DETAILS')el.open=true;
   el=el.parentElement;
  }
 }
 function update(){
  if(!phoneLayout.matches){
   while(undo.length)undo.pop()();
  }else if(!undo.length)mount();
 }
 document.addEventListener('click',e=>{
  const a=e.target.closest('a[href^="#"]');
  if(a&&phoneLayout.matches)reveal(a.hash);
 });
 window.addEventListener('hashchange',()=>reveal(location.hash));
 phoneLayout.addEventListener('change',update);
 update();
})();
