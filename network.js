(() => {
 const canvas=document.querySelector('#signals'), ctx=canvas.getContext('2d');
 const frameIds=new Map(TMStudy.frames.map((f,i)=>[f,i]));
 const palette=Array.from({length:256},(_,i)=>{
  const t=Math.abs(i-128)/127, hue=i<128?[153,183,208]:[197,243,54];
  return 'rgb('+hue.map((v,k)=>Math.round([51,56,62][k]*(1-t)+v*t)).join(',')+')';
 });
 let bytes,current,loading=false,failed=false;
 ctx.scale(3,3);
 function label(text,x,y,size=17,color='#fff',weight=500){
  ctx.fillStyle=color;ctx.font=weight+' '+size+'px Inter, Arial, sans-serif';
  ctx.textAlign='center';ctx.fillText(text,x,y);
 }
 function link(x,y){
  ctx.strokeStyle='#90969c';ctx.lineWidth=1.3;ctx.beginPath();
  ctx.moveTo(x,y);ctx.lineTo(x,y+16);ctx.moveTo(x-4,y+12);ctx.lineTo(x,y+16);ctx.lineTo(x+4,y+12);ctx.stroke();
 }
 function draw(f){
  current=f;
  ctx.clearRect(0,0,460,292);
  if(!bytes){if(!loading)load();label(failed?'Network data unavailable':'Loading network activity…',230,146);return}
  const offset=frameIds.get(f)*1536;
  ['Road GNN','Conv1D*','Car','Context','Block 1','Block 2','Block 3','Block 4'].forEach((name,l)=>{
   const x=68+(l%4)*108,y=l<4?20:115;
   label(name,x,y);
   for(let j=0;j<192;j++){
    ctx.fillStyle=palette[bytes[offset+l*192+j]];
    ctx.fillRect(x-48+(j%24)*4,y+9+Math.floor(j/24)*5,3.3,4.2);
   }
  });
  label('↓   SimBaV2   ↓',230,92,16,'#c6ef42');
  for(let n=0;n<3;n++)label('›',122+108*n,149,20,'#b4bbc1');
  link(230,171);
  label('78 action scores',123,209);
  const lo=Math.min(...f.q),hi=Math.max(...f.q);
  f.q.forEach((v,i)=>{
   const x=26+Math.floor(i/6)*15,y=220+i%6*10;
   ctx.fillStyle=palette[128+Math.round(111*(v-lo)/(hi-lo||1))];
   ctx.fillRect(x,y,13,8);
   if(i===f.action){ctx.lineWidth=2;ctx.strokeStyle='white';ctx.strokeRect(x-1,y-1,15,10)}
  });
  label('Chosen action',337,209);
  label(f.steer?Math.round(Math.abs(f.steer)*100)+'% '+(f.steer<0?'left':'right'):'Straight',337,244,24,'#c6ef42',550);
  label(['Coast','Brake','Tap brake','Gas','Gas + brake','Gas + tap'][f.action%6],337,270,17);
  canvas.setAttribute('aria-label','QR-DQN, four inputs, four SimBaV2 blocks, selected action '+(f.action+1)+' of 78');
 }
 window.drawNetwork=draw;
 function load(){
 loading=true;
 fetch('assets/network.bin').then(r=>r.arrayBuffer()).then(buf=>{
  if(buf.byteLength!==frameIds.size*1536)throw Error('Missing activations');
  bytes=new Uint8Array(buf);if(current)draw(current);
 }).catch(()=>{failed=true;draw(current)});
 }
 document.querySelectorAll('#steps button')[1].addEventListener('pointerenter',()=>{if(!loading)load()});
})();
