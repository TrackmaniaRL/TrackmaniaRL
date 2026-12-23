// The same calibrated 13 positions used by the earlier replay. The recorded
// command is discrete, so never tween through an unobserved action.
const stickTravel=[-1,-.855185,-.70418,-.553095,-.40279,-.251342,0,.251342,.40279,.553095,.70418,.855185,1];
function drawPad(c,img,f,x,y,width){
 c.save();c.translate(x,y);c.scale(width/470,width/470);
 c.drawImage(img,0,0,470,291);
 const lime='#c8f535';
 for(const [cx,label,v] of [[106,'LT',f.brake],[371,'RT',f.throttle]]){
  c.beginPath();c.roundRect(cx-22,0,44,40,9);
  c.fillStyle=v<0?'#ffbf63':v?lime:'#34393f';c.fill();
  c.fillStyle=v?'#101316':'#e9ebed';c.font='680 21px Inter, Arial';c.textAlign='center';c.fillText(label,cx,28);
 }
 const px=89+21*stickTravel[Math.floor(f.action/6)];
 c.beginPath();c.arc(px,161,24,0,Math.PI*2);c.fillStyle='#192118';c.fill();
 c.lineWidth=4;c.strokeStyle=lime;c.stroke();
 c.beginPath();c.arc(px,161,15,0,Math.PI*2);c.fillStyle=lime;c.fill();
 c.restore();
}
function paintControls(canvas,img,frame){
 const c=canvas.getContext('2d');
 c.setTransform(2,0,0,2,0,0);c.clearRect(0,0,560,360);
 drawPad(c,img,frame,91,29,378);
 const steer=frame.steer?Math.round(Math.abs(frame.steer)*100)+'% '+(frame.steer<0?'left':'right'):'Straight';
 const brake=frame.brake<0?'Tap':frame.brake?'On':'Off',gas=frame.throttle?'On':'Off';
 c.textAlign='center';
 for(const [x,title,value,on] of [[96,'Brake',brake,frame.brake],[280,'Steering',steer,1],[464,'Throttle',gas,frame.throttle]]){
  c.fillStyle='#bdc2c8';c.font='460 20px Inter, Arial';c.fillText(title,x,300);
  c.fillStyle=on<0?'#ffbf63':on?'#c8f535':'white';c.font='570 25px Inter, Arial';c.fillText(value,x,334);
 }
 canvas.setAttribute('aria-label','Steering '+steer+', brake '+brake+', throttle '+gas);
}
