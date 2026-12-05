const $=id=>document.getElementById(id);
const grades=['No DR','Mild','Moderate','Severe','Proliferative'];
const matrix=[[195,3,1,0,0],[1,21,7,0,1],[0,21,57,8,1],[0,0,8,7,2],[0,4,7,4,18]];
function selectGrade(i){
  const row=matrix[i],total=row.reduce((a,b)=>a+b);
  $('tag').textContent='GRADE '+i+' / 4';
  $('grade').textContent=grades[i];
  $('detailText').textContent=row[i]+' of '+total+' test images with this grade were correctly classified ('+(100*row[i]/total).toFixed(1)+'% recall).';
  [...$('grades').children].forEach((b,j)=>b.setAttribute('aria-pressed',i===j));
}
grades.forEach((g,i)=>{const b=document.createElement('button');b.textContent=i+' · '+g;b.onclick=()=>selectGrade(i);$('grades').append(b)});
selectGrade(0);
const rates={'0.5':[87.9,96.8],'0.4':[90,94.8],'0.3':[92.5,93.1],'0.2':[97.1,90.8]};
function update(){const [a,b]=rates[$('threshold').value];$('sens').textContent=a.toFixed(1)+'%';$('spec').textContent=b.toFixed(1)+'%';$('sm').value=a;$('sp').value=b}
$('threshold').onchange=update;update();
function createGlobe(canvas,motion){
const ctx=canvas.getContext('2d');
let yaw=-.17,pitch=.12,last=0,drag=null,texture,frame=0,visible=true;
let playing=!matchMedia('(prefers-reduced-motion: reduce)').matches;
const size=360,field=document.createElement('canvas');field.width=field.height=size;
const fc=field.getContext('2d'),pixels=fc.createImageData(size,size),surface=[];
for(let y=0;y<size;y++){for(let x=0;x<size;x++){
  const nx=(x+.5-size/2)/(size/2),ny=(y+.5-size/2)/(size/2),r=nx*nx+ny*ny;
  if(r<1){const nz=Math.sqrt(1-r),light=.47+.61*Math.max(0,-.5*nx-.44*ny+.72*nz);
    surface.push([(x+y*size)*4,nx,ny,nz,light,Math.pow(1-nz,4)]);}
}}
function sphere(){
 const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch),out=pixels.data;
 for(const [i,x,y,z,light,rim] of surface){
   const yy=y*cp+z*sp,zz=z*cp-y*sp,xx=x*cy-zz*sy,depth=x*sy+zz*cy;
   const u=depth>=0?xx:-xx;
   const tx=Math.min(511,Math.max(0,(256+u*244)|0)),ty=Math.min(511,Math.max(0,(256+yy*250)|0)),k=(tx+ty*512)*4;
   out[i]=texture[k]*light*1.2+rim*55;
   out[i+1]=texture[k+1]*light*.81+rim*160;
   out[i+2]=texture[k+2]*light*.9+texture[k]*.12+rim*145;
   out[i+3]=255;
 }
 fc.putImageData(pixels,0,0);
}
function draw(time){
 frame=0;if(!texture||!visible)return;
 if(playing&&!drag&&last)yaw+=Math.min(time-last,80)*.00008;last=time;
 const w=canvas.clientWidth,h=canvas.clientHeight,d=Math.min(devicePixelRatio||1,2);
 if(canvas.width!==Math.round(w*d)||canvas.height!==Math.round(h*d)){canvas.width=Math.round(w*d);canvas.height=Math.round(h*d)}
 ctx.setTransform(d,0,0,d,0,0);ctx.clearRect(0,0,w,h);ctx.save();ctx.translate(w/2,h/2);
 const r=Math.min(w*.32,h*.345);
 function orbit(a,b,tilt,start,end,color,dash=[]){ctx.beginPath();ctx.setLineDash(dash);ctx.strokeStyle=color;ctx.ellipse(0,0,r*a,r*b,tilt,start,end);ctx.stroke();ctx.setLineDash([])}
 orbit(1.39,.62,-.42,0,2*Math.PI,'#689c9975');orbit(1.13,1.13,0,0,Math.PI*2,'#65918b80',[1,7]);
 orbit(1.2,.72,.85,0,Math.PI*2,'#49727480',[3,5]);
 sphere();ctx.shadowColor='#48d4b44a';ctx.shadowBlur=22;ctx.drawImage(field,-r,-r,2*r,2*r);ctx.shadowBlur=0;
 orbit(1.39,.62,-.42,.02,Math.PI,'#a6dfce91');
 const t=.8,tilt=-.42,ox=r*1.39*Math.cos(t),oy=r*.62*Math.sin(t);ctx.fillStyle='#9ef8d6';ctx.beginPath();ctx.arc(ox*Math.cos(tilt)-oy*Math.sin(tilt),ox*Math.sin(tilt)+oy*Math.cos(tilt),3,0,7);ctx.fill();
 ctx.restore();if(playing&&!drag)frame=requestAnimationFrame(draw);
}
function requestDraw(){if(!frame)frame=requestAnimationFrame(draw)}
function motionLabel(){motion.textContent=playing?'Ⅱ Pause':'▷ Rotate';motion.setAttribute('aria-label',playing?'Pause rotation':'Start rotation')}
motion.onclick=()=>{playing=!playing;last=0;motionLabel();requestDraw()};motionLabel();
canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId)};
canvas.onpointermove=e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*.009;pitch+=(e.clientY-drag[1])*.009;drag=[e.clientX,e.clientY];requestDraw()};
canvas.onlostpointercapture=()=>{drag=null;last=0;requestDraw()};
canvas.onkeydown=e=>{if(e.key.startsWith('Arrow')){e.preventDefault();yaw+=({'ArrowLeft':-.12,'ArrowRight':.12}[e.key]||0);pitch+=({'ArrowUp':-.12,'ArrowDown':.12}[e.key]||0);requestDraw()}};
new ResizeObserver(requestDraw).observe(canvas);
new IntersectionObserver(([e])=>{visible=e.isIntersecting;last=0;if(visible)requestDraw()}).observe(canvas);
return function setTexture(image, sample=false){
  const t=document.createElement('canvas');t.width=t.height=512;
  const c=t.getContext('2d'),w=image.naturalWidth,h=image.naturalHeight;
  if(sample)c.drawImage(image,105,0,765,h,0,0,512,512);
  else {const side=Math.min(w,h);c.drawImage(image,(w-side)/2,(h-side)/2,side,side,0,0,512,512)}
  texture=c.getImageData(0,0,512,512).data;yaw=-.17;pitch=.12;last=0;requestDraw();
};
}
const showSample=createGlobe($('globe'),$('motion'));
const showUpload=createGlobe($('upload-globe'),$('upload-motion'));
const photo=new Image();
photo.onload=()=>showSample(photo,true);
photo.src='fundus.jpg';
let generation=0,activeUrl=null;
const types=new Set(['image/jpeg','image/png','image/webp']);
function statusMessage(message,error=false){
  $('upload-status').textContent=message;
  $('upload-status').dataset.error=String(error);
}
let selectedFile = null;
function clearPreview(){
  selectedFile = null;
  $('result').textContent = '';
  $('original').removeAttribute('src');
  if(activeUrl)URL.revokeObjectURL(activeUrl);
  activeUrl=null;
  $('upload-viewer').hidden=true;
  $('image-report').hidden=true;
  $('empty').hidden=false;
}
function exposure(image){
  const patch=document.createElement('canvas');patch.width=patch.height=48;
  const c=patch.getContext('2d'),w=image.naturalWidth,h=image.naturalHeight;
  c.drawImage(image,w*.25,h*.25,w*.5,h*.5,0,0,48,48);
  const data=c.getImageData(0,0,48,48).data;
  let dark=0,light=0;
  for(let i=0;i<data.length;i+=4){
    const l=.2126*data[i]+.7152*data[i+1]+.0722*data[i+2];
    if(l<22)dark++;
    if(l>240)light++;
  }
  const count=data.length/4;
  if(dark/count>.75)return 'Most of the central image is very dark. Check the original exposure or choose a clearer photograph.';
  if(light/count>.75)return 'Most of the central image is very bright. Check for glare or choose a clearer photograph.';
  return 'No extreme brightness or darkness flagged in the central crop. This check measures image brightness only.';
}
async function loadScan(file,sample=false){
  const request=++generation;
  clearPreview();
  let temporary=null;
  try{
    if(!sample){
      if(!types.has(file.type))throw Error('Unsupported format. Choose a JPEG, PNG or WebP photograph.');
      if(!file.size)throw Error('This file is empty. Choose the original photograph.');
      if(file.size>20*1024*1024)throw Error('This file exceeds 20 MB. Export a smaller copy and try again.');
      temporary=URL.createObjectURL(file);
    }
    statusMessage('Preparing the 3D view…');
    const image=new Image();image.src=sample?'fundus.jpg':temporary;
    try{await image.decode()}catch{throw Error('The browser could not read this photograph. Re-export the original as JPEG or PNG.')}
    if(request!==generation)return;
    const w=image.naturalWidth,h=image.naturalHeight,quality=exposure(image);
    $('empty').hidden=true;$('upload-viewer').hidden=false;
    showUpload(image,sample);
    $('original').src=image.src;$('image-report').hidden=false;
    $('image-name').textContent=sample?'Notebook sample':file.name;
    $('dimensions').textContent=w+' × '+h+' pixels · '+(sample?'Sample projection':'Centered square projection');
    $('image-quality').textContent=(Math.min(w,h)<384?'Low resolution for the project’s 384 px input. Use a larger original if available. ':'')+quality;
    activeUrl=temporary;temporary=null;
    selectedFile=file;
    $('analyze').hidden=sample;
    $('analyze').disabled=false;
    statusMessage('Preview ready. Drag the globe to rotate. The globe illustrates the photograph on a spherical surface.');
  }catch(e){if(request===generation){clearPreview();statusMessage(e.message,true)}}
  finally{if(temporary)URL.revokeObjectURL(temporary)}
}
$('scan').onchange=e=>{const file=e.target.files[0];if(file)loadScan(file);e.target.value=''};
$('sample').onclick=()=>loadScan(null,true);
$('clear').onclick=()=>{generation++;clearPreview();statusMessage('Image cleared. Choose another photograph.');$('scan').focus()};

$('analyze').onclick = async () => {
  if (!selectedFile) return;
  const request = generation;
  const button = $('analyze');
  button.disabled = true;
  $('result').textContent = 'Grading photograph…';
  try {
    const form = new FormData();
    form.append('file', selectedFile);
    const response = await fetch('/predict', {method: 'POST', body: form});
    if (!(response.headers.get('content-type') || '').includes('application/json'))
      throw Error('Start the project FastAPI server to enable grading.');
    const result = await response.json();
    if (!response.ok) throw Error(typeof result.detail === 'string' ? result.detail : 'Grading failed.');
    if (request !== generation) return;
    $('result').textContent = 'Estimated grade: ' + result.predicted_grade
      + '. Model score: ' + (100 * result.confidence).toFixed(1)
      + '%. Research output only. The model does not identify individual lesions.';
  } catch (error) {
    if (request === generation) $('result').textContent = error.message;
  } finally {
    if (request === generation) button.disabled = false;
  }
};
