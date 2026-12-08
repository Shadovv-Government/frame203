'use strict';
const $=s=>document.getElementById(s);
const attrLabels={occluded:'Частично перекрыта',truncated:'Обрезана краем кадра',group_of:'Неразделимая группа (>5)',depiction:'Изображение или модель автомобиля',inside:'Внутри другого объекта / снимок изнутри'};
const attrs=Object.keys(attrLabels);
const reviewIsCurrent=(t,reviewed)=>reviewed[t.id]&&(t.stage.startsWith('sms')||reviewed[t.id].attribute_revision===t.attribute_revision);
let data, task, boxes=[], selected=-1, picture=null, start, end, changed=false, busy=false;
const canvas=$('canvas'), ctx=canvas.getContext('2d');
const canvasPoint=e=>{const r=canvas.getBoundingClientRect();const clamp=x=>Math.min(1,Math.max(0,x));return [clamp((e.clientX-r.left)/r.width),clamp((e.clientY-r.top)/r.height)];};
function draw(){
 if(!picture)return;
 const W=canvas.width,H=canvas.height;
 ctx.drawImage(picture,0,0,W,H);
 const mark=(b,c,k)=>{ctx.strokeStyle=c;ctx.lineWidth=k<0?2:3;ctx.strokeRect(b.x*W,b.y*H,b.w*W,b.h*H);if(k>=0){ctx.font='14px sans-serif';ctx.fillStyle=c;ctx.fillText(String(k+1),b.x*W+3,b.y*H+15);}};
 boxes.forEach((b,i)=>mark(b,i===selected?'#00ffad':'#ffb13b',i));
 if(start&&end)mark({x:Math.min(start[0],end[0]),y:Math.min(start[1],end[1]),w:Math.abs(start[0]-end[0]),h:Math.abs(start[1]-end[1])},'#00ffad',-1);
}
function pick(i){selected=i;controls();draw();}
function controls(){
 $('boxes').replaceChildren(); $('attrs').replaceChildren();
 $('remove').disabled=selected<0;
 for(const [i,b] of boxes.entries()){
  const x=document.createElement('button');x.type='button';x.textContent=(i===selected?'● ':'')+(i+1)+(b.score==null?'':(' · '+b.score.toFixed(2)));const suffix=(b.attrs||[]).map(a=>({occluded:'O',truncated:'T',group_of:'G',depiction:'D',inside:'I'})[a]).join('/');
  if(suffix)x.textContent+=' · '+suffix;
  x.title=(b.attrs||[]).map(a=>attrLabels[a]).join(', ');
  x.onclick=()=>pick(i);$('boxes').append(x);
 }
 if(selected>=0)for(const attr of attrs){
  const l=document.createElement('label'), k=document.createElement('input');k.type='checkbox';k.checked=(boxes[selected].attrs||[]).includes(attr);
  k.onchange=()=>{const s=new Set(boxes[selected].attrs||[]);if(k.checked)s.add(attr);else s.delete(attr);boxes[selected].attrs=[...s];changed=true;
   controls();$('attrs').querySelector('[data-attr="'+attr+'"]')?.focus();};k.dataset.attr=attr;l.append(k,' '+attrLabels[attr]+' ('+attr+')');$('attrs').append(l);
 }
}
function reload(keep){
 const stage=$('stage').value, list=data.tasks.filter(t=>t.stage===stage);
 const shown=list.filter(t=>!$('pending').checked||!reviewIsCurrent(t,data.reviewed)).sort((a,b)=>Number(b.priority)-Number(a.priority)||a.id.localeCompare(b.id));
 $('items').replaceChildren(); for(const t of shown) $('items').add(new Option(t.id+(t.priority?' · проверить первым':''),t.id));
 $('count').textContent=list.filter(t=>reviewIsCurrent(t,data.reviewed)).length+' / '+list.length+' проверено';
 if(shown.some(x=>x.id===keep)) $('items').value=keep;
 open($('items').value);
}
function open(id){
 task=data.tasks.find(t=>t.id===id);changed=false;
 $('feedback').textContent='';$('save').disabled=!task;$('next').disabled=!task;
 $('id').textContent=task?.id||'В этой очереди больше нет задач';$('reason').textContent=task?.reason||'';
 $('note').value=task?(data.reviewed[id]?.note||''):'';
 picture=null;selected=-1;canvas.width=1;canvas.height=1;
 const sms=task?.stage.startsWith('sms');$('sms').hidden=!sms;$('cars').hidden=!(task&&!sms);
 if(!task)return;
 const prior=data.reviewed[id];
 if(sms){$('msg').textContent=task.text;$('label').value=prior?.label||task.label;$('subtype').value=prior?.subtype??task.subtype;$('subtype').disabled=$('label').value==='ham';return;}
 $('save').disabled=true;
 $('uncertain').checked=prior?.uncertain??false;
 boxes=structuredClone(prior?.boxes||task.boxes);
 if(prior&&!reviewIsCurrent(task,data.reviewed)) $('feedback').textContent='Сохранённые рамки оставлены. Проверьте атрибуты заново.';
 if(boxes.length)selected=0;
 controls();
 const img=new Image();img.onload=()=>{if(task?.id!==id)return;picture=img;canvas.width=img.width;canvas.height=img.height;$('save').disabled=false;draw();};
 img.onerror=()=>{if(task?.id===id){$('feedback').textContent='Не удалось открыть фото.';$('save').disabled=true;}};
 img.src='/image/'+id;
}
function leave(){return !busy&&(!changed||confirm('Есть несохранённые изменения. Перейти без сохранения?'));}
$('stage').onchange=()=>{if(leave())reload();else if(task)$('stage').value=task.stage;};
$('pending').onchange=()=>{if(leave())reload(task?.id);else $('pending').checked=!$('pending').checked;};
$('items').onchange=()=>{if(leave())open($('items').value);else $('items').value=task?.id;};
$('next').onclick=()=>{if(leave()&&$('items').options.length){$('items').selectedIndex=($('items').selectedIndex+1)%$('items').options.length;open($('items').value);}};
$('label').onchange=()=>{changed=true;$('subtype').disabled=$('label').value==='ham';};$('subtype').onchange=$('uncertain').onchange=$('note').oninput=()=>{changed=true;};
$('remove').onclick=()=>{if(selected<0)return;boxes.splice(selected,1);changed=true;pick(-1);};
canvas.onpointerdown=e=>{if(!picture||busy)return;start=canvasPoint(e);end=start;canvas.setPointerCapture(e.pointerId);};
canvas.onpointermove=e=>{if(start){end=canvasPoint(e);draw();}};
canvas.onpointerup=e=>{
 if(!start)return;
 end=canvasPoint(e); const [x,y]=start,[u,v]=end;start=end=null;
 if(Math.abs(x-u)*canvas.width>=10&&Math.abs(y-v)*canvas.height>=10){
  boxes.push({x:Math.min(x,u),y:Math.min(y,v),w:Math.abs(x-u),h:Math.abs(y-v),attrs:[]});changed=true;pick(boxes.length-1);
 }else pick(boxes.findLastIndex(b=>x>=b.x&&x<=b.x+b.w&&y>=b.y&&y<=b.y+b.h));
};
canvas.onpointercancel=()=>{start=end=null;draw();};
$('save').onclick=async()=>{
 if(!task||busy)return;
 busy=true;$('save').disabled=true;$('feedback').textContent='Сохраняю…';
 const q={id:task.id,note:$('note').value,...(task.stage.startsWith('sms')?{label:$('label').value,subtype:$('subtype').value}:{boxes,uncertain:$('uncertain').checked})};
 try{
  const rep=await fetch('/decision',{method:'POST',headers:{'Content-Type':'application/json','X-Review-Token':data.token},body:JSON.stringify(q)});
  const res=await rep.json();if(!rep.ok)throw Error(res.error);
  data.reviewed[q.id]=res;changed=false;const next=$('items').options[$('items').selectedIndex+1]?.value;
  reload(next||q.id);$('feedback').textContent='Проверенное решение сохранено.';
 }catch(e){$('feedback').textContent=e.message;}finally{busy=false;$('save').disabled=!task||(!task.stage.startsWith('sms')&&!picture);}
};
window.addEventListener('beforeunload',e=>{if(changed){e.preventDefault();e.returnValue='';}});
fetch('/queue').then(r=>{if(!r.ok)throw Error('Не удалось открыть очередь');return r.json();}).then(r=>{data=r;reload();}).catch(e=>{$('feedback').textContent=e.message;});
