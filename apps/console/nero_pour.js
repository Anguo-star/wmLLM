// The timeline contains MuJoCo world poses (m, wxyz) and integer particle positions (mm).
function pourReplay(panel,report,id,note){
  const names={recorded:'实录指令',learned:'关节 RUA',cartesian:'夹爪目标',ik:'逆解与伺服'};
  const colors={blue:'#72b3ff',red:'#ff867f',yellow:'#ffd173',green:'#6eddb2'};
  const {model,summary,cases}=report;
  const stage=el('select'),view=el('select'),play=el('button','播放','compact'),scrub=el('input');
  const canvas=el('canvas'),row=el('div',null,'row'),controls=el('div',null,'row');
  const current=el('p'),result=el('p'),time=el('small'),download=el('a','下载场景、控制代码、逐帧轨迹和报告 (.zip)');
  canvas.width=1400;canvas.height=580;
  canvas.style.cssText='width:100%;display:block;border-radius:10px;margin:12px 0;background:#091520';
  canvas.setAttribute('aria-label','仿真杯体、夹指和颗粒位置');
  stage.style.flex='1 1 220px';stage.style.minWidth='0';view.style.width='105px';
  stage.setAttribute('aria-label','仿真记录');view.setAttribute('aria-label','观察方向');
  view.add(new Option('斜视','0.58'));view.add(new Option('俯视',String(Math.PI/2)));view.add(new Option('正视','0'));
  scrub.type='range';scrub.min='0';scrub.style.flex='1';scrub.setAttribute('aria-label','仿真时刻');
  controls.append(play,scrub,time);row.append(stage,view);
  cases.forEach((c,i)=>stage.add(new Option(c.episode+' · '+names[c.mode]+' · '+(!c.result?'定位失败':c.result.success?'通过':'未通过'),i)));
  const total=Object.entries(summary.modes).map(([k,s])=>names[k]+' '+s.passed+'/'+s.requested).join('　');
  download.href='/production?real2sim=1&result='+encodeURIComponent(id)+'&download=nero';download.download='nero.zip';
  panel.replaceChildren(el('h3','仿真通过数　'+total),row,canvas,controls,current,result,
    el('p','杯色对应任务顺序。接收量和洒落量按等效颗粒计，播放时杯外数包含飞行中的颗粒。夹爪目标和逆解策略使用仿真杯位，未核验硬件关节限位、整臂碰撞和真机成败。'),download);
  const info=el('details');
  info.append(el('summary','定位与称重核验'));
  if(summary.grasp_count)info.append(el('p','首帧杯位对照夹爪闭合位置 · '+summary.grasp_count+' 次 · 偏差 P95 '+summary.grasp_p95_mm.toFixed(1)+' mm'));
  if(summary.visible_final_count)info.append(el('p','实录指令回放对照末帧可见杯位 · '+summary.visible_final_count+' 只 · 中位数 '+summary.visible_final_median_mm.toFixed(1)+' mm · P95 '+summary.visible_final_p95_mm.toFixed(1)+' mm'));
  info.append(el('p',summary.weighed_episodes?'称重 '+summary.weighed_episodes+' 条 · 各部分份额平均绝对误差 '+(summary.mean_abs_fraction_error*100).toFixed(1)+' 个百分点':'未提供对应称重记录，无法核验实际转移量。'));
  panel.insertBefore(info,download);
  let frames=[],seq=0,timer,disposed=false;
  function pause(){clearTimeout(timer);timer=null;play.textContent='播放'}
  function draw(){
    const c=cases[+stage.value],cfg=model.config,frame=frames[+scrub.value];
    if(!frame)return;
    const g=canvas.getContext('2d'),angle=+view.value,cs=Math.cos(angle),sn=Math.sin(angle);
    const project=([x,y,z])=>[700+1290*x,290+1290*((.145-z)*cs-y*sn)];
    const shift=([x,y,z],[a,b,c])=>[x+a,y+b,z+c];
    const tr=([x,y,z,w,a,b,c],[u,v,h])=>[x+(1-2*b*b-2*c*c)*u+2*(a*b-w*c)*v+2*(a*c+w*b)*h,
      y+2*(a*b+w*c)*u+(1-2*a*a-2*c*c)*v+2*(b*c-w*a)*h,
      z+2*(a*c-w*b)*u+2*(b*c+w*a)*v+(1-2*a*a-2*b*b)*h];
    function path(points,stroke,width,fill){
      g.beginPath();points.map(project).forEach(([x,y],i)=>i?g.lineTo(x,y):g.moveTo(x,y));
      if(fill){g.fillStyle=fill;g.fill()}
      if(stroke){g.strokeStyle=stroke;g.lineWidth=width;g.stroke()}
    }
    function circle(center,r){return Array.from({length:49},(_,i)=>shift(center,[r*Math.cos(i*Math.PI/24),r*Math.sin(i*Math.PI/24),0]))}
    g.clearRect(0,0,1400,580);
    for(let i=-10;i<=10;i++)path([[i*.05,-.21,0],[i*.05,.21,0]],'#193044',1.5);
    for(let i=-4;i<=4;i++)path([[-.51,i*.05,0],[.51,i*.05,0]],'#193044',1.5);
    c.scene.goals.forEach((p,i)=>{
      const col=colors[c.scene.colors[i]];
      path(circle([...p,0],.044),col,2,col+'50');
    });
    frame.cups.forEach((pose,i)=>{
      const col=colors[c.scene.colors[i]],radius=cfg.cup_radius_m,h=cfg.cup_height_m/2;
      const base=circle([0,0,-h],radius).map(v=>tr(pose,v));
      const top=circle([0,0,h],radius).map(v=>tr(pose,v));
      path(base,col,2,col+'45');
      for(let j=0;j<48;j++)path([base[j],base[j+1],top[j+1],top[j],base[j]],null,0,col+'3c');
      path(top,col,4);path([top[0],base[0]],col,1.5);path([top[24],base[24]],col,1.5);
    });
    frame.grains.forEach(pos=>{
      const [x,y]=project(pos.map(v=>v/1000)),r=cfg.grain_radius_m*1200;
      g.beginPath();g.arc(x,y,r,0,Math.PI*2);g.fillStyle='#ffeac1';g.fill();
      g.strokeStyle='#a88655';g.lineWidth=1.3;g.stroke();
    });
    frame.jaws.forEach(p=>{
      const corners=[[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]];
      for(const s of [-1,1]){
        const vertices=corners.map(([u,v])=>tr(p,[u*.021,v*.014,s*.004]));
        path(vertices,'#e3f0ff',2,'#96b2cc70');
      }
    });
    g.font='23px sans-serif';g.fillStyle='#99b5d1';g.fillText('MuJoCo   /   '+names[c.mode],32,42);
    time.textContent=frame.time.toFixed(1)+' / '+frames.at(-1).time.toFixed(1)+' s';
    current.textContent='供米杯 '+frame.counts[0]+'　接收杯 '+frame.counts.slice(1,-1).join(' · ')+'　杯外 '+frame.counts.at(-1);
  }
  function advance(){
    if(disposed||+scrub.value>=frames.length-1){pause();return}
    scrub.value=+scrub.value+1;draw();timer=setTimeout(advance,50);
  }
  play.onclick=()=>{if(timer)return pause();if(+scrub.value===frames.length-1)scrub.value=0;play.textContent='暂停';advance()};
  scrub.oninput=()=>{pause();draw()};view.onchange=draw;
  async function load(){
    const turn=++seq,c=cases[+stage.value],r=c.result;
    pause();frames=[];canvas.hidden=controls.hidden=true;current.textContent='';result.textContent='';
    if(!r){result.textContent='布局无法可靠还原，本条计入失败。'+c.error;return}
    try{
      const arr=await request('/production?real2sim=1&result='+encodeURIComponent(id)+'&pour_case='+stage.value);
      if(disposed||seq!==turn)return;
      frames=arr;scrub.max=frames.length-1;scrub.value=0;
      result.textContent='最终接收 '+r.received.join(' / ')+'，剩余 '+r.remaining+'，洒落 '+r.spilled+'。杯底相对杯垫偏差 '+r.placement_mm.join(' / ')+' mm。';
      const k=r.usage?.kinematics;
      if(k)result.textContent+=' 逆解 '+k.steps+' 步，臂展最小余量 '+k.reach_margin_mm.toFixed(1)+' mm。'+(c.mode==='ik'?'伺服跟踪峰值偏差 '+k.peak_tracking_mm.toFixed(1)+' mm。':'');
      if(r.usage?.unreachable)result.textContent+=' 部分目标超出臂展，已中止。';
      if(!r.success){
        const fields={grasped:'双指接触',released:'释放',lifted:'抬升',placed:'放置',upright:'直立',received:'接收量',spill:'洒落量',reachable:'臂展'};
        result.textContent+=' 未通过 '+Object.keys(r.checks).filter(key=>!r.checks[key]).map(key=>fields[key]).join('、')+'。';
      }
      canvas.hidden=controls.hidden=false;draw();
    }catch(e){if(!disposed&&seq===turn)note(e.message,true)}
  }
  stage.onchange=load;load();
  return ()=>{disposed=true;pause()};
}
