// Private motion snapshots. Nothing here writes browser storage or reads local history.
(()=>{
  "use strict";
  const $=id=>document.getElementById("motion"+id);
  const root=$("Root"),panel=$("Panel"),code=$("Code"),consent=$("Consent"),training=$("Training");
  const records=$("Records"),viewer=$("Viewer"),slider=$("Slider"),canvas=$("Canvas");
  const context=()=>window.motionLibraryContext();
  const names={unknown:"未知",forehand:"正手",one_hand_backhand:"单反",two_hand_backhand:"双反",
    serve:"发球",forehand_volley:"正手截击",backhand_volley:"反手截击",overhead:"高压",
    forehand_slice:"正手削球",backhand_slice:"反手削球",slice:"削球（未分侧）"};
  const metrics={seq_lead:"动力链顺序",xfactor_magnitude:"肩髋分离",contact_forward:"腕髋前后距离",
    contact_height:"相对腕高",rot_pre_frac:"触球前转体占比"};
  let epoch=0,job=null,timeout,active=null,saved=null,deleted=false,entries=[],history=null,index=0,raf=0;
  function node(parent,tag,txt,cls){
    const el=document.createElement(tag);
    if(cls)el.className=cls;
    if(tag==="button")el.type="button";
    el.textContent=txt;parent.appendChild(el);return el;
  }
  function message(text,error=false){
    $("Status").textContent=text;$("Status").dataset.error=String(error);
  }
  function state(){
    const {active:live,provable}=context();
    const current=live&&provable&&!deleted;
    $("ReadOnly").hidden=!live||current;
    $("ReadOnly").textContent=deleted?"本次档案已删除。如需再次保存，请重新分析。":"本次分析没有页面凭证。请使用支持安全随机数的浏览器，刷新后重新分析。";
    $("Open").textContent=panel.hidden?(current?"保存本次训练 · 我的动作档案":"我的动作档案"):"关闭动作档案";
    $("Open").setAttribute("aria-expanded",String(!panel.hidden));
    $("Write").hidden=!current;
    $("Save").textContent=saved?"保存本次训练的新版本":"保存本次训练";
    $("Save").disabled=!!job||!current||!consent.checked;
    consent.disabled=training.disabled=!!job||!current;
    $("Refresh").disabled=!!job;
    for(const el of panel.querySelectorAll("#motionRecords button,#motionRecords select,#motionCards button,#motionCards select")){
      el.disabled=!!job||el.hasAttribute("data-locked");
    }
  }
  function stop(){
    if(raf)cancelAnimationFrame(raf);
    raf=0;$("Play").textContent="播放";
  }
  function clearView(){
    stop();active=history=null;viewer.hidden=true;
    canvas.width=canvas.height=1;
    $("Cards").replaceChildren();$("Frame").textContent=$("Title").textContent="";
  }
  function reset(close){
    ++epoch;job?.abort();job=null;clearTimeout(timeout);
    clearView();entries=[];records.replaceChildren();
    consent.checked=training.checked=false;message("");
    if(close){code.value="";panel.hidden=true;}
    state();
  }
  function idle(){
    clearTimeout(timeout);
    if(!panel.hidden)timeout=setTimeout(()=>reset(true),300000);
  }
  function mount(){
    if(window.motionLibraryEnabled!==true)return;
    root.hidden=false;reset(true);
  }
  window.addEventListener("motion-library-ready",mount);
  window.addEventListener("motion-session",()=>{saved=null;deleted=false;reset(true);});
  window.addEventListener("pagehide",()=>reset(true));
  document.addEventListener("visibilitychange",()=>{if(document.hidden)stop();});
  for(const ev of ["click","input","keydown"])panel.addEventListener(ev,idle);
  $("Open").onclick=()=>{
    if(!panel.hidden)return reset(true);
    panel.hidden=false;state();idle();
  };
  $("Lock").onclick=()=>reset(true);
  code.oninput=()=>{reset(false);idle();};
  consent.onchange=state;
  mount();

  async function request(op,body,done){
    if(job||panel.hidden||root.hidden)return;
    const credential=code.value.trim();
    if(!/^[A-Za-z0-9_-]{43}$/.test(credential)){message("请输入有效的个人档案码。",true);code.focus();return;}
    const stamp=epoch,ctrl=job=new AbortController();
    const options={method:"POST",headers:{"Content-Type":"application/json",Authorization:"Bearer "+credential},
      body:JSON.stringify(body),signal:ctrl.signal,redirect:"error",mode:"same-origin",credentials:"omit",cache:"no-store"};
    state();message(op==="save"?"正在保存动作和评分…":"正在读取或更新档案…");
    let data;
    try{
      const response=await (op==="save"?context().save(body,options):fetch("/api/motion/"+op,options));
      if(stamp!==epoch)return;
      if(!response.ok){
        if(op==="save"&&response.status===409){
          const prior=await response.json();
          if(stamp!==epoch)return;
          if(prior.meta){
            saved=prior.meta;clearView();update(saved);
            message("之前的保存已成功。请核对第 "+saved.version+" 版，若有新调整再同意保存。");
            return;
          }
        }
        const reasons={401:"档案码无效，请核对。",403:"请核对档案码、授权和当前分析会话。",404:"档案或分析会话已失效，请刷新列表。",
          409:"档案版本已变化，请重新读取后再操作。",410:"分析会话已过期，请重新分析。",413:"档案过大，请缩短片段。",
          422:"此记录暂时无法保存，请检查分析是否完成。",429:"正在处理其他请求，请稍后重试。",507:"存储空间不足，未能保存。"};
        message(reasons[response.status]||"档案操作失败，请刷新列表核对。",true);return;
      }
      data=await response.json();
    }catch(e){if(stamp===epoch)message("暂时无法完成，请先刷新列表核对，再重试。",true);return;}
    finally{
      if(stamp===epoch){
        job=null;
        if(op==="save")consent.checked=training.checked=false;
        state();idle();
      }
    }
    if(stamp!==epoch)return;
    try{done(data);state();}
    catch(e){clearView();message("当前版本格式不兼容，请刷新列表。",true);}
  }
  function update(meta){
    entries=[meta,...entries.filter(x=>x.id!==meta.id)];
    if(saved?.id===meta.id)saved=meta;
    list();
  }
  $("Save").onclick=()=>{
    const ctx=context();
    if(!consent.checked||!ctx.active||!ctx.provable||deleted)return;
    if(ctx.busy)return message("请等待分析或球拍追踪完成后再保存。",true);
    if(ctx.draft)return message("请先提交或撤销尚未计算的帧调整。",true);
    request("save",{consent:true,training:training.checked,expected:saved?.version||0},({meta})=>{
      saved=meta;clearView();update(meta);
      message("已保存 · 第 "+meta.version+" 版。调整评分或补充球拍后可再次保存。");
    });
  };
  $("Refresh").onclick=()=>request("list",{},data=>{
    clearView();entries=data.records;
    const fresh=entries.find(m=>m.id===saved?.id);
    if(fresh)saved=fresh;
    list();message(entries.length?"共 "+entries.length+" 条训练记录。":"还没有保存的训练。");
  });
  function list(){
    records.replaceChildren();
    for(const m of entries){
      const card=node(records,"article","","maSection");
      node(card,"b",new Date(m.created*1000).toLocaleString("zh-CN",{hour12:false}));
      node(card,"div","共 "+m.version+" 版 · "+(m.bytes/1048576).toFixed(2)+" MiB · "+(m.training?"已同意模型训练":"未授权模型训练"),"maText");
      const row=node(card,"div","","maRow");
      const versions=node(row,"select","","motionVersion");
      versions.setAttribute("aria-label","选择保存版本");
      for(let k=m.version;k>0;k--)node(versions,"option","第 "+k+" 版"+(k===m.version?"（最新）":"")).value=k;
      node(row,"button","回放","motionLoad").onclick=()=>load(m,+versions.value);
      if(m.training)node(row,"button","撤回训练授权","motionRevoke").onclick=()=>{
        request("revoke",{id:m.id},({meta})=>{
          clearView();training.checked=false;update(meta);message("已撤回后续模型训练授权。");
        });
      };
      const del=node(row,"button","删除","motionDelete maDanger");
      del.onclick=()=>{
        list();
        const idx=entries.indexOf(m),box=records.children[idx];
        node(box,"p","将删除此训练的全部 "+m.version+" 个版本，无法在页面恢复。","maText");
        const actions=node(box,"div","","maRow");
        node(actions,"button","取消").onclick=list;
        const confirm=node(actions,"button","确认删除全部版本","maDanger");confirm.id="motionDeleteConfirm";
        confirm.onclick=()=>request("delete",{id:m.id,expected:m.version},()=>{
          if(active?.id===m.id)clearView();
          if(saved?.id===m.id){saved=null;deleted=true;consent.checked=training.checked=false;}
          entries=entries.filter(e=>e.id!==m.id);
          list();message("已删除该训练的全部版本。");
        });
      };
    }
  }
  function load(meta,version){
    stop();
    request("load",{id:meta.id,version},data=>{
      clearView();
      if(data.meta.id!==meta.id||data.meta.version!==version||!Number.isInteger(data.meta.latest)||version>data.meta.latest)throw new Error();
      if(data.meta.latest!==meta.version){
        meta={...data.meta,version:data.meta.latest};update(meta);
      }
      active=meta;history=data;
      const b=history.base,n=b.frames.length;
      if(!n||!(b.width>0&&b.height>0))throw new Error();
      const scale=Math.min(1,1200/Math.max(b.width,b.height));
      canvas.width=Math.round(scale*b.width);canvas.height=Math.round(scale*b.height);
      slider.max=n-1;
      const rackets=new Map(),balls=new Map();
      for(const group of history.rackets||[]){
        for(const p of group.points||[])rackets.set(p.frame,p);
      }
      for(const p of b.balls||[])balls.set(p.frame,p);
      history.racketMap=rackets;history.ballMap=balls;
      const valid=Array.isArray(b.times)&&b.times.length===n&&b.times.every((x,i)=>Number.isFinite(x)&&(!i||x>b.times[i-1]));
      history.times=valid?b.times.map(x=>x-b.times[0]):b.frames.map((_,i)=>i/(b.fps||30));
      const title="第 "+version+" 版 · "+n+" 帧 · "+data.scores.length+" 拍";
      $("Title").textContent=title;viewer.hidden=false;
      for(const shot of data.scores)renderScore(shot,meta,version);
      draw(data.scores[0]?.contact??0);message("已载入"+title);
      viewer.scrollIntoView?.({block:"nearest"});
    });
  }
  function renderScore(s,meta,version){
    const box=node($("Cards"),"article","","maSection");
    const row=node(box,"div","","maRow");
    const motion=s.motion_estimate||{};
    node(row,"b","第 "+(s.shot+1)+" 拍"+(Number.isInteger(motion.total_25)?" · "+motion.total_25+" / 25":""));
    node(row,"button","定位第 "+s.contact+" 帧").onclick=()=>{stop();draw(s.contact);canvas.scrollIntoView?.({block:"nearest"});};
    const label=Object.prototype.hasOwnProperty.call(names,s.action?.label)?s.action.label:"unknown";
    const origin=({manual:"人工标注",user:"本人标注",model:"模型候选"})[s.action?.source];
    node(box,"p",origin?names[label]+" · "+origin:"正手分析模式 · 动作未确认","maText");
    if(label!=="forehand"&&label!=="unknown")node(box,"p","分数沿用正手分析，仅供参考，未按此动作重新评分。","maText");
    for(const item of motion.items||[]){
      const itemRow=node(box,"div","","maScore");
      node(itemRow,"span",metrics[item.key]||item.label);
      const score=node(itemRow,"b",Number.isInteger(item.score)?item.score+" / 5":"暂缺");
      const strict=s.score_evidence?.metrics?.some(x=>x.key===item.key&&x.state==="stable"&&Number.isFinite(x.score_reference_median));
      if(motionNeedsEstimate(item,strict))node(score,"small"," 估算","motionEstimateTag");
      if(!Number.isInteger(item.score)&&item.hint)node(box,"small",item.hint);
    }
    if(Number.isFinite(s.report?.score))node(box,"p","严格参考分 "+s.report.score+" / 100","maText");
    if(version!==meta.version){node(box,"p","历史版本只读。可在最新版更正动作。","maText");return;}
    const actions=node(box,"div","","maRow"),sel=node(actions,"select","","motionAction");
    sel.setAttribute("aria-label","第 "+(s.shot+1)+" 拍动作");
    for(const [id,name] of Object.entries(names))node(sel,"option",name).value=id;
    sel.value=label;
    const save=node(actions,"button","保存动作到新版","motionLabel");
    save.dataset.locked="1";
    sel.onchange=()=>{
      if(sel.value===label)save.dataset.locked="1";else delete save.dataset.locked;
      state();
    };
    save.onclick=()=>request("label",{id:meta.id,expected:version,shot:s.shot,label:sel.value},({meta:next})=>{
      clearView();update(next);load(next,next.version);
    });
  }
  function draw(i){
    if(!history)return;
    const b=history.base;
    index=Math.max(0,Math.min(b.frames.length-1,Math.round(i)));slider.value=index;
    const f=b.frames[index],ctx=canvas.getContext("2d"),w=canvas.width,h=canvas.height;
    ctx.clearRect(0,0,w,h);
    const scale=Math.max(1,Math.max(w,h)/400);
    const line=(a,z,c)=>{ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...z);ctx.strokeStyle=c;ctx.lineWidth=2*scale;ctx.stroke();};
    const dot=(a,c,hollow,r)=>{ctx.beginPath();ctx.arc(...a,r*scale,0,2*Math.PI);ctx.lineWidth=1.6*scale;
      ctx.strokeStyle=ctx.fillStyle=c;hollow?ctx.stroke():ctx.fill();};
    const pts=(f?.img||[]).map(q=>q&&q[3]>=.6&&Number.isFinite(q[0])&&Number.isFinite(q[1])&&q[0]>=0&&q[0]<=1&&q[1]>=0&&q[1]<=1?[q[0]*w,q[1]*h]:null);
    for(const [a,z] of b.connections||[])if(pts[a]&&pts[z])line(pts[a],pts[z],"#6de2c4");
    for(const q of pts)if(q)dot(q,"#edfff8",false,2);
    const px=(x,y)=>[x*w/b.width,y*h/b.height];
    const ball=history.ballMap.get(index),rim=history.racketMap.get(index);
    if(ball)dot(px(ball.x,ball.y),"#ffbd69",ball.estimated||ball.source==="estimate",4);
    if(rim){
      const p=px(rim.x,rim.y);
      if(rim.grip)line(p,px(...rim.grip),"#8ddcfd");
      dot(p,"#c4f574",rim.estimated||rim.source==="estimate",5);
    }
    $("Frame").textContent="第 "+index+" 帧 · "+history.times[index].toFixed(2)+" 秒"+(!pts.some(Boolean)?" · 骨架缺失":"")+(rim?.grip?" · 握持端推断":"");
  }
  slider.oninput=()=>{stop();draw(+slider.value);};
  $("Play").onclick=()=>{
    if(raf)return stop();
    if(!history)return;
    const times=history.times;
    if(index===times.length-1)draw(0);
    const start=performance.now()-times[index]*1000;
    $("Play").textContent="暂停";
    function step(t){
      if(!history)return;
      const elapsed=(t-start)/1000;
      let next=index;
      while(next+1<times.length&&times[next+1]<=elapsed)next++;
      if(next!==index)draw(next);
      if(index===times.length-1)stop();else raf=requestAnimationFrame(step);
    }
    raf=requestAnimationFrame(step);
  };
})();
