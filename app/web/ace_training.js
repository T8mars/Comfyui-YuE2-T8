(() => {
  'use strict';
  const el=id=>$('#act-'+id), val=id=>el(id).value, esc=escapeHtml;
  const kinds=['ace_train','ace_compare','ace_merge'];
  let inventory={sessions:[],adapters:[]}, refreshing=0;
  const selected=()=>inventory.adapters.find(x=>x.id===val('adapter'));
  const sessions=()=>$$('#act-sessions input:checked').map(x=>x.value);
  const msg=text=>el('message').textContent=text;
  const taskTitle={abc:'旋律',music:'音乐序列',dit:'声学'};
  const label=a=>taskTitle[a.task]+' · '+a.id.slice(0,8)+' · '+(a.layers||1)+' 层 R'+a.rank+' · '+(a.step?'第 '+a.step+' 步':'基础模型')+(a.selection==='validation'?' · 验证优选':'');
  const validNumber=id=>{
    const field=el(id);
    field.required=true;
    if(!field.reportValidity())throw Error('请检查 '+field.parentElement.firstChild.textContent);
    return Number(field.value);
  };
  function samples() {
    const task=val('task'),visible=task==='abc',old=sessions();
    el('score-pairs').hidden=!visible;
    el('research').hidden=visible;
    el('file').accept=visible?'.mp3,.wav,.flac,.ogg,.m4a,.aac':'.mp3,.wav,.flac,.ogg';
    for(const row of el('tracks').querySelectorAll('.act-group-label'))row.hidden=visible;
    el('explain').textContent=visible?'录音先通过 SheetSage2 转为乐谱。只学习旋律和记谱，不克隆歌手的声音。相同风格和歌词会按同一组划分。':
      (task==='music'?'学习曲风、歌词与演唱和编曲序列的关系。':'在固定音乐序列下学习人声质感和伴奏音色。')+'请选择完整录音或 ACE 存档中的一种。录音使用估算特征，有人声时请填写全曲歌词。';
    const items=inventory.sessions.filter(x=>x.tasks.includes(task));
    el('sessions').innerHTML=items.map(s=>'<label class="check"><input type="checkbox" value="'+esc(s.id)+'" '+(old.includes(s.id)?'checked':'')+'><span>'+esc(s.title)+'<br><small>'+esc(s.id.slice(0,8))+' · '+(s.seconds>0?s.seconds+' 秒':'纯乐谱')+' · 循环深度 '+s.depth+'</small></span></label>').join('')||
      '<p class="meta">暂无可用存档。'+(visible?'可直接选择上方录音或乐谱。':'可选择上方完整录音。')+'</p>';
  }
  function status(reset=false) {
    const a=selected();
    if(reset){el('split').value=a?.validation?'validation':'train';el('index').value=1;}
    el('index').max=Math.max(1,a?.[val('split')]||0);
    el('split').options[0].disabled=!a?.validation;
    el('help').textContent=a?'训练集 '+a.train+' 首 · 验证集 '+a.validation+' 首。'+
      (a.improved===null?'没有独立验证集，训练集试听仅能检查拟合。':a.improved?'验证损失下降，仍需试听。':'验证损失没有改善，建议重新选材和调整参数。'):'完成训练后可在这里试听，也可在歌曲创作的 ACE 参数中选择 LoRA。';
    for(const id of ['compare','use','merge'])if(!el(id).dataset.jobId&&!el(id).dataset.submitting)el(id).disabled=!a||(id==='compare'&&!a[val('split')]);
  }
  async function refresh(prefer) {
    const token=++refreshing;
    const data=await api('/api/ace/training');
    if(token!==refreshing)return;
    inventory=data;
    samples();
    for(const list of [el('adapter'),...$$('[data-ace="adapter"],[data-ace="adapter_aux"]')]){
      const isPanel=list===el('adapter'),last=list.value;
      const id=isPanel?(prefer||last):last;
      list.replaceChildren();
      if(!isPanel||!data.adapters.length)list.add(new Option(isPanel?'暂无 LoRA':'不使用',''));
      for(const a of data.adapters){
        if(list.dataset.ace==='adapter_aux'&&a.task!=='dit')continue;
        const opt=new Option(label(a),a.id);
        opt.dataset.task=a.task;
        opt.dataset.depth=a.depth;
        list.add(opt);
      }
      if(id && data.adapters.some(a=>a.id===id))list.value=id;
      if(!isPanel && last!==list.value)list.dispatchEvent(new Event('change',{bubbles:true}));
    }
    status(true);
  }
  // Keep the guide independent of both the training form and the job queue.
  const guide=$('#training-guide');
  for(const button of $$('[data-training-guide]')){
    button.addEventListener('click',()=>{
      const engine=button.dataset.trainingGuide==='rvc'?'rvc':
        ($('#training').classList.contains('act-active')?'ace':'yue');
      $('#tg-engine').textContent={ace:'ACE Flash',yue:'YuE2',rvc:'RVC'}[engine];
      for(const page of guide.querySelectorAll('[data-guide-page]')){
        page.hidden=page.dataset.guidePage!==engine;
      }
      for(const item of guide.querySelectorAll('[data-guide-task]')){
        item.hidden=!item.dataset.guideTask.split(' ').includes(val('task'));
      }
      const page=guide.querySelector('[data-guide-page]:not([hidden])');
      page.querySelectorAll('details').forEach((section,index)=>{section.open=index===0;});
      guide.showModal();
      guide.querySelector('.tg-body').scrollTop=0;
    });
  }
  $('#tg-close').addEventListener('click',()=>guide.close());
  guide.addEventListener('click',event=>{
    if(event.target!==guide)return;
    const box=guide.getBoundingClientRect();
    if(event.clientX<box.left||event.clientX>box.right||event.clientY<box.top||event.clientY>box.bottom)guide.close();
  });
  function panel(on){
    $('#training').classList.toggle('act-active',on);
    $('#acetr-tab').classList.toggle('active',on);
    $('#yuetr-tab').classList.toggle('active',!on);
    if(on)refresh().catch(e=>msg(e.message));
    else $$('#acetr audio').forEach(a=>a.pause());
  }
  $('#acetr-tab').onclick=()=>panel(true);
  $('#yuetr-tab').onclick=()=>panel(false);
  el('task').onchange=()=>{el('personal').checked=false;samples();el('consent').checked=false;};
  el('adapter').onchange=()=>status(true);
  el('split').onchange=()=>{el('index').value=1;status();};
  el('refresh').onclick=()=>refresh().catch(e=>msg(e.message));
  el('file').onchange=()=>{
    el('consent').checked=false;
    el('personal').checked=false;
    el('tracks').innerHTML=[...el('file').files].map((file,i)=>'<article><b>'+esc(file.name)+'</b><label class="act-group-label" '+(val('task')==='abc'?'hidden':'')+'>曲名（同曲不同版本请填相同名称）<input maxlength="180" id="act-song-'+i+'"></label><label>曲风、配器与人声说明<input id="act-caption-'+i+'" maxlength="4096" placeholder="例如：普通话男声，木吉他、钢琴、温暖流行摇滚"></label><label>授权歌词（选填）<textarea id="act-lyrics-'+i+'" rows="2"></textarea></label><details class="act-group-label" '+(val('task')==='abc'?'hidden':'')+'><summary>录音对应的 ABC 乐谱与节拍（选填）</summary><label>ABC 乐谱<textarea rows="5" id="act-abc-'+i+'" spellcheck="false" placeholder="粘贴与这段录音对齐的乐谱，留空按无谱训练"></textarea></label><div class="act-grid"><label>BPM（0 读谱）<input type="number" id="act-bpm-'+i+'" min="0" max="400" value="0"></label><label>拍号分子（0 读谱）<input type="number" id="act-meter-'+i+'" min="0" max="32" value="0"></label><label>调性（留空读谱）<input id="act-key-'+i+'" placeholder="C minor"></label></div></details></article>').join('');
  };
  el('pairs').onchange=el('sessions').onchange=()=>el('consent').checked=false;
  async function start(button){
    const task=val('task'),sessionsList=sessions();
    if(!el('consent').checked||!val('rights').trim())throw Error('请填写素材来源与训练授权，并勾选确认。');
    let pairs=[];
    if(task==='abc'&&el('pairs').files.length){
      pairs=JSON.parse(await el('pairs').files[0].text());
      if(!Array.isArray(pairs))throw Error('训练对 JSON 应为数组。');
    }
    const records=[...el('file').files].map((file,i)=>({file,i,song:val('song-'+i).trim(),caption:val('caption-'+i).trim(),lyrics:val('lyrics-'+i).trim()}));
    if(records.length&&task!=='abc'){
      if(sessionsList.length)throw Error('整曲录音与计算存档请分批训练。');
      if(!el('personal').checked)throw Error('请确认社区录音编码组件仅用于个人非商业研究。');
      if(records.some(x=>!/[.](wav|mp3|flac|ogg)$/i.test(x.file.name)))throw Error('请选择 WAV、FLAC、MP3 或 OGG 文件。');
    }
    if(records.some(x=>!x.caption))throw Error('请逐首填写曲风与旋律说明。');
    if(!records.length&&!pairs.length&&!sessionsList.length)throw Error('请选择可训练的素材。');
    const req={task,sessions:sessionsList,recordings:[],pairs,personal_research:el('personal').checked,confirmed:true,rights:val('rights'),device:val('device'),
      validation:validNumber('fraction'),lr:validNumber('lr'),rank:+val('rank'),accumulation:validNumber('accumulation'),seed:validNumber('seed'),steps:validNumber('steps')};
    for(const k of ['layers','save_every','patience','min_delta'])req[k]=validNumber(k);
    if(req.patience&&(!req.validation||records.length+sessionsList.length+pairs.length<2))throw Error('早停需要独立的验证歌曲。请至少添加两首歌曲并设置验证集占比，或把早停等待次数设为 0。');
    const scope=String(window.workbenchProjectId?.()||'');
    if(records.length+sessionsList.length+pairs.length>128)throw Error('一次最多训练 128 个样本。');
    if(records.some(x=>x.file.size>300000000))throw Error('单个文件过大，每首最多 300 MB。');
    for(const {file,song,caption,lyrics,i} of records) {
      msg('正在导入 '+file.name);
      const {path}=await api('/api/uploads?filename='+encodeURIComponent(file.name),{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:file});
      const extra=task==='abc'?{}:{abc:val('abc-'+i).trim(),bpm:validNumber('bpm-'+i),timesignature:validNumber('meter-'+i),keyscale:val('key-'+i).trim()};
      req.recordings.push({path,song,caption,lyrics,...extra});
    }
    msg('');
    const job=await submit('ace_train',req,el('result'),button,scope);
    if(job?.result?.adapter)await refresh(job.result.adapter);
  }
  async function action(id,button){
    if(id==='start')return start(button);
    const a=selected();
    if(!a)throw Error('请先选择 LoRA。');
    const strength=validNumber('strength');
    if(id==='use'){
      const opts=window.aceStudio.draft('create');
      window.aceStudio.restore('create',{...opts,engine:'ace',adapter:a.id,adapter_aux:'',strength,mode:a.task==='abc'?'score':opts.mode});
      activateTab($('.tab[data-tab="create"]'));
      const more=$('#ace-create-tools .ace-more');
      more.open=true;
      more.querySelector('[data-ace=adapter]').focus();
      return;
    }
    const req={adapter:a.id,strength,seed:validNumber('seed'),device:val('device')};
    if(id==='compare')Object.assign(req,{seconds:validNumber('length'),index:validNumber('index')-1,split:val('split')});
    if(id==='merge'&&!confirm('将在本机新建一份约 11 GB 的 BF16 模型。原文件保留。继续导出？'))return;
    return submit('ace_'+id,req,el('result'),button);
  }
  for(const id of ['start','compare','merge','use'])el(id).onclick=async function(){
    msg('');
    this.disabled=true;
    try {await action(id,this);}catch(e){msg(e.message);}
    finally{if(!this.dataset.jobId)this.disabled=false;status();}
  };
  function cards(job) {
    const r=job.result||{}, url=f=>esc(audioUrl(job.id,'artifacts/'+f));
    const card=html=>'<article class="act-card">'+html+'</article>';
    if(!TERMINAL.has(job.status))return card('<div class="act-row"><b>'+esc(stageLabel(job.stage))+'</b>'+
      (job.total?'( '+job.completed+' / '+job.total+' ) '+((job.stage==='ace_transcribe'||job.stage?.startsWith('ace_encode_'))?'首':'步'):'')+
      (job.train_loss!=null?' · 训练损失 '+Number(job.train_loss).toFixed(4):'')+
      '<button class="ghost" data-act-stop="'+esc(job.id)+'">停止任务</button></div><progress max="1" '+(job.progress==null?'':'value="'+Number(job.progress)+'"')+'></progress>');
    if(job.status!=='complete')return card('<p class="act-warning">'+esc(job.error||'任务已取消')+'</p>');
    if(r.merged)return card('<h3>已导出 BF16 模型</h3><code>'+esc(r.merged)+'</code>');
    if(r.dataset) {
      const d=r.dataset;
      const saved=(r.checkpoints||[]).map(cp=>'<a class="ghost" download href="'+url(cp.adapter+'.safetensors')+'">第 '+Number(cp.step)+' 步'+(cp.validation==null?'':' · '+Number(cp.validation).toFixed(5))+'</a>').join('');
      return card('<h3>'+esc(taskTitle[r.task])+' LoRA · '+esc(r.adapter.slice(0,8))+'</h3><p>训练 '+d.train+' 首 · 验证 '+d.validation+' 首 · 去重 '+d.duplicates+' 首 · 选用第 '+r.selected_step+' / '+r.steps+' 步</p>'+
        (r.completed_steps?'<p>实际完成 '+r.completed_steps+' 步'+(r.stopped_early?' · 已提前停止':'')+' · 末尾 '+r.layers+' 层 · 秩 '+r.rank+' · 带谱录音 '+(d.scored||0)+' 首</p>':'')+
        (r.selection==='baseline'?'<p class="act-warning">微调未优于基础模型，推荐保持原版。可从检查点列表试听其他步数。</p>':'')+
        (saved?'<details><summary>已保存的检查点 · 点击下载权重</summary><div class="toolbar">'+saved+'</div><p>也可在下方 LoRA 列表按步数切换试听。</p></details>':'')+
        (d.validation?'<p>验证损失 '+Number(r.before.validation).toFixed(5)+' → '+Number(r.after.validation).toFixed(5)+' · '+r.validation_wins+' / '+r.validation_songs+' 首下降</p>':'<p class="act-warning">没有验证集，无法判断泛化效果。</p>')+
        '<p class="meta">损失不代表听感，请使用盲听检查节奏、旋律完整度和音质。</p><div class="toolbar"><a class="ghost" download href="'+url(r.adapter+'.safetensors')+'">下载 LoRA</a><a class="ghost" download href="'+url(r.adapter+'.json')+'">训练报告</a></div>');
    }
    if(!r.comparison)return card('本次任务没有可用结果。');
    const listen=(id,title)=>'<div><b>'+esc(title)+'</b>'+(r[id+'_error']?'<p class="act-warning">'+esc(r[id+'_error'])+'</p>':'<audio controls preload="metadata" src="'+url(id+'.flac')+'"></audio>')+
      (r.task==='abc'&&id!=='reference'?'<a download href="'+url(id+'.abc')+'">乐谱</a>':'')+
      (r[id+'_summary']?'<small> 全谱 '+esc(r[id+'_summary'])+'</small>':'')+'</div>';
    const canVote=!r.A_error&&!r.B_error;
    return card('<h3>盲听对比 · '+(r.split==='validation'?'验证集':'训练集')+'第 '+(r.index+1)+' 首</h3><p>'+esc(r.caption)+'</p>'+
      (r.output_seconds?'<p class="meta">A '+Number(r.output_seconds[0]).toFixed(1)+' 秒 · B '+Number(r.output_seconds[1]).toFixed(1)+' 秒'+(r.encoder?' · 录音估算编码':'')+'</p>':'')+
      (r.reference?listen('reference',r.reference):'')+(r.task==='abc'?listen('score','目标旋律'):'')+
      '<div class="act-grid">'+listen('A','版本 A')+listen('B','版本 B')+'</div>'+
      (r.warning?'<p class="act-warning">'+esc(r.warning)+'</p>':'')+
      (r.identical_audio||r.task==='abc'&&r.same_tokens?'<p class="act-warning">两版输出相同，未检出变化。</p>':'')+
      (canVote?'<div class="toolbar" data-comparison="'+esc(r.comparison)+'"><button class="ghost" data-vote="A">更喜欢 A</button><button class="ghost" data-vote="B">更喜欢 B</button><button class="ghost" data-vote="tie">无明显差别</button></div>':'<p>有一版无法播放，请检查生成的乐谱并更换种子。</p>'));
  }
  document.addEventListener('click',async e=>{
    const b=e.target.closest('[data-vote],[data-act-stop]');
    if(!b)return;
    if(b.dataset.actStop)return cancelJob(b.dataset.actStop,b);
    const group=b.closest('[data-comparison]');
    if(!group)return;
    group.querySelectorAll('button').forEach(x=>x.disabled=true);
    try {
      const answer=await api('/api/ace/rate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({comparison:group.dataset.comparison,preference:b.dataset.vote})});
      group.textContent='已记录。训练后为 '+answer.adapted+'，原模型为 '+(answer.adapted==='A'?'B':'A')+'。';
    } catch(err){group.textContent=err.message;}
  });
  window.aceTraining={cards,kinds,refresh};
  refresh().catch(e=>msg(e.message));
})();

