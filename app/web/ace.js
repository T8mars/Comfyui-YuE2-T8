(() => {
  'use strict';
  const kinds = {ace_train:'ACE · 训练 LoRA',ace_compare:'ACE · 盲听对照',ace_merge:'ACE · 导出合并模型',ace_generate:'ACE · 歌曲创作',ace_plan:'ACE · 编曲计划',ace_score:'ACE · 自动写谱',
    ace_cover:'ACE · 按谱改编',ace_retake:'ACE · 后段重做',ace_resume:'ACE · 续作',
    ace_preview:'ACE · 乐谱导听',ace_transcribe:'ACE · 参考音频转谱'};
  const esc=escapeHtml;
  const controls = p => $('#ace-'+p+'-tools');
  const field = (p,key) => controls(p).querySelector('[data-ace="'+key+'"]');
  const value = (p,key) => field(p,key)?.value;
  const enabled = p => value(p,'engine')==='ace';
  const post = (path,data) => api(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
  const scope = () => String(window.workbenchProjectId?.()||'');
  const number=(name,label,min,max,v,step=1)=>`<label>${label}<input type="number" data-ace="${name}" min="${min}" max="${max}" value="${v}" step="${step}" required></label>`;
  const select=(name,label,choices)=>`<label>${label}<select data-ace="${name}">${Object.entries(choices).map(([k,v])=>`<option value="${k}">${v}</option>`).join('')}</select></label>`;
  const toggle=(name,label)=>`<label class="check"><input type="checkbox" data-ace="${name}">${label}</label>`;
  const button=(action,label,extra='')=>`<button type="button" class="ghost compact" data-ace-action="${action}" ${extra}>${label}</button>`;
  const postSettings = $('#ace-settings');
  postSettings.innerHTML=`<div class="ace-block">
    <div class="ace-top"><b>ACE Music V1 Flash</b><label class="check"><input id="ace-enabled" type="checkbox">启用本地引擎</label></div>
    <div class="ace-grid"><label>模型目录<input id="ace-models" placeholder="自动查找本地权重" spellcheck="false"></label>
    <label>组件目录<input id="ace-runtime" placeholder="内置组件或本地 .runtime 目录" spellcheck="false"></label></div>
    <p id="ace-diagnostics" role="status" class="meta"></p>
    <div class="toolbar">${button('settings','保存并检查') }${button('defaults','恢复自动查找') }${button('verify','完整校验权重')}</div>
    <details><summary>文件与组件详情</summary><pre id="ace-details"></pre></details></div>`;
  let info,settingsRevision=0,notationPending=false;
  function previewButtons(){
    for(const el of $$('#plan-workbench [data-ace-action=staff],#plan-workbench [data-ace-action=roll]')){
      const reason=info&&!info.settings.enabled?'请在模型与设置中启用 ACE':info&&!info.runtime.notation?'缺少记谱组件':'';
      el.disabled=!!(reason||notationPending||el.dataset.jobId||el.dataset.submitting);
      el.title=reason;
    }
  }
  async function refreshStatus(){
    const rev=++settingsRevision;
    try{
      const data=await api('/api/ace/status');
      if(rev===settingsRevision)refreshInfo(data,!postSettings.dataset.dirty);
    }catch(e){
      if(rev===settingsRevision){
        $('#ace-diagnostics').textContent='检查失败 · '+e.message;
        for(const el of $$('.ace-state')){el.textContent='组件检查失败，请查看设置';el.classList.add('bad');}
      }
    }
  }
  postSettings.addEventListener('input',()=>{postSettings.dataset.dirty='1';});
  function refreshInfo(data,fill=true) {
    info=data;
    if(fill){
      delete postSettings.dataset.dirty;
      $('#ace-enabled').checked=data.settings.enabled;
      $('#ace-models').value=data.settings.model_directory;
      $('#ace-runtime').value=data.settings.runtime_directory;
    }
    const list=Object.entries(data.precisions).filter(([,v])=>v.ready).map(([k])=>k.toUpperCase());
    const text=(data.ready?'已就绪 · '+list.join(' / '):data.settings.enabled?'请检查组件与权重':'已停用')+
       '　记谱 '+(data.runtime.notation?'可用':'缺失')+' · 独立转谱 '+(data.runtime.transcription?'可用':'缺失');
    $('#ace-diagnostics').textContent=text;
    $('#ace-details').textContent=[data.home,data.models,...Object.entries(data.precisions).map(([k,v])=>
      k.toUpperCase()+' · '+(v.ready?(v.hashed?'哈希通过':'快速检查通过'):[...v.missing,...v.invalid].join('、'))+
      (v.drafter?' · 草稿可用':' · 草稿不可用'))].join('\n');
    for(const badge of $$('.ace-state')) {
      badge.textContent='ACE '+text.split('　')[0]; badge.classList.toggle('bad',!data.ready);
      badge.title=text;
    }
    previewButtons();
    const tr=$('#ace-transcription option[value=ace]');
    tr.disabled=!data.settings.enabled||!data.runtime.transcription||!data.runtime.engine;
    if(tr.disabled&&tr.selected){
      const source=$('#ace-transcription');
      source.value='studio';
      source.dispatchEvent(new Event('change',{bubbles:true}));
    }
  }
  const panels=['create','plan','cover'];
  for(const p of panels){
    const mode=p==='cover' ? `<label>转谱来源<select data-ace="transcription" id="ace-transcription"><option value="studio">工作台 · 对齐原曲</option><option value="ace">ACE · 独立转谱</option></select></label>` :
      select('engine','生成引擎',{yue:'YuE2',ace:'ACE Flash'});
    controls(p).innerHTML=`<div class="ace-block">
      <div class="ace-top">${mode}<span class="ace-state" role="status">检查 ACE 组件…</span>
      ${p==='cover'?button('manual','直接粘贴 ABC'):button('examples','<i class="bi bi-music-note-list"></i> 曲风与歌词示例')}</div>
      <div class="ace-options ${p!=='cover'?'hidden':''}">
        <div class="ace-grid">
          ${p==='plan'?select('mode','创作方式',{score:'写 ABC 乐谱',plan:'只生成编曲计划'}):p==='create'?select('mode','创作方式',{direct:'直接生成',score:'先写谱再演唱',input:'使用我的 ABC'}):''}
          ${number('duration','时长（秒，0 自动）',0,600,0,'any')}
          ${number('seed','种子（-1 随机）',-1,4294967295,-1)}
          ${select('batch','候选数',{1:'1 首',2:'2 首',3:'3 首',4:'4 首'})}
        </div>
        ${p==='create'?'<label class="hidden ace-input-score">外部 ABC<textarea rows="6" data-ace="score" spellcheck="false"></textarea></label>':''}
        <details class="ace-more"><summary>ACE 参数与显存设置</summary>
          <div class="ace-grid">
            ${select('adapter','ACE LoRA',{'':'不使用'})}
            ${number('strength','LoRA 强度',0,2,1,'any')}
            ${select('adapter_aux','叠加声学 LoRA',{'':'不使用'})}
            ${number('strength_aux','叠加声学强度',0,2,1,'any')}
            ${select('runtime','推理后端',{vllm:'vLLM',transformers:'Transformers'})}
            ${select('precision','模型精度',{auto:'自动选择',int8:'INT8',int4:'INT4',bf16:'BF16'})}
            ${select('sampler','采样器',{ab3:'AB3',euler:'Euler',euler16:'Euler 16',euler50:'Euler 50'})}
            ${number('steps','采样步数（0 默认）',0,100,0)}
            ${number('bpm','BPM（0 自动）',0,300,0,'any')}
            <label>调性<input data-ace="keyscale" placeholder="例如 C major"></label>
            ${select('timesignature','每小节拍数',{'':'自动','2':'2','3':'3','4':'4','6':'6'})}
            ${number('concurrency','批内并发',1,4,1)}
            ${number('kv_mib','KV 缓存 MiB（0 自动）',0,131072,0)}
            ${number('gpu_share','显存比例（0 自动）',0,1,0,0.01)}
            ${number('audio_gib','音频预算 GiB（0 自动）',0,128,0,0.1)}
            ${number('loop_depth','模型循环深度',1,3,2)}
            ${toggle('staged','强制分阶段加载') }${toggle('low_vram','加强低显存保护') }${toggle('drafter','草稿加速')}
          </div>
          <p class="meta ace-lora-selection" aria-live="polite" hidden></p>
          <p class="meta">启用 LoRA 会按训练深度自动使用 Transformers BF16 分阶段加载。默认按设备选择显存方案。显存紧张时可先用单首、单并发并启用分阶段加载。Transformers 使用 BF16。vLLM 首次编译可能需要几分钟，请预留显存并关闭闲置的 GPU 应用。</p>
        </details>
        <p class="meta">曲风和歌词合计最多 4096 个字符。${p==='cover'?'下方 ACE 按谱改编会重新演唱，直接换声可保留伴奏。':'生成使用当前项目中的曲风与歌词。'}</p>
      </div><p class="ace-issue" role="alert"></p></div>`;
    field(p,'timesignature').value='';
    controls(p).addEventListener('change',()=>{sync(p);controls(p).querySelector('.ace-issue').textContent='';window.assistantDraftChanged?.(p);});
    controls(p).addEventListener('input',e=>{
      if(e.target.matches('textarea,input:not([type=checkbox])'))window.assistantDraftChanged?.(p);
    });
  }
  $('#plan-workbench .toolbar').insertAdjacentHTML('beforeend',
    button('staff','五线谱与导听')+button('roll','钢琴卷帘')+button('render','用 ACE 生成歌曲'));
  $('#ace-cover-button').onclick=()=>create('cover');
  $('#history-kind').insertAdjacentHTML('beforeend',Object.entries(kinds).map(([k,name])=>`<option value="${k}">${name}</option>`).join(''));
  function sync(p) {
    const ace=enabled(p);
    if(p!=='cover'){
      const form=$('#'+p+'-form');
      for(const el of form.querySelectorAll(':scope > label,:scope > details,:scope > p')){
        if(el.querySelector('[name=style],[name=lyrics],[name=instrumental]') || el.textContent.includes('勾选“纯器乐”')) continue;
        el.classList.toggle('ace-hidden',ace);
        for(const input of el.querySelectorAll('input,select')) {
          if(ace && !('aceDisabled' in input.dataset)) {input.dataset.aceDisabled=String(input.disabled);input.disabled=true;}
          if(!ace && 'aceDisabled' in input.dataset){input.disabled=input.dataset.aceDisabled==='true';delete input.dataset.aceDisabled;}
        }
      }
      controls(p).querySelector('.ace-options').classList.toggle('hidden',!ace);
      const b=$('#'+p+'-button');
      b.dataset.idleLabel=ace?(p==='create'?'用 ACE 生成歌曲':value(p,'mode')==='plan'?'生成编曲计划':'用 ACE 写谱'):(p==='create'?'生成歌曲':'生成 ABC 计划');
      if(!b.dataset.jobId&&!b.dataset.submitting)b.textContent=b.dataset.idleLabel;
      if(p==='create')$('.ace-input-score').classList.toggle('hidden',value(p,'mode')!=='input');
      if(p==='plan'){
        const render=$('#plan-workbench [data-ace-action=render]');
        if(render){render.dataset.idleLabel=ace?'用 ACE 生成歌曲':'切换到 ACE';if(!render.dataset.jobId&&!render.dataset.submitting)render.textContent=render.dataset.idleLabel;}
        const yue=$('#render-plan');yue.dataset.idleLabel=ace?'切换到 YuE2':'用 YuE2 渲染歌曲';
        if(!yue.dataset.jobId&&!yue.dataset.submitting)yue.textContent=yue.dataset.idleLabel;
      }
    }
    const selected=field(p,'adapter').selectedOptions[0];
    const active=!!selected?.value;
    for (const k of ['runtime','loop_depth','staged','low_vram']) {
      const input=field(p,k);
      if(active) {
        if(!('savedBase' in input.dataset))input.dataset.savedBase=input.type==='checkbox'?String(input.checked):input.value;
        if(input.type==='checkbox')input.checked=true;
        else input.value=k==='runtime'?'transformers':selected.dataset.depth||input.value;
      } else if('savedBase' in input.dataset) {
        if(input.type==='checkbox')input.checked=input.dataset.savedBase==='true';else input.value=input.dataset.savedBase;
        delete input.dataset.savedBase;
      }
      input.disabled=active;
    }
    field(p,'strength').disabled=!active;
    const aux=field(p,'adapter_aux');
    aux.disabled=!active||selected.dataset.task==='dit';
    if(aux.disabled)aux.value='';
    field(p,'strength_aux').disabled=aux.disabled||!aux.value;
    const summary=controls(p).querySelector('.ace-lora-selection');
    summary.hidden=!active;
    summary.textContent=[field(p,'adapter'),aux].map(list=>{
      const option=list.selectedOptions[0];
      list.title=option?.value ? option.text+' · '+option.value : '';
      return option?.value ? option.text : '';
    }).filter(Boolean).join('  +  ');
    const tf=value(p,'runtime')==='transformers';
    for(const key of ['precision','kv_mib','gpu_share','drafter'])field(p,key).disabled=tf;
    const precision=field(p,'precision');
    if(tf){if(precision.dataset.saved===undefined)precision.dataset.saved=precision.value;precision.value='bf16';}
    else if(precision.dataset.saved!==undefined){precision.value=precision.dataset.saved;delete precision.dataset.saved;}
    const drafter=field(p,'drafter');
    if(tf){
      if(drafter.dataset.saved===undefined)drafter.dataset.saved=String(drafter.checked);
      drafter.checked=false;
    }else if(drafter.dataset.saved!==undefined){
      drafter.checked=drafter.dataset.saved==='true';
      delete drafter.dataset.saved;
    }
  }
  function draft(p) {
    const fields=Object.fromEntries([...controls(p).querySelectorAll('[data-ace]')].map(e=>[e.dataset.ace,e.type==='checkbox'?e.checked:e.value]));
    if(field(p,'precision').dataset.saved!==undefined)fields.vllm_precision=field(p,'precision').dataset.saved;
    if(field(p,'drafter').dataset.saved!==undefined)fields.vllm_drafter=field(p,'drafter').dataset.saved==='true';
    return fields;
  }
  function restore(p,data){
    if(!panels.includes(p)) return;
    if(p==='cover'){const source=$('#ace-score-source');source.replaceChildren();delete source.dataset.job;}
    controls(p).querySelector('.ace-issue').textContent='';
    delete field(p,'precision').dataset.saved;
    delete field(p,'drafter').dataset.saved;
    if(data?.runtime==='transformers'){
      field(p,'precision').dataset.saved=data.vllm_precision||'auto';
      field(p,'drafter').dataset.saved=String(Boolean(data.vllm_drafter??data.drafter));
    }
    for(const [key,v] of Object.entries(data||{})){
      if(!/^[a-z_]+$/.test(key))continue;
      const el=field(p,key); if(!el)continue;
      clearFieldMessage(el);
      if(el.type==='checkbox')el.checked=!!v;else el.value=v;
    }
    if(p==='cover'&&field(p,'transcription')?.selectedOptions[0]?.disabled)field(p,'transcription').value='studio';
    sync(p);
  }
  function request(p,render){
    const invalid=(key,message)=>{
      const el=field(p,key),details=el.closest('details');
      if(details)details.open=true;
      el.focus();
      throw new Error(message);
    };
    const form=$('#'+p+'-form');
    const opts=draft(p);
    if(info&&!info.settings.enabled)throw new Error('ACE 已停用，请先在“模型与设置”中启用。');
    if(info&&!info.ready)throw new Error('请在“模型与设置”中检查 ACE 环境与模型目录。');
    for(const el of controls(p).querySelectorAll('input[type=number]')) {
      if(el.disabled||el.checkValidity())continue;
      const more=el.closest('details');if(more)more.open=true;
      el.focus();el.reportValidity();
      throw new Error('请检查“'+el.parentElement.textContent.trim()+'”的取值。');
    }
    if(+opts.duration>0&&+opts.duration<.08)invalid('duration','时长请填 0 自动选择，或输入不少于 0.08 秒的时长。');
    if(+opts.bpm>0&&+opts.bpm<.08)invalid('bpm','BPM 请填 0 自动选择，或输入 0.08 到 300 的数值。');
    if((p!=='plan'||render)&&opts.sampler==='ab3'&&+opts.steps===1)invalid('steps','AB3 需要至少 2 个采样步。填 0 使用默认值，或选择 Euler。');
    const style=p==='cover'?$('#cover-style').value:form.elements.style.value;
    const lyrics=p==='cover'?$('#cover-lyrics').value:form.elements.lyrics.value;
    const instrumental=p==='cover'?!lyrics.trim():!!form.elements.instrumental?.checked;
    if(!style.trim())throw new Error('请填写曲风描述。');
    if(style.trim().length+(instrumental?0:lyrics.trim().length)>4096 && [...style.trim()+(instrumental?'':lyrics.trim())].length>4096)
      throw new Error('曲风和歌词合计最多 4096 个字符，请缩短后再生成。');
    const runtime={runtime:opts.runtime,precision:opts.precision,loop_depth:+opts.loop_depth,audio_gib:+opts.audio_gib};
    if(opts.runtime==='vllm')Object.assign(runtime,{kv_mib:+opts.kv_mib,gpu_share:+opts.gpu_share,drafter:opts.drafter});
    for(const k of ['staged','low_vram'])if(opts[k])runtime[k]=true;
    const raw={style,lyrics:instrumental?'':lyrics,instrumental,runtime,seed:+opts.seed,batch:+opts.batch,streaming:true,
      duration:+opts.duration,concurrency:+opts.concurrency,sampler:opts.sampler};
    if(opts.adapter&&opts.adapter_aux)Object.assign(raw,{adapter_aux:opts.adapter_aux,strength_aux:+opts.strength_aux});
    if(opts.adapter)Object.assign(raw,{adapter:opts.adapter,strength:+opts.strength});
    for(const k of ['bpm','steps'])if(+opts[k])raw[k]=+opts[k];
    for(const k of ['keyscale','timesignature'])if(opts[k]?.trim())raw[k]=opts[k].trim();
    if(p==='cover') raw.score=$('#cover-abc').value;
    if(p==='create'){
      raw.write_score=opts.mode==='score';
      if(opts.mode==='input'){
        if(!opts.score.trim()) throw new Error('请填写外部 ABC');
        raw.score=opts.score;
      }
    }
    return raw;
  }
  async function create(p,render=false){
    const project=scope(),target=$('#'+p+'-result'), revision=window.assistantDraftRevision?.(p);
    const b=render?$('#plan-workbench [data-ace-action=render]'):$('#'+(p==='cover'?'ace-cover':p)+'-button');
    if(b.disabled||b.dataset.submitting||b.dataset.jobId)return;
    const issue=controls(p).querySelector('.ace-issue');
    issue.textContent='';
    try{
      if(render&&!enabled('plan')){
        field('plan','engine').value='ace';sync('plan');window.assistantDraftChanged?.('plan');
        controls('plan').scrollIntoView({block:'start'});return;
      }
      const req=request(p,render);
      if(render){req.score=$('#plan-abc').value;if(!req.score.trim())throw new Error('请先填写 ABC 乐谱');}
      const kind=render?'ace_generate':p==='cover'?'ace_cover':p==='plan'?'ace_'+value(p,'mode'):'ace_generate';
      const j=await submit(kind,req,target,b,project);
      if(scope()!==project)return;
      if(kind==='ace_score' && j.result?.abc && revision===window.assistantDraftRevision?.('plan'))
        window.importPlanAbc(j.result.abc,'ACE · 可编辑乐谱');
    }catch(e){if(!e.jobId&&scope()===project){
      issue.textContent=e.message;
      if(!controls(p).contains(document.activeElement))issue.scrollIntoView({block:'center'});
    }}
  }
  const cleanScore=text=>String(text??'').replace(/\r\n?/g,'\n').trim();
  async function notation(view,page=1){
    if(notationPending)return;
    if(info&&(!info.settings.enabled||!info.runtime.notation))throw new Error('请在模型与设置中启用 ACE 并检查记谱组件。');
    const score=cleanScore($('#plan-abc').value);
    if(!score)throw new Error('请先输入或生成一份 ABC 乐谱');
    const control=$('#plan-workbench [data-ace-action='+view+']');
    if(!control||control.disabled)return;
    notationPending=true;previewButtons();
    try{
      await submit('ace_preview',{view,page,score},$('#plan-result'),control);
    }finally{notationPending=false;previewButtons();}
  }
  function transcribed(job){
    const holder=$('#ace-score-source'); holder.replaceChildren();
    if(!job.result?.notation_abc)return;
    holder.innerHTML=button('aligned','使用音频对齐版')+button('notation','使用节拍整理版');
    holder.dataset.job=job.id;
  }

  function updateLive(target,job){
    for(const node of target.querySelectorAll('[data-live-frame]')){
      const s=job.ace_sessions?.find(x=>x.session===node.dataset.liveFrame);
      if(s)node.textContent=s.frames?'已生成 '+(s.frames/48000).toFixed(2)+' 秒':'';
    }
  }

  function cards(job,history=false){
    if(window.aceTraining?.kinds.includes(job.kind))return window.aceTraining.cards(job);
    const result=job.result||{}, id=job.id;
    const candidates=Array.isArray(result.candidates)?result.candidates:[];
    const warningText=value=>Array.isArray(value)?value.join(' · '):String(value||'');
    const file=(path,label)=>{const rel=relativeAudio(job,path);return rel?`<a class="ghost compact" href="${esc(audioUrl(id,rel))}" download>${label}</a>`:'';};
    const url=path=>{
      const rel=relativeAudio(job,path);
      return rel?esc(audioUrl(id,rel)):'';
    };
    const b=(op,title,i=0)=>button(op,title,`data-job="${id}" data-index="${i}"`);
    const box=body=>`<article class="result-card ace-output">${body}</article>`;
    let html='';
    if(!TERMINAL.has(job.status)){
      const exporting=job.stage==='ace_export';
      const live=(job.ace_sessions||[]).map((s,i)=>`<div class="ace-line"><span>版本 ${i+1} · ${esc(stageLabel(s.status))} · 种子 ${s.seed??'—'} <small data-live-frame="${esc(s.session)}">${s.frames?'已生成 '+(s.frames/48000).toFixed(2)+' 秒':''}</small></span>
        ${s.frames?b('listen','听最新片段',i):''}
        ${!exporting&&job.status==='running'&&['running','queued'].includes(s.status)?b('pause-one','暂停此版',i)+b('stop-one','停止此版',i):''}</div>`).join('');
      return box(`<div class="ace-top"><b>${esc(stageLabel(['cancelling','pausing'].includes(job.status)?job.status:job.stage))} · ${esc(job.ace_precision||'ACE')}</b>
        ${!exporting&&['running','queued'].includes(job.status)&&!['ace_transcribe','ace_preview'].includes(job.kind)?b('pause','暂停任务'):''}
        ${!exporting&&job.status!=='cancelling'?b('cancel','停止任务'):''}</div>${live}<p class="meta">${job.stage==='ace_loading'||job.stage==='ace_generate'?'首次加载和编译可能需要几分钟，请保留服务窗口。':''}${exporting?'正在写入作品和参数文件。':['ace_preview','ace_transcribe','ace_plan','ace_score'].includes(job.kind)?'结果将在这里显示。':'生成出声后可试听最新片段。'}</p>`);
    }
    if(job.resume_notice)html+=box('<p>'+esc(publicErrorSummary(job.resume_notice))+'</p>');
    if(job.resumed_by)html+=box('已转入续作任务 · '+esc(job.resumed_by));
    if(job.status==='failed'||job.status==='cancelled'&&!job.resumed_by)html+=box(`<strong>${esc(stageLabel(job.status))}</strong><p>${esc(publicErrorSummary(job.error||''))}</p>${b('log','查看任务日志')}<pre class="job-log hidden"></pre>`);
    if(job.status==='paused'&&!job.resumed_by)html+=box(`<div class="ace-top"><strong>${job.resumable?'已安全暂停':'存档不可恢复'}</strong>${job.resumable?b('resume','继续生成'):''}</div>`);
    if(result.partial&&job.status==='complete')html+=box(candidates.length?'部分完成 · '+candidates.filter(x=>x?.status==='complete').length+' / '+candidates.length+' 个版本已完成，其余版本的状态见下方。':'部分完成 · 缺少版本记录，请查看任务文件。');
    if(job.asset_error)html+=box(esc(job.asset_error)+b('promote','重试入库'));
    if(result.sheet)return html+box(`<div class="ace-top"><b>乐谱导听 · 第 ${result.page} / ${result.pages} 页</b>
        ${result.page>1?b('previous','上一页'):''}${result.page<result.pages?b('next','下一页'):''}</div>
        ${url(result.sheet)?`<img class="ace-sheet" alt="乐谱预览" src="${url(result.sheet)}">`:'<p class="meta">乐谱图片路径不可用，请重新预览。</p>'}
        ${url(result.guide)?`<audio controls aria-label="乐谱导听" preload="${history?'none':'metadata'}" src="${url(result.guide)}"></audio>`:'<p class="meta">导听路径不可用，请重新预览。</p>'}
        <div class="toolbar">${file(result.guide,'导听 WAV')+file(result.abc_path,'ABC')+file(result.midi,'MIDI')+file(result.musicxml,'MusicXML')+b('edit','载入乐谱')}</div>
        <p class="meta">${esc(warningText(result.warnings))}</p>`);
    if(result.abc&&!candidates.length&&!result.sheet)html+=box(`<b>已完成转谱</b><div class="toolbar">${file(result.abc_path,'ABC')+b('edit','编辑乐谱')+b('cover','按谱改编')}</div>`);
    for(const [i,x] of candidates.entries()){
      if(!x||typeof x!=='object'){html+=box('版本 '+(i+1)+' · 记录不完整，请查看任务文件。');continue;}
      const duration=Number(x.audio_seconds);
      const audio=relativeAudio(job,x.audio)?x.audio:null;
      const playable=audio||(relativeAudio(job,x.excerpt)?x.excerpt:null);
      const version='版本 '+(i+1), msg=x.error||warningText(x.warnings);
      html+=box(`<div class="ace-take">
        ${url(x.artwork)?`<img alt="" src="${url(x.artwork)}">`:''}
        <div><strong>${version} · ${esc(stageLabel(x.status))} ${x.excerpt?' · 未完成片段':''}</strong>
        <p class="meta">${x.config?.precision?esc(String(x.config.precision).toUpperCase())+' · ':''}种子 ${esc(x.seed??'—')}${Number.isFinite(duration)&&duration>0?' · '+duration.toFixed(2)+' 秒':''}</p>
        ${x.source?`<small>重做自 ${esc(String(x.source).slice(0,8))} ${x.fork?.seconds!=null?'· 实际切点 '+Number(x.fork.seconds).toFixed(2)+' 秒':''}</small>`:''}</div></div>
        ${playable?`<audio controls preload="${history?'none':'metadata'}" loading="lazy" aria-label="ACE ${version}试听" src="${studioPreviewUrl(url(playable))}"></audio>`:(x.audio||x.excerpt)?'<p class="meta">音频路径不可用，请查看原任务文件。</p>':''}
        <div class="toolbar">${file(playable,x.audio?'FLAC':'片段 FLAC')+file(x.wav,'WAV')+file(x.mp3,'MP3')+file(x.abc_path,'ABC')+file(x.midi,'MIDI')+file(x.musicxml,'MusicXML')+file(x.metadata_file,'参数与计划 JSON')+file(x.artwork,'封面')}</div>
        <div class="toolbar">
        ${audio?b('voice','发送到音色转换',i)+b('extract','提取三轨 MIDI',i):''}
        ${x.midi_asset_id?b('midi','编辑谱面 MIDI',i):''}
        ${x.score?b('edit','编辑乐谱',i)+b('cover','按谱改编',i):''}
        ${x.seed!=null?b('reuse','填回 ACE 参数',i)+b('compare','同词转到 YuE2',i):''}
        ${x.retake&&!job.resumed_by&&!job.archive_removed&&(playable||x.bar_retake)?b('retake',playable?'从切点重做':'按小节重做',i):''}</div>
        ${x.plan?`<details><summary>查看编曲计划</summary><pre>${esc(typeof x.plan==='string'?x.plan:JSON.stringify(x.plan,null,2))}</pre></details>`:''}
        ${x.score?`<details><summary>查看 ABC</summary><pre>${esc(x.score)}</pre></details>`:''}
        ${msg?`<p class="meta">${esc(msg)}</p>`:''}`);
    }
    if(['complete','failed','cancelled'].includes(job.status) && job.ace_sessions?.length && !job.resumed_by && !job.archive_removed) html+=b('archive','管理续作存档');
    return html+(job.status==='complete'?`<div class="toolbar">${b('export','导出全部文件')}</div>`:'');
  }

  const modal=(opener,title,body)=>{
    const dialog=document.createElement('dialog'); dialog.className='ace-dialog';
    dialog.innerHTML=`<header class="ace-top"><b>${esc(title)}</b><form method="dialog"><button class="ghost compact">关闭</button></form></header>${body}`;
    dialog.querySelector('header b').id='ace-title-'+Date.now();
    dialog.setAttribute('aria-labelledby',dialog.querySelector('header b').id);
    document.body.append(dialog);
    dialog.onclose=()=>{
      dialog.remove();
      if(document.activeElement===document.body&&opener.isConnected)opener.focus({preventScroll:true});
    };
    dialog.showModal();
    return dialog;
  };
  function retake(job,x,opener){
    const p=scope();
    if((job.project_id||'')!==p)throw new Error('请切换到该版本所属项目再重做');
    const relative=relativeAudio(job,x.audio)||relativeAudio(job,x.excerpt);
    if(!relative&&!x.bar_retake)throw new Error('找不到可重做的音频或原谱。');
    const d=modal(opener,relative?'从切点重做后段':'按小节重做',`<p>原版将保留，后半段作为新版本生成。${relative?'时间切点向前对齐至 0.08 秒。':'请保留到完整小节线或 K: 调号行末尾。'}</p>
      <audio controls aria-label="重做切点试听" ${relative?'src="'+esc(studioPreviewUrl(audioUrl(job.id,relative)))+'"':'hidden'}></audio>
      <div class="ace-grid"><label>切点（秒）<input data-cut type="number" min="0" max="${x.audio_seconds}" step="any" value="${Math.min(2,x.audio_seconds/2)}"></label>
      <label>新种子<input data-seed type="number" min="-1" max="4294967295" step="1" value="-1"></label></div>
      <div class="toolbar"><button class="ghost" data-current>取播放位置</button><button class="ghost" data-play>试听切点前后</button><output></output></div>
      ${x.bar_retake?`<details><summary>按小节重做</summary><label class="check"><input type="checkbox" data-bar>改用原谱前缀，保留到目标小节线</label><textarea rows="7">${esc(x.score)}</textarea></details>`:''}
      <p role="status"></p><button type="button" class="primary" data-start>生成新版本</button>`);
    const audio=d.querySelector('audio'), cut=d.querySelector('[data-cut]');
    d.addEventListener('close',()=>audio.pause());
    if(!relative){
      cut.parentElement.hidden=true;
      d.querySelector('[data-play]').parentElement.hidden=true;
      d.querySelector('details').open=true;
      const bar=d.querySelector('[data-bar]');bar.checked=true;bar.disabled=true;
    }
    const byBar=d.querySelector('[data-bar]');
    function toggleCut(){
      const bar=!!byBar?.checked;
      cut.disabled=bar;
      d.querySelector('[data-current]').disabled=bar;
      d.querySelector('[data-play]').disabled=bar;
      if(byBar)d.querySelector('textarea').disabled=!bar;
      d.querySelector('output').hidden=bar;
      d.querySelector('[role=status]').textContent='';
      if(bar)audio.pause();
    }
    if(byBar){byBar.onchange=toggleCut;toggleCut();}
    const at=()=>Math.floor((Number(cut.value)+1e-9)/.08)*.08;
    cut.required=true;d.querySelector('[data-seed]').required=true;
    cut.oninput=()=>d.querySelector('output').textContent=cut.checkValidity()?'实际切点 '+at().toFixed(2)+' 秒':'切点超出可用范围';cut.oninput();
    d.querySelector('[data-current]').onclick=()=>{cut.value=audio.currentTime.toFixed(3);cut.oninput();};
    d.querySelector('[data-play]').onclick=async()=>{
      if(!cut.reportValidity())return;
      audio.currentTime=Math.max(0,at()-2);
      try{await audio.play();}catch(e){d.querySelector('[role=status]').textContent='无法试听，请检查音频文件。';}
    };
    d.querySelector('[data-start]').onclick=async e=>{
      const btn=e.currentTarget,req={parent_job:job.id,session:x.session,seed:Number(d.querySelector('[data-seed]').value),project_id:p};
      if(p!==scope()){d.querySelector('[role=status]').textContent='当前项目已切换，请关闭后重新选择作品。';return;}
      if(!cut.reportValidity()||!d.querySelector('[data-seed]').reportValidity())return;
      if(byBar?.checked){
        req.abc_prefix=cleanScore(d.querySelector('textarea').value);
        const score=cleanScore(x.score),prefix=req.abc_prefix;
        const keyLine=/(^|\n)K:[^\n]*$/.test(prefix)&&score.startsWith(prefix+'\n');
        if(!prefix||!score.startsWith(prefix)||(!keyLine&&!['|','|]','|:','::',':]'].some(end=>prefix.endsWith(end)))){
          d.querySelector('[role=status]').textContent='请从原谱开头保留到完整小节线，或保留到 K: 调号行末尾。';
          d.querySelector('textarea').focus();return;
        }
      }else req.seconds=Number(cut.value);
      btn.disabled=true;
      try{await post('/api/jobs',{kind:'ace_retake',request:req,source:'webui',result_panel:'create',client_request_id:crypto.randomUUID()});
        audio.pause();d.close();if(scope()===p)$('.tab[data-tab="create"]').click();await refreshWorkspace();}
      catch(e){btn.disabled=false;d.querySelector('[role=status]').textContent=e.message;}
    };
  }

  async function confirmTextChange(p,style,lyrics){
    const f=$('#'+p+'-form'), project=scope(), before=window.assistantDraftRevision?.(p);
    const modified=(el,next)=>next!==undefined && el.value.trim() && el.value!==el.defaultValue && el.value!==next;
    const fields=[];
    if(modified(f.elements.style,style))fields.push('曲风');
    if(modified(f.elements.lyrics,lyrics))fields.push('歌词');
    if(fields.length&&!await uiConfirm('当前'+fields.join('和')+'已有编辑，是否替换？','替换创作草稿','替换'))return false;
    return scope()===project && before===window.assistantDraftRevision?.(p);
  }
  let examples;
  async function library(p,opener){
    const project=scope();
    examples ||= await api('/api/ace/examples');
    if(scope()!==project)return;
    const d=modal(opener,'曲风与歌词示例',`<div class="ace-grid"><label>搜索语言、曲风或关键词<input type="search"></label><label class="check"><input type="checkbox">仅收藏</label></div>
      <select size="7" aria-label="示例列表"></select><pre></pre><div class="toolbar"><button class="ghost" data-star></button>
      <button class="ghost" data-style>只填曲风</button><button class="primary" data-use>填入曲风和歌词</button></div>`);
    const sel=d.querySelector('select'),star=d.querySelector('[data-star]'),filter=d.querySelector('input[type=search]'),only=d.querySelector('input[type=checkbox]');
    let list=[];
    try{const raw=JSON.parse(savedValue('ace-favourites')||'[]');if(Array.isArray(raw))list=raw.map(String);}catch{}
    const fav=new Set(list);
    const current=()=>examples.find(x=>String(x.id)===sel.value);
    sel.onchange=()=>{const x=current();d.querySelector('pre').textContent=x?x.caption+'\n\n'+x.lyrics:'没有匹配的示例';
      for(const btn of d.querySelectorAll('[data-star],[data-style],[data-use]'))btn.disabled=!x;
      star.textContent=fav.has(sel.value)?'取消收藏':'收藏';};
    function fill(){
      const list=examples.filter(x=>(!only.checked||fav.has(x.id))&&[x.language,x.family,x.style,x.caption,x.lyrics].join(' ').toLowerCase().includes(filter.value.toLowerCase()));
      sel.replaceChildren(...list.map(x=>new Option([x.id,x.language,x.family,x.style].join(' · '),x.id)));sel.selectedIndex=0;sel.onchange();
    }
    filter.oninput=only.onchange=fill;fill();
    star.onclick=()=>{if(!current())return;fav.has(sel.value)?fav.delete(sel.value):fav.add(sel.value);savedValue('ace-favourites',JSON.stringify([...fav]));if(only.checked)fill();else sel.onchange();};
    async function apply(lyrics){
      const x=current(),f=$('#'+p+'-form');if(!x||scope()!==project)return;
      if(!await confirmTextChange(p,x.caption,lyrics?(x.lyrics||''):undefined)||!d.open||scope()!==project)return;
      clearFieldMessage(f.elements.style);
      f.elements.style.value=x.caption;if(lyrics){clearFieldMessage(f.elements.lyrics);f.elements.lyrics.value=x.lyrics||'';f.elements.instrumental.checked=!x.lyrics;updateInstrumental(p);}
      window.assistantDraftChanged?.(p);d.close();
    }
    d.querySelector('[data-use]').onclick=()=>apply(true);d.querySelector('[data-style]').onclick=()=>apply(false);
  }
  const pendingActions=new Set();
  const exclusiveActions=new Set(['archive','pause','promote','pause-one','stop-one','retake','listen','previous','next','examples','edit','cover','aligned','notation','compare','reuse','voice','extract','midi']);
  document.addEventListener('click',async event=>{
    const btn=event.target.closest('[data-ace-action]');if(!btn)return;
    const op=btn.dataset.aceAction, p=btn.closest('.panel')?.id;
    const initialScope=scope();
    const group=['previous','next'].includes(op)?'page':['pause-one','stop-one'].includes(op)?'session':op;
    const key=exclusiveActions.has(op)?[initialScope,group,btn.dataset.job||btn.parentElement.dataset.job||p,btn.dataset.index].join('/'):'';
    if(key){
      if(pendingActions.has(key))return;
      pendingActions.add(key);btn.disabled=true;
    }
    try{
      if(['settings','defaults','verify'].includes(op)){
        if(op==='verify'&&postSettings.dataset.dirty){$('#ace-diagnostics').textContent='设置尚未保存。请先点击“保存并检查”，再完整校验。';return;}
        ++settingsRevision;
        for(const el of postSettings.querySelectorAll('input,button'))el.disabled=true;
        $('#ace-diagnostics').textContent=op==='verify'?'正在逐文件校验权重…':'检查中…';
        try{
          refreshInfo(await post(op==='verify'?'/api/ace/verify':'/api/ace/settings',
            op==='verify'?{}:{enabled:$('#ace-enabled').checked,model_directory:op==='defaults'?'':$('#ace-models').value,runtime_directory:op==='defaults'?'':$('#ace-runtime').value}));
        }catch(err){$('#ace-diagnostics').textContent='操作未完成 · '+err.message;}
        finally{for(const el of postSettings.querySelectorAll('input,button'))el.disabled=false;}return;
      }
      if(op==='examples')return await library(p,btn);
      if(op==='render')return await create('plan',true);
      if(op==='staff'||op==='roll')return await notation(op);
      if(op==='manual'){$('#cover-review').classList.remove('hidden');$('#cover-abc').focus();return;}
      const project=scope(),id=btn.dataset.job||btn.parentElement.dataset.job;
      if(op==='log')return await toggleJobLog(id,btn);
      if(op==='export')return await exportJob(id,btn);
      if(op==='resume')return await resumeJob(id,btn);
      if(op==='cancel')return await cancelJob(id,btn);
      if(op==='archive'){
        const plan=await post('/api/ace/archive',{job:id});
        if(await uiConfirm('清理 '+plan.sessions+' 份 ACE 存档（'+(plan.bytes/1048576).toFixed(1)+' MiB）？将失去重做和续作能力，保留任务成品、项目资产和导出文件。')){
          await post('/api/ace/archive',{job:id,confirmed:true});panelStates.clear();await refreshWorkspace();await loadHistory();
        }
        return;
      }
      if(op==='pause'||op==='promote'){
        await post(op==='pause'?'/api/jobs/'+id+'/pause':'/api/ace/promote',{job:id});await refreshWorkspace();await loadHistory();return;
      }
      const job=await api('/api/jobs/'+id),r=job.result||{},i=Number(btn.dataset.index||0),x=r.candidates?.[i]||{},s=job.ace_sessions?.[i];
      if(scope()!==project)return;
      if(op==='pause-one'||op==='stop-one'){await post('/api/ace/control',{job:id,session:s.session,action:op.split('-')[0]});return await refreshWorkspace();}
      if(op==='listen'){
        const d=modal(btn,'生成中试听',`<p>第 ${i+1} 版 · 已生成 ${(s.frames/48000).toFixed(1)} 秒</p><audio controls autoplay aria-label="最新音频片段" src="/api/ace/preview?job=${id}&session=${s.session}&t=${Date.now()}"></audio>`);
        d.addEventListener('close',()=>d.querySelector('audio').pause());return;
      }
      if(op==='retake')return retake(job,x,btn);
      if(op==='voice'){
        const name='ACE-'+id+'-'+i+'.flac',relative=relativeAudio(job,x.audio);
        setLocalInputSource('#cover-file',{$job_file:{job_id:id,relative},name},name,audioUrl(id,relative));window.setCoverMode('direct');$('.tab[data-tab="cover"]').click();return;
      }
      if(op==='extract')return await window.midiOpenJobAudio(id,relativeAudio(job,x.audio));
      if(op==='midi')return await window.midiOpenAsset(x.midi_asset_id);
      if(op==='previous'||op==='next'){
        if(cleanScore(r.abc)!==cleanScore($('#plan-abc').value))throw new Error('当前乐谱与预览不一致，请先载入乐谱或重新预览。');
        if(p==='history')$('.tab[data-tab="plan"]').click();
        return await notation(r.view,r.page+(op==='next'?1:-1));
      }
      if(op==='aligned'||op==='notation'){
        if((job.project_id||'')!==project)throw new Error('转谱与当前项目不一致，请重新选择。');
        const old=$('#cover-abc').value;
        const response=await fetch(audioUrl(id,relativeAudio(job,op==='aligned'?r.abc_path:r.notation_abc)));
        if(!response.ok)throw new Error('读取谱面失败');
        const abc=await response.text();if(scope()!==project||$('#cover-abc').value!==old)return;
        if(old!==r.abc&&old!==abc&&!await uiConfirm('使用所选转谱版本覆盖当前编辑内容？'))return;
        if(scope()!==project||$('#cover-abc').value!==old)return;
        $('#cover-abc').value=abc;window.assistantDraftChanged?.('cover');return;
      }
      if(op==='edit'||op==='cover'){
        const text=x.score||r.abc;
        const old=$(op==='edit'?'#plan-abc':'#cover-abc').value;
        if(!cleanScore(text))throw new Error('此版本没有可载入的乐谱，请重新选择。');
        if(cleanScore(old)&&cleanScore(old)!==cleanScore(text)&&!await uiConfirm('替换当前编辑区的乐谱？原任务和已保存版本会保留。'))return;
        if(scope()!==project||$(op==='edit'?'#plan-abc':'#cover-abc').value!==old)return;
        if(op==='edit'){window.importPlanAbc(text,'ACE · 可编辑乐谱');$('.tab[data-tab="plan"]').click();}
        else{window.setCoverMode('generate');transcribed(job);$('#cover-abc').value=text;$('#cover-review').classList.remove('hidden');$('.tab[data-tab="cover"]').click();window.assistantDraftChanged?.('cover');}
        return;
      }
      if(op==='compare'||op==='reuse'){
        let options=x.parameters||{};
        if(op==='reuse'&&!x.parameters&&x.metadata_file){
          const rel=relativeAudio(job,x.metadata_file);
          if(rel)try{
            const data=await api(audioUrl(id,rel));options=data.options||{};
          }catch{ /* Older exports can be missing; the card retains the seed and text. */ }
        }
        if(scope()!==project)return;
        if(!await confirmTextChange('create',r.style||'',r.lyrics||'')||scope()!==project)return;
        const f=$('#create-form');clearFieldMessage(f.elements.style);clearFieldMessage(f.elements.lyrics);f.elements.style.value=r.style||'';f.elements.lyrics.value=r.lyrics||'';
        f.elements.instrumental.checked=!r.lyrics;updateInstrumental('create');
        field('create','engine').value=op==='compare'?'yue':'ace';
        if(op==='reuse'){
          const cfg=x.config||{};
          // A single replay must not inherit a previous batch, drafter, or sampler.
          restore('create',{engine:'ace',seed:x.seed,batch:1,concurrency:1,
            duration:Object.hasOwn(options,'duration')?options.duration??0:x.audio_seconds||0,mode:cfg.lora?.task==='abc'?'score':x.score?'input':'direct',score:x.score||'',adapter:cfg.lora?.id||'',strength:cfg.lora?.strength??1,adapter_aux:cfg.lora_aux?.id||'',strength_aux:cfg.lora_aux?.strength??1,
            runtime:cfg.runtime||'vllm',precision:cfg.precision||'auto',loop_depth:cfg.loop_depth||2,
            drafter:!!cfg.drafter,staged:!!cfg.staged,low_vram:!!cfg.low_vram,
            kv_mib:cfg.kv_mib||0,gpu_share:cfg.gpu_share||0,audio_gib:cfg.audio_gib||0,
            sampler:options.sampler||'ab3',steps:options.steps||0,bpm:options.bpm||0,
            timesignature:options.timesignature||'',keyscale:options.keyscale||''});
        }
        sync('create');window.assistantDraftChanged?.('create');$('.tab[data-tab="create"]').click();f.elements.style.focus();
      }
    }catch(e){if(!e.jobId&&scope()===initialScope)alert(e.message);}
    finally{if(key){pendingActions.delete(key);btn.disabled=false;}}
  });
  window.aceStudio={kinds,enabled,draft,restore,create,cards,transcribed,updateLive,refreshStatus};
  panels.forEach(sync);
  refreshStatus();
})();
