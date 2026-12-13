/* Project-scoped piano roll, WebAudio preview and immutable MuLaCover recipes. */
(() => {
  'use strict';
  const root = $('#midi-editor-root'), prefix = '/api/workbench/midi';
  const labels = {melody:'旋律',chord:'和弦',drums:'鼓组',other:'仅保留 / 其他'};
  const names = ['C','C♯','D','D♯','E','F','F♯','G','G♯','A','A♯','B'];
  const drumNames = {35:'底鼓',36:'底鼓',38:'军鼓',40:'军鼓',42:'闭镲',44:'踏镲',46:'开镲',49:'吊镲',51:'叮叮镲'};
  root.innerHTML = `<div class="midi-heading"><div><p class="eyebrow">MIDI WORKSPACE</p><h2>MIDI 编辑器</h2><p>编辑、免费试听，再用旋律与和弦生成完整歌曲。</p></div><div class="midi-actions"><button id="midi-new" class="ghost" type="button">新建 MIDI</button><button id="midi-import" class="ghost" type="button">导入 MIDI</button><button id="midi-audio" class="primary" type="button">上传音乐 · 提取 MIDI</button><button id="midi-choose-asset" class="ghost" type="button">从资产库选择</button></div></div>
  <input id="midi-upload" class="hidden" type="file" accept=".mid,.midi"><input id="midi-audio-upload" class="hidden" type="file" accept="audio/*,.wav,.flac,.mp3,.m4a">
  <div class="midi-import-card hidden" id="midi-audio-card"><b>提取音乐的旋律、和弦与鼓组</b><p class="midi-source-preview" id="midi-source-name"></p><audio id="midi-source-player" aria-label="原始音乐试听" controls preload="metadata"></audio><div class="midi-import-options"><label>起点（秒）<input id="midi-clip-start" type="number" min="0" step="0.1" value="0"></label><label>终点（空白 = 整首）<input id="midi-clip-end" type="number" min="0" step="0.1"></label><label>BPM（可选）<input id="midi-extract-bpm" type="number" min="20" max="400" placeholder="自动估计"></label></div><p class="meta">本地提取，无需歌词或 API。每次范围最多 15 分钟；下载的是识别乐谱，不是音频分轨。识别出的和弦以中心八度呈现，可编辑。</p><div class="toolbar"><button id="midi-extract" class="primary" type="button">提取三类 MIDI</button><button id="midi-cancel-extract" class="ghost hidden" type="button">取消提取</button></div><div id="midi-extract-progress" class="midi-status" role="status"></div><div id="midi-extract-tracks" class="midi-track-results"></div></div>
  <div class="toolbar"><input id="midi-title" class="midi-document-title" aria-label="MIDI 名称" maxlength="200"><select id="midi-documents" class="midi-documents" aria-label="打开已保存的 MIDI"></select><button id="midi-save" class="ghost" type="button">保存</button><button id="midi-reload" class="ghost" type="button">重新载入</button><button id="midi-to-abc" class="ghost" type="button">旋律转 ABC</button><button id="midi-save-copy" class="ghost" type="button">另存副本</button><span id="midi-save-state" class="midi-status" role="status">正在载入…</span></div>
  <div class="midi-mobile-switch"><button class="ghost" data-midi-view="edit" type="button">编辑与试听</button><button class="ghost" data-midi-view="generate" type="button">生成歌曲</button></div>
  <div class="midi-layout" data-view="edit"><aside id="midi-tracks" class="midi-tracks"></aside><section class="midi-editor-card"><div class="midi-transport"><button id="midi-play" class="primary" type="button">▶ 试听</button><button id="midi-stop" class="ghost" type="button">停止</button><label>BPM<input id="midi-bpm" type="number" step="any" min="20" max="400" value="120"></label><label><input id="midi-loop" type="checkbox">循环</label><label><input id="midi-metronome" type="checkbox">节拍器</label><label>起始拍<input id="midi-loop-start" type="number" required step="any" min="0" value="0"></label><label>结束拍<input id="midi-loop-end" type="number" required step="any" min="0.25" value="16"></label></div>
  <div class="midi-tools"><button id="midi-draw-mode" class="ghost active" type="button">画音符</button><button id="midi-select-mode" class="ghost" type="button">选择</button><button id="midi-undo" class="ghost" type="button">撤销</button><button id="midi-redo" class="ghost" type="button">重做</button><button id="midi-copy" class="ghost" type="button">复制</button><button id="midi-paste" class="ghost" type="button">粘贴</button><button id="midi-delete" class="ghost" type="button">删除</button><label>网格<select id="midi-snap"><option value="16">1/16</option><option value="8">1/8</option><option value="4">1/4</option><option value="32">1/32</option><option value="0">不吸附</option></select></label><label>缩放<select id="midi-zoom"><option value="0.5">50%</option><option value="1" selected>100%</option><option value="2">200%</option><option value="4">400%</option></select></label><label>显示起始拍<input id="midi-view-beat" type="number" min="0" step="any" value="0"></label><label>最低音<input id="midi-pitch-low" type="number" min="0" max="92" value="48"></label></div>
  <details class="midi-timing"><summary>校正位移与节拍</summary><p class="meta">整体提前或落后用“位移”；个别抢拍、拖拍用适度量化。可撤销，原始识别保留。</p><div class="midi-tools"><label>BPM 调整方式<select id="midi-tempo-mode"><option value="preserve">保留音频时间（校正谱面）</option><option value="speed">改变播放速度</option></select></label><label>操作范围<select id="midi-timing-scope"><option value="track">当前轨道</option><option value="all">全部轨道</option><option value="selection">所选音符</option></select></label><label>位移（毫秒，正数延后）<input id="midi-shift-ms" type="number" min="-60000" max="60000" step="10" value="0"></label><button id="midi-shift" class="ghost" type="button">应用位移</button><label>量化网格<select id="midi-quantize-grid"><option value="8">1/8</option><option value="16" selected>1/16</option><option value="32">1/32</option><option value="12">八分三连音</option><option value="24">十六分三连音</option></select></label><label>量化强度（%）<input id="midi-quantize-strength" type="number" min="0" max="100" value="50"></label><button id="midi-quantize" class="ghost" type="button">校正起音</button></div><p class="meta">量化只移动所选范围内的音符起点并保持时值；不会自动改写全部音符。自由速度、摇摆与切分请先试听。</p></details>
  <div class="midi-chord-box"><b>添加和弦</b><select id="midi-chord-root" aria-label="和弦根音">${names.map((n,i)=>`<option value="${i}">${n}</option>`).join('')}</select><select id="midi-chord-quality" aria-label="和弦性质"><option value="major">大三和弦</option><option value="minor">小三和弦</option><option value="seventh">属七和弦</option><option value="maj7">大七和弦</option><option value="sus4">挂四和弦</option></select><label>起始拍<input id="midi-chord-start" type="number" min="0" step="any" required value="0"></label><label>拍数<input id="midi-chord-duration" type="number" min="0.25" step="0.25" value="4"></label><button id="midi-add-chord" class="ghost" type="button">加入和弦轨</button></div>
  <div class="midi-roll-scroll" aria-label="钢琴卷帘横向滚动区域"><canvas id="midi-roll" class="midi-roll" tabindex="0" role="application" aria-label="钢琴卷帘：点击画音符，拖动音符移动，拖动右侧改变长度"></canvas></div><p class="midi-roll-help">点空白处画音符；拖动移动，右侧拖动改长度。「选择」可框选，Shift 可多选。快捷键仅在卷帘中生效：Delete 删除、Ctrl/Cmd Z 撤销、C/V 复制粘贴、空格试听。试听音源为本地合成器。</p>
  <div class="midi-note-properties"><label>音高（0–127）<input id="midi-note-pitch" type="number" min="0" max="127"></label><label>起点（拍）<input id="midi-note-start" type="number" min="0" step="any"></label><label>长度（拍）<input id="midi-note-duration" type="number" min="0" step="any"></label><label>力度（1–127）<input id="midi-note-velocity" type="number" min="1" max="127"></label></div>
  <div class="midi-tools"><label>移调<select id="midi-transpose-scope"><option value="melody">仅旋律</option><option value="whole">旋律 + 和弦</option><option value="selection">所选音符</option></select></label><button class="ghost" type="button" data-midi-transpose="-12">降八度</button><button class="ghost" type="button" data-midi-transpose="12">升八度</button><button class="ghost" type="button" data-midi-transpose="-1">−1 半音</button><button class="ghost" type="button" data-midi-transpose="1">+1 半音</button><button id="midi-repeat" class="ghost" type="button">重复所选到下一段</button><button id="midi-trim" class="ghost" type="button">按试听范围裁剪副本</button></div>
  <div class="midi-bottom"><button id="midi-confirm-mapping" class="ghost" type="button">确认轨道用途</button><button id="midi-publish" class="ghost" type="button">保存此版到资产库</button><a id="midi-download-combined" class="ghost" download="combined.mid">下载多轨 MIDI</a><a id="midi-download-zip" class="ghost" download="midi-tracks.zip">下载三轨 ZIP</a></div><p class="midi-status" id="midi-message" role="status"></p><button id="midi-correct-bpm" class="ghost hidden" type="button">按原始识别时间校正 BPM</button></section>
  <aside class="midi-generator"><details open><summary>用 MuLaCover 生成完整歌曲</summary><form id="midi-generation-form"><label>歌词<textarea id="midi-gen-lyrics" data-midi-gen="lyrics" rows="5" placeholder="[Verse]\n填写要演唱的歌词" required></textarea></label><label>流派<input id="midi-gen-genre" data-midi-gen="genre" placeholder="例如 acoustic folk"></label><label>乐器<input data-midi-gen="instrument" placeholder="例如 guitar, piano"></label><label>情绪<input data-midi-gen="mood" placeholder="例如 warm, hopeful"></label><label>主题<input data-midi-gen="topic" placeholder="例如 home"></label><div class="midi-row"><label>时长上限（秒）<input data-midi-gen="duration_seconds" type="number" required min="5" max="300" value="30"></label><label>采样种子<input data-midi-gen="seed" type="number" required min="0" max="9007199254740991" value="831001"></label></div><details><summary>解码设置</summary><label>解码种子<input data-midi-gen="decode_seed" type="number" required min="0" max="9007199254740991" value="831002"></label></details><label class="check"><input id="midi-empty-chords" type="checkbox">使用空和弦条件（控制较弱）</label><p id="midi-generate-note" class="meta">BPM 用于试听和导出；模型生成的速度、音色与演奏不保证精确一致。生成会固定当前 MIDI，之后的编辑不改变该任务。</p><button id="midi-generate" class="primary" type="submit">生成带伴奏的完整歌曲</button></form></details></aside></div><div id="midi-gen-result" class="midi-result-section"></div>`;
  let doc=null, trackId='', scope=String(window.workbenchProjectId?.()||''), scopeRevision=0, dirty=0, saved=0, saving=null, timer=null;
  let undo=[],redo=[],selection=new Set(),clipboard=[],mode='draw',drag=null,viewBeat=0,playBeat=null,generationBusy=false;
  let audioSource=null,audioLoadRevision=0,extractJob='',extractionBusy=false,generationJob='',audioContext=null,voices=new Set(),playTimer=null,playStart=0,playStartBeat=0,pausedBeat=null;
  const clone=v=>structuredClone(v), uid=()=>crypto.randomUUID().replaceAll('-',''), post=(url,data)=>api(prefix+url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
  const actionContext=()=>({project:scope,revision:scopeRevision,document:doc?.id});
  function verifyDraft(context,revision){
    guard(context);
    if(dirty!==revision||dirty>saved||drag)throw new Error('当前 MIDI 或生成参数已更改，请确认后重新提交。');
  }
  // Keep the same command from starting twice while other controls remain editable.
  function singleAction(el,event,action){
    el[event]=async e=>{
      if(el.disabled)return;
      el.disabled=true;
      try{await action(e);}finally{el.disabled=false;}
    };
  }
  const audioLoadContext=()=>({...actionContext(),audioLoad:++audioLoadRevision});
  function guard(context){if(context.revision!==scopeRevision||context.project!==scope||context.document!==doc?.id)throw new Error('项目或编辑文档已切换，原操作的素材保留在原项目，请重新打开。');if(context.audioLoad!==undefined&&context.audioLoad!==audioLoadRevision)throw new Error('已保留后选择的音乐，较早的加载结果已忽略。');}
  async function saveContext(context){finishPointer();await save();guard(context);}
  async function postContext(context,url,data={}){
    guard(context);const result=await post(url,{...data,project_id:context.project});guard(context);
    // Save edits made while a document-changing request was in flight.
    finishPointer();
    if(dirty>saved){
      await saveContext(context);
      if(result.id===context.document){const latest=await api(`${prefix}/documents/${result.id}`);guard(context);return latest;}
    }
    return result;
  }
  async function copyContext(context,makeDocument){
    guard(context);finishPointer();clearTimeout(timer);root.inert=true;
    try{
      // A copy resolves a rejected save; do not require that same old save to succeed.
      if(saving){try{await saving;}catch{}guard(context);}
      backup();
      const document=makeDocument(),result=await post('/documents',{document,project_id:context.project});
      guard(context);return result;
    }finally{root.inert=false;}
  }
  const currentTrack=()=>doc?.tracks.find(t=>t.id===trackId)||doc?.tracks[0];
  const exampleButton=document.createElement('button');exampleButton.id='midi-example';exampleButton.className='ghost';exampleButton.type='button';exampleButton.textContent='打开练习示例';$('.midi-actions').append(exampleButton);
  let documentsPage=0,documentsLoadRevision=0;
  const documentNavigation=document.createElement('span');documentNavigation.className='midi-document-navigation';
  documentNavigation.innerHTML='<button id="midi-doc-prev" class="ghost" type="button">上一页</button><span id="midi-doc-page" class="meta" role="status"></span><button id="midi-doc-next" class="ghost" type="button">下一页</button>';
  $('#midi-documents').after(documentNavigation);
  $('#midi-doc-prev').onclick=()=>loadDocuments(documentsPage-1).catch(e=>message(e.message,true));
  $('#midi-doc-next').onclick=()=>loadDocuments(documentsPage+1).catch(e=>message(e.message,true));
  const management=document.createElement('details');management.className='midi-management';
  management.innerHTML='<summary>文档与缓存管理 · 归档 / 删除</summary><p class="meta">归档只收起文档，仍保留素材引用。彻底删除已归档文档及其编辑历史后，原素材才能在资产库回收站清理。已保存 MIDI 和歌曲保留。</p><div class="toolbar"><button id="midi-archive" class="ghost" type="button">归档当前文档</button><button id="midi-manage-current" class="ghost" type="button">管理 / 删除当前文档</button><button id="midi-open-archive" class="ghost" type="button">查看归档文档</button><button id="midi-clear-cache" class="ghost" type="button">清理识别缓存</button></div>';
  $('.midi-mobile-switch').before(management);
  exampleButton.onclick=async()=>{const context=actionContext();try{await saveContext(context);install(await postContext(context,'/examples/simple'));await loadDocuments();message('已打开练习示例。先改几个音并试听，再填写自己的歌词生成歌曲。');}catch(e){if(context.revision===scopeRevision)message(e.message,true);}};
  let generationModelsReady=false;
  const modelState=document.createElement('p');modelState.id='midi-model-state';modelState.className='meta';modelState.setAttribute('role','status');$('#midi-generation-form').prepend(modelState);
  function readiness(){
    const count=doc?.tracks.filter(t=>t.role==='melody').reduce((n,t)=>n+t.notes.length,0)||0;
    const reason=!generationModelsReady?'完整歌曲生成模型尚未就绪，请到“模型与设置”检查':!count?'先添加旋律音符，或把真实候选乐器轨道指定为旋律':!doc?.mapping_confirmed?'先确认左侧轨道用途':'';
    modelState.textContent=reason||'MuLaCover 模型已就绪；试听音源与生成歌曲音色不同。';
    $('#midi-generate').disabled=generationBusy||Boolean(reason);
  }
  async function checkModels(){try{const health=await api('/api/health');generationModelsReady=Boolean(health.ready?.capabilities?.mulacover);readiness();}catch{generationModelsReady=false;readiness();}}
  const backupKey=(s=scope)=>`yue2:midi-backup:${s||'__global__'}`;
  const backupOwner=uid();
  const documentBackupKey=(s,id)=>`${backupKey(s)}:document:${id}:session:${backupOwner}`;
  function readBackup(key){try{return JSON.parse(localStorage.getItem(key)||'null');}catch{return null;}}
  function message(text,error=false){$('#midi-message').textContent=text;$('#midi-message').classList.toggle('error',error);}
  function setSave(text,error=false){$('#midi-save-state').textContent=text;$('#midi-save-state').classList.toggle('error',error);}
  function backup(){
    if(!doc)return;
    try{
      const value={document:doc,dirty:dirty>saved,owner:backupOwner},key=documentBackupKey(scope,doc.id);
      const previous=readBackup(backupKey());
      if(value.dirty)localStorage.setItem(key,JSON.stringify(value));else if(dirty>0)localStorage.removeItem(key);
      if(!previous?.dirty||previous.owner===backupOwner)
        localStorage.setItem(backupKey(),JSON.stringify(value));
    }catch{setSave('本机备份空间不足，服务端保存仍可使用',true);}
  }
  function pendingBackups(){
    const values=new Map();
    try{
      const start=`${backupKey()}:document:`,recovery=`${backupKey()}:recovery:`;
      const add=(key)=>{const value=readBackup(key);if(value?.dirty&&value.document?.project_id===scope){
        const identity=JSON.stringify(value.document),existing=values.get(identity);
        if(!existing||key.startsWith(recovery))values.set(identity,{...value,backup_key:key});
      }};
      add(backupKey());
      for(let index=0;index<localStorage.length;index++){
        const key=localStorage.key(index);if(key.startsWith(start)||key.startsWith(recovery))add(key);
      }
      // Pending recovery is immutable even if this same server document is edited again.
      for(const value of values.values())if(!value.backup_key.startsWith(recovery)){
        value.backup_key=recovery+uid();localStorage.setItem(value.backup_key,JSON.stringify(value));
      }
    }catch{}
    return [...values.values()];
  }
  function removeMatchingBackups(project,document){
    const base=backupKey(project),identity=JSON.stringify(document);
    try{
      const keys=[];
      for(let index=0;index<localStorage.length;index++){
        const key=localStorage.key(index);
        if(key===base||key.startsWith(`${base}:document:`)||key.startsWith(`${base}:recovery:`))keys.push(key);
      }
      for(const key of keys){const value=readBackup(key);if(value?.dirty&&JSON.stringify(value.document)===identity)localStorage.removeItem(key);}
    }catch{}
  }
  function changed(){
    const previous=undo.at(-1)?.document;
    if(doc.settings.loop_end==null&&!$('#midi-loop-end').matches(':focus')&&$('#midi-loop-end').value)
      $('#midi-loop-end').value=lastBeat();
    if(doc.extraction&&previous){for(const role of ['melody','chord','drums']){
      const notes=value=>value.tracks.filter(t=>t.role===role).flatMap(t=>t.notes);
      const current=notes(doc),state=doc.extraction.tracks[role];
      if(state&&JSON.stringify(current)!==JSON.stringify(notes(previous))){state.recognition_status ||=state.status;state.status='edited';state.note_count=current.length;}
    }}
    dirty++;backup();setSave('正在等待自动保存…');clearTimeout(timer);timer=setTimeout(autoSave,650);draw();properties();renderExtractTracks();readiness();$('#midi-generate-note').textContent=generationJob?'当前 MIDI 已编辑；下面的音频基于生成时固定的旧版 MIDI。':'生成会固定当前 MIDI；编辑与试听免费，不调用 API。';
  }
  function rememberEdit(document,range=false){
    undo.push({document,range});
    if(undo.length>60)undo.shift();
    redo=[];
  }
  function beforeEdit(range=false){rememberEdit(clone(doc),range);stop();}
  function lastBeat(){
    let end=16;
    for(const track of doc.tracks)for(const note of track.notes)end=Math.max(end,(note.tick+note.duration)/doc.ppq);
    return end;
  }
  function refreshDocumentLabel(){
    if(!doc)return;
    const item=[...$('#midi-documents').options].find(o=>o.value===doc.id);
    if(item)item.textContent=doc.title+' · v'+doc.version;
  }
  function autoSave(){
    // Wait until a drag is committed before sending note positions.
    if(drag){timer=setTimeout(autoSave,250);return;}
    save().catch(()=>{});
  }
  async function save(){
    clearTimeout(timer);
    if(saving){await saving;if(dirty>saved)return save();return doc;}
    if(!doc||dirty<=saved)return doc;
    const captured=clone(doc),rev=dirty,localScope=scope,token=scopeRevision;
    setSave('正在保存…');
    saving=post(`/documents/${captured.id}/save`,{document:captured,version:captured.version,project_id:localScope}).then(result=>{
      removeMatchingBackups(localScope,captured);
      if(token===scopeRevision&&doc?.id===captured.id){doc.version=result.version;doc.updated_at=result.updated_at;saved=rev;refreshDocumentLabel();setSave(dirty===saved?`已保存 · v${doc.version}`:'正在保存新编辑…');backup();downloads();renderExtractTracks();}
      return result;
    }).catch(error=>{if(token===scopeRevision){backup();setSave(`保存失败：${error.message}；可另存副本`,true);}throw error;}).finally(()=>{saving=null;});
    const result=await saving;if(token===scopeRevision&&dirty>saved)return save();return result;
  }
  function noteName(p){return `${names[p%12]}${Math.floor(p/12)-1}`;}
  function syncEditorControls(){
    trackId=doc.tracks.some(t=>t.id===doc.settings?.active_track_id)?doc.settings.active_track_id:doc.tracks.some(t=>t.id===trackId)?trackId:doc.tracks[0].id;
    viewBeat=Math.max(0,Math.min((maxTick-1)/doc.ppq,Number(doc.settings?.view_beat)||0));$('#midi-title').value=doc.title;$('#midi-bpm').value=(60e6/doc.tempos[0].tempo).toFixed(2);$('#midi-snap').value=String(doc.settings?.snap??16);$('#midi-zoom').value=String(doc.settings?.zoom||1);$('#midi-pitch-low').value=String(Math.max(0,Math.min(92,doc.settings?.pitch_low??48)));$('#midi-view-beat').value=viewBeat;
    root.querySelectorAll('[data-midi-gen]').forEach(input=>{input.value=doc.generation?.[input.dataset.midiGen]??input.defaultValue??'';});
    $('#midi-tempo-mode').value=doc.settings?.tempo_mode||(doc.source?.format==='audio'?'preserve':'speed');
    $('#midi-loop-start').value=doc.settings?.loop_start??0;
    $('#midi-loop-end').value=doc.settings?.loop_end??lastBeat();
    $('#midi-loop').checked=Boolean(doc.settings?.loop);
    $('#midi-metronome').checked=Boolean(doc.settings?.metronome);$('#midi-volume').value=doc.settings?.volume??70;
    $('#midi-empty-chords').checked=Boolean(doc.generation?.allow_empty_chords);
  }
  function documentReady(ready){
    $('.midi-layout').classList.toggle('hidden',!ready);
    for(const id of ['title','save','save-copy','documents','to-abc','archive','manage-current'])
      $('#midi-'+id).disabled=!ready;
    if(ready)return;
    $('#midi-title').value='';
    $('#midi-documents').replaceChildren();
    $('#midi-doc-page').textContent='';
    $('#midi-doc-prev').disabled=$('#midi-doc-next').disabled=true;
    for(const role of ['combined','zip'])$('#midi-download-'+role).removeAttribute('href');
    $('#midi-source-player').pause();
    $('#midi-source-player').removeAttribute('src');
    $('#midi-source-name').textContent='';
    $('#midi-extract-tracks').replaceChildren();
    message('');setSave('正在载入…');
  }
  function install(value){if(value.project_id!==scope)throw new Error('MIDI 文档与当前项目不一致');stop();drag=null;$('.midi-layout').inert=false;doc=value;documentReady(true);rollScroll.scrollLeft=0;dirty=saved=0;undo=[];redo=[];selection.clear();trackId=doc.tracks[0].id;syncEditorControls();
    audioSource=null;$('#midi-source-player').pause();$('#midi-source-player').removeAttribute('src');$('#midi-audio-card').classList.add('hidden');$('#midi-extract-tracks').replaceChildren();
    if(doc.settings?.audio_source){
      const source=doc.settings.audio_source;setAudio(source,source.url||'');
      $('#midi-clip-start').value=doc.settings.clip_start??0;$('#midi-clip-end').value=doc.settings.clip_end??'';$('#midi-extract-bpm').value=doc.settings.extract_bpm??'';
    }else if(doc.source?.format==='audio'&&doc.source.asset_id){
      const ref={$asset:doc.source.asset_id,revision_id:doc.source.revision_id};
      setAudio({source_path:ref,title:doc.title.replace(/ · 提取 MIDI$/,'')},`/api/workbench/assets/${doc.source.asset_id}/content?revision_id=${doc.source.revision_id||''}`);
      $('#midi-clip-start').value=doc.source.clip_start||0;
      $('#midi-clip-end').value=doc.source.clip_end??'';
    }
    setSave(`已保存 · v${doc.version}${scope?' · 当前项目':' · 独立草稿'}`);$('#midi-correct-bpm').classList.toggle('hidden',!doc.raw_transcription);renderTracks();properties();downloads();renderExtractTracks();draw();backup();readiness();
  }
  async function loadDocuments(page=0){
    const token=scopeRevision,revision=++documentsLoadRevision;page=Math.max(0,page);
    const result=await api(`${prefix}/documents?project_id=${encodeURIComponent(scope)}&limit=20&offset=${page*20}`);
    if(token!==scopeRevision||revision!==documentsLoadRevision)return;
    const pages=Math.max(1,Math.ceil(result.total/20));
    if(page>=pages)return loadDocuments(pages-1);
    documentsPage=page;
    const items=[...result.documents];
    if(doc&&!items.some(item=>item.id===doc.id))items.unshift({...doc,title:`当前：${doc.title}`});
    $('#midi-documents').innerHTML=items.map(d=>`<option value="${d.id}">${escapeHtml(d.title)} · v${d.version}</option>`).join('');
    $('#midi-documents').value=doc?.id||'';
    if(dirty===saved)refreshDocumentLabel();
    $('#midi-doc-page').textContent=`${page+1}/${pages} 页 · ${result.total} 份`;
    $('#midi-doc-prev').disabled=page===0;$('#midi-doc-next').disabled=page+1>=pages;
  }
  async function restore(next=String(window.workbenchProjectId?.()||'')){
    finishPointer();
    if(doc&&dirty>saved){try{await save();}catch{backup();}}
    scopeRevision++;scope=next;doc=null;drag=null;undo=[];redo=[];dirty=saved=0;generationBusy=false;restoreButton($('#midi-generate'));selection.clear();stop();properties();$('.midi-layout').inert=true;audioSource=null;extractJob='';extractionBusy=false;generationJob='';$('#midi-gen-result').replaceChildren();$('#midi-audio-card').classList.add('hidden');$('#midi-extract').disabled=false;const token=scopeRevision;
    documentReady(false);
    const pending=pendingBackups();
    try{const result=await api(`${prefix}/current?project_id=${encodeURIComponent(scope)}`);if(token!==scopeRevision)return;
      let value=result.document;if(!value)value=await post('/documents',{project_id:scope});if(token!==scopeRevision||doc)return;install(value);
      if(pending.length){
        message('发现未保存的本机编辑。恢复会另存副本，不覆盖服务端新版；未恢复的备份继续保留。');
        for(const local of pending){
          const button=document.createElement('button');button.className='ghost';button.type='button';
          button.textContent=pending.length===1?'恢复本机备份':`恢复：${local.document.title}`;
          button.onclick=async()=>{const context=actionContext();try{
            const result=await copyContext(context,()=>clone(local.document));
            removeMatchingBackups(context.project,local.document);
            install(result);await loadDocuments();message('本机编辑已恢复为独立副本并保存。');
          }catch(e){message(`恢复失败：${e.message}；备份仍保留。`,true);}};
          $('#midi-message').append(button);
        }
      }
      await loadDocuments();await restoreJobs(token);
    }catch(error){if(token===scopeRevision)setSave(`载入失败：${error.message}`,true);}
  }
  function renderTracks(){if(!doc)return;$('#midi-tracks').innerHTML='<h3>轨道用途</h3>'+doc.tracks.map(t=>`<div class="midi-track ${t.id===trackId?'active':''}"><button type="button" class="ghost" data-midi-track="${t.id}" title="${escapeHtml(t.name)}">${escapeHtml(t.name)} · ${t.notes.length}</button><select data-midi-role="${t.id}" aria-label="${escapeHtml(t.name)}的用途">${Object.entries(labels).map(([role,label])=>`<option value="${role}" ${t.role===role?'selected':''}>${label}</option>`).join('')}</select><div class="midi-track-flags"><label><input type="checkbox" data-midi-mute="${t.id}" ${t.muted?'checked':''}>静音</label><label><input type="checkbox" data-midi-solo="${t.id}" ${t.solo?'checked':''}>独奏</label></div></div>`).join('');
    root.querySelectorAll('[data-midi-track]').forEach(b=>b.onclick=()=>chooseTrack(b.dataset.midiTrack));
    root.querySelectorAll('[data-midi-role]').forEach(input=>input.onchange=()=>{
      beforeEdit();const track=doc.tracks.find(t=>t.id===input.dataset.midiRole),previous=track.channel;
      if(input.value==='drums'&&previous!==9){track.melodic_channel=previous;track.channel=9;}
      else if(['melody','chord'].includes(input.value)&&previous===9){
        const original=track.melodic_channel;
        track.channel=Number.isInteger(original)&&original>=0&&original<=15&&original!==9?original:input.value==='chord'?1:0;
      }
      if(track.channel!==previous)for(const event of track.events||[]){if(!event.meta&&Number.isInteger(event.message?.channel))event.message.channel=track.channel;}
      track.role=input.value;doc.mapping_confirmed=false;changed();renderTracks();
    });
    for(const key of ['mute','solo'])root.querySelectorAll(`[data-midi-${key}]`).forEach(input=>input.onchange=()=>{beforeEdit();doc.tracks.find(t=>t.id===input.dataset[key==='mute'?'midiMute':'midiSolo'])[key==='mute'?'muted':'solo']=input.checked;changed();});
    $('#midi-confirm-mapping').textContent=doc.mapping_confirmed?'轨道用途已确认':'确认轨道用途';
  }
  function chooseTrack(id){
    const track=doc?.tracks.find(t=>t.id===id);if(!track)return;
    trackId=id;selection.clear();
    const low=track.role==='drums'?28:track.notes.length?Math.min(...track.notes.map(n=>n.pitch))-4:48;
    $('#midi-pitch-low').value=Math.max(0,Math.min(92,low));doc.settings.pitch_low=Number($('#midi-pitch-low').value);
    doc.settings.active_track_id=id;changed();renderTracks();properties();draw();
  }
  function downloads(){if(!doc)return;for(const role of ['combined','zip'])$('#midi-download-'+role).href=`${prefix}/documents/${doc.id}/download?version=${doc.version}&role=${role}`;}
  function properties(){
    if(doc)$('#midi-note-duration').min=String(1/doc.ppq);
    const note=currentTrack()?.notes.find(n=>selection.has(n.id));for(const [key,prop]of [['pitch','pitch'],['start','tick'],['duration','duration'],['velocity','velocity']]){const input=$('#midi-note-'+key);input.disabled=!note;input.value=note?(key==='start'||key==='duration'?note[prop]/doc.ppq:note[prop]):'';}$('#midi-undo').disabled=!undo.length;$('#midi-redo').disabled=!redo.length;}
  const canvas=$('#midi-roll'), ctx=canvas.getContext('2d');
  const volumeLabel=document.createElement('label');volumeLabel.innerHTML='试听音量<input id="midi-volume" type="number" min="0" max="100" value="70" aria-label="试听音量百分比">';$('.midi-transport').append(volumeLabel);
  $('.midi-roll-help').append(document.createTextNode(' 若无声，先检查试听音量与系统音频输出设备。'));
  $('#midi-volume').onchange=()=>{if(doc){doc.settings.volume=Math.max(0,Math.min(100,Number($('#midi-volume').value)||0));$('#midi-volume').value=doc.settings.volume;changed();}};
  function geometry(){const width=canvas.clientWidth,height=canvas.clientHeight;return{width,height,start:viewBeat+rollScroll.scrollLeft/(48*Number($('#midi-zoom').value||1)),key:48,top:24,row:(height-24)/36,beat:48*Number($('#midi-zoom').value||1),low:Math.max(0,Math.min(92,Number($('#midi-pitch-low').value)))};}
  function rect(n,g){return{x:g.key+(n.tick/doc.ppq-g.start)*g.beat,y:g.top+(g.low+35-n.pitch)*g.row,w:Math.max(3,n.duration/doc.ppq*g.beat),h:g.row-1};}
  const rollScroll=canvas.parentElement;
  rollScroll.addEventListener('scroll',()=>draw(),{passive:true});
  function syncRollWidth(){
    const width=48+Math.max(16,lastBeat()-viewBeat)*48*Number($('#midi-zoom').value||1);
    const extent=Math.ceil(width+32)+'px';
    if(rollScroll.style.getPropertyValue('--roll-width')!==extent)rollScroll.style.setProperty('--roll-width',extent);
  }
  function draw(){if(!doc)return;syncRollWidth();if(!canvas.clientWidth)return;const g=geometry(),dpr=Math.min(2,devicePixelRatio||1);if(canvas.width!==Math.round(g.width*dpr)||canvas.height!==Math.round(g.height*dpr)){canvas.width=Math.round(g.width*dpr);canvas.height=Math.round(g.height*dpr);}ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,g.width,g.height);ctx.font=(g.row<11.5?10:11)+'px sans-serif';
    for(let i=0;i<36;i++){const p=g.low+35-i,y=g.top+i*g.row,black=[1,3,6,8,10].includes(p%12);ctx.fillStyle=black?'#f0f2f9':'#fafbff';ctx.fillRect(g.key,y,g.width-g.key,g.row);ctx.fillStyle=black?'#dde2ef':'#fff';ctx.fillRect(0,y,g.key,g.row);ctx.fillStyle='#67738e';ctx.fillText(currentTrack().role==='drums'?(drumNames[p]||String(p)):noteName(p),3,y+g.row*.8);ctx.strokeStyle='#e2e7f1';ctx.beginPath();ctx.moveTo(0,y+g.row);ctx.lineTo(g.width,y+g.row);ctx.stroke();}
    const meter=doc.meters[0],bar=meter.numerator*4/meter.denominator,snap=Number($('#midi-snap').value),step=snap?4/snap:1;
    for(let beat=Math.ceil(g.start/step)*step;beat<=g.start+(g.width-g.key)/g.beat;beat+=step){const x=g.key+(beat-g.start)*g.beat;ctx.strokeStyle=Math.abs(beat/bar-Math.round(beat/bar))<.001?'#a7b2cb':Math.abs(beat-Math.round(beat))<.001?'#ccd3e4':'#e8ecf5';ctx.beginPath();ctx.moveTo(x,g.top);ctx.lineTo(x,g.height);ctx.stroke();if(Math.abs(beat-Math.round(beat))<.001){ctx.fillStyle='#667491';ctx.fillText(String(Math.round(beat)),x+3,16);}}
    for(const n of currentTrack().notes){const r=rect(n,g);if(r.x+r.w<g.key||r.x>g.width||r.y<g.top||r.y>g.height)continue;ctx.save();ctx.beginPath();ctx.rect(g.key,g.top,g.width-g.key,g.height-g.top);ctx.clip();ctx.fillStyle=selection.has(n.id)?'#b54177':currentTrack().role==='drums'?'#4a9c99':'#788be0';ctx.fillRect(r.x,r.y,r.w,r.h);ctx.fillStyle='#fff';if(r.w>22)ctx.fillText(currentTrack().role==='drums'?(drumNames[n.pitch]||n.pitch):noteName(n.pitch),r.x+3,r.y+r.h*.8);ctx.fillStyle='#ffffffaa';ctx.fillRect(r.x+r.w-3,r.y+2,2,Math.max(1,r.h-4));ctx.restore();}
    if(playBeat!==null&&playBeat>=g.start){const x=g.key+(playBeat-g.start)*g.beat;ctx.strokeStyle='#d04879';ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,g.height);ctx.stroke();}
    if(drag?.type==='box'){ctx.fillStyle='#ad4b7722';ctx.strokeStyle='#ad4b77';ctx.fillRect(drag.x,drag.y,drag.cx-drag.x,drag.cy-drag.y);ctx.strokeRect(drag.x,drag.y,drag.cx-drag.x,drag.cy-drag.y);}
  }
  function point(event){const r=canvas.getBoundingClientRect(),g=geometry();return{x:event.clientX-r.left,y:event.clientY-r.top,g};}
  const maxTick=100000000;
  function fitsTimeline(tick,duration){
    return Number.isInteger(tick)&&Number.isInteger(duration)&&tick>=0&&duration>=1&&tick+duration<=maxTick;
  }
  function snapTick(t){const snap=Number($('#midi-snap').value),unit=snap?doc.ppq*4/snap:1;return Math.max(0,Math.round(Math.round(t/unit)*unit));}
  canvas.onpointerdown=event=>{if(!doc||drag||event.button!==0)return;event.preventDefault();canvas.focus();const p=point(event);if(p.x<p.g.key||p.y<p.g.top)return;const track=currentTrack(),note=[...track.notes].reverse().find(n=>{const r=rect(n,p.g);return p.x>=r.x&&p.x<=r.x+r.w&&p.y>=r.y&&p.y<=r.y+r.h;});
    if(note){
      if(event.shiftKey&&selection.has(note.id)){
        selection.delete(note.id);properties();draw();return;
      }
      const collapse=!event.shiftKey&&selection.has(note.id)&&selection.size>1;
      if(event.shiftKey)selection.add(note.id);
      else if(!selection.has(note.id))selection=new Set([note.id]);
      const r=rect(note,p.g);
      drag={type:p.x>r.x+r.w-Math.min(7,r.w*.35)?'resize':'move',x:p.x,y:p.y,
        single:collapse?note.id:null,original:clone(doc),notes:track.notes.filter(n=>selection.has(n.id)).map(clone)};
    }
    else if(mode==='select'){if(!event.shiftKey)selection.clear();drag={type:'box',x:p.x,y:p.y,cx:p.x,cy:p.y};}
    else{const n={id:uid(),tick:snapTick((p.g.start+(p.x-p.g.key)/p.g.beat)*doc.ppq),duration:Math.max(1,Math.round(doc.ppq*4/(Number($('#midi-snap').value)||16))),pitch:Math.max(0,Math.min(127,p.g.low+35-Math.floor((p.y-p.g.top)/p.g.row))),velocity:100};if(!fitsTimeline(n.tick,n.duration))return message("音符超出可编辑的时间范围。",true);beforeEdit();track.notes.push(n);selection=new Set([n.id]);changed();renderTracks();}
    canvas.setPointerCapture(event.pointerId);properties();draw();};
  canvas.onpointermove=event=>{if(!drag)return;const p=point(event);if(drag.type==='box'){drag.cx=p.x;drag.cy=p.y;draw();return;}if(!drag.moved&&Math.abs(p.x-drag.x)<2&&Math.abs(p.y-drag.y)<2)return;
    drag.moved=true;
    const dt=(p.x-drag.x)/p.g.beat*doc.ppq,dp=Math.round((drag.y-p.y)/p.g.row),track=currentTrack();let valid=true;const values=drag.notes.map(n=>({...n,tick:drag.type==='move'?snapTick(n.tick+dt):n.tick,duration:drag.type==='resize'?Math.max(1,snapTick(n.tick+n.duration+dt)-n.tick):n.duration,pitch:drag.type==='move'?n.pitch+dp:n.pitch}));if(values.some(n=>n.pitch<0||n.pitch>127||!fitsTimeline(n.tick,n.duration)))valid=false;if(valid){for(const v of values)Object.assign(track.notes.find(n=>n.id===v.id),v);draw();properties();}};
  function finishPointer(cancel=false){
    if(!drag)return;
    const gesture=drag;
    drag=null;
    if(gesture.type==='box'){
      const a={x:Math.min(gesture.x,gesture.cx),y:Math.min(gesture.y,gesture.cy),w:Math.abs(gesture.x-gesture.cx),h:Math.abs(gesture.y-gesture.cy)},g=geometry();
      if(!cancel)for(const n of currentTrack().notes){
        const r=rect(n,g);
        if(r.x<a.x+a.w&&r.x+r.w>a.x&&r.y<a.y+a.h&&r.y+r.h>a.y)selection.add(n.id);
      }
    }else if(cancel){
      const previous=new Map(gesture.notes.map(n=>[n.id,n]));
      for(const n of currentTrack().notes)if(previous.has(n.id))Object.assign(n,previous.get(n.id));
    }else if(!gesture.moved&&gesture.single){
      selection=new Set([gesture.single]);
    }else if(gesture.moved&&JSON.stringify(doc.tracks)!==JSON.stringify(gesture.original.tracks)){
      rememberEdit(gesture.original);stop();changed();renderTracks();
    }
    properties();draw();
  }
  canvas.onpointerup=()=>finishPointer();canvas.onpointercancel=()=>finishPointer(true);
  function remove(){if(!selection.size)return;beforeEdit();currentTrack().notes=currentTrack().notes.filter(n=>!selection.has(n.id));selection.clear();changed();renderTracks();}
  function copy(){clipboard=currentTrack().notes.filter(n=>selection.has(n.id)).map(clone);message(`已复制 ${clipboard.length} 个音符`);}
  function paste(repeat=false){
    if(!clipboard.length||!doc)return;
    const first=Math.min(...clipboard.map(n=>n.tick)),end=Math.max(...clipboard.map(n=>n.tick+n.duration));
    const offset=repeat?end-first:Math.round(geometry().start*doc.ppq)-first;
    if(end+offset>maxTick)return message('粘贴位置超出可编辑的时间范围。',true);
    beforeEdit();selection.clear();
    for(const source of clipboard){
      const n={...source,id:uid(),tick:source.tick+offset};
      currentTrack().notes.push(n);selection.add(n.id);
    }
    changed();renderTracks();
  }
  function historyStep(direction){
    const from=direction==='undo'?undo:redo,to=direction==='undo'?redo:undo;
    if(!from.length)return;
    stop();
    const {document:state,range}=from.pop();
    to.push({document:clone(doc),range});
    // Undo score edits independently of lyrics, source audio and document metadata.
    for(const key of ['tracks','tempos','meters','mapping_confirmed','source','extraction']){
      if(key in state)doc[key]=state[key];else delete doc[key];
    }
    if(range)for(const key of ['loop_start','loop_end','view_beat']){
      if(key in state.settings)doc.settings[key]=state.settings[key];else delete doc.settings[key];
    }
    if(!doc.tracks.some(t=>t.id===trackId))trackId=doc.tracks[0].id;
    doc.settings.active_track_id=trackId;
    selection.clear();syncEditorControls();changed();renderTracks();
  }
  for(const key of ['pitch','start','duration','velocity'])$('#midi-note-'+key).onchange=event=>{
    const selected=currentTrack()?.notes.filter(n=>selection.has(n.id))||[];
    if(!selected.length)return;
    const value=event.target.valueAsNumber,prop={pitch:'pitch',start:'tick',duration:'duration',velocity:'velocity'}[key];
    const converted=['start','duration'].includes(key)?Math.round(value*doc.ppq):value;
    if(!Number.isInteger(converted)||value<0||(key==='pitch'&&converted>127)||
        (key==='velocity'&&(converted<1||converted>127))||
        selected.some(n=>!fitsTimeline(key==='start'?converted:n.tick,key==='duration'?converted:n.duration))){
      message('请输入有效的音高、拍位置、长度或力度。已保留原音符。',true);properties();return;
    }
    if(selected.every(n=>n[prop]===converted))return;
    beforeEdit();selected.forEach(n=>n[prop]=converted);changed();renderTracks();
  };
  $('#midi-delete').onclick=remove;$('#midi-copy').onclick=copy;$('#midi-paste').onclick=()=>paste();$('#midi-repeat').onclick=()=>{copy();paste(true);};$('#midi-undo').onclick=()=>historyStep('undo');$('#midi-redo').onclick=()=>historyStep('redo');
  canvas.onkeydown=event=>{if(drag||event.isComposing||event.keyCode===229)return;const mod=event.ctrlKey||event.metaKey;if(event.key==='Delete'||event.key==='Backspace'){event.preventDefault();remove();}else if(mod&&event.key.toLowerCase()==='z'){event.preventDefault();historyStep(event.shiftKey?'redo':'undo');}else if(mod&&event.key.toLowerCase()==='c'){event.preventDefault();copy();}else if(mod&&event.key.toLowerCase()==='v'){event.preventDefault();paste();}else if(event.code==='Space'){event.preventDefault();togglePlay().catch(e=>message(e.message,true));}};
  for(const key of ['draw','select'])$('#midi-'+key+'-mode').onclick=()=>{mode=key;$('#midi-draw-mode').classList.toggle('active',mode==='draw');$('#midi-select-mode').classList.toggle('active',mode==='select');};
  for(const id of ['midi-snap','midi-zoom','midi-pitch-low','midi-view-beat'])$('#'+id).onchange=()=>{
    if(!doc)return;
    const view=$('#midi-view-beat'),low=$('#midi-pitch-low');
    if(!Number.isFinite(view.valueAsNumber)||view.valueAsNumber<0||view.valueAsNumber*doc.ppq>=maxTick||
       !Number.isInteger(low.valueAsNumber)||low.valueAsNumber<0||low.valueAsNumber>92){
      view.value=viewBeat;low.value=doc.settings.pitch_low??48;
      message('请填写有效的显示起始拍，最低音为 0 到 92 的整数。',true);return;
    }
    if(viewBeat!==view.valueAsNumber)rollScroll.scrollLeft=0;
    viewBeat=view.valueAsNumber;
    doc.settings={...doc.settings,snap:Number($('#midi-snap').value),zoom:Number($('#midi-zoom').value),pitch_low:low.valueAsNumber,view_beat:viewBeat};changed();
  };
  $('#midi-title').oninput=event=>{if(doc){doc.title=event.target.value||'未命名 MIDI';changed();}};
  const rangeError='请填写有效的试听范围，结束拍须大于起始拍且不能超过 MIDI 时间上限。';
  function playbackRange(){
    const first=$('#midi-loop-start'),last=$('#midi-loop-end');
    const start=first.valueAsNumber,end=last.valueAsNumber;
    if(!first.validity.valid||!last.validity.valid||!(end>start)||end*doc.ppq>maxTick)throw new Error(rangeError);
    if($('#midi-message').textContent===rangeError)message('');
    return {start,end};
  }
  for(const id of ['midi-loop-start','midi-loop-end'])$('#'+id).onchange=()=>{
    if(!doc)return;
    stop();
    try{
      const {start,end}=playbackRange();
      Object.assign(doc.settings,{loop_start:start,loop_end:end});
      changed();
    }catch(error){message(error.message,true);}
  };
  for(const [id,key] of [['midi-loop','loop'],['midi-metronome','metronome']])$('#'+id).onchange=event=>{
    if(!doc)return;
    doc.settings[key]=event.target.checked;changed();
  };
  $('#midi-empty-chords').onchange=event=>{if(doc){doc.generation.allow_empty_chords=event.target.checked;changed();}};
  $('#midi-tempo-mode').onchange=event=>{if(doc){doc.settings.tempo_mode=event.target.value;changed();}};
  function applyTiming(value,notice,range=false){beforeEdit(range);doc=value;syncEditorControls();changed();renderTracks();message(notice);}
  function timingIds(){const scope=$('#midi-timing-scope').value;const tracks=scope==='all'?doc.tracks:[currentTrack()];const ids=tracks.filter(Boolean).flatMap(t=>t.notes.filter(n=>scope!=='selection'||selection.has(n.id)).map(n=>n.id));if(!ids.length)throw new Error('先选择含音符的轨道或框选音符');return ids;}
  $('#midi-shift').onclick=()=>{try{if(doc)applyTiming(MidiTiming.shift(doc,timingIds(),$('#midi-shift-ms').valueAsNumber),'已按毫秒移动音符，可撤销；原始识别仍保留。');}catch(e){message(e.message,true);}};
  $('#midi-quantize').onclick=()=>{try{if(doc)applyTiming(MidiTiming.quantize(doc,timingIds(),Number($('#midi-quantize-grid').value),$('#midi-quantize-strength').valueAsNumber),'已校正所选范围的起音并保持时值，可撤销。');}catch(e){message(e.message,true);}};
  $('#midi-bpm').onchange=event=>{const bpm=Number(event.target.value);if(!doc||!Number.isFinite(bpm)||bpm<20||bpm>400){message('BPM 应为 20–400',true);if(doc)syncEditorControls();return;}if($('#midi-tempo-mode').value==='preserve'){try{applyTiming(MidiTiming.regrid(doc,bpm),'已校正谱面 BPM，保留原音频时间和手工编辑；没有变速。',true);}catch(e){message(e.message,true);}return;}beforeEdit();doc.tempos[0].tempo=Math.round(60e6/bpm);changed();message('已改变试听和导出速度；需要跟随原音频时请选择“保留音频时间”。');};
  root.querySelectorAll('[data-midi-transpose]').forEach(button=>button.onclick=()=>{const shift=Number(button.dataset.midiTranspose),scopeKey=$('#midi-transpose-scope').value;const tracks=doc.tracks.filter(t=>scopeKey==='selection'?t.id===trackId:t.role==='melody'||scopeKey==='whole'&&t.role==='chord');const notes=tracks.flatMap(t=>t.notes.filter(n=>scopeKey!=='selection'||selection.has(n.id)));if(!notes.length)return message('请先选择需要移调的音符或含有音符的轨道。',true);if(notes.some(n=>n.pitch+shift<0||n.pitch+shift>127)){message('移调会超出 MIDI 音高 0–127，请缩小范围；原音符保留。',true);return;}beforeEdit();notes.forEach(n=>n.pitch+=shift);changed();});
  $('#midi-add-chord').onclick=()=>{const start=$('#midi-chord-start').valueAsNumber,duration=$('#midi-chord-duration').valueAsNumber;if(!doc||start<0||duration<.25||!fitsTimeline(Math.round(start*doc.ppq),Math.round(duration*doc.ppq)))return message('请填写有效的和弦起点和长度',true);beforeEdit();let track=doc.tracks.find(t=>t.role==='chord');if(!track){track={id:uid(),name:'和弦',role:'chord',channel:1,program:0,notes:[],events:[]};doc.tracks.push(track);}const intervals={major:[0,4,7],minor:[0,3,7],seventh:[0,4,7,10],maj7:[0,4,7,11],sus4:[0,5,7]}[$('#midi-chord-quality').value],base=60+Number($('#midi-chord-root').value);trackId=track.id;doc.settings.active_track_id=track.id;selection.clear();
    const low=Number($('#midi-pitch-low').value);
    if(base<low||base+intervals.at(-1)>low+35)$('#midi-pitch-low').value=doc.settings.pitch_low=48;
    for(const interval of intervals){const n={id:uid(),tick:Math.round(start*doc.ppq),duration:Math.round(duration*doc.ppq),pitch:base+interval,velocity:90};track.notes.push(n);selection.add(n.id);}changed();renderTracks();};
  $('#midi-trim').onclick=()=>{
    if(!doc)return;
    let range;
    try{range=playbackRange();}catch(error){return message(error.message,true);}
    const start=Math.round(range.start*doc.ppq),end=Math.round(range.end*doc.ppq);
    if(!Number.isFinite(start)||!Number.isFinite(end)||start<0||end<=start)return message('试听范围无效',true);
    beforeEdit(true);
    selection.clear();
    for(const track of doc.tracks){
      track.notes=track.notes.filter(n=>n.tick<end&&n.tick+n.duration>start).map(n=>({...n,tick:Math.max(0,n.tick-start),duration:Math.min(end,n.tick+n.duration)-Math.max(start,n.tick)}));
      const controls=new Map();
      for(const event of [...(track.events||[])].sort((a,b)=>a.tick-b.tick)){
        const msg=event.message;
        if(event.tick>=start)continue;
        if(!event.meta&&['program_change','control_change','pitchwheel','aftertouch','polytouch'].includes(msg.type))
          controls.set(`${msg.type}:${msg.channel}:${msg.control??msg.note??''}`,event);
        else if(event.meta&&msg.type==='key_signature')controls.set('key_signature',event);
      }
      track.events=[...[...controls.values()].sort((a,b)=>a.tick-b.tick).map(e=>({...e,tick:0})),...(track.events||[]).filter(e=>e.tick>=start&&e.tick<end).map(e=>({...e,tick:e.tick-start}))];
    }
    for(const key of ['tempos','meters']){
      const initial=[...doc[key]].reverse().find(e=>e.tick<=start)||doc[key][0];
      doc[key]=[{...initial,tick:0},...doc[key].filter(e=>e.tick>start&&e.tick<end).map(e=>({...e,tick:e.tick-start}))];
    }
    doc.source={...doc.source,trim_origin_ticks:(doc.source?.trim_origin_ticks||0)+start};viewBeat=0;rollScroll.scrollLeft=0;
    $('#midi-view-beat').value=0;$('#midi-loop-start').value=0;$('#midi-loop-end').value=(end-start)/doc.ppq;
    Object.assign(doc.settings,{view_beat:0,loop_start:0,loop_end:(end-start)/doc.ppq});
    syncEditorControls();changed();renderTracks();message('已裁剪编辑副本并保留起点的控制状态，可撤销；原始素材仍保留。');
  };
  $('#midi-confirm-mapping').onclick=()=>{beforeEdit();doc.mapping_confirmed=true;changed();renderTracks();};

  function secondsAt(tick){let time=0,previous=0,tempo=doc.tempos[0].tempo;for(const e of doc.tempos){if(e.tick>tick)break;time+=(e.tick-previous)/doc.ppq*tempo/1e6;previous=e.tick;tempo=e.tempo;}return time+(tick-previous)/doc.ppq*tempo/1e6;}
  function tickAt(seconds){let time=0,previous=0,tempo=doc.tempos[0].tempo;for(const e of doc.tempos){const next=time+(e.tick-previous)/doc.ppq*tempo/1e6;if(next>seconds)return previous+(seconds-time)*1e6/tempo*doc.ppq;time=next;previous=e.tick;tempo=e.tempo;}return previous+(seconds-time)*1e6/tempo*doc.ppq;}
  function voice(pitch,velocity,when,duration,drum=false){const gain=audioContext.createGain();gain.connect(audioContext.destination);const volume=Math.max(0,Math.min(100,Number($('#midi-volume').value)))/100;const level=Math.max(.0001,Math.min(.14,velocity/127*.1)*volume);gain.gain.setValueAtTime(.0001,when);gain.gain.exponentialRampToValueAtTime(level,when+.006);gain.gain.exponentialRampToValueAtTime(.0001,when+Math.max(.02,duration));let source;if(drum){const length=Math.max(1,Math.floor(audioContext.sampleRate*Math.min(.3,duration))),buffer=audioContext.createBuffer(1,length,audioContext.sampleRate),data=buffer.getChannelData(0);for(let i=0;i<length;i++)data[i]=pitch<=36?Math.sin(2*Math.PI*(90-i/length*50)*i/audioContext.sampleRate):(Math.random()*2-1);source=audioContext.createBufferSource();source.buffer=buffer;}else{source=audioContext.createOscillator();source.type='triangle';source.frequency.value=440*2**((pitch-69)/12);}source.connect(gain);voices.add(source);source.onended=()=>{voices.delete(source);source.disconnect();gain.disconnect();};source.start(when);source.stop(when+Math.max(.03,duration)+.02);}
  let playbackRevision=0;
  function stop(reset=true){playbackRevision++;clearInterval(playTimer);playTimer=null;for(const v of voices){try{v.stop();}catch{}}voices.clear();if(reset)pausedBeat=null;playBeat=null;$('#midi-play').textContent='▶ 试听';draw();}
  function pauseMidi(){
    if(!playTimer){playbackRevision++;return;}
    const elapsed=Math.max(0,audioContext.currentTime-playStart);
    pausedBeat=tickAt(secondsAt(playStartBeat*doc.ppq)+elapsed)/doc.ppq;
    stop(false);
    $('#midi-play').textContent='▶ 继续';
  }
  document.addEventListener('studio-media-play',pauseMidi);
  async function togglePlay(){
    if(playTimer){pauseMidi();return;}
    if(!doc)return;
    const range=playbackRange(),end=range.end;
    const start=pausedBeat!==null&&pausedBeat>=range.start&&pausedBeat<end?pausedBeat:range.start;
    const ticket=++playbackRevision;
    audioContext ||=new(window.AudioContext||window.webkitAudioContext)();
    await audioContext.resume();
    if(ticket!==playbackRevision||!$('#midi').classList.contains('active')||document.hidden)return;
    pauseStudioAudio();
    playStart=audioContext.currentTime+.05;playStartBeat=start;let scheduledUntil=playStart,lastClick=-1;for(const track of doc.tracks){if(track.muted||doc.tracks.some(t=>t.solo)&&!track.solo)continue;for(const note of track.notes){if(note.tick<start*doc.ppq&&note.tick+note.duration>start*doc.ppq)voice(note.pitch,note.velocity,playStart,Math.min(secondsAt(note.tick+note.duration),secondsAt(end*doc.ppq))-secondsAt(start*doc.ppq),track.role==='drums');}}$('#midi-play').textContent='Ⅱ 暂停';const solo=doc.tracks.some(t=>t.solo),tracks=doc.tracks.filter(t=>!t.muted&&(!solo||t.solo));const loopTime=secondsAt(end*doc.ppq)-secondsAt(start*doc.ppq);if(loopTime<=0)throw new Error('试听范围无效');
    playTimer=setInterval(()=>{const now=audioContext.currentTime,offset=now-playStart;if(offset>loopTime+.1){if($('#midi-loop').checked){stop();togglePlay().catch(e=>message(e.message,true));}else stop();return;}const until=Math.min(playStart+loopTime,now+.18);for(const track of tracks)for(const note of track.notes){const onset=playStart+secondsAt(note.tick)-secondsAt(start*doc.ppq),finish=playStart+secondsAt(note.tick+note.duration)-secondsAt(start*doc.ppq);if(onset>=scheduledUntil&&onset<until&&onset>=playStart&&note.tick/doc.ppq<end)voice(note.pitch,note.velocity,Math.max(now+.002,onset),Math.max(.005,Math.min(finish,playStart+loopTime)-Math.max(now+.002,onset)),track.role==='drums');}if($('#midi-metronome').checked){const at=secondsAt(start*doc.ppq);for(let beat=Math.max(Math.ceil(start),lastClick+1,Math.floor(tickAt(at+Math.max(0,offset))/doc.ppq));beat<end;beat++){const onset=playStart+secondsAt(beat*doc.ppq)-at;if(onset>=until)break;if(beat>lastClick&&onset>=scheduledUntil&&onset<until){voice(beat%4?84:96,45,Math.max(now+.002,onset),.035);lastClick=beat;}}}scheduledUntil=until;playBeat=tickAt(secondsAt(start*doc.ppq)+Math.max(0,offset))/doc.ppq;draw();},40);
  }
  $('#midi-play').onclick=()=>togglePlay().catch(e=>message(e.message,true));$('#midi-stop').onclick=()=>stop();
  const observer=new MutationObserver(()=>{if(!$('#midi').classList.contains('active'))stop();else draw();});observer.observe($('#midi'),{attributes:true,attributeFilter:['class']});new ResizeObserver(draw).observe(canvas);document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
  window.addEventListener('beforeunload',()=>{if(doc&&dirty>saved)backup();stop();});
  root.querySelectorAll('[data-midi-view]').forEach(b=>b.onclick=()=>{$('.midi-layout').dataset.view=b.dataset.midiView;draw();});

  $('#midi-save').onclick=()=>save().then(()=>loadDocuments()).catch(e=>message(e.message,true));$('#midi-reload').onclick=()=>restore();
  $('#midi-archive').onclick=async()=>{
    const context=actionContext();try{
      if(!doc)return;
      if(!await uiConfirm('归档后从文档列表收起，可以恢复。已保存 MIDI、歌曲和生成输入继续保留。','归档当前 MIDI','归档'))return;
      await saveContext(context);await postContext(context,`/documents/${doc.id}/archive`);
      await restore(context.project);message('文档已归档，可在“查看归档文档”中恢复。');
    }catch(e){message(e.message,true);}
  };
  window.midiManageReference=async id=>{
    if(doc?.id===id)await saveContext(actionContext());
    let value=await api(`${prefix}/documents/${id}`),executing=false;
    const dialog=document.createElement('dialog');dialog.className='midi-manage-dialog';
    dialog.innerHTML='<form method="dialog"><h3>管理 MIDI 文档</h3><p data-document-title></p><p class="meta">归档只收起文档。彻底删除会移除这份文档、历史版本和生成快照的编辑记录，释放它对原素材的引用，不能恢复。资产库中已保存的 MIDI、歌曲和已生成的任务文件保留。</p><p class="meta" data-document-state></p><div class="toolbar"><button type="button" class="ghost" data-archive-reference>先归档此文档</button><button type="button" class="danger" data-purge-document>彻底删除文档及历史</button><button class="ghost" data-close>关闭</button></div><p role="status" data-document-error></p></form>';
    dialog.querySelector('h3').id=`midi-manage-title-${id}`;dialog.setAttribute('aria-labelledby',`midi-manage-title-${id}`);
    const render=()=>{dialog.querySelector('[data-document-title]').textContent=`${value.title} · v${value.version} · ${id.slice(0,8)}`;dialog.querySelector('[data-document-state]').textContent=value.archived_at?'已归档，可以彻底删除。':'尚未归档，请先归档，再确认彻底删除。';dialog.querySelector('[data-archive-reference]').disabled=Boolean(value.archived_at);dialog.querySelector('[data-purge-document]').disabled=!value.archived_at;};
    const operate=async action=>{if(executing)return;executing=true;dialog.querySelectorAll('button').forEach(button=>button.disabled=true);try{
      await api(`${prefix}/documents/${id}/${action}`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({project_id:value.project_id,version:value.version,confirmed:action==='purge'})});
      if(action==='purge'){
        for(const key of Object.keys(localStorage)){if(!key.startsWith('yue2:midi-backup:'))continue;const backup=readBackup(key);if(backup?.document?.id===id&&!backup.dirty)localStorage.removeItem(key);}
        dialog.close();if(doc?.id===id)await restore(scope);else await loadDocuments();const notice='已彻底删除 MIDI 文档及编辑历史，已保存作品保留。可回资产库回收站重试删除原素材。';message(notice);$('#asset-cleanup-status').textContent=notice;
      }else{value=await api(`${prefix}/documents/${id}`);if(doc?.id===id)await restore(scope);await loadDocuments();}
    }catch(error){dialog.querySelector('[data-document-error]').textContent=error.message;}finally{executing=false;if(dialog.open){dialog.querySelectorAll('button').forEach(button=>button.disabled=false);render();}}};
    dialog.querySelector('[data-archive-reference]').onclick=()=>operate('archive');
    dialog.querySelector('[data-purge-document]').onclick=async()=>{if(await uiConfirm(`彻底删除「${value.title}」及全部编辑历史？\n不可恢复；已保存的 MIDI、歌曲、任务文件和原始素材保留。`,'彻底删除 MIDI 文档','确认彻底删除'))await operate('purge');};
    dialog.oncancel=event=>{if(executing)event.preventDefault();};dialog.onclose=()=>dialog.remove();document.body.append(dialog);dialog.showModal();render();
  };
  $('#midi-manage-current').onclick=()=>{if(doc)window.midiManageReference(doc.id).catch(e=>message(e.message,true));};
  $('#midi-open-archive').onclick=async()=>{
    const context=actionContext(),dialog=document.createElement('dialog');dialog.className='midi-archive-dialog';
    dialog.innerHTML='<form method="dialog"><h3>归档的 MIDI 文档</h3><div class="midi-archive-list"></div><div class="toolbar"><button class="ghost" type="button" data-archive-prev>上一页</button><span class="meta" data-archive-page></span><button class="ghost" type="button" data-archive-next>下一页</button><button class="ghost">关闭</button></div><p class="meta" role="status" data-archive-error></p></form>';
    let page=0;
    const show=async next=>{try{
      guard(context);const result=await api(`${prefix}/documents?project_id=${encodeURIComponent(context.project)}&archived=1&limit=20&offset=${next*20}`);guard(context);
      if(next>0&&next*20>=result.total)return show(Math.max(0,Math.ceil(result.total/20)-1));
      page=next;const pages=Math.max(1,Math.ceil(result.total/20));
      dialog.querySelector('.midi-archive-list').innerHTML=result.documents.map(item=>`<div class="midi-archive-entry"><span>${escapeHtml(item.title)} · v${item.version}</span><button type="button" class="ghost" data-restore-document="${item.id}">恢复并打开</button><button type="button" class="danger" data-manage-document="${item.id}">管理 / 删除</button></div>`).join('')||'<p class="meta">没有归档的文档。</p>';
      dialog.querySelector('[data-archive-page]').textContent=`${page+1}/${pages} 页 · ${result.total} 份`;
      dialog.querySelector('[data-archive-prev]').disabled=page===0;dialog.querySelector('[data-archive-next]').disabled=page+1>=pages;
      dialog.querySelectorAll('[data-manage-document]').forEach(button=>button.onclick=async()=>{try{dialog.close();await window.midiManageReference(button.dataset.manageDocument);}catch(e){message(e.message,true);}});
      dialog.querySelectorAll('[data-restore-document]').forEach(button=>button.onclick=async()=>{try{
        await saveContext(context);const result=await postContext(context,`/documents/${button.dataset.restoreDocument}/restore`);
        install(result.document);dialog.close();await loadDocuments();message('归档文档已恢复，继续编辑。');
      }catch(e){dialog.querySelector('[data-archive-error]').textContent=e.message;}});
    }catch(e){dialog.querySelector('[data-archive-error]').textContent=e.message;}};
    dialog.querySelector('[data-archive-prev]').onclick=()=>show(Math.max(0,page-1));dialog.querySelector('[data-archive-next]').onclick=()=>show(page+1);
    document.body.append(dialog);dialog.onclose=()=>dialog.remove();dialog.showModal();await show(0);
  };
  $('#midi-clear-cache').onclick=async()=>{try{
    const info=await api(`${prefix}/cache`);
    if(!await uiConfirm(`${info.description}\n可清理 ${info.files} 个缓存文件，约 ${(info.bytes/1024/1024).toFixed(1)} MiB。`,'清理 MIDI 识别缓存','清理缓存'))return;
    const result=await post('/cache/clear',{confirmed:true});message(`已清理 ${result.removed} 个缓存文件${result.skipped?`，${result.skipped} 个正在使用，暂时保留`:''}；编辑文档和作品均保留。`);
  }catch(e){message(e.message,true);}};
  $('#midi-save-copy').onclick=async()=>{const context=actionContext();try{if(!doc)return;install(await copyContext(context,()=>({...clone(doc),title:doc.title.slice(0,190)+' · 副本'})));await loadDocuments();}catch(e){if(context.revision===scopeRevision)message(e.message,true);}};
  $('#midi-new').onclick=async()=>{const context=actionContext();try{await saveContext(context);install(await postContext(context,'/documents'));await loadDocuments();}catch(e){if(context.revision===scopeRevision)message(e.message,true);}};
  $('#midi-documents').onchange=async event=>{
    const context=actionContext(),id=event.target.value;
    try{
      await saveContext(context);
      install(await postContext(context,`/documents/${id}/select`));
    }catch(error){
      if(context.revision===scopeRevision){
        event.target.value=doc?.id||'';
        message(error.message,true);
      }
    }
  };
  $('#midi-publish').onclick=async()=>{
    const context=actionContext();
    try{
      await saveContext(context);
      const version=doc.version;
      await postContext(context,`/documents/${doc.id}/publish`,{version});
      message(`多轨 MIDI v${version} 已保存到资产库`+(scope?'和当前项目':''));
      await window.refreshWorkbenchProject?.();
    }catch(e){if(context.revision===scopeRevision)message(e.message,true);}
  };
  root.addEventListener('click',async event=>{const a=event.target.closest('a[download]');if(!a||!a.href.includes(prefix)||dirty<=saved)return;event.preventDefault();const context=actionContext(),url=new URL(a.href);try{await saveContext(context);url.searchParams.set('version',doc.version);a.href=url.href;a.click();}catch(e){if(context.revision===scopeRevision)message(e.message,true);}});
  $('#midi-import').onclick=()=>$('#midi-upload').click();$('#midi-upload').onchange=async event=>{const file=event.target.files[0],context=actionContext();if(!file)return;try{await saveContext(context);const uploaded=await api(`/api/uploads?filename=${encodeURIComponent(file.name)}`,{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:file});guard(context);install(await postContext(context,'/import',{source_path:uploaded.path,title:file.name}));message('已导入。请选择各轨道用途，再点击“确认轨道用途”。原 MIDI 保留。');await loadDocuments();}catch(e){if(context.revision===scopeRevision)message(e.message,true);}finally{event.target.value='';}};
  $('#midi-audio').onclick=()=>$('#midi-audio-upload').click();$('#midi-audio-upload').onchange=async event=>{const file=event.target.files[0];if(!file)return;const context=audioLoadContext();try{const uploaded=await api(`/api/uploads?filename=${encodeURIComponent(file.name)}`,{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:file});guard(context);await stageAudio(context,{source_path:uploaded.path,title:file.name});}catch(e){if(context.revision===scopeRevision)message(e.message,true);}finally{event.target.value='';}};
  async function stageAudio(context,source){if(context.audioLoad===undefined)context={...context,audioLoad:++audioLoadRevision};const result=await postContext(context,'/source',source);setAudio(result,result.url);Object.assign(doc.settings,{audio_source:result,clip_start:0,clip_end:'',extract_bpm:''});$('#midi-extract-bpm').value='';changed();}
  let objectUrl='';function setAudio(source,url){if(objectUrl)URL.revokeObjectURL(objectUrl);objectUrl=url.startsWith('blob:')?url:'';audioSource=source;$('#midi-audio-card').classList.remove('hidden');$('#midi-source-name').textContent=source.title;$('#midi-source-player').src=studioPreviewUrl(url);$('#midi-clip-start').value=0;$('#midi-clip-end').value='';$('#midi-extract-progress').textContent='先试听原曲，再确认整首或提取范围。';$('#midi-extract-tracks').innerHTML='';}
  $('#midi-source-player').onloadedmetadata=()=>{const duration=$('#midi-source-player').duration;$('#midi-source-name').textContent=`${audioSource?.title||'原始歌曲'}${Number.isFinite(duration)?` · ${duration.toFixed(1)} 秒`:''}`;};
  for(const [id,key] of [['midi-clip-start','clip_start'],['midi-clip-end','clip_end'],['midi-extract-bpm','extract_bpm']])$('#'+id).onchange=event=>{if(doc){doc.settings[key]=event.target.value;changed();}};
  async function pollExtract(id,token){
    if(token!==scopeRevision)return;
    extractJob=id;extractionBusy=true;$('#midi-extract').disabled=true;$('#midi-cancel-extract').classList.remove('hidden');
    try{while(token===scopeRevision){
      const job=await api(`/api/jobs/${id}`);if(token!==scopeRevision)return;
      const stage={queued:'排队等待',midi_decode:'解码音乐',midi_tempo:'估计 BPM',midi_notes:'识别旋律与鼓组',midi_chords:'识别和弦',midi_export:'保存三轨 MIDI',cancelling:'正在取消'}[job.stage]||job.stage;
      $('#midi-extract-progress').textContent=`${stage}${job.total?` · ${job.completed||0}/${job.total}`:''} · 已用 ${Math.round((Date.now()/1000-job.created_at))} 秒`;
      if(TERMINAL.has(job.status)){
        const resultId=job.result?.midi_document_id;
        const untouched=doc?.id===job.result?.editor_document_id&&doc?.version===job.result?.editor_document_version&&dirty===saved;
        if(resultId&&untouched){const context=actionContext();install(await postContext(context,`/documents/${resultId}/select`));await loadDocuments();}
        $('#midi-extract-progress').textContent=job.status==='complete'?(job.result?.partial?'部分完成：成功轨已保留，失败轨见说明':'提取完成，可试听、编辑和下载'):`${stageLabel(job.status)}：${job.error||'成功阶段已保留，可继续编辑'}`;
        if(resultId&&!untouched){
          $('#midi-extract-progress').append(document.createTextNode('；当前编辑保留，结果已单独保存。'));
          const button=document.createElement('button');button.type='button';button.className='ghost';button.textContent='打开提取结果';
          button.onclick=async()=>{const context=actionContext();try{await saveContext(context);install(await postContext(context,`/documents/${resultId}/select`));await loadDocuments();button.remove();}catch(e){if(token===scopeRevision)message(e.message,true);}};
          $('#midi-extract-progress').append(button);
        }
        break;
      }
      await new Promise(r=>setTimeout(r,1000));
    }}catch(e){if(token===scopeRevision)$('#midi-extract-progress').textContent=e.message;}
    finally{if(token===scopeRevision){$('#midi-extract').disabled=false;$('#midi-cancel-extract').classList.add('hidden');extractJob='';extractionBusy=false;}}
  }
  $('#midi-extract').onclick=async()=>{
    if(extractionBusy)return;
    const token=scopeRevision,context=actionContext(),source=clone(audioSource);
    extractionBusy=true;$('#midi-extract').disabled=true;
    try{
      if(!source)throw new Error('先上传音乐或从资产库选择');
      await saveContext(context);
      const request={...source,project_id:context.project,editor_document_id:doc.id,editor_document_version:doc.version,clip_start:Number($('#midi-clip-start').value)||0,clip_end:$('#midi-clip-end').value?Number($('#midi-clip-end').value):null,bpm:$('#midi-extract-bpm').value?Number($('#midi-extract-bpm').value):null};
      const job=await api('/api/jobs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({kind:'midi_extract',request,result_panel:'midi',source:'webui',client_request_id:crypto.randomUUID()})});
      try{localStorage.setItem(`yue2:midi-extract:${context.project}`,job.id);}catch{}
      await pollExtract(job.id,token);
    }catch(e){if(token===scopeRevision)$('#midi-extract-progress').textContent=e.message;}
    finally{if(token===scopeRevision){extractionBusy=false;$('#midi-extract').disabled=false;}}
  };
  $('#midi-cancel-extract').onclick=async()=>{if(extractJob)await api(`/api/jobs/${extractJob}/cancel`,{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'}).catch(e=>message(e.message,true));};
  function renderExtractTracks(){if(!doc?.extraction)return;$('#midi-audio-card').classList.remove('hidden');const states=doc.extraction.tracks||{};$('#midi-extract-tracks').innerHTML=['melody','chord','drums'].map(role=>{const state=states[role]||{},count=doc.tracks.filter(t=>t.role===role).reduce((s,t)=>s+t.notes.length,0),failed=state.status==='failed',pending=state.status==='pending';return `<div class="midi-track-result"><h4>${labels[role]} MIDI</h4><p class="meta">${failed?'识别失败':pending?'尚未识别':count?`${count} 个音符${state.status==='edited'?' · 已手工编辑':''}`:'没有识别到音符（空轨）'}</p>${failed?`<p class="meta">${escapeHtml(state.error||'')}</p>`:''}<div class="toolbar">${!failed&&!pending?`<a class="ghost" href="${prefix}/documents/${doc.id}/download?version=${doc.version}&role=${role}" download="${role}.mid">下载</a>`:''}<button class="ghost" type="button" data-midi-edit-role="${role}">编辑 / 试听</button></div></div>`;}).join('');root.querySelectorAll('[data-midi-edit-role]').forEach(b=>b.onclick=()=>{chooseTrack(doc.tracks.find(t=>t.role===b.dataset.midiEditRole)?.id||trackId);$('.midi-layout').dataset.view='edit';canvas.focus();});}
  $('#midi-correct-bpm').onclick=async()=>{try{if(!await uiConfirm('按原始识别时间重新定位，会替换当前手工编辑的识别轨道。需要保留编辑时请先另存副本；原音频仍保留。','校正识别 BPM','重新定位'))return;const context=actionContext();await saveContext(context);const value=Number($('#midi-bpm').value);install(await postContext(context,`/documents/${doc.id}/correct-bpm`,{version:doc.version,bpm:value}));message('已按原始秒级识别校正 BPM，没有重新调用 GPU。');}catch(e){message(e.message,true);}};
  root.querySelectorAll('[data-midi-gen]').forEach(input=>input.addEventListener('input',()=>{if(!doc)return;doc.generation ||= {};doc.generation[input.dataset.midiGen]=input.type==='number'&&input.value!==''?input.valueAsNumber:input.value;changed();}));
  $('#midi-generation-form').onsubmit=async event=>{
    event.preventDefault();if(generationBusy)return;
    const token=scopeRevision,button=$('#midi-generate'),projectScope=scope;
    generationBusy=true;readiness();
    try{
      const context=actionContext();
      await saveContext(context);
      const revision=dirty,current=clone(doc),allow=Boolean(current.generation.allow_empty_chords);
      const check=await post(`/documents/${current.id}/check`,{allow_empty_chords:allow});
      verifyDraft(context,revision);
      if(!check.ready)throw new Error(check.errors.join('；'));
      if(check.warnings.length){
        const ok=await studioDialog({title:'确认生成副本',message:check.warnings.join('\n'),confirmLabel:'确认生成',cancelLabel:'返回编辑'});
        if(!ok)return;
      }
      verifyDraft(context,revision);
      const snapshot=await post(`/documents/${current.id}/snapshot`,{version:current.version,allow_empty_chords:allow,acknowledge_projection:true});
      verifyDraft(context,revision);
      const request={...current.generation,source_mode:'midi',style_mode:'custom',source:snapshot.source,project_id:projectScope,midi_document_id:snapshot.document_id,midi_document_version:snapshot.document_version,midi_snapshot_id:snapshot.snapshot_id};
      const job=await submit('mulacover_remix',request,$('#midi-gen-result'),button,projectScope);
      if(token!==scopeRevision)return;generationJob=job.id;
      try{localStorage.setItem(`yue2:midi-generation:${scope}`,job.id);}catch{}
      renderJob(job,$('#midi-gen-result'));message(`已用 MIDI v${snapshot.document_version} 生成，后续编辑不改变本次作品。`);
    }catch(e){if(token===scopeRevision)message(e.message,true);}
    finally{if(token===scopeRevision){generationBusy=false;readiness();}}
  };
  async function restoreJobs(token){
    let jobs=[];
    try{const response=await api(`/api/jobs?limit=100&project_id=${encodeURIComponent(scope||'__global__')}`);if(token!==scopeRevision)return;jobs=response.jobs.filter(job=>String(job.project_id||'')===scope);}catch{}
    for(const type of ['extract','generation']){
      const candidates=jobs.filter(job=>type==='extract'?job.kind==='midi_extract':job.kind==='mulacover_remix'&&resultPanel(job)==='midi');
      const latest=candidates.find(job=>!TERMINAL.has(job.status))||candidates[0];
      let id=latest?.id||'';try{id ||=localStorage.getItem(`yue2:midi-${type}:${scope}`)||'';}catch{}
      if(!id)continue;
      try{
        const job=latest||await api(`/api/jobs/${id}`);if(token!==scopeRevision)return;
        if(type==='extract'&&!TERMINAL.has(job.status)){void pollExtract(id,token);}
        else if(type==='generation'){
          generationJob=id;
          if(!TERMINAL.has(job.status)){
            generationBusy=true;bindButton($('#midi-generate'),job);readiness();
            void waitForJob(id,$('#midi-gen-result')).catch(error=>{if(token===scopeRevision)message(error.message,true);}).finally(()=>{if(token===scopeRevision){generationBusy=false;readiness();}});
          }
        }
      }catch{}
    }
  }
  window.midiOpenAsset=async(assetId)=>{
    const context=actionContext(),asset=await api(`/api/workbench/assets/${assetId}`);await saveContext(context);let restored=false;
    if(asset.metadata?.midi_document_id){try{
      const version=Number(asset.metadata.document_version),value=await api(`${prefix}/documents/${asset.metadata.midi_document_id}${version?`?version=${version}`:''}`),latest=await api(`${prefix}/documents/${value.id}`);
      if(value.project_id===scope&&value.version===latest.version&&!latest.archived_at)install(await postContext(context,`/documents/${value.id}/select`));else install(await postContext(context,'/documents',{document:{...value,title:value.title.slice(0,182)+' · 固定版本副本'}}));restored=true;
    }catch(error){if(error.message!=='MIDI 文档不存在')throw error;}}
    if(!restored)install(await postContext(context,'/import',{asset_id:assetId,revision_id:asset.current_revision_id}));
    $('.tab[data-tab="midi"]').click();await loadDocuments();
  };
  window.midiOpenAudio=async(assetId)=>{
    const context=audioLoadContext(),asset=await api(`/api/workbench/assets/${assetId}`);
    guard(context);await stageAudio(context,{source_path:{$asset:assetId,revision_id:asset.current_revision_id},title:asset.title});
    $('.tab[data-tab="midi"]').click();
  };
  $('#midi-choose-asset').onclick=async()=>{const result=await api('/api/workbench/assets?limit=100');const items=result.assets.filter(a=>['song','work','vocal','instrumental','reference_voice','midi'].includes(a.kind));const dialog=document.createElement('dialog');dialog.innerHTML=`<form method="dialog"><h3>选择音频或 MIDI</h3><p class="meta">音频进入提取，MIDI 直接进入编辑器。此处显示最近 100 项，可到资产库搜索更多。</p><div class="asset-use-actions">${items.map(a=>`<button type="button" class="ghost" data-midi-asset="${a.id}">${escapeHtml(a.title)} · ${a.kind==='midi'?'MIDI':'音频'}</button>`).join('')||'<p>尚无可用素材，请上传音乐或导入 MIDI。</p>'}</div><button class="ghost">关闭</button></form>`;document.body.append(dialog);dialog.onclose=()=>dialog.remove();dialog.querySelectorAll('[data-midi-asset]').forEach(b=>b.onclick=async()=>{try{const asset=items.find(a=>a.id===b.dataset.midiAsset);if(asset.kind==='midi')await window.midiOpenAsset(asset.id);else await window.midiOpenAudio(asset.id);dialog.close();}catch(e){message(e.message,true);}});dialog.showModal();};
  window.midiSwitchProject=async next=>{await restore(String(next||''));};
  window.midiOpenExtractionResult=async jobId=>{
    const context=actionContext();try{
      await saveContext(context);const job=await api(`/api/jobs/${jobId}`);guard(context);
      if(!job.result?.midi_document_id)throw new Error('这个任务还没有已保存的 MIDI 文档');
      const id=job.result.midi_document_id,version=job.result.document_version;
      let value,latest;
      try{value=await api(`${prefix}/documents/${id}${version?`?version=${Number(version)}`:''}`);latest=await api(`${prefix}/documents/${id}`);}
      catch(error){if(error.message!=='MIDI 文档不存在')throw error;guard(context);const savedAsset=job.result.asset_ids?.[0];if(!savedAsset)throw new Error('编辑文档已删除。请从任务文件或资产库重新导入保存的 MIDI。');await window.midiOpenAsset(savedAsset);message('编辑历史已清理，已从任务保存的 MIDI 重新导入副本。');return;}
      guard(context);
      if(value.project_id===context.project&&value.version===latest.version&&!latest.archived_at)install(await postContext(context,`/documents/${id}/select`));
      else install(await postContext(context,'/documents',{document:{...value,title:value.title.slice(0,180)+' · 任务版本副本'}}));
      $('.tab[data-tab="midi"]').click();await loadDocuments();message('已打开任务保存的 MIDI；可编辑、试听和下载可用轨道。');
    }catch(e){if(context.revision===scopeRevision)await uiAlert(e.message);}
  };
  window.midiOpenTranscription=async(jobId)=>{
    const context=actionContext();try{
      await saveContext(context);const job=await api(`/api/jobs/${jobId}`);guard(context);
      const rel=relativeAudio(job,job.result?.midi);if(!rel)throw new Error('这个转谱任务没有可校对的 MIDI');
      let value=await postContext(context,'/import-group',{sources:{melody:{$job_file:{job_id:jobId,relative:rel}}},title:`扒谱校对 · ${jobId}`});
      const bpm=job.result?.timing?.bpm;if(bpm)value=MidiTiming.regrid(value,bpm);
      value.settings.tempo_mode='preserve';
      if(job.result?.source_audio){const source=await postContext(context,'/source',{source_path:job.result.source_audio,title:'扒谱原音频'});value.settings.audio_source=source;}
      value=await postContext(context,`/documents/${value.id}/save`,{version:value.version,document:value});
      install(value);$('.tab[data-tab="midi"]').click();await loadDocuments();message('已载入原时间 MIDI；可对照原曲校正位移和起音。');
    }catch(e){message(e.message,true);await uiAlert(e.message);}
  };
  window.midiOpenJobCondition=async(jobId)=>{
    const context=actionContext();try{await saveContext(context);const job=await api(`/api/jobs/${jobId}`),sources={};guard(context);
      for(const [role,key] of [['melody','melody_midi'],['chord','chord_midi'],['drums','drum_midi']]){const rel=relativeAudio(job,job.result?.[key]);if(rel)sources[role]={$job_file:{job_id:jobId,relative:rel}};}
      install(await postContext(context,'/import-group',{sources,title:`编曲条件 · ${jobId}`}));$('.tab[data-tab="midi"]').click();await loadDocuments();
    }catch(e){message(e.message,true);await uiAlert(e.message);}
  };
  window.midiOpenJobAudio=async(jobId,relative)=>{
    const context=audioLoadContext();await stageAudio(context,{source_path:{$job_file:{job_id:jobId,relative}},title:`作品 · ${jobId}`});$('.tab[data-tab="midi"]').click();
  };
  window.midiOpenRemix=async()=>{
    const context=actionContext();try{const sourceMode=$('#remix-source-mode').value;
      if(sourceMode==='audio')context.audioLoad=++audioLoadRevision;
      if(sourceMode==='audio'){const input=$('#remix-file'),ref=localInputReference(input)||await inputSourceValue(input),url=input.dataset.localPreview||(input.files[0]?URL.createObjectURL(input.files[0]):'');guard(context);if(ref)await stageAudio(context,{source_path:ref,title:input.dataset.localName||input.files[0]?.name||'重新编曲参考音乐'});$('.tab[data-tab="midi"]').click();if(!ref)$('#midi-audio-upload').click();}
      else{const sources={};for(const [role,id] of [['melody','remix-melody-midi'],['chord','remix-chord-midi'],['drums','remix-drum-midi']]){const input=$('#'+id),value=localInputReference(input)||(input.files.length?await inputSourceValue(input):null);if(value)sources[role]=value;}await saveContext(context);install(await postContext(context,'/import-group',{sources,title:'重新编曲 MIDI'}));$('.tab[data-tab="midi"]').click();await loadDocuments();}
    }catch(e){await uiAlert(e.message);}
  };
  $('#midi-to-abc').onclick=async()=>{
    const context=actionContext();
    try{
      await saveContext(context);
      const snapshot=doc,revision=dirty;
      if(!snapshot?.id)throw new Error('请先保存一份 MIDI');
      const info=await api('/api/ace/melody',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
        document_id:snapshot.id,version:snapshot.version,project_id:scope})});
      verifyDraft(context,revision);
      const d=document.createElement('dialog');d.className='ace-dialog';
      d.innerHTML='<h3>旋律转 ABC · 预览</h3><p></p><pre></pre><div class="toolbar"><button type="button" class="ghost">取消</button><button type="button" class="primary">发送到乐谱计划</button></div>';
      d.querySelector('p').textContent='版本 '+info.version+' · '+info.notes+' 个音符。'+info.warnings.join(' ');
      d.querySelector('pre').textContent=info.score;
      d.querySelector('.ghost').onclick=()=>d.close();
      d.querySelector('.primary').onclick=async()=>{
        const old=$('#plan-abc').value;
        try{
          if(old.trim()&&old.trim()!==info.score.trim()&&!await uiConfirm('乐谱计划中已有 ABC 内容，是否用当前 MIDI 旋律替换？','替换乐谱计划','替换乐谱'))return;
          if(!d.open)return;
          verifyDraft(context,revision);
          if($('#plan-abc').value!==old)throw new Error('乐谱计划已更改，已保留新内容。');
          window.importPlanAbc(info.score,'MIDI 旋律 · 版本 '+info.version);
          $('.tab[data-tab="plan"]').click();
        }catch(e){if(context.revision===scopeRevision)message(e.message,true);}
        d.close();
      };
      document.body.append(d);d.onclose=()=>{d.remove();if(document.activeElement===document.body)$('#midi-to-abc').focus({preventScroll:true});};d.showModal();
    }catch(e){if(context.revision===scopeRevision)message(e.message,true);}
  };
  for(const id of ['example','new','save-copy','publish','to-abc','reload','archive','open-archive','manage-current']){
    const control=$('#midi-'+id);
    singleAction(control,'onclick',control.onclick);
  }
  singleAction($('#midi-documents'),'onchange',$('#midi-documents').onchange);
  window.midiEditorState=()=>clone(doc); // Used by integration verification, no private data.
  restore();checkModels();setInterval(checkModels,15000);
})();
