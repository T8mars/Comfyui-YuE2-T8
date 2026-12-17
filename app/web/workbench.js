(() => {
  const kindNames = {song:'歌曲',work:'作品',vocal:'人声',instrumental:'伴奏',reference_voice:'参考音色',lyrics:'歌词',style:'曲风',score:'乐谱',midi:'MIDI',model:'模型',other:'其他'};
  const kindIcons = {song:'bi-disc',work:'bi-music-note-beamed',vocal:'bi-mic',instrumental:'bi-soundwave',reference_voice:'bi-person-bounding-box',lyrics:'bi-file-text',style:'bi-tags',score:'bi-music-note-list',midi:'bi-file-music',model:'bi-gpu-card',other:'bi-file-earmark'};
  const roleNames = {asset:'项目素材',source:'源素材',song:'歌曲',work:'作品',vocal:'人声',instrumental:'伴奏',reference_voice:'参考音色',lyrics:'歌词',style:'曲风',score:'乐谱',midi:'MIDI',model:'模型'};
  let projects = [], archivedProjects = [], assets = [], trainingAssets = [], lyricsAssets = [], styleAssets = [], trainingAssetGuidance = false;
  let currentProjectAssetRefs = new Set();
  let assetListReady=false;
  let assetOffset = 0, assetTotal = 0, assetLoadRevision = 0;
  let trainingInputsLoadRevision = 0, styleModelsLoadRevision = 0;
  const selectedAssets = new Set(); let assetCleanupBusy = false;
  const assetPageSize = () => window.matchMedia('(max-width: 720px)').matches ? 8 : 24;
  let currentProjectId = savedValue('workbench-project') || '';
  let globalDraft = savedValue('workbench-global-draft') === '1';
  let projectTimelinePage=0,projectAssetPage=0;const projectTimelinePageSize=8,projectAssetPageSize=10;
  let trainingAssetPage=0;const trainingAssetPageSize=8;
  let currentRun = null, trainingRuns = [], trainingJobId = savedValue('training-job') || '';
  let renderedTrainingProjectId = null;
  const trainingDraftMemory = new Map();
  const trainingFormHint = $('#training-form-status').textContent;
  let creatingTrainingRun = false;
  let trainingInputReady = false;
  let trainingModelPage = 0, trainingModelRenderRevision = 0, trainingRunsLoadRevision = 0; const trainingModelPageSize = 3;
  let trainingPreviewJobId = savedValue('training-preview-job') || '', trainingPreviewRunId = savedValue('training-preview-run') || '', auxiliaryTrainingJobId = '';
  const pollingTrainingJobs = new Set();
  const trainingJobsByRun = new Map();
  const audioKinds = new Set(['song','work','vocal','instrumental','reference_voice']);
  const exportAudioKinds = new Set(['song','work','vocal','instrumental']);
  const player = $('#global-player'), globalAudio = $('#global-audio');
  let dialogSequence = 0;

  function labelDialog(dialog, prefix) {
    if(['asset-edit-dialog-title','asset-read-dialog-title','asset-use-dialog-title'].includes(prefix))dialog.classList.add('asset-dialog');
    const heading = dialog.querySelector('h3');
    if (!heading) return;
    heading.id = `${prefix}-${++dialogSequence}`;
    dialog.setAttribute('aria-labelledby', heading.id);
  }

  window.workbenchProjectId = () => currentProjectId;
  function contentUrl(asset, revisionId = '') {
    const query = revisionId ? `?revision_id=${encodeURIComponent(revisionId)}` : '';
    return `/api/workbench/assets/${encodeURIComponent(asset.id)}/content${query}`;
  }
  function showError(target, error) {
    target.innerHTML = `<div class="result-card failure-card"><b>操作没有完成</b><p>${escapeHtml(error.message || String(error))}</p></div>`;
  }
  let playerRevision=0,playerKind='';
  function showPlayerState(label) {
    if(!player.classList.contains('hidden')) $('#global-player-kind').textContent=label+' · '+playerKind;
  }
  for(const type of ['playing','waiting','pause','ended','error']){
    globalAudio.addEventListener(type,()=>{
      if(!globalAudio.hasAttribute('src'))return;
      if(globalAudio.error)return showPlayerState('无法试听，请检查音频');
      if(globalAudio.ended)return showPlayerState('试听结束');
      if(globalAudio.paused)return showPlayerState('已暂停');
      showPlayerState(type==='waiting'?'正在缓冲':'正在试听');
    });
  }
  function playAsset(asset, revisionId = '') {
    const revision=++playerRevision;
    globalAudio.src = studioPreviewUrl(contentUrl(asset,revisionId||asset.current_revision_id));
    const title=$('#global-player-title');
    title.textContent=title.title=asset.title;
    playerKind=kindNames[asset.kind]||asset.kind;
    player.classList.remove('hidden');
    showPlayerState('正在加载');
    globalAudio.play().catch(error=>{
      if(revision===playerRevision&&error.name!=='AbortError')showPlayerState(error.name==='NotAllowedError'?'请点击播放':'无法试听，请检查音频');
    });
  }
  $('#global-player-close').onclick=()=>{
    playerRevision++;
    player.classList.add('hidden');
    globalAudio.pause();globalAudio.removeAttribute('src');globalAudio.load();
    $('#global-player-title').textContent='未选择音频';$('#global-player-title').removeAttribute('title');
  };

  let projectLoadRevision=0,projectRenderRevision=0,projectBusy=false,exportBusy=false;
  async function allProjects(status) {
    const values=new Map(),limit=100;
    for(let offset=0;;offset+=limit) {
      const result=await api(`/api/workbench/projects?status=${status}&limit=${limit}&offset=${offset}`);
      const before=values.size;
      for(const project of result.projects)values.set(project.id,project);
      if(result.projects.length<limit||before===values.size)return Array.from(values.values());
    }
  }
  async function switchWorkspace(next) {
    if(next===currentProjectId)return;
    window.mulacoverSaveDraft?.();saveTrainingDraft();
    await window.assistantReady;
    await window.assistantSwitchProject?.(next);
    currentProjectId=next;
    trainingAssetGuidance=false;
    $('#asset-training-guidance').classList.add('hidden');
    projectRenderRevision++;
    currentProjectAssetRefs=new Set();
    $('#export-project').disabled=true;
    $('#project-assets').replaceChildren();
    $('#project-timeline').replaceChildren();
    $('#project-title').textContent=projects.find(item=>item.id===next)?.title||'正在切换项目…';
    $('#project-state').textContent='正在读取项目…';
    if(assets.length)renderAssets();
    projectTimelinePage=projectAssetPage=trainingAssetPage=0;
    window.mulacoverRestoreDraft?.();restoreTrainingFormDraft();
    await window.midiSwitchProject?.(next);
  }
  async function loadProjects() {
    const revision=++projectLoadRevision;
    const [active,archivedList]=await Promise.all([allProjects('active'),allProjects('archived')]);
    if(revision!==projectLoadRevision)return;
    projects=active;archivedProjects=archivedList;
    const next=projects.some(project=>project.id===currentProjectId)?currentProjectId:
      (globalDraft?'':projects[0]?.id||'');
    await switchWorkspace(next);
    if(revision!==projectLoadRevision)return;
    const select = $('#workbench-project-select');
    select.innerHTML = '<option value="__global__">独立草稿（不加入项目）</option>' + projects.map(project =>
      `<option value="${project.id}">${escapeHtml(project.title)} · ${project.asset_count} 项</option>`).join('');
    select.value = currentProjectId || '__global__';
    const historyProject=$('#history-project');
    if(historyProject){
      const previous=historyProject.value;
      historyProject.innerHTML='<option value="">全部项目</option><option value="__global__">未归档 / 全局</option>';
      for(const project of [...projects,...archivedProjects]){
        const suffix=project.status==='archived'?'（已归档）':'';
        historyProject.add(new Option(project.title+suffix,project.id));
      }
      if([...historyProject.options].some(option=>option.value===previous))historyProject.value=previous;
      else if(previous)historyProject.dispatchEvent(new Event('change'));
    }
    const selected = projects.find(project => project.id === currentProjectId);
    const guide=$('#new-user-guide');
    if(guide){
      if(!guide.dataset.initialized){
        guide.open=!projects.length||savedValue('new-user-guide-seen')!=='1';
        guide.addEventListener('toggle',()=>{if(!guide.open)savedValue('new-user-guide-seen','1');});
        guide.dataset.initialized='1';
      }
      if(!projects.length)guide.open=true;
    }
    $('#sidebar-project-name').textContent = selected?.title || '未选择项目';
    $('#header-project-name').textContent = selected?.title || '未选择项目';
    savedValue('workbench-project', currentProjectId);
    const archived=$('#archived-projects');
    if(archived){
      archived.innerHTML=archivedProjects.length?archivedProjects.map(project=>`<div class="inspector-asset"><span><b>${escapeHtml(project.title)}</b><small>${project.asset_count} 项内容</small></span><button class="ghost compact" type="button" data-restore-project="${project.id}">恢复项目</button></div>`).join(''):'<p class="meta">没有已归档项目。</p>';
      archived.querySelectorAll('[data-restore-project]').forEach(button=>{
        button.disabled=projectBusy;
        button.onclick=()=>projectAction(async()=>{
          const id=button.dataset.restoreProject;
          await prepareProjectChange();
          await api(`/api/workbench/projects/${id}/update`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({status:'active'})});
          await selectProject(id,'项目已恢复');
        });
      });
    }
    await renderProject();
  }
  async function refreshProjects() {
    try {await loadProjects();}
    catch(error){
      $('#export-project').disabled=true;
      $('#project-assets').replaceChildren();
      $('#project-state').textContent='项目列表读取失败，请刷新重试。';
      showError($('#project-timeline'),error);
    }
  }
  window.refreshWorkbenchProject = refreshProjects;
  async function renderProject() {
    const timeline = $('#project-timeline'), inspector = $('#project-assets');
    const projectId = currentProjectId,revision=++projectRenderRevision;
    $('#export-project').disabled=true;
    if (!projectId) {
      $$('.workflow-strip span').forEach(item=>item.classList.remove('done','active'));
      currentProjectAssetRefs = new Set();
      if (assets.length) renderAssets();
      $('#project-title').textContent = '尚未选择项目';
      $('#project-state').textContent = '先选择项目，后续作品会自动归档到这里。';
      timeline.className = 'project-timeline empty-state';
      timeline.innerHTML = '<i class="bi bi-music-note-beamed"></i><b>项目还没有音乐版本</b><p>新建或选择项目后，从资产库加入素材，或生成第一首歌曲。</p>';
      inspector.innerHTML = '<p class="meta">选择项目后显示固定版本的素材。</p>';
      $('#export-project').disabled = true;
      return;
    }
    try {
      const project = await api(`/api/workbench/projects/${projectId}`);
      if (projectId !== currentProjectId||revision!==projectRenderRevision) return;
      currentProjectAssetRefs = new Set(project.assets.map(item => `${item.id}:${item.revision_id}`));
      if (assets.length) renderAssets();
      $('#project-title').textContent = project.title;
      $('#project-state').textContent = `${project.assets.length} 项内容 · 生成结果会固定版本并自动加入`;
      const audio = project.assets.filter(item => audioKinds.has(item.kind));
      const configuredMaster = String(project.metadata?.master_asset_id || '');
      const masterRevision = String(project.metadata?.master_revision_id || '');
      const masterItem = audio.find(item => exportAudioKinds.has(item.kind) && item.id===configuredMaster && (!masterRevision || item.revision_id===masterRevision));
      const master = masterItem ? `${masterItem.id}:${masterItem.revision_id}` : '';
      const audioPages=Math.max(1,Math.ceil(audio.length/projectTimelinePageSize));projectTimelinePage=Math.min(projectTimelinePage,audioPages-1);const pageAudio=audio.slice(projectTimelinePage*projectTimelinePageSize,(projectTimelinePage+1)*projectTimelinePageSize);
      const assetPages=Math.max(1,Math.ceil(project.assets.length/projectAssetPageSize));projectAssetPage=Math.min(projectAssetPage,assetPages-1);const pageAssets=project.assets.slice(projectAssetPage*projectAssetPageSize,(projectAssetPage+1)*projectAssetPageSize);
      const pageNav=(target,page,pages,total)=>pages>1?`<nav class="asset-pagination project-pagination" aria-label="项目内容分页"><button class="ghost compact" type="button" data-project-page="${target}" data-page="${page-1}" ${page===0?'disabled':''}>上一页</button><span class="meta">第 ${page+1} / ${pages} 页 · ${total} 项</span><button class="ghost compact" type="button" data-project-page="${target}" data-page="${page+1}" ${page+1>=pages?'disabled':''}>下一页</button></nav>`:'';
      timeline.className = 'project-timeline' + (audio.length ? '' : ' empty-state');
      timeline.innerHTML = audio.length ? pageAudio.map(item => {const title=escapeHtml(item.title),selected=master===`${item.id}:${item.revision_id}`,masterButton=exportAudioKinds.has(item.kind)?`<button class="${selected?'primary':'ghost'} compact" data-master-project="${item.id}" data-revision="${item.revision_id}" aria-label="${selected?'已将':'将'}「${title}」${selected?'选为':'设为'}主版本">${selected?'已选主版本':'设为主版本'}</button>`:'';return `<article class="project-track"><span class="track-icon"><i class="bi ${kindIcons[item.kind]}" aria-hidden="true"></i></span><div><b>${title}</b><small>${escapeHtml(kindNames[item.kind] || item.kind)} · ${(Number(item.metadata?.duration)||0).toFixed(1)} 秒 · 固定版本${selected?' · 主版本':''}</small></div><div class="toolbar"><button class="ghost compact" data-play-project="${item.id}" data-revision="${item.revision_id}" aria-label="试听「${title}」"><i class="bi bi-play-fill" aria-hidden="true"></i> 试听</button>${masterButton}</div></article>`;}).join('')+pageNav('timeline',projectTimelinePage,audioPages,audio.length) : '<i class="bi bi-music-note-beamed"></i><b>这个项目还没有音乐版本</b><p>生成、音色转换和从资产库加入的内容会显示在这里。</p>';
      inspector.innerHTML = project.assets.length ? pageAssets.map(item => `<div class="inspector-asset"><b>${escapeHtml(item.title)}</b><small>${escapeHtml(kindNames[item.kind] || item.kind)} · ${escapeHtml(roleNames[item.role] || item.role || '项目素材')}</small><button class="ghost compact" type="button" data-remove-project-asset="${item.id}" data-revision="${item.revision_id}" data-role="${escapeHtml(item.role)}">移出</button></div>`).join('')+pageNav('assets',projectAssetPage,assetPages,project.assets.length) : '<p class="meta">还没有关联内容。</p>';
      [...timeline.querySelectorAll('[data-project-page]'),...inspector.querySelectorAll('[data-project-page]')].forEach(button=>button.onclick=()=>{const page=Math.max(0,Number(button.dataset.page)||0);if(button.dataset.projectPage==='timeline')projectTimelinePage=page;else projectAssetPage=page;renderProject();});
      inspector.querySelectorAll('[data-remove-project-asset]').forEach(button => button.onclick = async () => {
        button.disabled=true;
        try {
          await api(`/api/workbench/projects/${projectId}/remove-asset`, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({asset_id:button.dataset.removeProjectAsset,revision_id:button.dataset.revision,role:button.dataset.role})});
          await loadProjects();
        } catch(error){alert(error.message);}
        finally {button.disabled=false;}
      });
      const kinds = new Set(project.assets.map(item => item.kind));
      const stage = kinds.has('work') ? 4 : (kinds.has('vocal') || kinds.has('reference_voice')) ? 3 : kinds.has('song') ? 2 : (kinds.has('lyrics') || kinds.has('style') || kinds.has('score')) ? 1 : 0;
      $$('.workflow-strip span').forEach((item,index) => { item.classList.toggle('active', index===stage); item.classList.toggle('done', index<stage); });
      timeline.querySelectorAll('[data-play-project]').forEach(button => button.onclick = () => {
        const item = project.assets.find(value => value.id === button.dataset.playProject);
        if (item) playAsset(item, button.dataset.revision);
      });
      timeline.querySelectorAll('[data-master-project]').forEach(button => button.onclick = async () => {
        try {
          await api(`/api/workbench/projects/${projectId}/update`, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({metadata:{...(project.metadata||{}),master_asset_id:button.dataset.masterProject,master_revision_id:button.dataset.revision}})});
          await renderProject();
        } catch(error) { alert(error.message); }
      });
      $('#export-project').disabled = !master||exportBusy;
    } catch (error) {
      if(projectId!==currentProjectId||revision!==projectRenderRevision)return;
      currentProjectAssetRefs=new Set();
      $('#project-title').textContent=projects.find(project=>project.id===projectId)?.title||'当前项目';
      $('#project-state').textContent='读取失败，请刷新项目。';
      inspector.replaceChildren();
      $$('.workflow-strip span').forEach(item=>item.classList.remove('done','active'));
      showError(timeline,error);
    }
  }
  function setProjectBusy(busy){
    projectBusy=busy;
    $('.project-workspace').inert=busy;
    $('#export-project').inert=busy;
    $$('#workbench-project-select,#new-project,#archive-project,#rename-project,#refresh-project,[data-restore-project]').forEach(el=>el.disabled=busy);
  }
  async function projectAction(action){
    if(projectBusy)return;
    setProjectBusy(true);
    try {await action();}
    catch(error){$('#workbench-project-select').value=currentProjectId||'__global__';alert(error.message);}
    finally {setProjectBusy(false);}
  }
  async function prepareProjectChange(){
    await window.assistantReady;
    await window.assistantFlushDrafts?.();
    window.mulacoverSaveDraft?.();saveTrainingDraft();
  }
  async function selectProject(next,completed=''){
    try {
      await switchWorkspace(next);
      globalDraft=!next;savedValue('workbench-global-draft',globalDraft?'1':'0');
      savedValue('workbench-project',currentProjectId);
      await loadProjects();await refreshWorkspace();
    } catch(error){
      if(!completed)throw error;
      await refreshProjects();
      throw new Error(completed+'，切换或刷新失败。'+error.message);
    }
  }
  $('#workbench-project-select').onchange=event=>{
    const next=event.target.value==='__global__'?'':event.target.value;
    if(next!==currentProjectId)return projectAction(()=>selectProject(next));
  };
  $('#refresh-project').onclick=refreshProjects;
  $('#rename-project').onclick = async () => {
    if (!currentProjectId) return alert('请先选择项目');
    const projectId=currentProjectId,current = projects.find(project => project.id === projectId), title = await uiPrompt('新的项目名称', current?.title || '');
    if (!title?.trim()) return;
    try { await api(`/api/workbench/projects/${projectId}/update`, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({title:title.trim()})}); await loadProjects(); } catch(error) { alert(error.message); }
  };
  $('#archive-project').onclick=()=>projectAction(async()=>{
    if(!currentProjectId)return alert('请先选择项目');
    const projectId=currentProjectId;
    if(!await uiConfirm('归档这个项目？资产仍会保留在资产库。','归档项目','归档'))return;
    await prepareProjectChange();
    await api(`/api/workbench/projects/${projectId}/update`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({status:'archived'})});
    await selectProject(projects.find(project=>project.id!==projectId)?.id||'','项目已归档');
  });
  $('#export-project').onclick=async()=>{
    if(exportBusy||projectBusy||!currentProjectId)return;
    const projectId=currentProjectId;
    exportBusy=true;$('#export-project').disabled=true;
    try {
      const result=await api(`/api/workbench/projects/${projectId}/export`,{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});
      alert(`主版本和项目清单已导出到\n${result.destination}`);
    } catch(error){alert(error.message);}
    finally {exportBusy=false;await renderProject();}
  };
  $('#new-project').onclick=()=>projectAction(async()=>{
    const title=await uiPrompt('新项目名称','我的歌曲项目');
    if(!title?.trim())return;
    await prepareProjectChange();
    const project=await api('/api/workbench/projects',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({title:title.trim()})});
    await selectProject(project.id,'项目已创建');
  });
  $('#sidebar-project-button').onclick = () => { $('.tab[data-tab="project"]').click(); $('#workbench-project-select').focus(); };
  $('#header-project-button').onclick = () => { $('.tab[data-tab="project"]').click(); $('#workbench-project-select').focus(); };
  $('#sidebar-settings').onclick = () => { $('#model-settings').open = true; $('#model-settings').scrollIntoView({behavior:'smooth',block:'center'}); };

  function miniWave(peaks) {
    const sampled = peaks.filter((_, index) => index % Math.max(1, Math.floor(peaks.length / 44)) === 0).slice(0,44);
    return sampled.map(pair => `<span style="height:${Math.max(2,Math.round(Math.max(Math.abs(pair[0]),Math.abs(pair[1]))*42))}px"></span>`).join('');
  }
  async function hydrateWaves() {
    for (const card of $$('#asset-grid [data-wave]')) {
      try { const wave = await api(`/api/workbench/assets/${card.dataset.wave}/waveform?bins=176`); card.innerHTML = miniWave(wave.peaks); }
      catch { card.innerHTML = '<span style="height:2px"></span>'; }
    }
  }
  async function putAssetInInput(asset, selector, tab, configure=()=>{}, projectId=currentProjectId) {
    if(projectId!==currentProjectId)throw new Error('项目已切换，请在当前项目中重新发送这个素材');
    configure();
    setLocalInputSource(selector, {$asset:asset.id,revision_id:asset.current_revision_id,name:asset.title},
      asset.title, contentUrl(asset,asset.current_revision_id));
    $(`.tab[data-tab="${tab}"]`).click();
  }
  async function readTextAsset(asset) {
    const response=await fetch(contentUrl(asset,asset.current_revision_id));
    if(!response.ok)throw new Error('未能读取所选素材版本，请刷新资产库后重试。');
    return response.text();
  }
  async function useAsset(asset, action) {
    const projectId=currentProjectId;
    if(action==='midi-edit') return window.midiOpenAsset(asset.id);
    if(action==='midi-extract') return window.midiOpenAudio(asset.id);
    if(action==='cover-source') return putAssetInInput(asset,'#cover-file','cover',()=>window.setCoverMode?.('direct'),projectId);
    if(action==='remix-source') return putAssetInInput(asset,'#remix-file','remix',()=>{$('#remix-source-mode').value='audio';$('#remix-source-mode').dispatchEvent(new Event('change',{bubbles:true}));},projectId);
    if(action==='reference') return putAssetInInput(asset,'#reference-file','cover',()=>{
      $('#cover-review').classList.remove('hidden');
      const backend=$('#voice-backend');
      if(backend.value==='rvc'){
        backend.value='seed-vc';
        backend.dispatchEvent(new Event('change',{bubbles:true}));
      }
    },projectId);
    if(action==='rvc' && $('#rvc-files').disabled)throw new Error('正在处理音色任务，请稍后再发送素材。');
    if(action==='rvc') return putAssetInInput(asset,'#rvc-files','voices',()=>{},projectId);
    if(action==='remix-melody') return putAssetInInput(asset,'#remix-melody-midi','remix',()=>{$('#remix-source-mode').value='midi';$('#remix-source-mode').dispatchEvent(new Event('change',{bubbles:true}));},projectId);
    if(action==='remix-chord') return putAssetInInput(asset,'#remix-chord-midi','remix',()=>{$('#remix-source-mode').value='midi';$('#remix-source-mode').dispatchEvent(new Event('change',{bubbles:true}));},projectId);
    if(action==='remix-drum') return putAssetInInput(asset,'#remix-drum-midi','remix',()=>{$('#remix-source-mode').value='midi';$('#remix-source-mode').dispatchEvent(new Event('change',{bubbles:true}));},projectId);
    if(action==='model') return useStyleModel(asset.id);
    const text=await readTextAsset(asset);
    if(projectId!==currentProjectId)throw new Error('项目已切换，请在当前项目中重新发送这个素材');
    if(action==='plan_score') {
      const old=$('#plan-abc').value;
      if(old.trim()&&old!==text&&!await uiConfirm('替换乐谱计划中已编辑的 ABC？'))return false;
      if(projectId!==currentProjectId||$('#plan-abc').value!==old)return false;
      window.importPlanAbc?.(text, '资产库乐谱 · 重新生成'); $('.tab[data-tab="plan"]').click(); return;
    }
    const targets={create_lyrics:['#create-form [name=lyrics]','create'],create_style:['#create-form [name=style]','create'],plan_lyrics:['#plan-form [name=lyrics]','plan'],plan_style:['#plan-form [name=style]','plan']};
    const target=targets[action]; if(!target)return;
    const field=$(target[0]), old=field.value;
    if(old.trim()&&old!==field.defaultValue&&old!==text&&!await uiConfirm('替换目标页面已经编辑的'+(field.name==='lyrics'?'歌词':'曲风')+'？'))return false;
    if(projectId!==currentProjectId||field.value!==old)return false;
    if(field.name==='lyrics' && text.trim()){
      const instrumental=field.form.elements.instrumental;
      if(instrumental?.checked){
        instrumental.checked=false;
        instrumental.dispatchEvent(new Event('input',{bubbles:true}));
      }
    }
    field.value=text;
    field.dispatchEvent(new Event('input',{bubbles:true}));
    $(`.tab[data-tab="${target[1]}"]`).click();
  }
  function openUseDialog(asset) {
    const actions=[];
    if(audioKinds.has(asset.kind)){actions.push(['midi-extract','提取并编辑 MIDI'],['remix-source','保留旋律重新编曲'],['cover-source','作为原曲去翻唱'],['reference','作为参考音色'],['rvc','加入 RVC 训练素材']);}
    if(asset.kind==='lyrics')actions.push(['create_lyrics','填入歌曲创作歌词'],['plan_lyrics','填入乐谱计划歌词']);
    if(asset.kind==='style')actions.push(['create_style','填入歌曲创作曲风'],['plan_style','填入乐谱计划曲风']);
    if(asset.kind==='score')actions.push(['plan_score','填入乐谱计划']);
    if(asset.kind==='midi')actions.push(['midi-edit','打开 MIDI 编辑器并试听'],['remix-melody','作为重新编曲旋律 MIDI'],['remix-chord','作为重新编曲和弦 MIDI'],['remix-drum','作为重新编曲鼓组 MIDI']);
    if(asset.kind==='model'&&asset.metadata?.model_type==='yue2_ar_lora')actions.push(['model','用于歌曲创作']);
    const dialog=document.createElement('dialog');dialog.innerHTML=`<form method="dialog"><h3>使用“${escapeHtml(asset.title)}”</h3><p class="meta">选择目标后会切换到对应工作区，仍由你确认并开始任务。</p><div class="asset-use-actions">${actions.map(([id,label])=>`<button class="ghost" type="button" data-use-action="${id}">${label}</button>`).join('')||'<p>这个素材暂时没有可用目标。</p>'}</div><div class="toolbar"><button class="ghost">关闭</button></div></form>`;labelDialog(dialog,'asset-use-dialog-title');document.body.append(dialog);dialog.onclose=()=>dialog.remove();dialog.querySelectorAll('[data-use-action]').forEach(button=>button.onclick=async()=>{try{if(await useAsset(asset,button.dataset.useAction)!==false)dialog.close();}catch(error){alert(error.message);}});dialog.showModal();
  }
  async function editAsset(asset) {
    const text=['lyrics','style','score'].includes(asset.kind) ? await readTextAsset(asset) : null;
    const dialog=document.createElement('dialog');dialog.innerHTML=`<form><h3>编辑素材</h3><label>名称<input name="title" value="${escapeHtml(asset.title)}" required maxlength="200"></label><label>标签（逗号分隔）<input name="tags" value="${escapeHtml((asset.tags||[]).join(', '))}"></label>${text!==null?`<label>内容（保存后建立新版本）<textarea name="text" rows="16">${escapeHtml(text)}</textarea></label>`:''}<div class="toolbar"><button class="ghost" type="button" data-cancel>取消</button><button class="primary" type="submit">保存</button></div></form>`;labelDialog(dialog,'asset-edit-dialog-title');document.body.append(dialog);dialog.onclose=()=>dialog.remove();dialog.querySelector('[data-cancel]').onclick=()=>dialog.close();
    const form=dialog.querySelector('form');
    dialog.oncancel=event=>{if(form.inert)event.preventDefault();};
    form.onsubmit=async event=>{
      event.preventDefault();
      if(form.inert)return;
      const data=Object.fromEntries(new FormData(form));
      const payload={
        title:data.title,tags:data.tags.split(/[,，]/).map(value=>value.trim()).filter(Boolean),
        expected_revision_id:asset.current_revision_id,expected_updated_at:asset.updated_at
      };
      const newVersion=text!==null&&data.text!==text.replace(/\r\n?/g,'\n');
      if(newVersion)Object.assign(payload,{asset_id:asset.id,parent_revision_id:asset.current_revision_id,kind:asset.kind,text:data.text});
      form.inert=true;
      try {
        await api(newVersion?'/api/workbench/assets/text':`/api/workbench/assets/${asset.id}/update`,
          {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
      } catch(error){form.inert=false;alert(error.message);return;}
      dialog.close();
      try {await Promise.all([loadAssets(),loadTrainingInputs(),loadProjects()]);}
      catch(error){alert('素材已保存，刷新失败。'+error.message);}
    };
    dialog.showModal();
  }
  function canTrainSong(asset){
    return ['song','work'].includes(asset.kind)&&Number(asset.metadata?.duration)>=5;
  }
  function renderAssets() {
    const grid = $('#asset-grid');
    if (!assets.length) {
      const filtered=Boolean($('#asset-kind').value||$('#asset-query').value.trim());
      const trash=$('#asset-status').value==='trashed';
      grid.innerHTML = `<div class="empty-state"><i class="bi bi-collection-play"></i><b>${trash&&!filtered?'回收站为空':'还没有符合条件的资产'}</b><p>${filtered?'清除筛选可查看当前列表中的全部内容。':trash?'回到资产库，勾选不用的资产后移入回收站。':'导入音频，或从创作页面生成第一个作品。'}</p>${filtered?'<button id="clear-asset-filters" class="ghost compact" type="button">清除筛选</button>':''}</div>`;
      const clear=$('#clear-asset-filters');if(clear)clear.onclick=()=>{$('#asset-kind').value='';$('#asset-query').value='';changeAssetFilter();};
      return;
    }
    grid.innerHTML = assets.map(asset => {
      const title=escapeHtml(asset.title);
      const primary=audioKinds.has(asset.kind)?`<button class="ghost compact" data-play-asset="${asset.id}" aria-label="试听「${title}」"><i class="bi bi-play-fill" aria-hidden="true"></i> 试听</button>`:asset.kind==='model'&&asset.metadata?.model_type==='yue2_ar_lora'?`<button class="primary compact" data-use-style-model="${asset.id}" aria-label="使用「${title}」创作"><i class="bi bi-music-note-beamed" aria-hidden="true"></i> 用于创作</button>`:asset.kind==='midi'?`<a class="ghost compact" href="${contentUrl(asset)}" download aria-label="下载「${title}」"><i class="bi bi-download" aria-hidden="true"></i> 下载</a>`:`<button class="ghost compact" data-read-asset="${asset.id}" aria-label="查看「${title}」"><i class="bi bi-eye" aria-hidden="true"></i> 查看</button>`;
      const midiInfo=asset.kind==='midi'&&asset.metadata?.bpm?`<p class="meta">${Number(asset.metadata.bpm).toFixed(1)} BPM · ${Number(asset.metadata.duration||0).toFixed(1)} 秒 · 旋律 ${Number(asset.metadata.note_counts?.melody||0)} / 和弦 ${Number(asset.metadata.note_counts?.chord||0)} / 鼓点 ${Number(asset.metadata.note_counts?.drums||0)}</p>`:'';
      const linked=currentProjectId&&currentProjectAssetRefs.has(`${asset.id}:${asset.current_revision_id}`);
      const trainingAudio=trainingAssetGuidance&&canTrainSong(asset);
      const projectAction=currentProjectId?(linked?`<button class="ghost compact" type="button" data-project-asset-state disabled title="当前版本已在项目中" aria-label="「${title}」已在项目中"><i class="bi bi-check-circle" aria-hidden="true"></i> ${trainingAudio?'已加入项目 · 训练可用':'已在项目'}</button>`:`<button class="ghost compact" type="button" data-add-asset="${asset.id}" aria-label="将「${title}」${trainingAudio?'加入当前项目供训练':'加入项目'}"><i class="bi bi-plus-circle" aria-hidden="true"></i> ${trainingAudio?'加入当前项目供训练':'加入项目'}</button>`):'';
      const trash = asset.status === 'trashed';
      const trashPrimary=asset.kind==='model'?`<a class="ghost compact" href="${contentUrl(asset)}" download>下载</a>`:primary;
      const midiAction=asset.kind==='midi'?`<button class="primary compact" type="button" data-open-midi="${asset.id}" aria-label="编辑并试听 MIDI「${title}」">编辑 / 试听 MIDI</button>`:'';
      const actions = trash ? `${trashPrimary}<button class="ghost compact" type="button" data-restore-asset="${asset.id}" aria-label="恢复「${title}」">恢复</button>` : `${primary}${midiAction}<button class="ghost compact" data-use-asset="${asset.id}" aria-label="发送「${title}」到其他工作区">发送到…</button><button class="ghost compact" data-edit-asset="${asset.id}" aria-label="编辑「${title}」">编辑</button>${projectAction}<button class="ghost compact" type="button" data-trash-asset="${asset.id}" aria-label="移入回收站「${title}」"><i class="bi bi-trash" aria-hidden="true"></i> 移入回收站</button>`;
      return `<article class="asset-card"><div class="asset-card-head"><input type="checkbox" class="cleanup-select" data-select-asset="${asset.id}" aria-label="选择资产「${title}」" ${selectedAssets.has(asset.id)?'checked':''}><i class="bi ${kindIcons[asset.kind] || kindIcons.other}" aria-hidden="true"></i><div><b title="${title}">${title}</b><small>${escapeHtml(kindNames[asset.kind] || asset.kind)} · ${asset.size ? (asset.size/1048576).toFixed(1)+' MB' : '文本版本'}</small></div></div>${audioKinds.has(asset.kind) ? `<div class="wave-mini" data-wave="${asset.id}"></div>` : '<div class="wave-mini"><span style="height:2px;width:100%"></span></div>'}${midiInfo}<div class="toolbar">${actions}</div></article>`;
    }).join('');
    grid.querySelectorAll('[data-play-asset]').forEach(button => button.onclick = () => playAsset(assets.find(item => item.id === button.dataset.playAsset)));
    grid.querySelectorAll('[data-read-asset]').forEach(button => button.onclick = async () => {const asset=assets.find(item=>item.id===button.dataset.readAsset);try{const text=await readTextAsset(asset);const dialog=document.createElement('dialog');dialog.innerHTML=`<form method="dialog"><h3>${escapeHtml(asset.title)}</h3><textarea rows="18" readonly aria-label="素材内容">${escapeHtml(text)}</textarea><div class="toolbar"><button class="ghost">关闭</button></div></form>`;labelDialog(dialog,'asset-read-dialog-title');document.body.append(dialog);dialog.onclose=()=>dialog.remove();dialog.showModal();}catch(error){alert(error.message);}});
    grid.querySelectorAll('[data-use-asset]').forEach(button=>button.onclick=()=>openUseDialog(assets.find(item=>item.id===button.dataset.useAsset)));
    grid.querySelectorAll('[data-open-midi]').forEach(button=>button.onclick=()=>window.midiOpenAsset(button.dataset.openMidi).catch(error=>alert(error.message)));
    grid.querySelectorAll('[data-edit-asset]').forEach(button=>button.onclick=()=>editAsset(assets.find(item=>item.id===button.dataset.editAsset)).catch(error=>alert(error.message)));
    grid.querySelectorAll('[data-add-asset]').forEach(button => button.onclick = async () => {
      const projectId=currentProjectId,asset=assets.find(item=>item.id===button.dataset.addAsset);
      if(!projectId||projectBusy)return alert('请先完成项目选择');
      if(!asset||button.disabled)return;
      button.disabled=true;
      try {
        await api(`/api/workbench/projects/${projectId}/assets`,{method:'POST',headers:{'Content-Type':'application/json'},
          body:JSON.stringify({asset_id:asset.id,revision_id:asset.current_revision_id,role:'asset'})});
      } catch(error){button.disabled=false;alert(error.message);return;}
      button.textContent=trainingAssetGuidance&&canTrainSong(asset)?'已加入项目 · 训练可用':'已加入';
      await refreshProjects();
    });
    grid.querySelectorAll('[data-use-style-model]').forEach(button => button.onclick = () => useStyleModel(button.dataset.useStyleModel));
    grid.querySelectorAll('[data-select-asset]').forEach(input => input.onchange = () => {
      if (input.checked && selectedAssets.size >= 500) { input.checked=false; $('#asset-cleanup-status').textContent='每次最多选择 500 项，请先整理所选资产。'; return; }
      input.checked ? selectedAssets.add(input.dataset.selectAsset) : selectedAssets.delete(input.dataset.selectAsset); updateAssetSelection();
    });
    grid.querySelectorAll('[data-trash-asset]').forEach(button => button.onclick=()=>moveAssets([button.dataset.trashAsset],'trashed'));
    grid.querySelectorAll('[data-restore-asset]').forEach(button => button.onclick=()=>moveAssets([button.dataset.restoreAsset],'active'));
    updateAssetSelection();
    hydrateWaves();
  }
  function resetAssetList(error=null) {
    assetListReady=false;assets=[];assetTotal=0;selectedAssets.clear();
    const grid=$('#asset-grid');
    grid.replaceChildren();
    renderAssetPagination();updateAssetSelection();
    $('#asset-prev').disabled=$('#asset-next').disabled=true;
    $('#asset-page-status').textContent=error?'读取失败':'正在读取…';
    if(error){
      showError(grid,error);
      const retry=document.createElement('button');
      retry.type='button';retry.className='ghost compact';retry.textContent='重新读取素材';
      retry.onclick=loadAssets;grid.append(retry);
    }
  }
  let queryTimer;
  function changeAssetFilter(delay=false) {
    clearTimeout(queryTimer);assetLoadRevision++;assetOffset=0;resetAssetList();
    if(delay)queryTimer=setTimeout(loadAssets,250);
    else loadAssets();
  }
  async function loadAssets() {
    const revision=++assetLoadRevision;
    const query = new URLSearchParams();
    if ($('#asset-kind').value) query.set('kind',$('#asset-kind').value);
    if ($('#asset-query').value.trim()) query.set('q',$('#asset-query').value.trim());
    query.set('limit', assetPageSize()); query.set('offset', assetOffset);
    query.set('status',$('#asset-status').value);
    try { const result=await api('/api/workbench/assets?' + query);if(revision!==assetLoadRevision)return;assetListReady=true;assets=result.assets;assetTotal=result.total;if(assetOffset>0&&assetOffset>=assetTotal){assetOffset=Math.max(0,Math.floor((assetTotal-1)/assetPageSize())*assetPageSize());return loadAssets();}renderAssets();renderAssetPagination();updateAssetSelection();await loadStyleModels(); }
    catch (error) { if(revision===assetLoadRevision)resetAssetList(error); }
  }
  function updateAssetSelection() {
    const trash=$('#asset-status').value==='trashed',pageIds=assets.map(item=>item.id),selected=pageIds.filter(id=>selectedAssets.has(id)).length;
    $('#asset-selection-count').textContent=`已选 ${selectedAssets.size} 项（可跨页）`;
    $('#asset-clear-selection').disabled=assetCleanupBusy||!selectedAssets.size;
    $('#asset-status').disabled=assetCleanupBusy;
    $('#asset-select-page').checked=pageIds.length>0&&selected===pageIds.length;
    $('#asset-select-page').indeterminate=selected>0&&selected<pageIds.length;
    $('#asset-select-page').disabled=assetCleanupBusy||!assets.length;
    for(const id of ['trash-selected-assets','restore-selected-assets','purge-selected-assets']){
      const button=$('#'+id);button.classList.toggle('hidden',id==='trash-selected-assets'?trash:!trash);button.disabled=assetCleanupBusy||!selectedAssets.size;
    }
    $('#empty-asset-trash').classList.toggle('hidden',!trash);const filtered=Boolean($('#asset-kind').value||$('#asset-query').value.trim());
    $('#empty-asset-trash').disabled=assetCleanupBusy||!assetListReady||filtered;
    $('#empty-asset-trash').title=filtered?'清除筛选后可清空整个回收站':'';
    $$('[data-select-asset],[data-trash-asset],[data-restore-asset]').forEach(input=>input.disabled=assetCleanupBusy);
  }
  async function refreshAfterAssetCleanup() {
    await Promise.all([loadAssets(),loadProjects(),loadTrainingInputs(),loadStyleModels()]);
    window.refreshWorkspace?.();
  }
  async function moveAssets(ids,status) {
    if(assetCleanupBusy||!ids.length)return;
    assetCleanupBusy=true;updateAssetSelection();
    try {
      const result=await api('/api/workbench/assets/batch-status',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({ids,status})});
      result.changed.forEach(id=>{selectedAssets.delete(id);if(globalAudio.src.includes(id))$('#global-player-close').click();});
      $('#asset-cleanup-status').textContent=status==='trashed'?`已移入回收站 ${result.changed.length} 项，可切换“查看 → 回收站”恢复或彻底删除。项目和训练的固定版本仍保留。`:`已恢复 ${result.changed.length} 项，可切换“查看 → 资产库”使用。`;
      await refreshAfterAssetCleanup();
    } catch(error){$('#asset-cleanup-status').textContent=error.message;}
    finally{assetCleanupBusy=false;updateAssetSelection();}
  }
  async function purgeAssets(empty=false) {
    if(assetCleanupBusy)return;
    const data=empty?{mode:'empty_trash'}:{ids:[...selectedAssets]};
    if(!empty&&!data.ids.length)return;
    assetCleanupBusy=true;updateAssetSelection();
    const dialog=document.createElement('dialog');
    dialog.className='asset-cleanup-dialog';
    dialog.innerHTML=`<form><h3>彻底删除资产</h3><p class="meta">${empty?'清理全部回收站，不受当前类型或名称筛选限制；每次最多 500 项。':'清理所选资产的全部版本。'} 删除后不能恢复。原始导入文件、导出文件和其他资产共享的内容会保留。</p><label class="check"><input name="detach_projects" type="checkbox">同时从所有项目移出（会清除被删除素材的主版本选择）</label><p data-preview role="status">正在检查引用与可释放空间…</p><div data-blockers></div><div class="toolbar"><button class="ghost" type="button" data-cancel>取消</button><button class="danger" type="submit" data-confirm disabled>确认彻底删除</button></div></form>`;
    labelDialog(dialog,'asset-cleanup-dialog-title');document.body.append(dialog);dialog.showModal();
    let previewRevision=0,approvedIds=[],previewSkipped=0,executing=false;
    const confirm=dialog.querySelector('[data-confirm]'),message=dialog.querySelector('[data-preview]');
    async function preview(){const revision=++previewRevision;confirm.disabled=true;dialog.querySelector('[data-blockers]').replaceChildren();message.textContent='正在检查引用与可释放空间…';try{
      data.detach_projects=dialog.querySelector('[name="detach_projects"]').checked;
      const result=await api('/api/workbench/assets/cleanup-preview',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
      if(revision!==previewRevision||!dialog.open)return;
      approvedIds=result.deletable;previewSkipped=result.skipped.length;
      message.textContent=`可删除 ${result.deletable.length} 项，约释放 ${(result.bytes/1048576).toFixed(1)} MB；保留 ${result.skipped.length} 项。`+(result.projects.length?`\n将从项目移出：${result.projects.slice(0,5).join('、')}。`:'')+(result.skipped.length?'\n'+result.skipped.slice(0,5).map(item=>`${item.title}：${item.reason}`).join('\n'):'');
      if(result.titles.length)message.textContent+='\n将删除：'+result.titles.slice(0,6).join('、')+(result.titles.length>6?'等。':'。');
      const blockers=[];for(const item of result.skipped)for(const ref of item.blockers||[])if(!blockers.some(value=>JSON.stringify(value)===JSON.stringify(ref)))blockers.push(ref);
      const labels={training_snapshot:'查看 / 清理此训练快照',training_run:'查看 / 清理此训练记录',midi_document:'管理此 MIDI 文档',job:'查看 / 停止此任务',draft:'打开引用草稿'};
      const container=dialog.querySelector('[data-blockers]');
      if(blockers.length){container.innerHTML='<p class="meta">快照是固定的素材清单，本身不会运行。先处理下列引用，再回到回收站重试；MIDI 归档仅收起文档，彻底删除文档后才释放素材引用。</p>';
        for(const ref of blockers){const row=document.createElement('div');row.className='asset-blocker-row';const title=document.createElement('span');title.textContent=ref.title+(ref.id?` · ${ref.id.slice(0,8)}`:'');row.append(title);const button=document.createElement('button');button.type='button';button.className='ghost compact';button.textContent=labels[ref.kind]||'查看任务与引用';button.onclick=async()=>{dialog.close();try{await openAssetReference(ref);}catch(error){$('#asset-cleanup-status').textContent=error.message;}};row.append(button);container.append(row);}}
      confirm.disabled=!result.deletable.length&&!result.bytes&&!result.pending_gc;
    }catch(error){if(revision===previewRevision)message.textContent=`无法安全清理：${error.message}`;}}
    dialog.querySelector('[name="detach_projects"]').onchange=preview;
    dialog.querySelector('[data-cancel]').onclick=()=>dialog.close();
    dialog.oncancel=event=>{if(executing)event.preventDefault();};
    dialog.onclose=()=>{previewRevision++;dialog.remove();assetCleanupBusy=false;updateAssetSelection();};
    dialog.querySelector('form').onsubmit=async event=>{event.preventDefault();if(executing||confirm.disabled)return;executing=true;confirm.disabled=true;dialog.querySelector('[data-cancel]').disabled=true;dialog.querySelector('[name="detach_projects"]').disabled=true;try{
      const result=await api('/api/workbench/assets/purge',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({ids:approvedIds,detach_projects:data.detach_projects,confirmed:true})});
      result.deleted.forEach(id=>{selectedAssets.delete(id);if(globalAudio.src.includes(id))$('#global-player-close').click();});
      $('#asset-cleanup-status').textContent=`已彻底删除 ${result.deleted.length} 项，释放 ${(result.released_bytes/1048576).toFixed(1)} MB；保留 ${previewSkipped+result.skipped.length} 项。`+(result.errors.length?' '+result.errors.join('；'):'');
      dialog.close();await refreshAfterAssetCleanup();
    }catch(error){executing=false;message.textContent=error.message;confirm.disabled=false;dialog.querySelector('[data-cancel]').disabled=false;dialog.querySelector('[name="detach_projects"]').disabled=false;}};
    await preview();
  }
  async function openAssetReference(ref){
    if(ref.kind==='training_snapshot'||ref.kind==='training_run')return window.openTrainingCleanup(ref.kind==='training_snapshot'?'snapshots':'runs',ref.id);
    if(ref.kind==='midi_document')return window.midiManageReference(ref.id);
    if(ref.kind==='draft'){
      if(ref.project_id&&!projects.some(project=>project.id===ref.project_id)){$('.tab[data-tab="project"]').click();throw new Error('这份草稿属于已归档项目，请先在歌曲项目中恢复该项目，再更换草稿中的素材。');}
      if((ref.project_id||'')!==currentProjectId){await window.assistantSwitchProject?.(ref.project_id||'');await window.midiSwitchProject?.(ref.project_id||'');window.mulacoverSaveDraft?.();saveTrainingDraft();currentProjectId=ref.project_id||'';globalDraft=!currentProjectId;savedValue('workbench-global-draft',globalDraft?'1':'0');window.mulacoverRestoreDraft?.();restoreTrainingFormDraft();await loadProjects();await refreshWorkspace();}
      $('.tab[data-tab="'+ref.tab+'"]').click();return;
    }
    $('.tab[data-tab="history"]').click();$('#history-status').value='';$('#history-kind').value='';$('#history-project').value='';$('#history-query').value=ref.kind==='job'?ref.id:'';$('#history-query').dispatchEvent(new Event('input',{bubbles:true}));
  }
  $('#asset-status').onchange=()=>{$('#asset-cleanup-status').textContent=$('#asset-status').value==='trashed'?'回收站可恢复素材。彻底删除会检查项目、训练快照、任务和草稿引用；受保护的素材不会删除。':'勾选不用的资产移入回收站，可随时恢复；进入回收站才能释放空间。';changeAssetFilter();};
  $('#asset-select-page').onchange=event=>{assets.forEach(item=>{if(event.target.checked&&selectedAssets.size<500)selectedAssets.add(item.id);else if(!event.target.checked)selectedAssets.delete(item.id);});syncAssetChecks();};
  function syncAssetChecks(){
    $$('[data-select-asset]').forEach(input=>input.checked=selectedAssets.has(input.dataset.selectAsset));
    updateAssetSelection();
  }
  $('#asset-clear-selection').onclick=()=>{selectedAssets.clear();syncAssetChecks();};
  $('#trash-selected-assets').onclick=()=>moveAssets([...selectedAssets],'trashed');
  $('#restore-selected-assets').onclick=()=>moveAssets([...selectedAssets],'active');
  $('#purge-selected-assets').onclick=()=>purgeAssets();
  $('#empty-asset-trash').onclick=()=>purgeAssets(true);
  $('#asset-kind').onchange=()=>changeAssetFilter();
  $('#asset-query').oninput=()=>changeAssetFilter(true);
  function renderAssetPagination(){const size=assetPageSize(),page=Math.floor(assetOffset/size)+1,pages=Math.max(1,Math.ceil(assetTotal/size)),status=`第 ${page} / ${pages} 页 · ${assetTotal} 项`;for(const id of ['#asset-page-status','#asset-page-status-top'])$(id).textContent=status;for(const id of ['#asset-prev','#asset-prev-top'])$(id).disabled=assetOffset<=0;for(const id of ['#asset-next','#asset-next-top'])$(id).disabled=assetOffset+size>=assetTotal;$('#asset-pagination-top').classList.toggle('hidden',assetTotal<=size);}
  function previousAssetPage(){const size=assetPageSize();assetOffset=Math.max(0,assetOffset-size);loadAssets();$('#assets').scrollIntoView({block:'start'});}
  function nextAssetPage(){const size=assetPageSize();if(assetOffset+size<assetTotal){assetOffset+=size;loadAssets();$('#assets').scrollIntoView({block:'start'});}}
  $('#asset-prev').onclick=$('#asset-prev-top').onclick=previousAssetPage;
  $('#asset-next').onclick=$('#asset-next-top').onclick=nextAssetPage;
  window.matchMedia('(max-width: 720px)').addEventListener('change',()=>{const size=assetPageSize();assetOffset=Math.floor(assetOffset/size)*size;loadAssets();});
  $('#asset-upload').onchange = async event => {
    const files = [...event.target.files], status = $('#asset-import-status'), kind = $('#asset-import-kind').value, targetProjectId=currentProjectId;
    if (!files.length) return;
    let done = 0;
    try {
      for (const file of files) {
        status.textContent = `正在导入 ${done+1}/${files.length}：${file.name}`;
        const uploaded = await api(`/api/uploads?filename=${encodeURIComponent(file.name)}`, {method:'POST',headers:{'Content-Type':'application/octet-stream'},body:file});
        const asset = await api('/api/workbench/assets/import', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({source_path:uploaded.path,kind,title:file.name,provenance:{source:'asset-library-upload'}})});
        if (targetProjectId) await api(`/api/workbench/projects/${targetProjectId}/assets`, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({asset_id:asset.id,role:'source'})});
        done++;
      }
      status.textContent = `已导入 ${done} 个文件，可立即试听。`; event.target.value=''; assetOffset=0; await Promise.all([loadAssets(),loadTrainingInputs(),loadProjects()]);
    } catch (error) { status.textContent = error.message; }
  };
  $('#new-text-asset').onclick = () => $('#text-asset-form').classList.remove('hidden');
  $('#migrate-assets').onclick = async () => { const button=$('#migrate-assets');button.disabled=true;button.textContent='正在整理…';try{const job=await submitTrainingJob('workbench_migrate',{});while(true){await new Promise(resolve=>setTimeout(resolve,700));const state=await api(`/api/jobs/${job.id}`);if(TERMINAL.has(state.status)){if(state.status!=='complete')throw new Error(state.error||'整理失败');break;}}await loadAssets();button.textContent='整理完成';}catch(error){alert(error.message);button.textContent='重新整理';}finally{button.disabled=false;} };
  $('#cancel-text-asset').onclick = () => $('#text-asset-form').classList.add('hidden');
  $('#text-asset-form').onsubmit = async event => {
    event.preventDefault(); const form = event.currentTarget, data = Object.fromEntries(new FormData(form)),targetProjectId=currentProjectId;
    if(form.inert)return;
    form.inert=true;
    let asset;
    try {
      asset=await api('/api/workbench/assets/text',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
      form.reset();form.classList.add('hidden');assetOffset=0;
      if(targetProjectId)await api(`/api/workbench/projects/${targetProjectId}/assets`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({asset_id:asset.id,revision_id:asset.current_revision_id,role:data.kind})});
    } catch(error){
      if(!asset){alert(error.message);return;}
      alert('素材已保存到资产库，但未加入项目。可在资产库重新加入。'+error.message);
    } finally {form.inert=false;}
    try {await Promise.all([loadAssets(),loadTrainingInputs(),loadProjects()]);}
    catch(error){alert('素材已保存，刷新失败。'+error.message);}
  };

  async function allAssets(kind,projectId='') {
    const values=[],seen=new Set();let offset=0,total=0;
    do{
      const scope=projectId?`&project_id=${encodeURIComponent(projectId)}`:'';
      const result=await api(`/api/workbench/assets?kind=${encodeURIComponent(kind)}${scope}&limit=500&offset=${offset}`);
      total=Number(result.total||0);
      for(const asset of result.assets||[]){const key=`${asset.id}:${asset.current_revision_id}`;if(!seen.has(key)){seen.add(key);values.push(asset);}}
      offset+=Number(result.assets?.length||0);
      if(!result.assets?.length)break;
    }while(offset<total);
    return values;
  }

  async function allTrainingRuns(trainingKind) {
    const values=[];let offset=0,total=0;
    do{
      const result=await api(`/api/workbench/training-runs?training_kind=${encodeURIComponent(trainingKind)}&limit=500&offset=${offset}`);
      total=Number(result.total||0);values.push(...(result.runs||[]));offset+=Number(result.runs?.length||0);
      if(!result.runs?.length)break;
    }while(offset<total);
    return values;
  }

  async function loadStyleModels() {
    const revision=++styleModelsLoadRevision;
    let models = [];
    try { models = (await allAssets('model')).filter(asset=>asset.metadata?.model_type==='yue2_ar_lora'); }
    catch(error){if(revision===styleModelsLoadRevision)showError($('#create-result'),new Error(`歌曲风格模型读取失败：${error.message}`));return;}
    if(revision!==styleModelsLoadRevision)return;
    $$('[data-style-model]').forEach(select => {
      const previous=select.dataset.pendingModelId||select.value; select.innerHTML='<option value="">不加载风格 LoRA</option>'+models.map(model=>`<option value="${model.id}" data-backbone="${escapeHtml(model.metadata?.yue2_model||'YuE2-3B')}">${escapeHtml(model.title)} · ${model.metadata?.yue2_model==='YuE2-RS-FTW-4.6B_v2'?'4.6B v2':'3B'} · ${Number(model.metadata?.selected_validation_step||model.metadata?.checkpoint_step||model.metadata?.completed_training_steps)||'?'} 步 · ${new Date(Number(model.created_at)*1000).toLocaleDateString('zh-CN')} · ${String(model.id).slice(0,6)} · 仅直接生成</option>`).join(''); select.value=previous;window.yue2Models?.matchStyle(select,!!select.dataset.pendingModelId);delete select.dataset.pendingModelId;
      select.onchange=()=>{ delete select.dataset.pendingModelId; window.yue2Models?.matchStyle(select); };
    });
  }

  function textOptions(values,label){return `<option value="">${label}</option>`+values.map(value=>`<option value="${value.current_revision_id}">${escapeHtml(value.title)} · ${String(value.id).slice(0,6)}</option>`).join('');}
  function trainingLyricsOptions(){return '<option value="__manual__">直接粘贴本曲歌词</option>'+textOptions(lyricsAssets,'使用公共歌词');}
  function trainingStyleOptions(){return '<option value="">使用公共曲风</option><option value="__manual__">手动填写本曲曲风</option>'+styleAssets.map(value=>`<option value="${value.current_revision_id}">使用曲风资产：${escapeHtml(value.title)} · ${String(value.id).slice(0,6)}</option>`).join('');}
  function trainingDraftKey(){return `training-draft:${String(currentProjectId||'__global__')}`;}
  function readTrainingAssetStates(){return Object.fromEntries($$('#training-assets [data-training-asset]').map(box=>{const id=box.dataset.trainingAsset;return[id,{checked:box.checked,expanded:$('[data-toggle-training-asset="'+id+'"]')?.getAttribute('aria-expanded')==='true',split:$(`[data-training-split="${id}"]`)?.value||'train',lyrics:$(`[data-training-lyrics="${id}"]`)?.value??'__manual__',lyricsText:$(`[data-training-lyrics-text="${id}"] textarea`)?.value||'',style:$(`[data-training-style="${id}"]`)?.value||'',styleText:$(`[data-training-style-text="${id}"] textarea`)?.value||'',instrumental:$(`[data-training-instrumental="${id}"]`)?.checked||false}];}));}
  function readTrainingDraft(){
    const key=trainingDraftKey();
    if(trainingDraftMemory.has(key))return trainingDraftMemory.get(key);
    try {
      const draft=JSON.parse(savedValue(key)||'{}');
      if(draft && typeof draft==='object' && !Array.isArray(draft)){
        if(!draft.assets || typeof draft.assets!=='object' || Array.isArray(draft.assets))draft.assets={};
        return draft;
      }
    } catch {}
    return {};
  }
  function storeTrainingDraft(draft){
    const key=trainingDraftKey(),encoded=JSON.stringify(draft);
    const written=savedValue(key,encoded)===encoded;
    if(written)trainingDraftMemory.delete(key);
    else trainingDraftMemory.set(key,draft);
    $('#training-draft-warning').classList.toggle('hidden',written);
  }
  function saveTrainingDraft(){
    const form=$('#training-form');if(!form)return;
    const values={};
    for(const field of form.elements)if(field.name&&field.type!=='file')values[field.name]=field.type==='checkbox'?field.checked:field.value;
    const previous=readTrainingDraft(),visible=renderedTrainingProjectId===currentProjectId?readTrainingAssetStates():{};
    storeTrainingDraft({form:values,preset:$('#training-preset').value,scale:$('#training-style-scale').value,assets:{...previous.assets,...visible}});
  }
  function restoreTrainingFormDraft(){const form=$('#training-form');if(!form)return;form.reset();const draft=readTrainingDraft();for(const field of form.elements)if(field.name&&draft.form?.[field.name]!==undefined){if(field.type==='checkbox')field.checked=Boolean(draft.form[field.name]);else field.value=draft.form[field.name];}if(draft.preset&&[...$('#training-preset').options].some(option=>option.value===draft.preset))$('#training-preset').value=draft.preset;if(draft.scale!==undefined)$('#training-style-scale').value=draft.scale;$('#training-style-scale-value').textContent=Number($('#training-style-scale').value).toFixed(2);
    trainingInputsLoadRevision++;
    renderedTrainingProjectId=null;trainingInputReady=false;
    trainingAssets=[];lyricsAssets=[];styleAssets=[];
    $('#training-assets').replaceChildren();
    $('#training-assets-scope').textContent='正在读取当前项目的训练素材…';
    $('#training-assets-pagination').classList.add('hidden');
    $('#training-select-all').disabled=true;
    $('#training-draft-warning').classList.toggle('hidden',!trainingDraftMemory.has(trainingDraftKey()));
    $('#training-form-status').textContent=trainingFormHint;
    $('#training-form-status').dataset.state='';
    $('#training-result').replaceChildren();
  }
  function updateTrainingLyricsControl(id){const source=$(`[data-training-lyrics="${id}"]`),manual=$(`[data-training-lyrics-text="${id}"]`),instrumental=$(`[data-training-instrumental="${id}"]`)?.checked;source.disabled=instrumental;manual.classList.toggle('hidden',instrumental||source.value!=='__manual__');}
  function updateTrainingStyleControl(id){const source=$(`[data-training-style="${id}"]`),manual=$(`[data-training-style-text="${id}"]`);manual.classList.toggle('hidden',source.value!=='__manual__');}
  function renderTrainingAssets() {
    const list = $('#training-assets'); if (!list) return;
    const retained=new Map(Object.entries(readTrainingDraft().assets||{}));
    const project=projects.find(item=>item.id===currentProjectId);
    $('#training-assets-scope').textContent=currentProjectId?`当前项目“${project?.title||'未命名项目'}”：这里只显示已加入该项目的歌曲。至少选择两首不同歌曲，一首用于训练，一首用于验证；同一首歌的衍生片段不会跨集合。`:'训练素材按歌曲项目管理。请先选择或新建项目，再加入至少两首不同歌曲。';
    const pageCount=Math.max(1,Math.ceil(trainingAssets.length/trainingAssetPageSize));trainingAssetPage=Math.min(trainingAssetPage,pageCount-1);const visibleAssets=trainingAssets.slice(trainingAssetPage*trainingAssetPageSize,(trainingAssetPage+1)*trainingAssetPageSize);
    list.innerHTML = trainingAssets.length ? visibleAssets.map(asset => `<div class="training-asset"><div class="training-asset-head"><input type="checkbox" data-training-asset="${asset.id}" aria-label="选择 ${escapeHtml(asset.title)}"><span><b title="${escapeHtml(asset.title)}">${escapeHtml(asset.title)}</b><small>${kindNames[asset.kind]} · ${Number(asset.metadata.duration).toFixed(1)} 秒</small></span><select data-training-split="${asset.id}" aria-label="${escapeHtml(asset.title)} 的数据集"><option value="train">训练集</option><option value="validation">验证集</option></select><button class="ghost compact" type="button" data-toggle-training-asset="${asset.id}" aria-label="设置「${escapeHtml(asset.title)}」的歌词与曲风" aria-expanded="false">设置歌词与曲风</button></div><div class="training-asset-body hidden" data-training-asset-body="${asset.id}"><div class="training-asset-audio" data-training-audio="${asset.id}"></div><div class="training-asset-options"><label>这首歌的歌词来源<select data-training-lyrics="${asset.id}">${trainingLyricsOptions()}</select></label><label>这首歌的曲风<select data-training-style="${asset.id}">${trainingStyleOptions()}</select></label><label class="check"><input type="checkbox" data-training-instrumental="${asset.id}">纯器乐</label><label class="training-lyrics-text" data-training-lyrics-text="${asset.id}">粘贴“${escapeHtml(asset.title)}”的完整歌词<textarea rows="5" placeholder="按 [Verse] / [Chorus] 分段，填写与这首音频对应的歌词"></textarea></label><label class="training-style-text" data-training-style-text="${asset.id}">填写“${escapeHtml(asset.title)}”的曲风<textarea rows="4" maxlength="20000" placeholder="例如：warm acoustic folk, female vocal, slow tempo, guitar and strings"></textarea></label></div></div></div>`).join('') : `<div class="empty-state"><i class="bi bi-music-note-list"></i><b>${currentProjectId?'当前项目还没有可训练的歌曲':'尚未选择歌曲项目'}</b><p>${currentProjectId?'请把至少两首不同且不少于 5 秒的歌曲或作品加入当前项目；人声、伴奏和参考音色不会出现在这里。':'先到歌曲项目选择或新建项目，再添加训练歌曲。'}</p><div class="toolbar"><button class="primary compact" type="button" data-open-training-assets>${currentProjectId?'去资产库选择歌曲':'去选择歌曲项目'}</button>${currentProjectId?'<button class="ghost compact" type="button" data-import-training-song>直接导入歌曲</button>':''}</div></div>`;
    for(const asset of visibleAssets){
      const id=asset.id,state=retained.get(id);
      if(!state||typeof state!=='object')continue;
      const field=name=>document.querySelector('[data-training-'+name+'="'+id+'"]');
      field('asset').checked=!!state.checked;
      field('split').value=state.split==='validation'?'validation':'train';
      for(const name of ['lyrics','style']){
        const source=field(name), value=state[name];
        if(typeof value==='string'){
          if(![...source.options].some(option=>option.value===value)){
            const missing=new Option('原资产版本不可用，请重新选择',value);
            missing.disabled=true;source.add(missing);
          }
          source.value=value;
        }
        field(name+'-text').querySelector('textarea').value=state[name+'Text']??'';
      }
      field('instrumental').checked=!!state.instrumental;
      if(state.expanded){
        const toggle=$('[data-toggle-training-asset="'+id+'"]');
        toggle.setAttribute('aria-expanded','true');
        toggle.textContent='收起设置';
        toggle.setAttribute('aria-label','收起「'+asset.title+'」的歌词与曲风');
        field('asset-body').classList.remove('hidden');
      }
    }
    for(const asset of visibleAssets){const audio=document.createElement('audio');audio.controls=true;audio.preload='metadata';audio.src=studioPreviewUrl(contentUrl(asset));audio.setAttribute('aria-label',`训练前试听 ${asset.title}`);$(`[data-training-audio="${asset.id}"]`).append(audio);$(`[data-training-lyrics="${asset.id}"]`).onchange=()=>{updateTrainingLyricsControl(asset.id);saveTrainingDraft();};$(`[data-training-style="${asset.id}"]`).onchange=()=>{updateTrainingStyleControl(asset.id);saveTrainingDraft();};$(`[data-training-instrumental="${asset.id}"]`).onchange=()=>{updateTrainingLyricsControl(asset.id);saveTrainingDraft();};const toggle=$(`[data-toggle-training-asset="${asset.id}"]`),body=$(`[data-training-asset-body="${asset.id}"]`);toggle.onclick=()=>{const expanded=toggle.getAttribute('aria-expanded')==='true';toggle.setAttribute('aria-expanded',String(!expanded));toggle.textContent=expanded?'设置歌词与曲风':'收起设置';toggle.setAttribute('aria-label',`${expanded?'设置':'收起'}「${asset.title}」的歌词与曲风`);body.classList.toggle('hidden',expanded);saveTrainingDraft();};updateTrainingLyricsControl(asset.id);updateTrainingStyleControl(asset.id);}
    const pagination=$('#training-assets-pagination');pagination.classList.toggle('hidden',trainingAssets.length<=trainingAssetPageSize);$('#training-assets-page-status').textContent=`第 ${trainingAssetPage+1} / ${pageCount} 页 · 共 ${trainingAssets.length} 首`;$('#training-assets-prev').disabled=trainingAssetPage===0;$('#training-assets-next').disabled=trainingAssetPage>=pageCount-1;
    renderedTrainingProjectId=currentProjectId;
    $('#training-select-all').disabled=!trainingAssets.length;
    trainingInputReady=true;
    list.querySelector('[data-open-training-assets]')?.addEventListener('click',()=>currentProjectId?openTrainingAssetLibrary(false):($('.tab[data-tab="project"]').click(),$('#workbench-project-select').focus()));
    list.querySelector('[data-import-training-song]')?.addEventListener('click',()=>openTrainingAssetLibrary(true));
  }
  async function loadTrainingInputs(){const revision=++trainingInputsLoadRevision,projectId=currentProjectId;try{if(!projectId){trainingAssets=[];lyricsAssets=[];styleAssets=[];renderTrainingAssets();return;}const [songs,works,lyrics,styles]=await Promise.all(['song','work','lyrics','style'].map(kind=>allAssets(kind,projectId)));if(revision!==trainingInputsLoadRevision||projectId!==currentProjectId)return;trainingAssets=[...songs,...works].filter(canTrainSong);lyricsAssets=lyrics;styleAssets=styles;renderTrainingAssets();}catch(error){if(revision===trainingInputsLoadRevision&&projectId===currentProjectId){
        trainingInputReady=false;
        trainingAssets=[];lyricsAssets=[];styleAssets=[];
        $('#training-select-all').disabled=true;
        $('#training-assets-pagination').classList.add('hidden');
        showError($('#training-assets'),error);
      }}}
  function openTrainingAssetLibrary(importNow=false){
    if(!currentProjectId){$('.tab[data-tab="project"]').click();$('#workbench-project-select').focus();return;}
    trainingAssetGuidance=true;$('#asset-training-guidance').classList.remove('hidden');
    const project=projects.find(item=>item.id===currentProjectId);$('#asset-training-guidance-copy').textContent=`当前项目：${project?.title||'未命名项目'}。曲风训练仅支持不少于 5 秒的歌曲或作品。点击“加入当前项目供训练”后，合适的素材会标为“训练可用”。`;
    $('#asset-status').value='active';selectedAssets.clear();$('#asset-kind').value='';$('#asset-query').value='';assetOffset=0;$('.tab[data-tab="assets"]').click();loadAssets();
    if(importNow){$('#asset-import-kind').value='song';$('#asset-upload').click();}
  }
  $('#training-add-songs').onclick=()=>openTrainingAssetLibrary(false);
  $('#asset-training-back').onclick=async()=>{trainingAssetGuidance=false;$('#asset-training-guidance').classList.add('hidden');await loadTrainingInputs();$('.tab[data-tab="training"]').click();};
  function trainingPage(page){
    saveTrainingDraft();
    trainingAssetPage=page;
    renderTrainingAssets();
    $('#training-assets').scrollTop=0;
  }
  $('#training-assets-prev').onclick=()=>{if(trainingAssetPage>0)trainingPage(trainingAssetPage-1);};
  $('#training-assets-next').onclick=()=>{if((trainingAssetPage+1)*trainingAssetPageSize<trainingAssets.length)trainingPage(trainingAssetPage+1);};
  $('#training-select-all').onclick=()=>{
    if(!trainingInputReady||!trainingAssets.length)return;
    saveTrainingDraft();
    const draft=readTrainingDraft(),states={...draft.assets};
    for(const {id} of trainingAssets){
      states[id]={split:'train',lyrics:'__manual__',style:'',...states[id],checked:true};
    }
    if(trainingAssets.length>1&&!trainingAssets.some(asset=>states[asset.id].split==='validation')){
      states[trainingAssets.at(-1).id].split='validation';
    }
    storeTrainingDraft({...draft,assets:states});
    renderTrainingAssets();
  };
  $('#training-style-scale').oninput = event => {$('#training-style-scale-value').textContent=Number(event.target.value).toFixed(2);saveTrainingDraft();};
  $('#training-form').addEventListener('input',event=>{
    if(['steps','rank','learning_rate','gradient_accumulation'].includes(event.target.name))$('#training-preset').value='custom';
    saveTrainingDraft();
  });
  $('#training-assets').addEventListener('input',saveTrainingDraft);
  function drawChart(history=[]) {
    const canvas=$('#training-chart'), context=canvas.getContext('2d'), width=canvas.width,height=canvas.height;
    context.clearRect(0,0,width,height); context.strokeStyle='#e3e8f0'; context.lineWidth=1;
    for(let i=1;i<4;i++){const y=i*height/4;context.beginPath();context.moveTo(0,y);context.lineTo(width,y);context.stroke();}
    const numeric=value=>value==null||value===''?NaN:Number(value);
    const points=history.filter(item=>Number.isFinite(numeric(item.train_loss))); if(points.length<2)return;
    let min=Infinity,max=-Infinity;
    for(const point of points){
      for(const value of [numeric(point.train_loss),numeric(point.validation_loss)]){
        if(Number.isFinite(value)){min=Math.min(min,value);max=Math.max(max,value);}
      }
    }
    const span=Math.max(.001,max-min);
    const plot=(key,color)=>{context.strokeStyle=color;context.lineWidth=2;context.beginPath();let started=false;points.forEach((item,index)=>{const value=numeric(item[key]);if(!Number.isFinite(value))return;const x=index/(points.length-1)*width,y=height-10-(value-min)/span*(height-20);if(!started){context.moveTo(x,y);started=true}else context.lineTo(x,y)});context.stroke();};
    plot('train_loss','#c74280');plot('validation_loss','#597dff');
  }
  function setTrainingStage(index) {
    $$('.training-stage span').forEach((item, position) => {
      item.classList.toggle('done', position < index);
      item.classList.toggle('active', position === index);
    });
  }
  function updateTrainingJob(job, runId = '', channel = 'training') {
    if(!job || (runId && currentRun?.id !== runId))return;
    if(channel==='training' && job.kind==='yue2_train' && !TERMINAL.has(job.status))$('#start-training').disabled=true;
    if(channel==='preview'){
      setTrainingStage(4);
      if(!TERMINAL.has(job.status))$('#training-result').innerHTML='<article class="result-card"><b>正在生成检查点短试听</b><p class="meta">训练任务保持原状态；试听完成后会在这里直接显示播放器。</p></article>';
      if(job.status==='complete'){const result=job.result||{},previewScale=Number(result.style_model_scale),hasScale=Number.isFinite(previewScale)&&previewScale>=0&&previewScale<=2,modelId=result.model_asset_id||'',disabled=modelId?'':' disabled',relative=relativeAudio(job,result.audio||result.candidates?.[0]?.audio),playerMarkup=relative?`<audio controls preload="metadata" aria-label="YuE2 检查点短试听" src="${audioUrl(job.id,relative)}"></audio><a class="ghost compact" href="${audioUrl(job.id,relative)}" download>下载试听</a>`:'<p class="meta">试听任务已完成，请到历史任务查看输出。</p>';$('#training-result').innerHTML=`<article class="result-card training-preview-result"><b>检查点试听已生成</b><p class="meta">${Number(result.preview_step)?'第 '+Number(result.preview_step)+' 步 · ':''}${hasScale?'强度 '+previewScale.toFixed(2)+' · ':''}${result.truncated?.semantic?'已达到试听上限，可延长试听。':'可发送到歌曲创作。'}</p>${playerMarkup}<div class="toolbar"><button class="primary" data-preview-scale="${hasScale?previewScale:''}" data-use-trained-model="${escapeHtml(modelId)}"${disabled}>发送到歌曲创作</button><button class="ghost" data-preview-training>重新生成试听</button></div></article>`;}
      if(job.status==='failed'||job.status==='cancelled')showError($('#training-result'),new Error(job.error||stageLabel(job.status)));
      return;
    }
    if(channel==='auxiliary'){
      if(job.kind==='yue2_training_assets'&&!TERMINAL.has(job.status))$('#training-result').innerHTML='<article class="result-card"><b>正在安装训练资源</b><p class="meta">完成后会自动重新检查。</p></article>';
      if(job.status==='failed'||job.status==='cancelled')showError($('#training-result'),new Error(job.error||stageLabel(job.status)));
      return;
    }
    const completed=Number(job.completed ?? job.result?.step ?? 0), total=Number(job.total || currentRun?.config?.steps || 0);
    $('#training-step').textContent=`${completed} / ${total} 步`; $('#training-progress-bar').style.width=`${total?Math.min(100,completed/total*100):0}%`;
    const metric=value=>value!==null&&value!==undefined&&Number.isFinite(Number(value))?Number(value).toFixed(3):'—';
    $('#training-loss').textContent=metric(job.train_loss); $('#training-val-loss').textContent=metric(job.validation_loss);
    const history=job.history || job.result?.history || currentRun?.config?.history || []; drawChart(history);
    $('#training-run-state').textContent=stageLabel(job.stage || job.status); $('#training-pause').classList.toggle('hidden',!(job.kind==='yue2_train' && job.status==='running')); $('#training-resume').classList.toggle('hidden',job.status!=='paused');
    if(job.kind==='yue2_prepare') {
      setTrainingStage(job.status==='complete'?3:2);
      const button=$('#create-training-run'),status=$('#training-form-status');
      button.disabled=!TERMINAL.has(job.status);button.textContent=!TERMINAL.has(job.status)?'正在后台预处理…':'创建新的快照并预处理';
      status.dataset.state=job.status==='failed'||job.status==='cancelled'?'error':job.status==='complete'?'':'busy';
      status.textContent=job.status==='complete'?'预处理完成。现在可以点击“开始训练”。':job.status==='failed'||job.status==='cancelled'?(job.error||stageLabel(job.status)):'快照已创建，后台正在预处理；可以在页面顶部查看实时进度。';
    }
    if(job.kind==='yue2_train') setTrainingStage(job.status==='complete'?4:3);
    if(job.status==='complete'&&job.kind==='yue2_prepare') $('#start-training').disabled=false;
    if(job.status==='complete'&&job.kind==='yue2_train') { const modelId=job.result?.model_asset_id||job.result?.model_asset?.id||currentRun?.model_asset_id||'',disabled=modelId?'':' disabled';$('#training-result').innerHTML=`<article class="result-card"><b>歌曲风格模型已保存到资产库</b><p class="meta">${(job.result?.yue2_model||job.yue2_model||currentRun?.config?.yue2_model)==='YuE2-RS-FTW-4.6B_v2'?'4.6B v2 使用内置声学层。':'3B 配套使用 v4 声学权重。'}${job.result?.selected_step?'已导出第 '+Number(job.result.selected_step)+' 步。':''}用相同的歌词和种子对照试听。强度设为 0 可听底模原声。</p><div class="toolbar"><button class="primary" data-preview-training>试听所选检查点</button><button class="ghost" data-use-trained-model="${escapeHtml(modelId)}"${disabled}>发送到歌曲创作</button></div></article>`;}
    if(job.status==='failed'||job.status==='cancelled') showError($('#training-result'),new Error(job.error||stageLabel(job.status)));
  }
  function clearTrainingChannel(channel, jobId) {
    if(channel==='preview'&&trainingPreviewJobId===jobId){trainingPreviewJobId='';trainingPreviewRunId='';savedValue('training-preview-job','');savedValue('training-preview-run','');}
    if(channel==='auxiliary'&&auxiliaryTrainingJobId===jobId)auxiliaryTrainingJobId='';
    if(channel==='training'){for(const[runId,value]of trainingJobsByRun)if(value===jobId)trainingJobsByRun.delete(runId);if(trainingJobId===jobId){trainingJobId='';savedValue('training-job','');}}
  }
  async function pollTrainingJob(jobId = trainingJobId, runId = currentRun?.id || '', channel = 'training') {
    if(!jobId||pollingTrainingJobs.has(jobId))return; pollingTrainingJobs.add(jobId);
    try{
      const job=await api('/api/jobs/'+jobId);
      if(channel==='training' && trainingJobsByRun.get(runId)!==jobId)return;
      updateTrainingJob(job,runId,channel);
      if(TERMINAL.has(job.status)){
        if(job.status!=='paused')clearTrainingChannel(channel,jobId);
        else if(currentRun?.id===runId && currentRun.state==='paused')return;
        if(!runId||currentRun?.id===runId){
          await Promise.all([loadRuns(),loadAssets(),checkTrainingResources()]);
        }
      }
    }catch(error){
      if(error.status===404)clearTrainingChannel(channel,jobId);
      if(!runId||currentRun?.id===runId){
        if(channel==='training')$('#training-run-state').textContent=error.status===404?'记录已失效':'连接中断';
        showError($('#training-result'),new Error(error.status===404?'此任务已不存在，请刷新训练记录。':'训练状态刷新失败，将自动重试。'+error.message));
      }
    }finally{pollingTrainingJobs.delete(jobId);refreshTrainingControls();}
  }
  async function submitTrainingJob(kind,request){const runId=String(request.run_id||''),channel=kind==='yue2_preview'?'preview':['yue2_prepare','yue2_train'].includes(kind)?'training':'auxiliary',job=await api('/api/jobs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({kind,request,source:'webui',client_request_id:crypto.randomUUID(),result_panel:'training'})});if(channel==='preview'){trainingPreviewJobId=job.id;trainingPreviewRunId=runId;savedValue('training-preview-job',job.id);savedValue('training-preview-run',runId);}else if(channel==='training'){trainingJobsByRun.set(runId,job.id);if(currentRun?.id===runId){trainingJobId=job.id;savedValue('training-job',job.id);}}else auxiliaryTrainingJobId=job.id;updateTrainingJob(job,runId,channel);return job;}
  let checkpointRevision=0, checkpointReady=false, previewSubmitting=false;
  const runActions=new Set();
  function refreshTrainingControls(){
    const run=currentRun;
    $('#start-training').disabled=!run?.config?.prepared||!!run.config.cleanup_pending||
      !['draft','failed','cancelled'].includes(run.state)||runActions.has(run.id)||!!trainingJobsByRun.get(run.id);
    const previewDisabled=!checkpointReady||previewSubmitting||!!trainingPreviewJobId||!!run?.config?.cleanup_pending;
    $('#training-preview-checkpoint').disabled=previewDisabled;
    $$('#training [data-preview-training]').forEach(button=>button.disabled=previewDisabled);
    for(const id of ['training-pause','training-resume'])$('#'+id).disabled=!trainingJobId||runActions.has(run?.id);
  }
  async function loadRunCheckpoints(runId){
    const revision=++checkpointRevision,select=$('#training-checkpoint-select');
    if(select.dataset.runId!==runId || select.dataset.state!==currentRun?.state)delete select.dataset.lastStep;
    select.dataset.state=currentRun?.state||'';
    select.onchange=()=>{select.dataset.lastStep=select.value;};
    select.dataset.runId=runId;
    select.disabled=true;
    select.removeAttribute('title');
    checkpointReady=false;refreshTrainingControls();
    select.replaceChildren(new Option(runId?'正在读取检查点…':'尚无检查点',''));
    if(!runId)return;
    try{
      const {checkpoints}=await api('/api/workbench/training-runs/'+encodeURIComponent(runId)+'/checkpoints');
      if(revision!==checkpointRevision||currentRun?.id!==runId)return;
      select.replaceChildren(...checkpoints.map(item=>new Option('第 '+item.step+' 步'+(item.current?(currentRun.state==='complete'?' · 已导出':' · 当前'):''),String(item.step))));
      if(!checkpoints.length)select.add(new Option(currentRun.model_asset_id?'使用已保存的模型':'尚无检查点',''));
      else select.value=String((checkpoints.find(item=>String(item.step)===select.dataset.lastStep)||
                              checkpoints.find(item=>item.current)||checkpoints[0]).step);
      select.disabled=!checkpoints.length;
      checkpointReady=!!(checkpoints.length||currentRun.model_asset_id);
    }catch(error){
      if(revision!==checkpointRevision||currentRun?.id!==runId)return;
      select.replaceChildren(new Option('检查点读取失败，请刷新',''));
      select.title=error.message;
    }finally{if(revision===checkpointRevision)refreshTrainingControls();}
  }
  function trainingModelCard(run, model){
    const meta=model.metadata||{},history=run.config?.history||[],selectedStep=Number(meta.selected_validation_step??run.config?.selected_step??0),selectedPoint=history.find(item=>Number(item.step)===selectedStep)||history.at(-1)||{},metric=value=>value!==null&&value!==undefined&&Number.isFinite(Number(value))?Number(value).toFixed(3):'—';
    const filename=(String(model.title||'YuE2-style-model').replace(/[<>:"/\\|?*\x00-\x1f]+/g,'_').trim()||'YuE2-style-model')+'.safetensors';
    return `<article class="training-model-card"><h4><i class="bi bi-gpu-card" aria-hidden="true"></i> ${escapeHtml(model.title)}</h4><p class="meta">${new Date(Number(run.created_at)*1000).toLocaleString('zh-CN',{hour12:false})} · 记录 ${escapeHtml(String(run.id).slice(0,8))} · 模型已保存</p><div class="training-model-grid"><span><small>完成训练</small><b>${Number(meta.completed_training_steps??run.config?.completed_training_steps??run.config?.steps??0)} 步</b></span><span><small>采用检查点</small><b>第 ${selectedStep||'—'} 步</b></span><span><small>训练损失</small><b>${metric(selectedPoint.train_loss)}</b></span><span><small>验证损失</small><b>${metric(meta.selected_validation_loss??selectedPoint.validation_loss)}</b></span><span><small>LoRA 容量等级</small><b>${Number(meta.rank??run.config?.rank??0)||'—'}</b></span><span><small>模型大小</small><b>${(Number(model.size)/1048576).toFixed(1)} MB</b></span><span><small>生成模式</small><b>直接生成</b></span><span><small>强度建议</small><b>从 0.2–0.4 试听</b></span></div><p class="meta">模型文件位置（资产库内部使用哈希名，下载文件会使用 .safetensors）</p><div class="training-model-path">${escapeHtml(model.path)}</div><div class="toolbar training-model-actions"><button class="primary" data-use-trained-model="${escapeHtml(model.id)}" aria-label="使用「${escapeHtml(model.title)}」创作歌曲">用于歌曲创作</button><a class="ghost" href="/api/workbench/assets/${encodeURIComponent(model.id)}/content?revision_id=${encodeURIComponent(model.revision_id)}" download="${escapeHtml(filename)}" aria-label="下载模型「${escapeHtml(model.title)}」">下载模型</a><button class="ghost" type="button" data-open-trained-model="${escapeHtml(run.id)}" aria-label="打开「${escapeHtml(model.title)}」所在文件夹">打开文件夹</button><button class="ghost" type="button" data-copy-trained-model-path="${escapeHtml(model.path||'')}" aria-label="复制「${escapeHtml(model.title)}」的文件位置">复制位置</button></div></article>`;
  }
  async function renderTrainingModels(){
    const revision=++trainingModelRenderRevision,panel=$('#training-model-manager'),completedRuns=trainingRuns.filter(run=>run.model_asset_id),total=completedRuns.length,pages=Math.max(1,Math.ceil(total/trainingModelPageSize));
    trainingModelPage=Math.min(Math.max(0,trainingModelPage),pages-1);
    $('#training-model-count').textContent=`${total} 个`;
    $('#training-model-page-status').textContent=`第 ${trainingModelPage+1} / ${pages} 页 · ${total} 个`;
    $('#training-model-prev').disabled=trainingModelPage===0;
    $('#training-model-next').disabled=trainingModelPage+1>=pages;
    if(!total){panel.innerHTML='<div class="empty-state"><i class="bi bi-gpu-card"></i><b>还没有训练完成的模型</b><p>模型训练完成后会自动出现在这里。</p></div>';return;}
    if(!panel.querySelector('.training-model-card'))panel.innerHTML='<p class="meta">正在读取训练模型信息…</p>';
    const pageRuns=completedRuns.slice(trainingModelPage*trainingModelPageSize,(trainingModelPage+1)*trainingModelPageSize);
    const results=await Promise.allSettled(pageRuns.map(run=>api(`/api/workbench/training-runs/${encodeURIComponent(run.id)}/artifacts`)));
    if(revision!==trainingModelRenderRevision)return;
    panel.innerHTML=results.map((result,index)=>result.status==='fulfilled'&&result.value.model?trainingModelCard(pageRuns[index],result.value.model):`<article class="training-model-card failure-card"><b>${escapeHtml(pageRuns[index].title)}</b><p>${escapeHtml(result.status==='rejected'?(result.reason?.message||String(result.reason)):'模型文件不存在')}</p></article>`).join('');
  }
  let displayedRunId='';
  function renderRun(){
    if(displayedRunId!==(currentRun?.id||'')){
      displayedRunId=currentRun?.id||'';
      $('#training-result').replaceChildren();
      if(!creatingTrainingRun){
        $('#training-form-status').textContent=trainingFormHint;
        $('#training-form-status').dataset.state='';
      }
    }
    const select=$('#training-run-select');select.innerHTML=trainingRuns.length?trainingRuns.map(run=>`<option value="${run.id}">${escapeHtml(run.title)} · ${run.config?.yue2_model==='YuE2-RS-FTW-4.6B_v2'?'4.6B v2':'3B'} · ${stageLabel(run.state)} · ${Number(run.config?.completed_training_steps??run.config?.steps)||'?'} 步 · ${new Date(Number(run.created_at)*1000).toLocaleDateString('zh-CN')} · ${String(run.id).slice(0,6)}</option>`).join(''):'<option value="">尚无训练记录</option>';select.value=currentRun?.id||'';
    if(!currentRun){trainingJobId='';savedValue('training-job','');$('#training-run-title').textContent='尚未创建训练';$('#training-run-state').textContent='待设置';$('#start-training').disabled=true;$('#create-training-run').disabled=creatingTrainingRun;$('#create-training-run').textContent='创建快照并预处理';$('#training-preview-checkpoint').classList.add('hidden');$('#training-pause').classList.add('hidden');$('#training-resume').classList.add('hidden');$('#training-step').textContent='0 / 0 步';$('#training-progress-bar').style.width='0%';
      $('#training-loss').textContent=$('#training-val-loss').textContent='—';
      drawChart([]);setTrainingStage(0);loadRunCheckpoints('');return;}
    savedValue('training-run',currentRun.id);$('#training-run-title').textContent=currentRun.title;$('#start-training').disabled=!currentRun.config?.prepared;$('#training-run-state').textContent=stageLabel(currentRun.state);const preparing=currentRun.state==='preparing';$('#create-training-run').disabled=preparing||creatingTrainingRun;$('#create-training-run').textContent=preparing?'正在后台预处理…':'创建新的快照并预处理';if(preparing){$('#training-form-status').dataset.state='busy';$('#training-form-status').textContent='快照已创建，后台正在预处理；可以在页面顶部查看实时进度。';}
    $('#start-training').disabled=!(currentRun.config?.prepared&&['draft','failed','cancelled'].includes(currentRun.state));
    if(currentRun.config?.cleanup_pending){
      $('#start-training').disabled=true;$('#training-run-state').textContent='待重试清理';
      $('#training-preview-checkpoint').classList.add('hidden');$('#training-pause').classList.add('hidden');$('#training-resume').classList.add('hidden');
      $('#training-step').textContent='缓存已部分清理';$('#training-loss').textContent='—';$('#training-val-loss').textContent='—';$('#training-progress-bar').style.width='0%';
      $('#training-form-status').dataset.state='error';$('#training-form-status').textContent='此记录已禁止继续训练，请在“清理训练记录与快照”中再次清理。';
      drawChart([]);loadRunCheckpoints('');return;
    }
    // Training records are shared across projects. Keep the project's form draft independent.
    const history=currentRun.config?.history||[],last=history.at(-1),metric=value=>value!==null&&value!==undefined&&Number.isFinite(Number(value))?Number(value).toFixed(3):'—';$('#training-step').textContent=`${Number(last?.step||0)} / ${Number(currentRun.config?.steps||0)} 步`;$('#training-progress-bar').style.width=`${currentRun.config?.steps?Math.min(100,Number(last?.step||0)/Number(currentRun.config.steps)*100):0}%`;$('#training-loss').textContent=metric(last?.train_loss);$('#training-val-loss').textContent=metric(last?.validation_loss);setTrainingStage(currentRun.state==='complete'?4:currentRun.config?.prepared?3:currentRun.state==='preparing'?2:1);$('#training-preview-checkpoint').classList.toggle('hidden',!currentRun.model_asset_id&&!currentRun.config?.last_checkpoint);const mappedJob=trainingJobsByRun.get(currentRun.id)||'',linkedJob=mappedJob||(['preparing','running','paused'].includes(currentRun.state)?currentRun.current_job_id||'':'');if(linkedJob)trainingJobsByRun.set(currentRun.id,linkedJob);trainingJobId=linkedJob;savedValue('training-job',linkedJob);$('#training-pause').classList.toggle('hidden',currentRun.state!=='running');$('#training-resume').classList.toggle('hidden',currentRun.state!=='paused');drawChart(history);loadRunCheckpoints(currentRun.id);
  }
  async function loadRuns(){const revision=++trainingRunsLoadRevision;try{const runs=await allTrainingRuns('yue2_style');if(revision!==trainingRunsLoadRevision)return;trainingRuns=runs;const saved=savedValue('training-run');currentRun=trainingRuns.find(run=>run.id===saved)||trainingRuns[0]||null;renderRun();await renderTrainingModels();}catch(error){if(revision===trainingRunsLoadRevision)showError($('#training-result'),error);}}
  $('#training-model-prev').onclick=()=>{if(trainingModelPage>0){trainingModelPage--;renderTrainingModels();}};
  $('#training-model-next').onclick=()=>{if((trainingModelPage+1)*trainingModelPageSize<trainingRuns.filter(run=>run.model_asset_id).length){trainingModelPage++;renderTrainingModels();}};
  $('#training-run-select').onchange=event=>{currentRun=trainingRuns.find(run=>run.id===event.target.value)||null;renderRun();};
  async function checkTrainingResources(){const card=$('#training-resource-card'),button=$('#install-training-resources');delete button.dataset.retry;button.disabled=true;button.classList.add('hidden');card.querySelector('b').textContent='正在检查可选训练资源';try{const health=await api('/api/health'),ready=health.ready?.training_resources?.ready;card.classList.toggle('ready',!!ready);card.querySelector('b').textContent=ready?'YuE2 训练资源已就绪':'需要安装 YuE2 训练资源';button.classList.toggle('hidden',!!ready);button.disabled=!!ready;button.textContent='安装训练资源';}catch(error){card.classList.remove('ready');card.querySelector('b').textContent='训练资源状态读取失败';button.classList.remove('hidden');button.disabled=false;button.textContent='重试检查';button.dataset.retry='1';}}
  $('#install-training-resources').onclick=async()=>{const button=$('#install-training-resources');if(button.dataset.retry){delete button.dataset.retry;return checkTrainingResources();}button.disabled=true;button.textContent='正在提交安装…';try{await submitTrainingJob('yue2_training_assets',{});}catch(error){showError($('#training-result'),error);button.disabled=false;button.textContent='重新安装';}};
  function trainingFieldError(field,message){
    const details=field?.closest('details');
    if(details)details.open=true;
    if(field){
      field.scrollIntoView({block:'center'});
      field.focus({preventScroll:true});
    }
    const error=new Error(message);
    error.field=field;
    throw error;
  }
  function trainingSongError(asset,key,message){
    const page=Math.floor(trainingAssets.indexOf(asset)/trainingAssetPageSize);
    if(page!==trainingAssetPage)trainingPage(page);
    const toggle=$('[data-toggle-training-asset="'+asset.id+'"]');
    if(toggle.getAttribute('aria-expanded')!=='true')toggle.click();
    const field=$('[data-training-'+key+'="'+asset.id+'"]');
    trainingFieldError(field.querySelector('textarea')||field,'“'+asset.title+'”'+message);
  }
  $('#training-form').onsubmit=async event=>{
    event.preventDefault();const button=$('#create-training-run'),status=$('#training-form-status');
    if(button.disabled||creatingTrainingRun||projectBusy)return;
    $('#training-assets').querySelectorAll('.training-form-status').forEach(el=>el.remove());
    creatingTrainingRun=true;
    let locked=false;
    $('#training-result').querySelector('.failure-card')?.remove();
    button.disabled=true;button.textContent='正在检查并创建…';status.dataset.state='busy';status.textContent='正在检查歌曲、歌词、数据集划分和使用授权。';
    try{
      if(!currentProjectId)throw new Error('请先选择歌曲项目');
      if(!trainingInputReady||renderedTrainingProjectId!==currentProjectId)throw new Error('训练素材尚未就绪，请刷新后重试。');
      saveTrainingDraft();const assetStates=readTrainingDraft().assets||{};
      const selectedAssets=trainingAssets.filter(asset=>assetStates[asset.id]?.checked);
      if(selectedAssets.length<2)throw new Error('请至少选择两首不同歌曲，并留一首作为验证集');
      const duplicateAudio=new Map();
      for(const asset of selectedAssets){
        const split=assetStates[asset.id].split,previous=duplicateAudio.get(asset.blob_sha256);
        if(previous&&previous.split!==split)throw new Error(`“${previous.asset.title}”与“${asset.title}”是同一音频的重复导入，不能分别作为训练集和验证集；请换一首真正不同的歌曲`);
        duplicateAudio.set(asset.blob_sha256,{asset,split});
      }
      const form=Object.fromEntries(new FormData(event.currentTarget));
      const fields=event.currentTarget.elements;
      if(!form.title.trim())trainingFieldError(fields.title,'请填写训练名称');
      if(!form.style.trim())trainingFieldError(fields.style,'请填写公共曲风，例如乐器、节奏、演唱与编排风格');
      for(const [key,label] of [['steps','训练步数'],['gradient_accumulation','梯度累积'],['learning_rate','学习率']]){
        if(!fields[key].validity.valid)trainingFieldError(fields[key],label+'无效。'+fields[key].validationMessage);
      }
      if(form.rights_confirmed!=='on')trainingFieldError(fields.rights_confirmed,'请先勾选“我确认有权使用所选音乐进行模型训练”');
      const items=selectedAssets.map(asset=>{
        const state=assetStates[asset.id],instrumental=Boolean(state.instrumental);
        const lyricsChoice=instrumental?'':state.lyrics??'__manual__',styleChoice=state.style||'';
        const manualLyrics=lyricsChoice==='__manual__'?String(state.lyricsText||'').trim():'';
        const lyricsRevision=lyricsChoice==='__manual__'?'':lyricsChoice;
        const manualStyle=styleChoice==='__manual__'?String(state.styleText||'').trim():'';
        const styleRevision=styleChoice==='__manual__'?'':styleChoice;
        if(lyricsRevision&&!lyricsAssets.some(x=>x.current_revision_id===lyricsRevision))trainingSongError(asset,'lyrics','的歌词版本已不可用，请重新选择。');
        if(styleRevision&&!styleAssets.some(x=>x.current_revision_id===styleRevision))trainingSongError(asset,'style','的曲风版本已不可用，请重新选择。');
        if(lyricsChoice==='__manual__'&&!manualLyrics)trainingSongError(asset,'lyrics-text','缺少本曲歌词，请填写或明确标记为纯器乐。');
        if(!instrumental&&!lyricsChoice&&!form.lyrics.trim())trainingFieldError(fields.lyrics,'“'+asset.title+'”选择了公共歌词，请填写公共歌词或更改本曲设置。');
        if(styleChoice==='__manual__'&&!manualStyle)trainingSongError(asset,'style-text','缺少本曲曲风，请填写或选择使用公共曲风。');
        return{asset_id:asset.id,revision_id:asset.current_revision_id,start:0,end:Number(asset.metadata.duration),track_group_id:asset.metadata?.track_group_id||asset.blob_sha256,split:state.split,lyrics_revision_id:lyricsRevision||null,lyrics:manualLyrics,style_revision_id:styleRevision||null,style:manualStyle,instrumental};
      });
      if(!items.some(item=>item.split==='train')||!items.some(item=>item.split==='validation'))throw new Error('训练集和验证集都不能为空；请把至少一首歌改为验证集');
      setProjectBusy(true);locked=true;
      $('#training-run-select').disabled=true;
      status.textContent='检查通过，正在固定素材快照并启动后台预处理…';
      const snapshot=await api('/api/workbench/snapshots',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({title:`${form.title} · 固定素材`,training_kind:'yue2_style',items,options:{yue2_model:form.yue2_model,default_style:form.style,default_lyrics:form.lyrics||'',rights_confirmed:true,rights_statement:'用户确认有权使用所选音乐进行模型训练',rights_confirmed_at:new Date().toISOString()}})});
      const config={yue2_model:form.yue2_model,rank:Number(form.rank),steps:Number(form.steps),gradient_accumulation:Number(form.gradient_accumulation),learning_rate:Number(form.learning_rate),default_style:form.style,default_lyrics:form.lyrics||'',user_fraction:.7,warmup_steps:50,schedule_steps:Number(form.steps),validate_every:Math.min(100,Math.max(1,Math.ceil(Number(form.steps)/10))),save_every:100,seed:831001};
      currentRun=await api('/api/workbench/training-runs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({title:form.title,training_kind:'yue2_style',snapshot_id:snapshot.id,config})});
      trainingRunsLoadRevision++;
      trainingRuns=[currentRun,...trainingRuns.filter(run=>run.id!==currentRun.id)];
      renderRun();
      await submitTrainingJob('yue2_prepare',{run_id:currentRun.id});
      status.dataset.state='busy';status.textContent='快照已创建，后台正在预处理。进度会显示在页面顶部和下方训练记录中。';
    }catch(error){
      status.dataset.state='error';status.textContent=error.message;
      if(error.field){
        if($('#training-assets').contains(error.field)){
          const hint=document.createElement('p');
          hint.className='training-form-status';hint.dataset.state='error';hint.role='alert';
          hint.textContent=error.message;
          error.field.closest('.training-asset-body').append(hint);
          error.field.addEventListener('input',()=>hint.remove(),{once:true});
        }
      }else{
        showError($('#training-result'),error);
        status.scrollIntoView({behavior:'smooth',block:'nearest'});
      }
    }finally{
      if(locked){setProjectBusy(false);$('#training-run-select').disabled=false;}
      creatingTrainingRun=false;
      const preparing=currentRun?.state==='preparing'||status.dataset.state==='busy';
      button.disabled=preparing;
      button.textContent=preparing?'正在后台预处理…':'创建快照并预处理';
    }
  };
  async function trainingAction(action){
    const runId=currentRun?.id,jobId=trainingJobId;
    if(!runId||runActions.has(runId)||(action!=='start'&&!jobId))return;
    if(action==='start'&&$('#start-training').disabled)return;
    runActions.add(runId);refreshTrainingControls();
    try{
      if(action==='start'){
        await submitTrainingJob('yue2_train',{run_id:runId});
      }else{
        const job=await api('/api/jobs/'+jobId+'/'+action,{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});
        if(action==='resume'){
          trainingJobsByRun.set(runId,job.id);
          if(currentRun?.id===runId){trainingJobId=job.id;savedValue('training-job',job.id);}
        }
        updateTrainingJob(job,runId,'training');
      }
    }catch(error){if(currentRun?.id===runId)showError($('#training-result'),error);}
    finally{runActions.delete(runId);refreshTrainingControls();}
  }
  $('#start-training').onclick=()=>trainingAction('start');
  $('#training-pause').onclick=()=>trainingAction('pause');
  $('#training-resume').onclick=()=>trainingAction('resume');
  async function pollAllTrainingJobs(){await Promise.all([pollTrainingJob(trainingJobId,currentRun?.id||'','training'),pollTrainingJob(trainingPreviewJobId,trainingPreviewRunId,'preview'),pollTrainingJob(auxiliaryTrainingJobId,'','auxiliary')]);}
  $('#training-refresh').onclick=async()=>{await Promise.all([loadRuns(),loadTrainingInputs(),checkTrainingResources()]);await pollAllTrainingJobs();};
  window.refreshWorkbenchTrainingCleanup=async removed=>{
    for(const id of removed)trainingJobsByRun.delete(id);
    if(removed.includes(currentRun?.id)){trainingJobId='';savedValue('training-job','');savedValue('training-run','');}
    await Promise.all([loadRuns(),loadAssets(),loadTrainingInputs(),loadStyleModels()]);
    window.refreshWorkspace?.();
  };

  async function previewTrainingRun(){
    if(!checkpointReady||previewSubmitting||trainingPreviewJobId||currentRun?.config?.cleanup_pending)return;
    const runId=currentRun?.id;
    previewSubmitting=true;refreshTrainingControls();
    try {
      if(!currentRun?.model_asset_id&&!currentRun?.config?.last_checkpoint) throw new Error('训练尚未保存可试听的检查点');
      const data=Object.fromEntries(new FormData($('#training-form'))),memory=Number($('[data-generation-memory]')?.value||23.5);
      data.style=currentRun.config?.default_style||'instrumental music';data.lyrics=currentRun.config?.default_lyrics||'[instrumental]';
      const selectedStep=Number($('#training-checkpoint-select').value||0);
      const useExport=currentRun.state==='complete' && currentRun.model_asset_id && selectedStep===currentRun.config?.selected_step;
      await submitTrainingJob('yue2_preview',{run_id:currentRun.id,project_id:currentProjectId||undefined,checkpoint_step:useExport?undefined:selectedStep||undefined,model_asset_id:selectedStep&&!useExport?undefined:(currentRun.model_asset_id||undefined),style_model_scale:Number($('#training-style-scale').value),generate:{style:data.style||'instrumental music',lyrics:data.lyrics||'[instrumental]',cot:'off',seed:831001,cfg_scale:1.01,candidates:1,backend:'torch-eager',memory_budget_gib:memory,model_loading:window.generationModelLoading?.()||'auto',offload_ar:true,nar_attention:'sdpa',nar_query_chunk_size:256,semantic_sampling:{min_tokens:200,max_tokens:25*Number($('#training-preview-duration').value)}}});
    } catch(error) { if(currentRun?.id===runId)showError($('#training-result'),error); }
    finally{previewSubmitting=false;refreshTrainingControls();}
  }
  $('#training-preview-checkpoint').onclick=previewTrainingRun;
  const trainingPresets={quick:{rank:8,steps:200,gradient_accumulation:1,learning_rate:.00015},standard:{rank:16,steps:800,gradient_accumulation:2,learning_rate:.0001},quality:{rank:32,steps:1600,gradient_accumulation:2,learning_rate:.00008}};
  $('#training-preset').onchange=event=>{const preset=trainingPresets[event.target.value];if(preset)for(const[key,value]of Object.entries(preset))$('#training-form').elements[key].value=value;saveTrainingDraft();};
  function useStyleModel(assetId,previewScale){
    const select=$('#create-form [data-style-model]');
    if(!assetId||!select?.querySelector(`option[value="${CSS.escape(assetId)}"]`)){showError($('#training-result'),new Error('歌曲风格模型尚未载入，请刷新资产库后重试'));return;}
    const engine=$('#ace-create-tools [data-ace=engine]');
    if(engine && engine.value!=='yue'){
      engine.value='yue';
      engine.dispatchEvent(new Event('change',{bubbles:true}));
    }
    delete select.dataset.pendingModelId;
    if(previewScale!==undefined && previewScale!=='' && Number.isFinite(Number(previewScale))){
      $('#create-form [name=style_model_scale]').value=previewScale;
    }
    select.value=assetId;window.yue2Models?.matchStyle(select,true);$('#create-form [name=cot]').value='off';window.assistantDraftChanged?.('create');$('.tab[data-tab="create"]').click();
  }
  document.addEventListener('click',async event=>{
    if(event.target.closest('[data-preview-training]'))previewTrainingRun();
    const trained=event.target.closest('[data-use-trained-model]');if(trained){const assetId=trained.dataset.useTrainedModel||'';loadAssets().then(()=>useStyleModel(assetId,trained.dataset.previewScale));}
    const openModel=event.target.closest('[data-open-trained-model]');if(openModel){try{await api(`/api/workbench/training-runs/${encodeURIComponent(openModel.dataset.openTrainedModel)}/open`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({target:'model'})});}catch(error){alert(error.message);}}
    const copyModel=event.target.closest('[data-copy-trained-model-path]');if(copyModel){const path=copyModel.dataset.copyTrainedModelPath||'';try{await navigator.clipboard.writeText(path);copyModel.textContent='已复制位置';}catch{alert(path);}}
  });

  document.addEventListener('click',event=>{const tab=event.target.closest('.tab[data-tab]');if(tab&&tab.dataset.tab==='assets')loadAssets();if(tab&&tab.dataset.tab==='project')renderProject();if(tab&&tab.dataset.tab==='training'){loadTrainingInputs();loadRuns();checkTrainingResources();pollAllTrainingJobs();}});
  setInterval(pollAllTrainingJobs,1500);
  async function initWorkbench(){restoreTrainingFormDraft();await refreshProjects();await Promise.all([loadAssets(),loadTrainingInputs(),loadRuns(),checkTrainingResources()]);await pollAllTrainingJobs();}
  window.workbenchReady = initWorkbench();
})();
