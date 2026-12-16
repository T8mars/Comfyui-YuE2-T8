(() => {
  const kindNames = {song:'歌曲',work:'作品',vocal:'人声',instrumental:'伴奏',reference_voice:'参考音色',lyrics:'歌词',style:'曲风',score:'乐谱',midi:'MIDI',model:'模型',other:'其他'};
  const kindIcons = {song:'bi-disc',work:'bi-music-note-beamed',vocal:'bi-mic',instrumental:'bi-soundwave',reference_voice:'bi-person-bounding-box',lyrics:'bi-file-text',style:'bi-tags',score:'bi-music-note-list',midi:'bi-file-music',model:'bi-gpu-card',other:'bi-file-earmark'};
  const roleNames = {asset:'项目素材',source:'源素材',song:'歌曲',work:'作品',vocal:'人声',instrumental:'伴奏',reference_voice:'参考音色',lyrics:'歌词',style:'曲风',score:'乐谱',midi:'MIDI',model:'模型'};
  let projects = [], archivedProjects = [], assets = [], trainingAssets = [], lyricsAssets = [], styleAssets = [], trainingAssetGuidance = false;
  let currentProjectAssetRefs = new Set();
  let assetOffset = 0, assetTotal = 0, assetLoadRevision = 0;
  let trainingInputsLoadRevision = 0, styleModelsLoadRevision = 0;
  const selectedAssets = new Set(); let assetCleanupBusy = false;
  const assetPageSize = () => window.matchMedia('(max-width: 720px)').matches ? 8 : 24;
  let currentProjectId = savedValue('workbench-project') || '';
  let globalDraft = savedValue('workbench-global-draft') === '1';
  let projectTimelinePage=0,projectAssetPage=0;const projectTimelinePageSize=8,projectAssetPageSize=10;
  let trainingAssetPage=0;const trainingAssetPageSize=8;
  let currentRun = null, trainingRuns = [], trainingJobId = savedValue('training-job') || '';
  let renderedTrainingProjectId = '';
  let trainingModelPage = 0, trainingModelRenderRevision = 0, trainingRunsLoadRevision = 0; const trainingModelPageSize = 3;
  let trainingPreviewJobId = savedValue('training-preview-job') || '', trainingPreviewRunId = savedValue('training-preview-run') || '', auxiliaryTrainingJobId = '';
  const pollingTrainingJobs = new Set();
  const trainingJobsByRun = new Map();
  const audioKinds = new Set(['song','work','vocal','instrumental','reference_voice']);
  const exportAudioKinds = new Set(['song','work','vocal','instrumental']);
  const player = $('#global-player'), globalAudio = $('#global-audio');
  let dialogSequence = 0;

  function labelDialog(dialog, prefix) {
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
  function playAsset(asset, revisionId = '') {
    globalAudio.src = contentUrl(asset, revisionId);
    $('#global-player-title').textContent = asset.title;
    $('#global-player-kind').textContent = `正在试听 · ${kindNames[asset.kind] || asset.kind}`;
    player.classList.remove('hidden');
    globalAudio.play().catch(() => {});
  }
  $('#global-player-close').onclick = () => { globalAudio.pause(); globalAudio.removeAttribute('src'); player.classList.add('hidden'); };

  async function loadProjects() {
    const [activeResult,archivedResult]=await Promise.all([api('/api/workbench/projects'),api('/api/workbench/projects?status=archived')]);
    projects = activeResult.projects; archivedProjects = archivedResult.projects;
    let nextProjectId = currentProjectId;
    if (nextProjectId && !projects.some(project => project.id === nextProjectId)) nextProjectId = '';
    if (!nextProjectId && projects.length && !globalDraft) nextProjectId = projects[0].id;
    const projectChanged = nextProjectId !== currentProjectId;
    if (projectChanged) { window.mulacoverSaveDraft?.(); saveTrainingDraft(); projectTimelinePage=0; projectAssetPage=0; trainingAssetPage=0; }
    currentProjectId = nextProjectId;
    if (projectChanged) { window.mulacoverRestoreDraft?.(); restoreTrainingFormDraft(); await window.midiSwitchProject?.(currentProjectId); }
    const select = $('#workbench-project-select');
    select.innerHTML = '<option value="__global__">独立草稿（不加入项目）</option>' + projects.map(project =>
      `<option value="${project.id}">${escapeHtml(project.title)} · ${project.asset_count} 项</option>`).join('');
    select.value = currentProjectId || '__global__';
    const historyProject=$('#history-project');
    if(historyProject){const previous=historyProject.value;historyProject.innerHTML='<option value="">全部项目</option><option value="__global__">未归档 / 全局</option>'+projects.map(project=>`<option value="${project.id}">${escapeHtml(project.title)}</option>`).join('');if([...historyProject.options].some(option=>option.value===previous))historyProject.value=previous;}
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
      archived.querySelectorAll('[data-restore-project]').forEach(button=>button.onclick=async()=>{window.mulacoverSaveDraft?.();saveTrainingDraft();await api(`/api/workbench/projects/${button.dataset.restoreProject}/update`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({status:'active'})});await window.assistantSwitchProject?.(button.dataset.restoreProject);await window.midiSwitchProject?.(button.dataset.restoreProject);globalDraft=false;savedValue('workbench-global-draft','0');currentProjectId=button.dataset.restoreProject;window.mulacoverRestoreDraft?.();restoreTrainingFormDraft();await loadProjects();await refreshWorkspace();});
    }
    await renderProject();
    if (projectChanged) {
      try { await (window.assistantReady || Promise.resolve()); await window.assistantSwitchProject?.(nextProjectId); }
      catch (error) { $('#assistant-draft-status').textContent = `项目草稿恢复失败：${error.message}`; }
    }
  }
  window.refreshWorkbenchProject = loadProjects;
  async function renderProject() {
    const timeline = $('#project-timeline'), inspector = $('#project-assets');
    const projectId = currentProjectId;
    if (!projectId) {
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
      if (projectId !== currentProjectId) return;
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
        await api(`/api/workbench/projects/${projectId}/remove-asset`, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({asset_id:button.dataset.removeProjectAsset,revision_id:button.dataset.revision,role:button.dataset.role})});
        await loadProjects();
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
      $('#export-project').disabled = !master;
    } catch (error) { if(projectId===currentProjectId)showError(timeline, error); }
  }
  $('#workbench-project-select').onchange = async event => {
    const next = event.target.value === '__global__' ? '' : event.target.value;
    globalDraft = !next; savedValue('workbench-global-draft',globalDraft?'1':'0');
    try { window.mulacoverSaveDraft?.(); saveTrainingDraft(); await window.assistantSwitchProject?.(next); await window.midiSwitchProject?.(next); currentProjectId = next; projectTimelinePage=0; projectAssetPage=0; window.mulacoverRestoreDraft?.(); restoreTrainingFormDraft(); await loadProjects(); await refreshWorkspace(); }
    catch (error) { event.target.value = currentProjectId; alert(`切换项目前无法保存独立草稿：${error.message}`); }
  };
  $('#refresh-project').onclick = loadProjects;
  $('#rename-project').onclick = async () => {
    if (!currentProjectId) return alert('请先选择项目');
    const projectId=currentProjectId,current = projects.find(project => project.id === projectId), title = await uiPrompt('新的项目名称', current?.title || '');
    if (!title?.trim()) return;
    try { await api(`/api/workbench/projects/${projectId}/update`, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({title:title.trim()})}); await loadProjects(); } catch(error) { alert(error.message); }
  };
  $('#archive-project').onclick = async () => {
    if (!currentProjectId) return alert('请先选择项目');
    const projectId=currentProjectId;
    if (!await uiConfirm('归档这个项目？资产仍会保留在资产库。','归档项目','归档')) return;
    try { window.mulacoverSaveDraft?.(); saveTrainingDraft(); await api(`/api/workbench/projects/${projectId}/update`, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({status:'archived'})}); await window.assistantSwitchProject?.(''); await window.midiSwitchProject?.(''); currentProjectId=''; window.mulacoverRestoreDraft?.(); restoreTrainingFormDraft(); await loadProjects(); await refreshWorkspace(); } catch(error) { alert(error.message); }
  };
  $('#export-project').onclick = async () => {
    if (!currentProjectId) return alert('请先选择项目');
    const projectId=currentProjectId;
    try { const result=await api(`/api/workbench/projects/${projectId}/export`,{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'}); alert(`主版本和项目清单已导出到\n${result.destination}`); }
    catch(error) { alert(error.message); }
  };
  $('#new-project').onclick = async () => {
    const title = await uiPrompt('新项目名称', '我的歌曲项目');
    if (!title?.trim()) return;
    try { window.mulacoverSaveDraft?.(); saveTrainingDraft(); const project = await api('/api/workbench/projects', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({title:title.trim()})}); await window.assistantSwitchProject?.(project.id); await window.midiSwitchProject?.(project.id); globalDraft=false;savedValue('workbench-global-draft','0');currentProjectId = project.id; window.mulacoverRestoreDraft?.(); restoreTrainingFormDraft(); await loadProjects(); await refreshWorkspace(); }
    catch (error) { alert(error.message); }
  };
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
      asset.title, contentUrl(asset));
    $(`.tab[data-tab="${tab}"]`).click();
  }
  async function useAsset(asset, action) {
    const projectId=currentProjectId;
    if(action==='midi-edit') return window.midiOpenAsset(asset.id);
    if(action==='midi-extract') return window.midiOpenAudio(asset.id);
    if(action==='cover-source') return putAssetInInput(asset,'#cover-file','cover',()=>window.setCoverMode?.('direct'),projectId);
    if(action==='remix-source') return putAssetInInput(asset,'#remix-file','remix',()=>{$('#remix-source-mode').value='audio';$('#remix-source-mode').dispatchEvent(new Event('change',{bubbles:true}));},projectId);
    if(action==='reference') return putAssetInInput(asset,'#reference-file','cover',()=>{},projectId);
    if(action==='rvc') return putAssetInInput(asset,'#rvc-files','voices',()=>{},projectId);
    if(action==='remix-melody') return putAssetInInput(asset,'#remix-melody-midi','remix',()=>{$('#remix-source-mode').value='midi';$('#remix-source-mode').dispatchEvent(new Event('change',{bubbles:true}));},projectId);
    if(action==='remix-chord') return putAssetInInput(asset,'#remix-chord-midi','remix',()=>{$('#remix-source-mode').value='midi';$('#remix-source-mode').dispatchEvent(new Event('change',{bubbles:true}));},projectId);
    if(action==='remix-drum') return putAssetInInput(asset,'#remix-drum-midi','remix',()=>{$('#remix-source-mode').value='midi';$('#remix-source-mode').dispatchEvent(new Event('change',{bubbles:true}));},projectId);
    if(action==='model') return useStyleModel(asset.id);
    const text=await(await fetch(contentUrl(asset))).text();
    if(projectId!==currentProjectId)throw new Error('项目已切换，请在当前项目中重新发送这个素材');
    if(action==='plan_score') { window.importPlanAbc?.(text, '资产库乐谱 · 重新生成'); $('.tab[data-tab="plan"]').click(); return; }
    const targets={create_lyrics:['#create-form [name=lyrics]','create'],create_style:['#create-form [name=style]','create'],plan_lyrics:['#plan-form [name=lyrics]','plan'],plan_style:['#plan-form [name=style]','plan']};
    const target=targets[action]; if(!target)return; $(target[0]).value=text; $(target[0]).dispatchEvent(new Event('input',{bubbles:true})); $(`.tab[data-tab="${target[1]}"]`).click();
  }
  function openUseDialog(asset) {
    const actions=[];
    if(audioKinds.has(asset.kind)){actions.push(['midi-extract','提取并编辑 MIDI'],['remix-source','保留旋律重新编曲'],['cover-source','作为原曲去翻唱'],['reference','作为参考音色'],['rvc','加入 RVC 训练素材']);}
    if(asset.kind==='lyrics')actions.push(['create_lyrics','填入歌曲创作歌词'],['plan_lyrics','填入乐谱计划歌词']);
    if(asset.kind==='style')actions.push(['create_style','填入歌曲创作曲风'],['plan_style','填入乐谱计划曲风']);
    if(asset.kind==='score')actions.push(['plan_score','填入乐谱计划']);
    if(asset.kind==='midi')actions.push(['midi-edit','打开 MIDI 编辑器并试听'],['remix-melody','作为重新编曲旋律 MIDI'],['remix-chord','作为重新编曲和弦 MIDI'],['remix-drum','作为重新编曲鼓组 MIDI']);
    if(asset.kind==='model'&&asset.metadata?.model_type==='yue2_ar_lora')actions.push(['model','用于歌曲创作']);
    const dialog=document.createElement('dialog');dialog.innerHTML=`<form method="dialog"><h3>使用“${escapeHtml(asset.title)}”</h3><p class="meta">选择目标后会切换到对应工作区，仍由你确认并开始任务。</p><div class="asset-use-actions">${actions.map(([id,label])=>`<button class="ghost" type="button" data-use-action="${id}">${label}</button>`).join('')||'<p>这个素材暂时没有可用目标。</p>'}</div><div class="toolbar"><button class="ghost">关闭</button></div></form>`;labelDialog(dialog,'asset-use-dialog-title');document.body.append(dialog);dialog.onclose=()=>dialog.remove();dialog.querySelectorAll('[data-use-action]').forEach(button=>button.onclick=async()=>{try{await useAsset(asset,button.dataset.useAction);dialog.close();}catch(error){alert(error.message);}});dialog.showModal();
  }
  async function editAsset(asset) {
    const text=['lyrics','style','score'].includes(asset.kind) ? await(await fetch(contentUrl(asset))).text() : null;
    const dialog=document.createElement('dialog');dialog.innerHTML=`<form><h3>编辑素材</h3><label>名称<input name="title" value="${escapeHtml(asset.title)}" required maxlength="200"></label><label>标签（逗号分隔）<input name="tags" value="${escapeHtml((asset.tags||[]).join(', '))}"></label>${text!==null?`<label>内容（保存后建立新版本）<textarea name="text" rows="16">${escapeHtml(text)}</textarea></label>`:''}<div class="toolbar"><button class="ghost" type="button" data-cancel>取消</button><button class="primary" type="submit">保存</button></div></form>`;labelDialog(dialog,'asset-edit-dialog-title');document.body.append(dialog);dialog.onclose=()=>dialog.remove();dialog.querySelector('[data-cancel]').onclick=()=>dialog.close();dialog.querySelector('form').onsubmit=async event=>{event.preventDefault();const data=Object.fromEntries(new FormData(event.currentTarget)),tags=data.tags.split(',').map(value=>value.trim()).filter(Boolean);try{await api(`/api/workbench/assets/${asset.id}/update`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({title:data.title,tags})});if(text!==null&&data.text!==text)await api('/api/workbench/assets/text',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({asset_id:asset.id,parent_revision_id:asset.current_revision_id,kind:asset.kind,title:data.title,text:data.text,tags})});dialog.close();await Promise.all([loadAssets(),loadTrainingInputs(),loadProjects()]);}catch(error){alert(error.message);}};dialog.showModal();
  }
  function renderAssets() {
    const grid = $('#asset-grid');
    if (!assets.length) {
      const filtered=Boolean($('#asset-kind').value||$('#asset-query').value.trim());
      const trash=$('#asset-status').value==='trashed';
      grid.innerHTML = `<div class="empty-state"><i class="bi bi-collection-play"></i><b>${trash&&!filtered?'回收站为空':'还没有符合条件的资产'}</b><p>${filtered?'清除筛选可查看当前列表中的全部内容。':trash?'回到资产库，勾选不用的资产后移入回收站。':'导入音频，或从创作页面生成第一个作品。'}</p>${filtered?'<button id="clear-asset-filters" class="ghost compact" type="button">清除筛选</button>':''}</div>`;
      const clear=$('#clear-asset-filters');if(clear)clear.onclick=()=>{$('#asset-kind').value='';$('#asset-query').value='';assetOffset=0;loadAssets();};
      return;
    }
    grid.innerHTML = assets.map(asset => {
      const title=escapeHtml(asset.title);
      const primary=audioKinds.has(asset.kind)?`<button class="ghost compact" data-play-asset="${asset.id}" aria-label="试听「${title}」"><i class="bi bi-play-fill" aria-hidden="true"></i> 试听</button>`:asset.kind==='model'&&asset.metadata?.model_type==='yue2_ar_lora'?`<button class="primary compact" data-use-style-model="${asset.id}" aria-label="使用「${title}」创作"><i class="bi bi-music-note-beamed" aria-hidden="true"></i> 用于创作</button>`:asset.kind==='midi'?`<a class="ghost compact" href="${contentUrl(asset)}" download aria-label="下载「${title}」"><i class="bi bi-download" aria-hidden="true"></i> 下载</a>`:`<button class="ghost compact" data-read-asset="${asset.id}" aria-label="查看「${title}」"><i class="bi bi-eye" aria-hidden="true"></i> 查看</button>`;
      const midiInfo=asset.kind==='midi'&&asset.metadata?.bpm?`<p class="meta">${Number(asset.metadata.bpm).toFixed(1)} BPM · ${Number(asset.metadata.duration||0).toFixed(1)} 秒 · 旋律 ${Number(asset.metadata.note_counts?.melody||0)} / 和弦 ${Number(asset.metadata.note_counts?.chord||0)} / 鼓点 ${Number(asset.metadata.note_counts?.drums||0)}</p>`:'';
      const linked=currentProjectId&&currentProjectAssetRefs.has(`${asset.id}:${asset.current_revision_id}`);
      const trainingAudio=trainingAssetGuidance&&['song','work','vocal'].includes(asset.kind);
      const projectAction=currentProjectId?(linked?`<button class="ghost compact" type="button" data-project-asset-state disabled title="当前版本已在项目中" aria-label="「${title}」已在项目中"><i class="bi bi-check-circle" aria-hidden="true"></i> ${trainingAudio?'已加入项目 · 训练可用':'已在项目'}</button>`:`<button class="ghost compact" type="button" data-add-asset="${asset.id}" aria-label="将「${title}」${trainingAudio?'加入当前项目供训练':'加入项目'}"><i class="bi bi-plus-circle" aria-hidden="true"></i> ${trainingAudio?'加入当前项目供训练':'加入项目'}</button>`):'';
      const trash = asset.status === 'trashed';
      const trashPrimary=asset.kind==='model'?`<a class="ghost compact" href="${contentUrl(asset)}" download>下载</a>`:primary;
      const midiAction=asset.kind==='midi'?`<button class="primary compact" type="button" data-open-midi="${asset.id}" aria-label="编辑并试听 MIDI「${title}」">编辑 / 试听 MIDI</button>`:'';
      const actions = trash ? `${trashPrimary}<button class="ghost compact" type="button" data-restore-asset="${asset.id}" aria-label="恢复「${title}」">恢复</button>` : `${primary}${midiAction}<button class="ghost compact" data-use-asset="${asset.id}" aria-label="发送「${title}」到其他工作区">发送到…</button><button class="ghost compact" data-edit-asset="${asset.id}" aria-label="编辑「${title}」">编辑</button>${projectAction}<button class="ghost compact" type="button" data-trash-asset="${asset.id}" aria-label="移入回收站「${title}」"><i class="bi bi-trash" aria-hidden="true"></i> 移入回收站</button>`;
      return `<article class="asset-card"><div class="asset-card-head"><input type="checkbox" class="cleanup-select" data-select-asset="${asset.id}" aria-label="选择资产「${title}」" ${selectedAssets.has(asset.id)?'checked':''}><i class="bi ${kindIcons[asset.kind] || kindIcons.other}" aria-hidden="true"></i><div><b title="${title}">${title}</b><small>${escapeHtml(kindNames[asset.kind] || asset.kind)} · ${asset.size ? (asset.size/1048576).toFixed(1)+' MB' : '文本版本'}</small></div></div>${audioKinds.has(asset.kind) ? `<div class="wave-mini" data-wave="${asset.id}"></div>` : '<div class="wave-mini"><span style="height:2px;width:100%"></span></div>'}${midiInfo}<div class="toolbar">${actions}</div></article>`;
    }).join('');
    grid.querySelectorAll('[data-play-asset]').forEach(button => button.onclick = () => playAsset(assets.find(item => item.id === button.dataset.playAsset)));
    grid.querySelectorAll('[data-read-asset]').forEach(button => button.onclick = async () => {const asset=assets.find(item=>item.id===button.dataset.readAsset);try{const text=await(await fetch(contentUrl(asset))).text();const dialog=document.createElement('dialog');dialog.innerHTML=`<form method="dialog"><h3>${escapeHtml(asset.title)}</h3><textarea rows="18" readonly aria-label="素材内容">${escapeHtml(text)}</textarea><div class="toolbar"><button class="ghost">关闭</button></div></form>`;labelDialog(dialog,'asset-read-dialog-title');document.body.append(dialog);dialog.onclose=()=>dialog.remove();dialog.showModal();}catch(error){alert(error.message);}});
    grid.querySelectorAll('[data-use-asset]').forEach(button=>button.onclick=()=>openUseDialog(assets.find(item=>item.id===button.dataset.useAsset)));
    grid.querySelectorAll('[data-open-midi]').forEach(button=>button.onclick=()=>window.midiOpenAsset(button.dataset.openMidi).catch(error=>alert(error.message)));
    grid.querySelectorAll('[data-edit-asset]').forEach(button=>button.onclick=()=>editAsset(assets.find(item=>item.id===button.dataset.editAsset)).catch(error=>alert(error.message)));
    grid.querySelectorAll('[data-add-asset]').forEach(button => button.onclick = async () => {
      const projectId=currentProjectId;
      try { if(!projectId)throw new Error('请先选择项目');await api(`/api/workbench/projects/${projectId}/assets`, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({asset_id:button.dataset.addAsset,role:'asset'})}); button.textContent=trainingAssetGuidance?'已加入项目 · 训练可用':'已加入'; button.disabled=true; await loadProjects(); }
      catch (error) { alert(error.message); }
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
  async function loadAssets() {
    const revision=++assetLoadRevision;
    const query = new URLSearchParams();
    if ($('#asset-kind').value) query.set('kind',$('#asset-kind').value);
    if ($('#asset-query').value.trim()) query.set('q',$('#asset-query').value.trim());
    query.set('limit', assetPageSize()); query.set('offset', assetOffset);
    query.set('status',$('#asset-status').value);
    try { const result=await api('/api/workbench/assets?' + query);if(revision!==assetLoadRevision)return;assets=result.assets;assetTotal=result.total;if(assetOffset>0&&assetOffset>=assetTotal){assetOffset=Math.max(0,Math.floor((assetTotal-1)/assetPageSize())*assetPageSize());return loadAssets();}renderAssets();renderAssetPagination();updateAssetSelection();await loadStyleModels(); }
    catch (error) { if(revision===assetLoadRevision)showError($('#asset-grid'), error); }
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
    $('#empty-asset-trash').classList.toggle('hidden',!trash);$('#empty-asset-trash').disabled=assetCleanupBusy;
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
  $('#asset-status').onchange=()=>{selectedAssets.clear();assetOffset=0;$('#asset-cleanup-status').textContent=$('#asset-status').value==='trashed'?'回收站可恢复素材。彻底删除会检查项目、训练快照、任务和草稿引用；受保护的素材不会删除。':'勾选不用的资产移入回收站，可随时恢复；进入回收站才能释放空间。';loadAssets();};
  $('#asset-select-page').onchange=event=>{assets.forEach(item=>{if(event.target.checked&&selectedAssets.size<500)selectedAssets.add(item.id);else if(!event.target.checked)selectedAssets.delete(item.id);});renderAssets();};
  $('#asset-clear-selection').onclick=()=>{selectedAssets.clear();renderAssets();updateAssetSelection();};
  $('#trash-selected-assets').onclick=()=>moveAssets([...selectedAssets],'trashed');
  $('#restore-selected-assets').onclick=()=>moveAssets([...selectedAssets],'active');
  $('#purge-selected-assets').onclick=()=>purgeAssets();
  $('#empty-asset-trash').onclick=()=>purgeAssets(true);
  $('#asset-kind').onchange = () => { assetOffset=0; loadAssets(); };
  let queryTimer; $('#asset-query').oninput = () => { clearTimeout(queryTimer); assetOffset=0; queryTimer=setTimeout(loadAssets,250); };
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
    try { const asset = await api('/api/workbench/assets/text',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)}); if(targetProjectId) await api(`/api/workbench/projects/${targetProjectId}/assets`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({asset_id:asset.id,role:data.kind})}); form.reset(); form.classList.add('hidden'); assetOffset=0; await Promise.all([loadAssets(),loadTrainingInputs(),loadProjects()]); }
    catch(error){ alert(error.message); }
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
  function trainingLyricsOptions(){return '<option value="__manual__">直接粘贴本曲歌词</option>'+textOptions(lyricsAssets,'使用右侧公共歌词');}
  function trainingStyleOptions(){return '<option value="">使用右侧公共曲风</option><option value="__manual__">手动填写本曲曲风</option>'+styleAssets.map(value=>`<option value="${value.current_revision_id}">使用曲风资产：${escapeHtml(value.title)} · ${String(value.id).slice(0,6)}</option>`).join('');}
  function trainingDraftKey(){return `training-draft:${String(currentProjectId||'__global__')}`;}
  function readTrainingAssetStates(){return Object.fromEntries($$('#training-assets [data-training-asset]').map(box=>{const id=box.dataset.trainingAsset;return[id,{checked:box.checked,split:$(`[data-training-split="${id}"]`)?.value||'train',lyrics:$(`[data-training-lyrics="${id}"]`)?.value||'__manual__',lyricsText:$(`[data-training-lyrics-text="${id}"] textarea`)?.value||'',style:$(`[data-training-style="${id}"]`)?.value||'',styleText:$(`[data-training-style-text="${id}"] textarea`)?.value||'',instrumental:$(`[data-training-instrumental="${id}"]`)?.checked||false}];}));}
  function readTrainingDraft(){try{return JSON.parse(savedValue(trainingDraftKey())||'{}')}catch{return {}}}
  function saveTrainingDraft(){const form=$('#training-form');if(!form)return;const values={};for(const field of form.elements)if(field.name&&field.type!=='file')values[field.name]=field.type==='checkbox'?field.checked:field.value;const previous=readTrainingDraft();savedValue(trainingDraftKey(),JSON.stringify({form:values,preset:$('#training-preset')?.value||'quick',scale:$('#training-style-scale')?.value||'1',assets:{...(previous.assets||{}),...readTrainingAssetStates()}}));}
  function restoreTrainingFormDraft(){const form=$('#training-form');if(!form)return;form.reset();const draft=readTrainingDraft();for(const field of form.elements)if(field.name&&draft.form?.[field.name]!==undefined){if(field.type==='checkbox')field.checked=Boolean(draft.form[field.name]);else field.value=draft.form[field.name];}if(draft.preset&&[...$('#training-preset').options].some(option=>option.value===draft.preset))$('#training-preset').value=draft.preset;if(draft.scale!==undefined)$('#training-style-scale').value=draft.scale;$('#training-style-scale-value').textContent=Number($('#training-style-scale').value).toFixed(2);renderedTrainingProjectId='';}
  function updateTrainingLyricsControl(id){const source=$(`[data-training-lyrics="${id}"]`),manual=$(`[data-training-lyrics-text="${id}"]`),instrumental=$(`[data-training-instrumental="${id}"]`)?.checked;source.disabled=instrumental;manual.classList.toggle('hidden',instrumental||source.value!=='__manual__');}
  function updateTrainingStyleControl(id){const source=$(`[data-training-style="${id}"]`),manual=$(`[data-training-style-text="${id}"]`);manual.classList.toggle('hidden',source.value!=='__manual__');}
  function renderTrainingAssets() {
    const list = $('#training-assets'); if (!list) return;
    const retained=new Map(Object.entries(readTrainingDraft().assets||{}));
    const project=projects.find(item=>item.id===currentProjectId);
    $('#training-assets-scope').textContent=currentProjectId?`当前项目“${project?.title||'未命名项目'}”：这里只显示已加入该项目的歌曲。至少选择两首不同歌曲，一首用于训练，一首用于验证；同一首歌的衍生片段不会跨集合。`:'训练素材按歌曲项目管理。请先选择或新建项目，再加入至少两首不同歌曲。';
    const pageCount=Math.max(1,Math.ceil(trainingAssets.length/trainingAssetPageSize));trainingAssetPage=Math.min(trainingAssetPage,pageCount-1);const visibleAssets=trainingAssets.slice(trainingAssetPage*trainingAssetPageSize,(trainingAssetPage+1)*trainingAssetPageSize);
    list.innerHTML = trainingAssets.length ? visibleAssets.map(asset => `<div class="training-asset"><div class="training-asset-head"><input type="checkbox" data-training-asset="${asset.id}" aria-label="选择 ${escapeHtml(asset.title)}"><span><b>${escapeHtml(asset.title)}</b><small>${kindNames[asset.kind]} · ${Number(asset.metadata.duration).toFixed(1)} 秒</small></span><select data-training-split="${asset.id}" aria-label="${escapeHtml(asset.title)} 的数据集"><option value="train">训练集</option><option value="validation">验证集</option></select><button class="ghost compact" type="button" data-toggle-training-asset="${asset.id}" aria-label="设置「${escapeHtml(asset.title)}」的歌词与曲风" aria-expanded="false">设置歌词与曲风</button></div><div class="training-asset-body hidden" data-training-asset-body="${asset.id}"><div class="training-asset-audio" data-training-audio="${asset.id}"></div><div class="training-asset-options"><label>这首歌的歌词来源<select data-training-lyrics="${asset.id}">${trainingLyricsOptions()}</select></label><label>这首歌的曲风<select data-training-style="${asset.id}">${trainingStyleOptions()}</select></label><label class="check"><input type="checkbox" data-training-instrumental="${asset.id}">纯器乐</label><label class="training-lyrics-text" data-training-lyrics-text="${asset.id}">粘贴“${escapeHtml(asset.title)}”的完整歌词<textarea rows="5" placeholder="按 [Verse] / [Chorus] 分段，填写与这首音频对应的歌词"></textarea></label><label class="training-style-text" data-training-style-text="${asset.id}">填写“${escapeHtml(asset.title)}”的曲风<textarea rows="4" maxlength="20000" placeholder="例如：warm acoustic folk, female vocal, slow tempo, guitar and strings"></textarea></label></div></div></div>`).join('') : `<div class="empty-state"><i class="bi bi-music-note-list"></i><b>${currentProjectId?'当前项目还没有可训练的歌曲':'尚未选择歌曲项目'}</b><p>${currentProjectId?'请把至少两首不同且不少于 5 秒的歌曲或作品加入当前项目；人声、伴奏和参考音色不会出现在这里。':'先到歌曲项目选择或新建项目，再添加训练歌曲。'}</p><div class="toolbar"><button class="primary compact" type="button" data-open-training-assets>${currentProjectId?'去资产库选择歌曲':'去选择歌曲项目'}</button>${currentProjectId?'<button class="ghost compact" type="button" data-import-training-song>直接导入歌曲</button>':''}</div></div>`;
    for(const [id,state] of retained){const box=$(`[data-training-asset="${id}"]`);if(!box)continue;box.checked=state.checked;$(`[data-training-split="${id}"]`).value=state.split;if([...$(`[data-training-lyrics="${id}"]`).options].some(option=>option.value===state.lyrics))$(`[data-training-lyrics="${id}"]`).value=state.lyrics;$(`[data-training-lyrics-text="${id}"] textarea`).value=state.lyricsText;if([...$(`[data-training-style="${id}"]`).options].some(option=>option.value===state.style))$(`[data-training-style="${id}"]`).value=state.style;$(`[data-training-style-text="${id}"] textarea`).value=state.styleText;$(`[data-training-instrumental="${id}"]`).checked=state.instrumental;}
    for(const asset of visibleAssets){const audio=document.createElement('audio');audio.controls=true;audio.preload='metadata';audio.src=contentUrl(asset);audio.setAttribute('aria-label',`训练前试听 ${asset.title}`);$(`[data-training-audio="${asset.id}"]`).append(audio);$(`[data-training-lyrics="${asset.id}"]`).onchange=()=>{updateTrainingLyricsControl(asset.id);saveTrainingDraft();};$(`[data-training-style="${asset.id}"]`).onchange=()=>{updateTrainingStyleControl(asset.id);saveTrainingDraft();};$(`[data-training-instrumental="${asset.id}"]`).onchange=()=>{updateTrainingLyricsControl(asset.id);saveTrainingDraft();};const toggle=$(`[data-toggle-training-asset="${asset.id}"]`),body=$(`[data-training-asset-body="${asset.id}"]`);toggle.onclick=()=>{const expanded=toggle.getAttribute('aria-expanded')==='true';toggle.setAttribute('aria-expanded',String(!expanded));toggle.textContent=expanded?'设置歌词与曲风':'收起设置';toggle.setAttribute('aria-label',`${expanded?'设置':'收起'}「${asset.title}」的歌词与曲风`);body.classList.toggle('hidden',expanded);};updateTrainingLyricsControl(asset.id);updateTrainingStyleControl(asset.id);}
    const pagination=$('#training-assets-pagination');pagination.classList.toggle('hidden',trainingAssets.length<=trainingAssetPageSize);$('#training-assets-page-status').textContent=`第 ${trainingAssetPage+1} / ${pageCount} 页 · 共 ${trainingAssets.length} 首`;$('#training-assets-prev').disabled=trainingAssetPage===0;$('#training-assets-next').disabled=trainingAssetPage>=pageCount-1;
    renderedTrainingProjectId=currentProjectId;
    list.querySelector('[data-open-training-assets]')?.addEventListener('click',()=>currentProjectId?openTrainingAssetLibrary(false):($('.tab[data-tab="project"]').click(),$('#workbench-project-select').focus()));
    list.querySelector('[data-import-training-song]')?.addEventListener('click',()=>openTrainingAssetLibrary(true));
  }
  async function loadTrainingInputs(){const revision=++trainingInputsLoadRevision,projectId=currentProjectId;try{if(!projectId){trainingAssets=[];lyricsAssets=[];styleAssets=[];renderTrainingAssets();return;}const [songs,works,lyrics,styles]=await Promise.all(['song','work','lyrics','style'].map(kind=>allAssets(kind,projectId)));if(revision!==trainingInputsLoadRevision||projectId!==currentProjectId)return;trainingAssets=[...songs,...works].filter(asset=>Number(asset.metadata?.duration)>=5);lyricsAssets=lyrics;styleAssets=styles;renderTrainingAssets();}catch(error){if(revision===trainingInputsLoadRevision&&projectId===currentProjectId)showError($('#training-assets'),error);}}
  function openTrainingAssetLibrary(importNow=false){
    if(!currentProjectId){$('.tab[data-tab="project"]').click();$('#workbench-project-select').focus();return;}
    trainingAssetGuidance=true;$('#asset-training-guidance').classList.remove('hidden');
    const project=projects.find(item=>item.id===currentProjectId);$('#asset-training-guidance-copy').textContent=`当前项目：${project?.title||'未命名项目'}。点击歌曲卡片的“加入当前项目供训练”；已加入的歌曲会标为“训练可用”。`;
    $('#asset-status').value='active';selectedAssets.clear();$('#asset-kind').value='';$('#asset-query').value='';assetOffset=0;$('.tab[data-tab="assets"]').click();loadAssets();
    if(importNow){$('#asset-import-kind').value='song';$('#asset-upload').click();}
  }
  $('#training-add-songs').onclick=()=>openTrainingAssetLibrary(false);
  $('#asset-training-back').onclick=async()=>{trainingAssetGuidance=false;$('#asset-training-guidance').classList.add('hidden');await loadTrainingInputs();$('.tab[data-tab="training"]').click();};
  $('#training-assets-prev').onclick=()=>{if(trainingAssetPage>0){saveTrainingDraft();trainingAssetPage--;renderTrainingAssets();}};
  $('#training-assets-next').onclick=()=>{if((trainingAssetPage+1)*trainingAssetPageSize<trainingAssets.length){saveTrainingDraft();trainingAssetPage++;renderTrainingAssets();}};
  $('#training-select-all').onclick = () => { saveTrainingDraft();const draft=readTrainingDraft(),states={...(draft.assets||{})};trainingAssets.forEach((asset,index)=>{states[asset.id]={checked:true,split:index===trainingAssets.length-1&&trainingAssets.length>1?'validation':states[asset.id]?.split||'train',lyrics:states[asset.id]?.lyrics||'__manual__',lyricsText:states[asset.id]?.lyricsText||'',style:states[asset.id]?.style||'',styleText:states[asset.id]?.styleText||'',instrumental:Boolean(states[asset.id]?.instrumental)};});savedValue(trainingDraftKey(),JSON.stringify({...draft,assets:states}));renderTrainingAssets(); };
  $('#training-style-scale').oninput = event => {$('#training-style-scale-value').textContent=Number(event.target.value).toFixed(2);saveTrainingDraft();};
  $('#training-form').addEventListener('input',saveTrainingDraft);
  $('#training-assets').addEventListener('input',saveTrainingDraft);
  function drawChart(history=[]) {
    const canvas=$('#training-chart'), context=canvas.getContext('2d'), width=canvas.width,height=canvas.height;
    context.clearRect(0,0,width,height); context.strokeStyle='#e3e8f0'; context.lineWidth=1;
    for(let i=1;i<4;i++){const y=i*height/4;context.beginPath();context.moveTo(0,y);context.lineTo(width,y);context.stroke();}
    const points=history.filter(item=>Number.isFinite(Number(item.train_loss))); if(points.length<2)return;
    const values=points.flatMap(item=>[Number(item.train_loss),Number(item.validation_loss)].filter(Number.isFinite)); const min=Math.min(...values),max=Math.max(...values),span=Math.max(.001,max-min);
    const plot=(key,color)=>{context.strokeStyle=color;context.lineWidth=2;context.beginPath();let started=false;points.forEach((item,index)=>{const value=Number(item[key]);if(!Number.isFinite(value))return;const x=index/(points.length-1)*width,y=height-10-(value-min)/span*(height-20);if(!started){context.moveTo(x,y);started=true}else context.lineTo(x,y)});context.stroke();};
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
    try{const job=await api(`/api/jobs/${jobId}`);updateTrainingJob(job,runId,channel);if(TERMINAL.has(job.status)){if((job.status==='complete'||job.status==='paused')&&(!runId||currentRun?.id===runId)){await Promise.all([loadRuns(),loadAssets(),checkTrainingResources()]);}if(job.status!=='paused')clearTrainingChannel(channel,jobId);}}
    catch(error){if(!runId||currentRun?.id===runId){$('#training-run-state').textContent='连接中断';$('#training-result').innerHTML=`<p class="meta">训练状态刷新失败，将自动重试：${escapeHtml(error.message)}</p>`;}}finally{pollingTrainingJobs.delete(jobId);}
  }
  async function submitTrainingJob(kind,request){const runId=String(request.run_id||''),channel=kind==='yue2_preview'?'preview':['yue2_prepare','yue2_train'].includes(kind)?'training':'auxiliary',job=await api('/api/jobs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({kind,request,source:'webui',client_request_id:crypto.randomUUID(),result_panel:'training'})});if(channel==='preview'){trainingPreviewJobId=job.id;trainingPreviewRunId=runId;savedValue('training-preview-job',job.id);savedValue('training-preview-run',runId);}else if(channel==='training'){trainingJobsByRun.set(runId,job.id);if(currentRun?.id===runId){trainingJobId=job.id;savedValue('training-job',job.id);}}else auxiliaryTrainingJobId=job.id;updateTrainingJob(job,runId,channel);return job;}
  async function loadRunCheckpoints(runId){
    const select=$('#training-checkpoint-select');
    if(select.dataset.runId!==runId || select.dataset.state!==currentRun?.state)delete select.dataset.lastStep;
    const previous=select.dataset.lastStep;
    select.dataset.state=currentRun?.state||'';
    select.onchange=()=>{select.dataset.lastStep=select.value;};
    select.dataset.runId=runId;select.disabled=true;select.innerHTML='<option value="">正在读取检查点…</option>';
    if(!runId){select.innerHTML='<option value="">尚无检查点</option>';return;}
    try{const result=await api(`/api/workbench/training-runs/${encodeURIComponent(runId)}/checkpoints`);if(currentRun?.id!==runId)return;select.innerHTML=result.checkpoints.length?result.checkpoints.map(item=>`<option value="${item.step}" ${!previous&&item.current?'selected':''}>第 ${item.step} 步${item.current?(currentRun.state==='complete'?' · 已导出':' · 当前'):''}</option>`).join(''):'<option value="">尚无检查点</option>';if(previous&&result.checkpoints.some(item=>String(item.step)===previous))select.value=previous;select.disabled=!result.checkpoints.length;}
    catch(error){if(currentRun?.id===runId){select.innerHTML='<option value="">检查点读取失败</option>';select.title=error.message;}}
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
  function renderRun(){
    const select=$('#training-run-select');select.innerHTML=trainingRuns.length?trainingRuns.map(run=>`<option value="${run.id}">${escapeHtml(run.title)} · ${run.config?.yue2_model==='YuE2-RS-FTW-4.6B_v2'?'4.6B v2':'3B'} · ${stageLabel(run.state)} · ${Number(run.config?.completed_training_steps??run.config?.steps)||'?'} 步 · ${new Date(Number(run.created_at)*1000).toLocaleDateString('zh-CN')} · ${String(run.id).slice(0,6)}</option>`).join(''):'<option value="">尚无训练记录</option>';select.value=currentRun?.id||'';
    if(!currentRun){trainingJobId='';savedValue('training-job','');$('#training-run-title').textContent='尚未创建训练';$('#training-run-state').textContent='待设置';$('#start-training').disabled=true;$('#create-training-run').disabled=false;$('#create-training-run').textContent='创建快照并预处理';$('#training-preview-checkpoint').classList.add('hidden');$('#training-pause').classList.add('hidden');$('#training-resume').classList.add('hidden');loadRunCheckpoints('');return;}
    savedValue('training-run',currentRun.id);$('#training-run-title').textContent=currentRun.title;$('#start-training').disabled=!currentRun.config?.prepared;$('#training-run-state').textContent=stageLabel(currentRun.state);const preparing=currentRun.state==='preparing';$('#create-training-run').disabled=preparing;$('#create-training-run').textContent=preparing?'正在后台预处理…':'创建新的快照并预处理';if(preparing){$('#training-form-status').dataset.state='busy';$('#training-form-status').textContent='快照已创建，后台正在预处理；可以在页面顶部查看实时进度。';}
    $('#start-training').disabled=!(currentRun.config?.prepared&&['draft','failed','cancelled'].includes(currentRun.state));if(currentRun.state==='complete')queueMicrotask(()=>setTrainingStage(0));
    if(currentRun.config?.cleanup_pending){
      $('#start-training').disabled=true;$('#training-run-state').textContent='待重试清理';
      $('#training-preview-checkpoint').classList.add('hidden');$('#training-pause').classList.add('hidden');$('#training-resume').classList.add('hidden');
      $('#training-step').textContent='缓存已部分清理';$('#training-loss').textContent='—';$('#training-val-loss').textContent='—';$('#training-progress-bar').style.width='0%';
      $('#training-form-status').dataset.state='error';$('#training-form-status').textContent='此记录已禁止继续训练，请在“清理训练记录与快照”中再次清理。';
      drawChart([]);loadRunCheckpoints('');return;
    }
    const form=$('#training-form');if(!form.elements.style.value&&currentRun.config?.default_style)form.elements.style.value=currentRun.config.default_style;if(!form.elements.lyrics.value&&currentRun.config?.default_lyrics)form.elements.lyrics.value=currentRun.config.default_lyrics;
    const history=currentRun.config?.history||[],last=history.at(-1),metric=value=>value!==null&&value!==undefined&&Number.isFinite(Number(value))?Number(value).toFixed(3):'—';$('#training-step').textContent=`${Number(last?.step||0)} / ${Number(currentRun.config?.steps||0)} 步`;$('#training-progress-bar').style.width=`${currentRun.config?.steps?Math.min(100,Number(last?.step||0)/Number(currentRun.config.steps)*100):0}%`;$('#training-loss').textContent=metric(last?.train_loss);$('#training-val-loss').textContent=metric(last?.validation_loss);setTrainingStage(currentRun.state==='complete'?4:currentRun.config?.prepared?3:currentRun.state==='preparing'?2:1);$('#training-preview-checkpoint').classList.toggle('hidden',!currentRun.model_asset_id&&!currentRun.config?.last_checkpoint);const mappedJob=trainingJobsByRun.get(currentRun.id)||'',linkedJob=mappedJob||(['preparing','running','paused'].includes(currentRun.state)?currentRun.current_job_id||'':'');if(linkedJob)trainingJobsByRun.set(currentRun.id,linkedJob);trainingJobId=linkedJob;savedValue('training-job',linkedJob);$('#training-pause').classList.toggle('hidden',currentRun.state!=='running');$('#training-resume').classList.toggle('hidden',currentRun.state!=='paused');drawChart(history);loadRunCheckpoints(currentRun.id);
  }
  async function loadRuns(){const revision=++trainingRunsLoadRevision;try{const runs=await allTrainingRuns('yue2_style');if(revision!==trainingRunsLoadRevision)return;trainingRuns=runs;const saved=savedValue('training-run');currentRun=trainingRuns.find(run=>run.id===saved)||trainingRuns[0]||null;renderRun();await renderTrainingModels();}catch(error){if(revision===trainingRunsLoadRevision)showError($('#training-result'),error);}}
  $('#training-model-prev').onclick=()=>{if(trainingModelPage>0){trainingModelPage--;renderTrainingModels();}};
  $('#training-model-next').onclick=()=>{if((trainingModelPage+1)*trainingModelPageSize<trainingRuns.filter(run=>run.model_asset_id).length){trainingModelPage++;renderTrainingModels();}};
  $('#training-run-select').onchange=event=>{currentRun=trainingRuns.find(run=>run.id===event.target.value)||null;renderRun();};
  async function checkTrainingResources(){const card=$('#training-resource-card'),button=$('#install-training-resources');delete button.dataset.retry;button.disabled=true;button.classList.add('hidden');card.querySelector('b').textContent='正在检查可选训练资源';try{const health=await api('/api/health'),ready=health.ready?.training_resources?.ready;card.classList.toggle('ready',!!ready);card.querySelector('b').textContent=ready?'YuE2 训练资源已就绪':'需要安装 YuE2 训练资源';button.classList.toggle('hidden',!!ready);button.disabled=!!ready;button.textContent='安装训练资源';}catch(error){card.classList.remove('ready');card.querySelector('b').textContent='训练资源状态读取失败';button.classList.remove('hidden');button.disabled=false;button.textContent='重试检查';button.dataset.retry='1';}}
  $('#install-training-resources').onclick=async()=>{const button=$('#install-training-resources');if(button.dataset.retry){delete button.dataset.retry;return checkTrainingResources();}button.disabled=true;button.textContent='正在提交安装…';try{await submitTrainingJob('yue2_training_assets',{});}catch(error){showError($('#training-result'),error);button.disabled=false;button.textContent='重新安装';}};
  $('#training-form').onsubmit=async event=>{
    event.preventDefault();const button=$('#create-training-run'),status=$('#training-form-status');
    if(button.disabled)return;
    button.disabled=true;button.textContent='正在检查并创建…';status.dataset.state='busy';status.textContent='正在检查歌曲、歌词、数据集划分和使用授权。';
    try{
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
      if(!String(form.title||'').trim())throw new Error('请填写训练名称');
      if(!String(form.style||'').trim())throw new Error('请填写公共曲风，例如乐器、节奏、演唱与编排风格');
      if(form.rights_confirmed!=='on')throw new Error('请先勾选“我确认有权使用所选音乐进行模型训练”');
      const items=selectedAssets.map(asset=>{
        const state=assetStates[asset.id],instrumental=Boolean(state.instrumental),lyricsChoice=state.lyrics||'__manual__',manualLyrics=String(state.lyricsText||'').trim(),lyricsRevision=lyricsChoice==='__manual__'?'':lyricsChoice,styleChoice=state.style||'',manualStyle=String(state.styleText||'').trim(),styleRevision=styleChoice==='__manual__'?'':styleChoice;
        if(!instrumental&&lyricsChoice==='__manual__'&&!manualLyrics)throw new Error(`请在“${asset.title}”下面粘贴这首歌的歌词`);
        if(!instrumental&&!lyricsRevision&&!manualLyrics&&!String(form.lyrics||'').trim())throw new Error(`“${asset.title}”需要本曲歌词；也可以选择歌词资产或明确标记为纯器乐`);
        if(styleChoice==='__manual__'&&!manualStyle)throw new Error(`请在“${asset.title}”下面填写本曲曲风，或选择使用右侧公共曲风`);
        return{asset_id:asset.id,revision_id:asset.current_revision_id,start:0,end:Number(asset.metadata.duration),track_group_id:asset.metadata?.track_group_id||asset.blob_sha256,split:state.split,lyrics_revision_id:lyricsRevision||null,lyrics:manualLyrics,style_revision_id:styleRevision||null,style:manualStyle,instrumental};
      });
      if(!items.some(item=>item.split==='train')||!items.some(item=>item.split==='validation'))throw new Error('训练集和验证集都不能为空；请把至少一首歌改为验证集');
      status.textContent='检查通过，正在固定素材快照并启动后台预处理…';
      const snapshot=await api('/api/workbench/snapshots',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({title:`${form.title} · 固定素材`,training_kind:'yue2_style',items,options:{yue2_model:form.yue2_model,default_style:form.style,default_lyrics:form.lyrics||'',rights_confirmed:true,rights_statement:'用户确认有权使用所选音乐进行模型训练',rights_confirmed_at:new Date().toISOString()}})});
      const config={yue2_model:form.yue2_model,rank:Number(form.rank),steps:Number(form.steps),gradient_accumulation:Number(form.gradient_accumulation),learning_rate:Number(form.learning_rate),default_style:form.style,default_lyrics:form.lyrics||'',user_fraction:.7,warmup_steps:50,schedule_steps:Number(form.steps),validate_every:Math.min(100,Math.max(1,Math.ceil(Number(form.steps)/10))),save_every:100,seed:831001};
      currentRun=await api('/api/workbench/training-runs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({title:form.title,training_kind:'yue2_style',snapshot_id:snapshot.id,config})});
      savedValue('training-run',currentRun.id);$('#training-run-title').textContent=currentRun.title;$('#start-training').disabled=true;await submitTrainingJob('yue2_prepare',{run_id:currentRun.id});
      status.dataset.state='busy';status.textContent='快照已创建，后台正在预处理。进度会显示在页面顶部和下方训练记录中。';
    }catch(error){status.dataset.state='error';status.textContent=error.message;showError($('#training-result'),error);status.scrollIntoView({behavior:'smooth',block:'nearest'});}
    finally{const preparing=Boolean(trainingJobId);button.disabled=preparing;button.textContent=preparing?'正在后台预处理…':'创建快照并预处理';}
  };
  $('#start-training').onclick=async()=>{if(!currentRun)return;try{await submitTrainingJob('yue2_train',{run_id:currentRun.id});}catch(error){showError($('#training-result'),error);}};
  $('#training-pause').onclick=async()=>{if(!trainingJobId||!currentRun)return;const runId=currentRun.id,jobId=trainingJobId;try{const job=await api(`/api/jobs/${jobId}/pause`,{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});updateTrainingJob(job,runId,'training');}catch(error){alert(error.message);}};
  $('#training-resume').onclick=async()=>{if(!trainingJobId||!currentRun)return;const runId=currentRun.id,jobId=trainingJobId;try{const job=await api(`/api/jobs/${jobId}/resume`,{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});trainingJobsByRun.set(runId,job.id);if(currentRun?.id===runId){trainingJobId=job.id;savedValue('training-job',job.id);}updateTrainingJob(job,runId,'training');}catch(error){alert(error.message);}};
  async function pollAllTrainingJobs(){await Promise.all([pollTrainingJob(trainingJobId,currentRun?.id||'','training'),pollTrainingJob(trainingPreviewJobId,trainingPreviewRunId,'preview'),pollTrainingJob(auxiliaryTrainingJobId,'','auxiliary')]);}
  $('#training-refresh').onclick=async()=>{await Promise.all([loadRuns(),loadTrainingInputs(),checkTrainingResources()]);await pollAllTrainingJobs();};
  window.refreshWorkbenchTrainingCleanup=async removed=>{
    for(const id of removed)trainingJobsByRun.delete(id);
    if(removed.includes(currentRun?.id)){trainingJobId='';savedValue('training-job','');savedValue('training-run','');}
    await Promise.all([loadRuns(),loadAssets(),loadTrainingInputs(),loadStyleModels()]);
    window.refreshWorkspace?.();
  };

  async function previewTrainingRun(){
    try {
      if(!currentRun?.model_asset_id&&!currentRun?.config?.last_checkpoint) throw new Error('训练尚未保存可试听的检查点');
      const data=Object.fromEntries(new FormData($('#training-form'))),memory=Number($('[data-generation-memory]')?.value||23.5);
      data.style=currentRun.config?.default_style||'instrumental music';data.lyrics=currentRun.config?.default_lyrics||'[instrumental]';
      const selectedStep=Number($('#training-checkpoint-select').value||0);
      const useExport=currentRun.state==='complete' && currentRun.model_asset_id && selectedStep===currentRun.config?.selected_step;
      await submitTrainingJob('yue2_preview',{run_id:currentRun.id,project_id:currentProjectId||undefined,checkpoint_step:useExport?undefined:selectedStep||undefined,model_asset_id:selectedStep&&!useExport?undefined:(currentRun.model_asset_id||undefined),style_model_scale:Number($('#training-style-scale').value),generate:{style:data.style||'instrumental music',lyrics:data.lyrics||'[instrumental]',cot:'off',seed:831001,cfg_scale:1.01,candidates:1,backend:'torch-eager',memory_budget_gib:memory,model_loading:window.generationModelLoading?.()||'auto',offload_ar:true,nar_attention:'sdpa',nar_query_chunk_size:256,semantic_sampling:{min_tokens:200,max_tokens:25*Number($('#training-preview-duration').value)}}});
    } catch(error) { showError($('#training-result'),error); }
  }
  $('#training-preview-checkpoint').onclick=previewTrainingRun;
  const trainingPresets={quick:{rank:8,steps:200,gradient_accumulation:1,learning_rate:.00015},standard:{rank:16,steps:800,gradient_accumulation:2,learning_rate:.0001},quality:{rank:32,steps:1600,gradient_accumulation:2,learning_rate:.00008}};
  $('#training-preset').onchange=event=>{const preset=trainingPresets[event.target.value];if(preset)for(const[key,value]of Object.entries(preset))$('#training-form').elements[key].value=value;saveTrainingDraft();};
  function useStyleModel(assetId,previewScale){
    const select=$('#create-form [data-style-model]');
    if(!assetId||!select?.querySelector(`option[value="${CSS.escape(assetId)}"]`)){showError($('#training-result'),new Error('歌曲风格模型尚未载入，请刷新资产库后重试'));return;}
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
  async function initWorkbench(){restoreTrainingFormDraft();await loadProjects();await Promise.all([loadAssets(),loadTrainingInputs(),loadRuns(),checkTrainingResources()]);await pollAllTrainingJobs();}
  window.workbenchReady = initWorkbench();
})();
