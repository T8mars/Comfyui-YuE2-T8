(() => {
  let project = null, lastJob = savedValue('rvc-job'), lastStatus = '', polling = false, voices = [];
  let storageDirty = false, storagePlan = null, storageRevision = 0;
  let busy = false, jobActive = false, readRevision = 0;
  let displayedProject = '', pendingImportId = '';
  const fields = {epochs:'epochs',batch:'batch_size',version:'version',rate:'sample_rate',f0:'f0_method',save:'save_every',gpu:'gpu',workers:'num_workers'};
  const pendingOptions = new Map(), importSpeakers = new Map();
  const trainingHint = $('#rvc-preflight').textContent;
  function invalidatePreflight() { $('#rvc-preflight').textContent = trainingHint; }
  function updateLocks() {
    const locked = busy || jobActive;
    for (const id of ['rvc-import','rvc-separate','rvc-train','rvc-check-training','rvc-create','rvc-add-speaker',
        'rvc-model-import','rvc-project','rvc-refresh','rvc-storage-preview','rvc-resume']) {
      $('#'+id).disabled = locked;
    }
    $('#rvc-storage-apply').disabled = locked || !storagePlan?.changes?.length;
    $('#rvc-import-speaker').disabled=busy || !!pendingImportId;
    for(const id of ['rvc-files','rvc-folder','rvc-source-type','rvc-clear-asset'])$('#'+id).disabled=busy || !!pendingImportId;
    for(const id of ['rvc-model-files','rvc-model-name','rvc-model-indices'])$('#'+id).disabled=busy;
    for(const kind of ['projects','datasets','voices'])$('#rvc-directory-'+kind).disabled=locked;
    $('#rvc-library').querySelectorAll('[data-voice-action]').forEach(el=>el.disabled=locked);
    $('#rvc-materials').querySelectorAll('input,select,button').forEach(el=>el.disabled=locked);
    $('#rvc-speakers').querySelectorAll('button').forEach(el=>el.disabled=locked || (project?.speakers.length||0)<2);
  }
  function showPendingAsset() {
    const input=$('#rvc-files'), local=localInputReference(input);
    $('#rvc-pending-asset').classList.toggle('hidden', !local);
    $('#rvc-pending-name').textContent=local ? '资产库 · '+input.dataset.localName : '';
    input.classList.toggle('hidden', !!local);
  }
  function clearImport() {
    const input=$('#rvc-files');
    input.value='';clearLocalInputReference(input);
    $('#rvc-folder').value='';
    $('#rvc-source-type').selectedIndex=0;
    showPendingAsset();
  }
  $('#rvc-clear-asset').onclick=()=>{
    clearLocalInputReference($('#rvc-files'));
    showPendingAsset();
    $('#rvc-files').focus();
  };
  for (const id of Object.keys(fields)) {
    const input=$('#rvc-'+id);
    input.required=true;
    input.addEventListener('input',()=>{
      if(!project)return;
      const draft={...pendingOptions.get(project.id)};
      draft[id]=input.value;
      pendingOptions.set(project.id,draft);
      invalidatePreflight();
    });
  }
  $('#rvc-import-speaker').onchange=event=>{if(project)importSpeakers.set(project.id,event.target.value);};
  const storageDirectories = () => Object.fromEntries(['projects','datasets','voices'].map(kind => [kind,$(`#rvc-directory-${kind}`).value.trim()]));
  const e = escapeHtml;
  const post = (path, value) => api(path, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(value)});
  const notice = (text, bad = false) => { $('#rvc-result').innerHTML = `<div class="result-card${bad ? ' status-failed' : ''}">${e(text)}</div>`; };
  function validPitch(value) { if(value==null || !String(value).trim())return false; const pitch=Number(value); return Number.isInteger(pitch)&&pitch>=-12&&pitch<=12; }
  function pitchSummary(value) {
    const pitch=Number(value);
    if(!validPitch(value))return '请输入 -12 到 +12 之间的整数。';
    if(pitch===-12)return '低一个八度：适合女声原曲改用男声音色，可避开过高音区。伴奏保持不变。';
    if(pitch===12)return '高一个八度：适合男声原曲改用女声音色。伴奏保持不变。';
    if(pitch===0)return '保留原曲演唱音高。音色模型高音失真时，可先试听低一个八度。';
    return `${pitch>0?'+':''}${pitch} 半音只移动人声，伴奏不会转调；非整八度可能与伴奏不和谐。`;
  }
  function syncPitch(input, buttons, storageKey, summary) {
    const pitch=Number(input.value), valid=validPitch(input.value);
    if(valid&&!input.disabled)savedValue(storageKey,String(pitch));
    summary.textContent=pitchSummary(input.value);
    for(const button of buttons)button.setAttribute('aria-pressed',String(valid&&Number(button.dataset.seedPitch??button.dataset.rvcPitch)===pitch));
  }
  function setupPitch(inputId, selector, storageKey, summaryId, disableAuto=false) {
    const input=$(inputId),buttons=$$(selector),summary=$(summaryId),stored=savedValue(storageKey);
    if(stored!==null&&validPitch(stored))input.value=String(Number(stored));
    const refresh=()=>syncPitch(input,buttons,storageKey,summary);
    input.addEventListener('input',refresh);
    for(const button of buttons)button.onclick=()=>{input.value=button.dataset.seedPitch??button.dataset.rvcPitch;clearFieldMessage(input);if(disableAuto)$('#voice-auto-f0').checked=false;refresh();};
    refresh();
    return refresh;
  }
  const refreshSeedPitch=setupPitch('#voice-shift','[data-seed-pitch]','seed-pitch-shift','#seed-pitch-summary',true);
  const refreshRvcPitch=setupPitch('#rvc-pitch-shift','[data-rvc-pitch]','rvc-pitch-shift','#rvc-pitch-summary');
  async function update(value) {
    if (!project) throw new Error('请先新建或选择训练项目');
    const id=project.id;
    const submitted=pendingOptions.get(id);
    const saved=await post(`/api/rvc/projects/${id}`, value);
    if(project?.id!==id)throw new Error('训练项目已切换，请刷新后重试。');
    if(value.options && pendingOptions.get(id)===submitted)pendingOptions.delete(id);
    project=saved;
    invalidatePreflight();
    renderProject();
  }
  function renderProject() {
    if (displayedProject !== (project?.id || '')) {
      if (displayedProject) {
        clearImport();
        if (!lastJob)$('#rvc-result').replaceChildren();
      }
      displayedProject = project?.id || '';
      invalidatePreflight();
      $('#rvc-speaker-id').value='1';
      $('#rvc-speaker-name').value='';
    }
    $('#rvc-workbench').classList.toggle('hidden', !project);
    if (!project) {
      for(const id of ['rvc-speakers','rvc-import-speaker','rvc-materials','rvc-duration'])$('#'+id).replaceChildren();
      return;
    }
    const draft=pendingOptions.get(project.id);
    for(const [id,field] of Object.entries(fields)){
      const input=$('#rvc-'+id);
      clearFieldMessage(input);
      input.value=draft?.[id] ?? project.options[field];
    }
    $('#rvc-import-speaker').innerHTML = project.speakers.map(s => `<option value="${s.id}">${e(s.name)}（${s.id}）</option>`).join('');
    const speaker=importSpeakers.get(project.id);
    if(project.speakers.some(s=>String(s.id)===speaker))$('#rvc-import-speaker').value=speaker;
    $('#rvc-speakers').innerHTML = project.speakers.map(s => `<span>${s.id}：${e(s.name)} <button class="ghost compact" data-remove-speaker="${s.id}" ${project.speakers.length < 2 ? 'disabled' : ''}>移除说话人</button></span>`).join(' ');
    const chosen = project.materials.filter(m => m.enabled), seconds = chosen.reduce((sum,m) => sum + m.duration, 0);
    $('#rvc-duration').textContent = `选中 ${chosen.length} 段，合计 ${(seconds / 60).toFixed(1)} 分钟。${seconds < 300 ? '不足 5 分钟，音色可能不稳定；建议补充干净素材。' : '请逐段试听并排除不合适的素材。'}`;
    $('#rvc-materials').innerHTML = project.materials.map(m => `<article class="rvc-material" data-material="${m.id}">
      <div class="rvc-material-title"><b>${e(m.name)}</b><button class="ghost compact" data-remove="${m.id}">移除</button></div>
      <div class="meta">${m.duration.toFixed(1)} 秒 · ${m.sample_rate} Hz · ${m.channels} 声道${m.warnings.length ? ' · ' + e(m.warnings.join('；')) : ''}</div>
      <audio controls preload="metadata" aria-label="${e(m.name)} 原始素材试听" src="/api/rvc/projects/${project.id}/audio/${m.id}/original"></audio>
      ${m.separated_path ? `<label>分离后人声<audio controls preload="metadata" aria-label="${e(m.name)} 分离后人声试听" src="/api/rvc/projects/${project.id}/audio/${m.id}/vocal"></audio></label><p class="meta">伴奏能量估计 ${(100 * m.accompaniment_energy_ratio).toFixed(1)}%，请以试听结果为准。</p>` : ''}
      <div class="toolbar"><label class="rvc-check"><input type="checkbox" data-field="enabled" ${m.enabled ? 'checked' : ''}>用于训练 / 分离</label><label>素材确认<select data-field="source_type"><option value="unknown" ${m.source_type==='unknown'?'selected':''}>尚未确认</option><option value="dry" ${m.source_type==='dry'?'selected':''}>纯人声</option><option value="mix" ${m.source_type==='mix'?'selected':''}>含伴奏</option></select></label><label class="rvc-check"><input type="checkbox" data-field="reviewed" ${m.reviewed ? 'checked' : ''}>已试听，确认素材合适</label>
      <label>说话人<select data-field="speaker_id">${project.speakers.map(s => `<option value="${s.id}" ${s.id === m.speaker_id ? 'selected' : ''}>${e(s.name)}</option>`).join('')}</select></label></div>
      ${m.accompaniment === 'unchecked' ? '<p class="meta">请先试听并选择“纯人声”或“含伴奏”，否则不能训练。</p>' : m.accompaniment === 'present' && !m.separated_path ? '<p class="meta">此素材含伴奏，请先分离人声。</p>' : ''}</article>`).join('') || '<p class="meta">还没有素材。导入后可逐段试听、确认和分配说话人。</p>';
  }
  async function refresh() {
    const rev=++readRevision;
    const data = await api('/api/rvc'), selected = project?.id || savedValue('rvc-project');
    if(rev!==readRevision)return;
    voices = data.voices;
    if (!storageDirty) for (const kind of ['projects','datasets','voices']) $(`#rvc-directory-${kind}`).value = data.locations[kind];
    $('#rvc-project').innerHTML = data.projects.map(p => `<option value="${p.id}">${e(p.name)}</option>`).join('');
    project = data.projects.find(p => p.id === selected) || data.projects[0] || null;
    if (project) { $('#rvc-project').value = project.id; savedValue('rvc-project',project.id); }
    renderProject();
    renderCoverModels();
    $('#rvc-library').innerHTML = data.voices.map(v => `<article class="result-card"><b>${e(v.name)}</b><p class="meta">${e(v.version)} · ${v.sample_rate / 1000} kHz · ${v.speakers.length} 位说话人</p>${v.preview ? `<audio controls preload="metadata" aria-label="${e(v.name)} 音色试听" src="/api/rvc/voices/${v.id}/preview"></audio>` : '<p class="meta">暂无试听样例</p>'}<div class="toolbar"><button class="ghost" data-use-voice="${v.id}">用于翻唱</button>${[['export','导出音色包'],['rename','改名'],['open','打开文件夹'],['remove','移除']].map(([action,label]) => `<button class="ghost compact" data-voice-action="${action}" data-voice-id="${v.id}">${label}</button>`).join('')}</div></article>`).join('') || '<div class="result-card"><b>还没有专属音色</b><p class="meta">在上方导入素材并训练，或导入已有模型。训练成功后，音色会自动出现在这里。</p></div>';
    updateLocks();
  }
  function renderCoverModels() {
    const selected = $('#rvc-cover-model').value || savedValue('rvc-voice');
    $('#rvc-cover-model').innerHTML = '<option value="">请选择已训练音色</option>' + voices.map(v => `<option value="${v.id}">${e(v.name)}</option>`).join('');
    if (voices.some(v => v.id === selected)) $('#rvc-cover-model').value = selected;
    renderCoverSpeakers();
  }
  function renderCoverSpeakers() {
    const voice = voices.find(v => v.id === $('#rvc-cover-model').value), selected = $('#rvc-cover-speaker').value;
    $('#rvc-cover-speaker').innerHTML = (voice?.speakers || []).map(s => `<option value="${s.id}">${e(s.name)}（${s.id}）</option>`).join('');
    if (voice?.speakers.some(s => String(s.id) === selected)) $('#rvc-cover-speaker').value = selected;
    updateCover();
  }
  function updateCover() {
    const rvc = $('#voice-backend').value === 'rvc', compare = $('#voice-backend').value === 'compare';
    $('#rvc-cover-settings').classList.toggle('hidden', !(rvc || compare));
    const selectedVoice = voices.find(v => v.id === $('#rvc-cover-model').value);
    const profile = selectedVoice?.training?.pitch_profiles?.[$('#rvc-cover-speaker').value];
    const range = profile && profile.basis === 'training_continuous_f0' &&
      [profile.p5_hz,profile.median_hz,profile.p95_hz].every(Number.isFinite) &&
      profile.p5_hz >= 50 && profile.p5_hz <= profile.median_hz && profile.median_hz <= profile.p95_hz && profile.p95_hz <= 1100;
    $('#rvc-pitch-profile').textContent = !selectedVoice ? '选择音色后查看训练音域。' : selectedVoice.f0 === false ? '此模型未启用音高条件，不支持指定移调。' : range ? `训练素材主要音域约 ${Math.round(profile.p5_hz)}–${Math.round(profile.p95_hz)} Hz。由训练音高曲线估计，不是音色能演唱的硬性上下限。` : '此音色暂未记录训练音域。旧训练项目可点击继续训练，复用已完成结果并补充统计；导入模型可先试听原调与不同八度。';
    const pitch=$('#rvc-pitch-shift'), noPitch=selectedVoice?.f0 === false;
    if(noPitch!==pitch.disabled){
      if(noPitch){pitch.dataset.previousPitch=pitch.value;pitch.value='0';}
      else {pitch.value=pitch.dataset.previousPitch ?? '0';delete pitch.dataset.previousPitch;}
      pitch.disabled=noPitch;
      clearFieldMessage(pitch);
    }
    for (const button of document.querySelectorAll('[data-rvc-pitch]')) button.disabled = selectedVoice?.f0 === false;
    $('#voice-compare-hint').classList.toggle('hidden', !compare);
    $('#reference-drop-zone').classList.toggle('hidden', rvc);
    $('#reference-preview').classList.toggle('hidden', rvc || !inputHasSource($('#reference-file')));
    $('#seed-pitch-settings').classList.toggle('hidden', rvc);
    if (rvc) $('#reference-preview audio').pause();
    for (const id of ['voice-steps','voice-cfg','voice-auto-f0']) $(`#${id}`).closest('label').classList.toggle('hidden', rvc);
    refreshSeedPitch(); refreshRvcPitch();
    refreshCoverAction();
    savedValue('voice-backend', $('#voice-backend').value);
  }
  async function start(kind, request) {
    const modelJob = kind.startsWith('rvc_model_') || kind === 'rvc_storage_move';
    if (jobActive)throw new Error('请先等待当前音色任务结束。');
    if (!project && !modelJob) throw new Error('请先新建训练项目');
    const job = await post('/api/jobs',{kind,request:{...(modelJob ? {} : {project_id:project.id}),...request},source:'webui',result_panel:'voices',client_request_id:crypto.randomUUID()});
    lastJob = job.id; lastStatus = ''; savedValue('rvc-job',job.id);
    $('#rvc-job-log').classList.add('hidden');
    if (kind==='rvc_import')pendingImportId=job.id;
    jobActive=true;updateLocks();
    await poll();await refreshWorkspace();
  }
  async function poll() {
    if (!lastJob || polling) return;
    polling = true;
    const id=lastJob;
    try {
      const job=await api(`/api/jobs/${id}`),active=!TERMINAL.has(job.status);
      if(id!==lastJob)return;
      if(!active && id===pendingImportId){
        pendingImportId='';
        if(job.status==='complete' && !job.result?.errors?.length)clearImport();
      }
      jobActive=active;
      updateLocks();
      $('#rvc-job-tools').classList.remove('hidden');
      $('#rvc-resume').classList.toggle('hidden',!(['failed','cancelled'].includes(job.status) && ['rvc_train','rvc_import','rvc_separate','rvc_storage_move'].includes(job.kind)));
      $('#rvc-cancel').classList.toggle('hidden',!active);

      if (active) {
        const loss = job.stage === 'rvc_train' && job.losses ? Object.entries(job.losses).map(([key,value]) => `${key}: ${Number(value).toFixed(3)}`).join(' · ') : '';
        const progress = job.completed != null && job.total ? (job.kind === 'rvc_storage_move' ? `（${(job.completed/1024**3).toFixed(2)} / ${(job.total/1024**3).toFixed(2)} GB）` : `（${job.completed}/${job.total}）`) : '';
        notice(`${kindLabel(job.kind)}：${stageLabel(job.stage)}${job.epoch ? ` · 第 ${job.epoch}${job.epochs ? ` / ${job.epochs}` : ''} 轮` : ''}${progress}${loss ? `。最近训练损失：${loss}` : ''}。${job.message || '可查看日志或取消，已保存的检查点会保留。'}`);
      }
      else if (lastStatus !== job.status) {
        if (job.status === 'complete') {
          if (job.kind === 'rvc_storage_move') { storageDirty = false; storagePlan = null; $('#rvc-storage-apply').disabled = true; }
          const result = job.result || {}, extra = result.errors?.length ? `；${result.errors.length} 个文件未能导入：${result.errors.map(x => `${x.name}：${x.error}`).join('；')}` : '';
          const summary = job.kind==='rvc_import' ? `，已导入 ${result.imported?.length||0} 段，跳过重复素材 ${result.duplicates?.length||0} 段` : '';
          notice(`${kindLabel(job.kind)}已完成${summary}${extra}${result.review_required ? '。请试听分离后人声，再确认用于训练。' : ''}`); await refresh();
          if (result.backups?.length) $('#rvc-result').insertAdjacentHTML('beforeend',`<div class="result-card">原目录备份（尚未删除）：${result.backups.map(path => `<p>${e(path)}</p>`).join('')}</div>`);
          if (result.download_url && /^\/api\/rvc\/download\/[a-f0-9-]+\.zip$/.test(result.download_url)) $('#rvc-result').insertAdjacentHTML('beforeend',`<a class="ghost" href="${result.download_url}" download>下载音色 ZIP</a>`);
          if (result.voice?.id && savedValue('rvc-applied-job') !== job.id) {
            savedValue('rvc-voice',result.voice.id);
            savedValue('rvc-applied-job',job.id);
            window.dispatchEvent(new CustomEvent('rvc-voice-selected',{detail:{id:result.voice.id}}));
            if (job.kind === 'rvc_train') $('.tab[data-tab="cover"]').click();
          }
        } else notice(job.error || stageLabel(job.status),true);
      }
      lastStatus = job.status;
    } catch (error) {
      if(id!==lastJob)return;
      if(error.status===404 && !TERMINAL.has(lastStatus)){
        lastJob='';pendingImportId='';jobActive=false;
        savedValue('rvc-job','');
        $('#rvc-job-tools').classList.add('hidden');
        updateLocks();
      }
      notice(error.message,true);
    } finally { polling = false; }
  }
  const handle = fn => async event => { try { await fn(event); } catch (error) { notice(error.message,true); } };
  const exclusive = fn => handle(async event => {
    if (busy || jobActive) return;
    busy = true;
    readRevision++;
    updateLocks();
    try { await fn(event); }
    finally { busy = false; updateLocks(); }
  });
  for (const kind of ['projects','datasets','voices']) {
    $('#rvc-directory-'+kind).oninput=()=>{
      storageDirty=true;storageRevision++;storagePlan=null;updateLocks();
      $('#rvc-storage-plan').textContent='路径已更改，请重新预览迁移。';
    };
  }
  $('#rvc-storage-preview').onclick = handle(async () => {
    const rev=++storageRevision, directories=storageDirectories();
    storagePlan=null;updateLocks();
    $('#rvc-storage-plan').textContent='正在检查迁移路径…';
    let result;
    try { result=await post('/api/rvc/storage/preview',{directories}); }
    catch (error) {
      if(rev===storageRevision)$('#rvc-storage-plan').textContent='预览失败，请重试。'+error.message;
      return;
    }
    if(rev!==storageRevision)return;
    storagePlan={...result,directories};
    $('#rvc-storage-plan').innerHTML = storagePlan.changes.map(item => `<p>${e(item.source)} → ${e(item.target)}<br>${item.files} 个文件，约 ${(item.bytes / 1024**3).toFixed(2)} GB</p>`).join('') || '目录未发生变化。';
    updateLocks();
  });
  $('#rvc-storage-apply').onclick = exclusive(async () => {
    if (!storagePlan?.changes.length) throw new Error('请先预览迁移');
    if(JSON.stringify(storagePlan.directories)!==JSON.stringify(storageDirectories()))throw new Error('路径已更改，请先重新预览迁移。');
    await start('rvc_storage_move',{directories:storagePlan.directories});
  });
  $('#rvc-create').onclick = exclusive(async () => { project = await post('/api/rvc/projects',{name:$('#rvc-new-name').value || '我的音色'}); await refresh(); });
  $('#rvc-project').onchange = exclusive(async event => {
    const next=event.target.value;
    try {
      project = await api('/api/rvc/projects/'+next);
      savedValue('rvc-project',project.id);renderProject();
    } catch(error) {
      $('#rvc-project').value=project?.id||'';
      throw error;
    }
  });
  $('#rvc-refresh').onclick = exclusive(refresh);
  $('#rvc-open').onclick = handle(() => post('/api/rvc/open',{kind:'projects'}));
  $('#rvc-files').onchange = () => {clearLocalInputReference($('#rvc-files'));showPendingAsset();};
  $('#rvc-files').addEventListener('local-source-change',showPendingAsset);
  $('#rvc-add-speaker').onclick = exclusive(async () => {
    if(!project)throw new Error('请先新建训练项目');
    const input=$('#rvc-speaker-id');
    if(!input.reportValidity())return;
    const id=Number(input.value);
    if(project.speakers.some(s=>s.id===id))throw new Error('说话人 ID 已被使用，请选择其他编号。');
    await update({speakers:[...project.speakers,{id,name:$('#rvc-speaker-name').value}]});
  });
  $('#rvc-speakers').onclick = exclusive(event => { const button = event.target.closest('[data-remove-speaker]'); if (button) return update({speakers:project.speakers.filter(s => s.id !== Number(button.dataset.removeSpeaker))}); });
  $('#rvc-import').onclick = exclusive(async () => {
    if (!project) throw new Error('请先选择训练项目');
    const paths = [], names = {}, display_names = [];
    const files=[...$('#rvc-files').files], folder=$('#rvc-folder').value.trim();
    const speaker_id=Number($('#rvc-import-speaker').value),source_type=$('#rvc-source-type').value;
    const local = localInputReference($('#rvc-files'));
    if (local) { paths.push(local); display_names.push($('#rvc-files').dataset.localName || '资产库素材'); }
    if (!local && !files.length && !folder) throw new Error('请先选择音频素材或填写文件夹。');
    for (const file of files) {
      notice(`正在上传：${file.name}`);
      const upload = await api(`/api/uploads?filename=${encodeURIComponent(file.name)}`,{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:file}); paths.push(upload.path); names[upload.path] = file.name; display_names.push(file.name);
    }
    await start('rvc_import',{paths,names,display_names,folder,speaker_id,source_type});
  });
  $('#rvc-materials').onchange = exclusive(async event => {
    const field = event.target.dataset.field, id = event.target.closest('[data-material]')?.dataset.material;
    if (!id || !field) return;
    try { await update({materials:[{id,[field]:field === 'speaker_id' ? Number(event.target.value) : field === 'source_type' ? event.target.value : event.target.checked}]}); }
    catch (error) { renderProject();throw error; }
  });
  const removeMaterial=exclusive(button=>update({remove_material_ids:[button.dataset.remove]}));
  $('#rvc-materials').onclick=event=>{
    const button=event.target.closest('[data-remove]');
    if(button)return removeMaterial(button);
  };
  $('#rvc-separate').onclick = exclusive(async()=>{
    if(!project)throw new Error('请先新建训练项目');
    const material_ids=project.materials.filter(m=>m.enabled).map(m=>m.id);
    if(!material_ids.length)throw new Error('请先勾选需要分离的素材。');
    await start('rvc_separate',{material_ids});
  });
  async function checkTraining() {
    const options = {};
    for (const [id,field] of Object.entries(fields)) {
      const el=$('#rvc-'+id);
      if (!el.validity.valid) {
        const more=el.closest('details');if(more)more.open=true;
        el.reportValidity();
        throw new Error('请检查训练设置。'+el.validationMessage);
      }
      options[field]=el.type==='number' ? Number(el.value) : el.value;
    }
    await update({options});
    const result = await api(`/api/rvc/projects/${project.id}/preflight`), gib = value => (value / 1024**3).toFixed(1);
    if(pendingOptions.has(project.id))throw new Error('训练设置已更改，请重新检查。');
    $('#rvc-preflight').textContent = `额外空间预算约 ${gib(result.required_free_bytes_estimate)} GB，可用磁盘 ${gib(result.disk_free_bytes)} GB，可用内存 ${gib(result.ram_available_bytes)} GB${result.gpu ? `，GPU ${result.gpu.id} 可用显存 ${(result.gpu.free_mib / 1024).toFixed(1)} GB` : ''}。${[...result.errors,...result.warnings].join('；')}`;
    return result.ready;
  }
  $('#rvc-check-training').onclick = exclusive(checkTraining);
  $('#rvc-train').onclick = exclusive(async () => { if (await checkTraining()) await start('rvc_train',{}); });
  $('#rvc-cancel').onclick = handle(() => cancelJob(lastJob));
  $('#rvc-show-log').onclick = handle(async () => {
    const value = await api(`/api/jobs/${lastJob}/log`);
    $('#rvc-job-log').textContent = value.text || '日志暂为空';
    $('#rvc-job-log').classList.remove('hidden');
  });
  $('#rvc-resume').onclick = exclusive(async () => {
    const job = await post(`/api/jobs/${lastJob}/resume`,{});
    jobActive=true;updateLocks();
    lastJob = job.id; lastStatus = ''; savedValue('rvc-job',job.id);
    $('#rvc-job-log').classList.add('hidden');
    await poll(); await refreshWorkspace();
  });
  $('#rvc-model-import').onclick = exclusive(async () => {
    const files = [...$('#rvc-model-files').files], zip = files.filter(f => /\.zip$/i.test(f.name)), models = files.filter(f => /\.pth$/i.test(f.name)), indexes = files.filter(f => /\.index$/i.test(f.name));
    if (!(zip.length === 1 && files.length === 1) && !(zip.length === 0 && models.length === 1 && indexes.length > 0)) throw new Error('请选择一个 ZIP，或一个 PTH 与对应的 INDEX');
    if (new Set(files.map(f => f.name)).size !== files.length) throw new Error('文件名重复，请为不同说话人的 index 使用不同文件名');
    let mapping = {};
    if (!zip.length) {
      const value = $('#rvc-model-indices').value.trim();
      if (value) mapping = JSON.parse(value);
      else if (indexes.length === 1) mapping = {'0':indexes[0].name};
      else throw new Error('多个 INDEX 需要填写说话人 ID 与文件名的映射');
      if (!mapping || Array.isArray(mapping) || typeof mapping !== 'object' || !Object.keys(mapping).length || Object.entries(mapping).some(([sid,name]) => !/^\d+$/.test(sid) || !indexes.some(f => f.name === name))) throw new Error('index 映射中的 ID 或文件名无效');
    }
    const uploaded = {};
    for (const file of files) {
      notice(`正在上传模型文件：${file.name}`);
      uploaded[file.name] = (await api(`/api/rvc-upload?filename=${encodeURIComponent(file.name)}`,{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:file})).path;
    }
    await start('rvc_model_import',{name:$('#rvc-model-name').value.trim() || undefined,...(zip.length ? {archive:uploaded[zip[0].name]} : {model:uploaded[models[0].name],indices:Object.fromEntries(Object.entries(mapping).map(([sid,name]) => [sid,uploaded[name]]))})});
  });
  $('#rvc-library').onclick = handle(async event => {
    const id = event.target.closest('[data-use-voice]')?.dataset.useVoice;
    if (id) { savedValue('rvc-voice',id); window.dispatchEvent(new CustomEvent('rvc-voice-selected',{detail:{id}})); $('.tab[data-tab="cover"]').click(); }
    const button = event.target.closest('[data-voice-action]');
    if (!button) return;
    const voiceId = button.dataset.voiceId, action = button.dataset.voiceAction, voice = voices.find(v => v.id === voiceId);
    if (action === 'export') return exclusive(()=>start('rvc_model_export',{voice_id:voiceId}))(event);
    let data = {};
    if (action === 'rename') { const name = await uiPrompt('音色名称',voice.name); if (name === null) return; data = {name}; }
    if (action === 'remove' && !await uiConfirm(`移除「${voice.name}」？模型会保留在音色库的 .trash 文件夹，训练素材不受影响。`,'移除音色','移除')) return;
    const result = await post(`/api/rvc/voices/${voiceId}/${action}`,data);
    if (result.recovery_directory) notice(`音色已移除，可从此目录恢复：${result.recovery_directory}`);
    await refresh();
  });
  $('#voice-backend').value = ['rvc','compare'].includes(savedValue('voice-backend')) ? savedValue('voice-backend') : 'seed-vc';
  $('#voice-backend').onchange = updateCover;
  $('#rvc-cover-model').onchange = () => { savedValue('rvc-voice',$('#rvc-cover-model').value); renderCoverSpeakers(); };
  $('#rvc-cover-speaker').onchange = updateCover;
  $('#rvc-disable-index').onclick = () => { $('#rvc-index-rate').value = '0'; clearFieldMessage($('#rvc-index-rate')); };
  $('#rvc-cover-train').onclick = () => $('.tab[data-tab="voices"]').click();
  window.addEventListener('rvc-voice-selected', event => {
    $('#voice-backend').value = 'rvc'; $('#rvc-cover-model').value = event.detail.id;
    if (!$('#cover-abc').value.trim()) window.setCoverMode?.('direct');
    renderCoverSpeakers();
  });
  $('.tab[data-tab="voices"]').addEventListener('click',handle(()=>{if(!busy)return refresh();}));
  refresh().catch(error => notice(error.message,true));
  setInterval(() => { if (!busy && lastJob && !TERMINAL.has(lastStatus)) poll(); },1500);
})();
