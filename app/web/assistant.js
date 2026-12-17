/* Standalone WebUI only. Drafts are revisioned; credentials never enter them. */
const assistant = {config: null, defaults: {}, result: null, job: null, starting: false, startingDone: Promise.resolve(), polling: false, pollToken: 0, pollingJobId: '', pollingProjectId: '', originalLyrics: '', resultEdited: false, resultJobId: null,
  drafts: {}, providers: {}, localModels: [], remoteModels: {}, providerSelections: {}, providerBaseUrls: {}, providerCredentials: {}, providerCredentialScopes: {}, providerBudgets: {}, activeProvider: null, credential: null, modelRefreshBusy: false, modelRefreshRevision: 0,
  ticks: {assistant: 0, create: 0, plan: 0, cover: 0}, queues: {}, timers: {}, undo: null, sending: null,
  projectId: '', baselines: {}, switchQueue: Promise.resolve()};
const assistantPost = (path, value) => api(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(value)});
const assistantText = (id, text) => { $(id).textContent = text; };
const cloneText = value => JSON.parse(JSON.stringify(value));
const CUSTOM_MODEL = '__custom__';
const ABC_COMPOSE = '自动创作 ABC（T8 LLM）/ Compose';
const optionLabels = new Map([
  ['AUTO（有词保留，无词创作）','自动判断（有词保留，无词创作）'],
  ['生成新歌词 / New lyrics','生成新歌词'], ['严格保留歌词 / Preserve','严格保留歌词'],
  ['定向改词 / Edit section','定向修改指定段落'], ['纯器乐 / Instrumental','纯器乐'],
  ['自动创作 ABC（T8 LLM）/ Compose','由 AI 自动创作 ABC'],
  ['交给下游 YuE2 规划（ABC 留空）/ Downstream','交给 YuE2 规划（ABC 留空）'],
  ['标准 / Standard','标准'], ['创作审校 / Reviewed','加强审校'],
  ['保留 / Preserve','保留'], ['去和弦，保留双声部旋律 / Strip chords','去除和弦，保留双声部旋律'],
  ['strict','严格遵循'], ['balanced','平衡'], ['creative','自由创作']
]);
const optionLabel = value => optionLabels.get(value) || value;
// Generation budget and loading mode belong to this browser, not individual drafts.
const sharedGenerationField = el => el.matches?.('[data-generation-memory],[data-generation-loading]');
const formFields = form => Object.fromEntries([...form.elements].filter(el => el.name && !sharedGenerationField(el)).map(el => [el.name, el.type === 'checkbox' ? el.checked : el.type === 'number' ? Number(el.value) : el.value]));
function putFields(form, fields) {
  for (const [key, value] of Object.entries(fields || {})) {
    const el = form.elements.namedItem(key); if (!el || sharedGenerationField(el)) continue;
    clearFieldMessage(el);
    if (el.type === 'checkbox') el.checked = Boolean(value); else el.value = value ?? '';
  }
}
function assistantValues() {
  const values = {...assistant.defaults, ...formFields($('#assistant-form'))};
  if ($('#assistant-form').elements.lyrics.value === assistant.originalLyrics.replace(/\r\n?/g, '\n')) values.lyrics = assistant.originalLyrics;
  return values;
}
function readAssistantResult() {
  if (!assistant.result) return null;
  const r = {...assistant.result};
  for (const key of ['style', 'lyrics', 'abc']) {
    const text = $(`#assistant-result-${key}`).value;
    r[key] = String(r[key] || '').replace(/\r\n?/g, '\n') === text ? r[key] : text;
  }
  return r;
}
function captureDraft(panel) {
  if (panel === 'assistant') return {defaults_version: 2, values: assistantValues(), result: readAssistantResult(), job_id: assistant.job?.id || null, result_edited: assistant.resultEdited, result_job_id: assistant.resultJobId};
  const yue2_model = window.yue2Models.value(panel);
  if (panel === 'create') {const form=formFields($('#create-form')),model=$('#create-form [data-style-model]');if(model?.dataset.pendingModelId)form.style_model_asset_id=model.dataset.pendingModelId;return {yue2_model, form, ace:window.aceStudio?.draft(panel)};}
  if (panel === 'plan') return {yue2_model, ace:window.aceStudio?.draft(panel), form: formFields($('#plan-form')), abc: $('#plan-abc').value,
    exact: $('#plan-exact').checked, plan: planState ? {source: planState.source || 'saved_exact', abc_status: planState.abc_status || null, plan_dir: planState.plan_dir || null, request: planState.request || {}} : null};
  return {yue2_model, ace:window.aceStudio?.draft(panel), abc: $('#cover-abc').value, lyrics: $('#cover-lyrics').value, style: $('#cover-style').value,
    seed: $('#cover-seed').value, random_seed: $('#cover-random-seed').checked, last_seed: $('#cover-seed-used').dataset.seed || null,
    mode: $('#cover-mode').value, instrumental: $('#cover').dataset.instrumental === 'true', visible: !$('#cover-review').classList.contains('hidden')};
}
function applyDraft(panel, draft) {
  if (!draft || !Object.keys(draft).length) return;
  window.aceStudio?.restore(panel,draft.ace);
  if (panel === 'assistant') {
    putFields($('#assistant-form'), draft.values);
    assistant.originalLyrics = draft.values?.lyrics || '';
    if (draft.result) showAssistantResult(draft.result);
    assistant.resultEdited = Boolean(draft.result_edited); assistant.resultJobId = draft.result_job_id || null;
    if (draft.job_id) assistant.job = {id: draft.job_id};
  } else if (panel === 'create') {
    const model=$('#create-form [data-style-model]'),id=String(draft.form?.style_model_asset_id||'');
    if(model){delete model.dataset.pendingModelId;if(id&&![...model.options].some(option=>option.value===id))model.dataset.pendingModelId=id;}
    putFields($('#create-form'), draft.form);
    window.yue2Models.restore('create', draft.yue2_model, !draft.yue2_model);
    updateInstrumental('create');
  } else if (panel === 'plan') {
    putFields($('#plan-form'), draft.form);
    planState = draft.plan || null;
    window.yue2Models.restore('plan', draft.yue2_model || planState?.request?.yue2_model);
    $('#plan-abc').value = draft.abc || '';
    showPlanAbcStatus('');
    const imported = planState?.source === 'imported_abc';
    $('#plan-exact').checked = Boolean(draft.exact && !imported);
    $('#plan-exact').disabled = imported;
    $('#plan-abc').disabled = $('#plan-exact').checked;
    $('#plan-badge').textContent = imported && planState?.abc_status && planState.abc_status !== 'validated' ? '未校验导入谱 · 请先修改' : imported ? '外部导入谱 · 重新生成' : '原始计划';
    $('#plan-workbench').classList.toggle('hidden', !planState);
    updateInstrumental('plan');
  } else {
    for (const key of ['abc', 'lyrics', 'style', 'seed']) if (draft[key] !== undefined) {
      const input = $(`#cover-${key}`);
      clearFieldMessage(input);
      input.value = draft[key];
    }
    window.yue2Models.restore('cover', draft.yue2_model);
    $('#cover-random-seed').checked = draft.random_seed === true;
    window.setCoverSeedUsed?.(draft.last_seed);
    window.refreshCoverSeedMode?.();
    $('#cover').dataset.instrumental = String(Boolean(draft.instrumental));
    $('#cover-review').classList.toggle('hidden', !draft.visible);
    window.setCoverMode?.(draft.mode || 'generate');
    updateInstrumental('cover');
  }
}
const unsavedPanels = new Set();
function draftNotice(panel,message=''){
  if(panel==='assistant'){assistantText('#assistant-draft-status',message||'草稿已保存');return;}
  const parent=$('#'+panel);
  let node=parent.querySelector('.draft-warning');
  if(!message){node?.remove();return;}
  if(!node){
    node=document.createElement('div');node.className='draft-warning';node.setAttribute('role','alert');
    const retry=document.createElement('button');retry.type='button';retry.className='ghost compact';retry.textContent='重试保存';
    retry.onclick=()=>flushPanel(panel);
    const backup=document.createElement('button');backup.type='button';backup.className='ghost compact';backup.textContent='下载本页草稿';
    backup.onclick=()=>downloadText('T8-'+panel+'-'+Date.now()+'.json',JSON.stringify(captureDraft(panel),null,2));
    const reload=document.createElement('button');reload.type='button';reload.className='ghost compact';reload.textContent='载入已保存版本';
    reload.onclick=async()=>{
      const project=assistant.projectId,tick=assistant.ticks[panel];
      if(!await uiConfirm('将用已保存的草稿替换本页编辑。若要保留本页内容，请先取消并下载本页草稿。','载入已保存版本','载入'))return;
      if(project!==assistant.projectId||tick!==assistant.ticks[panel])return;
      reload.disabled=true;
      try{
        const latest=(await api(draftEndpoint(project)))[panel];
        if(!latest||latest.error)throw new Error(latest?.error||'未找到已保存版本');
        if(project!==assistant.projectId||tick!==assistant.ticks[panel]||!node.isConnected)return;
        clearTimeout(assistant.timers[panel]);delete assistant.timers[panel];
        resetDraftPanel(panel);applyDraft(panel,latest.draft);assistant.drafts[panel]=latest;
        assistant.ticks[panel]++;unsavedPanels.delete(panel);node.remove();
        if(panel==='plan')await checkRestoredPlan();
      }catch(error){alert('无法载入草稿 · '+error.message);}
      finally{reload.disabled=false;}
    };
    node.append(document.createElement('span'),backup,retry,reload);
    parent.prepend(node);
  }
  const conflict=message.includes('其他页面更新');
  node.firstChild.textContent=conflict?'草稿未保存 · 其他页面更新了这份草稿。本页编辑仍保留，可先下载备份。':message;
  node.children[2].hidden=conflict;
  node.children[3].hidden=!conflict;
}
function savePanel(panel, value, leaving=false) {
  if (assistant.drafts[panel]?.error) return Promise.reject(new Error(assistant.drafts[panel].error));
  const snapshot = cloneText(value || captureDraft(panel));
  const project=assistant.projectId,tick=assistant.ticks[panel];
  const operation = (assistant.queues[panel] || Promise.resolve()).catch(() => {}).then(async () => {
    if(project!==assistant.projectId) throw new Error('项目已经切换，已停止写入旧草稿');
    const revision = assistant.drafts[panel]?.revision ?? 0;
    const body=JSON.stringify({panel, project_id:project, revision, draft:snapshot});
    const saved=await api('/api/assistant/drafts',{method:'POST',headers:{'Content-Type':'application/json'},
      body,keepalive:leaving && new Blob([body]).size<60000});
    if(project!==assistant.projectId)return saved;
    assistant.drafts[panel] = saved;
    if(tick===assistant.ticks[panel]){
      unsavedPanels.delete(panel);
      if(panel!=='assistant')draftNotice(panel);
    }
    return saved;
  });
  assistant.queues[panel] = operation;
  return operation;
}
function flushPanel(panel,leaving=false) {
  clearTimeout(assistant.timers[panel]);
  delete assistant.timers[panel];
  const project=assistant.projectId;
  return savePanel(panel,undefined,leaving).then(()=>{
    if(project===assistant.projectId && panel==='assistant') draftNotice(panel);
  }).catch(error=>{
    if(project===assistant.projectId)draftNotice(panel,'草稿未保存 · '+error.message);
  });
}
function changedDraft(panel) {
  assistant.ticks[panel]++;
  unsavedPanels.add(panel);
  clearTimeout(assistant.timers[panel]);
  assistant.timers[panel]=setTimeout(()=>flushPanel(panel),650);
}
function flushPendingDrafts(){
  for (const panel of Object.keys(assistant.timers)) flushPanel(panel,true);
}
document.addEventListener('visibilitychange',()=>{if(document.hidden)flushPendingDrafts();});
window.addEventListener('pagehide',flushPendingDrafts);
window.assistantDraftRevision = panel => assistant.ticks[panel];
window.assistantDraftChanged = changedDraft;
window.assistantCaptureDraft = captureDraft;
function draftEndpoint(projectId = assistant.projectId) {
  return '/api/assistant/drafts' + (projectId ? `?project_id=${encodeURIComponent(projectId)}` : '');
}
function resetDraftPanel(panel) {
  if (panel === 'assistant') {
    assistant.result = null; assistant.job = null; assistant.resultEdited = false; assistant.resultJobId = null;
    $('#assistant-result').classList.add('hidden'); $('#assistant-progress').replaceChildren();
  } else if (panel === 'plan') {
    planState = null; $('#plan-workbench').classList.add('hidden'); $('#plan-abc').value = '';
  } else if (panel === 'cover') {
    $('#cover-review').classList.add('hidden');
  }
  applyDraft(panel, cloneText(assistant.baselines[panel] || {}));
}
async function checkRestoredPlan() {
  const plan = planState;
  if (plan?.source !== 'saved_exact') return;
  const project = assistant.projectId, tick = assistant.ticks.plan;
  const current = () => planState === plan && project === assistant.projectId && tick === assistant.ticks.plan;
  let available = false;
  if (plan.plan_dir) {
    try {
      const state = await assistantPost('/api/assistant/check-plan', {plan_dir: plan.plan_dir});
      if (typeof state?.available !== 'boolean') throw new Error('未返回校验状态');
      available = state.available;
    } catch (error) {
      if (current()) showPlanAbcStatus('原计划暂时无法核实，已保留原设置。请稍后刷新重试。' + error.message, true);
      return;
    }
  }
  if (!current() || available) return;
  // Keep the saved reference intact until the user edits the fallback.
  planState = {...plan, source: 'imported_abc'};
  $('#plan-exact').checked = false;
  $('#plan-exact').disabled = true;
  $('#plan-abc').disabled = false;
  assistantText('#plan-badge', '原计划不可用 · 可用当前 ABC 重新生成');
}
async function flushDrafts(panels) {
  for (const panel of panels) {
    clearTimeout(assistant.timers[panel]);
    delete assistant.timers[panel];
  }
  await Promise.all(panels.map(async panel=>{
    await assistant.queues[panel]?.catch(()=>{});
    if(unsavedPanels.has(panel))await savePanel(panel);
  }));
}
window.assistantFlushDrafts = async () => {
  await assistant.startingDone;
  await assistant.switchQueue.catch(()=>{});
  await flushDrafts(['create','plan','cover','assistant']);
};
async function switchAssistantProject(projectId) {
  await assistant.startingDone;
  projectId = String(projectId || '');
  if (projectId === assistant.projectId) return;
  const previousProjectId=assistant.projectId,previousJobId=assistant.job?.id||'';
  assistant.pollToken++;
  assistant.polling = false;
  assistant.pollingJobId = '';
  assistant.pollingProjectId = '';
  applyAssistantActionState();
  const panels=['create','plan','cover','assistant'],elements=panels.map(panel=>$(`#${panel}`));
  elements.forEach(element=>element.inert=true);
  try {
    await flushDrafts(panels);
    const drafts = await api(draftEndpoint(projectId));
    assistant.undo = null;
    $('#assistant-transfer-notice').classList.add('hidden');
    assistant.projectId = projectId;
    assistant.queues = {};
    assistant.drafts = drafts;
    for (const selector of ['#cover-file','#reference-file']) {
      const input=$(selector); clearLocalInputReference(input); input.value='';
      input.dispatchEvent(new CustomEvent('local-source-change',{bubbles:true}));
    }
    for (const panel of panels) {
      resetDraftPanel(panel); applyDraft(panel, drafts[panel]?.draft); assistant.ticks[panel]++;
    }
    await checkRestoredPlan();
    assistantText('#assistant-draft-status', projectId ? '已切换到当前项目的独立草稿' : '已切换到未归档草稿');
    await restoreAssistantJobForCurrentScope().catch(error=>assistantText('#assistant-progress',`任务状态读取失败：${error.message}，稍后可刷新恢复。`));
  } catch(error) {
    if(assistant.projectId===previousProjectId&&previousJobId){assistant.job={id:previousJobId};await restoreAssistantJobForCurrentScope().catch(()=>{});}
    throw error;
  } finally { elements.forEach(element=>element.inert=false); }
}
window.assistantSwitchProject = projectId => {
  const operation=assistant.switchQueue.catch(()=>{}).then(()=>switchAssistantProject(projectId));
  assistant.switchQueue=operation;
  return operation;
};
function updateInstrumental(panel) {
  if (panel === 'cover') {
    refreshCoverAction();
    return;
  }
  const form = $(`#${panel}-form`);
  const instrumental = form.elements.instrumental?.checked || false;
  form.elements.lyrics.required = !instrumental;
}
function addInstrumentalControl(panel) {
  const form = $(`#${panel}-form`), label = document.createElement('label');
  label.className = 'check wide';
  label.innerHTML = '<input name="instrumental" type="checkbox">纯器乐（允许歌词为空）';
  form.elements.lyrics.closest('label').after(label);
}
function showAssistantResult(result) {
  assistant.resultEdited = false;
  assistant.resultJobId = assistant.job?.id || null;
  assistant.result = {style: result.style || '', lyrics: result.lyrics || '', abc: result.abc || '',
    cot: result.cot || result.request?.cot || assistantValues().cot, instrumental: result.instrumental ?? result.fields?.instrumental ?? false,
    abc_status: result.abc_status || 'not_requested', outcome: result.outcome || 'in_progress',
    report: result.report || {}, requests: result.requests || 0};
  $('#assistant-result').classList.remove('hidden');
  for (const key of ['style', 'lyrics', 'abc']) $(`#assistant-result-${key}`).value = assistant.result[key];
  const partial = result.outcome === 'partial_success';
  assistantText('#assistant-outcome', partial ? '部分完成 · 已保留可用内容' : result.outcome === 'success' ? '创作完成' : '已保存的创作内容');
  assistantText('#assistant-result-note', '文本与谱面检查不等于听感验收。发送仅填入目标页面，不会自动开始制作音频。');
  renderAbcState();
  const compose = $('#assistant-compose-abc');
  compose.classList.toggle('hidden', (Boolean(assistant.result.abc.trim()) && assistant.result.abc_status !== 'failed') || assistant.result.cot === 'off');
  compose.textContent = assistant.result.abc_status === 'failed' ? '重新生成 ABC' : '补写 ABC';
  assistantText('#assistant-report', JSON.stringify(result.report || result, null, 2));
}
function renderAbcState() {
  const labels = {validated: 'ABC 已通过原生格式校验；编辑后需要重新校验。', failed: '已保留模型返回的 ABC，但未通过原生格式校验。仍可原样发送到乐谱计划的 ABC 提示词框，也可以下载、修改或点“重新生成 ABC”。',
    downstream_yue2: 'ABC 留空：将在目标页面交给 YuE2 规划。', off: '当前选择不用谱面。', pending: 'ABC 已修改，请重新校验。未校验的谱面可先发送到乐谱计划编辑。',
    not_requested: '尚未生成 ABC。'};
  const status = assistant.result?.abc_status || 'not_requested';
  const reason = status === 'failed' ? String(assistant.result?.report?.abc?.error || '').trim().slice(0, 500) : '';
  $('#assistant-abc-status').dataset.state = status;
  assistantText('#assistant-abc-status', (labels[status] || '谱面状态待检查') + (reason ? ` 失败原因：${reason}` : ''));
}
function configFromForm() {
  const values = formFields($('#assistant-config-form'));
  values.credential_id = assistantCurrentCredential();
  values.extra_parameters = JSON.parse($('#assistant-extra').value || '{}');
  return values;
}
function assistantModelScope(config = null) {
  const provider = config?.provider || $('#assistant-provider').value;
  if (provider === 'local') return 'local';
  const base = String(provider === 'compatible' ? config?.base_url ?? $('#assistant-base-url').value : assistant.providers[provider]?.base_url || '').trim().replace(/\/+$/, '');
  try {
    const path = new URL(base).pathname;
    const chat = base.endsWith('/chat/completions') ? base : base + (/\/v\d+$/i.test(path) ? '/chat/completions' : '/v1/chat/completions');
    return `${provider}:${chat}`;
  } catch { return `${provider}:${base}`; }
}
function assistantCurrentCredential() {
  const provider = $('#assistant-provider').value;
  return assistant.providerCredentialScopes[provider] === assistantModelScope() ? assistant.providerCredentials[provider] || '' : '';
}
function assistantModelListKey(config = null) {
  return `${assistantModelScope(config)}:${config?.credential_id ?? assistantCurrentCredential()}`;
}
function assistantRemoteModels() {
  const key = assistantModelListKey();
  if (assistant.remoteModels[key]) return assistant.remoteModels[key];
  try {
    const cached = JSON.parse(savedValue(`assistant-model-list:${assistantModelScope()}`) || 'null');
    const saved = cached?.models;
    if (cached?.credential_id === assistantCurrentCredential() && Array.isArray(saved) && saved.length <= 500 && saved.every(id => typeof id === 'string' && id.trim() && id.length <= 512)) {
      return assistant.remoteModels[key] = saved.map(id => ({id, label: id}));
    }
  } catch { /* An unavailable or damaged cache must not prevent manual setup. */ }
  return null;
}
function assistantCredentialError(message) {
  return /API\s*Key|API\s*凭据|凭据不存在|凭据待补|重新填写/.test(String(message || ''));
}
function openAssistantSettings(focus = true) {
  const settings = $('#assistant-settings');
  settings.open = true;
  settings.scrollIntoView({behavior: 'smooth', block: 'start'});
  if (focus) requestAnimationFrame(() => ($('#assistant-provider').value === 'local' || (assistantCurrentCredential() || $('#assistant-key').value.trim()) && !$('#assistant-model').value.trim() ? $('#assistant-model-choice') : $('#assistant-key')).focus());
}
function assistantChannelReady() {
  const provider=$('#assistant-provider').value||assistant.config?.provider||'seedance';
  return Boolean($('#assistant-model').value.trim()) && (provider==='local'||Boolean($('#assistant-key').value.trim()||assistantCurrentCredential()));
}
function applyAssistantActionState() {
  const ready=assistantChannelReady(),disabled=assistant.starting||assistant.polling||assistant.modelRefreshBusy||!ready;
  const missingHint=$('#assistant-provider').value==='local'?'请先选择本地 GGUF 模型':'请先设置当前渠道的 API Key，并选择或手动填写模型 ID';
  for(const selector of ['#assistant-generate','#assistant-test','#assistant-retry','#assistant-compose-abc']){
    const button=$(selector);if(!button)continue;button.disabled=disabled;
    button.title=!ready?missingHint:assistant.starting?'正在提交任务，请稍候':assistant.modelRefreshBusy?'正在刷新模型列表，请稍候':assistant.polling?'当前创作任务结束后可再次操作':selector==='#assistant-test'?'测试当前选定模型的聊天连接，可能产生 API 费用；获取列表请点刷新模型':'';
  }
  const remove=$('#assistant-delete-key'),provider=$('#assistant-provider').value;
  if(remove)remove.disabled=!assistant.providerCredentials[provider]||assistant.starting||assistant.polling||assistant.modelRefreshBusy;
  for (const selector of ['#assistant-save-config', '#assistant-refresh-models']) $(selector).disabled = assistant.starting||assistant.modelRefreshBusy;
}
function renderAssistantChannelStatus() {
  const provider = $('#assistant-provider').value || assistant.config?.provider || 'seedance';
  const details = assistant.providers[provider] || {};
  const savedProvider = assistant.config?.provider === provider;
  const isLocal = provider === 'local';
  const pendingKey=Boolean($('#assistant-key').value.trim());
  const hasCredential = pendingKey || Boolean(assistantCurrentCredential());
  const ready = assistantChannelReady();
  const card = $('#assistant-channel-status'), signup = $('#assistant-status-signup');
  card.dataset.state = ready ? 'ready' : 'missing';
  if (isLocal) {
    assistantText('#assistant-channel-title', ready ? '本地 LLM 已选择' : '请先选择本地 GGUF 模型');
    assistantText('#assistant-channel-detail', ready ? `${$('#assistant-model').value}；保存后可测试模型连接。` : '本地模式无需 API Key，请选择 GGUF 文件并保存设置。');
    $('#assistant-open-settings').textContent = ready ? '更改本地模型' : '设置本地 GGUF';
  } else {
    assistantText('#assistant-channel-title', ready ? 'AI 创作渠道已配置' : hasCredential ? '请先选择或填写模型 ID' : '开始创作前，请先设置 API Key');
    assistantText('#assistant-channel-detail', ready ? `${details.label || '当前渠道'} · ${$('#assistant-model').value}；${pendingKey?'API Key 待随本次操作保存':'凭据已就绪'}。` : hasCredential ? '点击“保存设置 / 刷新模型”获取模型列表；渠道不提供列表时，选择“自定义输入模型”填写完整 ID。' : `当前渠道：${details.label || 'API'}。填写该地址对应的 API Key 后才能生成歌词、曲风或 ABC。`);
    $('#assistant-open-settings').textContent = ready ? '更改渠道 / API Key' : hasCredential ? '选择模型' : '设置 API Key';
  }
  signup.classList.toggle('hidden', isLocal || !details.signup_url);
  signup.href = details.signup_url || '#';
  signup.textContent = details.signup_url ? `获取${details.label || ''} API Key` : '';
  assistantText('#assistant-capability', ready ? (isLocal ? '本地模型待连接测试' : 'API 凭据已就绪') : (isLocal ? '尚未选择 GGUF' : hasCredential ? '尚未选择模型' : '尚未配置 API Key'));
  if (!ready && !isLocal && savedProvider) $('#assistant-settings').open = true;
  applyAssistantActionState();
}
function appendAssistantError(target, message) {
  const box = document.createElement('div'); box.className = assistantCredentialError(message) ? 'assistant-credential-error' : 'assistant-inline-note';
  const error = document.createElement('p'); error.textContent = message; box.append(error);
  if (assistantCredentialError(message)) {
    assistant.credential = {...(assistant.credential || {}), required: true, available: false, reason: 'missing'};
    renderAssistantChannelStatus();
    const action = document.createElement('button'); action.type = 'button'; action.className = 'primary compact'; action.textContent = '设置 API Key'; action.onclick = () => openAssistantSettings(true); box.append(action);
  }
  target.append(box);
}
function showAssistantError(message) {
  const target = $('#assistant-progress'); target.replaceChildren(); appendAssistantError(target, message);
}
function renderAssistantModels() {
  const provider = $('#assistant-provider').value;
  const details = assistant.providers[provider] || {};
  const items = provider === 'local' ? assistant.localModels :
    (assistantRemoteModels() || (details.models || []).map(id => ({id, label: id})));
  const seen = new Set(), options = [];
  for (const item of items) {
    const id = typeof item === 'string' ? item : item.id;
    if (!id || seen.has(id)) continue;
    seen.add(id);
    const opt = document.createElement('option'); opt.value = id;
    opt.textContent = typeof item === 'string' ? item : item.label || id;
    options.push(opt);
  }
  const suggestions = options.map(option => option.cloneNode(true));
  const custom = document.createElement('option'); custom.value = CUSTOM_MODEL; custom.textContent = '自定义输入模型'; options.push(custom);
  const current = $('#assistant-model').value.trim();
  $('#assistant-model-choice').replaceChildren(...options);
  $('#assistant-model-choice').value = current && seen.has(current) ? current : CUSTOM_MODEL;
  $('#assistant-models').replaceChildren(...suggestions);
  $('#assistant-custom-model-field').classList.toggle('hidden', $('#assistant-model-choice').value !== CUSTOM_MODEL);
}
function assistantModelChoiceChanged(focus = true) {
  const choice = $('#assistant-model-choice').value;
  const custom = choice === CUSTOM_MODEL;
  $('#assistant-custom-model-field').classList.toggle('hidden', !custom);
  $('#assistant-model').value = custom ? '' : choice;
  assistant.providerSelections[$('#assistant-provider').value] = $('#assistant-model').value;
  if (custom && focus) $('#assistant-model').focus();
  renderAssistantChannelStatus();
}
function providerChanged() {
  assistant.modelRefreshRevision++;
  const provider = $('#assistant-provider').value;
  const previous = assistant.activeProvider;
  if (previous) {
    assistant.providerSelections[previous] = $('#assistant-model').value;
    assistant.providerBaseUrls[previous] = $('#assistant-base-url').value;
    assistant.providerBudgets[previous] = Number($('#assistant-config-form').elements.max_tokens.value);
  }
  assistant.activeProvider = provider;
  const details = assistant.providers[provider] || {};
  $$('[data-api-config]').forEach(el => el.classList.toggle('hidden', provider === 'local'));
  $$('[data-local-config]').forEach(el => el.classList.toggle('hidden', provider !== 'local'));
  $('#assistant-base-url').disabled = provider !== 'compatible';
  $('#assistant-base-url').value = details.base_url || assistant.providerBaseUrls[provider] || '';
  if (previous !== provider || !$('#assistant-model').value.trim()) {
    const localDefault = assistant.localModels.find(item => item.id === details.default_model)?.id || assistant.localModels[0]?.id;
    $('#assistant-model').value = assistant.providerSelections[provider] || details.default_model || (provider === 'local' ? localDefault || '' : '');
  }
  if (previous && previous !== provider) {
    $('#assistant-config-form').elements.max_tokens.value = assistant.providerBudgets[provider] ?? (provider === 'local' ? 4096 : 32768);
  }
  const signup = $('#assistant-signup');
  signup.classList.toggle('hidden', !details.signup_url);
  signup.href = details.signup_url || '#';
  signup.textContent = provider === 'seedance' ? '获取贞贞平价小屋 API Key' : provider === 'workshop' ? '获取贞贞 AI 工坊 API Key' : '';
  $('#assistant-refresh-models').textContent = provider === 'local' ? '刷新本地 GGUF 模型' : '获取模型列表';
  renderAssistantModels();
  const cached = provider === 'local' ? null : assistantRemoteModels();
  assistantText('#assistant-model-list-status', cached ? `已恢复 ${cached.length} 个模型；可再次刷新` : details.models?.length && provider !== 'local' ? `已提供 ${details.models.length} 个渠道默认模型` : provider === 'compatible' ? '填写地址和 API Key 后，点击“保存设置 / 刷新模型”获取列表；也可手动填写模型 ID。' : '');
  if (previous && previous !== provider && assistant.config?.provider !== provider) {
    assistantText('#assistant-config-status', provider === 'local' ? '已切换为本地模式，请保存设置' : '已切换渠道，请填写该渠道对应的 API Key');
  }
  renderAssistantChannelStatus();
}
async function saveAssistantConfig() {
  let config = configFromForm();
  const scope = assistantModelScope(config);
  const key = $('#assistant-key').value;
  if (key) {
    const saved = await assistantPost('/api/assistant/credentials', {api_key: key, config, remember: $('#assistant-remember-key').checked});
    config.credential_id = saved.credential_id;
    assistant.providerCredentials[config.provider] = saved.credential_id;
    assistant.providerCredentialScopes[config.provider] = scope;
    if (assistantModelScope() === scope && $('#assistant-key').value === key) $('#assistant-key').value = '';
  }
  const info = await assistantPost('/api/assistant/config', config);
  assistant.config = info.config;
  assistant.credential = info.credential;
  updateModelInfo(info);
  renderAssistantChannelStatus();
  assistantText('#assistant-config-status', '设置已保存' + (config.credential_id ? ' · 已关联凭据' : ''));
  return info.config;
}
function updateModelInfo(info) {
  assistant.providers = info.providers || assistant.providers;
  assistant.localModels = info.models.map(model => ({id: model.id,
    label: [model.architecture, `${(model.bytes / 2**30).toFixed(1)} GiB`, model.context_length ? `上下文 ${model.context_length}` : '', model.shards > 1 ? `${model.shards} 个分片` : '', model.error].filter(Boolean).join(' · ')}));
  renderAssistantModels();
  assistantText('#assistant-capability', info.local_runtime ? `${info.local_gpu_offload ? '本地 CUDA 环境已就绪' : '本地环境仅通过 CPU 检查'}，需通过模型连接测试` : '本地 GGUF 环境未完成安装 · API 可用');
}
async function refreshAssistantModels() {
  if (assistant.modelRefreshBusy) return;
  const scope = assistantModelScope(), revision = assistant.modelRefreshRevision;
  const isCurrent = () => assistantModelScope() === scope && assistant.modelRefreshRevision === revision;
  let saved = false;
  assistant.modelRefreshBusy = true;
  applyAssistantActionState();
  assistantText('#assistant-config-status', '正在保存设置…');
  try {
    const config = await saveAssistantConfig();
    saved = true;
    if (!isCurrent()) return;
    if (config.provider === 'local') {
      assistantText('#assistant-model-list-status', `已扫描到 ${assistant.localModels.length} 个本地 GGUF`);
      return;
    }
    if (!assistant.credential?.available) {
      assistantText('#assistant-model-list-status', '设置已保存。请填写该地址对应的 API Key 后刷新；也可手动填写模型 ID。');
      return;
    }
    assistantText('#assistant-model-list-status', '正在读取渠道模型 LIST…');
    const result = await assistantPost('/api/assistant/models', {config});
    const key = assistantModelListKey(config);
    assistant.remoteModels[key] = result.models.map(id => ({id, label: id}));
    savedValue(`assistant-model-list:${assistantModelScope(config)}`, JSON.stringify({credential_id: config.credential_id, models: result.models}));
    if (!isCurrent()) return;
    if (!$('#assistant-model').value.trim()) {
      $('#assistant-model').value = result.models[0];
      const info = await assistantPost('/api/assistant/config', {...config, model: result.models[0]});
      assistant.config = info.config;
      assistant.credential = info.credential;
      if (!isCurrent()) return;
    }
    renderAssistantModels();
    assistant.providerSelections[config.provider] = $('#assistant-model').value;
    assistantText('#assistant-model-list-status', `已读取 ${result.count} 个模型；仍可手动填写 ID`);
  } catch (error) {
    if (isCurrent()) {
      if (!saved) assistantText('#assistant-config-status', `设置保存失败：${error.message}`);
      assistantText('#assistant-model-list-status', `${error.message}；已填写的模型仍保留，可选择“自定义输入模型”手动填写完整 ID。`);
    }
  } finally { assistant.modelRefreshBusy = false; renderAssistantChannelStatus(); }
}
function updateCostHint() {
  const v = assistantValues(), score = v.abc_source?.includes('Compose') && v.cot !== 'off';
  assistantText('#assistant-cost-hint', `${score ? '将调用当前 LLM 作谱，可能需要数分钟；失败最多修正一次。本地小模型的谱面可能无法通过校验。' : v.cot === 'off' ? '只生成文本，不使用 ABC。' : '本次先生成文本；ABC 交给目标页面的 YuE2 规划。'} 每项流程最多 8 次模型调用；网络异常不会自动重发。`);
  $('#assistant-generate').textContent = score ? '创作歌词、曲风与 ABC' : '创作歌词与曲风';
}
const assistantStages = {assistant_lyrics: '创作歌词', assistant_lyrics_language_repair: '修正歌词语言', assistant_style: '创作曲风', assistant_review: '审校文本', assistant_review_repair: '修订文本', assistant_abc: '创作 ABC', assistant_abc_repair: '修正 ABC', assistant_connection: '测试模型连接'};
window.assistantStageLabel = stage => assistantStages[stage];
async function pollAssistant(id, startingRevision, projectId = assistant.projectId) {
  if (assistant.polling && assistant.pollingJobId === id && assistant.pollingProjectId === projectId) return;
  const pollToken = ++assistant.pollToken;
  assistant.polling = true;
  assistant.pollingJobId = id;
  assistant.pollingProjectId = projectId;
  applyAssistantActionState();
  try {
    let lastResult = '';
    while (true) {
      const job = await api(`/api/jobs/${id}`);
      if (pollToken !== assistant.pollToken || assistant.projectId !== projectId) return;
      assistant.job = job;
      const seconds = Math.max(0, Math.round(Date.now() / 1000 - (job.started_at || job.created_at)));
      const progress = $('#assistant-progress'); progress.replaceChildren();
      const line = document.createElement('p');
      line.textContent = `${job.status === 'queued' ? '等待当前任务结束后开始' : assistantStages[job.stage] || stageLabel(job.stage)} · 已用 ${seconds} 秒${job.requests ? ` · ${job.requests} 次调用` : ''}`;
      progress.append(line);
      if (!TERMINAL.has(job.status)) {
        const cancel = document.createElement('button'); cancel.className = 'danger compact'; cancel.textContent = '取消本次创作';
        cancel.onclick = () => assistantPost(`/api/jobs/${id}/cancel`, {}); progress.append(cancel);
      }
      const signature = JSON.stringify(job.result || {});
      if (job.result && signature !== lastResult && assistant.ticks.assistant === startingRevision && !job.result.connection) {
        showAssistantResult(job.result); lastResult = signature;
        // Each paid model checkpoint is useful by itself. Persist it immediately so
        // a workspace switch, reload, or long-running later stage cannot hide it.
        await savePanel('assistant').catch(error => assistantText('#assistant-draft-status', `阶段结果未保存：${error.message}`));
      }
      if (TERMINAL.has(job.status)) {
        if (job.error) appendAssistantError(progress, job.error);
        if (job.result?.connection) line.textContent = '模型连接测试通过；这是文本请求测试，不代表作谱或音乐生成已验收。';
        if (assistant.ticks.assistant !== startingRevision && job.result && !job.result.connection) {
          const restore = document.createElement('button'); restore.className = 'ghost'; restore.textContent = '查看已完成结果（保留当前草稿前请先下载）';
          restore.onclick = async () => { if (await uiConfirm('用这个任务的结果替换当前编辑区？')) { showAssistantResult(job.result); changedDraft('assistant'); } }; progress.append(restore);
        }
        await savePanel('assistant'); refreshWorkspace(); loadHistory(); break;
      }
      await new Promise(resolve => setTimeout(resolve, 1200));
      if (pollToken !== assistant.pollToken) return;
    }
  } catch (error) { if(pollToken===assistant.pollToken)assistantText('#assistant-progress', `连接中断：${error.message}。任务可能仍在运行，刷新后可恢复查看。`); }
  finally { if(pollToken===assistant.pollToken){assistant.polling=false;assistant.pollingJobId='';assistant.pollingProjectId='';applyAssistantActionState();} }
}
async function latestAssistantJobForScope(projectId = assistant.projectId) {
  const scope=projectId||'__global__';
  const recent = await api(`/api/jobs?limit=1&kind=assistant&exclude_connection=1&project_id=${encodeURIComponent(scope)}`);
  return recent.jobs.find(job => job.kind === 'assistant' && !job.result?.connection && job.summary !== '测试 LLM 连接'
    && String(job.project_id || job.request?.project_id || '') === String(projectId || '')) || null;
}
async function restoreAssistantJobForCurrentScope() {
  const id=assistant.job?.id,projectId=assistant.projectId;
  let current=id ? await api(`/api/jobs/${id}`).catch(()=>null) : null;
  if(current&&String(current.project_id||current.request?.project_id||'')!==projectId)current=null;
  // The job store is authoritative. This also recovers when the browser left
  // before its draft could record the new job id.
  const latest=await latestAssistantJobForScope(projectId).catch(()=>null);
  if(latest&&(!current||Number(latest.created_at||0)>Number(current.created_at||0)))current=latest;
  if(!current){assistant.job=null;return;}
  assistant.job=current;
  if(current.result&&!current.result.connection&&!assistant.resultEdited){
    showAssistantResult(current.result);
    await savePanel('assistant').catch(error=>assistantText('#assistant-draft-status',`任务结果未保存：${error.message}`));
  } else if(current.result&&!current.result.connection&&assistant.resultEdited&&TERMINAL.has(current.status)){
    const notice=$('#assistant-progress'); notice.textContent='该任务已结束。当前编辑已保留，可查看任务的最新结果。';
    const button=document.createElement('button'); button.className='ghost'; button.textContent='查看最新任务结果';
    button.onclick=async()=>{if(await uiConfirm('替换当前编辑区？需要保留的内容请先下载。')){showAssistantResult(current.result);changedDraft('assistant');}};
    notice.append(button);
  }
  if(!TERMINAL.has(current.status)){pollAssistant(current.id,assistant.ticks.assistant,projectId);return;}
  if(current.error)appendAssistantError($('#assistant-progress'),current.error);
}
window.assistantRestoreCurrentScope = () => restoreAssistantJobForCurrentScope()
  .catch(error=>assistantText('#assistant-progress',`任务状态读取失败：${error.message}，稍后可刷新恢复。`));
async function startAssistant(test = false, retry = false) {
  if (assistant.starting || assistant.polling || assistant.modelRefreshBusy) return;
  assistant.starting=true;
  let finish;
  assistant.startingDone=new Promise(resolve=>{finish=resolve;});
  const projectId=assistant.projectId;
  $('#assistant-config-form').inert=true;$('#assistant-form').inert=true;
  applyAssistantActionState();
  try {
    const config = await saveAssistantConfig(), values = assistantValues();
    if (config.provider !== 'local' && !assistant.credential?.available) {
      openAssistantSettings(true);
      throw new Error('请先填写并保存 API Key，再开始创作。');
    }
    await savePanel('assistant');
    const body = {values, config, client_request_id: crypto.randomUUID()};
    let job;
    if (retry) {
      if (!assistant.job?.id) throw new Error('请先选择一个助手任务');
      body.retry_stages = $('#assistant-retry-stage').value ? [$('#assistant-retry-stage').value] : [];
      const edited = readAssistantResult(), stage = $('#assistant-retry-stage').value;
      body.final_fields = {};
      if (edited && stage !== 'lyrics') {
        if (stage || edited.lyrics !== assistant.result.lyrics) Object.assign(body.final_fields, {lyrics: edited.lyrics, instrumental: edited.instrumental});
        if (stage !== 'style' && (stage || edited.style !== assistant.result.style)) body.final_fields.style = edited.style;
      }
      if (stage === 'abc') body.values.quality_mode = assistant.defaults.quality_mode;
      job = await assistantPost(`/api/jobs/${assistant.job.id}/retry-assistant`, body);
    } else job = await assistantPost('/api/jobs', {kind: 'assistant', source: 'webui', result_panel: 'assistant', client_request_id: body.client_request_id,
      request: {values, config, project_id: projectId, variant_id: crypto.randomUUID(), test_connection: test}});
    assistant.job = job;
    pollAssistant(job.id, assistant.ticks.assistant, projectId);
    await savePanel('assistant').catch(error=>assistantText('#assistant-draft-status',`任务已提交，草稿未保存：${error.message}`));
    refreshWorkspace();
  } catch (error) { showAssistantError(error.message); }
  finally {assistant.starting=false;finish();$('#assistant-config-form').inert=false;$('#assistant-form').inert=false;applyAssistantActionState();}
}
async function validateAssistantAbc(strip = false, cot) {
  const result = readAssistantResult();
  if (!result?.abc.trim()) throw new Error('没有可用 ABC；可以先发送歌词与曲风');
  const checked = await assistantPost('/api/assistant/validate-abc', {abc: result.abc, cot: cot || result.cot, strip_chords: strip});
  return checked;
}
function transferBusy(dialog, busy, saving = false) {
  $('#assistant-send-confirm').disabled = busy;
  dialog.querySelector('button[value=cancel]').disabled = saving;
  dialog.querySelector('.toolbar').inert = busy;
  $('#assistant-send-mode').disabled = busy;
  $('#assistant-send-confirm').textContent = saving ? '正在保存…' : busy ? '正在检查…' : '填入并切换页面';
}
const sendDialog = $('#assistant-send-dialog');
sendDialog.addEventListener('cancel', event => {
  if (assistant.sending?.saving) event.preventDefault();
});
sendDialog.addEventListener('close', () => {
  if (!sendDialog.open) {
    assistant.sending = null;
    transferBusy(sendDialog, false);
  }
});
function prepareTransfer(panel) {
  const r = readAssistantResult(); if (!r) return;
  transferBusy(sendDialog, false);
  assistant.sending = {panel, projectId: assistant.projectId, result: cloneText(r), sourceTick: assistant.ticks.assistant, targetTick: assistant.ticks[panel]};
  const dialog = $('#assistant-send-dialog');
  assistantText('#assistant-send-title', `发送到${{create: '歌曲创作', plan: '乐谱计划', cover: '旋律重制'}[panel]}`);
  for (const name of ['style', 'lyrics', 'abc']) {
    const input = dialog.querySelector(`[name=${name}]`);
    input.disabled = name === 'abc' && (panel === 'create' || !r.abc.trim() || (panel === 'cover' && r.abc_status !== 'validated'));
    input.checked = !input.disabled;
  }
  $('#assistant-send-mode').value = r.cot === 'off' ? '' : panel === 'cover' ? 'melody' : r.cot;
  $('#assistant-send-mode-label').classList.toggle('hidden', panel !== 'plan');
  assistantText('#assistant-send-warning', '将替换目标页面中选中的字段，已有种子与上传音频保留。填入后可撤销。');
  assistantText('#assistant-send-details', panel === 'plan' && r.abc_status !== 'validated' ? '这份 ABC 未通过校验，但会完整原样填入乐谱计划的 ABC 提示词框并标明状态；修改后可再开始生成。' : panel === 'cover' && r.abc ? '发送谱面时会去除和弦，并验证两个声部的音高与节奏不变。只选 ABC 可能与目标已有歌词不匹配。' : panel === 'create' && r.abc ? '该页只接收歌词、曲风及规划模式；如需使用这份 ABC，请发送到乐谱计划。' : '有 ABC 时建议整套发送，避免谱面与目标页面的旧歌词错配。');
  dialog.showModal();
}
async function confirmTransfer() {
  const pending = assistant.sending;
  if (!pending || pending.busy || !sendDialog.open) return;
  pending.busy = true;
  transferBusy(sendDialog, true);
  const {panel, result: r} = pending, dialog = $('#assistant-send-dialog');
  const selected = name => dialog.querySelector(`[name=${name}]`).checked && !dialog.querySelector(`[name=${name}]`).disabled;
  const before = captureDraft(panel), after = cloneText(before);
  const mode = panel === 'plan' ? $('#assistant-send-mode').value : panel === 'cover' ? 'melody' : r.cot;
  try {
    if (!['style', 'lyrics', 'abc'].some(selected)) throw new Error('至少选择一个字段');
    if (panel === 'plan' && !mode) throw new Error('乐谱页需要明确选择旋律或完整谱面；也可取消并发送到歌曲创作，保留 off');
    let abc = null;
    if (selected('abc')) abc = r.abc_status === 'validated'
      ? (await assistantPost('/api/assistant/validate-abc', {abc: r.abc, cot: mode, strip_chords: panel === 'cover'})).abc
      : r.abc;
    if (!dialog.open || assistant.sending !== pending || assistant.projectId !== pending.projectId) return;
    if (panel === 'cover') {
      if (selected('style')) after.style = r.style;
      if (selected('lyrics')) { after.lyrics = r.lyrics; after.instrumental = r.instrumental && !r.lyrics.trim(); }
      if (abc !== null) after.abc = abc;
      after.visible = true;
      after.mode = 'generate';
    } else {
      if (selected('style')) after.form.style = r.style;
      if (selected('lyrics')) { after.form.lyrics = r.lyrics; after.form.instrumental = r.instrumental && !r.lyrics.trim(); }
      if (panel === 'plan' || selected('lyrics')) after.form.cot = mode;
      if (panel === 'plan') {
        if (abc !== null) { after.abc = abc; after.exact = false; after.plan = {source: 'imported_abc', abc_status: r.abc_status, request: {style: after.form.style, lyrics: after.form.lyrics, cot: mode}}; }
        else if (after.plan) { after.exact = false; after.plan.source = 'imported_abc'; }
      }
    }
    if (assistant.ticks.assistant !== pending.sourceTick || assistant.ticks[panel] !== pending.targetTick) throw new Error('内容已发生变化，请关闭后重新发送，避免覆盖新编辑');
    clearTimeout(assistant.timers[panel]);
    delete assistant.timers[panel];
    pending.saving = true;
    transferBusy(dialog, true, true);
    await savePanel(panel, after);
    if (assistant.projectId !== pending.projectId) return;
    if (assistant.ticks[panel] !== pending.targetTick) { await savePanel(panel); throw new Error('目标页在发送期间有新编辑，已保留新编辑，请重新发送'); }
    applyDraft(panel, after); assistant.ticks[panel]++;
    assistant.undo = {panel, before, projectId: pending.projectId, tick: assistant.ticks[panel]};
    dialog.close(); $(`.tab[data-tab=${panel}]`).click();
    const target = panel === 'cover' ? $('#cover-review') : panel === 'plan' && abc ? $('#plan-workbench') : $(`#${panel}-form`);
    const notice = $('#assistant-transfer-notice');
    target.parentElement.insertBefore(notice, target);
    notice.classList.remove('hidden');
    notice.querySelector('span').textContent = '已填入草稿，尚未开始生成音频。';
    notice.scrollIntoView({behavior: 'smooth', block: 'nearest'});
  } catch (error) {
    if (assistant.sending === pending && dialog.open) assistantText('#assistant-send-details', error.message);
  } finally {
    pending.busy = pending.saving = false;
    if (assistant.sending === pending) transferBusy(dialog, false);
  }
}
function downloadText(name, text) {
  const url = URL.createObjectURL(new Blob([text], {type: 'text/plain;charset=utf-8'}));
  const anchor = document.createElement('a'); anchor.href = url; anchor.download = name; anchor.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
}
window.openAssistantJob = async id => {
  try {
    const data = await api(`/api/assistant/jobs/${id}`);
    if(String(data.request.project_id||'')!==assistant.projectId)throw new Error('这个助手任务属于另一个项目，请先切换到对应项目再载入');
    if (assistant.result && !await uiConfirm('载入该任务？当前内容可先保存或下载。')) return;
    putFields($('#assistant-form'), data.request.values); assistant.originalLyrics = data.request.values.lyrics || '';
    if (data.job.result) showAssistantResult(data.job.result);
    assistant.job = data.job; changedDraft('assistant'); $('.tab[data-tab=assistant]').click();
    if (!TERMINAL.has(data.job.status)) pollAssistant(id, assistant.ticks.assistant);
  } catch (error) { alert(error.message); }
};
function addAdvanced(defaults, options) {
  const fields = [['quality_mode', '创作审校', options.quality_modes], ['style_language', '曲风描述语言', ['English', '中文']],
    ['structure', '歌曲结构'], ['genre', '曲风'], ['vocal', '人声'], ['instruments', '乐器'], ['bpm', 'BPM（0 为自动）', 'number'],
    ['meter', '拍号'], ['key_scale', '调性'], ['target_duration_seconds', '时长意向（秒）', 'number'],
    ['constraints', '其他要求'], ['creativity', '创作自由度', ['strict', 'balanced', 'creative']], ['edit_section', '要改写的段落'],
    ['edit_occurrence', '第几次出现', 'number'], ['edit_request', '改词要求'], ['abc', '已有 ABC（优先保留）', 'textarea'],
    ['abc_action', '已有谱面处理', ['保留 / Preserve', '去和弦，保留双声部旋律 / Strip chords']], ['seed', '文字随机种子', 'number']];
  const target = $('#assistant-advanced');
  for (const [name, caption, type] of fields) {
    const label = document.createElement('label'); label.textContent = caption;
    const input = document.createElement(Array.isArray(type) ? 'select' : type === 'textarea' ? 'textarea' : 'input'); input.name = name;
    if (Array.isArray(type)) for (const text of type) { const opt = document.createElement('option'); opt.value = text; opt.textContent = optionLabel(text); input.append(opt); }
    else if (input.tagName === 'INPUT') input.type = type || 'text';
    if (type === 'textarea') { input.rows = 7; label.className = 'wide'; }
    input.value = defaults[name] ?? ''; label.append(input); target.append(label);
  }
}
function setAssistantLoading(loading) {
  for (const selector of ['#assistant-config-form', '#assistant-form']) {
    const form = $(selector);
    form.inert = loading;
    form.setAttribute('aria-busy', String(loading));
  }
  if (loading) assistantText('#assistant-config-status', '正在读取设置…');
  else if ($('#assistant-config-status').textContent === '正在读取设置…') assistantText('#assistant-config-status', '设置已载入');
}
async function initAssistant() {
  setAssistantLoading(true);
  for (const panel of ['create', 'plan']) addInstrumentalControl(panel);
  try {
    assistant.projectId = window.workbenchProjectId?.() || '';
    const [info, drafts] = await Promise.all([api('/api/assistant/config'), api(draftEndpoint())]);
    assistant.config = info.config; assistant.credential = info.credential; assistant.defaults = info.defaults; assistant.drafts = drafts; assistant.providers = info.providers;
    assistant.providerSelections[info.config.provider] = info.config.model;
    assistant.providerBaseUrls[info.config.provider] = info.config.base_url;
    assistant.providerCredentials[info.config.provider] = info.config.credential_id || '';
    if (!info.credential?.available) assistant.providerCredentials[info.config.provider] = '';
    assistant.providerCredentialScopes[info.config.provider] = assistantModelScope(info.config);
    assistant.providerBudgets[info.config.provider] = info.config.max_tokens;
    for (const [id, provider] of Object.entries(info.providers)) { const opt = document.createElement('option'); opt.value = id; opt.textContent = provider.label; $('#assistant-provider').append(opt); }
    for (const [selector, values] of [['#assistant-lyrics-mode', info.options.lyrics_modes], ['#assistant-abc-source', info.options.abc_sources]]) {
      for (const value of values) { const opt = document.createElement('option'); opt.value = value; opt.textContent = optionLabel(value); $(selector).append(opt); }
    }
    addAdvanced(info.defaults, info.options); putFields($('#assistant-form'), info.defaults);
    putFields($('#assistant-config-form'), info.config); $('#assistant-extra').value = JSON.stringify(info.config.extra_parameters || {});
    updateModelInfo(info); providerChanged();
    assistant.baselines = Object.fromEntries(['create', 'plan', 'cover', 'assistant'].map(panel => [panel, cloneText(captureDraft(panel))]));
    for (const panel of ['create', 'plan', 'cover', 'assistant']) applyDraft(panel, drafts[panel]?.draft);
    const draftErrors = Object.entries(drafts).filter(([, draft]) => draft.error);
    if (draftErrors.length) assistantText('#assistant-draft-status', draftErrors.map(([panel, draft]) => `${panel}：${draft.error}`).join('；'));
    await checkRestoredPlan();
    for (const panel of ['create', 'plan', 'cover', 'assistant']) {
      $(`#${panel}`).addEventListener('input', event => {
        if (event.target.closest('#assistant-config-form') || event.target.type === 'file' || sharedGenerationField(event.target)) return;
        // Conversion controls are local. They are not in the saved melody draft.
        if (panel === 'cover' && event.target.closest('.creation-options') && !event.target.matches('[data-yue2-model]')) return;
        if (event.target.type === 'checkbox' && event.target.id !== 'cover-random-seed') updateInstrumental(panel);
        if (panel === 'cover' && event.target.id === 'cover-lyrics' && event.target.value.trim()) { $('#cover').dataset.instrumental = 'false'; updateInstrumental('cover'); }
        if (panel === 'assistant') {
          if (event.target.id.startsWith('assistant-result-')) assistant.resultEdited = true;
          if (event.target.id === 'assistant-result-abc' && assistant.result) { assistant.result.abc_status = 'pending'; renderAbcState(); $('#assistant-compose-abc').classList.toggle('hidden', Boolean(event.target.value.trim()) || assistant.result.cot === 'off'); }
          if (['assistant-result-lyrics', 'assistant-result-style'].includes(event.target.id)) assistantText('#assistant-result-note', '文本已修改；已有谱面未随文本更新，发送前请确认词谱对应。');
          updateCostHint();
        }
        changedDraft(panel);
      });
    }
    updateCostHint();
    await restoreAssistantJobForCurrentScope();
  } catch (error) { assistantText('#assistant-progress', `助手初始化失败：${error.message}`); }
  finally { setAssistantLoading(false); }
}
$('#assistant-config-form').onsubmit = event => { event.preventDefault(); refreshAssistantModels(); };
$('#assistant-provider').onchange = providerChanged;
$('#assistant-model-choice').onchange = () => assistantModelChoiceChanged(true);
$('#assistant-model').oninput = () => { $('#assistant-model-choice').value = CUSTOM_MODEL; assistant.providerSelections[$('#assistant-provider').value] = $('#assistant-model').value; renderAssistantChannelStatus(); };
$('#assistant-key').oninput = renderAssistantChannelStatus;
$('#assistant-base-url').oninput = () => {
  assistant.modelRefreshRevision++;
  renderAssistantModels();
  assistantText('#assistant-model-list-status', 'API 地址已修改，请填写该地址对应的 API Key 并刷新模型；也可手动填写模型 ID。');
  renderAssistantChannelStatus();
};
$('#assistant-open-settings').onclick = () => openAssistantSettings(true);
$('#assistant-refresh-models').onclick = refreshAssistantModels;
$('#assistant-delete-key').onclick = async () => { try { const provider = $('#assistant-provider').value, credential = assistant.providerCredentials[provider] || ''; await assistantPost('/api/assistant/credentials', {delete: true, credential_id: credential}); assistant.providerCredentials[provider] = ''; if (assistant.config?.provider === provider) assistant.config.credential_id = ''; await saveAssistantConfig(); } catch (error) { assistantText('#assistant-config-status', error.message); } };
$('#assistant-form').onsubmit = event => { event.preventDefault(); startAssistant(); };
$('#assistant-test').onclick = () => startAssistant(true);
$('#assistant-retry').onclick = () => startAssistant(false, true);
$('#assistant-compose-abc').onclick = () => {
  $('#assistant-abc-source').value = ABC_COMPOSE;
  $('#assistant-retry-stage').value = 'abc';
  updateCostHint(); changedDraft('assistant');
  startAssistant(false, true);
};
$('#assistant-save-draft').onclick = () => savePanel('assistant').then(() => assistantText('#assistant-draft-status', '草稿已保存')).catch(error => assistantText('#assistant-draft-status', error.message));
$('#assistant-validate').onclick = async () => {
  const button = $('#assistant-validate'), result = assistant.result;
  if (button.disabled || !result) return;
  const project = assistant.projectId, abc = $('#assistant-result-abc').value;
  const current = () => assistant.projectId === project && assistant.result === result && $('#assistant-result-abc').value === abc;
  button.disabled = true;
  const label = button.textContent;
  button.textContent = '正在校验…';
  try {
    await validateAssistantAbc();
    if (!current()) return;
    result.abc_status = 'validated';
    if (result.report?.abc) delete result.report.abc.error;
  } catch (error) {
    if (!current()) return;
    result.abc_status = 'failed';
    result.report ||= {};
    result.report.abc ||= {};
    result.report.abc.error = error.message;
  } finally {
    button.disabled = false;
    button.textContent = label;
  }
  renderAbcState();
  changedDraft('assistant');
};
$$('[data-assistant-send]').forEach(button => button.onclick = () => prepareTransfer(button.dataset.assistantSend));
$('#assistant-send-confirm').onclick = confirmTransfer;
$('#assistant-dismiss').onclick = () => $('#assistant-transfer-notice').classList.add('hidden');
$('#assistant-undo').onclick = async () => {
  const undo = assistant.undo, button = $('#assistant-undo');
  if (button.disabled || !undo || undo.projectId !== assistant.projectId) return;
  button.disabled = true;
  try {
  if (assistant.ticks[undo.panel] !== undo.tick) throw new Error('填入后已有新编辑，不能覆盖。请手动恢复需要的字段。');
  await savePanel(undo.panel, undo.before);
  if (assistant.undo !== undo || assistant.projectId !== undo.projectId) return;
  if (assistant.ticks[undo.panel] !== undo.tick) { await savePanel(undo.panel); throw new Error('撤销期间有新编辑，已保留新编辑；没有覆盖。'); }
  applyDraft(undo.panel, undo.before); assistant.ticks[undo.panel]++;
  assistant.undo = null; $('#assistant-transfer-notice').classList.add('hidden');
  } catch (error) {
    if (assistant.undo === undo) $('#assistant-transfer-notice span').textContent = error.message;
  } finally { button.disabled = false; }
};
$('#assistant-download').onclick = () => { const r = readAssistantResult(); if (!r) return; const request = {style: r.style, lyrics: r.lyrics, cot: r.cot, seed: assistantValues().yue2_seed}; if (r.abc && r.abc_status === 'validated') request.abc = r.abc;
  downloadText('YuE2-creation.txt', `曲风\n${r.style}\n\n歌词\n${r.lyrics}\n`); downloadText('YuE2-request.json', JSON.stringify(request, null, 2)); };
$('#assistant-download-abc').onclick = () => { const r = readAssistantResult(); if (r?.abc) downloadText('score.abc', r.abc); };
$('#assistant-copy').onclick = () => { const r = readAssistantResult(); if (!r) return; const button=$('#assistant-copy'),idle=button.textContent; navigator.clipboard.writeText(`曲风\n${r.style}\n\n歌词\n${r.lyrics}`).then(()=>{assistantText('#assistant-result-note','已复制歌词与曲风。');button.textContent='已复制';setTimeout(()=>button.textContent=idle,1600);}).catch(error => assistantText('#assistant-result-note', `复制失败：${error.message}`)); };
window.assistantReady = initAssistant();
