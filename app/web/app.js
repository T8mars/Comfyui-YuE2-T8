const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const TERMINAL = new Set(['complete', 'failed', 'cancelled', 'paused']);
const buttonBindings = new Map();
let planState = null;
let currentJobId = null;
let workspaceRefreshing = false;
let modelSettingsInitialized = false;
let projectAssetSignature = '';
let historyPending=0,historyQueryTimer;
const historyMarkup=new WeakMap();
const historyAudioObserver=typeof IntersectionObserver==='function'?new IntersectionObserver(entries=>{
  for(const {target,isIntersecting} of entries){
    if(!isIntersecting||!target.isConnected)continue;
    historyAudioObserver.unobserve(target);
    target.preload='metadata';
  }
}):null;
let historyOffset = 0, historyTotal = 0, historyLoadRevision = 0; const historyPageSize = 10;
let historyPageJobs = [], jobCleanupBusy = false; const selectedHistoryJobs = new Set();


const panelStates = new Map();
const observedJobs = new Map();
function savedValue(key, value) {
  try {
    if (value !== undefined) localStorage.setItem(`yue2:${key}`, value);
    return localStorage.getItem(`yue2:${key}`);
  } catch { return null; }
}

function studioDialog({title = '提示', message = '', confirmLabel = '确定', cancelLabel = '', value = null, placeholder = ''} = {}) {
  return new Promise(resolve => {
    const previous = document.querySelector('.studio-dialog');
    if (previous) previous.close('cancel');
    const dialog = document.createElement('dialog');
    dialog.className = 'studio-dialog';
    const form = document.createElement('form');
    form.method = 'dialog';
    const heading = document.createElement('h3');
    heading.id = `studio-dialog-title-${Date.now()}-${Math.random().toString(16).slice(2)}`;
    dialog.setAttribute('aria-labelledby', heading.id);
    heading.textContent = title;
    const description = document.createElement('p');
    description.className = 'studio-dialog-message';
    description.textContent = String(message || '');
    form.append(heading, description);
    let input = null;
    if (value !== null) {
      input = document.createElement('input');
      input.type = 'text';
      input.value = String(value);
      input.placeholder = placeholder;
      input.setAttribute('aria-label', title);
      form.append(input);
    }
    const actions = document.createElement('div');
    actions.className = 'toolbar studio-dialog-actions';
    if (cancelLabel) {
      const cancel = document.createElement('button');
      cancel.className = 'ghost';
      cancel.value = 'cancel';
    cancel.type = 'button';
    cancel.onclick = () => dialog.close('cancel');
      cancel.textContent = cancelLabel;
      actions.append(cancel);
    }
    const confirm = document.createElement('button');
    confirm.className = 'primary';
    confirm.value = 'confirm';
    confirm.textContent = confirmLabel;
    actions.append(confirm);
    form.append(actions);
    dialog.append(form);
    document.body.append(dialog);
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      const accepted = dialog.returnValue === 'confirm';
      const result = input ? (accepted ? input.value : null) : accepted;
      dialog.remove();
      resolve(result);
    };
    dialog.addEventListener('close', finish, {once: true});
    dialog.addEventListener('cancel', event => {
      event.preventDefault();
      dialog.close('cancel');
    });
    dialog.showModal();
    (input || confirm).focus();
    input?.select();
  });
}
window.uiAlert = (message, title = '提示') => studioDialog({title, message, confirmLabel: '知道了'}).then(() => undefined);
window.uiConfirm = (message, title = '请确认', confirmLabel = '确定') => studioDialog({title, message, confirmLabel, cancelLabel: '取消'});
window.uiPrompt = (title, value = '', placeholder = '') => studioDialog({title, value, placeholder, confirmLabel: '保存', cancelLabel: '取消'});
window.alert = message => { void window.uiAlert(message); };
const mobileHeaderDetails = $('#mobile-header-details');
if (mobileHeaderDetails) mobileHeaderDetails.onclick = () => {
  const expanded = document.body.classList.toggle('mobile-header-expanded');
  mobileHeaderDetails.setAttribute('aria-expanded', String(expanded));
  mobileHeaderDetails.innerHTML = expanded ? '<i class="bi bi-chevron-up"></i>收起链接与维护' : '<i class="bi bi-info-circle"></i>链接与维护';
};
// Remember one editable budget across all YuE2 generation pages.
const memoryInputs = $$('[data-generation-memory]');
const rememberedBudget = Number(savedValue('generation-memory-gib'));
for (const input of memoryInputs) {
  if (Number.isFinite(rememberedBudget) && rememberedBudget > 2) input.value = String(rememberedBudget);
  input.addEventListener('input', () => {
    const value = Number(input.value);
    for (const other of memoryInputs) {
      other.value = input.value;
      other.setCustomValidity(Number.isFinite(value) && value > 2 ? '' : '显存预算必须大于 2 GiB');
    }
    if (Number.isFinite(value) && value > 2) savedValue('generation-memory-gib', input.value);
  });
}
function generationMemoryBudget() {
  const input = $('.panel.active [data-generation-memory]') || memoryInputs[0];
  const budget = Number(input.value);
  if (!Number.isFinite(budget) || budget <= 2) throw new Error('显存预算必须是大于 2 GiB 的有限数值');
  savedValue('generation-memory-gib', String(budget));
  return budget;
}
const loadingInputs = $$('[data-generation-loading]');
const loadingModes = new Set(['auto', 'gpu', 'cpu-offload']);
const rememberedLoading = savedValue('generation-model-loading');
for (const input of loadingInputs) {
  if (loadingModes.has(rememberedLoading)) input.value = rememberedLoading;
  input.addEventListener('change', () => {
    for (const other of loadingInputs) other.value = input.value;
    savedValue('generation-model-loading', input.value);
  });
}
function generationModelLoading() {
  const mode = ($('.panel.active [data-generation-loading]') || loadingInputs[0])?.value || 'auto';
  if (!loadingModes.has(mode)) throw new Error('请选择有效的模型加载方式');
  savedValue('generation-model-loading', mode);
  return mode;
}
window.generationModelLoading = generationModelLoading;
function resultPanel(job) {
  return savedValue(`job-panel:${job.id}`) || job.result_panel ||
    (['reference_cover', 'voice_convert'].includes(job.kind) ? 'cover' : job.kind === 'render_plan' ? 'plan' : 'create');
}
function rememberResult(job, target) {
  const panel = target?.closest('.panel')?.id;
  if (panel) savedValue(`job-panel:${job.id}`, panel);
}

function renderPanelResults(jobs) {
  const projectId = String(window.workbenchProjectId?.() || '');
  const scope = projectId || '__global__';
  const scopedProject = job => String(job.project_id || job.request?.project_id || job.request?.generate?.project_id || '');
  for (const panel of ['create', 'plan', 'remix', 'cover', 'midi', 'training']) {
    const target = panel==='training'?$('#act-result'):$(panel==='midi'?'#midi-gen-result':`#${panel}-result`);
    if (!target) continue;
    const job = jobs.find(item => (item.kind.startsWith("ace_") || ['generate', 'reference_cover', 'voice_convert', 'render_plan', 'decode', 'mulacover_remix'].includes(item.kind)) && resultPanel(item) === panel && scopedProject(item) === projectId);
    if (!job) {
      if (target.dataset.projectScope !== scope) {
        target.replaceChildren();
        delete target.dataset.jobId;
        panelStates.delete(panel);
      }
      target.dataset.projectScope = scope;
      continue;
    }
    const signature = `${scope}:${panel==="training"?job.completed:""}:${job.id}:${job.status}:${job.kind.startsWith("ace_")?[job.stage,job.ace_precision,job.archive_removed,job.resumable,job.asset_error].join("/"):""}:${job.result?.completed_candidates || 0}:${job.asset_ids?.length||0}:${job.ace_sessions?.map(x=>x.status+Boolean(x.frames)).join()||""}:${job.resumed_by||""}`;
    const olderMidi = panel==='midi' && job.status!=='complete' ? jobs.find(item=>item.id!==job.id&&item.kind==='mulacover_remix'&&resultPanel(item)==='midi'&&scopedProject(item)===projectId&&item.status==='complete'&&item.result?.audio) : null;
    const previous = observedJobs.get(job.id);
    observedJobs.set(job.id, job.status);
    const resultPresent=target.hasChildNodes()&&(!olderMidi||target.querySelector('.midi-previous-result'));
    if (panelStates.get(panel) === signature && resultPresent) {
      if (job.kind.startsWith('ace_')) window.aceStudio?.updateLive(target,job);
      continue;
    }
    panelStates.set(panel, signature);
    target.dataset.projectScope = scope;
    target.dataset.jobId = job.id;
    if (job.kind.startsWith('ace_') && window.aceStudio) {
      target.innerHTML = window.aceStudio.cards(job);
      if (previous && !TERMINAL.has(previous) && TERMINAL.has(job.status) &&
          target.closest('.panel').classList.contains('active') &&
          !document.activeElement?.matches('input,textarea,select') && !document.querySelector('dialog[open]'))
        target.scrollIntoView({behavior:'smooth',block:'nearest'});
      continue;
    }
    if (!TERMINAL.has(job.status)) {
      target.innerHTML = `<div class="result-card"><b>作品正在制作中</b><p class="meta">完成后，播放器会直接显示在这里。</p><button class="ghost compact" onclick="openTaskCenter()">查看生成进度</button></div>`;
      if (job.result?.comparison && job.result?.candidates?.length) {
        const ready = document.createElement('div'); renderJob(job, ready); target.append(ready);
      }
    } else {
      if (job.status === 'complete') renderJob(job, target);
      else target.innerHTML = failureMarkup({jobId: job.id, message: job.error, job});
      if (previous && !TERMINAL.has(previous) && target.closest('.panel').classList.contains('active')) {
        target.scrollIntoView({behavior: 'smooth', block: 'center'});
      }
    }
    if(olderMidi){const preserved=document.createElement('section');preserved.className='midi-previous-result';const label=document.createElement('p');label.className='meta';label.textContent='上一次已完成作品（基于当时的 MIDI；本次任务不覆盖它）';preserved.append(label);const result=document.createElement('div');renderJob(olderMidi,result);preserved.append(result);target.append(preserved);}
  }
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const text = await response.text();
  let data;
  try { data = JSON.parse(text); }
  catch {
    const detail = !response.ok && !/^\s*</.test(text) ? text.trim().slice(0,240) : '';
    throw new Error(detail || `服务返回了无法读取的内容（HTTP ${response.status}）`);
  }
  if (!response.ok) throw Object.assign(new Error(data?.error || `HTTP ${response.status}`), {status:response.status});
  return data;
}

function localInputReference(input) {
  try { return input?.dataset.localSource ? JSON.parse(input.dataset.localSource) : null; }
  catch { return null; }
}
function inputHasSource(input) { return Boolean(input?.files?.[0] || localInputReference(input)); }
function clearLocalInputReference(input) {
  delete input.dataset.localSource; delete input.dataset.localName; delete input.dataset.localPreview;
  if (input.title.startsWith('已选择本地素材：')) input.removeAttribute('title');
}
function setLocalInputSource(selector, reference, name, preview = '') {
  const input = typeof selector === 'string' ? $(selector) : selector;
  if (!input) throw new Error('目标输入框不存在');
  input.value = '';
  input.dataset.localSource = JSON.stringify(reference);
  input.dataset.localName = name || '本地素材';
  input.dataset.localPreview = preview || '';
  input.title = `已选择本地素材：${input.dataset.localName}`;
  input.dispatchEvent(new CustomEvent('local-source-change', {bubbles: true}));
}
async function inputSourceValue(input) {
  const local = localInputReference(input);
  if (local) return local;
  const file = input?.files?.[0];
  if (!file) return null;
  const uploaded = await api(`/api/uploads?filename=${encodeURIComponent(file.name)}`, {
    method: 'POST', headers: {'Content-Type': 'application/octet-stream'}, body: file
  });
  return uploaded.path;
}
Object.assign(window, {localInputReference, inputHasSource, clearLocalInputReference,
  setLocalInputSource, inputSourceValue});

function formObject(form) {
  const data = Object.fromEntries(new FormData(form).entries());
  if (data.yue2_max_seconds !== undefined) {
    const seconds = Number(data.yue2_max_seconds);
    delete data.yue2_max_seconds;
    if (!Number.isInteger(seconds) || seconds < 0 || seconds > 360) throw new Error('歌曲时长上限必须是 0 到 360 的整数');
    if (seconds) data.semantic_sampling = {min_tokens: Math.min(200, seconds * 25), max_tokens: seconds * 25};
  }
  if (data.seed !== undefined) data.seed = safeSeed(data.seed);
  if (data.candidates !== undefined) data.candidates = Number(data.candidates);
  for (const key of ['cfg_scale', 'memory_budget_gib', 'nar_query_chunk_size', 'style_model_scale']) if (data[key] !== undefined) data[key] = Number(data[key]);
  const offload = form.querySelector('[name=offload_ar]');
  if (offload) data.offload_ar = offload.checked;
  return data;
}

function safeSeed(value) {
  const seed = Number(value);
  if (!Number.isSafeInteger(seed) || seed < 0) throw new Error('随机种子必须是 0 到 9007199254740991 之间的整数');
  return seed;
}

function refreshCoverSeedMode() {
  const automatic = $('#cover-random-seed').checked;
  $('#cover-seed').disabled = automatic;
  $('#cover-seed-hint').textContent = automatic || ($('#cover-seed').value.trim() !== '' && Number($('#cover-seed').value) === 0)
    ? '当前为每次随机：提交时使用系统安全随机数选择新种子，实际数字会随任务保存；可填回用于复现。'
    : '勾选“每次随机”或填写 0，每次生成自动选择新种子；填写其他数字可固定结果。';
}
function coverSeedValue() {
  const automatic = $('#cover-random-seed').checked;
  if (!automatic && !$('#cover-seed').value.trim()) throw new Error('请填写随机种子，或勾选“每次随机”');
  const value = automatic ? 0 : safeSeed($('#cover-seed').value);
  if (value !== 0) return value;
  const seed = window.YuE2Seeds.randomSeed(savedValue('cover-last-issued-seed'));
  savedValue('cover-last-issued-seed', String(seed));
  return seed;
}
function setCoverSeedUsed(value) {
  const valid = value !== null && value !== undefined && value !== '' && Number.isSafeInteger(Number(value)) && Number(value) >= 0;
  const target = $('#cover-seed-used');
  target.dataset.seed = valid ? String(value) : '';
  target.textContent = valid ? `最近提交的实际种子：${value}（已随任务保存）` : '';
  target.classList.toggle('hidden', !valid);
  $('#cover-reuse-seed').classList.toggle('hidden', !valid);
}
Object.assign(window, {refreshCoverSeedMode, setCoverSeedUsed});
$('#cover-random-seed').addEventListener('input', refreshCoverSeedMode);
$('#cover-seed').addEventListener('input', refreshCoverSeedMode);
$('#cover-reuse-seed').onclick = () => {
  $('#cover-seed').value = $('#cover-seed-used').dataset.seed;
  $('#cover-random-seed').checked = false;
  refreshCoverSeedMode();
  window.assistantDraftChanged?.('cover');
};
refreshCoverSeedMode();

function kindLabel(kind) {
  if(window.aceStudio?.kinds[kind]) return window.aceStudio.kinds[kind];
  return ({
    assistant: 'AI 创作助手',
    rvc_import: '导入训练素材', rvc_separate: '整理人声素材', rvc_train: '训练专属音色',
    rvc_model_import: '导入音色模型', rvc_model_export: '导出音色模型',
    rvc_storage_move: '迁移音色数据目录',
    generate: '歌曲生成', plan: '乐谱创作', render_plan: '从乐谱生成歌曲',
    transcribe: '音频转谱', semantic: '生成音乐结构', synthesize: '合成人声与伴奏',
    decode: '输出音频', doctor: '环境自检', voice_convert: '参考音色转换', reference_cover: '参考音色翻唱',
    midi_extract: '音乐提取 MIDI', mulacover_remix: 'MuLaCover 重新编曲'
    ,yue2_training_assets: '安装 YuE2 训练资源', yue2_prepare: '准备 YuE2 训练素材',
    yue2_train: '训练 YuE2 歌曲风格', yue2_preview: '试听 YuE2 风格模型'
  })[kind] || kind;
}

function stageLabel(stage) {
  if (stage?.startsWith('ace_')) return ({ace_fit_loading:'加载训练权重',ace_fit_training:'训练 LoRA',ace_fit_checkpoint:'保存训练检查点',ace_fit_probe:'检查训练样本',ace_fit_validation:'评估验证集',ace_fit_conditions:'处理声学条件',ace_dataset:'准备训练集',ace_encode_music:'分析全曲音乐序列',ace_encode_dit:'提取整曲人声与伴奏特征',ace_audition:'生成盲听对照',ace_continued:'已转入续作',ace_loading:'加载 ACE 模型',ace_generate:'生成中',ace_abc:'编写乐谱',ace_plan:'规划编曲',ace_audio:'合成音频',ace_dit:'生成音频',ace_decoder:'解码音频',ace_export:'导出作品',ace_notation:'渲染乐谱',ace_transcribe:'识别旋律'})[stage]||'ACE 处理中';
  return ({
    queued: '等待开始', starting: '正在加载模型', candidate: '正在准备生成版本',
    midi_decode: '正在解码音乐', midi_tempo: '正在估计速度', midi_notes: '正在识别旋律与鼓组',
    midi_chords: '正在识别和弦', midi_export: '正在保存三轨 MIDI',
    rvc_import: '正在导入训练素材', rvc_separate: '正在分离训练人声',
    rvc_model_import: '正在检查并导入音色', rvc_model_export: '正在导出音色包',
    rvc_storage_copy: '正在校验并复制音色数据', rvc_storage_switch: '正在切换音色数据目录',
    rvc_preflight: '正在检查训练条件', rvc_preprocess: '正在切分训练素材', rvc_f0: '正在提取音高',
    rvc_features: '正在提取人声特征', rvc_train: '正在训练音色模型',
    rvc_index: '正在生成音色索引', rvc_export: '正在加入音色库', rvc_infer: '正在生成音色试听',
    yue2_training_assets: '正在安装训练资源', yue2_prepare: '正在生成训练 token',
    yue2_loading: '正在加载 YuE2 基模', yue2_training: '正在训练歌曲风格',
    pausing: '正在保存暂停进度', paused: '已安全暂停', stopped: '已停止', created: '等待调度',
    planning: '正在创作旋律与和弦', semantic: '正在生成音乐结构',
    synthesis: '正在合成人声与伴奏', decoding: '正在输出音频',
    loading_transcriber: '正在加载转谱模型', transcribing: '正在从音频提取旋律',
    encoding: '正在读取音频', notation: '正在整理 ABC 与 MIDI 乐谱',
    separating_vocals: '正在分离人声与伴奏', loading_voice_model: '正在加载参考音色模型',
    converting_voice: '正在转换演唱音色', remixing: '正在重新混音',
    mulacover_loading: '正在加载重新编曲模型', mulacover_transcribing: '正在提取旋律与和弦',
    mulacover_style: '正在编码歌词与曲风', mulacover_generating: '正在生成重新编曲版本',
    mulacover_decoding: '正在解码完整歌曲',
    midi_decode:'正在解码音乐',midi_tempo:'正在估计速度',midi_notes:'正在识别旋律与鼓组',midi_chords:'正在识别和弦',midi_export:'正在保存 MIDI',
    cancelling: '正在安全停止', complete: '已完成', failed: '任务失败',
    cancelled: '已取消', doctor: '正在验证运行环境', running: '正在执行'
  })[stage] || window.assistantStageLabel?.(stage) || stage;
}

function stageHint(job) {
  if(job.kind.startsWith('ace_')){
    if(job.status==='pausing')return '正在保存进度，请等到任务显示已安全暂停后再关闭服务。';
    if(job.status==='cancelling')return '正在停止生成并释放显存。';
    if(job.stage==='ace_loading')return '正在加载本地模型。首次编译可能需要几分钟，完成后会自动继续。';
    if(job.kind==='ace_train')return job.stage==='ace_transcribe'?'正在本地转谱，长录音可能需要几分钟。':(job.total?'已到第 '+job.completed+' / '+job.total+' 步。训练损失和试听结果可在训练工作台查看。':'正在读取样本并准备 ACE 训练。');
    if(job.kind==='ace_compare')return '正在用同一种子生成两版对照，请完成试听后再投票。';
    if(job.kind==='ace_merge')return '正在另存 BF16 模型，原模型保留。';
    if(job.kind==='ace_preview')return '正在准备谱面和导听音频。';
    if(job.kind==='ace_transcribe')return '正在识别原曲旋律并整理 ABC 乐谱。';
    if(job.stage==='ace_export')return '正在写入作品和参数文件。';
    if(job.ace_sessions?.length)return job.ace_sessions.map((s,i)=>'版本 '+(i+1)+' · '+stageLabel(s.status)+(s.frames?' '+(s.frames/48000).toFixed(2)+' 秒':'')).join('　');
  }
  if (job.kind === 'rvc_storage_move') return '正在本机复制并校验数据，全部通过后切换目录。原目录会保留为备份。';
  if (job.kind === 'assistant') return '文本创作与音乐任务串行。已完成的内容会保留在 AI 创作助手页面，可编辑后发送到其他页面。';
  if (job.comparison_backend && ['loading_voice_model','converting_voice'].includes(job.stage)) return `正在制作 ${job.comparison_backend === 'rvc' ? 'RVC' : 'Seed-VC'} 对比音频。两种转换依次执行，已完成的结果会保留。`;
  const hints = {
    queued: '等待前面的任务完成后自动开始。', starting: '正在启动任务进程并加载所需模型。',
    candidate: '正在准备本轮生成参数。', planning: '正在根据歌词和风格安排旋律、节拍与和弦。',
    semantic: '正在创作歌曲结构、旋律走向与音乐语义。', synthesis: '正在合成人声、乐器和声学细节。',
    decoding: '正在输出 48 kHz 双声道音频，已经接近完成。', loading_transcriber: '正在将转谱模型载入 GPU。',
    transcribing: '正在从上传的音频中识别旋律和节拍。', encoding: '正在准备音频数据。',
    notation: '正在生成可编辑的 ABC、MIDI 和乐谱预览。', doctor: '正在检查 GPU、运行库和全部模型文件。',
    separating_vocals: '正在把歌曲拆分为人声和伴奏；已有校验通过的分离结果会直接复用。', loading_voice_model: '正在加载所选音色转换模型。',
    converting_voice: '保留歌曲旋律与演唱节奏，把人声转换成所选音色。', remixing: '正在将转换后的人声与原伴奏合成为 48 kHz 双声道成品。',
    mulacover_loading: '正在按需载入 MuLaCover；各组件会依次使用显存。',
    mulacover_transcribing: '正在把参考歌曲转换成旋律、和弦与鼓组条件，并保存可复用 MIDI。',
    mulacover_style: '正在编码新歌词、流派、乐器、主题和情绪。',
    mulacover_generating: '正在沿用提取的旋律创作新的完整演唱与伴奏。',
    mulacover_decoding: '正在把音乐 token 解码为可试听的完整歌曲。',
    midi_decode:'仅处理选中的原曲范围，不按歌曲生成时长截断。',
    midi_tempo:'估计结果可在编辑器校正；原始识别时间会保留。',
    midi_notes:'识别主唱、候选乐器与鼓点；完成的轨道会及时保存。',
    midi_chords:'使用本地和弦模型识别和弦音级；已有旋律和鼓组继续保留。',
    midi_export:'整理轨道状态，保存可编辑 MIDI 和来源；没有音符与识别失败分开显示。',
    cancelling: '正在保存可用结果并安全释放 GPU。'
  };
  let hint = hints[job.stage] || '任务正在本机 GPU 上运行。';
  if (job.candidate && job.candidates) hint += ` 当前为第 ${job.candidate}/${job.candidates} 个版本。`;
  if (job.completed && job.total) hint += ` 当前阶段 ${job.completed}/${job.total}。`;
  if (job.window && job.windows) hint += ` 转谱进度 ${job.window}/${job.windows}。`;
  return hint;
}

function sourceLabel(source) { return ({webui: '本地工作室', comfyui: 'ComfyUI', api: '本地 API'})[source] || '本地任务'; }
function escapeHtml(value = '') { return String(value).replace(/[&<>"']/g, character => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[character])); }
function shortId(id = '') { return String(id).split('-').at(-1) || id; }
function formatClock(seconds) { const value = Math.max(0, Math.floor(seconds || 0)); return `${String(Math.floor(value / 60)).padStart(2, '0')}:${String(value % 60).padStart(2, '0')}`; }
function elapsed(job) { return formatClock(Date.now() / 1000 - (job.started_at || job.created_at || Date.now() / 1000)); }
function submittedAt(job) { return new Date(job.created_at * 1000).toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'}); }

function publicErrorSummary(value) {
  const detail = String(value || '').trim();
  if (/numpy(?:\._core)?[^\n]*multiarray/i.test(detail)) return '音频组件加载失败。请重启整合包后重试；若仍失败，请运行完整自检。';
  const technical = /Traceback|\b(?:NameError|KeyError|AttributeError|RuntimeError|FileNotFoundError|ModuleNotFoundError|OSError)\b|^['"][^'"]+['"]$|name ['"].+['"] is not defined|(?:object|module .+?) has no attribute|No module named|File ['"]|Path is outside allowed directory|[A-Za-z]:\\|\/(?:home|tmp|var)\//i.test(detail);
  return technical ? '任务运行时出现技术错误，请查看任务日志了解详情。' : (detail.split(/\r?\n/, 1)[0] || '未知错误');
}

function failureMarkup(error) {
  const id = error?.jobId;
  const job = error?.job || {};
  const oom = /out of memory/i.test(error?.message || '');
  const reason = oom ? '显存不足，任务已停止。先点“清理显存（不删文件）”，再在高级设置选择“低显存保护（单批次）”，然后用保存的阶段结果重新运行。关闭其他占用显卡的程序也会有帮助；预算还包含 2 GiB 预留。' : publicErrorSummary(error?.message);
  const generatedAudio = job.generated_result?.audio;
  const generatedRel = generatedAudio && id ? relativeAudio(job, generatedAudio) : null;
  const intermediate = generatedRel ? `<p>歌曲已生成，可先试听：</p><audio controls preload="metadata" aria-label="已生成歌曲试听" src="${studioPreviewUrl(audioUrl(id, generatedRel))}"></audio>` : '';
  const phase = job.failed_stage ? `<p>失败阶段：${escapeHtml(stageLabel(job.failed_stage))}</p>` : '';
  const retry = id && ['generate', 'reference_cover', 'voice_convert', 'render_plan', 'mulacover_remix', 'midi_extract'].includes(job.kind) ? `<button class="primary compact" data-kind="${job.kind}" onclick="resumeJob('${id}', this)">${job.resumable ? '从已保存阶段继续' : '重新运行'}</button>` : '';
  const actions = id ? `<div class="toolbar failure-actions">${retry}<button class="ghost compact" onclick="toggleJobLog('${id}', this)">查看任务日志</button></div><pre class="job-log hidden"></pre>` : '';
  const retained = document.createElement('div');
  if (job.result?.comparison && job.result?.candidates?.length) renderJob(job, retained);
  return `<div class="result-card failure-card"><b class="status-failed">${job.status === 'cancelled' ? '任务已取消' : '任务失败'}</b>${phase}<p>${escapeHtml(reason)}</p>${intermediate}${actions}</div>` + retained.innerHTML;
}

async function resumeJob(id, button) {
  button.disabled = true;
  try {
    const resumableGeneration = ['generate', 'reference_cover', 'render_plan', 'mulacover_remix'].includes(button.dataset.kind);
    const options = {method: 'POST'};
    if (resumableGeneration) {
      options.headers = {'Content-Type': 'application/json'};
      options.body = JSON.stringify({memory_budget_gib: generationMemoryBudget(), model_loading: generationModelLoading()});
    }
    const job = await api(`/api/jobs/${id}/resume`, options);
    const panel = savedValue(`job-panel:${id}`) || job.result_panel || button.closest('.panel')?.id;
    if (['create', 'plan', 'remix', 'cover'].includes(panel)) savedValue(`job-panel:${job.id}`, panel);
    if(!job.kind.startsWith('ace_'))bindButton(button, job);
    await Promise.all([refreshWorkspace(),loadHistory()]);
    $('#task-center').scrollIntoView({behavior: 'smooth', block: 'start'});
  } catch (error) { button.disabled = false; alert(error.message); }
}
window.resumeJob = resumeJob;

async function toggleJobLog(id, button) {
  const target = button.closest('.failure-card, .history-card, .ace-output')?.querySelector('.job-log');
  if (!target) return;
  if (!target.classList.contains('hidden')) {
    target.classList.add('hidden'); button.textContent = '查看任务日志'; return;
  }
  button.disabled = true; button.textContent = '正在读取…';
  try {
    const data = await api(`/api/jobs/${id}/log`);
    target.textContent = data.text || '日志为空'; target.classList.remove('hidden'); button.textContent = '收起任务日志';
  } catch (error) { alert(error.message); button.textContent = '查看任务日志'; }
  finally { button.disabled = false; }
}

async function openDirectory(directory) {
  try { await api('/api/open-directory', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({directory})}); }
  catch (error) { alert(error.message); }
}
window.toggleJobLog = toggleJobLog;
window.openDirectory = openDirectory;

function renderModelSettings(data) {
  $('#model-directory').value = data.model_directory || '';
  $('#model-path-summary').textContent = `${data.using_default ? '共享模型库' : '自定义共享模型库'} · ${data.model_directory}（目录名不代表应用版本）`;
  if (data.error) {
    $('#model-settings-result').textContent = `配置有误，已临时使用默认目录：${data.error}`;
    $('#model-settings').open = true;
  }
}

async function loadModelSettings() {
  try { renderModelSettings(await api('/api/settings')); }
  catch (error) { $('#model-settings-result').textContent = `模型路径读取失败：${error.message}`; }
}

async function saveModelDirectory(value) {
  const button = $('#save-model-directory');
  button.disabled = true;
  $('#model-settings-result').textContent = '正在保存并检查模型目录…';
  try {
    const data = await api('/api/settings', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({model_directory: value})
    });
    renderModelSettings(data);
    await window.aceStudio?.refreshStatus();
    const ready = data.ready?.capabilities || {};
    const usable = ready.generation && ready.transcription && ready.voice_conversion;
    $('#model-settings-result').textContent = usable ? '模型目录已保存，生成、转谱和参考音色均可用。' : '路径已保存，但模型尚不完整；请按左侧说明放置全部文件后运行自检。';
    await refreshWorkspace();
  } catch (error) {
    $('#model-settings-result').textContent = `保存失败：${error.message}`;
  } finally { button.disabled = false; }
}

function taskSteps(job) {
  if(job.kind.startsWith('ace_')){
    const step=job.stage;
    if(job.kind==='ace_train')return [['starting','准备'],['ace_loading','加载'],['ace_transcribe','录音转谱'],[step?.startsWith('ace_fit_')?step:'ace_dataset','训练与验证']];
    if(job.kind==='ace_compare')return [['starting','准备'],['ace_audition','生成对照'],['ace_export','导出']];
    if(job.kind==='ace_merge')return [['starting','准备'],['ace_export','导出模型']];
    if(job.kind==='ace_preview')return [['starting','准备乐谱'],['ace_notation','渲染与导听']];
    if(job.kind==='ace_transcribe')return [['starting','读取原曲'],['ace_loading','加载模型'],['ace_transcribe','识别乐谱']];
    return [['starting','启动'],['ace_loading','加载模型'],
        [['ace_plan','ace_abc','ace_audio','ace_dit','ace_decoder'].includes(step)?step:'ace_generate',
          job.kind==='ace_plan'?'编曲':job.kind==='ace_score'?'写谱':'生成'],['ace_export','导出']];
  }
  return {
    generate: [['starting', '加载模型'], ['planning', '创作乐谱'], ['semantic', '生成结构'], ['synthesis', '合成人声与伴奏'], ['decoding', '输出音频']],
    render_plan: [['starting', '加载模型'], ['semantic', '生成结构'], ['synthesis', '合成人声与伴奏'], ['decoding', '输出音频']],
    plan: [['starting', '加载模型'], ['planning', '创作乐谱']],
    transcribe: [['starting', '准备音频'], ['loading_transcriber', '加载模型'], ['transcribing', '识别旋律'], ['notation', '整理乐谱']],
    midi_extract: [['midi_decode','解码音乐'],['midi_tempo','估计速度'],['midi_notes','旋律与鼓组'],['midi_chords','和弦'],['midi_export','保存 MIDI']],
    semantic: [['starting', '加载模型'], ['planning', '检查乐谱'], ['semantic', '生成结构']],
    synthesize: [['starting', '加载模型'], ['synthesis', '合成声音']], decode: [['starting', '加载模型'], ['decoding', '输出音频']],
    doctor: [['starting', '启动检查'], ['doctor', '验证环境']],
    reference_cover: [['starting', '加载模型'], ['planning', '检查乐谱'], ['semantic', '生成结构'], ['synthesis', '合成歌曲'], ['decoding', '输出歌曲'], ['separating_vocals', '分离人声'], ['loading_voice_model', '加载音色'], ['converting_voice', '转换音色'], ['remixing', '混音']],
    voice_convert: [['starting', '准备音频'], ['separating_vocals', '分离人声'], ['loading_voice_model', '加载音色模型'], ['converting_voice', '转换音色'], ['remixing', '重新混音']],
    mulacover_remix: [['starting', '启动任务'], ['mulacover_loading', '加载模型'], ['mulacover_transcribing', '提取旋律'], ['mulacover_style', '编码曲风'], ['mulacover_generating', '重新编曲'], ['mulacover_decoding', '解码歌曲']]
  }[job.kind] || [['starting', '准备'], [job.stage, stageLabel(job.stage)]];
}

function taskProgress(job) {
  if (job.kind.startsWith('ace_') && job.ace_sessions?.length && job.stage!=='ace_export'){
    const done=job.ace_sessions.filter(x=>['complete','failed','stopped','paused'].includes(x.status)).length;
    const frames=Math.max(...job.ace_sessions.map(x=>Number(x.frames)||0));
    if(frames || job.ace_sessions.length>1){
      const count=job.ace_sessions.length, multiple=count>1;
      const timed=job.ace_sessions.every(x=>Number(x.target_seconds)>0);
      const fraction=job.ace_sessions.reduce((sum,x)=>sum+(['complete','failed','stopped','paused'].includes(x.status)?1:
        timed?Math.min(.99,(Number(x.frames)||0)/48000/Number(x.target_seconds)):0),0);
      return {value:timed||done>0?Math.min(done<count?99:100,Math.round(100*fraction/count)):null,
        label:(frames?(multiple?'最长已生成 ':'已生成 ')+(frames/48000).toFixed(1)+' 秒':'')+(multiple?'  已结束 '+done+'/'+count+' 版':'')};
    }
  }
  const explicit = Number(job.progress);
  if (job.progress !== null && job.progress !== undefined && Number.isFinite(explicit) && explicit >= 0) {
    const value = Math.max(0, Math.min(100, Math.round(explicit * 100)));
    return {value, label: `${value}%`};
  }
  const completed = Number(job.completed), total = Number(job.total);
  if (job.completed !== null && job.completed !== undefined && Number.isFinite(completed) && Number.isFinite(total) && total > 0) {
    return {value: Math.max(0, Math.min(100, completed / total * 100)), label: `${completed} / ${total}`};
  }
  const steps = taskSteps(job), stage = job.stage === 'candidate' ? 'starting' : job.stage;
  const current = steps.findIndex(([key]) => key === stage);
  if (current < 0 || steps.length < 2) return null;
  return {value: current / steps.length * 100, label: `阶段 ${current + 1} / ${steps.length}`};
}

function stepsFor(job) {
  if (job.kind === 'assistant' || ['cancelling','pausing'].includes(job.status)) return '';
  const steps = taskSteps(job);
  const stage = job.stage === 'candidate' ? 'starting' : job.stage;
  const current = Math.max(0, steps.findIndex(([key]) => key === stage));
  return `<ol class="task-steps" aria-label="任务步骤">${steps.map(([, label], index) => `<li class="${index < current ? 'done' : index === current ? 'current' : ''}">${escapeHtml(label)}</li>`).join('')}</ol>`;
}

function setSubmitting(button) {
  if (!button) return;
  button.dataset.idleLabel ||= button.textContent.trim();
  button.dataset.submitting='1';
  button.disabled = true;
  button.textContent = '正在提交…';
}

function bindButton(button, job) {
  if (!button) return;
  delete button.dataset.submitting;
  button.dataset.jobId = job.id;
  buttonBindings.set(job.id, button);
  updateButton(button, job);
}

function restoreButton(button) {
  if (!button) return;
  const id = button.dataset.jobId;
  if (id) buttonBindings.delete(id);
  delete button.dataset.jobId;
  delete button.dataset.submitting;
  button.textContent = button.dataset.idleLabel || button.textContent;
  button.disabled = button.id === 'transcribe-button' && !inputHasSource($('#cover-file'));
  if (button.id === 'generate-reference-cover') refreshCoverAction();
}

function refreshCoverAction() {
  const button = $('#generate-reference-cover');
  if (button.dataset.jobId || button.dataset.submitting) return;
  const direct = $('#cover-mode').value === 'direct', backend = $('#voice-backend').value;
  const instrumental = !direct && $('#cover').dataset.instrumental === 'true';
  button.disabled = instrumental || (direct && !inputHasSource($('#cover-file'))) ||
    (backend !== 'rvc' && !inputHasSource($('#reference-file'))) ||
    (backend !== 'seed-vc' && (!$('#rvc-cover-model').value || !$('#rvc-cover-speaker').value));
  button.title = instrumental ? '纯器乐没有可转换的人声，请使用旋律重制' : '';
  button.textContent = button.dataset.idleLabel || button.textContent;
}

function updateButton(button, job, queuePosition = 0) {
  if (!button || !job) return;
  button.disabled = !TERMINAL.has(job.status);
  if (job.status === 'queued') button.textContent = `已加入队列（第 ${queuePosition || '—'} 位）`;
  else if (job.status === 'cancelling') button.textContent = '正在取消…';
  else if (!TERMINAL.has(job.status)) button.textContent = `${kindLabel(job.kind)}中 · ${stageLabel(job.stage).replace(/^正在/, '')}`;
}

function updateBoundButtons(jobs, queued, hiddenQueued = 0) {
  const byId = new Map(jobs.map(job => [job.id, job]));
  const positions = new Map(queued.map((job, index) => [job.id, hiddenQueued + index + 1]));
  for (const [id, button] of buttonBindings) {
    if(button.dataset.jobId!==id){buttonBindings.delete(id);continue;}
    const job = byId.get(id);
    if (!job) continue;
    if (TERMINAL.has(job.status)) restoreButton(button); else updateButton(button, job, positions.get(id));
  }
}

function renderRunningJob(job) {
  const summary = job.summary ? `<p class="task-summary">${escapeHtml(job.summary)}</p>` : '';
  return `<article class="running-job"><div class="task-card-head"><div><span class="task-type">当前正在执行 · ${escapeHtml(kindLabel(job.kind) + (job.yue2_model ? " · " + job.yue2_model : ""))}</span><b>${escapeHtml(stageLabel(['pausing','cancelling'].includes(job.status)?job.status:job.stage))}</b></div><button class="danger compact" type="button" data-cancel-job="${escapeHtml(job.id)}" ${job.status === 'cancelling' || job.stage==='ace_export' ? 'disabled' : ''}>${job.stage==='ace_export'?'正在导出…':job.status === 'cancelling' ? '正在取消…' : '取消本任务'}</button></div><p class="task-hint">${escapeHtml(stageHint(job))}</p>${summary}${stepsFor(job)}<div class="task-meta"><span>${escapeHtml(sourceLabel(job.source))}</span><span>已运行 ${elapsed(job)}</span><span title="${escapeHtml(job.id)}">任务 ${escapeHtml(shortId(job.id))}</span></div></article>`;
}

function renderQueuedJob(job, position) {
  return `<li class="queue-job"><div class="queue-position"><b>第 ${position + 1} 位</b><span>等待开始</span></div><div class="queue-copy"><b>${escapeHtml(kindLabel(job.kind) + (job.yue2_model ? " · " + job.yue2_model : ""))}</b><p>${escapeHtml(job.summary || '等待前面的任务完成')}</p><small>${escapeHtml(sourceLabel(job.source))} · ${submittedAt(job)} 提交 · ${escapeHtml(shortId(job.id))}</small></div><button class="danger compact" type="button" data-cancel-job="${escapeHtml(job.id)}">取消排队</button></li>`;
}

function renderTaskCenter(healthData, jobs) {
  const active = jobs.filter(job => !TERMINAL.has(job.status));
  const current = active.find(job => job.id === healthData.current_job) || active.find(job => job.status !== 'queued');
  const queued = active.filter(job => job.id !== current?.id && job.status === 'queued').sort((a, b) => a.created_at - b.created_at);
  const queuedTotal = Math.max(queued.length, Number(healthData.queued || 0));
  const hiddenQueued = Math.max(0, queuedTotal - queued.length);
  currentJobId = current?.id || null;
  const cancelActive = $('#cancel-active');
  const cancelling = current?.status === 'cancelling' || cancellationPending.has(currentJobId);
  const exporting = current?.stage === 'ace_export';
  cancelActive.disabled = !currentJobId || cancelling || exporting;
  cancelActive.title = !currentJobId ? '当前没有正在执行的任务' : exporting ? '正在导出作品，不能取消' :
    cancelling ? '正在取消当前任务' : '取消当前正在执行的任务';
  $('#task-center').classList.toggle('hidden', !current && !queued.length);
  $('#running-section').classList.toggle('hidden', !current);
  $('#queue-section').classList.toggle('hidden', !queued.length);
  $('#running-job').innerHTML = current ? renderRunningJob(current) : '';
  $('#queue-title').textContent = `接下来 · ${queuedTotal} 个等待任务${hiddenQueued ? `（显示最近 ${queued.length} 个）` : ''}`;
  $('#queue-list').innerHTML = queued.map((job,index)=>renderQueuedJob(job,hiddenQueued+index)).join('');
  const workload = $('#task-center-jump');
  workload.classList.toggle('hidden', !current && !queued.length);
  const progress = current ? taskProgress(current) : null;
  $('#background-progress-title').textContent = current ? `${kindLabel(current.kind)} · ${stageLabel(['pausing','cancelling'].includes(current.status) ? current.status : current.stage)}` : '后台任务正在排队';
  $('#background-progress-detail').textContent = current ? `${progress?.label || '处理中'}${queuedTotal ? ` · ${queuedTotal} 个等待` : ''}` : `${queuedTotal} 个任务等待开始`;
  $('#background-progress-track').classList.toggle('hidden', progress?.value == null);
  $('#background-progress-bar').style.width = `${progress?.value || 0}%`;
  workload.setAttribute('aria-label', `打开后台任务进度：${$('#background-progress-title').textContent}，${$('#background-progress-detail').textContent}`);
  const cover = jobs.find(job => job.kind === 'reference_cover' && !TERMINAL.has(job.status) &&
    String(job.project_id || '') === String(window.workbenchProjectId?.() || ''));
  if (cover && !$('#generate-reference-cover').dataset.jobId) bindButton($('#generate-reference-cover'), cover);
  updateBoundButtons(jobs, queued, hiddenQueued);
}

function renderHealth(data) {
  window.yue2Models?.refresh(data.ready);
  const ready = data.ready.capabilities?.generation;
  $('#health-dot').className = `dot ${ready ? 'ok' : 'bad'}`;
  $('#health-title').textContent = ready ? (data.ready.capabilities?.transcription ? '运行环境已就绪' : '歌曲生成已就绪') : '运行环境不完整';
  const renderer = data.ready.capabilities?.score_renderer ? '乐谱渲染可用' : '乐谱渲染器未安装';
  const voice = data.ready.capabilities?.voice_conversion ? '参考音色可用' : '参考音色组件未安装';
  const missing = [];
  if (!data.ready.capabilities?.generation) missing.push(data.ready.upstream_source ? '歌曲模型未就绪' : '缺少 YuE2 推理源码');
  if (!data.ready.capabilities?.transcription) missing.push('音频转谱未就绪');
  if (data.ready.settings_error) missing.unshift('模型路径配置有误');
  $('#health-detail').textContent = `${missing.length ? missing.join(' · ') : '歌曲生成与音频转谱可用'} · ${voice} · ${renderer}`;
  $('#model-path-summary').textContent = `共享模型库 · ${data.ready.model_directory}（可跨应用版本复用）`;
  if (!modelSettingsInitialized) {
    $('#model-settings').open = Boolean(data.ready.settings_error || !data.ready.capabilities?.generation);
    modelSettingsInitialized = true;
  }
}

async function refreshWorkspace() {
  if (workspaceRefreshing || studioUpdate.installing) return;
  workspaceRefreshing = true;
  try {
    const projectId=String(window.workbenchProjectId?.()||''),projectScope=projectId||'__global__';
    const [healthData, listData, panelData] = await Promise.all([api('/api/health'),api('/api/jobs?limit=100&compact=1'),api(`/api/jobs?limit=20&compact=1&latest_by_panel=1&project_id=${encodeURIComponent(projectScope)}`)]);
    const jobs=[...listData.jobs];
    if(healthData.current_job&&!jobs.some(job=>job.id===healthData.current_job)){
      const current=await api(`/api/jobs/${encodeURIComponent(healthData.current_job)}`).catch(()=>null);
      if(current)jobs.unshift(current);
    }
    $('#update-status').dataset.version = healthData.version;
    renderHealth(healthData); renderTaskCenter(healthData, jobs);
    refreshHistoryProgress(jobs);
    if(String(window.workbenchProjectId?.()||'')===projectId)renderPanelResults(panelData.jobs);
    const assetJob = listData.jobs.find(job => job.asset_ids?.length);
    const assetSignature = assetJob ? `${assetJob.id}:${assetJob.asset_ids.length}` : '';
    if (assetSignature && assetSignature !== projectAssetSignature) { projectAssetSignature = assetSignature; window.refreshWorkbenchProject?.(); }
  } catch (error) {
    $('#health-dot').className = 'dot bad'; $('#health-title').textContent = '服务连接中断';
    $('#health-detail').textContent = `正在重试 · ${error.message}`;
  } finally { workspaceRefreshing = false; }
}

async function submit(kind, request, resultTarget, button = null, projectScope = String(window.workbenchProjectId?.() || '')) {
  setSubmitting(button);
  const submission=globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random()}`;
  if(button)button.dataset.submitting=submission;
  try {
    const generation = ['generate', 'plan', 'render_plan', 'mulacover_remix'].includes(kind) ? request : kind === 'reference_cover' ? request.generate : null;
    if (generation) {
      generation.memory_budget_gib = generationMemoryBudget();
      generation.model_loading = generationModelLoading();
      if (kind !== 'mulacover_remix') {
        const panel = resultTarget?.closest('.panel')?.id || 'create';
        generation.yue2_model = window.yue2Models.value(panel);
      }
    }
    const activeProject = projectScope;
    if (activeProject && kind.startsWith('ace_')) request.project_id = activeProject;
    if (activeProject && ['generate','plan','render_plan','reference_cover','voice_convert','transcribe','mulacover_remix'].includes(kind)) {
      if (kind === 'reference_cover') request.generate.project_id = activeProject;
      else request.project_id = activeProject;
    }
    const clientRequestId = submission;
    const job = await api('/api/jobs', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({kind, request, source: 'webui', client_request_id: clientRequestId, result_panel: resultTarget?.closest('.panel')?.id})});
    if (resultTarget?.closest('.panel')?.id === 'cover' && generation && String(window.workbenchProjectId?.() || '') === projectScope) {
      setCoverSeedUsed(generation.seed);
      savedValue('cover-last-issued-seed', String(generation.seed));
      window.assistantDraftChanged?.('cover');
    }
    rememberResult(job, resultTarget);
    if(button?.dataset.submitting===submission)bindButton(button,job);
    await refreshWorkspace();
    return await waitForJob(job.id, resultTarget);
  } catch (error) {
    if(button?.dataset.submitting===submission || (error.jobId && button?.dataset.jobId===error.jobId))restoreButton(button);
    error.projectScope=projectScope;
    throw error;
  }
}

function renderScopedFailure(target, error, projectScope = error?.projectScope) {
  if(projectScope!==undefined&&String(window.workbenchProjectId?.()||'')!==String(projectScope||''))return;
  target.innerHTML = failureMarkup(error);
}

async function waitForJob(id, resultTarget) {
  let connectionErrors = 0;
  while (true) {
    await new Promise(resolve => setTimeout(resolve, 900));
    let job;
    try { job = await api(`/api/jobs/${id}`); connectionErrors = 0; }
    catch (error) { if (++connectionErrors >= 10) throw new Error(`服务连接中断：${error.message}`); continue; }
    await refreshWorkspace();
    if (job.status === 'complete') {
      restoreButton(buttonBindings.get(id));
      await Promise.all([refreshWorkspace(), loadHistory(), window.refreshWorkbenchProject?.()]); return job;
    }
    if (job.status === 'paused') {
      restoreButton(buttonBindings.get(id)); await Promise.all([refreshWorkspace(), loadHistory()]); return job;
    }
    if (job.status === 'failed' || job.status === 'cancelled') {
      restoreButton(buttonBindings.get(id));
      await Promise.all([refreshWorkspace(), loadHistory()]);
      const failure = new Error(job.error || stageLabel(job.status)); failure.jobId = job.id; failure.job = job; throw failure;
    }
  }
}

function studioPreviewUrl(url) {
  if(!url || !(/^\/api\/files\/[^?]+\.flac(?:\?|$)/i.test(url) || /^\/api\/workbench\/assets\/[^/]+\/content(?:\?|$)/.test(url)))return url;
  if(/[?&]preview=wav(?:&|$)/.test(url))return url;
  return url+(url.includes('?')?'&':'?')+'preview=wav';
}
function audioUrl(jobId, relative) { return `/api/files/${jobId}/${relative.split('/').map(encodeURIComponent).join('/')}`; }
function relativeAudio(job, path) {
  const normalized = String(path || '').replaceAll('\\', '/'); const marker = `/jobs/${job.id}/`;
  const jobIndex = normalized.toLowerCase().indexOf(marker.toLowerCase()); if (jobIndex >= 0) return normalized.slice(jobIndex + marker.length);
  const artifactIndex = normalized.toLowerCase().lastIndexOf('/artifacts/'); return artifactIndex >= 0 ? normalized.slice(artifactIndex + 1) : null;
}

function voiceDescription(result) {
  if (!result.backend) return '';
  if (result.backend === 'compare') return 'Seed-VC / RVC 同曲对比';
  const shift = result.settings?.semi_tone_shift;
  const pitch = Number.isInteger(shift) ? ` · ${shift === 0 ? '原调' : (shift > 0 ? '+' : '') + shift + ' 半音'}` : '';
  return escapeHtml((result.backend === 'rvc' ? 'RVC 专属音色' : 'Seed-VC 参考音色') + (result.voice_name ? ` · ${result.voice_name}` : '') + pitch);
}

function stemPlayers(job, result) {
  const players = [['separated_vocal','分离后人声'],['converted_vocal','转换后人声'],['accompaniment','伴奏']].map(([key,label]) => {
    const relative = relativeAudio(job, result[key]);
    if (!relative) return '';
    const url = audioUrl(job.id, relative);
    return `<div class="stem-player"><b>${label}</b><audio controls preload="none" aria-label="${label}试听" src="${studioPreviewUrl(url)}"></audio><a class="ghost compact" href="${url}" download>下载${label}</a></div>`;
  }).join('');
  return players ? `<details class="stem-previews"><summary>单独试听人声与伴奏</summary>${players}</details>` : '';
}

function resultTakes(result){
  if(Array.isArray(result.candidates)&&result.candidates.length)return result.candidates.map(c=>c||{});
  return result.audio?[result]:[];
}

function resultFiles(job){
  const result=job.result||{};
  const fields=job.kind==='transcribe'?
    [['abc_path',result.timing?.mode==='audio-clock'?'音频对齐 ABC':'旋律 ABC'],['midi','原时间 MIDI'],['notation_abc','节拍整理 ABC']]:
    job.kind==='mulacover_remix'?[['melody_midi','旋律 MIDI'],['chord_midi','和弦 MIDI'],['drum_midi','鼓组 MIDI']]:[];
  return fields.map(([key,label])=>{
    const rel=relativeAudio(job,result[key]);
    return rel?`<a class="ghost compact" href="${audioUrl(job.id,rel)}" download>${label}</a>`:'';
  }).join('');
}

function partialMessage(job){
  const result=job.result||{};
  if(!result.partial||job.kind==='midi_extract')return '';
  const done=result.completed_candidates??resultTakes(result).length;
  const count=result.requested_candidates?`${done}/${result.requested_candidates}`:done;
  const failure=result.failures?.[0],reason=failure?.error|| (typeof failure==='string'?failure:'');
  const text=reason?`未完成原因：${publicErrorSummary(reason)}`:TERMINAL.has(job.status)?'其余版本未完成。':'其余版本正在制作中。';
  return `部分完成 · 已保留 ${escapeHtml(count)} 个${result.comparison?'转换结果':'版本'}。${escapeHtml(text)}`;
}

function describeTake(job,candidate,index,count){
  const result=job.result||{};
  const rel=relativeAudio(job,candidate.audio);
  const url=rel?audioUrl(job.id,rel):'';
  const truncated=candidate.truncated===true||Object.values(candidate.truncated||{}).some(Boolean);
  const duration=Number(candidate.audio_seconds||candidate.audio_info?.duration_seconds);
  const version=Number.isInteger(candidate.index)&&candidate.index>0?candidate.index:index+1;
  const multi=count>1||result.requested_candidates>1;
  const seed=candidate.seed??result.generated_result?.candidates?.[0]?.seed;
  const details=[multi?`版本 ${version}`:'',voiceDescription({...result,...candidate}),
    result.midi_document_version?`MIDI v${Number(result.midi_document_version)}（生成时固定版本）`:'',
    Number.isFinite(duration)&&duration>0?`${duration.toFixed(1)} 秒`:'',seed!=null?`Seed ${escapeHtml(seed)}`:''].filter(Boolean).join(' · ');
  const name=escapeHtml(`${kindLabel(job.kind)}${multi?'版本 '+version:'结果'}`);
  const download=url?`<a class="ghost compact audio-download" href="${url}" download aria-label="下载${name}音频">下载音频</a>`:'';
  return {rel,url,name,details,truncated,download};
}

function historyMedia(job){
  const result=job.result||{},takes=resultTakes(result);
  const partial=partialMessage(job);
  const rows=takes.map((take,i)=>{
    const {url,name,details,truncated,download}=describeTake(job,take,i,takes.length);
    const player=url?`<audio controls preload="none" aria-label="${name}试听" src="${studioPreviewUrl(url)}"></audio>`:'<p class="meta">音频路径不可用，请查看原任务文件。</p>';
    const summary=[details,truncated?'已截断':''].filter(Boolean).join(' · ');
    return `<div class="comparison-result">${summary?`<p class="meta">${summary}</p>`:''}${player}
      ${download?`<div class="toolbar">${download}</div>`:''}${stemPlayers(job,take)}</div>`;
  }).join('');
  const stems=takes.includes(result)?'':stemPlayers(job,result);
  return (partial?`<p class="meta">${partial}</p>`:'')+rows+stems;
}

function renderJob(job, target) {
  const result=job.result||{},candidates=resultTakes(result);
  if(job.kind==='transcribe'){
    const files=resultFiles(job);
    const edit=relativeAudio(job,result.midi)?`<button class="ghost" type="button" onclick="midiOpenTranscription('${job.id}')">在 MIDI 编辑器校对</button>`:'';
    target.innerHTML=`<article class="result-card"><b>扒谱完成 · 请对照原曲校对</b><p class="meta">${escapeHtml(result.timing?.mode==='audio-clock'?'已修正弱起补齐造成的位移，并按音频时间生成 ABC。原始 MIDI 保留识别时序。':'当前为节拍整理版；尚未完成音频时间对齐。')}</p>${(result.warnings||[]).map(w=>`<p class="meta">${escapeHtml(w)}</p>`).join('')}<div class="toolbar">${files}${edit}<button class="ghost" type="button" onclick="exportJob('${job.id}',this)">导出全部文件</button></div></article>`;return;
  }
  if (!candidates.length) {target.innerHTML=`<div class="result-card"><b>任务完成</b><pre class="meta">${escapeHtml(JSON.stringify(result,null,2))}</pre></div>`;return;}
  const partial=partialMessage(job);
  target.innerHTML=(partial?`<div class="result-card">${partial}</div>`:'')+candidates.map((candidate,index)=>{
    const {rel,url,name,details,truncated,download}=describeTake(job,candidate,index,candidates.length);
    const player=url?`<audio controls preload="metadata" aria-label="${name}试听" src="${studioPreviewUrl(url)}"></audio>`:'<p class="meta">音频路径不可用，请查看原任务文件。</p>';
    const fileAttr=`data-audio-relative="${escapeHtml(rel||'')}"`;
    const remixVoice=job.kind==='mulacover_remix'&&rel?`<button class="primary" type="button" ${fileAttr} onclick="sendJobAudioToCover('${job.id}',this.dataset.audioRelative)">发送到音色转换</button>`:'';
    const midiEdit=job.kind==='mulacover_remix'&&relativeAudio(job,result.melody_midi)?`<button class="ghost" type="button" onclick="midiOpenJobCondition('${job.id}')">编辑本次 MIDI 条件</button>`:rel?`<button class="ghost" type="button" ${fileAttr} onclick="midiOpenJobAudio('${job.id}',this.dataset.audioRelative)">提取并编辑 MIDI</button>`:'';
    const info=[details,`任务 ${escapeHtml(shortId(job.id))}`].filter(Boolean).join(' · ');
    const badge=!url?'音频不可用':truncated?'已截断':'完整';
    return `<article class="result-card"><header><div><b>${escapeHtml(kindLabel(job.kind) + (job.yue2_model ? " · " + job.yue2_model : ""))}${url?' · 可试听':''}</b><div class="meta">${info}</div></div><span class="badge">${badge}</span></header>${player}<div class="toolbar">${download}${resultFiles(job)}${remixVoice}${midiEdit}${TERMINAL.has(job.status)?`<button class="ghost" onclick="exportJob('${job.id}',this)">导出全部文件</button>`:''}</div>${stemPlayers(job,{...result,...candidate})}</article>`;
  }).join('');
}

const exportingJobs = new Set();
async function exportJob(id,button) {
  if(exportingJobs.has(id))return;
  exportingJobs.add(id);
  const label=button?.textContent;
  if(button){button.disabled=true;button.textContent='正在导出…';}
  try {
    const data=await api('/api/export',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({job_id:id})});
    await uiAlert(`已导出到\n${data.destination}`);
  } catch (error) { await uiAlert(error.message); }
  finally {
    exportingJobs.delete(id);
    if(button){button.disabled=false;button.textContent=label;}
  }
}
window.exportJob = exportJob;

async function sendJobAudioToCover(jobId, relative) {
  try {
    setLocalInputSource('#cover-file', {$job_file:{job_id:jobId,relative},name:`MuLaCover-${jobId}.flac`},
      `MuLaCover-${jobId}.flac`, audioUrl(jobId, relative));
    window.setCoverMode?.('direct');
    $('.tab[data-tab="cover"]').click();
  } catch (error) { alert(error.message); }
}
window.sendJobAudioToCover = sendJobAudioToCover;

// Only the persistent player may continue when its source panel is hidden.
function pauseStudioAudio(except=null) {
  for (const audio of $$('audio')) if(audio!==except&&!audio.paused)audio.pause();
}
document.addEventListener('play',event=>{
  const audio=event.target;
  if(!(audio instanceof HTMLAudioElement)||audio.paused)return;
  if(audio.closest('.panel:not(.active)')){audio.pause();return;}
  pauseStudioAudio(audio);
  document.dispatchEvent(new Event('studio-media-play'));
},true);

function activateTab(button, userInitiated = true) {
  for(const audio of $$('.panel.active audio')){
    if(audio.closest('.panel').id!==button.dataset.tab&&!audio.paused)audio.pause();
  }
  savedValue('active-tab', button.dataset.tab);
  document.body.dataset.activeTab = button.dataset.tab;
  $('#model-settings').open = false;
  if((userInitiated||matchMedia('(max-width:1024px)').matches) && button.closest('.studio-sidebar'))button.scrollIntoView({block:'nearest',inline:'center'});
  $$('.tab').forEach(item => { const active=item.dataset.tab===button.dataset.tab;item.classList.toggle('active',active);if(active)item.setAttribute('aria-current','page');else item.removeAttribute('aria-current'); });
  $$('#workspace-menu-dialog [data-go-tab]').forEach(item => { const active=item.dataset.goTab===button.dataset.tab;item.classList.toggle('active',active);if(active)item.setAttribute('aria-current','page');else item.removeAttribute('aria-current'); });
  $$('.panel').forEach(panel => panel.classList.toggle('active', panel.id === button.dataset.tab));
  window.scrollTo({top: 0, left: 0, behavior: 'auto'});
  if (button.dataset.tab === 'history') loadHistory();
  if (button.dataset.tab === 'assistant') window.assistantRestoreCurrentScope?.();
}
$$('.tab').forEach(button => button.onclick = () => activateTab(button, true));
const restoredTab = savedValue('active-tab');
const allowedTabs = ['project', 'assets', 'training', 'create', 'plan', 'remix', 'midi', 'cover', 'history', 'assistant', 'voices'];
const initialTab = allowedTabs.includes(restoredTab) ? restoredTab : document.body.dataset.activeTab;
if ('scrollRestoration' in history) history.scrollRestoration = 'manual';
activateTab($(`.tab[data-tab="${initialTab}"]`), false);
// Resizing into the horizontal navigation should not move the workspace itself.
const studioNav = $('.studio-sidebar');
if (studioNav && 'ResizeObserver' in window) {
  new ResizeObserver(() => {
    if (!matchMedia('(max-width:1024px)').matches) return;
    const active = studioNav.querySelector('.tab.active');
    if (!active) return;
    const tab = active.getBoundingClientRect(), nav = studioNav.getBoundingClientRect();
    if (tab.left < nav.left || tab.right > nav.right) {
      studioNav.scrollLeft += (tab.left + tab.right - nav.left - nav.right) / 2;
    }
  }).observe(studioNav);
}
requestAnimationFrame(() => window.scrollTo({top: 0, left: 0, behavior: 'auto'}));

const workspaceMenuDialog = $('#workspace-menu-dialog');
$('#mobile-workspace-menu').onclick = () => workspaceMenuDialog.showModal();
workspaceMenuDialog.addEventListener('click', event => { if(event.target.closest('[data-go-tab]'))workspaceMenuDialog.close(); });

function openHistory() { $('.tab[data-tab="history"]').click(); $('#history').scrollIntoView({behavior: 'smooth', block: 'start'}); }
function openTaskCenter() { $('#task-center').scrollIntoView({behavior: 'smooth', block: 'nearest'}); }
document.addEventListener('click', event => {
  const goTab = event.target.closest('[data-go-tab]');
  if (goTab) {
    const target = $(`.tab[data-tab="${goTab.dataset.goTab}"]`);
    if (target) target.click();
  }
  const cancel = event.target.closest('[data-cancel-job]'); if (cancel) cancelJob(cancel.dataset.cancelJob, cancel);
});
$('#open-history').onclick = openHistory;
$('#task-center-jump').onclick = openTaskCenter;
$('#model-settings-form').onsubmit = event => {
  event.preventDefault();
  saveModelDirectory($('#model-directory').value);
};
$('#default-model-directory').onclick = async () => {
  try {
    const data = await api('/api/settings');
    $('#model-directory').value = data.default_model_directory;
    await saveModelDirectory(data.default_model_directory);
  } catch (error) { $('#model-settings-result').textContent = `恢复失败：${error.message}`; }
};

$('#create-form').onsubmit = async event => {
  event.preventDefault(); $('#create-result').innerHTML = '';
  if (window.aceStudio?.enabled('create')) return window.aceStudio.create('create');
  try { await submit('generate', formObject(event.target), $('#create-result'), $('#create-button')); }
  catch (error) { renderScopedFailure($('#create-result'),error); }
};

function requiredFieldLabel(field) {
  const label = field.closest('label');
  if (!label) return '此项';
  const copy = label.cloneNode(true);
  copy.querySelectorAll('input,select,textarea,button,output').forEach(element => element.remove());
  return copy.textContent.replace(/（.*?）/g, '').trim() || '此项';
}
document.addEventListener('invalid', event => {
  const field = event.target;
  if (!field.validity || typeof field.setCustomValidity !== 'function') return;
  if (field.validity.customError && field.dataset.requiredMessageActive !== 'true') return;
  const label = requiredFieldLabel(field);
  let message = '';
  if (field.validity.valueMissing) message = field.type === 'checkbox' || field.type === 'radio'
    ? `请先确认：${label}` : field.tagName === 'SELECT' ? `请选择${label}` : `请填写${label}`;
  else if (field.validity.rangeUnderflow) message = `${label}不能小于 ${field.min}`;
  else if (field.validity.rangeOverflow) message = `${label}不能大于 ${field.max}`;
  else if (field.validity.tooLong) message = `${label}最多 ${field.maxLength} 个字符`;
  else if (field.validity.tooShort) message = `${label}至少 ${field.minLength} 个字符`;
  else if (field.validity.stepMismatch || field.validity.badInput || field.validity.typeMismatch || field.validity.patternMismatch) message = `请填写有效的${label}`;
  if (!message) return;
  field.dataset.requiredMessageActive = 'true';
  field.setCustomValidity(message);
}, true);
function clearFieldMessage(field) {
  if (field.dataset?.requiredMessageActive === 'true') {
    delete field.dataset.requiredMessageActive;
    field.setCustomValidity('');
  }
}
for (const eventName of ['input', 'change']) document.addEventListener(eventName, event => clearFieldMessage(event.target), true);

$('#plan-form').onsubmit = async event => {
  event.preventDefault();
  if (window.aceStudio?.enabled('plan')) return window.aceStudio.create('plan');
  const revision = window.assistantDraftRevision?.('plan');
  const projectScope=String(window.workbenchProjectId?.()||'');
  try {
    const request = formObject(event.target); request.backend = 'torch-eager';
    const job = await submit('plan', request, null, $('#plan-button'), projectScope);
    if(String(window.workbenchProjectId?.()||'')!==projectScope)return;
    const apply = () => {
      planState = {...job.result, request, source: 'saved_exact'};
      $('#plan-abc').value = job.result.abc || ''; $('#plan-exact').disabled = false; $('#plan-exact').checked = true; $('#plan-abc').disabled = true;
      showPlanAbcStatus('');
      $('#plan-badge').textContent = job.result.truncated ? '计划已截断' : '原始计划'; $('#plan-workbench').classList.remove('hidden');
      window.assistantDraftChanged?.('plan');
    };
    if (window.assistantDraftRevision?.('plan') === revision) apply();
    else {
      const notice = document.createElement('div'); notice.className = 'result-card'; notice.textContent = '计划已完成，当前草稿已有新编辑，因此没有覆盖。';
      const button = document.createElement('button'); button.className = 'ghost'; button.textContent = '载入这份计划'; button.onclick = async () => { if (await uiConfirm('替换当前乐谱草稿？') && String(window.workbenchProjectId?.()||'')===projectScope) apply(); };
      notice.append(button); $('#plan-result').append(notice);
    }
  } catch (error) { renderScopedFailure($('#plan-result'),error,projectScope); }
};

$('#plan-exact').onchange = event => { $('#plan-abc').disabled = event.target.checked; };
$('#plan-abc').disabled = true;
function showPlanAbcStatus(message, failed = false) {
  const status = $('#plan-abc-status');
  status.textContent = message || '';
  status.classList.toggle('error', failed);
  if (!failed) return;
  const match = String(message || '').match(/第\s*(\d+)\s*行/);
  if (!match) return;
  const textarea = $('#plan-abc'), line = Math.max(1, Number(match[1]));
  const lines = textarea.value.split('\n');
  const start = lines.slice(0, line - 1).reduce((length, value) => length + value.length + 1, 0);
  const end = start + (lines[line - 1] || '').length;
  textarea.focus();
  textarea.setSelectionRange(start, end);
  const lineHeight = parseFloat(getComputedStyle(textarea).lineHeight) || 20;
  textarea.scrollTop = Math.max(0, (line - 3) * lineHeight);
}
async function validatePlanAbc() {
  const button = $('#validate-plan-abc');
  if (button.disabled) return false;
  button.disabled = true;
  const abc=$('#plan-abc').value, cot=$('#plan-form').elements.cot?.value||'full';
  const project=String(window.workbenchProjectId?.()||''), revision=window.assistantDraftRevision?.('plan');
  const current=()=>project===String(window.workbenchProjectId?.()||'') &&
    abc===$('#plan-abc').value && cot===($('#plan-form').elements.cot?.value||'full') &&
    revision===window.assistantDraftRevision?.('plan');
  showPlanAbcStatus('正在校验当前 ABC…');
  try {
    await api('/api/assistant/validate-abc', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({abc, cot})});
    if (!current()) return false;
    showPlanAbcStatus('校验通过：符合 YuE2 官方原生双声部子集。');
    return true;
  } catch (error) {
    if (current()) showPlanAbcStatus(error.message, true);
    return false;
  } finally {
    if (!current() && $('#plan-abc-status').textContent==='正在校验当前 ABC…') showPlanAbcStatus('草稿已更改，请重新校验。');
    button.disabled = false;
  }
}
$('#validate-plan-abc').onclick = validatePlanAbc;
$('#plan-abc').addEventListener('input', () => showPlanAbcStatus('ABC 已修改，请重新校验。'));
window.importPlanAbc = (abc, badge = '外部导入谱 · 重新生成') => {
  const request = formObject($('#plan-form'));
  planState = {source: 'imported_abc', request: {style: request.style || '', lyrics: request.lyrics || '', cot: request.cot || 'full'}};
  $('#plan-abc').value = String(abc || '');
  $('#plan-abc').disabled = false;
  $('#plan-exact').checked = false;
  $('#plan-exact').disabled = true;
  showPlanAbcStatus('');
  $('#plan-badge').textContent = badge;
  $('#plan-workbench').classList.remove('hidden');
  window.assistantDraftChanged?.('plan');
};
$('#render-plan').onclick = async () => {
  if (window.aceStudio?.enabled('plan')) {
    const select=$('#ace-plan-tools [data-ace=engine]');
    select.value='yue';select.dispatchEvent(new Event('change',{bubbles:true}));
    $('#ace-plan-tools').scrollIntoView({block:'start'});return;
  }
  if (!planState) return;
  const projectScope=String(window.workbenchProjectId?.()||'');
  const imported = planState.source === 'imported_abc', exact = !imported && $('#plan-exact').checked;
  const request = imported ? {} : {plan_dir: planState.plan_dir, exact, backend: 'torch-eager'};
  try {
    if (!exact) {
      const form = $('#plan-form');
      if (!form.reportValidity()) return;
      if (!await validatePlanAbc()) return;
      Object.assign(request, formObject(form), {abc: $('#plan-abc').value, candidates: 1});
    }
    await submit(imported ? 'generate' : 'render_plan', request, $('#plan-result'), $('#render-plan'), projectScope);
  } catch (error) { renderScopedFailure($('#plan-result'),error,projectScope); }
};
$('#download-abc').onclick = () => { const blob = new Blob([$('#plan-abc').value], {type: 'text/plain;charset=utf-8'}); const anchor = document.createElement('a'); anchor.href = URL.createObjectURL(blob); anchor.download = 'score.abc'; anchor.click(); URL.revokeObjectURL(anchor.href); };

let coverInputRevision = 0;
function bindUploadPreview(inputSelector, dropSelector, previewSelector, buttonSelector) {
  const input = $(inputSelector), drop = $(dropSelector), preview = $(previewSelector);
  const audio = preview.querySelector('audio'), status = preview.querySelector('[data-preview-status]');
  const defaultName = drop.querySelector('b').textContent, defaultStatus = status.textContent;
  let objectUrl = null;
  const release = () => {
    audio.pause();
    audio.removeAttribute('src');
    audio.load();
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null;
  };
  const render = () => {
    release();
    const file = input.files[0], local = localInputReference(input), button = $(buttonSelector);
    const present = Boolean(file || local), name = file?.name || input.dataset.localName;
    coverInputRevision++;
    if (button.id==='transcribe-button') button.disabled = !present || Boolean(button.dataset.jobId || button.dataset.submitting);
    refreshCoverAction();
    drop.querySelector('b').textContent = present ? name : defaultName;
    preview.classList.toggle('hidden', !present);
    status.textContent = local ? '来自本地资产库或任务结果；提交时由服务端直接引用，不占用浏览器内存。' : defaultStatus;
    if (file) {
      objectUrl = URL.createObjectURL(file);
      audio.src = objectUrl;
      audio.load();
    } else if (local && input.dataset.localPreview) {
      audio.src = studioPreviewUrl(input.dataset.localPreview);
      audio.load();
    } else { audio.removeAttribute('src'); audio.load(); }
  };
  input.onchange = () => { clearLocalInputReference(input); render(); };
  input.addEventListener('local-source-change', render);
  preview.querySelector('[data-replace]').onclick = () => input.click();
  audio.addEventListener('error', () => {
    if (objectUrl && audio.error) status.textContent = '浏览器无法试听此文件，可换用 WAV、MP3 或 FLAC；仍可尝试上传处理。';
  });
  window.addEventListener('pagehide', event => { if (!event.persisted) release(); });
}

function updateMessage(message, state = '') {
  const action = $('.update-action');
  action.classList.toggle('available', state === 'available');
  action.classList.toggle('installing', state === 'installing');
  $('#update-status').textContent = message;
}

const studioUpdate = {busy:false, offer:null, installing:false};
async function studioCheckUpdate(manual = false) {
  const button = $('#update-button');
  if (studioUpdate.busy) return;
  studioUpdate.busy = true;
  studioUpdate.offer = null;
  button.disabled = true;
  button.textContent = '检查中…';
  try {
    const info = await api('/api/update/check' + (manual ? '?refresh=1' : ''));
    if (info.channel !== 'studio') throw new Error('请刷新工作室页面后重试');
    $('#update-status').dataset.version = info.current_version;
    if (info.update_available) {
      studioUpdate.offer = info;
      button.textContent = '更新到 v' + info.latest_version;
      updateMessage('当前 v' + info.current_version + ' · 发现新版', 'available');
    } else {
      button.textContent = '检查更新';
      updateMessage('v' + info.current_version + ' · 已是最新版本');
    }
  } catch (error) {
    button.textContent = '检查更新';
    const version = $('#update-status').dataset.version || '';
    const text = manual ? (error.status ? error.message : '连接失败，请稍后重试') : '检查失败，可稍后重试';
    updateMessage((version ? 'v' + version + ' · ' : '') + text);
  } finally {
    studioUpdate.busy = false;
    button.disabled = false;
  }
}

async function studioWaitUpdate(target, transaction) {
  const deadline = Date.now() + 180000;
  const button = $('#update-button');
  button.textContent = '安装中…';
  updateMessage('正在安装并重启工作室，请保留此页面', 'installing');
  while (Date.now() < deadline) {
    await new Promise(resolve => setTimeout(resolve, 1100));
    let state;
    try { state = await api('/api/update/status', {signal:AbortSignal.timeout(4000)}); }
    catch { continue; }
    if (transaction && state.transaction_id !== transaction) continue;
    if (state.state === 'error') throw new Error(state.message || '更新未完成，请查看更新日志');
    if (state.state === 'complete' && state.target_version === target) {
      updateMessage('已更新到 v' + target + '，正在刷新…');
      location.reload();
      return;
    }
    if (state.message) updateMessage(state.message, 'installing');
  }
  throw new Error('暂时无法确认升级结果。请重新打开工作室并查看当前版本。');
}

async function studioInstallUpdate(info) {
  if (studioUpdate.busy) return;
  const button = $('#update-button');
  const version = info.latest_version;
  const size = (info.size / 1048576).toFixed(1);
  const question = '将从 GitHub 下载约 ' + size + ' MB 的工作室更新包，校验后备份程序并自动重启。\n\n项目、模型、音色和作品会保留。请先保存编辑中的内容，等待任务结束或安全暂停。';
  if (!await uiConfirm(question, '工作室 v' + info.current_version + ' → v' + version, '确认更新')) return;
  if (studioUpdate.busy) return;
  studioUpdate.busy = true;
  button.disabled = true;
  try {
    await window.assistantFlushDrafts?.();
    studioUpdate.installing = true;
    button.textContent = '更新中…';
    updateMessage('正在下载并校验工作室更新包', 'installing');
    let result;
    try {
      result = await api('/api/update/install', {method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({target_version:version})});
    } catch (err) {
      if (err.status) throw err;
      // The server may have exited just before the browser received its reply.
      result = {accepted:true, target_version:version};
    }
    if (!result.accepted || result.target_version !== version) throw new Error('更新未确认，请重新检查');
    await studioWaitUpdate(version, result.transaction_id);
  } catch (error) {
    studioUpdate.installing = studioUpdate.busy = false;
    studioUpdate.offer = null;
    button.disabled = false;
    button.textContent = '检查更新';
    updateMessage(error.message || '更新未完成，请重新检查');
    refreshWorkspace();
  }
}

async function studioInitializeUpdates() {
  const button = $('#update-button');
  button.onclick = () => studioUpdate.offer ? studioInstallUpdate(studioUpdate.offer) : studioCheckUpdate(true);
  try {
    const state = await api('/api/update/status');
    if (studioUpdate.busy || studioUpdate.offer) return;
    if (state.state === 'error' && state.transaction_id && Date.now() - state.updated_at * 1000 < 180000) {
      updateMessage(state.message || '上次更新未完成，请重新检查');
      return;
    }
    if (state.transaction_id && state.target_version && !['idle','complete','error'].includes(state.state)) {
      button.disabled = studioUpdate.busy = studioUpdate.installing = true;
      try { await studioWaitUpdate(state.target_version, state.transaction_id); }
      catch (err) {
        button.disabled = studioUpdate.busy = studioUpdate.installing = false;
        button.textContent = '检查更新'; updateMessage(err.message);
      }
      return;
    }
  } catch { /* normal check below can recover */ }
  await studioCheckUpdate();
}

bindUploadPreview('#cover-file', '#drop-zone', '#cover-preview', '#transcribe-button');
function setCoverMode(mode) {
  const direct = mode === 'direct';
  $('#cover-mode').value = direct ? 'direct' : 'generate';
  $('#transcribe-button').classList.toggle('hidden', direct);
  $('#ace-cover-tools').classList.toggle('hidden', direct);
  $('#cover-generation-fields').classList.toggle('hidden', direct);
  $('#cover-regenerate-choice').classList.toggle('hidden', direct);
  $('#cover .creation-options').style.gridTemplateColumns = direct ? '1fr' : '';
  if (direct) $('#cover-review').classList.remove('hidden');
  $('#cover-mode-hint').textContent = direct ? '上传已有歌曲，分离人声后转换音色，再与原伴奏混音；无需转谱或填写歌词。' : '从原曲提取旋律，核对歌词和曲风后重新生成歌曲。';
  $('#cover-voice-hint').textContent = direct ? '为上方上传歌曲的人声转换音色，保留原伴奏。' : '先生成歌曲，再分离人声并转换音色，最后与伴奏重新混音。';
  const button = $('#generate-reference-cover');
  button.dataset.idleLabel = direct ? '转换上传歌曲的音色' : '生成参考音色翻唱';
  coverInputRevision++;
  refreshCoverAction();
  savedValue('cover-mode', $('#cover-mode').value);
}
window.setCoverMode = setCoverMode;
$('#cover-mode').onchange = () => { setCoverMode($('#cover-mode').value); window.assistantDraftChanged?.('cover'); };
setCoverMode(savedValue('cover-mode') || 'generate');
$('#voice-backend').addEventListener('change',()=>{coverInputRevision++;});
$('#ace-cover-tools').addEventListener('change',event=>{if(event.target.id==='ace-transcription')coverInputRevision++;});
$('#transcribe-button').onclick = async () => {
  const input = $('#cover-file'); if (!inputHasSource(input)) return; const button = $('#transcribe-button');
  const revision = window.assistantDraftRevision?.('cover'), inputRevision = coverInputRevision;
  const projectScope=String(window.workbenchProjectId?.()||'');
  try {
    setSubmitting(button); button.textContent = localInputReference(input) ? '正在读取本地素材…' : '正在上传…';
    const sourcePath = await inputSourceValue(input);
    if(String(window.workbenchProjectId?.()||'')!==projectScope){restoreButton(button);return;}
    if(inputRevision!==coverInputRevision)throw new Error('原曲或转谱方式已更改，请重新提交。');
    const job = await submit($('#ace-transcription')?.value === 'ace' ? 'ace_transcribe' : 'transcribe', {source_path: sourcePath, melody_only: true, dtype: 'bf16', preset: 'default'}, null, button, projectScope);
    if(String(window.workbenchProjectId?.()||'')!==projectScope)return;
    if (coverInputRevision===inputRevision && window.assistantDraftRevision?.('cover') === revision) {
      window.aceStudio?.transcribed(job); $('#cover-abc').value = job.result.abc || ''; $('#cover-review').classList.remove('hidden'); window.assistantDraftChanged?.('cover');
    } else {
      const notice = document.createElement('div'); notice.className = 'result-card'; notice.textContent = '转谱已完成，当前草稿已有新编辑，因此没有覆盖。';
      const apply = document.createElement('button'); apply.className = 'ghost'; apply.textContent = '载入转谱结果'; apply.onclick = async () => { if (await uiConfirm('替换当前旋律 ABC？') && String(window.workbenchProjectId?.()||'')===projectScope) { window.aceStudio?.transcribed(job); $('#cover-abc').value = job.result.abc || ''; $('#cover-review').classList.remove('hidden'); window.assistantDraftChanged?.('cover'); } };
      notice.append(apply); $('#cover-result').append(notice);
    }
  } catch (error) { restoreButton(button);renderScopedFailure($('#cover-result'),error,projectScope); }
};
$('#generate-cover').onclick = async () => {
  if ($('#generate-cover').disabled) return;
  const request = {style: $('#cover-style').value, lyrics: $('#cover-lyrics').value, abc: $('#cover-abc').value, cot: 'melody', cfg_scale: 1, backend: 'torch-eager', candidates: 1};
  if (!request.lyrics.trim() && $('#cover').dataset.instrumental !== 'true') return alert('请先填写并核对歌词');
  if (!request.abc.trim()) return alert('请先转谱或导入有效的旋律 ABC');
  try { request.seed = coverSeedValue(); } catch (error) { return alert(error.message); }
  try { await submit('generate', request, $('#cover-result'), $('#generate-cover')); }
  catch (error) { renderScopedFailure($('#cover-result'),error); }
};

bindUploadPreview('#reference-file', '#reference-drop-zone', '#reference-preview', '#generate-reference-cover');
function readVoiceOptions(backend) {
  const fields = {vocal_gain_db:'voice-gain', accompaniment_gain_db:'backing-gain'};
  const settings = {backend};
  if (backend !== 'rvc') {
    Object.assign(fields,{diffusion_steps:'voice-steps',cfg_rate:'voice-cfg',semi_tone_shift:'voice-shift'});
    settings.auto_f0_adjust=$('#voice-auto-f0').checked;
  }
  if (backend !== 'seed-vc') {
    Object.assign(fields,{index_rate:'rvc-index-rate',protect:'rvc-protect',rvc_pitch_shift:'rvc-pitch-shift'});
    settings.voice_id=$('#rvc-cover-model').value;
    settings.speaker_id=Number($('#rvc-cover-speaker').value);
  }
  for(const [key,id] of Object.entries(fields)){
    const input=$('#'+id);
    if(!input.validity.valid) {
      const details=input.closest('details');
      if(details)details.open=true;
      input.reportValidity();
      return null;
    }
    settings[key]=Number(input.value);
  }
  return settings;
}

$('#generate-reference-cover').onclick = async () => {
  if ($('#generate-reference-cover').disabled) return;
  const projectScope=String(window.workbenchProjectId?.()||'');
  const direct = $('#cover-mode').value === 'direct', sourceInput = $('#cover-file');
  if (direct && !inputHasSource(sourceInput)) return alert('请先选择要转换音色的歌曲');
  if (!direct && $('#cover').dataset.instrumental === 'true') return alert('纯器乐没有可转换的人声，请使用旋律重制');
  const referenceInput = $('#reference-file');
  const backend = $('#voice-backend').value;
  if (backend !== 'rvc' && !inputHasSource(referenceInput)) return alert('请先选择参考音色');
  if (backend !== 'seed-vc' && !$('#rvc-cover-model').value) return alert('请先到“我的音色 / 训练”创建或导入音色模型');
  const voice=readVoiceOptions(backend);
  if (!voice) return;
  try { if (!direct) generationMemoryBudget(); } catch (error) { return alert(error.message); }
  const generate = {style: $('#cover-style').value, lyrics: $('#cover-lyrics').value, abc: $('#cover-abc').value, cot: 'melody', cfg_scale: 1, backend: 'torch-eager', candidates: 1, offload_ar: true, nar_query_chunk_size: 256, nar_attention: 'sdpa'};
  if (!direct && !generate.lyrics.trim()) return alert('请先填写并核对歌词');
  if (!direct && !generate.abc.trim()) return alert('请先转谱或导入有效的旋律 ABC');
  try { if (!direct) generate.seed = coverSeedValue(); } catch (error) { return alert(error.message); }
  const button = $('#generate-reference-cover'), inputRevision = coverInputRevision;
  const sourcesUnchanged = () => {
    if (inputRevision !== coverInputRevision || String(window.workbenchProjectId?.()||'') !== projectScope ||
        backend !== $('#voice-backend').value) throw new Error('原曲、参考音色或转换方式已更改，请确认后重新提交。');
  };
  setSubmitting(button);
  try {
    if (backend !== 'rvc') voice.reference_path = await inputSourceValue(referenceInput);
    sourcesUnchanged();
    if (direct) {
      const sourcePath = await inputSourceValue(sourceInput);
      sourcesUnchanged();
      await submit('voice_convert', {...voice, source_path: sourcePath}, $('#cover-result'), button, projectScope);
    } else await submit('reference_cover', {generate, voice}, $('#cover-result'), button, projectScope);
  } catch (error) { restoreButton(button);renderScopedFailure($('#cover-result'),error,projectScope); }
};

function firstResultAudio(job) {
  return job.result?.audio || job.result?.candidates?.[0]?.audio;
}

function refreshHistoryProgress(jobs){
  if(historyPending||!$('#history').classList.contains('active'))return;
  const state=job=>[job.status,job.stage,job.resumed_by,job.ace_precision,job.result?.completed_candidates,
    ...(job.ace_sessions||[]).map(s=>[s.session,s.status,!!s.frames].join('/'))].join('|');
  for(const old of historyPageJobs){
    const job=jobs.find(j=>j.id===old.id);
    if(!job)continue;
    if(state(old)!==state(job)){
      // Requery with the actual filters and page offset when a job moves between states.
      void loadHistory();
      return;
    }
    if(old.kind.startsWith('ace_')&&!TERMINAL.has(old.status)){
      const card=$('#history-list').querySelector(`[data-select-job="${old.id}"]`)?.closest('.history-card');
      if(card)window.aceStudio?.updateLive(card,job);
    }
  }
}

function removeHistoryCard(card){
  card.querySelectorAll('audio').forEach(a=>{historyAudioObserver?.unobserve(a);a.pause();});
  card.remove();
}

function syncHistoryCards(jobs,markup,empty){
  const list=$('#history-list');
  const existing=new Map();
  const ids=new Set(jobs.map(job=>job.id));
  for(const card of [...list.children]){
    const id=card.querySelector('[data-select-job]')?.dataset.selectJob;
    if(!ids.has(id))removeHistoryCard(card);
    else existing.set(id,card);
  }
  if(!jobs.length){list.innerHTML=empty;return;}
  // Preserve media, keyboard focus and open log/track details on unaffected cards.
  const template=document.createElement('template');
  jobs.forEach((job,i)=>{
    let card=existing.get(job.id);
    if(!card||historyMarkup.get(card)!==markup[i]){
      if(card)removeHistoryCard(card);
      template.innerHTML=markup[i];
      card=template.content.firstElementChild;
      historyMarkup.set(card,markup[i]);
      for(const audio of card.querySelectorAll('audio[preload="none"]'))historyAudioObserver?.observe(audio);
    }
    const at=list.children[i]||null;
    if(card!==at){
      if(card.isConnected&&list.moveBefore)list.moveBefore(card,at);
      else list.insertBefore(card,at);
    }
    const input=card.querySelector('[data-select-job]');
    if(!['complete','failed','cancelled'].includes(job.status))selectedHistoryJobs.delete(job.id);
    input.checked=selectedHistoryJobs.has(job.id);
  });
}

function resetHistoryList(error=null) {
  historyPageJobs=[];historyTotal=0;selectedHistoryJobs.clear();
  const list=$('#history-list');
  [...list.children].forEach(removeHistoryCard);
  $('#history-prev').disabled=$('#history-next').disabled=true;
  $('#history-page-status').textContent=error?'读取失败':'正在读取…';
  updateHistorySelection();
  if(error){
    list.innerHTML=`<p class="status-failed">${escapeHtml(error.message)}</p><button class="ghost compact" type="button">重新读取任务</button>`;
    list.querySelector('button').onclick=loadHistory;
  }
}
function changeHistoryFilter(delay=false) {
  clearTimeout(historyQueryTimer);historyLoadRevision++;historyOffset=0;resetHistoryList();
  if(delay)historyQueryTimer=setTimeout(loadHistory,250);
  else loadHistory();
}
async function loadHistory() {
  clearTimeout(historyQueryTimer);
  const revision=++historyLoadRevision;
  historyPending=revision;
  $('#history-prev').disabled=$('#history-next').disabled=true;
  try {
    const query=new URLSearchParams({limit:historyPageSize,offset:historyOffset});
    if($('#history-status').value)query.set('status',$('#history-status').value);if($('#history-kind').value)query.set('kind',$('#history-kind').value);if($('#history-project').value)query.set('project_id',$('#history-project').value);if($('#history-query').value.trim())query.set('q',$('#history-query').value.trim());
    const {jobs,total} = await api('/api/jobs?' + query);if(revision!==historyLoadRevision)return;historyTotal=total;historyPageJobs=jobs;if(historyOffset>0&&historyOffset>=total){historyOffset=Math.max(0,Math.floor((total-1)/historyPageSize)*historyPageSize);return loadHistory();}
    const historyHasFilters=Boolean($('#history-status').value||$('#history-kind').value||$('#history-project').value||$('#history-query').value.trim());
    const markup=jobs.map(job=>{
      const result=job.result||{};
      const internalKinds=new Set(['assistant','doctor','yue2_training_assets','yue2_prepare','workbench_migrate','rvc_import','rvc_storage_move','midi_extract']);
      const canExport=(job.status === 'complete' || (TERMINAL.has(job.status) && result.comparison && result.candidates?.length)) && job.result && !internalKinds.has(job.kind);
      const jobName=`${kindLabel(job.kind)}任务 ${shortId(job.id)}`;
      const exportButton = canExport ? `<button class="ghost" onclick="exportJob('${job.id}',this)" aria-label="${job.kind==='yue2_train'?'导出模型包':'导出'}：${escapeHtml(jobName)}">${job.kind==='yue2_train'?'导出模型包':'导出'}</button>` : '';
      const retryButton = (['failed', 'cancelled'].includes(job.status)||job.kind==='midi_extract'&&result.partial) && ['generate', 'reference_cover', 'voice_convert', 'render_plan', 'mulacover_remix', 'midi_extract', 'rvc_train', 'rvc_import', 'rvc_separate', 'rvc_storage_move'].includes(job.kind) ? `<button class="ghost compact" data-kind="${job.kind}" onclick="resumeJob('${job.id}', this)" aria-label="继续：${escapeHtml(jobName)}">${job.kind==='midi_extract'&&result.partial?'重新识别失败轨':job.resumable || ['rvc_train','rvc_storage_move'].includes(job.kind) ? '从已保存阶段继续' : '重新运行'}</button>` : '';
      const midiResult=job.kind==='midi_extract'&&result.midi_document_id?`<button class="ghost" type="button" onclick="midiOpenExtractionResult('${job.id}')">编辑 / 下载 MIDI</button>`:'';
      const partialMidi=job.kind==='midi_extract'&&result.partial?'<div class="history-error"><b>部分完成</b><span>成功识别的轨道已保存，失败轨道可重新识别。</span></div>':'';
      const logButtons = (job.kind === 'assistant' ? `<button class="ghost compact" onclick="openAssistantJob('${job.id}')" aria-label="查看或继续：${escapeHtml(jobName)}">查看 / 继续创作</button>` : '') + (job.status === 'failed' ? `<button class="ghost compact" onclick="toggleJobLog('${job.id}', this)" aria-label="查看日志：${escapeHtml(jobName)}">查看任务日志</button><button class="ghost compact" onclick="openDirectory('logs')">打开日志目录</button>` : '');

      const errorDetail=String(job.error||'').trim(),errorSummary=publicErrorSummary(errorDetail);
      const errorBlock=errorDetail?`<div class="history-error"><b>任务未完成</b><span>${escapeHtml(errorSummary)}</span>${errorDetail!==errorSummary?`<details><summary>查看错误详情</summary><pre>${escapeHtml(errorDetail)}</pre></details>`:''}</div>`:'';
      const canClean=['complete','failed','cancelled'].includes(job.status);
      const select=`<input type="checkbox" class="cleanup-select" data-select-job="${job.id}" aria-label="选择清理：${escapeHtml(jobName)}" ${canClean?'':'disabled'} title="${canClean?'可选择清理；执行前检查引用':'正在运行、排队或暂停的任务会保留'}">`;
      const clean=canClean?`<button class="ghost compact" type="button" data-clean-job="${job.id}" aria-label="清理：${escapeHtml(jobName)}">清理任务</button>`:'';
      if(job.kind.startsWith('ace_') && window.aceStudio) return `<article class="history-card"><header>${select}<div><b>${escapeHtml(kindLabel(job.kind) + (job.yue2_model ? " · " + job.yue2_model : ""))} · ${job.resumed_by?'已续作':escapeHtml(stageLabel(job.status))}</b><div class="meta">${job.id} · ${escapeHtml(job.summary)}</div></div></header>${window.aceStudio.cards(job,true)}<div class="toolbar">${job.status==='failed'?'<button class="ghost compact" onclick="openDirectory(\'logs\')">打开日志目录</button>':''}${clean}</div></article>`;
      return `<article class="history-card"><header>${select}<div><b>${escapeHtml(kindLabel(job.kind) + (job.yue2_model ? " · " + job.yue2_model : ""))}</b><div class="meta">${escapeHtml(job.id)} · ${new Date(job.created_at * 1000).toLocaleString()} · ${escapeHtml(sourceLabel(job.source))}</div>${job.summary?`<div class="meta">${escapeHtml(job.summary)}</div>`:''}</div></header><b class="status-${job.status}">${escapeHtml(job.status === 'running' ? stageLabel(job.stage) : stageLabel(job.status))}</b>${errorBlock}${partialMidi}${historyMedia(job)}<div class="toolbar">${resultFiles(job)}${midiResult}${exportButton}${retryButton}${logButtons}${clean}</div><pre class="job-log hidden"></pre></article>`;
    });
    syncHistoryCards(jobs,markup, `<div class="empty-state"><i class="bi bi-clock-history"></i><b>还没有符合条件的任务</b><p>${historyHasFilters?'清除筛选可查看全部任务记录。':'完成的任务会显示在这里。'}</p>${historyHasFilters?'<button id="clear-history-filters" class="ghost compact" type="button">清除筛选</button>':''}</div>`);
    const clearHistory=$('#clear-history-filters');if(clearHistory)clearHistory.onclick=()=>{$('#history-status').value='';$('#history-kind').value='';$('#history-project').value='';$('#history-query').value='';changeHistoryFilter();};
    $$('[data-select-job]').forEach(input=>input.onchange=()=>{if(input.checked&&selectedHistoryJobs.size>=500){input.checked=false;$('#history-cleanup-status').textContent='每次最多选择 500 项任务。';return;}input.checked?selectedHistoryJobs.add(input.dataset.selectJob):selectedHistoryJobs.delete(input.dataset.selectJob);updateHistorySelection();});
    $$('[data-clean-job]').forEach(button=>button.onclick=()=>cleanupJobs({ids:[button.dataset.cleanJob]}));
    updateHistorySelection();
    const page=Math.floor(historyOffset/historyPageSize)+1,pages=Math.max(1,Math.ceil(historyTotal/historyPageSize));$('#history-page-status').textContent=`第 ${page} / ${pages} 页 · ${historyTotal} 项`;$('#history-prev').disabled=historyOffset<=0;$('#history-next').disabled=historyOffset+historyPageSize>=historyTotal;
  } catch (error) { if(revision===historyLoadRevision)resetHistoryList(error); }
  finally{if(historyPending===revision)historyPending=0;}
}

function updateHistorySelection() {
  const eligible=historyPageJobs.filter(job=>['complete','failed','cancelled'].includes(job.status)).map(job=>job.id),selected=eligible.filter(id=>selectedHistoryJobs.has(id)).length;
  $('#history-selection-count').textContent=`已选 ${selectedHistoryJobs.size} 项（可跨页）`;
  $('#history-clear-selection').disabled=jobCleanupBusy||!selectedHistoryJobs.size;
  $('#history-select-page').checked=eligible.length>0&&selected===eligible.length;
  $('#history-select-page').indeterminate=selected>0&&selected<eligible.length;
  $('#history-select-page').disabled=jobCleanupBusy||!eligible.length;
  $('#cleanup-selected-jobs').disabled=jobCleanupBusy||!selectedHistoryJobs.size;
  const status=$('#history-status').value,cleanup=$('#cleanup-failed-jobs');
  cleanup.textContent=status==='failed'?'清理失败任务':status==='cancelled'?'清理已取消任务':'清理失败 / 取消任务';
  cleanup.disabled=jobCleanupBusy||!historyTotal||!['','failed','cancelled'].includes(status);
  $$('[data-select-job]').forEach(input=>input.disabled=jobCleanupBusy||!eligible.includes(input.dataset.selectJob));
  $$('[data-clean-job]').forEach(button=>button.disabled=jobCleanupBusy);
}
async function cleanupJobs(data) {
  if(jobCleanupBusy)return;
  jobCleanupBusy=true;updateHistorySelection();
  const status=$('#history-cleanup-status');
  try {
    status.textContent='正在检查可清理任务与文件引用…';
    const preview=await api('/api/jobs/cleanup-preview',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
    const protection=preview.skipped.slice(0,5).map(item=>`${shortId(item.id)}：${item.reason}`).join('\n');
    if(!preview.deletable.length){status.textContent='没有可清理的任务。'+(protection?' '+protection:'');return;}
    const message=`将永久删除 ${preview.deletable.length} 项任务及其结果、日志，约释放 ${(preview.bytes/1048576).toFixed(1)} MB。资产库、模型、训练数据和已导出文件独立保留。\n\n任务：${preview.deletable.slice(0,6).join('、')}${preview.deletable.length>6?'等':''}\n保留 ${preview.skipped.length} 项${protection?'：\n'+protection:'。'}\n\n每次最多 500 项。删除后不能继续这些任务，请先导出需要保留的结果。`;
    if(!await uiConfirm(message,'清理任务记录','确认清理')){status.textContent='已取消清理，任务和文件未删除。';return;}
    // Delete precisely the reviewed IDs, then check their current references again.
    const report=await api('/api/jobs/cleanup',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({ids:preview.deletable,confirmed:true})});
    report.deleted.forEach(id=>{selectedHistoryJobs.delete(id);observedJobs.delete(id);$$('[data-job-id]').filter(element=>element.dataset.jobId===id).forEach(element=>{element.querySelectorAll('audio').forEach(audio=>audio.pause());element.replaceChildren();delete element.dataset.jobId;});});
    status.textContent=`已清理 ${report.deleted.length} 项任务，释放 ${(report.released_bytes/1048576).toFixed(1)} MB；保留 ${preview.skipped.length+report.skipped.length} 项。`+(report.errors.length?' '+report.errors.map(item=>item.reason).join('；'):'');
    await Promise.all([loadHistory(),loadRetention(),refreshWorkspace()]);
  } catch(error){status.textContent=`清理失败：${error.message}`;}
  finally{jobCleanupBusy=false;updateHistorySelection();}
}
$('#history-select-page').onchange=event=>{historyPageJobs.filter(job=>['complete','failed','cancelled'].includes(job.status)).forEach(job=>{if(event.target.checked&&selectedHistoryJobs.size<500)selectedHistoryJobs.add(job.id);else if(!event.target.checked)selectedHistoryJobs.delete(job.id);});$$('[data-select-job]').forEach(input=>input.checked=selectedHistoryJobs.has(input.dataset.selectJob));updateHistorySelection();};
$('#history-clear-selection').onclick=()=>{selectedHistoryJobs.clear();$$('[data-select-job]').forEach(input=>input.checked=false);updateHistorySelection();};
$('#cleanup-selected-jobs').onclick=()=>cleanupJobs({ids:[...selectedHistoryJobs]});
$('#cleanup-failed-jobs').onclick=()=>cleanupJobs({mode:'failed_cancelled',filters:{status:$('#history-status').value,kind:$('#history-kind').value,project_id:$('#history-project').value,query:$('#history-query').value.trim()}});

async function loadRetention() {
  try {
    const data = await api('/api/retention'); const total = ['jobs', 'uploads', 'logs'].reduce((sum, key) => sum + (data.usage[key]?.gib || 0), 0);
    $('#storage-usage').textContent = `受管存储 ${total.toFixed(2)} GiB · 导出永久保留`;
  } catch (error) { $('#storage-usage').textContent = `存储状态失败：${error.message}`; }
}

async function cleanupStorage() {
  if (!await uiConfirm('将按当前保留策略删除过期任务、临时上传和日志；正在使用的文件与 exports 导出作品会保留。\n\n确定开始清理？', '清理本地存储', '开始清理')) return;
  try {
    const report = await api('/api/retention/cleanup', {method: 'POST'}); const deleted = Object.values(report.deleted || {}).reduce((sum, items) => sum + items.length, 0);
    alert(`清理完成：删除 ${deleted} 项；重要作品请保存在 exports`); await Promise.all([loadHistory(), loadRetention()]);
  } catch (error) { alert(error.message); }
}

function formatMemoryStatus(data) {
  const target = $('#memory-status');
  if (!target) return;
  const memory = data?.memory || data;
  const aggregate = memory?.aggregate;
  const current = data?.current_job;
  if (!memory?.available || !aggregate) {
    target.textContent = current ? '显存：任务运行中 · worker 独立释放' : '显存：未检测到 NVIDIA 状态';
    target.title = memory?.error || 'nvidia-smi 不可用';
    return;
  }
  const free = Number(aggregate.free_gib || 0).toFixed(1);
  const total = Number(aggregate.total_gib || 0).toFixed(1);
  target.textContent = `显存可用 ${free} / ${total} GiB${current ? ' · 任务运行中' : ''}`;
  target.title = `已用 ${Number(aggregate.used_gib || 0).toFixed(1)} GiB；清理按钮不会删除文件`;
}

async function loadMemoryStatus() {
  try { formatMemoryStatus(await api('/api/memory/status')); }
  catch (error) { const target = $('#memory-status'); if (target) target.textContent = `显存状态失败：${error.message}`; }
}

async function clearMemory() {
  const button = $('#free-memory');
  if (button) { button.disabled = true; button.textContent = '正在清理显存…'; }
  try {
    const data = await api('/api/memory/free', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'});
    formatMemoryStatus(data.after ? {memory: data.after, ...data.state} : data);
    alert(data.message || '显存缓存已清理');
  } catch (error) { alert(error.message); }
  finally { if (button) { button.disabled = false; button.textContent = '清理显存（不删文件）'; } await loadMemoryStatus(); }
}

const cancellationPending = new Set();
async function cancelJob(id, button = null, force = false) {
  if (!id || cancellationPending.has(id)) return;
  const previous = button?.textContent;
  cancellationPending.add(id);
  if (button) { button.disabled = true; button.textContent = '正在取消…'; }
  try {
    await api(`/api/jobs/${id}/cancel`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({force})});
  } catch (error) {
    if (button) { button.disabled = false; button.textContent = previous; }
    alert(error.message);
  } finally {
    cancellationPending.delete(id);
    await refreshWorkspace();
  }
}
window.cancelJob = cancelJob;

$('#cancel-active').onclick = () => cancelJob(currentJobId);
$('#refresh-history').onclick = () => { loadHistory(); loadRetention(); };
for(const id of ['history-status','history-kind','history-project'])$('#'+id).onchange=()=>changeHistoryFilter();
$('#history-query').oninput=()=>changeHistoryFilter(true);
$('#history-prev').onclick=()=>{historyOffset=Math.max(0,historyOffset-historyPageSize);loadHistory();};
$('#history-next').onclick=()=>{if(historyOffset+historyPageSize<historyTotal){historyOffset+=historyPageSize;loadHistory();}};
$('#cleanup-storage').onclick = cleanupStorage;
$('#free-memory').onclick = clearMemory;
$('#doctor-button').onclick = async () => {
  const button = $('#doctor-button'); const action = $('.doctor-action');
  try { const job = await submit('doctor', {verify_hashes: true}, null, button); action.dataset.result = `自检通过 · ${job.result.gpu} · ${job.result.accelerator}`; }
  catch (error) { action.dataset.result = `自检未通过 · ${error.message}`; }
};


refreshWorkspace(); loadModelSettings(); loadHistory(); loadRetention(); loadMemoryStatus();
studioInitializeUpdates();
setInterval(refreshWorkspace, 1200);
setInterval(loadMemoryStatus, 5000);
