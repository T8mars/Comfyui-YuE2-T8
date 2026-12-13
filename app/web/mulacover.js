(() => {
  const form = $('#remix-form');
  if (!form) return;
  const mode = $('#remix-source-mode'), audioInput = $('#remix-file');
  const styleMode = $('#remix-style-mode');
  const melodyInput = $('#remix-melody-midi'), chordInput = $('#remix-chord-midi'), drumInput = $('#remix-drum-midi');
  const button = $('#remix-button'), status = $('#remix-model-status');
  const preview = $('#remix-preview'), player = preview.querySelector('audio');
  let previewUrl = '', modelsReady = false, submitting = false, sourceRevision = 0;
  const midiInputs = [melodyInput, chordInput, drumInput];
  const sharedFields = [...form.querySelectorAll('[data-generation-memory],[data-generation-loading]')];

  function draftKey() { return `remix-draft:${String(window.workbenchProjectId?.() || '__global__')}`; }
  function saveDraft() {
    const values = {};
    for (const field of form.elements) {
      const shared = typeof field.matches === 'function' && field.matches('[data-generation-memory],[data-generation-loading]');
      if (field.name && field.type !== 'file' && !shared) values[field.name] = field.value;
    }
    savedValue(draftKey(), JSON.stringify(values));
  }
  function restoreDraft() {
    let values = {};
    try { values = JSON.parse(savedValue(draftKey()) || '{}'); } catch {}
    for (const field of form.elements) {
      const shared = typeof field.matches === 'function' && field.matches('[data-generation-memory],[data-generation-loading]');
      if (field.name && field.type !== 'file' && !shared && values[field.name] !== undefined) field.value = values[field.name];
    }
    if (values.style_mode === undefined && ['topic','genre','instrument','mood'].some(key=>values[key])) styleMode.value = 'custom';
  }
  function switchProjectDraft() {
    sourceRevision++;
    for (const input of [audioInput, ...midiInputs]) clearLocalInputReference(input);
    const shared = sharedFields.map(field => field.value);
    form.reset();
    sharedFields.forEach((field, index) => field.value = shared[index]);
    restoreDraft();
    updateStyleMode();
    updateSourceMode();
    updatePreview();
  }
  function sourceReady() {
    return mode.value === 'audio' ? inputHasSource(audioInput) : inputHasSource(melodyInput) && inputHasSource(chordInput);
  }
  function updateStyleMode() {
    const custom = styleMode.value === 'custom';
    for (const label of form.querySelectorAll('[data-remix-style]')) {
      label.classList.toggle('hidden', !custom);
      label.querySelector('input').disabled = !custom;
    }
    $('#remix-style-hint').textContent = custom
      ? '填写至少一项主题、流派、乐器或情绪；这些条件会影响新版本的编曲。'
      : '不额外指定流派、乐器或情绪；参考歌曲提供旋律、和弦与鼓点条件，生成结果仍可能改变原编曲和音色。';
  }
  function updateButtonState() {
    if (!button.dataset.jobId) button.disabled = submitting || !modelsReady || !sourceReady();
  }
  function updateSourceMode() {
    const audio = mode.value === 'audio';
    $('#remix-audio-source').classList.toggle('hidden', !audio);
    $('#remix-midi-source').classList.toggle('hidden', audio);
    audioInput.disabled = !audio;
    for (const input of [melodyInput, chordInput, drumInput]) input.disabled = audio;
    for (const input of midiInputs) showMidiSource(input);
    saveDraft(); updateButtonState();
  }
  function updatePreview() {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    const file = audioInput.files[0], local = localInputReference(audioInput), present = Boolean(file || local);
    preview.classList.toggle('hidden', !present);
    preview.querySelector('b').textContent = present ? '参考歌曲 · ' + (file?.name || audioInput.dataset.localName || '本地音频') : '参考歌曲试听';
    $('#remix-drop-zone').classList.toggle('hidden', present);
    if (file) { previewUrl = URL.createObjectURL(file); player.src = previewUrl; }
    else if (local && audioInput.dataset.localPreview) { player.src = studioPreviewUrl(audioInput.dataset.localPreview); player.load(); previewUrl = ''; }
    else { player.removeAttribute('src'); player.load(); previewUrl = ''; }
    updateButtonState();
  }
  async function refreshModelState() {
    try {
      const health = await api('/api/health'), state = health.ready?.mulacover_models;
      modelsReady = Boolean(health.ready?.capabilities?.mulacover);
      if (modelsReady) status.textContent = 'MuLaCover 模型已就绪；生成过程会依次载入转谱、曲风、编曲和解码组件。';
      else {
        const missing = Object.entries(state?.components || {}).filter(([, value]) => !value.ready).map(([name]) => name);
        status.textContent = `MuLaCover 模型未完整安装${missing.length ? `：${missing.join('、')}` : ''}。请在“模型与设置”中确认模型目录。`;
      }
    } catch (error) { status.textContent = `模型状态读取失败：${error.message}`; modelsReady = false; }
    updateButtonState();
  }

  function showMidiSource(input) {
    const selected = inputHasSource(input);
    input.required = !input.disabled && input !== drumInput && !localInputReference(input);
    input.classList.toggle('hidden', selected);
    const detail = input.closest('.remix-track').querySelector('.remix-track-detail');
    detail.classList.toggle('hidden', !selected);
    detail.querySelector('span').textContent = input.files[0]?.name || input.dataset.localName || '';
  }
  for (const input of midiInputs) {
    const label = input.closest('label'), track = document.createElement('div');
    const name = label.textContent.trim();
    track.className = 'remix-track';
    label.before(track);
    track.append(label);
    const detail = document.createElement('div');
    detail.className = 'remix-track-detail hidden';
    detail.innerHTML = '<span role="status"></span><div><button type="button" class="ghost compact">更换</button><button type="button" class="ghost compact">移除</button></div>';
    track.append(detail);
    const [replace, clear] = detail.querySelectorAll('button');
    replace.setAttribute('aria-label', '更换' + name);
    clear.setAttribute('aria-label', '移除' + name);
    clear.dataset.clearMidi = input.id.split('-')[1];
    replace.onclick = () => input.click();
    clear.onclick = () => {
      input.value = '';
      input.dispatchEvent(new Event('change', {bubbles: true}));
      input.focus();
    };
    input.onchange = () => { clearLocalInputReference(input); showMidiSource(input); updateButtonState(); };
    input.addEventListener('local-source-change', () => { showMidiSource(input); updateButtonState(); });
  }
  for (const input of [mode, audioInput, ...midiInputs]) {
    for (const event of ['change', 'local-source-change']) input.addEventListener(event, () => sourceRevision++);
  }
  restoreDraft(); updateStyleMode(); updateSourceMode(); updatePreview(); refreshModelState();
  window.mulacoverSaveDraft = saveDraft;
  window.mulacoverRestoreDraft = switchProjectDraft;
  mode.onchange = updateSourceMode;
  styleMode.onchange = () => { updateStyleMode(); saveDraft(); };
  audioInput.onchange = () => { clearLocalInputReference(audioInput); updatePreview(); };
  audioInput.addEventListener('local-source-change', updatePreview);
  $('#remix-replace').onclick = () => audioInput.click();
  form.addEventListener('input', event => { if (event.target.type !== 'file') saveDraft(); });
  window.addEventListener('beforeunload', () => { if (previewUrl) URL.revokeObjectURL(previewUrl); });

  form.onsubmit = async event => {
    event.preventDefault();
    if (submitting || button.dataset.jobId) return;
    const revision = sourceRevision, projectScope = String(window.workbenchProjectId?.() || '');
    submitting = true;
    setSubmitting(button);
    try {
      if (!modelsReady) throw new Error('MuLaCover 模型尚未安装完整');
      if (!sourceReady()) throw new Error(mode.value === 'audio' ? '请先选择参考歌曲' : '请同时选择旋律 MIDI 和和弦 MIDI');
      const data = Object.fromEntries(new FormData(form).entries());
      for (const key of ['duration_seconds','semitone_shift','octave_shift','topk']) data[key] = Number(data[key]);
      for (const key of ['cfg_scale','temperature']) data[key] = Number(data[key]);
      data.seed = safeSeed(data.seed); data.decode_seed = safeSeed(data.decode_seed);
      if (mode.value === 'audio') {
        data.source_path = await inputSourceValue(audioInput);
      } else {
        const [melody, chord, drum] = await Promise.all([
          inputSourceValue(melodyInput), inputSourceValue(chordInput), inputSourceValue(drumInput)
        ]);
        data.melody_midi = melody; data.chord_midi = chord;
        if (drum) data.drum_midi = drum;
      }
      if (projectScope !== String(window.workbenchProjectId?.() || '')) { restoreButton(button); return; }
      if (sourceRevision !== revision) throw new Error('音频或 MIDI 来源已更改，请确认当前素材后重新提交。');
      saveDraft();
      await submit('mulacover_remix', data, $('#remix-result'), button, projectScope);
    } catch (error) { restoreButton(button); renderScopedFailure($('#remix-result'), error, projectScope); }
    finally { submitting = false; updateButtonState(); }
  };
  setInterval(refreshModelState, 15000);
})();
