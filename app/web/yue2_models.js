// Keep the backbone separate from optional style adapters and the ACE engine.
(() => {
  const base = 'YuE2-3B', ftw = 'YuE2-RS-FTW-4.6B_v2', tw = 'YuE2-3B-RS-TW-2.0x0.75';
  const labels = {[base]:'3B · 原版', [ftw]:'4.6B v2 · RS-FTW', [tw]:'3B · RS-TW 2.0 × 0.75'};
  const fields = new Map();
  let catalog = {};
  function value(panel) {
    return fields.get(panel)?.select.value || base;
  }
  function matchStyle(select, restore = false) {
    if (!select) return;
    if (restore && select.value && select.selectedOptions[0]?.dataset.backbone) {
      fields.get('create').select.value = select.selectedOptions[0].dataset.backbone;
      update('create');
    }
    for (const option of select.options) {
      const mismatched = !!option.value && (option.dataset.backbone || base) !== value('create');
      option.hidden = option.disabled = mismatched;
    }
    if (select.selectedOptions[0]?.disabled) select.value = '';
    const mode = select.form?.elements.namedItem('cot');
    if (mode) {
      if (select.value) mode.value = 'off';
      for (const option of mode.options) {
        if (option.value === 'off') continue;
        option.disabled = !!select.value;
        option.title = select.value ? '请先取消歌曲风格 LoRA' : '';
      }
    }
  }
  function restore(panel, name, legacy = false) {
    const field = fields.get(panel);
    if (!field) return;
    field.select.value = Object.hasOwn(labels, name) ? name : base;
    update(panel);
    if (panel === 'create') matchStyle(document.querySelector('#create-form [data-style-model]'), legacy);
  }
  function update(panel) {
    const {box,select,info,engine} = fields.get(panel);
    box.hidden = !!engine && engine.value !== 'yue';
    if (box.hidden) return;
    for (const option of select.options) {
      const state = catalog[option.value];
      const label = labels[option.value] + (!state ? '' : state.ready ? ' · 已安装' : ' · 不可用');
      if (option.textContent !== label) option.textContent = label;
    }
    const item = catalog[select.value];
    const detail = !item ? '正在检查模型目录…' : item.ready
      ? item.layers + ' 层 · ' + item.path
      : (item.error || '请检查目录 ' + item.path);
    const text = item && !item.ready ? detail : '';
    if (info.textContent !== text) info.textContent = text;
    select.title = detail;
    box.querySelector('button').title = '刷新安装状态与路径\n' + detail;
    const path = box.querySelector('output');
    if (path.textContent !== (text ? '' : detail)) path.textContent = text ? '' : detail;
  }
  function refresh(ready) {
    if (!ready?.yue2_models) return;
    catalog = ready.yue2_models;
    for (const panel of fields.keys()) update(panel);
  }
  for (const panel of ['create','plan','cover','training']) {
    const form = document.querySelector(panel === 'cover' ? '#cover-generation-fields' : '#' + panel + '-form');
    if (!form) continue;
    const engine = document.querySelector('#ace-' + panel + '-tools [data-ace=engine]');
    const box = document.createElement('div');
    box.className = 'yue2-picker';
    box.innerHTML = '<div><label>YuE2 底模<select data-yue2-model></select></label>' +
      '<button type="button" class="ghost compact" aria-label="刷新底模并查看安装路径">刷新 / 路径</button></div>' +
      '<small role="status"></small><output hidden></output>';
    const select = box.querySelector('select'), info = box.querySelector('small'), path = box.querySelector('output');
    if (panel === 'training') {
      // Restore the draft before replacing the static field.
      const initial = form.elements.yue2_model;
      select.name = 'yue2_model';
      select.append(...Array.from(initial.options));
      initial.closest('label').replaceWith(box);
    } else {
      for (const [id,label] of Object.entries(labels)) select.add(new Option(label,id));
      if (engine) engine.closest('label').after(box);
      else form.prepend(box);
    }
    fields.set(panel,{box,select,info,engine});
    engine?.addEventListener('change', () => update(panel));
    const state = document.querySelector('#ace-' + panel + '-tools .ace-options');
    if (state && engine) new MutationObserver(() => update(panel)).observe(state,{attributes:true,attributeFilter:['class']});
    select.onchange = () => {
      update(panel);
      if (panel === 'create') {
        const style = form.querySelector('[data-style-model]');
        if (style) delete style.dataset.pendingModelId;
        matchStyle(style);
      }
    };
    box.querySelector('button').onclick = async () => {
      path.hidden = !path.hidden;
      try { refresh((await api('/api/health')).ready); }
      catch (e) { info.textContent = e.message; }
    };
    update(panel);
  }
  const style = document.querySelector('#create-form [data-style-model]');
  style?.form?.querySelector('[name=cot]')?.addEventListener('change', () => matchStyle(style));
  window.yue2Models = {value,refresh,matchStyle,restore};
  matchStyle(document.querySelector('#create-form [data-style-model]'), true);
})();