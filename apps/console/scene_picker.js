'use strict';

// Both instances use a single revision. A late read must never undo a newer one.
function createSceneDirectory(request, onUpdate) {
  const listeners = new Set();
  let generation = 0, coverageGeneration = 0, snapshot, layouts;
  function publish() {
    for (const picker of listeners) picker.setData(snapshot, layouts);
    onUpdate?.(snapshot);
  }
  async function refresh() {
    const tag = ++generation;
    try {
      const data = await request('/catalog');
      if (tag !== generation) return false;
      snapshot = data;
      publish();
      return true;
    } catch (error) {
      if (tag === generation) for (const picker of listeners) picker.warn(error.message);
      return false;
    }
  }
  async function open() {
    refresh();
    const tag = ++coverageGeneration;
    try {
      const data = await request('/catalog/coverage');
      if (tag === coverageGeneration) layouts = new Map(data.tasks.map(row => [row.task, row]));
    } catch {
      if (tag === coverageGeneration) layouts = null;
    }
    if (snapshot && tag === coverageGeneration) publish();
  }
  async function write(action, data) {
    try {
      const result = await request('/catalog/' + action, data);
      if (!await refresh() && !result.warning) result.warning = '写入成功，请重新打开目录核对。';
      return result;
    } catch (error) {
      if (error.status === 409 || ['REVISION_CONFLICT', 'STATE_CONFLICT', 'DUPLICATE_ID',
          'DESTINATION_EXISTS', 'INVALID_TRANSITION'].includes(error.code)) {
        const refreshed = await refresh();
        const hint = refreshed ? '已刷新目录，请核对后操作。' : '刷新失败，请重新打开目录。';
        throw Object.assign(new Error(error.message + '。' + hint), {refreshed});
      }
      throw error;
    }
  }
  async function verify(data, progress) {
    const {job} = await request('/catalog/verify', data);
    const stages = {reset:'复位',positive:'正例',empty:'空动作',insufficient:'不足开度',slip:'偏移越界',replay:'重放'};
    for (;;) {
      const status = await request('/catalog/verification?job=' + encodeURIComponent(job));
      if (status.status !== 'running') {
        await refresh();
        return status;
      }
      progress('正在验题 · ' + (stages[status.stage] || status.stage));
      await new Promise(resolve => setTimeout(resolve, 1000));
    }
  }
  window.addEventListener('focus', refresh);
  return {
    connect(options) {
      const picker = createScenePicker({...options, request, onOpen: open, onVerify: verify,
        onAdd: data => write('add', data), onMove: data => write('move', data)});
      listeners.add(picker);
      return picker;
    },
    refresh
  };
}

function createScenePicker({mount, context, defaultView, onSelect, onMove, onAdd, onOpen, onVerify, request}) {
  const collection = context === 'collection';
  const states = {released:'正式评测', verifying:'待验题', disabled:'已停用'};
  const conditions = {normal:'正常起点', missing_view:'缺一路画面', new_layout:'新布局', recovery:'失败恢复'};
  const storageKey = 'wmllm.scene-picker.' + context;
  let expanded = new Set(['released','verifying','disabled','trossen','rigid_pick_place','environment','deformable']);
  try {
    const stored = sessionStorage.getItem(storageKey);
    if (stored) expanded = new Set(JSON.parse(stored));
  } catch {} // srcdoc may have opaque origin.
  let navigation = 0, localOnly = false;
  let view = defaultView, managing = false, writing = false;
  let data, layouts, selected = {}, sceneKey, itemId, choices, editing = false;

  function node(tag, cls, text) {
    const result = document.createElement(tag);
    result.className = cls;
    if (text != null) result.textContent = text;
    return result;
  }
  function button(text, fn, cls = '') {
    const b = node('button', cls, text);
    b.type = 'button';
    b.onclick = fn;
    return b;
  }
  function pressed(b, active) {
    b.setAttribute('aria-pressed', String(active));
    return b;
  }
  const trigger = button('选择场景', open, 'sp-trigger');
  trigger.setAttribute('aria-haspopup','dialog');
  mount.append(trigger);
  const modal = node('dialog','sp-dialog');
  modal.setAttribute('aria-label', collection ? '选择采集场景' : '选择仿真场景或评测题');
  document.body.append(modal);
  const tabs = node('div','sp-tabs'), top = node('div','sp-top');
  const search = node('input','sp-search');
  search.type = 'search';
  search.placeholder = '搜索场景、物体、平台或能力';
  search.setAttribute('aria-label',search.placeholder);
  search.oninput = renderTree;
  top.append(tabs, search, button('关闭', () => modal.close(), 'compact'));
  const panes = node('div','sp-panes'), tree = node('div','sp-tree'), detail = node('div','sp-detail');
  const foot = node('div','sp-foot'), message = node('span','sp-message');
  message.setAttribute('role','status');
  foot.append(message);
  const manage = button('查看本地题库', () => {
    localOnly = !localOnly;
    managing = false;
    search.value = '';
    choose(selected.sceneKey, null);
  }, 'sp-link');
  if (collection) foot.append(manage);
  panes.append(tree, detail);
  modal.append(top, panes, foot);
  modal.addEventListener('cancel', e => { if (writing) e.preventDefault(); });
  const localCatalog = {
    render: renderCatalog,
    show(id) {
      itemId = id;
      const item = itemFor(id);
      sceneKey = item?.scene;
      managing = item?.state === 'disabled';
      renderDetail();
    },
    leave() {
      itemId = null;
      editing = managing = false;
    }
  };
  const benchmarks = collection ? null : createBenchmarkPicker({request, tree, detail, search, warn, localCatalog});
  modal.addEventListener('close', () => { ++navigation; benchmarks?.stop(); });

  function warn(text) { message.textContent = text; }
  function open() {
    search.value = '';
    if (selected.itemId && !collection) view = 'benchmark';
    localOnly = collection && !!selected.itemId;
    managing = itemFor(selected.itemId)?.state === 'disabled';
    warn('');
    choose(selected.sceneKey, selected.itemId);
    modal.showModal();
    search.focus();
    onOpen?.();
  }
  function sceneFor(key) { return data?.scenes.find(s => s.key === key); }
  function itemFor(id) { return data?.items.find(i => i.id === id); }
  function enabled(scene) { return scene.available && (!choices || choices.has(scene.key)); }
  function choose(key, id) {
    ++navigation;
    sceneKey = key;
    itemId = id;
    editing = false;
    render();
    detail.scrollTop = 0;
  }
  function commit(purpose, scene, item) {
    if (trigger.disabled || writing) return;
    const choice = {purpose, sceneKey:scene.key, itemId:item?.id, item, catalogRevision:data.revision};
    if (onSelect(choice) !== false) modal.close();
  }
  function progress(scene) {
    if (!scene.coverage_task) return '未设目标';
    if (layouts === undefined) return '读取中…';
    if (!layouts) return '统计不可用';
    const row = layouts.get(scene.coverage_task);
    return row ? row.collected + '/' + row.target + ' 布局' : '未设目标';
  }
  function matches(...values) {
    return values.flat(Infinity).join(' ').toLowerCase().includes(search.value.trim().toLowerCase());
  }
  function matchScene(scene) {
    const families = data.families.filter(f => f.id === scene.family || scene.secondary_families.includes(f.id));
    return matches(scene.name, scene.key, scene.robot, data.platforms[scene.platform], scene.object,
      scene.stage, scene.capability, families.map(f => f.name));
  }
  function group(parent, id, title, count, rows, empty = '暂无匹配场景') {
    const box = node('details','sp-group'), summary = node('summary','',title);
    summary.append(node('small','',count));
    box.open = !!search.value.trim() || expanded.has(id);
    summary.onclick = () => {
      if (search.value.trim()) return;
      if (box.open) expanded.delete(id); else expanded.add(id);
      try { sessionStorage.setItem(storageKey, JSON.stringify([...expanded])); } catch {}
    };
    box.append(summary,...rows);
    if (!rows.length) box.append(node('p','sp-empty',empty));
    parent.append(box);
  }
  function leaf(text, badge, active, fn) {
    const b = pressed(button('',fn,'sp-leaf'),active);
    b.append(node('span','',text),node('small','',badge));
    return b;
  }
  function itemRow(item, activeId, select) {
    const scene = sceneFor(item.scene);
    const status = item.state === 'released' && item.verification !== 'passed' ? '需重新验题' : states[item.state];
    const row = leaf(item.title + ' · ' + conditions[item.condition], status, item.id === activeId,
      () => { ++navigation; editing = false; select(item.id); });
    row.title = item.id + ' · ' + (scene?.robot || item.scene);
    row.firstChild.append(node('small','sp-id',item.id));
    return row;
  }
  function renderCatalog(parent, activeId, select) {
    if (!data) {
      parent.append(node('p','sp-empty','正在读取本地题库…'));
      return;
    }
    for (const state of Object.keys(states)) {
      const items = data.items.filter(i => i.state === state && (matches(i.id,i.title,i.scene,i.spec.instruction)
        || (sceneFor(i.scene) && matchScene(sceneFor(i.scene)))));
      group(parent,state,states[state],items.length,items.map(i=>itemRow(i,activeId,select)), '暂无匹配题目');
    }
  }
  function sceneRow(scene) {
    let badge = view === 'distribution' ? progress(scene) : scene.robot;
    if (!scene.available) badge = '环境不可用';
    else if (!enabled(scene)) badge = '不可采集';
    const active = sceneFor(sceneKey);
    const variant = scene.platform === 'trossen' && active?.template === scene.template;
    const name = scene.platform === 'piper' ? scene.name.replace(scene.object[0] + ' · ','') : scene.name;
    return leaf(name, badge, !itemId && (variant || sceneKey === scene.key),
      () => choose(scene.key, null));
  }
  function sceneRows(scenes) {
    const rows = node('div','sp-rows');
    const products = new Map();
    for (const scene of scenes) {
      if (scene.platform !== 'piper') {
        rows.append(sceneRow(scene));
        continue;
      }
      const product = scene.object[0] || '其他商品';
      if (!products.has(product)) products.set(product,[]);
      products.get(product).push(scene);
    }
    for (const [product, variants] of products) {
      group(rows,view + '/' + product,product,variants.length,variants.map(sceneRow));
    }
    return scenes.length ? [rows] : [];
  }
  function renderTree() {
    if (!data) return;
    const scroll = tree.scrollTop;
    tree.replaceChildren();
    const scenes = data.scenes.filter(s => s.platform !== 'trossen' || s.key === s.template ||
      !sceneFor(s.template)?.available);
    const visible = scenes.filter(matchScene);
    if (localOnly) {
      renderCatalog(tree,itemId,id=>{
        const item = itemFor(id);
        managing = item.state==='disabled';
        choose(item.scene,id);
      });
    } else if (view === 'platform') {
      for (const [id,title] of Object.entries(data.platforms)) {
        const all = visible.filter(s => s.platform === id);
        if (all.length) group(tree,id,title,all.length,sceneRows(all));
      }
    } else {
      for (const family of data.families) {
        const rows = visible.filter(s => s.family === family.id);
        group(tree,family.id,family.name,'仿真 ' + family.count,sceneRows(rows),
          family.templates.length ? '暂无匹配场景' : '暂无仿真场景 · 待补充');
      }
    }
    tree.scrollTop = scroll;
  }

  function fingerprint(scene, item) {
    const spec = item?.spec, family = data.families.find(f => f.id === scene.family);
    const axes = [['机器人',scene.robot],['任务族',family?.name],['物体',scene.object],
      ['操作阶段',scene.stage],['结果','待实测'],['相机视角',spec?.observation.views || scene.views]];
    const list = node('dl','sp-axes');
    for (const [name, value] of axes) {
      const text = Array.isArray(value) ? value.join(' · ') : value;
      list.append(node('dt','',name),node('dd','',text || '未配置'));
    }
    const stat = node('div','sp-progress','采集布局　' + progress(scene));
    const row = layouts?.get(scene.coverage_task);
    if (row) {
      const bar = node('progress','');
      bar.max = row.target;
      bar.value = row.collected;
      stat.append(bar);
    }
    const abilities = spec?.capability || scene.capability;
    detail.append(list,node('p','sp-abilities','考察能力　' + (abilities.join(' · ') || '未配置')),stat);
  }

  function guard() {
    const tag = navigation, id = itemId, origin = view;
    return () => modal.open && navigation === tag && view === origin &&
      (origin !== 'benchmark' || benchmarks.isLocal(id));
  }
  function busy(value) {
    writing = value;
    if (value) modal.setAttribute('aria-busy','true');
    else modal.removeAttribute('aria-busy');
  }
  async function change(fn, payload) {
    if (writing || trigger.disabled) return;
    const current = guard();
    busy(true);
    warn('正在更新…');
    let result;
    try {
      result = await fn({revision:data.revision, ...payload});
    } catch (e) {
      if (!current()) return;
      if (e.refreshed) editing = false;
      warn(e.message);
    } finally {
      busy(false);
      if (!result && current()) renderDetail();
    }
    if (!result || !current()) return;
    const item = result.item;
    editing = false;
    managing = item.state === 'disabled';
    expanded.add(item.state);
    search.value = '';
    if (collection) localOnly = true;
    else view = 'benchmark';
    choose(item.scene,item.id);
    warn(result.warning || '已更新 · ' + states[item.state]);
  }
  async function verifyItem(item) {
    if (writing || trigger.disabled) return;
    const current = guard();
    busy(true);
    renderDetail();
    warn('正在启动验题…');
    try {
      const status = await onVerify({revision:data.revision, item_id:item.id}, text=>{ if (current()) warn(text); });
      if (current()) warn(status.passed ? '验题通过，可在「移动到」中选择正式评测。' : '验题未通过 · ' + status.message);
    } catch (error) {
      if (current()) warn(error.message);
      onOpen?.();
    } finally {
      busy(false);
      if (current()) renderDetail();
    }
  }
  function moveMenu(item) {
    const menu = node('details','sp-move');
    menu.inert = writing;
    menu.append(node('summary','','移动到 ▾'));
    const reason = node('input','');
    reason.placeholder = '操作原因（选填）';
    reason.maxLength = 500;
    menu.append(reason);
    for (const target of item.allowed_moves) {
      const move = button(states[target], () => change(onMove, {
        item_id:item.id, from:item.state, to:target, reason:reason.value.trim()
      }));
      move.disabled = writing;
      menu.append(move);
    }
    if (item.state === 'verifying' && !item.allowed_moves.includes('released')) {
      const release = button('正式评测 · 需验题通过');
      release.disabled = true;
      menu.append(release);
    }
    menu.ontoggle = () => { if (menu.open) menu.scrollIntoView({block:'nearest'}); };
    detail.append(menu);
  }
  function addForm(scene) {
    editing = true;
    const revision = data.revision;
    const form = node('form','sp-form');
    function input(label, type, initial) {
      const wrap = node('label','',label), field = node('input','');
      field.type = type;
      field.value = initial;
      wrap.append(field);
      form.append(wrap);
      return field;
    }
    const id = input('题目 ID','text','');
    id.required = true;
    id.pattern = '[a-z0-9][a-z0-9_\\-]{0,95}';
    id.placeholder = '如 drawer_normal_002';
    const pair = input('配对组（默认同 ID）','text','');
    const seed = input('起点种子','number',scene.seed ?? '');
    seed.required = true;
    seed.min = 0;
    seed.max = 4294967295;
    const select = node('select','');
    select.setAttribute('aria-label','评测条件');
    for (const key of ['normal','missing_view','new_layout']) select.add(new Option(conditions[key],key));
    const missing = node('select','');
    missing.setAttribute('aria-label','移除视角');
    for (const camera of scene.views) missing.add(new Option('移除 ' + camera,camera));
    select.onchange = () => { missing.hidden = select.value !== 'missing_view'; };
    select.onchange();
    const submit = node('button','sp-primary','确认加入');
    form.append(select,missing,node('small','','默认使用原生串行协议。尚无判据的场景会标为待配置。恢复题需要完整 YAML。'),
      submit, button('取消', () => {editing = false; renderDetail();}));
    form.onsubmit = e => {
      e.preventDefault();
      change(onAdd, {revision,item_id:id.value, scene:scene.key, seed:seed.valueAsNumber,
        pair_group:pair.value || id.value, condition:select.value,
        ...(missing.hidden ? {} : {missing_view:missing.value})});
    };
    detail.replaceChildren(node('h2','',scene.name + ' · 新建为待验题'),form);
    id.focus();
  }

  function renderDetail() {
    if (editing || (view==='benchmark' && !benchmarks.isLocal(itemId))) return;
    const scene = sceneFor(sceneKey), item = itemFor(itemId);
    detail.replaceChildren();
    if (!scene || ((managing || localOnly) && !item)) {
      detail.append(node('p','sp-empty',localOnly ? '请选择本地评测题。' : '请选择场景或评测题。'));
      if (item) moveMenu(item);
      return;
    }
    detail.append(node('small','sp-kicker',data.platforms[scene.platform]),
      node('h2','',item ? item.title : scene.name));
    if (!item && scene.platform === 'trossen') {
      const layouts = data.scenes.filter(s => s.template === scene.template && enabled(s));
      if (layouts.length) {
        const select = node('select','sp-layout');
        select.setAttribute('aria-label','调试布局');
        for (const s of layouts) select.add(new Option('布局 · ' + (s.seed ?? s.name),s.key));
        select.value = scene.key;
        select.onchange = () => choose(select.value,null);
        detail.append(select);
      }
    }
    fingerprint(scene,item);
    if (item) {
      const spec = item.spec, exec = spec.execution;
      const status = spec.judge.ref === 'pending@v1' ? '判据待配置' :
        {passed:'验题通过', stale:'需重新验题', required:'尚无通过报告'}[item.verification];
      const protocol = node('div','sp-protocol');
      protocol.append(node('b','',states[item.state] + ' · 协议锁定 · ' + status),
        node('small','sp-id',item.id + ' · ' + conditions[item.condition]),
        node('p','',spec.instruction),node('p','', '种子 ' + spec.start.seed + ' · 原生串行 · ' +
        exec.max_rounds + ' 轮 · 显式 stop'),node('small','',spec.judge.ref + ' · ' + spec.observation.views.join(' / ')));
      detail.append(protocol);
      if (!collection && !managing && enabled(scene)) {
        detail.append(button('选择此评测题', () => commit('evaluation',scene,item),'sp-primary'));
      }
      if (!collection && !managing && onVerify && enabled(scene) && spec.judge.ref !== 'pending@v1') {
        const verify = button('开始验题', () => verifyItem(item));
        verify.disabled = writing;
        detail.append(verify);
      }
      moveMenu(item);
    } else detail.append(node('p','sp-goal',scene.instruction));
    if (managing || (item && !collection)) return;
    if (collection && enabled(scene)) {
      detail.append(button('选择此采集场景', () => commit('collection',scene), 'sp-primary'),
        node('small','sp-empty','仅切换采集场景，指令仍从采集题库选择。'));
    }
    const actions = node('div','sp-actions');
    if (enabled(scene) || (collection && scene.available)) {
      actions.append(button(item || collection ? '改用自由调试' : '选择此场景', () => commit('debug',scene), item || collection ? '' : 'sp-primary'));
    } else actions.append(node('small','',scene.available ? '当前采集方式不可用' : '环境不可用'));
    if (scene.family && scene.available && onAdd) actions.append(button('新建为待验题', () => addForm(scene), 'sp-secondary'));
    detail.append(actions);
  }

  function render() {
    tabs.replaceChildren();
    const views = [['platform','按平台'],['distribution','按数据分布']];
    if (!collection) views.push(['benchmark', '评测基准']);
    for (const [id,title] of views) {
      tabs.append(pressed(button(title, () => {
        if (view === id && !localOnly) return;
        ++navigation;
        search.value = '';
        warn('');
        view = id;
        itemId = null;
        editing = managing = localOnly = false;
        render();
      }), !localOnly && view === id));
    }
    if (view === 'benchmark') return benchmarks.start(itemId);
    benchmarks?.stop();
    search.oninput = renderTree;
    if (!data) {
      tree.textContent = '正在读取目录…';
      detail.replaceChildren();
      return;
    }
    manage.textContent = localOnly ? '返回场景目录' : '查看本地题库';
    renderTree();
    renderDetail();
  }
  function label() {
    const item = itemFor(selected.itemId), scene = sceneFor(selected.sceneKey);
    trigger.textContent = item ? states[item.state] + ' · ' + item.title : scene?.name || selected.label || '选择场景';
    trigger.title = trigger.textContent;
  }
  return {
    warn,
    setData(snapshot, coverage) {
      data = snapshot;
      layouts = coverage;
      label();
      if (!modal.open) return;
      if (view === 'benchmark') return benchmarks.refreshLocal();
      if (collection && localOnly) {
        const current = itemFor(itemId);
        if (current?.state === 'disabled') { managing = true; expanded.add('disabled'); }
        if (current && current.state !== 'disabled') managing = false;
      }
      render();
    },
    setSelection(selection, allowed) {
      selected = selection;
      choices = allowed;
      label();
    },
    setDisabled(disabled) {
      trigger.disabled = disabled;
      if (disabled && modal.open) modal.close();
    }
  };
}
