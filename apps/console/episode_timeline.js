/* The server owns visibility, provenance and release status. Render only its projections. */
function openEpisodeTimeline(root, request, offline) {
  'use strict';
  root.replaceChildren();
  if (offline) {
    root.textContent = '离线回放中。请打开单条轨迹审核 HTML 查看已归档的证据。';
    return;
  }
  function node(tag, text, cls) {
    const item = document.createElement(tag);
    if (text != null) item.textContent = text;
    if (cls) item.className = cls;
    return item;
  }
  function button(label, action) {
    const item = node('button', label, 'compact');
    item.type = 'button';
    item.onclick = action;
    return item;
  }
  const controls = node('div', null, 'et-controls');
  function selector(title) {
    const label = node('label', title);
    const input = node('select');
    label.append(input);
    controls.append(label);
    return input;
  }
  const batch = selector('批次'), parent = selector('父 Episode');
  const more = button('更多场次', () => loadParents(parentCursor));
  const level = node('span', null, 'chip'), gate = node('span', null, 'chip');
  const note = node('p', '正在读取已完成的批次…');
  note.setAttribute('role', 'status');
  const graph = node('div', null, 'et-graph'), detail = node('div', null, 'et-detail');
  more.hidden = true;
  controls.append(more, level, gate);
  root.append(controls, note, graph, detail);
  const verification = {physical:'物理验证', observed:'观测一致', unverified:'未验证'};
  const verdict = {pass:'通过', warn:'警告', fail:'阻断', insufficient_data:'样本不足', not_applicable:'不适用'};
  const states = {raw_model_reply:'模型原始回复', candidate:'候选', pending_review:'待审核',
    approved:'已批准', rejected:'已拒绝', exported:'已导出', evidence_only:'仅作证据'};
  const lanes = {prefix:'公共前缀', A:'A 原计划', F:'F 干预', B:'B 直接续跑', R:'R 恢复', C:'C 恢复后续跑'};
  let revision = 0, parentCursor = null, turns = [];
  const active = version => version === revision && root.contains(controls) && !root.hidden;
  const read = (timeline, options={}) => request('/production?' + new URLSearchParams({timeline, ...options}));
  function error(e, version) {
    if (active(version)) note.textContent = e.message || '读取失败，请重新选择。';
  }
  function reset() {
    turns = [];
    graph.replaceChildren();
    detail.replaceChildren();
    level.hidden = gate.hidden = true;
    note.textContent = '正在读取轨迹…';
  }
  const names = {task:'任务', readings:'动作前实测', previous:'上一轮公开反馈', command:'候选指令',
    candidate_skills:'候选技能', candidate_action:'候选动作', recorded_action:'记录动作',
    raw_model_reply:'原始回复', physical_facts:'物理事实', failure_code:'失败码', stage_goal_met:'阶段目标达成',
    verification_level:'验证等级', recovery_budget:'恢复预算', budget_used:'已消耗', continuation_success:'续跑成功',
    continuations:'三路续跑', evidence:'审核证据', reviews:'审核意见', feedback:'执行回执', error:'执行错误', result:'结果',
    history_images:'历史画面', images_before:'动作前画面', images_after:'动作后画面'};
  function fields(box, partition) {
    for (const [key, value] of Object.entries(partition)) {
      if (value == null || (Array.isArray(value) && !value.length)) continue;
      box.append(node('h4', names[key] || key));
      if (['history_images','images_before','images_after'].includes(key)) {
        const gallery = node('div', null, 'et-frames');
        const selectedBatch = batch.value;
        for (const [i, frame] of value.entries()) {
          const photo = button('查看画面 ' + (i + 1), async () => {
            photo.disabled = true;
            try {
              const result = await read('frame', {batch:selectedBatch, frame});
              const img = node('img');
              img.alt = names[key] + ' ' + (i + 1);
              img.src = result.data_url;
              photo.replaceWith(img);
            } catch {
              photo.textContent = '重试加载画面';
              photo.disabled = false;
            }
          });
          gallery.append(photo);
        }
        box.append(gallery);
      } else {
        box.append(node('pre', typeof value === 'string' ? value : JSON.stringify(value,null,2)));
      }
    }
  }
  function show(turn) {
    const visible = node('section'), target = node('section'), audit = node('details');
    visible.append(node('h3','模型当轮可见'));
    fields(visible, turn.model_visible);
    if (!turn.input_id) visible.append(node('p','该分支仅记录了执行证据。'));
    target.append(node('h3','模型监督目标'));
    const t = turn.supervision_target;
    target.append(node('strong',states[t.status]), node('p','已批准 ' + (t.approved?'是':'否') +
      '　·　本次实际导出 ' + (t.exported?'是':'否')));
    fields(target,{raw_model_reply:t.raw_model_reply});
    for (const item of t.proposals || []) {
      target.append(node('h4',item.kind + ' · ' + states[item.status]),
        node('p','已批准 ' + (item.approved?'是':'否') + '　·　本次实际导出 ' + (item.exported?'是':'否')),
        node('pre',item.answer));
    }
    audit.append(node('summary','仅供审核的未来证据'));
    audit.ontoggle = () => {
      if (!audit.open || audit.children.length > 1) return;
      fields(audit, turn.audit_evidence);
    };
    note.textContent = [turn.task_type, turn.branch_id, '第 ' + turn.turn + ' 轮',
      turn.input_id ? '输入 ' + turn.input_id.slice(0,12) : '仅证据'].join('　·　');
    detail.replaceChildren(visible,target,audit);
  }
  function draw(cursor) {
    graph.replaceChildren();
    const rail = node('div',null,'et-rail');
    graph.append(rail);
    const points = new Map();
    function select(item) {
      for (const [turn, control] of points) control.setAttribute('aria-pressed',String(turn===item));
      points.get(item).scrollIntoView({block:'nearest',inline:'nearest'});
      show(item);
    }
    const groups = new Map();
    for (const item of turns) {
      if (!groups.has(item.branch_id)) groups.set(item.branch_id,[]);
      groups.get(item.branch_id).push(item);
    }
    const rank = t => ['prefix','A','F','B','R','C'].indexOf(t.lane);
    const ordered = [...groups.values()].sort(([a],[b]) =>
      (a.comparison_id||'').localeCompare(b.comparison_id||'') || rank(a)-rank(b));
    for (const group of ordered) {
      const first = group[0], row = node('div',null,'et-lane');
      const title = node('b',lanes[first.lane] || first.lane);
      title.title = first.branch_id;
      row.append(title);
      if (first.parent_branch_id) {
        const source = groups.get(first.parent_branch_id);
        if (source) row.append(button('↳ 从 ' + source[0].lane, () => select(source[source.length-1])));
      }
      for (const item of group) {
        const point = button(item.task_type + ' · ' + item.turn, () => select(item));
        points.set(item,point);
        row.append(point);
      }
      if (['F','R'].includes(first.lane)) {
        const other = first.lane==='F'?'R':'F';
        const link = turns.find(t => t.lane===other && t.comparison_id===first.comparison_id);
        if (link) row.append(button('跳到 ' + other, () => select(link)));
      }
      if (first.comparison_id) row.append(node('small', first.comparison_id));
      rail.append(row);
    }
    if (cursor) rail.append(button('加载后续轮次', () => loadEpisode(cursor)));
    if (turns.length) select(turns[0]);
  }
  async function loadEpisode(cursor) {
    const version = ++revision;
    if (!cursor) reset();
    try {
      const data = await read('episode',{batch:batch.value,parent:parent.value,...(cursor?{cursor}:{})});
      if (!active(version)) return;
      turns.push(...data.turns);
      gate.hidden = level.hidden = false;
      level.textContent = verification[data.verification_level];
      gate.dataset.status = data.blind_gate.status;
      gate.textContent = '盲猜门禁 · ' + verdict[data.blind_gate.status];
      gate.title = [...(data.blind_gate.blocking_reasons||[]), ...(data.blind_gate.warnings||[])].join(' · ');
      draw(data.next_cursor);
    } catch (e) { error(e,version); }
  }
  async function loadParents(cursor) {
    const version = ++revision;
    if (!cursor) {
      reset();
      parent.replaceChildren();
      more.hidden = true;
    }
    try {
      const data = await read('episodes',{batch:batch.value,...(cursor?{cursor}:{})});
      if (!active(version)) return;
      for (const ep of data.episodes) parent.add(new Option(ep.parent_id + (ep.task?' · '+ep.task:''),ep.parent_id));
      parentCursor = data.next_cursor;
      more.hidden = !parentCursor;
      if (!parent.length) note.textContent = '批次中没有可审核的轨迹。';
      else if (!cursor) await loadEpisode();
    } catch (e) { error(e,version); }
  }
  batch.onchange = () => loadParents();
  parent.onchange = () => loadEpisode();
  level.hidden = gate.hidden = true;
  read('batches').then(({batches}) => {
    if (!active(0)) return;
    for (const name of batches) batch.add(new Option(name,name));
    if (batch.length) loadParents();
    else note.textContent = '暂无已完成的批次。';
  }).catch(e => error(e,0));
}
