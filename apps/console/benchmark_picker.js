'use strict';

function formatScore(score, unit = 'fraction') {
  if (!Number.isFinite(score)) return '—';
  if (unit === 'fraction') return (score * 100).toFixed(2) + '%';
  if (unit === 'deg') return score.toFixed(2) + '°';
  return score.toFixed(2) + ' ' + unit;
}

function benchmarkElement(tag, cls, text) {
  const el = document.createElement(tag);
  el.className = cls;
  if (text != null) el.textContent = text;
  return el;
}

function openBenchmarkPage(request) {
  document.title = '评测基准 · wmLLM';
  document.querySelector('main').hidden = true;
  const el = benchmarkElement;
  const page = el('section','sp-dialog bm-page'), top = el('div','sp-top');
  const search = el('input','sp-search'), panes = el('div','sp-panes');
  const tree = el('div','sp-tree'), detail = el('div','sp-detail'), message = el('div','sp-foot sp-message');
  search.type = 'search';
  message.setAttribute('role','status');
  top.append(el('h1','','评测基准'),search);
  panes.append(tree,detail);
  page.append(top,panes,message);
  document.body.append(page);
  createBenchmarkPicker({request,tree,detail,search,warn:text => message.textContent = text}).start();
}

function createBenchmarkPicker({request,tree,detail,search,warn,localCatalog}) {
  const el = benchmarkElement;
  const placeholder = search.placeholder;
  const states = {ready:'就绪',unchecked:'待验证',checking:'验证中',degraded:'受限',unavailable:'不可用'};
  const jobs = new Map();
  const labels = {queued:'排队中',running:'运行中',completed:'完成',failed:'失败',cancelled:'已取消'};
  let active = false, generation = 0, searchGeneration = 0, browseGeneration = 0, debounce, current, specs;
  let metadata, manifests, environments, slot, slotReady = false;
  const groups = new Map(), pages = new Map(), checks = new Map();
  const url = (name,args) => '/benchmark/' + name + '?' + new URLSearchParams(args);

  function button(text,fn,cls='') {
    const b = el('button',cls,text);
    b.type = 'button';
    b.onclick = async () => {
      const tag = generation;
      b.disabled = true;
      try { await fn(); }
      catch (e) { if (tag === generation) warn(e.message); }
      finally {
        if (tag === generation && typeof b._sync === 'function') b._sync();
        else b.disabled = false;
      }
    };
    return b;
  }
  const settings = el('section','bm-paths');
  const toggle = button('下载设置',async () => {
    if (!settings.hidden) return collapsePaths();
    const data = await request('/benchmark/paths');
    if (active) showPaths(data);
  },'compact');
  search.parentElement.append(toggle,settings);
  toggle.hidden = true;
  collapsePaths();

  function collapsePaths() {
    ++browseGeneration;
    settings.hidden = true;
    toggle.setAttribute('aria-expanded','false');
  }
  function folderBrowser(row,input) {
    const browse = el('button','','浏览文件夹'), box = el('div','bm-browser');
    const nav = el('div','sp-actions'), location = el('div','bm-location');
    const folders = el('div','bm-folders'), notice = el('p','');
    const footer = el('div','sp-actions');
    let listing;

    function close() {
      ++browseGeneration;
      box.hidden = true;
      browse.setAttribute('aria-expanded','false');
      input.focus();
    }
    const choose = button('选择此目录',() => {
      input.value = listing.path;
      close();
    },'sp-primary');
    footer.append(notice,button('取消',close,'sp-link'),choose);
    notice.setAttribute('role','status');
    location.tabIndex = -1;
    box.hidden = true;
    box.append(nav,folders,footer);
    browse.type = 'button';
    browse.setAttribute('aria-expanded','false');
    browse.onclick = () => {
      if (!box.hidden) return close();
      browse.setAttribute('aria-expanded','true');
      box.hidden = false;
      listing = null;
      nav.replaceChildren();
      folders.replaceChildren();
      return navigate(input.value.trim() ? input.value : '',true);
    };
    row.append(input,browse);

    async function navigate(path,fromInput=false) {
      const tag = ++browseGeneration;
      choose.disabled = true;
      notice.textContent = '正在读取目录…';
      try {
        const data = await request(path ? url('paths/browse',{path}) : '/benchmark/paths/browse');
        if (tag !== browseGeneration) return;
        listing = data;
        render(data);
      } catch (e) {
        if (tag !== browseGeneration) return;
        if (fromInput && path && [400,403,404].includes(e.status)) return navigate('');
        if (listing) render(listing);
        notice.textContent = e.message;
      }
    }
    function render(data) {
      nav.replaceChildren();
      if (data.roots.length > 1) {
        const sep = data.path.startsWith('/') ? '/' : '\\';
        const root = data.roots.filter(r => r===data.path || data.path.startsWith(r.endsWith(sep)?r:r+sep))
          .sort((a,b)=>b.length-a.length)[0];
        const select = field(nav,'允许目录',data.roots,root);
        select.onchange = () => navigate(select.value);
      }
      const up = button('上一级',() => navigate(data.parent));
      up.disabled = !data.parent;
      location.textContent = '当前目录 · '+data.path;
      nav.append(location,up);
      folders.replaceChildren();
      for (const entry of data.entries) {
        folders.append(button(entry.name,() => navigate(entry.path),'sp-leaf'));
      }
      folders.scrollTop = 0;
      notice.textContent = data.truncated ? '仅显示前 200 个子目录，可在上方直接输入完整路径'
        : data.entries.length ? '' : '当前目录无子文件夹';
      choose.disabled = !data.can_select;
      location.focus();
    }
    return box;
  }
  function showPaths(data) {
    ++browseGeneration;
    settings.hidden = false;
    toggle.setAttribute('aria-expanded','true');
    const info = el('dl','');
    const sources = {config:'用户配置',workspace:'工作区',default:'系统默认',argument:'本次命令'};
    const overrides = data.overridden_by_env;
    for (const [label,value] of [
      ['下载根目录',data.download_dir], ['数据目录',data.data_dir], ['仿真环境',data.runtime],
      ['来源',sources[data.source] || data.source]
    ]) info.append(el('dt','',label),el('dd','',value));
    settings.replaceChildren(el('p','','服务所在机器目录；更改后不移动已有文件'),info);
    if (overrides.length) settings.append(el('p','bm-issue','环境变量优先于保存的配置 · '+overrides.join('、')));
    if (data.editable) {
      const row = el('div','sp-actions'), input = el('input','');
      input.value = data.download_dir;
      input.setAttribute('aria-label','下载根目录');
      const save = button('保存并重新检测',async () => {
        const updated = await request('/benchmark/paths/set',{download_dir:input.value});
        pages.clear();
        checks.clear();
        jobs.clear();
        current = null;
        if (!active) return;
        stop();
        showPaths(updated);
        await start();
      });
      const browser = folderBrowser(row,input);
      row.append(save);
      settings.append(el('p','bm-roots','允许目录 · '+data.trusted_roots.join('、')),row,browser);
    } else {
      for (const command of data.commands) {
        const line = el('code','',command);
        settings.append(line);
      }
    }
  }
  function badge(check) {
    return el('span','bm-badge bm-'+check.status,states[check.status]);
  }
  function branch(parent,title,onExpand) {
    const box = el('details','sp-group'), head = el('summary','',title), body = el('div','bm-branch');
    box.append(head,body);
    parent.append(box);
    box.ontoggle = () => {
      if (!box.open || !active || !tree.contains(box)) return;
      onExpand(body);
    };
    return box;
  }
  async function load(body,spec,protocol,ref,parent='',offset=0,query='') {
    const tag = searchGeneration;
    const params = {benchmark:spec.id,protocol:protocol.id,parent,offset,limit:25,search:query};
    try {
      const path = url('children',params);
      if (!pages.has(path)) pages.set(path,request(path));
      const page = await pages.get(path);
      if (!active || tag !== searchGeneration || !tree.contains(body)) return;
      if (!offset) body.replaceChildren();
      body.querySelector(':scope > .bm-more')?.remove();
      for (const node of page.nodes) {
        const title = node.title + (node.count ? ' · '+node.count : '');
        if (node.expandable) {
          const child = branch(body,title,sub => {
            if (!sub.childElementCount) load(sub,spec,protocol,ref,node.id);
          });
          child.firstChild.onclick = ()=>show(ref,node);
        } else {
          const b = button(title,() => show(ref,node),'sp-leaf');
          b.title = node.description;
          body.append(b);
        }
      }
      const next = page.offset+page.nodes.length;
      if (next < page.total) body.append(button('更多 · '+next+'/'+page.total,
        () => load(body,spec,protocol,ref,parent,next,query),'bm-more sp-link'));
      if (!page.total) body.append(el('small','sp-empty','暂无匹配项'));
    } catch (e) {
      if (tag === searchGeneration) body.textContent = e.message;
    }
  }
  const envIds = p => p.env_ids || [p.env_id,...(p.additional_env_ids || [])];
  function envBadge(check,id,multiple) {
    const items = check.environment_checks?.length ?
      check.environment_checks.filter(c=>!c.env_id || c.env_id===id) : check.checks;
    const ok = items.length && items.every(c => c.ok || !c.required);
    const mark = el('span','bm-asset '+(ok?'bm-ok':'bm-issue'),ok?'资产齐备':'资产待查');
    if (multiple) mark.textContent = id+' · '+mark.textContent;
    mark.dataset.envHealth = id;
    mark.title = id+' · 仅表示共享资产检查，不代表协议已就绪';
    return mark;
  }
  function protocolFor(ref) {
    const spec = specs.find(s=>s.id===ref.benchmark);
    return [spec,spec.protocols.find(p=>p.id===ref.protocol)];
  }
  function healthFor(spec,p,config) {
    if (config && p.config_availability) return p.config_availability[config];
    return spec.availability.find(c=>c.protocol===p.id);
  }
  function scopeKey(ref) {
    return [ref.benchmark,ref.protocol,ref.preset?.manifest,ref.preset?.episodes,ref.preset?.config].join('/');
  }
  function firstProtocol(nodes,path='') {
    for (const node of nodes) {
      const entry = path+'/'+node.id;
      if (node.kind==='protocol') return {...node,path:entry};
      if (node.kind==='group') {
        const ref = firstProtocol(node.children,entry);
        if (ref) return ref;
      }
    }
  }
  function indexGroups(nodes,path=[]) {
    for (const ref of nodes) {
      if (ref.kind==='group') indexGroups(ref.children,[...path,ref.title]);
      if (ref.kind!=='protocol') continue;
      const key = scopeKey(ref);
      if (!groups.has(key)) groups.set(key,new Set());
      groups.get(key).add(path.join(' / '));
    }
  }
  function select(ref, clearWarn = true) {
    ++generation;
    current = ref;
    if (clearWarn) warn('');
    detail.replaceChildren();
    detail.scrollTop = 0;
    for (const row of tree.querySelectorAll('[data-entry]'))
      row.setAttribute('aria-current',String(row.dataset.entry===ref.path));
    if (ref.kind!=='catalog') {
      localCatalog?.leave();
      for (const b of slot?.querySelectorAll('[aria-pressed=true]') || []) b.setAttribute('aria-pressed','false');
    }
  }
  function selectLocal(id, clearWarn = true) {
    if (!active || !localCatalog) return;
    select({kind:'catalog',id}, clearWarn);
    if (!slot) return;
    for (let box=slot.closest('details');box;box=box.parentElement.closest('details')) box.open = true;
    refreshLocal();
    slot.querySelector('[aria-pressed=true]')?.scrollIntoView({block:'nearest'});
  }
  function refreshLocal() {
    if (!active || !slot) return;
    const id = current?.kind==='catalog' ? current.id : null;
    slot.replaceChildren();
    localCatalog.render(slot,id,selectLocal);
    if (id) localCatalog.show(id);
  }
  function showPlanned(ref) {
    select(ref);
    detail.append(el('small','sp-kicker','规划中 · 待接入'),el('h2','',ref.title),
      el('p','bm-scope',ref.count?'预计规模 · '+ref.count.toLocaleString('en-US')+' 项':'预计规模待定'),
      el('p','bm-description',ref.description));
  }
  function directory() {
    ++searchGeneration;
    pages.clear();
    slot = null;
    tree.replaceChildren();
    const query = search.value.trim(), term = query.toLowerCase();
    function draw(parent,nodes,path='') {
      for (const item of nodes) {
        const ref = {...item,path:path+'/'+item.id};
        if (ref.kind==='group') {
          const box = branch(parent,ref.title,()=>{});
          if (!path) box.classList.add('bm-section');
          box.open = !!query || ['open-lite','own-suite'].includes(ref.id);
          if (ref.description) box.lastChild.append(el('p','sp-empty',ref.description));
          draw(box.lastChild,ref.children,ref.path);
          continue;
        }
        if (ref.kind==='catalog') {
          if (localCatalog) {
            slot = el('div','bm-local');
            parent.append(slot);
            refreshLocal();
          }
          continue;
        }
        let head;
        if (ref.kind==='planned') {
          if (query && !(ref.title+ref.description).toLowerCase().includes(term)) continue;
          head = button(ref.title+' · 待接入',()=>showPlanned(ref),'sp-leaf bm-planned');
          parent.append(head);
        } else {
          const [spec,p] = protocolFor(ref);
          const check = healthFor(spec,p,ref.preset?.config);
          const fixed = manifests.get(ref.preset?.manifest);
          if (ref.preset?.manifest && !fixed) {
            parent.append(el('p','bm-issue',ref.title+' · 清单元数据缺失'));
            continue;
          }
          const found = [ref.title,spec.name,spec.id,p.name,p.id,...envIds(p),ref.preset?.config].join(' ').toLowerCase().includes(term);
          if (spec.id==='track-b') {
            if (!found) continue;
            head = button(ref.title+' · '+p.count+' '+p.unit,()=>openTrack(ref),'sp-leaf bm-fixed');
            parent.append(head);
          } else if (fixed) {
            if (!found) continue;
            head = button(ref.title+' · '+fixed.count+' 局',()=>show(ref),'sp-leaf bm-fixed');
            if (fixed.status==='pending_verification') head.append(el('small','bm-issue','清单已固定 · 待验证'));
            parent.append(head);
          } else {
            const box = branch(parent,ref.title,body=>{
              if (!body.childElementCount) load(body,spec,p,ref,'',0,found?'':query);
            });
            head = box.firstChild;
            head.onclick = ()=>show(ref);
            if (query) box.open = true;
          }
          const paths = groups.get(scopeKey(ref));
          if (paths.size>1) head.title = [...paths].join('、');
          head.dataset.health = spec.id+'/'+p.id;
          head.dataset.config = ref.preset?.config || '';
          head.append(badge(check),...envIds(p).map(id=>envBadge(check,id,envIds(p).length>1)));
        }
        head.dataset.entry = ref.path;
        head.setAttribute('aria-current',String(current?.path===ref.path));
      }
    }
    draw(tree,metadata.collections);
  }
  function checkPanel(parent,check) {
    const details = el('details','bm-check');
    details.open = !check.capabilities.includes('run');
    details.append(el('summary','',({installed:'已安装',partial:'部分安装',missing:'未安装'})[check.installation]+' · '+states[check.status]));
    for (const c of check.checks) {
      details.append(el('div',c.ok?'bm-ok':'bm-issue',(c.ok?'✓ ':'× ')+(c.env_id?c.env_id+' · ':'')+c.name+' · '+c.detail));
    }
    if (check.guidance) details.append(el('p','',check.guidance));
    parent.replaceChildren(details);
  }
  function field(form,title,options,initial) {
    const label = el('label','',title), control = el(options?'select':'input','');
    if (options) {
      for (const option of options) control.add(new Option(option,option));
    } else {
      control.type = 'number';
      control.min = 1;
    }
    if (initial!=null) control.value = initial;
    label.append(control);
    form.append(label);
    return control;
  }
  function preview(parent,value) {
    const content = el('div','bm-content');
    for (const part of value.content) {
      if (part.type==='text') content.append(el('p','',part.text));
      else {
        const img = el('img','');
        img.src = part.image_url.url;
        img.alt = part.camera || '题目图片';
        const fig = el('figure','');
        fig.append(img);
        if (part.camera) fig.append(el('figcaption','',part.camera));
        content.append(fig);
      }
    }
    parent.replaceChildren(content);
  }
  function summary(value) {
    const score = formatScore(value.score,value.unit);
    const direction = value.higher_is_better===false ? '↓' : '↑';
    const excluded = Object.entries(value.exclusion_reasons || {}).map(([reason,n])=>reason+' × '+n);
    const model = value.model === 'mock' ? 'mock（测试数据）' : value.model;
    return [model,value.protocol,...(value.manifest?[value.manifest]:[]),...(value.config?[value.config]:[]),value.execution_mode,value.budget_profile,value.tool_profile,
      labels[value.status],value.completed+' 项',value.metric+' '+direction+' '+score,
      ...(value.coverage!=null?['覆盖率 '+formatScore(value.coverage)]:[]),
      ...(value.valid_rate!=null?['有效率 '+formatScore(value.valid_rate)]:[]),
      ...(excluded.length?['不可评分 '+excluded.join('、')]:[]),
      value.eligible_for_official_score?'正式':'非正式'].join(' · ');
  }
  async function history(spec,p,parent,mode,profiles,config,valid) {
    const filter = {benchmark:spec.id,protocol:p.id,execution_mode:mode,...profiles,...(config?{config}:{})};
    const result = await request(url('results',filter));
    if (!valid()) return;
    const rows = result.filter(r=>(r.manifest || null)===(profiles.manifest || null) &&
      (!config || r.config===config));
    parent.replaceChildren(el('h3','','运行记录 · '+rows.length));
    if (p.kind==='simulation') {
      const area = el('details','bm-check'), form = el('div','bm-form');
      area.append(el('summary','','配对比较'),form);
      function idField(label) {
        const input = el('input','');
        const box = el('label','',label);
        box.append(input);
        form.append(box);
        return input;
      }
      const baseline = idField('基线 ID'), treatment = idField('对照 ID');
      const distilled = idField('蒸馏 ID（可选）'), saved = idField('比较 ID');
      const result = el('pre','');
      function display(data) {
        saved.value = data.comparison_id;
        result.textContent = JSON.stringify(data,null,2);
      }
      area.append(button('配对比较',async()=>display(await request('/benchmark/compare',{
        baseline:baseline.value.trim(),treatment:treatment.value.trim(),distilled:distilled.value.trim() || undefined
      }))),button('读取比较',async()=>display(await request(url('comparison',{id:saved.value.trim()})))),result);
      parent.append(area);
    }
    for (const row of rows) {
      const item = el('details','bm-check');
      item.append(el('summary','',summary(row)));
      item.ontoggle = async () => {
        if (!item.open || item.childElementCount>1) return;
        try {
          const result = await request(url('result',{id:row.run_id}));
          item.append(el('small','',row.run_id),el('p','',summary(result.summary)),
            el('pre','',JSON.stringify({breakdown:result.summary.breakdown,samples:result.samples},null,2)));
        } catch (e) { item.append(el('p','',e.message)); }
      };
      parent.append(item);
    }
  }

  function publishCheck(ref,key,value,standard) {
    const [spec,p] = protocolFor(ref);
    const available = healthFor(spec,p,ref.preset?.config);
    // A dependency refresh changes only that asset. Each config owns its own run readiness.
    for (const id of envIds(p)) {
      const items = (value.environment_checks || []).filter(c=>c.env_id===id);
      if (!items.length) continue;
      const signature = JSON.stringify(items);
      for (const s of specs) {
        for (const other of s.protocols.filter(q=>envIds(q).includes(id))) {
          for (const a of [healthFor(s,other),...Object.values(other.config_availability || {})]) {
            const previous = a.environment_checks || [];
            if (signature===JSON.stringify(previous.filter(c=>c.env_id===id))) continue;
            a.environment_checks = [...previous.filter(c=>c.env_id!==id),...items];
            a.status = 'unchecked';
            a.capabilities = ['browse'];
            a.render_ready = a.render_ready==null ? null : false;
            a.checks = [...a.checks.filter(c=>c.env_id!==id),...items];
            a.guidance = '共享资产已变化，请重新验证此协议。';
          }
        }
      }
      for (const [k,entry] of checks) {
        if (entry.envs.includes(id) &&
            signature!==JSON.stringify(entry.value.environment_checks.filter(c=>c.env_id===id))) checks.delete(k);
      }
    }
    if (key) checks.set(key,{envs:envIds(p),value});
    else {
      for (const k of checks.keys()) {
        const [benchmark,protocol,,,config] = JSON.parse(k);
        if (benchmark===spec.id && protocol===p.id && config===ref.preset?.config) checks.delete(k);
      }
    }
    if (standard) Object.assign(available,value,{scope:key});
    if (!active) return;
    for (const head of tree.querySelectorAll('[data-health]')) {
      const [benchmark,protocol] = head.dataset.health.split('/');
      const [s,other] = protocolFor({benchmark,protocol});
      const linked = healthFor(s,other,head.dataset.config);
      head.querySelector('.bm-badge').replaceWith(badge(linked));
      for (const mark of head.querySelectorAll('[data-env-health]'))
        mark.replaceWith(envBadge(linked,mark.dataset.envHealth,envIds(other).length>1));
    }
  }
  async function openTrack(ref) {
    if (!ref.preset?.config) return show(ref);
    select(ref);
    const tag = generation;
    detail.append(el('p','','正在检查抓后配置…'));
    let value;
    try {
      value = await request('/benchmark/check',{
        benchmark:ref.benchmark,protocol:ref.protocol,config:ref.preset.config,level:'quick'
      });
    } catch (error) {
      if (tag===generation) detail.replaceChildren(el('p','bm-issue',error.message));
      return;
    }
    if (tag!==generation) return;
    publishCheck(ref,null,value,true);
    show(ref);
  }
  async function follow(job) {
    try {
      const next = await request(url('status',{job:job.id}));
      if (jobs.get(job.key)!==job) return;
      job.state = next;
      const busy = ['queued','running'].includes(next.status);
      if (!busy) {
        jobs.delete(job.key);
        if (next.operation==='check' && next.result)
          publishCheck(job.ref,job.key,next.result,job.standard);
      }
      current?.update?.(job.key,next);
      if (busy) setTimeout(()=>follow(job),900);
    } catch (error) {
      jobs.delete(job.key);
      current?.update?.(job.key,{status:'failed',failure:{error:error.message}});
    }
  }

  function show(ref,node,mode='native',custom=false) {
    const [spec,p] = protocolFor(ref);
    const preset = manifests.get(ref.preset?.manifest);
    const fixed = custom ? null : preset;
    const episodes = p.numbers.find(param=>param.key==='episodes');
    const locked = ref.preset?.config;
    const entry = {...ref,node,mode,custom};
    select(entry);
    const tag = generation;
    const available = healthFor(spec,p,locked);
    let check = available;
    const form = el('div','bm-form'), controls = el('div','sp-actions bm-actions');
    const output = el('div','bm-output'), health = el('div',''), progress = el('div','bm-progress');
    const vqa = p.kind==='vqa';
    const title = ref.preset?.episodes ? p.name : ref.title;
    detail.append(el('small','sp-kicker',(vqa?'图文问答':'仿真')+' / '+p.name+' / '+p.version),
      el('h2','',node?.title || (custom ? spec.name : title)),el('small','',spec.source));
    if (node?.description) detail.append(el('p','bm-description',node.description));
    const info = el('dl','sp-axes bm-info');
    function line(name,text) { info.append(el('dt','',name),el('dd','',text)); }
    for (const id of envIds(p)) {
      const env = environments.get(id);
      line('共享环境资产',[id,env.engine,env.embodiment,env.assets_note].join(' · '));
    }
    if (fixed) {
      line('固定清单',fixed.id+' · '+fixed.count+' 局 · '+fixed.summary+' · '+(fixed.config || fixed.execution_mode));
      line('推荐超时',fixed.default_timeout+' 秒');
      if (fixed.status==='pending_verification') line('验证状态','清单已固定 · 待验证');
    }
    line('关联收录组',[...groups.get(scopeKey(ref))].join('、'));
    line('训练暴露',p.training_exposure || '未核验');
    detail.append(info,health,form,controls,progress,output);
    const base = {benchmark:spec.id,protocol:p.id,execution_mode:mode};
    const inputs = {};
    if (preset && episodes) {
      const scene = field(form,'场景模式',['冻结清单','自定义局数'],custom?'自定义局数':'冻结清单');
      scene.onchange = () => show(ref,node,mode,scene.value==='自定义局数');
    }
    if (locked) {
      base.config = locked;
      field(form,'配置',[locked],locked).disabled = true;
    }
    if (p.execution_modes.length>1) {
      const execution = field(form,'执行模式',p.execution_modes,mode);
      execution.onchange = () => show(ref,node,execution.value,custom);
    }
    const plannable = c => !!preset || c.capabilities.includes('run') ||
      (spec.id!=='track-b' && p.render_required && c.installation==='installed' && !!p.evaluator);
    const canPlan = plannable(available);
    if (p.budgets.length>1) inputs.budget_profile = field(form,'步数预算',p.budgets);
    if (spec.tool_profiles[mode].length>1) inputs.tool_profile = field(form,'工具配置',spec.tool_profiles[mode]);
    if (canPlan || episodes) {
      if (fixed) {
        base.manifest = fixed.id;
        if (fixed.config) base.config = fixed.config;
      } else {
        if (node) base[node.kind] = node.id;
        else base.all = true;
        const scope = node ? node.title+(node.count ? ' · '+node.count+' '+p.unit : '') : '全部 '+p.count+' '+p.unit;
        const summary = el('p','bm-scope','范围 · '+scope);
        detail.insertBefore(summary,form);
        if (!locked && p.configs.length) inputs.config = field(form,'配置',p.configs);
        for (const param of p.numbers) {
          const input = field(form,param.label,null,ref.preset?.[param.key] ?? param.default);
          input.min = param.minimum;
          input.max = param.maximum;
          input.step = param.step;
          input.required = param.default!=null;
          inputs[param.key] = input;
        }
        // SIMPLER counts variants, whose sizes are only known to the planner.
        if (episodes?.default!=null) {
          const input = inputs.episodes, tasks = node ? 1 : p.count;
          summary.setAttribute('aria-live','polite');
          input.oninput = () => {
            const n = Number(input.value);
            summary.textContent = Number.isInteger(n) && n>=episodes.minimum && n<=episodes.maximum
              ? '预计总局数 · '+(node?'':'全部 ')+tasks+' 任务 × '+n+' 局 = '+tasks*n+' 局'
              : '每任务局数范围 · '+episodes.minimum+'–'+episodes.maximum;
          };
          if (node) input.value = episodes.minimum;
          if (p.episode_defaults && inputs.config) {
            inputs.config.onchange = () => {
              input.value = p.episode_defaults[inputs.config.value];
              input.oninput();
            };
            inputs.config.onchange();
          } else input.oninput();
        }
      }
    }
    if (canPlan) {
      if (node?.seed!=null) field(form,'固定种子',null,node.seed).disabled = true;
      if (mode==='native' && p.policies.length>1) inputs.policy = field(form,'策略',p.policies);
      inputs.model = field(form,'模型',p.models,vqa?'mock':p.models[0]);
      if (inputs.policy) {
        inputs.policy.onchange = () => inputs.model.parentNode.hidden = inputs.policy.value!=='model';
        inputs.policy.onchange();
      }
      inputs.purpose = field(form,'用途',['smoke','experiment','official']);
      inputs.timeout = field(form,'超时（秒）',null,preset?.default_timeout || 3600);
      inputs.timeout.max = 604800;
      inputs.timeout.required = true;
    }
    const level = field(form,'检查级别',['quick','runtime','smoke'],'runtime');
    function requestData() {
      const data = {...base};
      for (const [name,control] of Object.entries(inputs)) {
        if (control.parentNode.hidden || (control.type==='number' && !control.required && !control.value)) continue;
        if (!control.reportValidity()) throw new Error('请核对运行参数');
        data[name] = control.type==='number'?Number(control.value):control.value;
      }
      return data;
    }
    const budget = ()=>inputs.budget_profile?.value || p.budgets[0];
    const tools = ()=>inputs.tool_profile?.value || spec.tool_profiles[mode][0];
    const config = ()=>inputs.config?.value || base.config;
    const standard = ()=>mode==='native' && budget()===p.budgets[0] && tools()==='default';
    const jobKey = ()=>JSON.stringify([spec.id,p.id,mode,base.manifest,config(),budget(),tools(),
      node?.kind,node?.id,inputs.seed?.value,inputs.episodes?.value,inputs.model?.value]);
    function syncButtons() {
      const job = jobs.get(jobKey());
      cancel.hidden = !job?.id;
      checkButton.disabled = !!job;
      for (const b of controls.querySelectorAll('[data-capability]'))
        b.disabled = !!job || !check.capabilities.includes(b.dataset.capability);
    }
    function update(key,state) {
      if (tag!==generation || key!==jobKey()) return;
      check = checks.get(key)?.value || available;
      if (!canPlan && plannable(available)) return show(ref,node,mode,custom);
      if (check===available && (!standard() || (available.scope && available.scope!==key))
          && check.status!=='unavailable') {
        check = {...available,status:'unchecked',render_ready:p.render_required?false:null};
      }
      if (!state || state.operation==='check') checkPanel(health,check);
      syncButtons();
      const count = state?.progress;
      progress.textContent = state ? labels[state.status]+(count?' · '+count.completed+'/'+count.expected:'') : '';
      if (state?.failure) return warn(state.failure.error);
      if (state?.status!=='completed') return;
      if (state.operation==='preview') preview(output,state.result);
      if (state.operation==='run') output.replaceChildren(el('p','bm-result',summary(state.result)));
    }
    entry.update = update;
    form.onchange = () => {
      const key = jobKey();
      output.replaceChildren();
      update(key,jobs.get(key)?.state);
    };
    async function startJob(operation) {
      const key = jobKey();
      let data = requestData();
      if (operation==='check') {
        data = {benchmark:spec.id,protocol:p.id,level:level.value,execution_mode:mode,
          manifest:base.manifest,timeout:data.timeout,budget_profile:data.budget_profile,
          tool_profile:data.tool_profile,task:data.task,case:data.case,seed:data.seed,config:data.config};
      }
      if (operation==='preview') {
        delete data.episodes;
        data.purpose = 'smoke';
      }
      const job = {key,ref,standard:standard(),state:{status:'queued'}};
      jobs.set(key,job);
      syncButtons();
      try {
        const result = await request('/benchmark/'+operation,data);
        if (jobs.get(key)!==job) return;
        if (!result.job_id) {
          jobs.delete(key);
          publishCheck(ref,key,result,job.standard);
          current?.update?.(key);
          return;
        }
        job.id = result.job_id;
        job.state = result;
        current?.update?.(key,result);
        follow(job);
      } catch (error) {
        jobs.delete(key);
        current?.update?.(key,{status:'failed',failure:{error:error.message}});
      }
    }
    function actionButton(label,operation,cls) {
      const b = button(label,()=>startJob(operation),cls);
      b.dataset.capability = operation;
      b._sync = syncButtons;
      controls.append(b);
    }
    const cancel = button('取消',()=>request('/benchmark/cancel',{job:jobs.get(jobKey()).id}));
    const checkButton = button('验证环境',()=>startJob('check'));
    checkButton._sync = syncButtons;
    controls.append(checkButton);
    if (!fixed && check.capabilities.includes('preview') && node && !node.expandable)
      actionButton('预览','preview');
    if (canPlan) controls.append(button('复制 CLI',async ()=>{
      const key = jobKey();
      const {command,plan} = await request('/benchmark/plan',requestData());
      if (tag!==generation || key!==jobKey()) return;
      const text = el('textarea','bm-command');
      text.readOnly = true;
      text.value = command;
      output.replaceChildren(el('small','',plan.expected+' 项 · '+(plan.reasons.join(' · ')||'完成后校验正式资格')),text);
      try { await navigator.clipboard.writeText(command); if(tag===generation) warn('已复制 CLI'); }
      catch { text.select(); if(tag===generation) warn('请手动复制选中的命令'); }
    }));
    controls.append(button('查看结果',()=>{
      const key = jobKey();
      return history(spec,p,output,mode,{
        budget_profile:budget(),tool_profile:tools(),...(fixed?{manifest:fixed.id}:{})
      },config(),()=>tag===generation && key===jobKey());
    }));
    if (canPlan) actionButton('启动评测','run','sp-primary');
    controls.append(cancel);
    update(jobKey(),jobs.get(jobKey())?.state);
  }
  async function start(localId) {
    if (active) {
      if (localId) selectLocal(localId);
      return;
    }
    active = true;
    toggle.hidden = false;
    const tag = ++generation;
    search.placeholder = '搜索基准、任务、题型或本地题';
    search.setAttribute('aria-label',search.placeholder);
    search.oninput = () => {
      clearTimeout(debounce);
      debounce = setTimeout(()=>{ if(active && slotReady) directory(); },220);
    };
    tree.textContent = '正在读取基准…';
    detail.textContent = '请选择协议或任务';
    try {
      const [list,data] = await Promise.all([request('/benchmark'),request('/benchmark/collections')]);
      if (tag !== generation) return;
      specs = list;
      metadata = data;
      manifests = new Map(data.manifests.map(m=>[m.id,m]));
      environments = new Map(data.environments.map(e=>[e.id,e]));
      groups.clear();
      checks.clear();
      indexGroups(data.collections);
      slotReady = true;
      directory();
      if (localId) return selectLocal(localId, false);
      if (current?.kind==='planned') return showPlanned(current);
      if (current?.kind==='protocol') return show(current,current.node,current.mode,current.custom);
      const ref = firstProtocol(data.collections);
      if (ref) show(ref);
    } catch (e) {
      if (tag!==generation) return;
      warn(e.message);
      tree.textContent = '评测目录读取失败';
      if (localCatalog) {
        slot = el('div','bm-local');
        tree.append(slot);
        if (localId) selectLocal(localId);
        else refreshLocal();
      }
    }
  }
  function stop() {
    if (!active) return;
    active = slotReady = false;
    toggle.hidden = true;
    collapsePaths();
    slot = null;
    if (current?.kind==='catalog') current = null;
    if (current) delete current.update;
    ++generation;
    ++searchGeneration;
    clearTimeout(debounce);
    search.oninput = null;
    search.placeholder = placeholder;
    search.setAttribute('aria-label',placeholder);
    tree.replaceChildren();
    detail.replaceChildren();
    warn('');
  }
  return {start,stop,refreshLocal,selectLocal,isLocal:id=>active && current?.kind==='catalog' && current.id===id};
}
