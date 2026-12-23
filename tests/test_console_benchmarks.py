"""Loopback, embedded page and exact Jupyter routes."""

import json
import os
import re
import stat
import subprocess
import threading
import time
from functools import partial
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode

import pytest

from apps.console import benchmark_api, lab, server
from wmllm.eval.benchmarks.service import BenchmarkService
from wmllm.eval.benchmarks.types import RunRequest


@pytest.fixture
def console(tmp_path, monkeypatch):
    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path))
    service = BenchmarkService()
    config = {"benchmark_only": True, "models": {}, "views": {}, "scenes": {}}
    with server.create_server(
        0,
        config,
        server.Session(None),
        None,
        None,
        handoff=tmp_path / "session",
        benchmarks=service,
    ) as backend:
        thread = threading.Thread(target=backend.serve_forever, args=(0.01,))
        thread.start()

        def send(path, data=None):
            conn = HTTPConnection("127.0.0.1", backend.server_port, timeout=10)
            try:
                conn.request(
                    "GET" if data is None else "POST",
                    path,
                    None if data is None else json.dumps(data),
                    {"Content-Type": "application/json"},
                )
                response = conn.getresponse()
                return response.status, json.load(response)
            finally:
                conn.close()

        try:
            yield send, service, config
        finally:
            backend.shutdown()
            thread.join(2)


def test_validation(console):
    send, service, _ = console
    assert len(send("/benchmark")[1]) == 11
    assert send("/benchmark/collections") == (200, service.collections())
    assert send("/benchmark/collections?path=x")[0] == 400
    assert send("/benchmark/results?manifest=sampled50") == (200, [])
    assert send("/benchmark/results?manifest=..")[0] == 400
    assert send("/benchmark/children?benchmark=robotwin&limit=5&limit=6")[0] == 400
    assert send("/benchmark/info?id=inspatio")[0] == 200
    assert send("/benchmark/result?id=..%2Fsecret")[0] == 400
    for item in [
        {"path": "/etc/passwd"},
        {"executable": "python"},
        {"model": "http://attacker"},
        {"question_id": "../a"},
        {"task": "click;exit"},
        {"command": "echo"},
        {"timeout": True},
        {"model": ["mock"]},
        {"eligible_for_official_score": True},
        {"protocol": "unknown"},
    ]:
        assert send("/benchmark/run", {"benchmark": "erqa", **item})[0] in (400, 422)
    assert send("/benchmark/run", {"benchmark": "mail-bench"})[0] == 503
    assert send("/benchmark/run/extra", {})[0] == 404
    assert not service.jobs.active()


def test_async_check_and_sync_guard(console):
    send, service, config = console
    job = service.jobs.submit("preview", RunRequest("erqa"), lambda job: job.cancel.wait(5))
    try:
        assert send(
            "/_sync",
            {"workspace": str(lab.HERE), "action": "restart", "console_id": config["console_id"]},
        )[1] == {"state": "busy"}
    finally:
        assert send("/benchmark/cancel", {"job": job.id})[0] == 200
    assert job.done.wait(2)
    assert send("/benchmark/status?job=" + job.id)[1]["status"] == "cancelled"
    status, body = send("/benchmark/check", {"benchmark": "roboquiz", "level": "runtime"})
    assert status == 202
    for _ in range(100):
        result = send("/benchmark/status?job=" + body["job_id"])[1]
        if result["status"] == "completed":
            break
        time.sleep(0.01)
    assert result["result"]["status"] == "unavailable"


def test_notebook_and_embedded_js():
    assert set(benchmark_api.READ) - lab.READ == {"/benchmark/paths/browse"}
    assert "/benchmark/paths/browse" not in lab.READ
    assert benchmark_api.WRITE - lab.WRITE == {"/benchmark/paths/set"}
    assert "/benchmark/paths" in lab.READ and "/benchmark/paths/set" not in lab.WRITE
    assert not set(benchmark_api.READ) & benchmark_api.WRITE
    assert not (set(benchmark_api.READ) & lab.WRITE or benchmark_api.WRITE & lab.READ)
    page = server.load_page().decode()
    assert "/*__BENCHMARK" not in page
    assert "评测基准 · wmLLM" in page
    assert "/benchmark/collections" in lab.READ
    assert "if (!collection) views.push(['benchmark'" in page
    assert "collection ? null : createBenchmarkPicker" in page
    for script in re.findall(r"<script>(.*?)</script>", page, re.DOTALL):
        subprocess.run(["node", "--check"], input=script, text=True, check=True)


def test_openai_transport_and_real_cancel(console, monkeypatch):
    """A local inference double observes exactly what crosses the wire."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    send, service, _ = console
    if service.check("erqa").status == "unavailable":
        pytest.skip("local ERQA unavailable")
    observed = []
    received = threading.Event()
    reply = threading.Event()

    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            observed.append(
                (self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            )
            received.set()
            reply.wait(10)
            self.send_response(200)
            self.end_headers()
            try:
                self.wfile.write(b'{"choices":[{"message":{"content":"A."}}]}')
            except (BrokenPipeError, ConnectionResetError):
                pass

    def wait(key):
        for _ in range(300):
            state = send("/benchmark/status?job=" + key)[1]
            if state["status"] not in ("queued", "running"):
                return state
            time.sleep(0.05)
        pytest.fail("job timed out")

    with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as endpoint:
        monkeypatch.setenv("WM_BENCHMARK_MODELS", "local:Test")
        monkeypatch.setenv("WM_BENCHMARK_BASE_URL", f"http://127.0.0.1:{endpoint.server_port}/v1")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        thread = threading.Thread(target=endpoint.serve_forever, args=(0.01,))
        thread.start()
        data = {"benchmark": "erqa", "model": "local:Test", "question_id": "ERQA_116"}
        try:
            code, job = send("/benchmark/run", data)
            assert code == 202
            key = job["job_id"]
            assert received.wait(10)
            assert send("/benchmark/run", data)[0] == 409
            other = BenchmarkService()
            assert other.status(key)["status"] == "running"
            other.cancel(key)
            assert wait(key)["status"] == "cancelled"
            assert not other.result(key)["summary"]["eligible_for_official_score"]
            reply.set()
            status, next_job = send("/benchmark/run", data)
            assert status == 202
            assert wait(next_job["job_id"])["status"] == "completed"
            route, body = observed[-1]
            assert route == "/v1/chat/completions" and body["model"] == "Test"
            assert set(body) == {"messages", "model", "temperature", "max_tokens"}
            assert len(body["messages"]) == 1
            prompt = body["messages"][0]["content"]
            assert [p["type"] for p in prompt] == [
                "image_url",
                "text",
                "image_url",
                "image_url",
                "image_url",
                "text",
            ]
            assert "answer" not in body and all(set(p) == {"type", p["type"]} for p in prompt)
        finally:
            reply.set()
            endpoint.shutdown()
            thread.join(2)


def test_collection_transport_without_runtime(monkeypatch, tmp_path):
    from wmllm.eval.benchmarks import registry

    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path))
    monkeypatch.setattr(registry, "adapter", lambda *_: pytest.fail("unexpected adapter"))
    api = benchmark_api.BenchmarkAPI()
    context = {"server": SimpleNamespace(restarting=False), "lock": threading.Lock()}
    data, status = api.handle("/benchmark/collections", {}, **context)
    assert status == 200 and [g["id"] for g in data["collections"]] == [
        "open-lite",
        "open-full",
        "own-suite",
    ]
    assert api.handle("/benchmark/collections", {"path": ["x"]}, **context)[1] == 400
    assert api.handle("/benchmark/results", {"manifest": ["sampled50"]}, **context) == ([], 200)
    assert api.handle("/benchmark/results", {"manifest": ["sampled50", "sampled50"]}, **context)[1] == 400
    assert not list(tmp_path.iterdir())


def test_picker_interactions(monkeypatch, tmp_path):
    """Run the actual picker functions with a minimal DOM and controllable async responses."""
    from wmllm.eval.benchmarks.types import wire

    monkeypatch.setenv("WM_RUNTIME", str(tmp_path))
    service = BenchmarkService()
    script = "\n".join(
        server.PAGE.with_name(name).read_text()
        for name in ("scene_picker.js", "benchmark_picker.js")
    )
    script += "\nconst specs=" + json.dumps(wire(service.list())) + ";\n"
    script += "const metadata=" + json.dumps(service.collections()) + ";\n"
    script += r"""
const assert = require('assert').strict;
class Element {
  constructor(tag) {
    this.tag=tag; this.dataset={}; this.children=[]; this.attributes={};
    this.classList={add:name=>this.className+=' '+name};
    this.value=''; this.text='';
  }
  set textContent(t) { this.text=String(t); this.children=[]; }
  get textContent() { return this.text+this.children.map(c=>c.textContent).join(''); }
  get firstChild() { return this.children[0]; }
  get lastChild() { return this.children.at(-1); }
  append(...items) { for(const item of items){this.children.push(item);item.parentNode=item.parentElement=this;} }
  insertBefore(item,ref) { this.children.splice(this.children.indexOf(ref),0,item); item.parentNode=this; }
  replaceChildren(...items) { this.textContent=''; this.append(...items); }
  replaceWith(item) { const a=this.parentNode.children; a[a.indexOf(this)]=item; item.parentNode=this.parentNode; }
  setAttribute(k,v) { this.attributes[k]=v; }
  removeAttribute(k) { delete this.attributes[k]; }
  focus() {}
  select() {}
  scrollIntoView() {}
  reportValidity() { return true; }
  addEventListener(k,f) { this['on'+k]=f; }
  showModal() { this.open=true; }
  close() { this.open=false; this.onclose(); }
  add(option) { if(!this.value) this.value=option.value; }
  closest(tag) { return this.tag===tag ? this : this.parentNode?.closest(tag); }
  all() { return this.children.flatMap(c=>[c,...c.all()]); }
  querySelectorAll(q) {
    const data={'[data-entry]':'entry','[data-health]':'health','[data-env-health]':'envHealth','[data-capability]':'capability'};
    return this.all().filter(c=>data[q] ? c.dataset[data[q]] :
      q.startsWith('.') ? c.className.split(' ').includes(q.slice(1)) :
      q==='[aria-pressed=true]' ? c.attributes['aria-pressed']==='true' : c.tag===q);
  }
  querySelector(q) { return this.querySelectorAll(q)[0]; }
}
const document={createElement:t=>new Element(t),body:new Element('body'),querySelector:t=>new Element(t)};
const Option=class { constructor(t,value){this.value=value;} };
const tick=()=>new Promise(resolve=>setImmediate(resolve));
const find=(root,t)=>root.all().find(c=>c.tag==='button' && c.textContent.startsWith(t));
const calls=[];
let finish, lateFolder, editable=true;
const roots=['/safe','/second'];
const child='/safe/a & 目录';
async function request(path,data) {
  calls.push([path,data]);
  if(path==='/benchmark') return specs;
  if(path==='/benchmark/paths' || path==='/benchmark/paths/set')
    return {editable,download_dir:data?.download_dir||'/old',runtime:'/rt',data_dir:'/data',
      source:'config',overridden_by_env:[],trusted_roots:roots,commands:['python -m wmllm.eval']};
  if(path.startsWith('/benchmark/paths/browse')){
    const target=new URL(path,'http://localhost').searchParams.get('path') || '/safe';
    if(target==='/safe/missing') throw Object.assign(Error('missing'),{status:404});
    if(target==='/old') throw Object.assign(Error('unauthorized'),{status:403});
    if(target==='/safe/slow') return new Promise(r=>lateFolder=r);
    return {path:target,roots,parent:target===child?'/safe':null,can_select:true,
      truncated:target==='/second',entries:target==='/safe'?
        [{name:'a & 目录',path:child},{name:'<slow>',path:'/safe/slow'}]:[]};
  }
  if(path==='/benchmark/collections') return metadata;
  if(path==='/benchmark/plan') return {command:'preview',plan:{expected:500,reasons:[]}};
  if(path==='/benchmark/run') return {job_id:'b',status:'running'};
  if(path==='/benchmark/check' && data.benchmark==='track-b')
    return specs.find(s=>s.id==='track-b').protocols[3].config_availability[data.config];
  if(path==='/benchmark/check') return {job_id:'a',status:'running'};
  if(path.startsWith('/benchmark/status')) return new Promise(r=>finish=r);
  if(path.startsWith('/benchmark/results') && path.includes('benchmark=track-b')) return [
    {model:'alpha',config:'offline3',metric:'action_match_rate_3',score:0.5,coverage:0.75,exclusion_reasons:{missing_cut:10}},
    {model:'beta',config:'offline1'}
  ];
  if(path.startsWith('/benchmark/results')) return [
    {manifest:'full500',model:'ok',config:'paused'},
    {manifest:'sampled50',model:'wrong-manifest',config:'paused'},
    {manifest:'full500',model:'wrong-config',config:'blocking'},
    {model:'mock'}
  ];
  throw Error(path);
}
(async()=>{
  assert.equal(formatScore(0.0315),'3.15%');
  assert.equal(formatScore(12.345,'mm'),'12.35 mm');
  assert.equal(formatScore(1.55,'deg'),'1.55°');
  for (const bad of [null,undefined,NaN,Infinity]) assert.equal(formatScore(bad),'—');
  openBenchmarkPage(request);
  await tick();
  assert.deepEqual(calls.map(c=>c[0]),['/benchmark','/benchmark/collections']);
  assert(!document.body.querySelector('.bm-local'));
  const settings=document.body.querySelector('.bm-paths');
  assert(settings.hidden);
  await find(document.body,'下载设置').onclick();
  assert(!settings.hidden && settings.textContent.includes('服务所在机器目录'));
  const input=settings.querySelector('input'), browse=find(settings,'浏览文件夹');
  const browser=settings.querySelector('.bm-browser');
  assert(browser.hidden);
  await browse.onclick();
  assert.equal(calls.at(-1)[0],'/benchmark/paths/browse');
  assert(!browser.hidden && find(browser,'上一级').disabled);
  await find(browser,'a & 目录').onclick();
  assert(browser.textContent.includes(child) && browser.textContent.includes('当前目录无子文件夹'));
  assert(!find(browser,'上一级').disabled);
  await find(browser,'上一级').onclick();
  assert(find(browser,'上一级').disabled);
  const pending=find(browser,'<slow>').onclick();
  const select=browser.querySelector('select');
  assert.equal(select.value,'/safe');
  select.value='/second';
  await select.onchange();
  lateFolder({path:'/stale',parent:null,roots,entries:[],can_select:true});
  await pending;
  assert(browser.textContent.includes('仅显示前 200') && !browser.textContent.includes('/stale'));
  await find(browser,'取消').onclick();
  assert(browser.hidden && input.value==='/old');
  input.value='/safe/missing';
  await browse.onclick();
  assert.equal(calls.at(-1)[0],'/benchmark/paths/browse');
  await find(browser,'a & 目录').onclick();
  await find(browser,'选择此目录').onclick();
  assert(browser.hidden && input.value===child);
  assert(!calls.some(([path])=>path==='/benchmark/paths/set'));
  await browse.onclick();
  assert(browser.textContent.includes(child));
  await browse.onclick();
  assert(browser.hidden);
  await find(settings,'保存并重新检测').onclick();
  assert.deepEqual(calls.slice(-3).map(c=>c[0]),['/benchmark/paths/set','/benchmark','/benchmark/collections']);
  assert.deepEqual(calls.at(-3)[1],{download_dir:child});
  assert(settings.textContent.includes(child) && !calls.some(c=>c[0].startsWith('/catalog')));
  editable=false;
  await find(document.body,'下载设置').onclick();
  await find(document.body,'下载设置').onclick();
  assert(!find(settings,'浏览文件夹') && !settings.querySelector('input') && settings.querySelector('code'));
  const scene={key:'scene',available:true,family:'test',name:'s',robot:'r',platform:'p',object:[],
    views:['eye'],secondary_families:[],capability:[],item_ids:[]};
  const item={id:'id',title:'Local',scene:'scene',condition:'normal',state:'verifying',allowed_moves:['disabled'],
    spec:{instruction:'test',judge:{ref:'test'},observation:{views:['eye']},start:{seed:1},execution:{max_rounds:4}}};
  const catalog={revision:'1',items:[item],scenes:[scene],platforms:{p:'P'},families:[{id:'test',templates:[]}]};
  let chosen,verified;
  const mount=new Element('div');
  const options={mount,request,context:'console',defaultView:'platform',onSelect:c=>chosen=c,
    onVerify:()=>new Promise(r=>verified=r),onAdd:async()=>({item}),onMove:async()=>({item})};
  const picker=createScenePicker(options);
  picker.setData(catalog);picker.setSelection({sceneKey:scene.key});
  mount.firstChild.onclick();
  const dialog=document.body.lastChild, detail=dialog.querySelector('.sp-detail'),tree=dialog.querySelector('.sp-tree');
  assert(!tree.textContent.includes('待验题') && !tree.textContent.includes('Local'));
  find(dialog,'按数据分布').onclick();
  find(detail,'新建为待验题').onclick();
  detail.querySelector('form').onsubmit({preventDefault(){}});
  await tick();
  assert(detail.textContent.includes('协议锁定'),dialog.textContent);
  assert(tree.textContent.includes('正式评测') && tree.textContent.includes('已停用'));
  find(detail,'开始验题').onclick();
  assert.deepEqual(tree.querySelectorAll('.bm-section').map(c=>c.open),[true,false,true]);
  assert.equal(tree.all().find(c=>c.tag==='summary' && c.textContent==='其他开源扩展').parentNode.open,false);
  assert.deepEqual(tree.all().filter(c=>c.dataset.entry?.endsWith('/postgrasp-offline3'))
    .map(c=>c.dataset.entry),['/own-suite/track-b/postgrasp-offline3']);
  const duplicate=tree.all().find(c=>c.dataset.entry==='/open-full/erqa-official');
  for(const group of ['开源评测集（简化版）','开源评测集（完整版）']) assert(duplicate.title.includes(group));
  await tree.all().find(c=>c.dataset.entry==='/open-full/full500').onclick();
  verified({passed:true}); await tick();
  assert(detail.textContent.includes('共享环境资产') && !detail.textContent.includes('预览'));
  const form=detail.querySelector('.bm-form');
  picker.setData(catalog);
  assert.equal(detail.querySelector('.bm-form'),form);
  await find(detail,'验证环境').onclick();
  const check=calls.at(-2)[1];
  assert.equal(check.manifest,'full500');assert(!check.all && !check.task && !check.episodes);
  const control=label=>detail.all().find(c=>c.tag==='label' && c.text===label)?.lastChild;
  assert.equal(control('场景模式').value,'冻结清单');
  assert.equal(control('超时（秒）').value,604800);
  assert(!control('每任务局数'));
  await tree.all().find(c=>c.dataset.entry==='/open-lite/sampled56').onclick();
  assert(!control('场景模式'));
  assert(!detail.querySelector('.bm-progress').textContent);
  await tree.all().find(c=>c.dataset.entry==='/open-lite/full500').onclick();
  await find(detail,'查看结果').onclick();
  assert(calls.at(-1)[0].includes('manifest=full500'));
  assert(detail.textContent.includes('运行记录 · 1') && !detail.textContent.includes('wrong-'));
  await find(tree,'2D Pointing').onclick();
  finish({operation:'check',status:'completed',result:{...specs[0].availability[1],status:'ready'}});
  await tick();
  assert(detail.textContent.includes('待接入') && !detail.querySelector('.bm-form'));
  const refs=tree.all().filter(c=>c.dataset.health==='robotwin/nanoastra');
  assert(refs.length===2 && refs.every(c=>c.querySelector('.bm-badge').textContent==='就绪'));
  assert(tree.all().filter(c=>c.dataset.health==='robotwin/official').every(c=>c.querySelector('.bm-badge').textContent!=='就绪'));
  specs[0].availability[1].capabilities=['run'];
  await tree.all().find(c=>c.dataset.entry==='/open-lite/full500').onclick();
  const change=(label,value)=>{ const field=control(label);field.value=value;field.onchange(); };
  change('场景模式','自定义局数');
  const episodes=control('每任务局数');
  assert.equal(control('配置').value,'paused');
  assert.deepEqual([episodes.min,episodes.max,episodes.value],[1,20,10]);
  assert(detail.textContent.includes('全部 50 任务 × 10 局 = 500 局'));
  for (const config of ['blocking','streaming']) {
    change('配置',config);
    assert.equal(episodes.value,5);
    assert(detail.textContent.includes('50 任务 × 5 局 = 250 局'));
  }
  episodes.value='20';episodes.oninput();
  assert(detail.textContent.includes('50 任务 × 20 局 = 1000 局'));
  await find(detail,'查看结果').onclick();
  assert(!calls.at(-1)[0].includes('manifest=') && calls.at(-1)[0].includes('config=streaming'));
  await find(detail,'复制 CLI').onclick();
  const [route,custom]=calls.at(-1);
  assert.equal(route,'/benchmark/plan');
  assert(custom.all && custom.config==='streaming' && custom.episodes===20 && !('manifest' in custom));
  const run=find(detail,'启动评测');
  assert(!run.disabled);
  await run.onclick();
  assert.deepEqual(calls.at(-2),['/benchmark/run',custom]);
  change('场景模式','冻结清单');
  assert(!control('每任务局数') && !control('配置'));
  await find(detail,'复制 CLI').onclick();
  const frozen=calls.at(-1)[1];
  assert(frozen.manifest==='full500' && frozen.config==='paused' && frozen.timeout===604800);
  assert(!('all' in frozen) && !('episodes' in frozen));
  await tree.all().find(c=>c.dataset.entry==='/open-lite/libero-libero_spatial').onclick();
  assert(!control('场景模式') && detail.textContent.includes('10 任务 × 50 局 = 500 局'));
  control('每任务局数').value='3';
  control('每任务局数').oninput();
  assert(detail.textContent.includes('10 任务 × 3 局 = 30 局'));
  await tree.all().find(c=>c.dataset.health==='robotwin/official').onclick();
  assert(!control('场景模式') && detail.textContent.includes('50 任务 × 100 局 = 5000 局'));
  await find(tree,'B1 · 正向下一观测').onclick();
  assert(detail.textContent.includes('inspatio-mujoco') && detail.textContent.includes('robotwin-2'));
  for (const config of ['offline1','closed_loop','offline3']) {
    await tree.all().find(c=>c.dataset.entry==='/own-suite/track-b/postgrasp-'+config).onclick();
    assert.equal(calls.at(-1)[1].config,config);
    assert(detail.all().some(c=>c.tag==='select' && c.disabled && c.value===config));
    assert(detail.all().some(c=>c.tag==='select' && c.value==='standard45'));
  }
  await find(detail,'查看结果').onclick();
  assert(calls.at(-1)[0].includes('config=offline3'));
  assert(detail.textContent.includes('alpha') && !detail.textContent.includes('beta'));
  assert(detail.textContent.includes('↑ 50.00%') && detail.textContent.includes('覆盖率 75.00%'));
  assert(detail.textContent.includes('不可评分 missing_cut') && find(detail,'配对比较'));
  find(tree,'Local').onclick();
  item.state='disabled';item.allowed_moves=['verifying'];
  picker.setData(catalog);
  assert(!find(detail,'选择此评测题'));
  assert(find(detail,'待验题'));
  item.state='verifying';item.allowed_moves=['disabled'];
  picker.setData(catalog);
  find(detail,'选择此评测题').onclick();
  assert.equal(chosen.purpose,'evaluation');assert.equal(chosen.itemId,'id');
  const count=calls.length;
  const bank=createScenePicker({...options,context:'collection'});
  bank.setData(catalog);mount.lastChild.onclick();
  find(document.body.lastChild,'查看本地题库').onclick();
  assert(find(document.body.lastChild,'Local'));
  assert.equal(calls.length,count);
})().catch(e=>{console.error(e);process.exitCode=1;});
"""
    subprocess.run(["node"], input=script, text=True, check=True)


def test_platform_hints():
    assert benchmark_api._shell_quote(r"D:\a&b\wm llm", windows=True) == r"'D:\a&b\wm llm'"
    assert benchmark_api._shell_quote(r"E:\O'Brien", windows=True) == r"'E:\O''Brien'"
    assert benchmark_api._shell_quote("/a&b/c d", windows=False) == "'/a&b/c d'"
    assert benchmark_api.parse_trusted_roots(r"C:\dir; E:\a b,,D:\x ", windows=True) == [
        r"C:\dir", r"E:\a b", "D:\\x ",
    ]
    assert benchmark_api.parse_trusted_roots("/a:b;/c, /d", windows=False) == ["/a:b;/c", "/d"]


BROWSE = "/benchmark/paths/browse"


@pytest.fixture
def path_request(tmp_path, monkeypatch):
    monkeypatch.setenv("WM_CONFIG_FILE", str(tmp_path / "user.json"))
    monkeypatch.delenv("WM_CONSOLE_DOWNLOAD_ROOTS", raising=False)
    return partial(
        benchmark_api.BenchmarkAPI().handle, server=SimpleNamespace(restarting=False),
        lock=threading.Lock(),
    )


def test_browse_authorization(path_request, tmp_path, monkeypatch):
    denied = ({"error": "请选择受信任的绝对目录", "code": "DOWNLOAD_ROOT_NOT_ALLOWED"}, 403)
    assert path_request(BROWSE, {}) == denied
    assert path_request(BROWSE, {"path": [str(tmp_path)]}) == denied
    root = tmp_path / "safe"
    root.mkdir()
    (root / "link").symlink_to(tmp_path, target_is_directory=True)
    monkeypatch.setenv("WM_CONSOLE_DOWNLOAD_ROOTS", str(root))
    assert path_request(BROWSE, {"path": ["", ""]})[1] == 400
    assert path_request(BROWSE, {"extra": [""]})[1] == 400
    outsider = tmp_path / "safe-other"
    lstat = Path.lstat

    def inspect(path):
        assert path != outsider, "unauthorized path was probed"
        if path == root / "junction":
            return SimpleNamespace(st_mode=stat.S_IFDIR, st_reparse_tag=1)
        return lstat(path)

    monkeypatch.setattr(Path, "lstat", inspect)
    for path in ("relative", outsider, root / "../escape", root / "link", root / "junction/child"):
        assert path_request(BROWSE, {"path": [str(path)]}) == denied
        assert path_request("/benchmark/paths/set", {"download_dir": str(path)}) == denied
    assert not (tmp_path / "user.json").exists()


def test_browse_navigation(path_request, tmp_path, monkeypatch):
    root = tmp_path / "safe"
    child = root / "a & 目录"
    child.mkdir(parents=True)
    (root / "Beta").mkdir()
    (root / "file").touch()
    (root / "link").symlink_to(child, target_is_directory=True)
    (root / "junction").mkdir()
    monkeypatch.setattr(os.path, "isjunction", lambda p: p == root / "junction", raising=False)
    if os.name != "nt":
        (root / "bad\nname").mkdir()
        (root / "bad\udcff").mkdir()  # A non-UTF-8 filename cannot be sent as JSON.
    monkeypatch.setenv("WM_CONSOLE_DOWNLOAD_ROOTS", str(root))
    expected = {
        "path": str(root), "parent": None, "roots": [str(root)], "can_select": True,
        "entries": [{"name": p.name, "path": str(p)} for p in (child, root / "Beta")],
        "truncated": False,
    }
    assert path_request(BROWSE, {}) == (expected, 200)
    assert path_request(BROWSE, {"path": [""]}) == (expected, 200)
    assert path_request(BROWSE, {"path": [str(child)]}) == (
        {**expected, "parent": str(root), "path": str(child), "entries": []}, 200
    )
    for target in (root / "file", root / "missing"):
        error, code = path_request(BROWSE, {"path": [str(target)]})
        assert code == 404 and str(target) not in error["error"]

    def unreadable(path):
        raise PermissionError("sensitive OS details")

    monkeypatch.setattr(os, "scandir", unreadable)
    error, code = path_request(BROWSE, {"path": [str(child)]})
    assert code == 400 and "sensitive" not in error["error"]


def test_browse_roots_and_limits(path_request, tmp_path, monkeypatch):
    future = tmp_path / "future"
    root = tmp_path / "safe"
    sub = root / "nested"
    other = tmp_path / "other"
    sub.mkdir(parents=True)
    other.mkdir()
    monkeypatch.setenv("WM_CONSOLE_DOWNLOAD_ROOTS", str(future))
    response, code = path_request(BROWSE, {})
    assert code == 200 and response["can_select"] and not response["entries"]
    assert not future.exists()
    roots = list(map(str, (future, root, sub, other)))
    monkeypatch.setenv("WM_CONSOLE_DOWNLOAD_ROOTS", ",".join(roots))
    response, code = path_request(BROWSE, {})
    assert code == 200 and response["path"] == str(root) and response["roots"] == roots
    for path in (root, sub, other):
        response, code = path_request(BROWSE, {"path": [str(path)]})
        assert code == 200 and response["parent"] is None and response["path"] == str(path)
    for i in range(201):
        (sub / f"{i:03}").mkdir()
    response, code = path_request(BROWSE, {"path": [str(sub)]})
    assert code == 200 and response["truncated"]
    assert [e["name"] for e in response["entries"]] == [f"{i:03}" for i in range(200)]
    monkeypatch.setattr(benchmark_api, "SCAN_LIMIT", 3)
    response, code = path_request(BROWSE, {"path": [str(sub)]})
    assert code == 200 and response["truncated"] and len(response["entries"]) == 3


def test_path_routes(tmp_path, monkeypatch):

    from wmllm.paths import path_environment, resolve_paths

    for key in (
        *path_environment(resolve_paths(tmp_path)),
        "WM_AG_DATA",
        "WM_CONSOLE_DOWNLOAD_ROOTS",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("WM_CONFIG_FILE", str(tmp_path / "user.json"))
    api = benchmark_api.BenchmarkAPI()

    def handle(data=None):
        path = "/benchmark/paths" if data is None else "/benchmark/paths/set"
        return api.handle(
            path, data or {}, server=SimpleNamespace(restarting=False), lock=threading.Lock()
        )

    payload, code = handle()
    assert (
        code == 200
        and not payload["editable"]
        and payload["commands"][1].endswith("--group open-lite")
    )
    trusted = tmp_path / "trusted"
    trusted.mkdir()
    location = trusted / "a b"
    data = {"download_dir": str(location)}
    assert handle(data)[1] == 403
    monkeypatch.setenv("WM_CONSOLE_DOWNLOAD_ROOTS", f"relative,{trusted}")
    (trusted / "link").symlink_to(tmp_path)
    for path in (
        tmp_path / "trusted-elsewhere",
        trusted / "../escape",
        trusted / "link/file",
        "relative",
    ):
        error, code = handle({"download_dir": str(path)})
        assert (code, error["code"]) == (403, "DOWNLOAD_ROOT_NOT_ALLOWED")
    job = api.service.jobs.submit("preview", RunRequest("erqa"), lambda j: j.cancel.wait(4))
    try:
        error, code = handle(data)
        assert (code, error["code"]) == (409, "RESOURCE_BUSY")
    finally:
        job.cancel.set()
        assert job.done.wait(3)
    cache = api.service.cache
    api.service.check("erqa")
    assert cache.values and cache.environments
    payload, code = handle(data)
    assert code == 200 and payload["editable"] and payload["download_dir"] == str(location)
    assert not cache.values and not cache.environments and not location.exists()
    assert handle()[0] == payload and payload["source"] == "config"
    assert handle({"download_dir": str(trusted)})[1] == 200


def test_http_paths(console, tmp_path, monkeypatch):
    send, _, _ = console
    monkeypatch.setenv("WM_CONSOLE_DOWNLOAD_ROOTS", str(tmp_path))
    monkeypatch.setenv("WM_CONFIG_FILE", str(tmp_path / "config"))
    assert send("/benchmark/paths")[1]["editable"]
    folder = tmp_path / "a & 目录"
    folder.mkdir()
    assert send(BROWSE + "?" + urlencode({"path": folder}))[1]["path"] == str(folder)
    assert send(BROWSE + "?path=&path=")[0] == 400
    assert send(BROWSE, {})[0] == 404
    assert send("/benchmark/paths/set")[0] == 404
    assert send("/benchmark/paths", {})[0] == 404
    assert send("/benchmark/paths/set", {"download_dir": str(tmp_path.parent)})[0] == 403
    assert send("/benchmark/paths/set", {"download_dir": str(tmp_path)})[0] == 200


def test_console_revision_tolerates_missing_file(tmp_path, monkeypatch):
    from apps.console import server

    base = server.revision()
    fake = tmp_path / "apps/console/index.html"
    fake.parent.mkdir(parents=True)
    fake.write_text("ok", encoding="utf-8")
    monkeypatch.setattr(server, "PAGE", fake)
    changed = server.revision()
    assert len(changed) == 64 and changed != base

