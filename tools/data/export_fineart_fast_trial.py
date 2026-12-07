#!/usr/bin/env python3
"""Export one auditable FAST trial from local FineART. No training or model calls."""
import argparse
import base64
from decimal import Decimal
import hashlib
import html
import json
import math
from pathlib import Path
import re
from string import Template


CONTRACT = Path(__file__).resolve().parents[2] / 'configs/data_preparation/fineart/joint_delta_fast_trial_v0'


def contract_file(contract, relative_path, previous_name):
    path = contract / relative_path
    return path if path.is_file() else contract / previous_name


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def vector(values, count):
    if len(values) != count or any(type(x) not in (float, int) or not math.isfinite(x) for x in values):
        raise ValueError('Expected a finite numeric vector in profile channel order')
    return list(values)


def encode_actions(q0, targets, digits):
    previous, deltas = list(q0), []
    for target in targets:
        vector(target, len(q0))
        deltas.append([round(a - b, digits) + 0.0 for a, b in zip(target, previous)])
        previous = list(target)
    return deltas


def decode_actions(q0, deltas):
    previous, targets = list(q0), []
    for delta in deltas:
        previous = [a + float(b) for a, b in zip(previous, delta)]
        if not all(math.isfinite(x) for x in previous):
            raise ValueError('Non-finite reconstructed target')
        targets.append(previous[:])
    return targets


def serialize_response(progress, deltas, profile):
    digits = profile['action']['decimal_places']
    rows = [ '[' + ','.join(f'{x + 0.0:.{digits}f}' for x in row) + ']' for row in deltas ]
    return ('{"progress":' + json.dumps(progress, ensure_ascii=False) +
            ',"action":{"type":"joint_delta_chunk","deltas":[\n' + ',\n'.join(rows) + ']}}')


def parse_response(text, profile):
    """Offline protocol check. This is not a mechanical controller or safety validator."""
    digits = profile['action']['decimal_places']

    def number(token):
        if not re.fullmatch(r'-?(?:0|[1-9][0-9]*)\.[0-9]{' + str(digits) + '}', token):
            raise ValueError('Action numbers require fixed decimal encoding')
        value = Decimal(token)
        if (value.is_zero() and value.is_signed()) or not math.isfinite(float(value)):
            raise ValueError('Negative zero or non-finite number')
        return value

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate JSON key')
            result[key] = value
        return result

    def invalid(token):
        raise ValueError('Invalid numeric constant: ' + token)

    result = json.loads(text, parse_float=number, parse_int=number,
                        parse_constant=invalid, object_pairs_hook=pairs)
    if not isinstance(result, dict) or set(result) != {'progress', 'action'}:
        raise ValueError('Unexpected response fields')
    progress = result['progress']
    if progress is not None and (not isinstance(progress, str) or not progress.strip()
                               or len(progress) > profile['progress']['max_characters']):
        raise ValueError('Invalid progress label')
    action = result['action']
    if not isinstance(action, dict) or set(action) != {'type', 'deltas'} or action['type'] != profile['action']['type']:
        raise ValueError('Unexpected action fields/type')
    rows = action['deltas']
    if not isinstance(rows, list) or len(rows) != profile['action']['horizon_steps']:
        raise ValueError('Wrong action horizon')
    for row in rows:
        if not isinstance(row, list) or len(row) != profile['robot']['recorded_channel_count']:
            raise ValueError('Wrong channel count')
        if any(not isinstance(x, Decimal) for x in row):
            raise ValueError('Non-numeric action value')
    return result


def validate_rows(rows, start, stop, fps, tolerance):
    if [r['frame_index'] for r in rows] != list(range(start, stop + 1)):
        raise ValueError('Missing, duplicated or unordered source frames')
    for a, b in zip(rows, rows[1:]):
        if b['timestamp'] <= a['timestamp'] or abs(b['timestamp'] - a['timestamp'] - 1 / fps) > tolerance:
            raise ValueError('Source timestamp gap')


def validate_past(history_end, observation_time):
    if not history_end < observation_time:
        raise ValueError('History must end before the observation')


def render_review(out, record, metadata):
    def code(value):
        return '<pre>' + html.escape(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)) + '</pre>'
    photos = ''
    for name, path in zip(metadata['camera_order'], record['images']):
        data = base64.b64encode(Path(path).read_bytes()).decode()
        photos += f'<figure><img src="data:image/jpeg;base64,{data}" alt="{name}"><figcaption>{name} · t={metadata["observation_time"]:.3f}s</figcaption></figure>'
    body = ('<h1>FineART：一条 FAST 样本试制</h1><p>真实图像 + 原始子任务 + 确定性相对动作转换。'
            '这是离线试制，未训练、未实机执行；没有虚构失败或重试。</p>'
            '<p><a href="trial.jsonl">Swift JSONL</a> · <a href="metadata.json">来源与约束检查</a> · '
            '<a href="template_check.json">Swift 模板检查</a></p><div class="views">' + photos + '</div>'
            '<h2>模型看到什么</h2><p>四图按顺序附在 user 中；历史为前 6 帧示教记录，结果未知。</p>'
            + code(record['messages'][1]['content']) + '<h2>模型应输出什么</h2>' + code(record['messages'][2]['content'])
            + '<h2>固定 system prompt</h2><details><summary>展开机器人说明与输出约束</summary>'
            + code(record['messages'][0]['content']) + '</details><h2>校验与仍待确认项</h2>' + code(metadata['validation'])
            + '<p>控制器映射、单位、机械限位、夹爪耦合与真实失败/恢复监督仍需核实。'
            '动作在 JSONL 中不含手写 think；模板检查负责验证非思考 framing 与 loss mask。</p>')
    for filename, title in [('template_check.json', '实际 Swift 编码检查'), ('visual_review.json', '本次会话的视觉证据审阅')]:
        if (out / filename).is_file():
            body += '<h2>' + title + '</h2>' + code(json.loads((out / filename).read_text()))
    css = ('body{max-width:1150px;margin:auto;padding:24px;background:#f5f7fa;color:#24364c;font:16px/1.8 system-ui}'
           'h1,h2{line-height:1.5}.views{display:grid;grid-template-columns:1fr 1fr;gap:12px}figure{margin:0}'
           'img{width:100%;border-radius:10px}pre{overflow:auto;background:#17283e;color:#e5edf5;padding:20px;'
           'border-radius:12px;font:13px/1.7 monospace}a{color:#236b91}p{overflow-wrap:anywhere}'
           '@media(max-width:700px){body{padding:16px}.views{grid-template-columns:1fr}}')
    (out / 'review.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1"><title>FineART FAST 单条试制</title>'
        '<style>' + css + '</style><body>' + body + '</body></html>')


def export(pilot, sample_id, out, contract=CONTRACT):
    import pyarrow.parquet as pq
    from PIL import Image
    from build_fineart_pilot import active_subtask

    if out.exists() and any(out.iterdir()):
        raise ValueError('Use a new or empty output directory')
    profile = json.loads(contract_file(contract, 'joint_action_profile.json', 'profile.json').read_text())
    schema = json.loads(contract_file(contract, 'schemas/action_response.schema.json', 'response.schema.json').read_text())
    action = profile['action']; count = profile['robot']['recorded_channel_count']
    fps, horizon, digits = action['sample_hz'], action['horizon_steps'], action['decimal_places']
    if (profile['profile_id'] != 'fineart_joint14_fast_v0_draft' or action['representation'] != 'sequential_target_delta'
            or action['normalization'] != 'none' or profile['controller_executable_verified']):
        raise ValueError('Exporter only supports the offline v0 sequential-delta profile')
    shape = schema['properties']['action']['properties']['deltas']
    if (shape['minItems'], shape['maxItems'], shape['items']['minItems'], shape['items']['maxItems']) != (horizon, horizon, count, count):
        raise ValueError('Profile/schema shape mismatch')
    sample = json.loads((pilot / 'samples' / sample_id / 'sample.json').read_text())
    selection = json.loads((pilot / 'selection.json').read_text())
    if sample['source']['revision'] != profile['source']['revision'] or selection['revision'] != profile['source']['revision']:
        raise ValueError('Dataset revision mismatch')
    dataset = Path(selection['root']); info = json.loads((dataset / 'meta/info.json').read_text())
    for name in ['action', 'observation.state']:
        if info['features'][name]['names'] != profile['robot']['channel_names']:
            raise ValueError('Source channel order mismatch')
    if info['fps'] != fps:
        raise ValueError('Source sample rate mismatch')
    frame = sample['frame_index']; history_start = max(0, frame - profile['history']['demonstration_tail_steps'])
    source = Path(sample['source']['data_path']); stat = source.stat()
    marker = dataset / '.cache/huggingface/download' / (str(source.relative_to(dataset)) + '.metadata')
    if marker.read_text().splitlines()[0] != profile['source']['revision']:
        raise ValueError('Source completion revision mismatch')
    rows = pq.read_table(source, columns=['episode_index','frame_index','timestamp','observation.state','action','language_persistent'],
        filters=[('episode_index','=',sample['episode_index']),('frame_index','>=',history_start),('frame_index','<=',frame+horizon)]).to_pylist()
    rows.sort(key=lambda r:r['frame_index'])
    tolerance = profile['export_checks']['timestamp_tolerance_seconds']
    validate_rows(rows, history_start, frame+horizon, fps, tolerance)
    for r in rows:
        vector(r['observation.state'], count); vector(r['action'], count)
    now = rows[frame-history_start]; t = now['timestamp']; q0 = now['observation.state']
    if t != sample['timestamp'] or q0 != sample['observation_state']:
        raise ValueError('Review pool state/time no longer matches source')
    future = rows[frame-history_start:frame-history_start+horizon]
    next_states = rows[frame-history_start+1:frame-history_start+horizon+1]
    if any(a['action'] != b['observation.state'] for a,b in zip(future,next_states)):
        raise ValueError('This trial requires the audited successor-state alignment')
    past = rows[:frame-history_start]
    history = {'availability':'unavailable','recent_attempts':[],'older_summary':None,'demonstration_tail':None}
    if past:
        validate_past(past[-1]['timestamp'], t)
        history.update(availability='demonstration_tail_only', demonstration_tail={
            'source':'recorded_demonstration','evidence_id':f'past:frames{past[0]["frame_index"]}-{past[-1]["frame_index"]}',
            'start_time':past[0]['timestamp'],'end_time':past[-1]['timestamp'],'recorded_steps':len(past),
            'first_recorded_target':past[0]['action'],'last_recorded_target':past[-1]['action'],
            'path_omitted':True,'controller_result':None,'observed_outcome':None})
    image_map = {i['camera'].split('.')[-1]:i for i in sample['current_images']}
    cameras = profile['observations']['camera_order']; images = []; evidence = []
    if len(image_map) != len(sample['current_images']) or set(image_map) != set(cameras):
        raise ValueError('Missing, extra or duplicate camera')
    for name in cameras:
        item = image_map[name]; path = Path(item['path']).resolve()
        if sha(path) != item['sha256']:
            raise ValueError('Image content hash mismatch')
        if abs(item['requested_pts'] - item['video_origin_seconds'] - t) > tolerance:
            raise ValueError('Requested image time mismatch')
        decoded_time = item['decoded_pts'] - item['video_origin_seconds']
        if abs(decoded_time-t) > tolerance:
            raise ValueError('Image timestamp outside current-observation tolerance')
        with Image.open(path) as img:
            img.verify()
        images.append(str(path)); evidence.append({'id':'current:'+name,'camera':name,'timestamp':decoded_time,'sha256':item['sha256']})
    subtask = active_subtask(now['language_persistent'], t)
    progress = subtask['content'] if subtask else None
    deltas = encode_actions(q0, [r['action'] for r in future], digits)
    answer = serialize_response(progress, deltas, profile)
    parsed = parse_response(answer, profile)
    restored = decode_actions(q0, parsed['action']['deltas'])
    per_channel = [max(abs(a[c]-b['action'][c]) for a,b in zip(restored,future)) for c in range(count)]
    quantization_bound = horizon * 0.5 * 10**(-digits) + 1e-12
    if max(per_channel) > quantization_bound:
        raise ValueError('Roundtrip exceeds serialization error bound')
    dynamic = {'task':sample['task'],'observation_time':t,
        'state':{'values':q0,'source':profile['observations']['state_source'],'measured_feedback_verified':False,'commanded_target':None},
        'history':history,'last_execution_result':{'status':'unavailable','reason':'no controller feedback in this sample'}}
    # A whitelist-built message: no original row, label timeline, asset hash or future metadata is serialized here.
    user = '\n'.join(name+': <image>' for name in cameras) + '\n' + json.dumps(dynamic,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    system = Template(contract_file(contract, 'prompts/policy_system.template.txt', 'policy_system.template.txt')
                      .read_text()).substitute(
        profile_id=profile['profile_id'],channel_count=count,channel_names=', '.join(profile['robot']['channel_names']),
        camera_order=', '.join(cameras),horizon_steps=horizon,sample_hz=fps,decimal_places=digits)
    record = {'messages':[{'role':'system','content':system},{'role':'user','content':user},{'role':'assistant','content':answer}], 'images':images}
    if user.count('<image>') != len(images):
        raise ValueError('Image slot count mismatch')
    if (source.stat().st_size,source.stat().st_mtime_ns) != (stat.st_size,stat.st_mtime_ns):
        raise ValueError('Source changed during export')
    metadata = {'sample_id':sample_id,'status':'single_offline_trial_not_formal_training_release','split':'pilot_review_only',
        'profile_id':profile['profile_id'],'contract_version':profile['contract_version'],
        'contract_hashes':{p.relative_to(contract).as_posix():sha(p) for p in sorted(contract.rglob('*'))
                           if p.is_file() and p.suffix in ('.txt','.json')},
        'dataset_revision':profile['source']['revision'],'source_path':str(source),'source_file_hash_verified':False,
        'episode_index':sample['episode_index'],'observation_frame':frame,'observation_time':t,'camera_order':cameras,
        'image_evidence':evidence,'history_source_frames':[r['frame_index'] for r in past],
        'target_source_frames':[r['frame_index'] for r in future],
        'raw_targets':[r['action'] for r in future],'label_active_since':subtask['timestamp'] if subtask else None,
        'progress_source':'original active human subtask intention','actions_source':'deterministic source target differences',
        'teacher_model_called':False,'human_review':'pending',
        'validation':{'image_hashes_verified':len(images),'channel_order_verified':True,'timestamp_tolerance_seconds':tolerance,
            'source_frames_consecutive':True,'action_equals_successor_state_in_this_window':True,
            'causal_history_only':True,'no_verified_retry_labels':True,'response_parser':'passed',
            'roundtrip_max_abs_source_scale':max(per_channel),'roundtrip_per_channel':per_channel,
            'serialization_error_bound':quantization_bound,'controller_executable_verified':False,
            'template_check':'separate template_check.json; required before actual training'}}
    out.mkdir(parents=True,exist_ok=True)
    (out/'trial.jsonl').write_text(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
    (out/'assistant.json').write_text(answer+'\n')
    (out/'system.txt').write_text(system)
    (out/'user.txt').write_text(user+'\n')
    metadata['trial_jsonl_sha256'] = sha(out/'trial.jsonl')
    dump(out/'metadata.json',metadata)
    render_review(out,record,metadata)
    print(json.dumps({'out':str(out),'samples':1,'shape':[horizon,count],'roundtrip_error':max(per_channel)}))
    return record, metadata


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',type=Path,required=True);p.add_argument('--sample',required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--contract',type=Path,default=CONTRACT)
    a=p.parse_args();export(a.pilot.resolve(),a.sample,a.out.resolve(),a.contract.resolve())
