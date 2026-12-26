"""Exercise cloud dispatch without a GPU, Swift install, or training data."""
from hashlib import sha256
import json
import os
import re
import shlex
from pathlib import Path
import subprocess
import sys
import tarfile
import venv

import pytest
import yaml


SCRIPTS_ROOT = Path(__file__).resolve().parents[1] / 'scripts'
STARTUP = SCRIPTS_ROOT / 'train/run_sft.sh'
KEYS = ['NPROC_PER_NODE', 'NNODES', 'NODE_RANK', 'MASTER_ADDR', 'MASTER_PORT',
        'NCCL_DEBUG', 'NCCL_DEBUG_SUBSYS',
        'NCCL_SOCKET_IFNAME', 'GLOO_SOCKET_IFNAME', 'NCCL_IB_GID_INDEX',
        'NCCL_IB_TC', 'NCCL_IB_DISABLE', 'NCCL_IB_HCA', 'LD_LIBRARY_PATH', 'SWIFT_DIR',
        'work_dir', 'run_shell_script', 'WM_PLATFORM_LAUNCH', 'WM_SWIFT_OVERLAY']
CAPTURE_TASK = '''import json, os, sys
from pathlib import Path
keys = json.loads(os.environ['CAPTURE_KEYS'])
Path(os.environ['CAPTURE_PATH']).write_text(json.dumps({
    'argv': sys.argv[1:], 'cwd': os.getcwd(), 'prefix': sys.prefix,
    'env': {k: os.environ.get(k) for k in keys}}))
'''


@pytest.fixture
def job(tmp_path):
    root = tmp_path / 'wm project'
    (root / 'scripts/env').mkdir(parents=True)
    (root / 'scripts/train').mkdir(parents=True)
    (root / 'wmllm/trainer').mkdir(parents=True)
    (root / 'swift-src/swift').mkdir(parents=True)
    venv.EnvBuilder(with_pip=False).create(root / 'venv')
    (root / 'venv/.wm-ready').touch()
    (root / 'scripts/env/wm_env.sh').write_text((SCRIPTS_ROOT / 'env/wm_env.sh').read_text())
    capture = tmp_path / 'result.json'
    task = CAPTURE_TASK + "sys.exit(int(os.environ.get('TEST_EXIT_CODE', '0')))\n"
    (root / 'wmllm/trainer/sft.py').write_text(task)
    custom_dir = tmp_path / 'job directory'
    custom_dir.mkdir()
    (custom_dir / 'custom task.sh').write_text(f'python - "$@" <<\'PY\'\n{task}PY\n')
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('WM_', 'NCCL_', 'GLOO_'))
           and k not in KEYS + ['TRAINER', 'PYTHONHOME',
                                'MA_NUM_HOSTS', 'MA_NUM_GPUS', 'VC_TASK_INDEX',
                                'VC_WORKER_HOSTS', 'VC_MASTER_PORT']}
    env.update(WM_ROOT=str(root), WM_NETWORK_PROFILE='default',
               WM_VENV=str(root / 'venv'), SWIFT_DIR=str(root / 'swift-src'),
               CAPTURE_PATH=str(capture), CAPTURE_KEYS=json.dumps(KEYS))
    return root, custom_dir, capture, env


def launch(job, args=(), **overrides):
    _, work, _, env = job
    return subprocess.run(['bash', str(STARTUP), *args], env={**env, **overrides},
                          cwd=work.parent, text=True, capture_output=True, timeout=30)


def result(job):
    return json.loads(job[2].read_text())


def test_arguments_paths_exit_code_and_library_isolation(job):
    root, work, _, _ = job
    args = ['--label', 'two words', '', '$(touch must-not-exist)', "quote'", 'a;b']
    libraries = '/usr/local/lib/python3.10/dist-packages/torch/lib:/usr/local/cuda/compat/lib'
    libraries += f':{root}/venv/lib/custom:/opt/custom/lib'
    proc = launch(job, args, work_dir=work.name, WM_RUN_SHELL_SCRIPT='custom task.sh',
                  TEST_EXIT_CODE='17', LD_LIBRARY_PATH=libraries)
    assert proc.returncode == 17, proc.stderr
    data = result(job)
    assert data['argv'] == args
    assert data['cwd'] == str(work)
    assert data['env']['work_dir'] == work.name
    assert data['prefix'] == str(root / 'venv')
    assert 'python3.10' not in data['env']['LD_LIBRARY_PATH']
    assert '/usr/local/cuda/compat/lib' in data['env']['LD_LIBRARY_PATH']
    assert '/opt/custom/lib' in data['env']['LD_LIBRARY_PATH']
    assert not (work / 'must-not-exist').exists()


def test_default_dispatch(job):
    proc = launch(job)
    assert proc.returncode == 0, proc.stderr
    data = result(job)
    assert data['cwd'] == str(job[1].parent)
    assert data['env']['NPROC_PER_NODE'] == '1'
    assert data['env']['NNODES'] == '1'
    assert data['env']['NCCL_DEBUG'] == 'WARN'
    assert data['env']['NODE_RANK'] == '0'
    assert data['env']['MASTER_ADDR'] == '127.0.0.1'


@pytest.mark.parametrize('key_args', [
    ['--SWANLAB_API_KEY=synthetic-cli-key'],
    ['--swanlab_api_key', 'synthetic-cli-key'],
])
def test_startup_consumes_swanlab_key_before_dispatch(job, key_args):
    proc = launch(job, [*key_args, '--LOG_BACKEND=swanlab'],
                  SWANLAB_API_KEY='synthetic-env-key', CAPTURE_KEYS=json.dumps(['SWANLAB_API_KEY']))
    assert proc.returncode == 0, proc.stderr
    assert 'synthetic-cli-key' not in proc.stdout + proc.stderr
    data = result(job)
    assert data['argv'] == ['--LOG_BACKEND=swanlab']
    assert data['env']['SWANLAB_API_KEY'] == 'synthetic-cli-key'


def test_platform_parameter_cannot_select_a_training_task(job):
    proc = launch(job, run_shell_script='/missing/train.sh')
    assert proc.returncode == 0, proc.stderr
    assert 'wmllm/trainer/sft.py' in proc.stdout
    env = result(job)['env']
    assert env['run_shell_script'] == '/missing/train.sh'
    assert env['WM_PLATFORM_LAUNCH'] == '0'


@pytest.mark.parametrize('args', [[], ['--TRAINER=alternate'], ['--trainer', 'alternate']])
def test_trainer_selection_and_argument_forwarding(job, args):
    root, _, _, _ = job
    (root / 'wmllm/trainer/alternate.py').write_text(CAPTURE_TASK + 'sys.exit(17)\n')
    proc = launch(job, ['--label', 'two words', *args, '--', '--TRAINER=passed_through'],
                  TRAINER='missing' if args else 'alternate', SWIFT_DIR=str(root / 'unused-swift'))
    assert proc.returncode == 17, proc.stderr
    assert result(job)['argv'] == ['--label', 'two words', '--', '--TRAINER=passed_through']


@pytest.mark.parametrize(('args', 'error'), [
    (['--TRAINER=missing'], "Unknown trainer 'missing'"),
    (['--TRAINER=../other'], 'Invalid trainer name'),
    (['--TRAINER'], 'Missing value for --TRAINER'),
])
def test_invalid_trainer_fails_without_dispatch(job, args, error):
    proc = launch(job, args)
    assert proc.returncode != 0
    assert error in proc.stderr
    assert not job[2].exists()


def test_fp8_selects_its_environment_before_configuring_cuda(job):
    root, _, _, env = job
    env.pop('WM_VENV')
    env.pop('SWIFT_DIR')
    runtime = root / 'runtime'
    fp8 = runtime / 'envs/swift-fp8-py312'
    fp8.parent.mkdir(parents=True)
    (fp8.parent / 'swift-py311').symlink_to(root / 'venv')
    venv.EnvBuilder(with_pip=False).create(fp8)
    (fp8 / '.wm-ready').touch()
    pins = root / 'environments/swift/requirements-fp8-gdn.lock'
    pins.parent.mkdir(parents=True)
    pins.write_text('tilelang==0.1.11\n')
    bundle_name = 'swift-fp8-gdn-' + sha256(pins.read_bytes()).hexdigest()
    bundles = runtime / 'overlays'
    bundles.mkdir()
    with tarfile.open(bundles / f'{bundle_name}.tar.gz', 'w:gz') as bundle:
        bundle.add(pins, arcname='requirements.pinned')
    scratch = root / 'scratch'
    scratch.mkdir()
    gdn_overlay = scratch / f'wm-swift-gdn-{os.getuid()}' / bundle_name
    (root / 'code/ms-swift-qwen4/swift').mkdir(parents=True)
    (root / 'code/ms-swift/swift').mkdir(parents=True)
    overrides = dict(WM_AG_DATA=str(root), WM_RUNTIME=str(runtime), TMPDIR=str(scratch))

    proc = launch(job, ['--TRAIN_PRECISION=fp8'], **overrides)
    assert proc.returncode == 0, proc.stderr
    assert result(job)['prefix'] == str(fp8)
    assert result(job)['env']['SWIFT_DIR'] == str(root / 'code/ms-swift-qwen4')
    assert result(job)['env']['WM_SWIFT_OVERLAY'] == str(gdn_overlay)
    assert (gdn_overlay / 'requirements.pinned').read_bytes() == pins.read_bytes()

    proc = launch(job, ['--TRAIN_PRECISION', 'bf16'], TRAIN_PRECISION='fp8', **overrides)
    assert proc.returncode == 0, proc.stderr
    assert result(job)['env']['SWIFT_DIR'] == str(root / 'code/ms-swift')
    assert result(job)['env']['WM_SWIFT_OVERLAY'] is None

    custom = str(root / 'custom-overlay')
    proc = launch(job, ['--TRAIN_PRECISION=fp8'], WM_SWIFT_OVERLAY=custom, **overrides)
    assert proc.returncode == 0, proc.stderr
    assert result(job)['env']['WM_SWIFT_OVERLAY'] == custom


def test_cloud_defaults_preserve_explicit_overrides(job):
    proc = launch(job, WM_NETWORK_PROFILE='cloud', NCCL_SOCKET_IFNAME='=lo',
                  GLOO_SOCKET_IFNAME='lo', NCCL_IB_GID_INDEX='5', NCCL_IB_DISABLE='1')
    assert proc.returncode == 0, proc.stderr
    env = result(job)['env']
    assert env['NCCL_SOCKET_IFNAME'] == '=lo'
    assert env['GLOO_SOCKET_IFNAME'] == 'lo'
    assert env['NCCL_IB_GID_INDEX'] == '5'
    assert env['NCCL_IB_DISABLE'] == '1'
    assert env['NCCL_IB_TC'] == '128'
    assert env['NCCL_IB_HCA'] == '^=mlx5_bond_0'


def test_multinode_values_are_preserved(job):
    settings = dict(NNODES='2', NODE_RANK='1', MASTER_ADDR='10.0.0.8',
                    MASTER_PORT='29519', NPROC_PER_NODE='4')
    proc = launch(job, **settings)
    assert proc.returncode == 0, proc.stderr
    assert all(result(job)['env'][k] == v for k, v in settings.items())
    assert result(job)['env']['NCCL_DEBUG'] == 'INFO'
    assert result(job)['env']['NCCL_DEBUG_SUBSYS'] == 'INIT,NET'


def test_multinode_from_cce(job):
    proc = launch(job, MA_NUM_HOSTS='2', MA_NUM_GPUS='8', VC_TASK_INDEX='1',
                  VC_WORKER_HOSTS='worker0, worker1', VC_MASTER_PORT='29519')
    assert proc.returncode == 0, proc.stderr
    env = result(job)['env']
    assert [env[key] for key in KEYS[:5]] == ['8', '2', '1', 'worker0', '29519']


@pytest.mark.parametrize('world, micro, sp, expected', [
    (8, 1, 1, 192), (40, 1, 1, 160), (48, 1, 1, 192), (56, 1, 1, 168),
    (112, 2, 2, 112), (192, 1, 1, 192),
])
def test_swift_global_batch_ceiling(world, micro, sp, expected):
    from wmllm.trainer.sft import swift_batch_arguments

    record = {}
    args = swift_batch_arguments(
        ['--max_global_batch_size', '192', '--per_device_train_batch_size', str(micro),
         '--sequence_parallel_size', str(sp)],
        {'NNODES': str(world // 8), 'NPROC_PER_NODE': '8'}, record,
    )
    unit = world // sp * micro
    assert '--max_global_batch_size' not in args
    assert int(args[args.index('--gradient_accumulation_steps') + 1]) * unit == expected
    assert record['effective_global_batch_size'] == expected
    assert expected <= 192 < expected + unit


@pytest.mark.parametrize('args', [
    ['--global_batch_size', '192'],  # Exact batch sizes still require divisibility.
    ['--max_global_batch_size', '39'],
    ['--max_global_batch_size', '192', '--gradient_accumulation_steps', '4'],
    ['--max_global_batch_size', '192', '--global_batch_size', '160'],
])
def test_invalid_swift_batch_settings(args):
    from wmllm.trainer.sft import swift_batch_arguments

    with pytest.raises(SystemExit, match='2'):
        swift_batch_arguments(args, {'NNODES': '5', 'NPROC_PER_NODE': '8'})


@pytest.mark.parametrize('version', ['v4', 'v5'])
@pytest.mark.parametrize('model,retain', [('3_5_9b', True), ('3_8_27b', False)])
def test_spar_pure_fsdp_launch(tmp_path, version, model, retain):
    from wmllm.trainer.sft import build_launch

    name = f'{version}_qwen{model}_fsdp2_bf16_spar_only.yaml'
    path = SCRIPTS_ROOT.parent / 'configs/training/sft/spar' / name
    (tmp_path / 'config.json').write_text('{}')
    env = {'TRAIN_CONFIG': str(path), 'MODEL_DIR': str(tmp_path), 'SAVE_DIR': str(tmp_path), 'RESUME': 'false',
           'NNODES': '6', 'NPROC_PER_NODE': '8', 'EVALUATION_ENABLED': 'false'}
    _, _, args, _ = build_launch(env, ['--dataset', 'fixture', '--external_plugins=custom.py'])
    assert args[args.index('--enable_thinking') + 1].lower() == 'false'
    assert args[args.index('--add_non_thinking_prefix') + 1].lower() == str(version == 'v5').lower()
    fsdp = json.loads(args[args.index('--fsdp') + 1])['fsdp_config']
    assert 'retain_params_across_accumulation' not in fsdp
    assert fsdp['fsdp_version'] == 2 and fsdp['activation_checkpointing'] is True
    assert fsdp['reshard_after_forward'] is (not retain)
    accelerator = json.loads(args[args.index('--accelerator_config') + 1])
    assert accelerator['gradient_accumulation_kwargs']['sync_each_batch'] is True
    assert args[args.index('--gradient_accumulation_steps') + 1] == '27'
    plugins = args[args.index('--external_plugins') + 1:args.index('custom.py')]
    assert sum(p.endswith('/fsdp2_accum_retention.py') for p in plugins) == int(retain)


@pytest.mark.parametrize('enabled', [True, False])
def test_native_fsdp_config_strips_retention_option(tmp_path, enabled):
    from wmllm.trainer.sft import build_launch

    config = {'fsdp_version': 2, 'reshard_after_forward': not enabled}
    fsdp = {'fsdp_config': {**config, 'retain_params_across_accumulation': enabled}}
    path = tmp_path / 'train.json'
    path.write_text(json.dumps({'fsdp': fsdp, 'dataset': 'fixture', 'model': str(tmp_path)}))
    (tmp_path / 'config.json').write_text('{}')
    _, _, args, _ = build_launch({'TRAIN_CONFIG': str(path)}, [])
    assert json.loads(args[args.index('--fsdp') + 1]) == {'fsdp_config': config}
    assert any(p.endswith('/fsdp2_accum_retention.py') for p in args) is enabled


@pytest.mark.parametrize('backend,override,flags,reason', [
    ('megatron', {}, [], 'TRAIN_BACKEND=swift'),
    ('swift', {'fsdp_version': 1}, [], 'fsdp_version'),
    ('swift', {'reshard_after_forward': True}, [], 'reshard_after_forward'),
    ('swift', {'reshard_after_forward': 0}, [], 'reshard_after_forward'),
    ('swift', {'retain_params_across_accumulation': 'false'}, [], 'true or false'),
    ('swift', {}, ['--fsdp=fsdp2'], 'overrides'),
])
def test_invalid_fsdp_retention_fails_during_preflight(tmp_path, capsys, backend, override, flags, reason):
    from wmllm.trainer.sft import build_launch

    fsdp = {'fsdp_version': 2, 'reshard_after_forward': False, 'retain_params_across_accumulation': True}
    path = tmp_path / 'train.json'
    path.write_text(json.dumps({'fsdp': {**fsdp, **override}}))
    with pytest.raises(SystemExit) as exc:
        build_launch({'TRAIN_CONFIG': str(path), 'TRAIN_BACKEND': backend}, flags)
    assert exc.value.code == 2
    message = capsys.readouterr().err
    assert 'retain_params_across_accumulation' in message and reason in message


def test_training_preset_and_explicit_overrides(tmp_path):
    groups = tmp_path / 'groups'
    groups.mkdir()
    (groups / 'groups.json').write_text('{}')
    honey = tmp_path / 'honey'
    honey.mkdir()
    extra_jsonl = tmp_path / 'vqa_val.jsonl'
    extra_jsonl.write_text('{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ok"}]}\n')
    model = tmp_path / 'local model'
    model.mkdir()
    (model / 'config.json').write_text('{}')
    swift = tmp_path / 'swift-src'
    (swift / 'swift').mkdir(parents=True)
    runtime = tmp_path / 'venv'
    venv.EnvBuilder(with_pip=False).create(runtime)
    (runtime / '.wm-ready').touch()
    env = {'PATH': os.environ['PATH'], 'SWIFT_DIR': str(swift),
           'DATASET_PATH__fineart_fast': str(groups), 'DATASET_PATH__honey_vqa': str(honey),
           'DATASET_PATH__fineart': str(extra_jsonl), 'DATASET_PATH__hy_umi': str(extra_jsonl),
           'MODEL_DIR': str(model), 'SAVE_DIR': str(tmp_path / 'output'), 'WM_VENV': str(runtime),
           'PYTHONPATH': str(Path(yaml.__file__).resolve().parents[1])}

    def argv(*args, expected_order=None, **overrides):
        launch_env = {name: value for name, value in {**env, **overrides}.items() if value is not None}
        proc = subprocess.run(['bash', str(STARTUP), '--dry-run', *args], cwd=tmp_path,
                              env=launch_env, capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, proc.stderr
        if expected_order:
            assert f'[wm-parallel] order={expected_order}' in proc.stdout.splitlines()
        return shlex.split(proc.stdout.splitlines()[-1])

    defaults = argv()
    assert defaults[1:4] == ['-m', 'swift.cli.main', 'sft']
    assert defaults[defaults.index('--learning_rate') + 1] == '0.0001'
    bridge_plugin = str(STARTUP.parents[2] / 'wmllm/trainer/backends/swift/dataset_bridge.py')
    assert bridge_plugin in defaults
    fast_action = STARTUP.parents[2] / 'configs/training/sft/fast_action'
    production_recipe = fast_action / 'variants/qwen3_8_27b_fp8_fineart.yaml'
    for recipe_path in [*fast_action.glob('v*.yaml'), *production_recipe.parent.glob('*.yaml')]:
        configured = yaml.safe_load(recipe_path.read_text())
        run_name = re.sub(r'^v[0-9]+_', '', recipe_path.stem)
        assert configured['output_dir'] == f'${{RUNTIME_DIR}}/outputs/{run_name}'
        assert 'datasets' in configured and 'train' in configured['datasets']
    moe = yaml.safe_load(next(fast_action.glob('v8_qwen4_*_megatron_*.yaml')).read_text())
    assert not moe['packing'] and moe['micro_batch_size'] == 1
    assert moe['calculate_per_token_loss'] is False  # No token multiplier on the MoE auxiliary loss.
    production = argv(f'--TRAIN_CONFIG={production_recipe}', expected_order='tp_cp_ep_pp_dp')
    fsdp_recipe = production_recipe.with_name('qwen4_35b_a3b_fsdp2_bf16_fineart_honey_vqa_num_loss.yaml')
    fsdp_options = yaml.safe_load(fsdp_recipe.read_text())['fsdp']
    assert fsdp_options['fsdp_version'] == 2
    for nodes, expected in [(1, 24), (2, 12), (4, 6)]:
        fsdp = argv(f'--TRAIN_CONFIG={fsdp_recipe}', MA_NUM_GPUS='8', MA_NUM_HOSTS=str(nodes),
                    VC_TASK_INDEX='0', MASTER_ADDR='worker0')
        assert fsdp[fsdp.index('--gradient_accumulation_steps') + 1] == str(expected)
        assert '--global_batch_size' not in fsdp
        assert json.loads(fsdp[fsdp.index('--fsdp') + 1]) == {'fsdp_config': fsdp_options}
    v9_27b = fast_action / 'v9_qwen3_8_27b_fsdp2_bf16_action_transitions_honey_vqa_num_loss.yaml'
    v9 = yaml.safe_load(v9_27b.read_text())
    v9_9b = yaml.safe_load(v9_27b.with_name(v9_27b.name.replace('3_8_27b', '3_5_9b')).read_text())
    assert v9['model'] == '${MODELS_DIR}/Qwen/Qwen3.8-27B'
    assert v9['datasets'] == v9_9b['datasets']
    assert v9['loss'] == v9_9b['loss']
    assert v9['max_global_batch_size'] == v9_9b['global_batch_size'] == 192
    capped = argv(f'--TRAIN_CONFIG={fsdp_recipe}', '--MAX_GLOBAL_BATCH_SIZE=192', MA_NUM_GPUS='8',
                  MA_NUM_HOSTS='5', VC_TASK_INDEX='0', MASTER_ADDR='worker0')
    assert capped[capped.index('--gradient_accumulation_steps') + 1] == '4'
    assert '--global_batch_size' not in capped and '--max_global_batch_size' not in capped
    for extra, steps in [((), '4'), (('--GLOBAL_BATCH_SIZE=120',), '3'),
                         (('--GRADIENT_ACCUMULATION_STEPS=2',), '2')]:
        resolved = argv(f'--TRAIN_CONFIG={v9_27b}', *extra, MA_NUM_GPUS='8', MA_NUM_HOSTS='5',
                        VC_TASK_INDEX='0', MASTER_ADDR='worker0')
        assert '--max_global_batch_size' not in resolved
        assert resolved[resolved.index('--gradient_accumulation_steps') + 1] == steps
    cloud = argv(f'--TRAIN_CONFIG={v9_27b}', MA_NUM_GPUS='8', MA_NUM_HOSTS='6',
                 VC_TASK_INDEX='5', MASTER_ADDR='worker0')
    assert cloud[cloud.index('--gradient_accumulation_steps') + 1] == '4'
    assert cloud[cloud.index('--loss_type') + 1] == 'fineart_num_loss'
    assert cloud[cloud.index('--max_steps') + 1] == '3000'
    assert cloud[cloud.index('--bf16') + 1] == 'true'
    assert json.loads(cloud[cloud.index('--fsdp') + 1]) == {'fsdp_config': v9['fsdp']}
    overridden_batch = argv('--global_batch_size=96', '--per_device_train_batch_size', '2', MA_NUM_GPUS='8')
    assert overridden_batch[overridden_batch.index('--gradient_accumulation_steps') + 1] == '6'
    explicit_default = tmp_path / 'default_loss.yaml'
    baseline = yaml.safe_load(production_recipe.read_text())
    explicit_default.write_text(yaml.safe_dump({**baseline, 'loss': 'default'}, sort_keys=False))
    assert argv(f'--TRAIN_CONFIG={explicit_default}') == production
    parallel_plugin = str(STARTUP.parents[2] / 'wmllm/trainer/backends/swift/megatron_parallel.py')
    assert parallel_plugin in production
    report_index = production.index('--report_to')
    assert production[report_index + 1] == 'swanlab'
    assert production[report_index + 2].startswith('--')
    blended_recipe = production_recipe.with_name('qwen3_8_27b_fp8_fineart_honey_vqa.yaml')
    blended = argv(f'--TRAIN_CONFIG={blended_recipe}', expected_order='tp_cp_ep_pp_dp')
    for recipe_args in (production, blended):
        assert recipe_args[recipe_args.index('--tensor_model_parallel_size') + 1] == '1'
        assert recipe_args[recipe_args.index('--pipeline_model_parallel_size') + 1] == '8'
        assert recipe_args[recipe_args.index('--sequence_parallel') + 1] == 'false'
    assert blended[blended.index('--dataset') + 1:blended.index('--val_dataset')] == [
        'fineart_fast_train', 'honey_vqa'
    ]
    assert blended[blended.index('--val_dataset') + 1] == 'fineart_fast_val'
    assert blended[blended.index('--interleave_prob') + 1:blended.index('--interleave_prob') + 3] == ['0.8', '0.2']
    assert blended[blended.index('--stopping_strategy') + 1] == 'first_exhausted'
    customized = argv(f'--TRAIN_CONFIG={blended_recipe}', '--INTERLEAVE_PROB=0.9,0.1')
    weights_index = customized.index('--interleave_prob')
    assert customized[weights_index + 1:weights_index + 3] == ['0.9', '0.1']
    assert customized.count('--interleave_prob') == 1
    old_layout = argv(f'--TRAIN_CONFIG={production_recipe}', '--MODEL_PARALLEL_ORDER=tp_cp_ep_dp_pp',
                      '--external_plugins=custom.py', '${CODE_DIR}/extra.py', MODEL_PARALLEL_ORDER='tp_cp_ep_pp_dp',
                      expected_order='tp_cp_ep_dp_pp')
    assert old_layout.count('--external_plugins') == 1
    assert parallel_plugin in old_layout and 'custom.py' in old_layout
    assert str(STARTUP.parents[2] / 'extra.py') in old_layout
    numeric_loss = argv('--NUM_LOSS_WEIGHT=0.3')
    assert numeric_loss[numeric_loss.index('--loss_type') + 1] == 'fineart_num_loss'
    assert str(STARTUP.parents[2] / 'wmllm/loss/num_loss_sft.py') in numeric_loss
    megatron_num_loss = str(STARTUP.parents[2] / 'wmllm/loss/num_loss_megatron.py')
    assert megatron_num_loss not in production and megatron_num_loss not in blended
    for name in ('qwen3_8_27b_fp8_fineart_num_loss.yaml',
                 'qwen3_8_27b_fp8_fineart_honey_vqa_num_loss.yaml'):
        recipe_path = production_recipe.with_name(name)
        num_args = argv(f'--TRAIN_CONFIG={recipe_path}', expected_order='tp_cp_ep_pp_dp')
        assert megatron_num_loss in num_args
        assert num_args[num_args.index('--calculate_per_token_loss') + 1] == 'true'
        assert megatron_num_loss in argv(f'--TRAIN_CONFIG={recipe_path}', '--NUM_LOSS_WEIGHT=0')
    overrides = argv('--SAVE_INTERVAL=25', '--OPTIMIZER', 'adamw_torch',
                     EVAL_INTERVAL='50', LEARNING_RATE='0.00002')
    for flag, value in (('--save_steps', '25'), ('--eval_steps', '50'),
                        ('--optim', 'adamw_torch'), ('--learning_rate', '0.00002')):
        assert overrides[overrides.index(flag) + 1] == value
    fp8 = argv('--FP8_RECIPE=tensorwise', '--OPTIMIZER=adam', '--EVAL_INTERVAL', '40',
               TRAIN_PRECISION='fp8', SAVE_INTERVAL='20')
    assert fp8[1:4] == ['-m', 'swift.cli._megatron.main', 'sft']
    assert fp8[fp8.index('--optimizer') + 1] == 'adam'
    assert fp8[fp8.index('--fp8_format') + 1] == 'hybrid'
    assert fp8[fp8.index('--save_steps') + 1] == '20'
    assert fp8[fp8.index('--eval_steps') + 1] == '40'
    assert fp8[fp8.index('--num_train_epochs') + 1] == '1'
    mix = argv(f'--TRAIN_CONFIG={blended_recipe}', '--DATASET_SAMPLES.train=8', '--DATASET_SAMPLES.val=2',
               '--LOG_BACKEND=tensorboard,swanlab', '--SWANLAB_PROJECT=wmLLM',
               '--INTERLEAVE_PROB=0.8,0.2', '--STOPPING_STRATEGY=all_exhausted',
               SWANLAB_EXP_NAME='mix_trial', SWANLAB_API_KEY='test-key-never-in-argv')
    assert mix[mix.index('--dataset') + 1:mix.index('--val_dataset')] == ['fineart_fast_train', 'honey_vqa']
    assert mix[mix.index('--val_dataset') + 1] == 'fineart_fast_val'
    assert bridge_plugin in mix
    assert mix[mix.index('--report_to') + 1:mix.index('--interleave_prob')] == ['tensorboard', 'swanlab']
    assert mix[mix.index('--interleave_prob') + 1] == '0.8'
    assert mix[mix.index('--stopping_strategy') + 1] == 'all_exhausted'
    assert mix[mix.index('--swanlab_project') + 1] == 'wmLLM'
    assert mix[mix.index('--swanlab_exp_name') + 1] == 'mix_trial'
    assert 'test-key-never-in-argv' not in mix
    explicit_key = argv('--SWANLAB_API_KEY=test-secret', '--LOG_BACKEND=swanlab')
    assert '--SWANLAB_API_KEY=test-secret' not in explicit_key and 'test-secret' not in explicit_key
    assert explicit_key[explicit_key.index('--report_to') + 1] == 'swanlab'
    from wmllm.trainer.sft import build_launch

    child_env = dict(env, WM_ROOT=str(STARTUP.parents[2]),
                     TRAIN_PRECISION='fp8', SWANLAB_PROJECT='wmLLM', SWANLAB_EXP_NAME='mix trial',
                     SWANLAB_API_KEY='test-key')
    (model / 'config.json').write_text('{"model_type": "qwen3_5"}')
    _, _, _, record = build_launch(child_env, [])
    assert not {'SWANLAB_PROJECT', 'SWANLAB_EXP_NAME'}.intersection(child_env)
    assert child_env['SWANLAB_API_KEY'] == 'test-key'
    assert record['datasets']['train'][0]['name'] == 'fineart_fast'
    assert record['environment']['TORCHDYNAMO_DISABLE'] == '1'
    assert 'test-key' not in json.dumps(record)
    limited = argv('--TRAIN_PRECISION=fp8', '--MAX_STEPS=1')
    assert limited[limited.index('--train_iters') + 1] == '1'
    assert '--num_train_epochs' not in limited
    assert '--num_train_epochs' not in argv('--TRAIN_PRECISION=fp8', '--train_iters=1')

    output = tmp_path / 'local output'
    runtime = tmp_path / 'runtime'
    cloud = argv('--wm_share=/mnt/data', run_shell_script=str(STARTUP), SAVE_DIR='',
                 OUTPUT_DIR=str(output), WM_RUNTIME=str(runtime))
    assert cloud[cloud.index('--ignore_args_error') + 1] == 'true'
    assert Path(cloud[cloud.index('--output_dir') + 1]).parent == runtime / 'outputs'
    local = argv(run_shell_script='/missing/train.sh', SAVE_DIR='', OUTPUT_DIR=str(output))
    assert '--ignore_args_error' not in local
    assert Path(local[local.index('--output_dir') + 1]) == output

    # A single YAML supplies model, output, backend, and multiple structured datasets (including chat_files).
    recipe = tmp_path / 'custom.yaml'
    recipe.write_text(yaml.safe_dump({
        'ENV': {'TRAIN_BACKEND': 'megatron', 'TRAIN_PRECISION': 'fp8'},
        'model': str(model), 'output_dir': str(output),
        'datasets': {
            'train': [
                {'name': 'fineart_fast', 'path': str(groups), 'weight': 0.7, 'options': {'position_unit': 'cm'}},
                {'name': 'honey_vqa', 'path': str(honey), 'weight': 0.2},
                {'name': 'chat_files', 'path': str(extra_jsonl), 'weight': 0.1},
            ],
            'val': [
                {'name': 'fineart_fast', 'path': str(groups), 'samples': 16},
            ],
        },
        'num_train_epochs': 5, 'lr': 0.0001, 'logging_steps': 5,
    }))
    selected = argv('--TRAIN_CONFIG=custom.yaml', MODEL_DIR=None, SAVE_DIR=None,
                    DATASET_PATH__fineart_fast=None, DATASET_PATH__honey_vqa=None)
    assert selected[1:4] == ['-m', 'swift.cli._megatron.main', 'sft']
    assert selected[selected.index('--dataset') + 1:selected.index('--val_dataset')] == [
        'fineart_fast_train', 'honey_vqa', 'chat_files'
    ]
    assert selected[selected.index('--output_dir') + 1] == str(output)
    assert selected[selected.index('--num_train_epochs') + 1] == '5'
    selected = argv('--TRAIN_CONFIG', 'custom.yaml', '--LEARNING_RATE=0.00003', '--logging_steps=3',
                    '--MAX_STEPS=1', f'--DATASET_PATH.chat_files={extra_jsonl}', LEARNING_RATE='0.00002')
    assert selected.count('--lr') == 1 and selected[selected.index('--lr') + 1] == '0.00003'
    assert '--logging_steps=3' in selected and '--logging_steps' not in selected
    assert '--num_train_epochs' not in selected
    selected = argv('--TRAIN_CONFIG=custom.yaml', '--', f'--output_dir={output}', '--dataset', 'native_ds')
    assert selected[selected.index('--output_dir') + 1] == str(output)
    assert selected[selected.index('--dataset') + 1] == 'native_ds'
    fp8_lora = argv('--TRAIN_CONFIG=custom.yaml', '--tuner_type=lora')
    assert fp8_lora[fp8_lora.index('--lora_rank') + 1] == '16'
    explicit_rank = argv('--TRAIN_CONFIG=custom.yaml', '--TUNER_TYPE=lora', '--LORA_RANK=32')
    assert explicit_rank[explicit_rank.index('--lora_rank') + 1] == '32'
    fp8_full = argv('--TRAIN_CONFIG=custom.yaml', '--TUNER_TYPE=full')
    assert '--lora_rank' not in fp8_full

    # Missing dataset path fails fast before dispatching Swift.
    bad_recipe = tmp_path / 'bad.yaml'
    bad_recipe.write_text(yaml.safe_dump({
        'model': str(model),
        'datasets': {'train': [{'name': 'honey_vqa', 'path': str(tmp_path / 'does_not_exist')}]},
    }))
    bad_proc = subprocess.run(
        ['bash', str(STARTUP), '--dry-run', f'--TRAIN_CONFIG={bad_recipe}'],
        cwd=tmp_path,
        env={k: v for k, v in env.items() if not k.startswith('DATASET_PATH')},
        capture_output=True, text=True, timeout=30,
    )
    assert bad_proc.returncode != 0
    assert "Dataset 'honey_vqa' path does not exist" in bad_proc.stderr


def test_console_keeps_stdout_and_traceback_from_failed_rank(tmp_path, monkeypatch, capsys):
    from wmllm.trainer import sft as fineart

    command = [sys.executable, '-u', '-c', (
        'import os, sys\n'
        'print("rank 1 initialized")\n'
        'print("rank 1 stderr", file=sys.stderr)\n'
        'raise RuntimeError("rank 1 failed " + os.environ["SWANLAB_API_KEY"])\n'
    )]
    monkeypatch.setattr(fineart, 'build_launch', lambda *args: (
        tmp_path, 'swift', command, {'recipe': 'test.yaml'}
    ))
    env = {**os.environ, 'NODE_RANK': '1', 'NNODES': '2', 'SWANLAB_API_KEY': 'test-key-not-for-logs'}
    assert fineart.train_with_console(env, [], (), tmp_path) == 1
    path, = (tmp_path / 'logs' / 'console').glob('node-01-*.log')
    log = path.read_text()
    for line in ('rank 1 initialized', 'rank 1 stderr', 'Traceback (most recent call last)',
                 'RuntimeError: rank 1 failed [REDACTED]', 'Training exit status: 1'):
        assert line in log
    assert env['SWANLAB_API_KEY'] not in log
    assert log == capsys.readouterr().out


def test_node_monitor_records_allocation_without_swanlab(tmp_path, monkeypatch):
    from threading import Event
    from wmllm.trainer import node_monitor

    sampled = Event()
    counter = tmp_path / "port_xmit_data"
    counter.write_text("123\n")
    monkeypatch.setattr(node_monitor, "_counters", lambda: [counter])

    def query():
        sampled.set()
        return [["0", "GPU-test"]]

    monkeypatch.setattr(node_monitor, "_gpus", query)
    path = tmp_path / "node-01.log"
    env = dict(NNODES="2", NODE_RANK="1", MASTER_ADDR="job", SWANLAB_API_KEY="private")
    with node_monitor.monitor_node(path, env):
        assert sampled.wait(3)
    text = path.with_suffix(".jsonl").read_text()
    header, sample = map(json.loads, text.splitlines())
    assert header["node"] == 1 and header["host"] and header["master"] == "job"
    assert sample["gpu"][0][header["gpu_fields"].index("uuid")] == "GPU-test"
    assert sample[str(counter)] == "123" and sample["utc"].endswith("+00:00")
    assert "private" not in text


def test_node_monitor_tolerates_missing_devices(tmp_path, monkeypatch):
    from wmllm.trainer import node_monitor

    def unavailable():
        raise subprocess.TimeoutExpired("nvidia-smi", 5)

    monkeypatch.setattr(node_monitor, "_gpus", unavailable)
    assert node_monitor._sample([tmp_path / "missing"])["gpu_error"] == "TimeoutExpired"
    with node_monitor.monitor_node(tmp_path / "single.log", {"NNODES": "1"}):
        pass
    assert not (tmp_path / "single.jsonl").exists()


@pytest.mark.parametrize('settings', [
    {'NNODES': '2'}, {'NNODES': '2', 'NODE_RANK': '1'},
    {'NNODES': '2', 'NODE_RANK': '2', 'MASTER_ADDR': '10.0.0.8'},
    {'NPROC_PER_NODE': '0'}, {'MASTER_PORT': '70000'},
    {'WM_NETWORK_PROFILE': 'invalid'}, {'WM_SOCKET_IFNAME': '__wm_missing_interface__'},
    {'WM_RUN_SHELL_SCRIPT': '/missing/train.sh'}, {'WM_RUN_SHELL_SCRIPT': str(STARTUP)},
])
def test_invalid_configuration_does_not_dispatch(job, settings):
    proc = launch(job, **settings)
    assert proc.returncode != 0
    assert '[wm-startup] ERROR:' in proc.stderr
    assert not job[2].exists()


def test_incomplete_environment_does_not_dispatch(job):
    (job[0] / 'venv/.wm-ready').unlink()
    proc = launch(job)
    assert proc.returncode != 0
    assert 'Environment is not ready' in proc.stderr
    assert not job[2].exists()


def test_help_does_not_require_mounted_environment(job):
    proc = launch(job, ['--startup-help'], WM_ROOT='/not/mounted')
    assert proc.returncode == 0
    assert 'NPROC_PER_NODE' in proc.stdout
    assert not job[2].exists()


def test_check_mode_does_not_dispatch_training(job):
    (job[0] / 'scripts/env/check_swift_env.py').write_text(
        'import sys\nassert sys.argv[1:] == ["--gpu"]\nprint("GPU_CHECK_INVOKED")\n')
    proc = launch(job, ['--startup-check'])
    assert proc.returncode == 0, proc.stderr
    assert 'GPU_CHECK_INVOKED' in proc.stdout
    assert not job[2].exists()


@pytest.mark.parametrize('custom', [False, True])
def test_platform_entry_selects_trainer_without_recursion(job, custom):
    root, work, _, env = job
    # Exercise the same relevant assignments and unquoted dispatch as the old entry.
    legacy = work.parent / 'legacy_startup.sh'
    legacy.write_text('''#!/usr/bin/env bash
cd ${work_dir}
export NCCL_SOCKET_IFNAME=bond0
export GLOO_SOCKET_IFNAME=bond0
export NCCL_IB_GID_INDEX=3
export NCCL_NET_GDR_LEVEL=AUTO
export LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}
bash ${run_shell_script} "$@"
''')
    launcher = work.parent / 'scripts/train/run_sft.sh'
    launcher.parent.mkdir(parents=True)
    launcher.write_text(STARTUP.read_text())
    env = {**env, 'work_dir': str(work.parent), 'run_shell_script': 'scripts/train/run_sft.sh'}
    if custom:
        env['WM_RUN_SHELL_SCRIPT'] = str(work / 'custom task.sh')
        env['TEST_EXIT_CODE'] = '17'
    proc = subprocess.run(['bash', str(legacy), '--TRAINER=trainer_sft', '--label', 'two words'], env=env,
                          text=True, capture_output=True, timeout=30)
    assert proc.returncode == (17 if custom else 0), proc.stderr
    data = result(job)
    assert data['argv'] == ['--label', 'two words']
    assert data['env']['run_shell_script'] == 'scripts/train/run_sft.sh'
    assert data['env']['work_dir'] == str(work.parent)
    assert data['env']['WM_PLATFORM_LAUNCH'] == '1'
    assert data['env']['NCCL_IB_GID_INDEX'] is None  # default profile cleared old preset
    assert 'python3.10' not in data['env']['LD_LIBRARY_PATH']


def test_relocated_environment_is_cleaned_up_after_training(job):
    root, _, _, _ = job
    runtime = root / 'runtime'
    python_name = f'python{sys.version_info.major}.{sys.version_info.minor}'
    python_root = runtime / 'python/standalone/bin'
    python_root.mkdir(parents=True)
    (python_root / python_name).symlink_to(Path(sys.executable).resolve())
    venv_python = root / 'venv/bin/python'
    venv_python.unlink()
    venv_python.symlink_to(f'/unmounted/runtime/python/standalone/bin/{python_name}')

    proc = launch(job, WM_RUNTIME=str(runtime), TEST_EXIT_CODE='17')
    assert proc.returncode == 17, proc.stderr
    assert 'Using relocated Swift environment' in proc.stdout
    prefix = Path(result(job)['prefix'])
    assert prefix != root / 'venv'
    assert not prefix.exists()


@pytest.mark.parametrize(('cloud', 'save_dir_source'), [
    (True, None), (True, 'cli'), (True, 'env'), (False, None),
])
def test_fineart_ignores_unneeded_cloud_parameters(tmp_path, cloud, save_dir_source):
    script = SCRIPTS_ROOT / 'data/build_fineart_fast_batch.sh'
    groups = tmp_path / 'groups'
    groups.mkdir()
    (groups / 'groups.json').write_text('{}')
    (groups / 'group-6.txt').write_text('data/chunk-000/file-003.parquet\n')
    assets = tmp_path / 'geometry assets'
    assets.mkdir()
    (assets / 'joint_mapping.json').write_text('{}')
    model = tmp_path / 'template processor'
    model.mkdir()
    (model / 'config.json').write_text('{}')
    python = tmp_path / 'python stub'
    python.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n')
    python.chmod(0o755)
    output = tmp_path / 'group 6 output'
    platform_arg_output = tmp_path / 'platform arg output'
    platform_env_output = tmp_path / 'platform env output'
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(('WM_', 'FINEART_'))
           and key not in ('work_dir', 'run_shell_script', 'group', 'SAVE_DIR')}
    env.update(FINEART_GROUPS_DIR=str(groups), FINEART_ASSETS_DIR=str(assets),
               FINEART_TEMPLATE_MODEL=str(model), WM_GEOMETRY_PYTHON=str(python),
               WM_SWIFT_PYTHON=str(python), OUTPUT_DIR=str(platform_env_output))
    if cloud:
        legacy = tmp_path / 'legacy startup.sh'
        legacy.write_text('cd -- "$work_dir"\nbash "$run_shell_script" "$@"\n')
        env.update(work_dir=str(script.parents[1]), run_shell_script=str(script))
        script = legacy

    command = [
        'bash', str(script), '--wm_share=/mounted/data',
        '--new_mount.unlisted', '/another mount = 1', 'platform_job=metadata',
        '--unlisted-flag', 'group=6', '--OUTPUT_DIR', str(platform_arg_output),
        '--FINEART_WORKERS=96',
    ]
    if save_dir_source == 'cli':
        command.append(f'--SAVE_DIR={output}')
    if save_dir_source == 'env':
        env['SAVE_DIR'] = str(output)
    proc = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)

    assert not platform_arg_output.exists()
    assert not platform_env_output.exists()

    if not cloud:
        assert proc.returncode == 2
        assert 'Unknown option --wm_share' in proc.stderr
        assert not output.exists()
        return

    assert proc.returncode == 0, proc.stderr
    assert ('Ignored cloud metadata: --wm_share --new_mount.unlisted '
            'platform_job --unlisted-flag --OUTPUT_DIR') in proc.stdout
    args = proc.stdout.splitlines()
    assert args[args.index('--parquet-list') + 1] == str(groups / 'group-6.txt')
    expected_output = output if save_dir_source else groups / 'runs/group-6'
    assert args[args.index('--out') + 1] == str(expected_output / 'events')
    assert args[args.index('--workers') + 1] == '96'


@pytest.mark.parametrize("backend", ["swift", "megatron"])
def test_auto_resume_selects_newest_complete_checkpoint(tmp_path, backend):
    from wmllm.trainer.checkpoints import resolve_checkpoint

    def checkpoint(version, step):
        path = tmp_path / f"v{version}-run" / f"checkpoint-{step}"
        path.mkdir(parents=True)
        if backend == "swift":
            (path / "trainer_state.json").write_text(json.dumps({"global_step": step}))
            for name in ("model.safetensors", "optimizer.pt", "scheduler.pt"):
                (path / name).touch()
        else:
            (path / "latest_checkpointed_iteration.txt").write_text(str(step))
            shards = path / f"iter_{step:07d}"
            shards.mkdir()
            (shards / ".metadata").touch()
            (shards / "__0_0.distcp").touch()
        return path

    model = tmp_path / "model"
    assert resolve_checkpoint("auto", tmp_path, backend, model) is None
    checkpoint(2, 1000)
    latest = checkpoint(10, 80)
    (latest.parent / "checkpoint-100").mkdir()
    other = checkpoint(11, 200)
    (other.parent / "wm_launch.json").write_text(json.dumps({"model_dir": "/other", "backend": backend}))
    assert resolve_checkpoint("auto", tmp_path, backend, model) == latest
    assert resolve_checkpoint("True", tmp_path, backend, model) == latest
    assert resolve_checkpoint(str(latest), tmp_path, backend, model) == latest
    assert resolve_checkpoint("false", tmp_path, backend, model) is None
    with pytest.raises(ValueError, match="complete"):
        resolve_checkpoint(str(latest / "hf"), tmp_path, backend, model)


def test_swift_resume_distinguishes_lora_from_full_weights(tmp_path):
    from wmllm.trainer.checkpoints import resolve_checkpoint

    model = tmp_path / "model"
    path = tmp_path / "checkpoint-15"
    path.mkdir()
    (path / "trainer_state.json").write_text('{"global_step": 15}')
    for name in ("optimizer.pt", "scheduler.pt", "adapter_model.safetensors"):
        (path / name).touch()
    assert resolve_checkpoint("auto", tmp_path, "swift", model, "lora") is None
    (path / "adapter_config.json").write_text('{"peft_type": "LORA"}')
    assert resolve_checkpoint("True", tmp_path, "swift", model, "lora") == path
    assert resolve_checkpoint("auto", tmp_path, "swift", model) is None
    with pytest.raises(ValueError, match="complete"):
        resolve_checkpoint(str(path), tmp_path, "swift", model, "full")


@pytest.mark.parametrize("backend", ["swift", "megatron"])
def test_swanlab_follows_checkpoint_version(tmp_path, backend, monkeypatch):
    from types import SimpleNamespace
    from wmllm.trainer.checkpoints import save_swanlab_run
    from wmllm.trainer.sft import resume_swanlab

    version = tmp_path / "v4-run"
    checkpoint = version / "checkpoint-300"
    checkpoint.mkdir(parents=True)
    logs = tmp_path / "logs"
    if backend == "swift":
        (logs / "console").mkdir(parents=True)
        (logs / "console" / "v4.log").write_text("https://swanlab.cn/@user/project/runs/original\n")
        (version / "wm_launch.json").write_text(json.dumps({"console_log": "/cloud/logs/console/v4.log"}))
    else:
        archive = logs / "swanlab" / version.name / "run-20261212-original"
        archive.mkdir(parents=True)
        (archive / "run-original.swanlab").touch()

    args = ["--report_to", "tensorboard", "swanlab"]
    env = {}
    resume_swanlab(checkpoint, args, env)
    assert env == {"SWANLAB_RUN_ID": "original", "SWANLAB_RESUME": "must"}
    run = SimpleNamespace(id="native", mode="online")
    monkeypatch.setitem(sys.modules, "swanlab", SimpleNamespace(get_run=lambda: run))
    save_swanlab_run(version)
    env = {}
    resume_swanlab(checkpoint, ["--report_to=swanlab"], env)
    assert env["SWANLAB_RUN_ID"] == "native"

    for overrides in ({"SWANLAB_RESUME": "never"}, {"SWANLAB_MODE": "offline"}):
        resume_swanlab(checkpoint, args, overrides)
        assert "SWANLAB_RUN_ID" not in overrides
    env = {}
    resume_swanlab(checkpoint, ["--report_to", "tensorboard"], env)
    assert env == {}
    env = {"SWANLAB_RUN_ID": "explicit"}
    resume_swanlab(checkpoint, args, env)
    assert env["SWANLAB_RUN_ID"] == "explicit"
