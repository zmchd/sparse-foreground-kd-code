#!/usr/bin/env python3
"""Resumable KSDD2 core queue. No official-test manifest is ever passed here."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

PROJ = Path(os.environ.get('REPRO_PROJECT_DIR', 'FSS-SAM3')).resolve()
MANIFESTS = Path(os.environ.get('REPRO_MANIFEST_DIR', 'manifests')).resolve()
DATA = Path(os.environ.get('REPRO_DATA_DIR', 'data/official')).resolve()
ROOT = Path(os.environ.get('REPRO_OUTPUT_ROOT', '.')).resolve()
TRAINER = PROJ / 'model/distillation/train_kd_match_v3_clean.py'
TEACHER_SCRIPT = PROJ / 'paper1/train_match_threeheads_clean.py'
MAIN_TEACHER = Path(os.environ.get(
    'REPRO_TEACHER_CKPT',
    'weights/best_match_privileged.pt')).resolve()
WEIGHTS = Path(os.environ.get(
    'REPRO_YOLO_CKPT', 'weights/yolo11n-seg.pt')).resolve()
SAM3 = Path(os.environ.get('REPRO_SAM3_CKPT', 'weights/sam3.pt')).resolve()
QUEUE_LOG = ROOT / 'queue_events.jsonl'
SEEDS = (42, 123, 789)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def event(kind, **payload):
    record = {'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'event': kind, **payload}
    ROOT.mkdir(parents=True, exist_ok=True)
    with QUEUE_LOG.open('a', encoding='utf-8') as f:
        f.write(json.dumps(record) + '\n')
    print(json.dumps(record), flush=True)


def disk_gate():
    free_out = shutil.disk_usage(str(ROOT)).free / 2**30
    free_home = shutil.disk_usage(str(Path.home())).free / 2**30
    if free_out < 8 or free_home < 4:
        raise RuntimeError(
            f'Disk gate: output={free_out:.1f} GiB, home={free_home:.1f} GiB; '
            'need at least 8 GiB output and 4 GiB home free')


def run_process(command, log_path, name):
    disk_gate()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    event('START', name=name, command=command, log=str(log_path))
    start = time.time()
    env = dict(os.environ)
    env['PYTHONPATH'] = str(PROJ) + os.pathsep + env.get('PYTHONPATH', '')
    env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    with log_path.open('a', encoding='utf-8') as log:
        rc = subprocess.call(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
    event('END', name=name, rc=rc, seconds=round(time.time() - start, 1))
    if rc != 0:
        raise RuntimeError(f'{name} failed rc={rc}; queue stopped for diagnosis')


def student_command(train_manifest, val_manifest, teacher, out, run_name, seed, episode_seed, arm, query_mode=None):
    cmd = [sys.executable, '-u', str(TRAINER),
           '--data_root', str(DATA),
           '--train_manifest', str(train_manifest), '--val_manifest', str(val_manifest),
           '--match_ckpt', str(teacher), '--sam3_ckpt', str(SAM3),
           '--student_size', 'n', '--yolo_version', '11', '--epochs', '20',
           '--lr', '1e-3', '--weight_decay', '1e-4', '--accum_steps', '1',
           '--seed', str(seed), '--episode_seed', str(episode_seed), '--k_shot', '1',
           '--canvas_size', '1008', '--feature_weight', '0.1', '--logit_temperature', '4.0',
           '--gt_weight', '1.0', '--max_train_episodes', '500', '--fold', '1',
           '--save_dir', str(out), '--log_interval', '50', '--val_interval', '1',
           '--val_episodes', '500', '--run_name', run_name, '--no_relation_kd',
           '--weight_path', str(WEIGHTS), '--dataset', 'ksdd2',
           '--zero_gt_ratio', str(int(train_manifest.parent.parent.name[1:]) / 100),
           '--min_ckpt_epoch', '5']
    if arm == 'no_kd':
        cmd.append('--no_kd')
    elif arm == 'adaptive':
        cmd.append('--adaptive_kd')
    elif arm == 'stable':
        cmd += ['--adaptive_kd', '--adaptive_stable']
    elif arm != 'fixed':
        raise ValueError(arm)
    if query_mode == 'query_duplicate':
        cmd.append('--teacher_query_duplicate')
    elif query_mode == 'query_only':
        cmd.append('--teacher_query_only')
    elif query_mode not in (None, 'privileged'):
        raise ValueError(query_mode)
    return cmd


def complete_student(out, run_name):
    return (out / 'DONE').exists() and (out / f'{run_name}_log.json').exists() and (out / f'{run_name}_steps.jsonl').exists()


def run_student(name, train_manifest, val_manifest, teacher, out, run_name, seed, episode_seed, arm, query_mode=None):
    if complete_student(out, run_name):
        event('SKIP_DONE', name=name)
        return
    out.mkdir(parents=True, exist_ok=True)
    cmd = student_command(train_manifest, val_manifest, teacher, out, run_name, seed, episode_seed, arm, query_mode)
    provenance = {
        'name': name, 'trainer_sha256': sha256(TRAINER), 'teacher_sha256': sha256(teacher),
        'train_manifest_sha256': sha256(train_manifest), 'val_manifest_sha256': sha256(val_manifest),
        'command': cmd, 'cache_mode': 'none_full_precision_recompute',
    }
    (out / 'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    run_process(cmd, out / 'train.log', name)
    expected = [out / f'epoch_{ep:02d}_{run_name}.pt' for ep in range(1, 21)]
    missing = [str(p) for p in expected if not p.exists()]
    if missing:
        raise RuntimeError(f'{name}: missing epoch checkpoints: {missing}')
    (out / 'DONE').write_text(time.strftime('%Y-%m-%d %H:%M:%S\n'), encoding='utf-8')


def train_c14_teacher(seed):
    out = ROOT / 'teachers' / f'seed{seed}'
    summary = out / 'train_threeheads_summary.json'
    if summary.exists():
        event('SKIP_DONE', name=f'c14_teacher_seed{seed}')
        return
    if not TEACHER_SCRIPT.exists():
        raise FileNotFoundError(f'Missing {TEACHER_SCRIPT}')
    cmd = [sys.executable, '-u', str(TEACHER_SCRIPT),
           '--train_manifest', str(MANIFESTS / 'z70/train' / f'k1_seed{seed}.json'),
           '--val_manifest', str(MANIFESTS / 'z70/val/k1_seed987.json'),
           '--epochs', '20', '--lr', '1e-3', '--weight_decay', '1e-4', '--seed', str(seed),
           '--canvas_size', '1008', '--save_dir', str(out), '--val_interval', '1',
           '--val_episodes', '500', '--log_interval', '50', '--max_train_episodes', '500',
           '--sam3_ckpt', str(SAM3)]
    run_process(cmd, out / 'train.log', f'c14_teacher_seed{seed}')


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    event('QUEUE_START', trainer_sha256=sha256(TRAINER), planned_student_runs=69,
          official_test_passed_to_training=False)
    # Low/mid/high three levels, all four arms. z70 first to unlock C14/factor reuse.
    for z in (70, 25, 95):
        for seed in SEEDS:
            for arm in ('no_kd', 'fixed', 'adaptive', 'stable'):
                run_name = f'ksdd2_z{z}_{arm}_seed{seed}'
                run_student(f'z{z}_{arm}_seed{seed}',
                            MANIFESTS / f'z{z}/train/k1_seed{seed}.json',
                            MANIFESTS / f'z{z}/val/k1_seed987.json',
                            MAIN_TEACHER, ROOT / f'runs/z{z}/{arm}/seed{seed}',
                            run_name, seed, seed, arm)
    # Clean C14: same train/val manifests and no-cache path as the z70 No-KD arm.
    for seed in SEEDS:
        train_c14_teacher(seed)
        for condition, head, query_mode in (
                ('privileged', 'privileged', 'privileged'),
                ('query_duplicate', 'query_duplicate', 'query_duplicate'),
                ('query_only', 'query_only', 'query_only')):
            run_name = f'ksdd2_c14_{condition}_seed{seed}'
            run_student(f'c14_{condition}_seed{seed}',
                        MANIFESTS / f'z70/train/k1_seed{seed}.json',
                        MANIFESTS / 'z70/val/k1_seed987.json',
                        ROOT / f'teachers/seed{seed}/best_match_{head}.pt',
                        ROOT / f'c14/{condition}/seed{seed}', run_name,
                        seed, seed, 'stable', query_mode)
    # Complete Stable and No-KD over all six levels.
    for z in (0, 50, 85):
        for seed in SEEDS:
            for arm in ('no_kd', 'stable'):
                run_name = f'ksdd2_z{z}_{arm}_seed{seed}'
                run_student(f'z{z}_{arm}_seed{seed}',
                            MANIFESTS / f'z{z}/train/k1_seed{seed}.json',
                            MANIFESTS / f'z{z}/val/k1_seed987.json',
                            MAIN_TEACHER, ROOT / f'runs/z{z}/{arm}/seed{seed}',
                            run_name, seed, seed, arm)
    # Off-diagonal initialization x episode cells; diagonal is already in z70 Stable.
    for init_seed in SEEDS:
        for episode_seed in SEEDS:
            if init_seed == episode_seed:
                continue
            run_name = f'ksdd2_factor_init{init_seed}_episode{episode_seed}'
            run_student(f'factor_init{init_seed}_episode{episode_seed}',
                        MANIFESTS / f'z70/train/k1_seed{episode_seed}.json',
                        MANIFESTS / 'z70/val/k1_seed987.json', MAIN_TEACHER,
                        ROOT / f'factor/init{init_seed}/episode{episode_seed}', run_name,
                        init_seed, episode_seed, 'stable')
    event('C14_EXTERNAL_CORE_QUEUE_DONE', student_runs=69)


if __name__ == '__main__':
    main()
