#!/usr/bin/env python3
"""Parallel, resumable KSDD2 queue with per-row locks and no test access."""
import concurrent.futures as cf
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time

import run_core_queue as core

ROOT = core.ROOT
DATA = core.DATA
MANIFESTS = core.MANIFESTS
PROJ = core.PROJ
SEEDS = core.SEEDS
LOCKS = ROOT / 'parallel_locks'
EVENTS = ROOT / 'parallel_queue_events.jsonl'
CONTROL = ROOT / 'parallel_processes.txt'
GPU_GATE_MIB = 12500
MIN_AVAILABLE_RAM_MIB = 5000
PRINT_LOCK = threading.Lock()


def event(kind, **payload):
    rec = {'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'event': kind, **payload}
    line = json.dumps(rec, ensure_ascii=False)
    with PRINT_LOCK:
        with EVENTS.open('a', encoding='utf-8') as f:
            f.write(line + '\n')
        print(line, flush=True)


def process_alive(pid):
    if not pid:
        return False
    try:
        stat = Path(f'/proc/{int(pid)}/stat').read_text()
        return stat.rsplit(')', 1)[1].strip().split()[0] != 'Z'
    except (FileNotFoundError, ProcessLookupError, ValueError, IndexError):
        return False


def desired_processes():
    try:
        return max(1, min(6, int(CONTROL.read_text().strip())))
    except Exception:
        return 2


def available_ram_mib():
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) // 1024
    except Exception:
        pass
    return 0


def gpu_used_mib():
    try:
        out = subprocess.check_output([
            'nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'
        ], text=True, timeout=10)
        return max(int(x.strip()) for x in out.splitlines() if x.strip())
    except Exception:
        return 0


def acquire(name):
    LOCKS.mkdir(parents=True, exist_ok=True)
    path = LOCKS / f'{name}.lock'
    for _ in range(2):
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            with os.fdopen(fd, 'w') as f:
                json.dump({'owner_pid': os.getpid(), 'child_pid': None,
                           'time': time.strftime('%Y-%m-%d %H:%M:%S')}, f)
            return path
        except FileExistsError:
            try:
                state = json.loads(path.read_text())
            except Exception:
                state = {}
            if process_alive(state.get('child_pid')) or process_alive(state.get('owner_pid')):
                return None
            # Only remove a stale lock for this exact named task.
            if path.parent.resolve() != LOCKS.resolve():
                raise RuntimeError('Lock path escaped lock directory')
            path.unlink()
    return None


def release(path):
    if path is not None and path.exists():
        path.unlink()


def set_child(lock, pid):
    if lock is None:
        return
    state = json.loads(lock.read_text())
    state['child_pid'] = int(pid)
    lock.write_text(json.dumps(state))


def run_process(command, log_path, name, lock):
    core.disk_gate()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    event('START', name=name, command=command, log=str(log_path), parallel=True)
    start = time.time()
    env = dict(os.environ)
    env['PYTHONPATH'] = str(PROJ) + os.pathsep + env.get('PYTHONPATH', '')
    env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    with log_path.open('a', encoding='utf-8') as log:
        proc = subprocess.Popen(command, cwd=ROOT, stdout=log,
                                stderr=subprocess.STDOUT, env=env)
        set_child(lock, proc.pid)
        rc = proc.wait()
    event('END', name=name, rc=rc, seconds=round(time.time() - start, 1), parallel=True)
    if rc != 0:
        raise RuntimeError(f'{name} failed rc={rc}; stop launching new work')


def student_artifacts_complete(out, run_name):
    summary = out / f'{run_name}_log.json'
    expected = [out / f'epoch_{ep:02d}_{run_name}.pt' for ep in range(1, 21)]
    if not summary.exists() or any(not p.exists() for p in expected):
        return False
    try:
        epochs = json.loads(summary.read_text())['epochs']
        return len(epochs) == 20 and [r['epoch'] for r in epochs] == list(range(1, 21))
    except Exception:
        return False


def run_student(task, lock):
    out = task['out']
    run_name = task['run_name']
    name = task['name']
    if core.complete_student(out, run_name) or student_artifacts_complete(out, run_name):
        (out / 'DONE').write_text(time.strftime('%Y-%m-%d %H:%M:%S\n'))
        event('SKIP_OR_RECOVER_DONE', name=name)
        return
    out.mkdir(parents=True, exist_ok=True)
    cmd = core.student_command(
        task['train'], task['val'], task['teacher'], out, run_name,
        task['seed'], task['episode_seed'], task['arm'], task.get('query_mode'))
    latest = out / f'latest_{run_name}.pt'
    resume_sha = None
    if latest.exists():
        cmd += ['--resume', str(latest)]
        resume_sha = core.sha256(latest)
    provenance = {
        'name': name, 'trainer_sha256': core.sha256(core.TRAINER),
        'teacher_sha256': core.sha256(task['teacher']),
        'train_manifest_sha256': core.sha256(task['train']),
        'val_manifest_sha256': core.sha256(task['val']),
        'command': cmd, 'cache_mode': 'none_full_precision_recompute',
        'scheduler': 'parallel_v1; scheduling_only_no_recipe_change',
        'resume_from': str(latest) if latest.exists() else None,
        'resume_sha256': resume_sha,
    }
    (out / 'provenance.json').write_text(json.dumps(provenance, indent=2))
    run_process(cmd, out / 'train.log', name, lock)
    if not student_artifacts_complete(out, run_name):
        raise RuntimeError(f'{name}: incomplete checkpoints or epoch log')
    (out / 'DONE').write_text(time.strftime('%Y-%m-%d %H:%M:%S\n'))


def run_teacher(task, lock):
    seed = task['seed']
    out = ROOT / 'teachers' / f'seed{seed}'
    summary = out / 'train_threeheads_summary.json'
    if summary.exists():
        event('SKIP_DONE', name=task['name'])
        return
    cmd = [sys.executable, '-u', str(core.TEACHER_SCRIPT),
           '--train_manifest', str(MANIFESTS / f'z70/train/k1_seed{seed}.json'),
           '--val_manifest', str(MANIFESTS / 'z70/val/k1_seed987.json'),
           '--epochs', '20', '--lr', '1e-3', '--weight_decay', '1e-4',
           '--seed', str(seed), '--canvas_size', '1008', '--save_dir', str(out),
           '--val_interval', '1', '--val_episodes', '500', '--log_interval', '50',
           '--max_train_episodes', '500', '--sam3_ckpt', str(core.SAM3)]
    run_process(cmd, out / 'train.log', task['name'], lock)
    if not summary.exists():
        raise RuntimeError(f'{task["name"]}: missing summary')
    for head in ('privileged', 'query_duplicate', 'query_only'):
        if not (out / f'best_match_{head}.pt').exists():
            raise RuntimeError(f'{task["name"]}: missing {head}')


def student_task(name, z, seed, arm, out, run_name, episode_seed=None, teacher=None,
                 query_mode=None, deps=()):
    return {'kind': 'student', 'name': name,
            'train': MANIFESTS / f'z{z}/train/k1_seed{episode_seed or seed}.json',
            'val': MANIFESTS / f'z{z}/val/k1_seed987.json',
            'teacher': teacher or core.MAIN_TEACHER, 'out': out, 'run_name': run_name,
            'seed': seed, 'episode_seed': episode_seed or seed, 'arm': arm,
            'query_mode': query_mode, 'deps': tuple(deps)}


def build_tasks():
    tasks = []
    # Prioritize one clean teacher and one Stable row, then the remaining teachers.
    tasks.append({'kind': 'teacher', 'name': 'c14_teacher_seed42', 'seed': 42, 'deps': ()})
    rn = 'ksdd2_z70_stable_seed42'
    tasks.append(student_task('z70_stable_seed42', 70, 42, 'stable',
                              ROOT / 'runs/z70/stable/seed42', rn))
    for seed in (123, 789):
        tasks.append({'kind': 'teacher', 'name': f'c14_teacher_seed{seed}',
                      'seed': seed, 'deps': ()})
    priority = [('fixed', 42), ('adaptive', 42)]
    for arm, seed in priority:
        rn = f'ksdd2_z70_{arm}_seed{seed}'
        tasks.append(student_task(f'z70_{arm}_seed{seed}', 70, seed, arm,
                                  ROOT / f'runs/z70/{arm}/seed{seed}', rn))
    for z in (70, 25, 95):
        for seed in SEEDS:
            for arm in ('no_kd', 'fixed', 'adaptive', 'stable'):
                name = f'z{z}_{arm}_seed{seed}'
                if any(t['name'] == name for t in tasks):
                    continue
                rn = f'ksdd2_z{z}_{arm}_seed{seed}'
                tasks.append(student_task(name, z, seed, arm,
                                          ROOT / f'runs/z{z}/{arm}/seed{seed}', rn))
    for seed in SEEDS:
        for condition, head, mode in (
                ('privileged', 'privileged', 'privileged'),
                ('query_duplicate', 'query_duplicate', 'query_duplicate'),
                ('query_only', 'query_only', 'query_only')):
            rn = f'ksdd2_c14_{condition}_seed{seed}'
            tasks.append(student_task(
                f'c14_{condition}_seed{seed}', 70, seed, 'stable',
                ROOT / f'c14/{condition}/seed{seed}', rn,
                teacher=ROOT / f'teachers/seed{seed}/best_match_{head}.pt',
                query_mode=mode, deps=(f'c14_teacher_seed{seed}',)))
    for z in (0, 50, 85):
        for seed in SEEDS:
            for arm in ('no_kd', 'stable'):
                rn = f'ksdd2_z{z}_{arm}_seed{seed}'
                tasks.append(student_task(f'z{z}_{arm}_seed{seed}', z, seed, arm,
                                          ROOT / f'runs/z{z}/{arm}/seed{seed}', rn))
    for init_seed in SEEDS:
        for episode_seed in SEEDS:
            if init_seed == episode_seed:
                continue
            rn = f'ksdd2_factor_init{init_seed}_episode{episode_seed}'
            tasks.append(student_task(
                f'factor_init{init_seed}_episode{episode_seed}', 70, init_seed, 'stable',
                ROOT / f'factor/init{init_seed}/episode{episode_seed}', rn,
                episode_seed=episode_seed))
    names = [t['name'] for t in tasks]
    assert len(names) == len(set(names))
    assert sum(t['kind'] == 'student' for t in tasks) == 69
    assert sum(t['kind'] == 'teacher' for t in tasks) == 3
    return tasks


def complete(task):
    if task['kind'] == 'teacher':
        return (ROOT / 'teachers' / f"seed{task['seed']}" / 'train_threeheads_summary.json').exists()
    if core.complete_student(task['out'], task['run_name']):
        return True
    if student_artifacts_complete(task['out'], task['run_name']):
        (task['out'] / 'DONE').write_text(time.strftime('%Y-%m-%d %H:%M:%S\n'))
        return True
    return False


def adopt_current(task, pid, lock):
    event('ADOPT_RUNNING', name=task['name'], pid=pid)
    start = time.time()
    while process_alive(pid):
        time.sleep(5)
    if not student_artifacts_complete(task['out'], task['run_name']):
        event('END', name=task['name'], rc=1, adopted=True,
              seconds=round(time.time() - start, 1))
        raise RuntimeError('Adopted process ended without complete artifacts')
    (task['out'] / 'DONE').write_text(time.strftime('%Y-%m-%d %H:%M:%S\n'))
    event('END', name=task['name'], rc=0, adopted=True,
          seconds=round(time.time() - start, 1))


def select_tasks(tasks, stage='all', only=None):
    """Select a stage and/or explicit task names, including their dependencies."""
    if stage not in ('all', 'teachers', 'students'):
        raise ValueError(f'unknown stage: {stage}')
    by_name = {t['name']: t for t in tasks}
    requested = []
    if only:
        for raw in only.split(','):
            name = raw.strip()
            if not name:
                continue
            if name not in by_name:
                valid = ', '.join(sorted(by_name))
                raise ValueError(f'unknown task {name!r}; available: {valid}')
            requested.append(name)
    selected = {t['name'] for t in tasks
                if (stage == 'all' or
                    (stage == 'teachers' and t['kind'] == 'teacher') or
                    (stage == 'students' and t['kind'] == 'student'))}
    if requested:
        selected &= set(requested)
    # Keep the dependency closure so a selected student never launches before
    # its C14 teacher has produced the required head.
    changed = True
    while changed:
        changed = False
        for name in list(selected):
            for dep in by_name[name]['deps']:
                if dep not in selected:
                    selected.add(dep)
                    changed = True
    return [t for t in tasks if t['name'] in selected]


def main(adopt_name=None, adopt_pid=None, stage='all', only=None, list_only=False):
    tasks = select_tasks(build_tasks(), stage=stage, only=only)
    by_name = {t['name']: t for t in tasks}
    if list_only:
        for task in tasks:
            print(f"{task['name']} {task['kind']} deps={','.join(task['deps']) or '-'}")
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    if not CONTROL.exists():
        CONTROL.write_text('2\n')
    student_runs = sum(t['kind'] == 'student' for t in tasks)
    teacher_runs = sum(t['kind'] == 'teacher' for t in tasks)
    event('PARALLEL_QUEUE_START', planned_student_runs=student_runs,
          planned_teacher_runs=teacher_runs, selected_tasks=len(tasks),
          stage=stage, only=only or '',
          official_test_passed_to_training=False, max_processes=desired_processes(),
          gpu_gate_mib=GPU_GATE_MIB)
    pending = list(tasks)
    active = {}
    pool = cf.ThreadPoolExecutor(max_workers=8)
    failure = None
    adopted_lock = None
    if adopt_name:
        if adopt_name not in by_name:
            raise ValueError(f'adopted task {adopt_name!r} is not in the selected set')
        task = by_name[adopt_name]
        if not complete(task):
            adopted_lock = acquire(adopt_name)
            if adopted_lock is None:
                raise RuntimeError(f'Cannot lock adopted task {adopt_name}')
            set_child(adopted_lock, adopt_pid)
            fut = pool.submit(adopt_current, task, adopt_pid, adopted_lock)
            active[fut] = (task, adopted_lock)
        pending = [t for t in pending if t['name'] != adopt_name]
    try:
        while pending or active:
            for fut in list(active):
                if not fut.done():
                    continue
                task, lock = active.pop(fut)
                try:
                    fut.result()
                except Exception as exc:
                    failure = exc
                    event('TASK_FAILURE', name=task['name'], error=str(exc))
                finally:
                    release(lock)
            if failure is not None:
                if active:
                    time.sleep(2)
                    continue
                raise failure
            pending = [t for t in pending if not complete(t)]
            if not pending and not active:
                break
            capacity = desired_processes() - len(active)
            used = gpu_used_mib()
            if capacity > 0 and used >= GPU_GATE_MIB:
                event('GPU_GATE_WAIT', used_mib=used, limit_mib=GPU_GATE_MIB)
                time.sleep(15)
                continue
            if capacity > 0 and available_ram_mib() < MIN_AVAILABLE_RAM_MIB:
                event('RAM_GATE_WAIT', available_mib=available_ram_mib(),
                      limit_mib=MIN_AVAILABLE_RAM_MIB)
                time.sleep(15)
                continue
            launched = False
            for task in list(pending):
                if capacity <= 0 or gpu_used_mib() >= GPU_GATE_MIB:
                    break
                if available_ram_mib() < MIN_AVAILABLE_RAM_MIB:
                    break
                if any(not complete(by_name[d]) for d in task['deps']):
                    continue
                lock = acquire(task['name'])
                if lock is None:
                    continue
                pending.remove(task)
                fn = run_teacher if task['kind'] == 'teacher' else run_student
                fut = pool.submit(fn, task, lock)
                active[fut] = (task, lock)
                capacity -= 1
                launched = True
            if not launched:
                time.sleep(5)
            else:
                time.sleep(2)
        event('C14_EXTERNAL_CORE_QUEUE_DONE', student_runs=student_runs,
              teacher_runs=teacher_runs, parallel=True)
    finally:
        pool.shutdown(wait=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--adopt-name')
    parser.add_argument('--adopt-pid', type=int)
    parser.add_argument('--stage', choices=('all', 'teachers', 'students'), default='all')
    parser.add_argument('--only', default='',
                        help='comma-separated task names; dependencies are included')
    parser.add_argument('--list', action='store_true', help='print selected task graph')
    args = parser.parse_args()
    if bool(args.adopt_name) != bool(args.adopt_pid):
        parser.error('--adopt-name and --adopt-pid must be supplied together')
    try:
        main(args.adopt_name, args.adopt_pid, args.stage, args.only, args.list)
    except ValueError as exc:
        parser.error(str(exc))
