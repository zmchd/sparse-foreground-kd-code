#!/usr/bin/env python3
"""Freeze student checkpoint choices from validation logs only; never reads official test."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(os.environ.get('REPRO_OUTPUT_ROOT', '.')).resolve()
ACC = Path(__file__).resolve().parent
sys.path.insert(0, str(ACC))


REF_CACHE = {}
VALIDATION_EPISODES = 500


def val_reference(manifest_path, manifest_bytes):
    key = (Path(manifest_path).resolve(), hashlib.sha256(manifest_bytes).hexdigest())
    if key in REF_CACHE:
        return REF_CACHE[key]
    manifest = json.loads(manifest_bytes)
    if len(manifest['episodes']) != VALIDATION_EPISODES:
        raise ValueError(f'Expected {VALIDATION_EPISODES} validation episodes in {manifest_path}')
    rows = []
    for ep in manifest['episodes']:
        if ep.get('mask'):
            with Image.open(ep['mask']) as im:
                mask = np.asarray(im.convert('L'))
            gt = int((mask > 0).sum())
            hw = [int(mask.shape[0]), int(mask.shape[1])]
        else:
            with Image.open(ep['query']) as im:
                hw = [im.size[1], im.size[0]]
            gt = 0
        rows.append({'gt_fg_px': gt, 'native_hw': hw})
    import accept_full_nokd as acc
    ref = acc.all_background_reference(rows)
    REF_CACHE[key] = ref
    return ref


def choose(epochs, reference, fpr_limit):
    if not 0 <= reference["FB-IoU_percent"] <= 100 or not 0 <= fpr_limit <= 100:
        raise ValueError("Invalid reference or FPR cap")
    n_images, n_empty = reference['n_images'], reference['n_empty_gt']
    if (type(n_images) is not int or n_images != VALIDATION_EPISODES or
            type(n_empty) is not int or not 0 <= n_empty < n_images):
        raise ValueError('Invalid validation manifest composition')
    candidates = []
    seen = set()
    for rec in epochs:
        ep = rec['epoch']
        if type(ep) is not int or ep < 1 or ep in seen:
            raise ValueError(f'Invalid or repeated validation epoch: {ep}')
        seen.add(ep)
        n, fired = rec.get('empty_total'), rec.get('empty_fired')
        n_eval, n_positive = rec.get('n_eval'), rec.get('nz_count')
        if (not all(type(v) is int for v in (n, n_eval, n_positive)) or
                (n, n_eval, n_positive) != (n_empty, n_images, n_images - n_empty)):
            raise ValueError(f'Validation counts disagree with manifest at epoch {ep}: '
                             f'expected {n_empty} empty and {n_images - n_empty} positive')
        fpr = rec.get("empty_image_FPR")
        if (type(fired) is not int or not 0 <= fired <= n_empty or
                any(not 0 <= float(rec[k]) <= 100 for k in ('FB-IoU', 'nz_FB-IoU'))):
            raise ValueError(f"Incomplete or inconsistent validation at epoch {ep}")
        fpr_key = 100.0 * fired / n_empty if n_empty else 0.0
        if ((n_empty and (type(fpr) not in (float, int) or not abs(fpr - fpr_key) < 1e-6)) or
                (not n_empty and fpr is not None)):
            raise ValueError(f'Invalid validation FPR at epoch {ep}')
        if ep < 5:
            continue
        feasible = (float(rec['FB-IoU']) >= reference['FB-IoU_percent'] and
                    (n_empty == 0 or fpr_key <= fpr_limit))
        if feasible:
            key = (1, float(rec['nz_FB-IoU']), -fpr_key, float(rec['FB-IoU']), -ep)
        else:
            key = (0, float(rec['nz_FB-IoU']) - fpr_key, float(rec['FB-IoU']), -ep, 0.0)
        candidates.append((key, ep, feasible))
    if not candidates:
        raise RuntimeError('No eligible epoch >=5 with validation metrics')
    key, ep, feasible = max(candidates, key=lambda x: x[0])
    return {'epoch': ep, 'key': key, 'feasible': feasible, 'fallback': not feasible,
            'fpr_limit_percent': fpr_limit}


def main():
    if (ROOT/"official_test_freeze.json").exists() or (ROOT/"official_test_eval").exists():
        raise RuntimeError("Cannot modify selections in a scored output root")
    outputs = []
    pending = []
    logs = sorted(p for base in (ROOT / 'runs', ROOT / 'c14', ROOT / 'factor')
                  if base.exists() for p in base.glob('**/*_log.json'))
    if not logs:
        raise RuntimeError('No completed student logs found')
    for log_path in logs:
        summary = json.loads(log_path.read_text(encoding='utf-8'))
        if summary.get('protocol_version') != 'v3_clean':
            continue
        epochs = summary['epochs']
        if len(epochs) != 20 or [r['epoch'] for r in epochs] != list(range(1, 21)):
            raise RuntimeError(f'Incomplete epoch log: {log_path}')
        run_name = summary['run_name']
        manifest = Path(summary['config']['val_manifest'])
        manifest_bytes = manifest.read_bytes()
        manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
        recorded = summary.get('resume_inputs', {}).get('sha256', {}).get('val_manifest')
        if recorded is not None and recorded != manifest_digest:
            raise ValueError(f'Validation manifest changed since training: {manifest}')
        reference = val_reference(manifest, manifest_bytes)
        balanced = choose(epochs, reference, 5.0)
        original_pool = [r for r in epochs if r['epoch'] >= 5 and 'FB-IoU' in r]
        original = max(original_pool, key=lambda r: (float(r['FB-IoU']), -int(r['epoch'])))
        sensitivity = {str(t): choose(epochs, reference, t) for t in (1.0, 10.0)}
        ckpt = log_path.parent / f"epoch_{balanced['epoch']:02d}_{run_name}.pt"
        original_ckpt = log_path.parent / f"epoch_{original['epoch']:02d}_{run_name}.pt"
        if not ckpt.exists() or not original_ckpt.exists():
            raise FileNotFoundError(f'Missing selected checkpoint for {run_name}')
        record = {
            'run_name': run_name, 'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'selection_input': 'validation_only', 'official_test_used': False,
            'source_log': str(log_path), 'val_manifest': summary['config']['val_manifest'],
            'val_manifest_sha256': manifest_digest,
            'val_all_background_reference': reference,
            'balanced': balanced, 'balanced_checkpoint': str(ckpt),
            'original_global': {'epoch': int(original['epoch']), 'FB-IoU': original['FB-IoU']},
            'original_global_checkpoint': str(original_ckpt),
            'fpr_sensitivity_validation_only': sensitivity,
        }
        out = log_path.parent / 'selection.json'
        pending.append((out, record))
        outputs.append({'run_name': run_name, 'selection': str(out),
                        'balanced_epoch': balanced['epoch'], 'fallback': balanced['fallback'],
                        'original_epoch': int(original['epoch'])})
    index = ROOT / 'selection_index.json'
    if (not outputs or len({r['run_name'] for r in outputs}) != len(outputs) or
            len({out for out, _ in pending}) != len(outputs)):
        raise ValueError('Empty or duplicate selection index')
    for (out, record), entry in zip(pending, outputs):
        out.write_text(json.dumps(record, indent=2), encoding='utf-8')
        print(json.dumps(entry), flush=True)
    index.write_text(json.dumps({'official_test_used': False, 'runs': outputs}, indent=2), encoding='utf-8')
    print(f'SELECTION_FROZEN runs={len(outputs)} index={index}')


if __name__ == '__main__':
    main()
