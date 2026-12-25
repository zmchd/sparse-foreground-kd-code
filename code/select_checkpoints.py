#!/usr/bin/env python3
"""Freeze student checkpoint choices from validation logs only; never reads official test."""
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
import accept_full_nokd as acc  # noqa: E402

REF_CACHE = {}


def val_reference(manifest_path):
    key = str(manifest_path)
    if key in REF_CACHE:
        return REF_CACHE[key]
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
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
    ref = acc.all_background_reference(rows)
    REF_CACHE[key] = ref
    return ref


def choose(epochs, reference, fpr_limit):
    candidates = []
    for rec in epochs:
        ep = int(rec['epoch'])
        if ep < 5 or 'FB-IoU' not in rec:
            continue
        fpr = rec.get('empty_image_FPR')
        fpr_key = 0.0 if fpr is None else float(fpr)
        feasible = (float(rec['FB-IoU']) >= reference['FB-IoU_percent'] and
                    (rec.get('empty_total', 0) == 0 or fpr_key <= fpr_limit))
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
    outputs = []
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
        reference = val_reference(summary['config']['val_manifest'])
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
            'val_all_background_reference': reference,
            'balanced': balanced, 'balanced_checkpoint': str(ckpt),
            'original_global': {'epoch': int(original['epoch']), 'FB-IoU': original['FB-IoU']},
            'original_global_checkpoint': str(original_ckpt),
            'fpr_sensitivity_validation_only': sensitivity,
        }
        out = log_path.parent / 'selection.json'
        out.write_text(json.dumps(record, indent=2), encoding='utf-8')
        outputs.append({'run_name': run_name, 'selection': str(out),
                        'balanced_epoch': balanced['epoch'], 'fallback': balanced['fallback'],
                        'original_epoch': int(original['epoch'])})
        print(json.dumps(outputs[-1]), flush=True)
    index = ROOT / 'selection_index.json'
    index.write_text(json.dumps({'official_test_used': False, 'runs': outputs}, indent=2), encoding='utf-8')
    print(f'SELECTION_FROZEN runs={len(outputs)} index={index}')


if __name__ == '__main__':
    main()
