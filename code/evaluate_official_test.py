#!/usr/bin/env python3
"""Final official-test scoring after validation-only checkpoint selection is frozen."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path(os.environ.get('REPRO_OUTPUT_ROOT', '.')).resolve()
DATA = Path(os.environ.get('REPRO_DATA_DIR', 'data/official')).resolve()
MANIFESTS = Path(os.environ.get('REPRO_MANIFEST_DIR', 'manifests')).resolve()
ACC = Path(__file__).resolve().parent
sys.path.insert(0, str(ACC))
import accept_full_nokd as acc  # noqa: E402

TEST_MANIFESTS = {name: MANIFESTS / 'official_test' / f'{name}.json'
                  for name in ('full', 'T-A', 'T-B')}
EXPECTED = {'full': 1004, 'T-A': 502, 'T-B': 502}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    selection_index = ROOT / 'selection_index.json'
    if not selection_index.exists():
        raise RuntimeError('Refusing official test: validation-only selection_index.json is missing')
    freeze = ROOT / 'official_test_freeze.json'
    if freeze.exists() or (ROOT / "official_test_eval").exists():
        raise RuntimeError("Refusing to reuse test output. Use a fresh evaluation root.")
    index = json.loads(selection_index.read_text(encoding="utf8"))
    if index.get("official_test_used") is not False or not index["runs"]:
        raise ValueError("Invalid selection provenance")
    pins = {}
    for run in index["runs"]:
        name = run["run_name"]
        if not name or name in pins or Path(name).name != name or name in (".",".."):
            raise ValueError("Invalid run name")
        p = Path(run["selection"])
        sel = json.loads(p.read_text(encoding="utf8"))
        if (sel["run_name"]!=name or sel["official_test_used"] is not False or
            sel["balanced"]["epoch"]!=run["balanced_epoch"] or
            sel["original_global"]["epoch"]!=run["original_epoch"]):
            raise ValueError(f"Selection mismatch for {name}")
        pins[name] = {"selection":sha256(p), **{key:sha256(sel[key]) for key in
                     ("balanced_checkpoint","original_global_checkpoint")}}
    manifests = {k:sha256(p) for k,p in TEST_MANIFESTS.items()}
    with freeze.open("x",encoding="utf8") as dest:
        json.dump(dict(selection_index=str(selection_index), selection_index_sha256=sha256(selection_index),
                       selection_frozen_before_test=True, test_started_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                       manifests=manifests, inputs=pins),dest,indent=2)
    trainer, bn_mod = acc.load_modules()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    datasets = {name: trainer.ManifestEpisodeDataset(str(path), data_root=str(DATA))
                for name, path in TEST_MANIFESTS.items()}
    for name, ds in datasets.items():
        if len(ds) != EXPECTED[name]:
            raise RuntimeError(f'{name}: expected {EXPECTED[name]}, got {len(ds)}')
    queries = {}
    for name, path in TEST_MANIFESTS.items():
        eps = json.loads(path.read_text(encoding='utf8'))['episodes']
        queries[name] = [x['query'] for x in eps]
        if len(queries[name]) != EXPECTED[name] or len(set(queries[name])) != EXPECTED[name]:
            raise ValueError(f"Repeated or missing image in {name}")
    if set(queries['full']) != set(queries['T-A']) | set(queries['T-B']):
        raise ValueError("Test partitions disagree with full manifest")
    out_root = ROOT / 'official_test_eval'
    out_root.mkdir(parents=True, exist_ok=True)
    summary = []
    for run in index['runs']:
        selection_path = Path(run['selection'])
        pin = pins[run["run_name"]]
        if sha256(selection_path)!=pin["selection"]:
            raise ValueError("Selection changed")
        selection = json.loads(selection_path.read_text(encoding='utf-8'))
        if selection.get('official_test_used') is not False:
            raise RuntimeError(f'Selection provenance invalid: {selection_path}')
        for selector, key in (('balanced', 'balanced_checkpoint'),
                              ('original_global', 'original_global_checkpoint')):
            ckpt_path = Path(selection[key])
            if sha256(ckpt_path)!=pin[key]:
                raise ValueError("Checkpoint changed")
            ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            if ck.get("epoch")!=selection[selector]["epoch"] or ck["config"]["run_name"]!=run["run_name"]:
                raise ValueError("Checkpoint identity mismatch")
            variant, provenance = acc.detect_variant(trainer, bn_mod, ck, device)
            student = acc.build(trainer, bn_mod, ck, device, variant)
            student.eval()
            fp0 = acc.buf_fingerprint(student)
            for test_set, ds in datasets.items():
                out_dir = out_root / run['run_name'] / selector
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / f'{test_set}.json'
                if out_path.exists():
                    raise FileExistsError(out_path)
                rows, skipped = acc.evaluate(trainer, student, ds, device)
                if skipped or len(rows) != EXPECTED[test_set]:
                    raise RuntimeError(f'{run["run_name"]}/{selector}/{test_set}: rows={len(rows)}, skipped={skipped}')
                student.eval()
                fp1 = acc.buf_fingerprint(student)
                if fp0 != fp1:
                    raise RuntimeError(f'Buffer fingerprint changed: {run["run_name"]}/{selector}/{test_set}')

                if [row["query"] for row in rows]!=queries[test_set]:
                    raise ValueError("Test query order or identity mismatch")
                metrics = acc.metrics(rows)
                reference = acc.all_background_reference(rows)
                nz = [r for r in rows if r['gt_fg_px'] > 0]
                record = {
                    'run_name': run['run_name'], 'selector': selector, 'test_set': test_set,
                    'checkpoint': str(ckpt_path), 'epoch': ck.get('epoch'), 'variant': variant,
                    'variant_provenance': provenance, 'eval_manifest': str(TEST_MANIFESTS[test_set]),
                    'n_rows': len(rows), 'skipped': skipped, 'metrics': metrics,
                    'all_background_reference': reference,
                    'positive_images_zero_tp': sum(r['tp'] == 0 for r in nz),
                    'buffer_fingerprint_stable': True, 'per_image': rows,
                }
                out_path.write_text(json.dumps(record, indent=1), encoding='utf-8')
                line = {
                    'run_name': run['run_name'], 'selector': selector, 'test_set': test_set,
                    'epoch': ck.get('epoch'), 'n_rows': len(rows),
                    'mIoU': metrics['mIoU_mean_per_image'], 'FB': metrics['FB-IoU_mean_per_image'],
                    'nz_mIoU': metrics['mIoU_positive_macro'], 'nz_FB': metrics['FB-IoU_positive_macro'],
                    'empty_image_FPR': metrics['empty_gt_image_FPR_percent'],
                    'ref_mIoU': reference['mIoU_percent'], 'ref_FB': reference['FB-IoU_percent'],
                    'result': str(out_path),
                }
                summary.append(line)
                print(json.dumps(line), flush=True)
            del student
            if device == 'cuda':
                torch.cuda.empty_cache()
    if manifests!={k:sha256(p) for k,p in TEST_MANIFESTS.items()}:
        raise RuntimeError("Manifest changed during evaluation")
    (out_root / '_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'OFFICIAL_TEST_EVAL_DONE rows={len(summary)}', flush=True)


if __name__ == '__main__':
    main()
