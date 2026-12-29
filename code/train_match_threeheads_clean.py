#!/usr/bin/env python3
"""
C14 clean control: three MatchHeads, independent val selection, full epoch retention.

  A privileged       : MatchHead(512,128) on concat([q, matched_support])
  B1 query-duplicate : MatchHead(512,128) on concat([q, q]) -- exact architecture match
  B2 query-only      : MatchHead(256,256) on q alone -- width-different sensitivity only

No test manifest is accepted. Every epoch saves each head plus optimizer/scheduler/RNG.
The primary checkpoint is selected by the pre-registered balanced-val rule, never test.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import v2

PROJ_DIR = os.path.abspath(os.environ.get("REPRO_PROJECT_DIR", "FSS-SAM3"))
MODEL_DIR = os.path.join(PROJ_DIR, "model")
for p in (MODEL_DIR, PROJ_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from sam3 import build_sam3_image_model
from data.dataset_manifest import ManifestEpisodeDataset


class MatchHead(nn.Module):
    def __init__(self, in_channels=512, hidden=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, 1, 1),
        )

    def forward(self, x):
        return self.conv(x)


def build_backbone_transform(canvas):
    return v2.Compose([
        v2.ToDtype(torch.uint8, scale=True),
        v2.Resize(size=(canvas, canvas)),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def extract_features(model, img_pil, device, transform):
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
        tensor = v2.functional.to_image(img_pil)
        tensor = transform(tensor).unsqueeze(0).to(device)
        out = model.backbone.forward_image(tensor)
        feat = out['backbone_fpn'][-1].squeeze(0).float()
    return feat


def compute_match_feat(s_feat, s_mask, q_feat, device):
    """Nearest-neighbour matched features -> (1, 2C, Hq, Wq). Identical to the paper."""
    s_mask_t = torch.from_numpy(np.asarray(s_mask).astype(np.float32)).to(device)
    s_mask_t = F.interpolate(
        s_mask_t.unsqueeze(0).unsqueeze(0),
        size=s_feat.shape[-2:], mode='bilinear', align_corners=False,
    ).squeeze()

    fg_mask = s_mask_t > 0.5
    if fg_mask.sum() < 1:
        fg_mask = s_mask_t > 0.1
    if fg_mask.sum() < 1:
        C, Hq, Wq = q_feat.shape
        return torch.zeros(1, 2 * C, Hq, Wq, device=device)

    C, Hq, Wq = q_feat.shape
    s_feat_fg = s_feat[:, fg_mask]
    q_flat = q_feat.view(C, -1)
    q_norm = F.normalize(q_flat, dim=0)
    s_norm = F.normalize(s_feat_fg, dim=0)
    sim = torch.mm(q_norm.T, s_norm)
    nn_idx = sim.argmax(dim=1)
    matched_s = s_feat_fg[:, nn_idx].view(C, Hq, Wq)
    return torch.cat([q_feat, matched_s], dim=0).unsqueeze(0)


def dice_loss(pred_logits, target, smooth=1.0):
    pred = torch.sigmoid(pred_logits).reshape(-1)
    tgt = target.reshape(-1).float()
    inter = (pred * tgt).sum()
    return 1 - (2.0 * inter + smooth) / (pred.sum() + tgt.sum() + smooth)


def segmentation_loss(pred_logits, target):
    n_pos = target.sum().clamp(min=1)
    n_neg = (1 - target).sum().clamp(min=1)
    pw = (n_neg / n_pos).clamp(max=10.0)
    bce = F.binary_cross_entropy_with_logits(pred_logits, target.float(), pos_weight=pw)
    return bce + dice_loss(pred_logits, target)


# ---------------------------------------------------------------------------
# caches
# ---------------------------------------------------------------------------
def episode_paths(ep):
    q = ep['query']
    s = ep['support'][0]['image'] if ep.get('support') else None
    qm = ep.get('mask')
    sm = ep['support'][0]['mask'] if ep.get('support') else None
    return q, qm, s, sm


def read_mask(path, shape):
    if path and Path(path).exists():
        return (np.asarray(Image.open(path).convert('L')) > 0).astype(np.uint8)
    return np.zeros(shape, dtype=np.uint8)


def build_cache(ds, model, dev, transform, limit, tag):
    eps = ds.episodes[:limit] if limit and limit > 0 else ds.episodes
    feats = {}
    masks = {}
    shapes = {}
    t0 = time.time()
    n = 0
    for ep in eps:
        q, qm, s, sm = episode_paths(ep)
        for pth in (q, s):
            if pth and pth not in feats:
                img = Image.open(pth).convert('RGB')
                shapes[pth] = (img.size[1], img.size[0])
                feats[pth] = extract_features(model, img, dev, transform)
                n += 1
                if n % 100 == 0:
                    print('  [%s] cached %d images  %.0fs' % (tag, n, time.time() - t0))
        if q not in masks:
            masks[q] = read_mask(qm, shapes[q])
        if s and s not in masks:
            masks[s] = read_mask(sm, shapes[s])
    print('  [%s] cache: %d images, %d masks, %.1fs'
          % (tag, len(feats), len(masks), time.time() - t0))
    return feats, masks, shapes


def iter_episodes(ds, limit):
    eps = ds.episodes[:limit] if limit and limit > 0 else ds.episodes
    for ep in eps:
        yield episode_paths(ep)


def gpu_gt(mask_np, dev):
    return torch.from_numpy(mask_np).float().unsqueeze(0).unsqueeze(0).to(dev)


def head_input(kind, matched, qf):
    if kind == 'privileged':
        return matched
    if kind == 'query_duplicate':
        return torch.cat([qf, qf], dim=0).unsqueeze(0)
    if kind == 'query_only':
        return qf.unsqueeze(0)
    raise ValueError(kind)


def head_config(kind):
    if kind == 'privileged':
        return {'in_channels': 512, 'hidden': 128, 'observable': 'support+query'}
    if kind == 'query_duplicate':
        return {'in_channels': 512, 'hidden': 128, 'observable': 'query_duplicate'}
    return {'in_channels': 256, 'hidden': 256, 'observable': 'query_only'}


def balanced_key(metrics, epoch):
    fpr = metrics['empty_image_FPR'] or 0.0
    feasible = (metrics['FB-IoU'] >= metrics['reference_FB-IoU'] and
                (metrics['empty_total'] == 0 or fpr <= 5.0))
    if feasible:
        return (1, metrics['nz_FB-IoU'], -fpr, metrics['FB-IoU'], -epoch)
    return (0, metrics['nz_FB-IoU'] - fpr, metrics['FB-IoU'], -epoch, 0.0)


@torch.no_grad()
def evaluate(heads, cache, shapes, val_eps, dev, limit, exact=False):
    feats, masks = cache[0], cache[1]
    for h in heads.values():
        h.eval()
    rows_by_head = {k: [] for k in heads}
    n = 0
    for idx, (q, qm, s, sm) in enumerate(val_eps):
        if n >= limit:
            break
        if q not in feats or s not in feats:
            raise RuntimeError(f'Missing validation features at episode {idx}; silent skip forbidden')
        sf, qf = feats[s], feats[q]
        mi = compute_match_feat(sf, masks[s], qf, dev)
        gt = gpu_gt(masks[q], dev)
        hw = (shapes[q][0], shapes[q][1])
        for k, h in heads.items():
            inp = head_input(k, mi, qf)
            logit = h(inp.float()).float()
            logit = F.interpolate(logit, size=hw, mode='bilinear', align_corners=False)
            pred = torch.sigmoid(logit).squeeze() > 0.5
            g = gt.squeeze() > 0.5
            tp = int((pred & g).sum())
            fp = int((pred & ~g).sum())
            fn = int((~pred & g).sum())
            tn = int((~pred & ~g).sum())
            union = tp + fp + fn
            bg_union = fp + fn + tn
            iou = (tp + 1e-7) / (union + 1e-7)
            bg_iou = (tn + 1e-7) / (bg_union + 1e-7)
            rows_by_head[k].append({
                'gt_fg_px': int(g.sum()), 'total_px': int(g.numel()),
                'pred_fg_px': int(pred.sum()), 'iou': iou,
                'fb_iou': (iou + bg_iou) / 2,
            })
        n += 1
    out = {}
    for k, rows in rows_by_head.items():
        pos = [r for r in rows if r['gt_fg_px'] > 0]
        empty = [r for r in rows if r['gt_fg_px'] == 0]
        ref_miou = [1.0 if r['gt_fg_px'] == 0 else 0.0 for r in rows]
        # Historic teacher proxy treats the background IoU as perfect on all images.
        ref_fb = [(v + 1.0) / 2 for v in ref_miou]
        if exact:
            ref_miou = [1e-7/(r["gt_fg_px"]+1e-7) for r in rows]
            ref_fb = [(v+(r["total_px"]-r["gt_fg_px"]+1e-7)/(r["total_px"]+1e-7))/2
                      for v,r in zip(ref_miou,rows)]
        out[k] = {
            'mIoU': float(np.mean([r['iou'] for r in rows]) * 100) if rows else 0.0,
            'FB-IoU': float(np.mean([r['fb_iou'] for r in rows]) * 100) if rows else 0.0,
            'nz_mIoU': float(np.mean([r['iou'] for r in pos]) * 100) if pos else 0.0,
            'nz_FB-IoU': float(np.mean([r['fb_iou'] for r in pos]) * 100) if pos else 0.0,
            'reference_mIoU': float(np.mean(ref_miou) * 100) if rows else 0.0,
            'reference_FB-IoU': float(np.mean(ref_fb) * 100) if rows else 0.0,
            'empty_total': len(empty),
            'empty_fired': sum(r['pred_fg_px'] > 0 for r in empty),
            'empty_image_FPR': (100.0 * sum(r['pred_fg_px'] > 0 for r in empty) / len(empty)) if empty else None,
            'n_eval': len(rows),
        }
    for h in heads.values():
        h.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact_background",action="store_true",help="New experiments only: use true all-background IoU")
    ap.add_argument('--train_manifest', required=True)
    ap.add_argument('--val_manifest', required=True)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight_decay', type=float, default=1e-4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--canvas_size', type=int, default=1008)
    ap.add_argument('--save_dir', required=True)
    ap.add_argument('--val_interval', type=int, default=4)
    ap.add_argument('--val_episodes', type=int, default=190)
    ap.add_argument('--log_interval', type=int, default=500)
    ap.add_argument('--max_train_episodes', type=int, default=0)
    ap.add_argument('--bpe_path', default=os.environ.get('REPRO_BPE', os.path.join(PROJ_DIR, 'sam3', 'assets', 'bpe_simple_vocab_16e6.txt.gz')))
    ap.add_argument('--sam3_ckpt', default='weights/sam3.pt')
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print('[1/5] backbone (frozen)')
    model = build_sam3_image_model(
        bpe_path=args.bpe_path, checkpoint_path=args.sam3_ckpt,
        load_from_HF=False, device=dev,
    ).to(dev).eval()
    for p in model.parameters():
        p.requires_grad = False

    print('[2/5] heads')
    heads = {'privileged': MatchHead(512, 128).to(dev),
             'query_duplicate': MatchHead(512, 128).to(dev),
             'query_only': MatchHead(256, 256).to(dev)}
    n_par = {k: sum(p.numel() for p in v.parameters()) for k, v in heads.items()}
    print('  privileged(512,128) = %d' % n_par['privileged'])
    print('  query_duplicate(512,128) = %d (exact architecture match)' % n_par['query_duplicate'])
    print('  query_only(256,256) = %d (+%d, %+.4f%%; sensitivity only)'
          % (n_par['query_only'], n_par['query_only'] - n_par['privileged'],
             100.0 * (n_par['query_only'] - n_par['privileged']) / n_par['privileged']))
    opts = {k: torch.optim.AdamW(v.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            for k, v in heads.items()}
    scheds = {k: torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=args.epochs, eta_min=1e-6)
              for k, o in opts.items()}

    print('[3/5] manifests')
    train_ds = ManifestEpisodeDataset(args.train_manifest)
    val_ds = ManifestEpisodeDataset(args.val_manifest)
    n_train = len(train_ds) if args.max_train_episodes <= 0 else min(args.max_train_episodes, len(train_ds))
    print('  train: %d episodes (using %d)' % (len(train_ds), n_train))
    print('  val:   %d episodes' % len(val_ds))

    print('[4/5] feature cache')
    transform = build_backbone_transform(args.canvas_size)
    cache = build_cache(train_ds, model, dev, transform, n_train, 'train')
    vcache = build_cache(val_ds, model, dev, transform, args.val_episodes, 'val')
    train_eps = list(iter_episodes(train_ds, n_train))
    val_eps = list(iter_episodes(val_ds, args.val_episodes))
    feats, masks = cache[0], cache[1]
    vfeats, vmasks = vcache[0], vcache[1]

    print('[5/5] training three heads in one pass')
    best = {}
    best_global = {k: float('-inf') for k in heads}
    history = []
    t_start = time.time()
    for ep in range(args.epochs):
        ep_loss = {k: 0.0 for k in heads}
        n_ok = 0
        t0 = time.time()
        for (q, qm, s, sm) in train_eps:
            if q not in feats or s not in feats:
                raise RuntimeError("Missing training features")
            qf, sf = feats[q], feats[s]
            mi = compute_match_feat(sf, masks[s], qf, dev)
            gt = gpu_gt(masks[q], dev)
            hw = (qf.shape[1], qf.shape[2])
            for k in heads:
                inp = head_input(k, mi, qf)
                o = opts[k]
                o.zero_grad(set_to_none=True)
                logit = heads[k](inp.float())
                logit = F.interpolate(logit, size=(gt.shape[-2], gt.shape[-1]),
                                      mode='bilinear', align_corners=False)
                loss = segmentation_loss(logit, gt)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(heads[k].parameters(), 1.0)
                o.step()
                ep_loss[k] += loss.item()
            n_ok += 1
            if n_ok % args.log_interval == 0:
                el = time.time() - t0
                print('  ep %d  %d/%d  lossA=%.4f lossB=%.4f  %.0f ms/ep  eta_ep=%.0f s'
                      % (ep + 1, n_ok, n_train, ep_loss['privileged'] / n_ok,
                         ep_loss['query_only'] / n_ok, el / n_ok * 1000,
                         el / n_ok * (n_train - n_ok)))
        for k in scheds:
            scheds[k].step()

        rec = {'epoch': ep + 1,
               'train_loss_priv': ep_loss['privileged'] / max(n_ok, 1),
               'train_loss_qdup': ep_loss['query_duplicate'] / max(n_ok, 1),
               'train_loss_qonly': ep_loss['query_only'] / max(n_ok, 1),
               'n': n_ok, 'sec': round(time.time() - t0, 1)}

        if (ep + 1) % args.val_interval == 0 or (ep + 1) == args.epochs:
            m = evaluate(heads, vcache, vcache[2] if len(vcache) > 2 else {},
                         val_eps, dev, args.val_episodes, exact=args.exact_background)
            rec['val'] = m
            for k in heads:
                key = balanced_key(m[k], ep + 1)
                if ep + 1 >= 5 and (k not in best or key > best[k]['key']):
                    best[k] = {'epoch': ep + 1, 'metrics': dict(m[k]),
                               'rule': 'balanced-val', 'key': key}
                    config = dict(head_config(k))
                    config.update({'epochs': args.epochs, 'lr': args.lr,
                                   'train_manifest': args.train_manifest,
                                   'val_manifest': args.val_manifest,
                                   'selection_rule': 'balanced-val'})
                    torch.save({'epoch': ep + 1, 'head_state': heads[k].state_dict(),
                                'metrics': m[k], 'n_params': n_par[k], 'config': config},
                               out_dir / ('best_match_%s.pt' % k))
                if ep + 1 >= 5 and m[k]['FB-IoU'] > best_global[k]:
                    best_global[k] = m[k]['FB-IoU']
                    config = dict(head_config(k))
                    config.update({'epochs': args.epochs, 'lr': args.lr,
                                   'train_manifest': args.train_manifest,
                                   'val_manifest': args.val_manifest,
                                   'selection_rule': 'original-global'})
                    torch.save({'epoch': ep + 1, 'head_state': heads[k].state_dict(),
                                'metrics': m[k], 'n_params': n_par[k], 'config': config},
                               out_dir / ('best_global_match_%s.pt' % k))
            print('  val FB priv/qdup/qonly = %.2f / %.2f / %.2f; nzFB = %.2f / %.2f / %.2f'
                  % (m['privileged']['FB-IoU'], m['query_duplicate']['FB-IoU'],
                     m['query_only']['FB-IoU'], m['privileged']['nz_FB-IoU'],
                     m['query_duplicate']['nz_FB-IoU'], m['query_only']['nz_FB-IoU']))
        else:
            print('  ep %d done lossA=%.4f lossB1=%.4f lossB2=%.4f (%.0fs)'
                  % (ep + 1, rec['train_loss_priv'], rec['train_loss_qdup'],
                     rec['train_loss_qonly'], rec['sec']))
        history.append(rec)

        rng_state = {'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
                     'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
        for k in heads:
            config = dict(head_config(k))
            config.update({'epochs': args.epochs, 'lr': args.lr,
                           'train_manifest': args.train_manifest,
                           'val_manifest': args.val_manifest})
            torch.save({'epoch': ep + 1, 'head_state': heads[k].state_dict(),
                        'metrics': rec.get('val', {}).get(k), 'n_params': n_par[k],
                        'config': config}, out_dir / ('epoch_%02d_match_%s.pt' % (ep + 1, k)))
        torch.save({'epoch': ep + 1,
                    'optimizer_states': {k: opts[k].state_dict() for k in heads},
                    'scheduler_states': {k: scheds[k].state_dict() for k in heads},
                    'rng_state': rng_state, 'history': history},
                   out_dir / ('epoch_%02d_training_state.pt' % (ep + 1)))

    for k in heads:
        torch.save({'epoch': args.epochs, 'head_state': heads[k].state_dict(),
                    'n_params': n_par[k], 'final_epoch': True, 'config': head_config(k)},
                   out_dir / ('final_match_%s.pt' % k))

    summary = {'exact_background': args.exact_background, 'train_manifest': args.train_manifest, 'val_manifest': args.val_manifest,
               'official_test_used': False, 'epochs': args.epochs, 'lr': args.lr, 'seed': args.seed,
               'canvas': args.canvas_size, 'n_params': n_par,
               'param_parity_pct': 100.0 * (n_par['query_only'] - n_par['privileged']) / n_par['privileged'],
               'query_duplicate_param_diff': n_par['query_duplicate'] - n_par['privileged'],
               'n_unique_images': len(feats), 'n_train_episodes': n_ok,
               'best_balanced': best, 'best_global_FB': best_global,
               'total_sec': round(time.time() - t_start, 1), 'history': history}
    (out_dir / 'train_threeheads_summary.json').write_text(json.dumps(summary, indent=2))
    print('\nDONE %.2f h' % (summary['total_sec'] / 3600))
    for k in heads:
        print(' best %s: %s' % (k, json.dumps(best.get(k))))


if __name__ == '__main__':
    main()
