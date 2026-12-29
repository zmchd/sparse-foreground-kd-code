"""Query-only segmentation student with optional teacher supervision."""

import os
import sys
import json
import time
import random
import hashlib
import argparse
import importlib.util
from pathlib import Path
import numpy as np
from tqdm import tqdm

import torch
from runtime_safety import TensorByteCache, atomic_torch_save
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import v2
from PIL import Image

current_dir = os.path.dirname(os.path.abspath(__file__))
distill_dir = os.path.abspath(os.path.join(current_dir, ".."))
model_dir = os.path.abspath(os.path.join(current_dir, "..", ".."))
project_dir = os.path.abspath(os.path.join(current_dir, "..", ".."))
for p in [model_dir, project_dir, distill_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

sys.path.insert(0, project_dir)

from sam3 import build_sam3_image_model
from data.dataset_plantseg import PlantSegFSSDataset
try:
    from data.dataset_manifest import ManifestEpisodeDataset
except (ModuleNotFoundError, ImportError):
    # A legacy checkout can shadow this project on sys.path. Load the
    # manifest adapter from the active project root in that case.
    _manifest_spec = importlib.util.spec_from_file_location(
        "active_dataset_manifest", os.path.join(project_dir, "data", "dataset_manifest.py"))
    if _manifest_spec is None or _manifest_spec.loader is None:
        raise
    _manifest_mod = importlib.util.module_from_spec(_manifest_spec)
    _manifest_spec.loader.exec_module(_manifest_mod)
    ManifestEpisodeDataset = _manifest_mod.ManifestEpisodeDataset
# protocol_v2: the KL is shared by every arm that evaluates a KD loss, so
# the fixed implementation lives in its own module and this trainer is
# pinned to it by name.  Nothing else about the model, the schedule, the
# data or the evaluation differs from protocol_v1.
from distillation.kd_loss_v2 import DistillationLoss

# Stamped into args below, so it reaches every checkpoint's config and the
# run log's config.  Completion is version-aware: a v1-finished run must not
# be able to satisfy a v2 task.
PROTOCOL_VERSION = 'v3_clean'

from distillation.student_wrapper import YOLOSegStudent

# MVTecFSSDataset / ISICFSSDataset loaded lazily to avoid namespace import issues
def _lazy_load(filename, classname):
    import importlib.util
    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "data", filename)
    spec = importlib.util.spec_from_file_location(filename[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, classname)

def _get_mvtec_dataset():
    return _lazy_load("dataset_mvtec.py", "MVTecFSSDataset")

def _get_isic_dataset():
    return _lazy_load("dataset_isic.py", "ISICFSSDataset")


# ============================================================================
# Match Head (same as train_fss_baselines.py)
# ============================================================================

class MatchHead(nn.Module):
    def __init__(self, in_channels=512, hidden=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, 1, 1),
        )

    def forward(self, concat_feat):
        return self.conv(concat_feat)


# ============================================================================
# Feature extraction + matching
# ============================================================================

backbone_transform = v2.Compose([
    v2.ToDtype(torch.uint8, scale=True),
    v2.Resize(size=(1008, 1008)),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])


def extract_features(model, img_pil, device, canvas_size=1008):
    """Extract SAM3 backbone FPN features for a single image."""
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
        tensor = v2.functional.to_image(img_pil)
        tensor = backbone_transform(tensor).unsqueeze(0).to(device)
        out = model.backbone.forward_image(tensor)
        feat = out['backbone_fpn'][-1].squeeze(0).float()  # [C, H, W]
    return feat, out


def compute_match_feat(s_feat, s_mask, q_feat, device):
    """Nearest-neighbor matched features → (1, 2C, Hq, Wq)."""
    s_mask_t = torch.from_numpy(s_mask.astype(np.float32)).to(device)
    s_mask_t = F.interpolate(
        s_mask_t.unsqueeze(0).unsqueeze(0),
        size=s_feat.shape[-2:], mode='bilinear', align_corners=False
    ).squeeze()

    fg_mask = s_mask_t > 0.5
    if fg_mask.sum() < 1:
        fg_mask = s_mask_t > 0.1
    if fg_mask.sum() < 1:
        C, Hq, Wq = q_feat.shape
        return torch.zeros(1, 2*C, Hq, Wq, device=device)

    C, Hq, Wq = q_feat.shape
    s_feat_fg = s_feat[:, fg_mask]
    q_flat = q_feat.view(C, -1)
    q_norm = F.normalize(q_flat, dim=0)
    s_norm = F.normalize(s_feat_fg, dim=0)

    sim = torch.mm(q_norm.T, s_norm)
    nn_idx = sim.argmax(dim=1)
    matched_s = s_feat_fg[:, nn_idx].view(C, Hq, Wq)

    return torch.cat([q_feat, matched_s], dim=0).unsqueeze(0)


# ============================================================================
# Loss functions
# ============================================================================

def dice_loss(pred_logits, target, smooth=1.0):
    pred = torch.sigmoid(pred_logits)
    pred_flat = pred.reshape(-1)
    tgt_flat = target.reshape(-1).float()
    intersection = (pred_flat * tgt_flat).sum()
    return 1 - (2.0 * intersection + smooth) / (pred_flat.sum() + tgt_flat.sum() + smooth)


def focal_loss(pred_logits, target, alpha=0.25, gamma=2.0):
    """Focal loss for extreme class imbalance."""
    bce = F.binary_cross_entropy_with_logits(pred_logits, target.float(), reduction='none')
    pred_prob = torch.sigmoid(pred_logits)
    p_t = target.float() * pred_prob + (1 - target.float()) * (1 - pred_prob)
    alpha_t = target.float() * alpha + (1 - target.float()) * (1 - alpha)
    loss = alpha_t * (1 - p_t) ** gamma * bce
    return loss.mean()


def segmentation_loss(pred_logits, target):
    bce = F.binary_cross_entropy_with_logits(pred_logits, target.float())
    dice = dice_loss(pred_logits, target)
    return bce + dice


# ============================================================================
# Student input preparation
# ============================================================================

def prepare_student_input(target_data, student_size, device):
    img = target_data['image']
    mask = target_data.get('mask')

    transform = v2.Compose([
        v2.ToDtype(torch.uint8, scale=True),
        v2.Resize(size=(student_size, student_size)),
        v2.ToDtype(torch.float32, scale=True),
    ])
    img_tensor = v2.functional.to_image(img)
    img_tensor = transform(img_tensor).unsqueeze(0)

    if mask is not None:
        if mask.max() > 1:
            mask = mask / 255.0
        gt_mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    else:
        gt_mask = torch.zeros(1, 1, img.size[1], img.size[0])

    return img_tensor, gt_mask, (img.size[1], img.size[0])


# ============================================================================
# Validation
# ============================================================================

@torch.no_grad()
def validate(student, dataset, device, max_episodes=500):
    student.eval()
    losses = []
    n = min(max_episodes, len(dataset))

    for i in range(n):
        try:
            _, target_datas, _, _ = dataset[i]
            target_data = target_datas[0]

            img_tensor, gt_mask, orig_size = prepare_student_input(
                target_data, student.input_size, device,
            )
            img_tensor = img_tensor.to(device)
            gt_mask = gt_mask.to(device)

            logits, _ = student(img_tensor)
            if logits is None:
                raise RuntimeError("No logits for evaluation episode")

            gt_mask_lowres = F.interpolate(
                gt_mask, size=logits.shape[-2:], mode='nearest',
            )
            loss = segmentation_loss(logits, gt_mask_lowres)
            losses.append(loss.item())
        except Exception as exc:
            raise RuntimeError(f'Evaluation episode {i} failed; silent skipping is forbidden in v3_clean') from exc

    student.train()
    return np.mean(losses) if losses else float('nan')


@torch.no_grad()
def eval_miou(student, dataset, device, max_episodes=500):
    """Compute mIoU and FB-IoU on dataset (matches eval_student.py logic).

    Reports both all-image metrics and metrics on non-zero-GT images only.
    The non-zero-GT metrics measure disease detection accuracy without being
    dominated by ~96.4% zero-GT images (plant disease few-shot setting).
    """
    student.eval()
    ious = []
    fb_ious = []
    nz_ious = []       # non-zero GT only
    nz_fb_ious = []    # non-zero GT only
    empty_total = 0
    empty_fired = 0

    n = min(max_episodes, len(dataset))
    for i in range(n):
        try:
            _, target_datas, _, _ = dataset[i]
            target_data = target_datas[0]

            img_tensor, gt_mask, orig_size = prepare_student_input(
                target_data, student.input_size, device,
            )
            img_tensor = img_tensor.to(device)
            gt_mask = gt_mask.to(device)

            logits, _ = student(img_tensor)
            if logits is None:
                raise RuntimeError("No logits for evaluation episode")

            # Resize to original resolution for proper IoU
            logits_resized = F.interpolate(
                logits, size=orig_size, mode='bilinear', align_corners=False,
            ).squeeze().cpu()
            gt_mask_cpu = gt_mask.squeeze().cpu()

            pred_bin = (torch.sigmoid(logits_resized) > 0.5).float()
            target_bin = (gt_mask_cpu > 0.5).float()
            has_gt = target_bin.sum() > 0
            if not has_gt:
                empty_total += 1
                if pred_bin.sum() > 0:
                    empty_fired += 1

            intersection = (pred_bin * target_bin).sum().item()
            union = (pred_bin + target_bin).sum().item() - intersection

            smooth = 1e-7
            iou = (intersection + smooth) / (union + smooth)
            ious.append(iou)
            if has_gt:
                nz_ious.append(iou)

            # FB-IoU
            bg_pred = 1 - pred_bin
            bg_target = 1 - target_bin
            inter_bg = (bg_pred * bg_target).sum().item()
            union_bg = bg_pred.sum().item() + bg_target.sum().item() - inter_bg
            bg_iou = (inter_bg + smooth) / (union_bg + smooth)
            fb_iou = (iou + bg_iou) / 2
            fb_ious.append(fb_iou)
            if has_gt:
                nz_fb_ious.append(fb_iou)
        except Exception as exc:
            raise RuntimeError(f'Evaluation episode {i} failed; silent skipping is forbidden in v3_clean') from exc

    student.train()
    return {
        'mIoU': np.mean(ious) * 100 if ious else 0.0,
        'FB-IoU': np.mean(fb_ious) * 100 if fb_ious else 0.0,
        'nz_mIoU': np.mean(nz_ious) * 100 if nz_ious else 0.0,
        'nz_FB-IoU': np.mean(nz_fb_ious) * 100 if nz_fb_ious else 0.0,
        'nz_count': len(nz_ious),
        'n_eval': len(ious),
        'empty_total': empty_total,
        'empty_fired': empty_fired,
        'empty_image_FPR': (100.0 * empty_fired / empty_total) if empty_total else None,
    }


# ============================================================================
# Main
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description='KD: Match-Teacher → YOLO11n-seg')
    parser.add_argument('--data_root', type=str, default=None)
    parser.add_argument('--train_manifest', type=str, default=None,
                        help='Frozen episode manifest for training (paired with --val_manifest)')
    parser.add_argument('--val_manifest', type=str, default=None,
                        help='Frozen episode manifest for validation/model selection')
    parser.add_argument('--test_manifest', type=str, default=None,
                        help='Untouched frozen episode manifest for final scoring')
    parser.add_argument('--match_ckpt', type=str, required=True)
    # C14 (additive, default off == byte-identical behaviour to train_kd_match_v2.py):
    # feed the teacher head q_feat alone, i.e. a teacher that observes only the query.
    parser.add_argument('--teacher_query_only', action='store_true',
                        help='Teacher sees only the query features (no support matching).')
    parser.add_argument('--teacher_query_duplicate', action='store_true',
                        help='C14 primary control: concat([q_feat, q_feat]) with unchanged 512/128 head.')
    parser.add_argument('--episode_seed', type=int, default=None,
                        help='Independent seed for episode order/augmentation; defaults to --seed.')
    parser.add_argument('--sam3_ckpt', type=str, default=None,
                        help='Explicit SAM3 teacher checkpoint (avoids implicit downloads)')
    parser.add_argument('--student_size', type=str, default='n')
    parser.add_argument('--yolo_version', type=int, default=11, help='YOLO version: 11 or 26')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--accum_steps', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--k_shot', type=int, default=1,
                        help='Number of support images used by the episodic teacher; '
                             'the deployed student remains query-only')
    parser.add_argument('--canvas_size', type=int, default=1008)
    parser.add_argument('--feature_weight', type=float, default=0.1)
    parser.add_argument('--relation_weight', type=float, default=0.05)
    parser.add_argument('--logit_temperature', type=float, default=4.0)
    parser.add_argument('--gt_weight', type=float, default=1.0)
    parser.add_argument('--max_train_episodes', type=int, default=4000)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--save_dir', type=str, default='../checkpoints/kd')
    parser.add_argument('--log_interval', type=int, default=20)
    parser.add_argument('--val_interval', type=int, default=1)
    parser.add_argument('--val_episodes', type=int, default=500)
    parser.add_argument('--run_name', type=str, default=None)
    parser.add_argument('--match_student_init',action='store_true',
                        help='New experiments only: reseed before student construction and fresh episode loop')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint path')
    parser.add_argument('--allow_unpinned_resume', action='store_true',
                        help='Allow trusted legacy checkpoints or unresolved input hashes when resuming. '
                             'Training arguments and any recorded hashes must still match.')
    parser.add_argument('--student_init_ckpt', type=str, default=None,
                        help='Optional prior student checkpoint used only for initialization')
    parser.add_argument('--teacher_cache_dir', type=str, default=None,
                        help='Optional CPU feature cache shared across prevalence runs')
    parser.add_argument('--teacher_cache_ram_mb', type=int, default=512,
                        help='Maximum retained CPU teacher tensor cache per worker')
    parser.add_argument('--teacher_preresize_cache', action='store_true',
                        help='Cache teacher FPN levels already resized to the student '
                             'grid; reads the ~2.5 MiB feature-only entry instead of '
                             'the ~55.7 MiB full payload')
    # Ablation flags
    parser.add_argument('--no_logit_kd', action='store_true', help='Disable Logit KD loss')
    parser.add_argument('--no_feature_kd', action='store_true', help='Disable Feature KD loss')
    parser.add_argument('--no_relation_kd', action='store_true', help='Disable Relation KD loss')
    parser.add_argument('--no_kd', action='store_true', help='Disable ALL KD losses (GT-only baseline)')
    # protocol_v2 verification only.  Records the KD path's gradient
    # magnitude, the effective coefficient (w/scale) and the parameter
    # movement per epoch, so 'the student received a sane signal' is
    # measured rather than assumed.  Off by default: production runs pay
    # nothing for it.
    parser.add_argument('--diag_optics', action='store_true',
                        help='record KD gradient and parameter-update optics (verification only)')
    parser.add_argument('--review_kd', action='store_true',
                        help='Enable ReviewKD: cross-level feature review baseline (Chen et al. CVPR 2021)')
    parser.add_argument('--mgd_kd', action='store_true',
                        help='Enable MGD: masked generative distillation baseline (Yang et al. ECCV 2022)')
    parser.add_argument('--attention_kd', action='store_true',
                        help='Enable Attention Map KD: spatial activation alignment')
    parser.add_argument('--adaptive_kd', action='store_true',
                        help='Enable uncertainty-based adaptive KD loss weighting '
                             '(learns log-variances for Logit/Feature/Relation KD)')
    parser.add_argument('--adaptive_stable', action='store_true',
                        help='Use running-loss normalization, bounded log-variance, and clipped adaptive weights')
    parser.add_argument('--adaptive_ema_decay', type=float, default=0.99)
    parser.add_argument('--adaptive_logvar_min', type=float, default=-3.0)
    parser.add_argument('--adaptive_logvar_max', type=float, default=3.0)
    parser.add_argument('--adaptive_weight_min', type=float, default=1e-3)
    parser.add_argument('--adaptive_weight_max', type=float, default=20.0)
    parser.add_argument('--adaptive_regularizer', type=float, default=0.01)
    parser.add_argument('--gradnorm', action='store_true',
                        help='Enable GradNorm-based adaptive KD loss weighting '
                             '(Chen et al. ICML 2018)')
    parser.add_argument('--kd_lambda', type=float, default=1.0,
                        help='KD conservatism multiplier (1.0=full KD, 0.0=GT only). '
                             'Lower values reduce teacher influence, yielding less conservative predictions.')
    # Head architecture override
    parser.add_argument('--head_hidden', type=int, default=None, help='Override SegDecoderHead hidden channels (default: 64 for v11, 128 for v26)')
    parser.add_argument('--no_head_refine', action='store_true', help='Disable upsample_refine in SegDecoderHead (force refine=False)')
    parser.add_argument('--weight_path', type=str, default=None, help='Path to YOLO .pt weights file (skips download)')
    parser.add_argument('--no_pretrained', action='store_true', help='Use random init instead of pretrained weights')
    parser.add_argument('--dataset', type=str, default='plantseg',
                        choices=['plantseg', 'mvtec', 'isic', 'ksdd2'],
                        help='Dataset to use: plantseg / mvtec / isic / ksdd2')
    parser.add_argument('--zero_gt_ratio', type=float, default=0.7,
                        help='Target zero-GT ratio for MVTec episodes (default 0.7)')
    parser.add_argument('--unfreeze_backbone', action='store_true', help='Train backbone+neck (not just adapters+seg_head)')
    parser.add_argument('--min_ckpt_epoch', type=int, default=5,
                        help='Epoch before which best checkpoint is NOT saved (avoids '
                             'selecting the silent epoch-1 model on zero-GT-dominated datasets)')
    return parser.parse_args()


RESUME_RUNTIME_OPTIONS = {'resume', 'save_dir', 'log_interval', 'allow_unpinned_resume'}


def load_resume_checkpoint(args):
    if not args.resume:
        return None
    # Check the recipe before allocating teacher, student or optimiser state.
    checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
    required = {'epoch', 'optimizer', 'scheduler', 'rng_state', 'log_data', 'student_state',
                'kd_loss_state', 'config', 'initial_trainable_sha256'}
    if not required.issubset(checkpoint):
        raise ValueError('Use an epoch or latest checkpoint with complete state')
    saved = dict(checkpoint['config'])
    saved.setdefault('match_student_init', False)
    current = vars(args)
    fields = (saved.keys() | current.keys()) - RESUME_RUNTIME_OPTIONS
    changed = sorted(key for key in fields
                     if key not in saved or key not in current or saved[key] != current[key])
    if changed:
        raise ValueError('Resume training arguments differ: ' + ', '.join(changed))
    return checkpoint


def resolve_teacher_assets(args):
    if args.no_kd:
        return None, None
    bpe_path = os.path.join(project_dir, 'sam3', 'sam3', 'assets', 'bpe_simple_vocab_16e6.txt.gz')
    if not os.path.exists(bpe_path):
        bpe_path = './sam3/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz'
    if not os.path.exists(bpe_path):
        bpe_path = os.environ.get('REPRO_BPE', os.path.join(project_dir, 'sam3', 'assets',
                                                         'bpe_simple_vocab_16e6.txt.gz'))
    checkpoint = args.sam3_ckpt or os.path.join(project_dir, '..', 'sam3_weights', 'sam3.pt')
    if args.sam3_ckpt and not os.path.isfile(checkpoint):
        raise FileNotFoundError(f'--sam3_ckpt does not exist: {checkpoint}')
    if not os.path.exists(checkpoint):
        checkpoint = 'weights/sam3.pt'
    if not os.path.exists(checkpoint):
        checkpoint = os.environ.get('REPRO_SAM3_CKPT', 'weights/sam3.pt')
    return checkpoint, bpe_path


def hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def bind_resume_inputs(args, data_root, teacher_checkpoint, bpe_path, resume_checkpoint):
    """Bind the manifests and actual local model inputs used by this run."""
    inputs = {
        'train_manifest': args.train_manifest,
        'val_manifest': args.val_manifest,
    }
    if args.student_init_ckpt:
        inputs['student_init_ckpt'] = args.student_init_ckpt
    if args.weight_path or not args.no_pretrained:
        inputs['weight_path'] = args.weight_path
    if not args.no_kd:
        inputs.update(match_ckpt=args.match_ckpt, sam3_ckpt=teacher_checkpoint, bpe=bpe_path)

    saved = resume_checkpoint.get('resume_inputs') if resume_checkpoint is not None else None
    if resume_checkpoint is not None and saved is None and not args.allow_unpinned_resume:
        raise ValueError('Resume checkpoint has no input hashes. Use --allow_unpinned_resume only '
                         'after verifying the legacy inputs independently.')

    data_root = str(Path(data_root).resolve())
    if saved is not None and data_root != saved['data_root']:
        raise ValueError('Resume data root changed')

    hashes = {}
    unpinned = []
    for label, path in inputs.items():
        recorded = saved['sha256'].get(label) if saved is not None else None
        if path and Path(path).is_file():
            hashes[label] = hash_file(path)
        else:
            unpinned.append(label)
        if recorded is not None and recorded != hashes.get(label):
            raise ValueError(f'Resume input changed: {label}')
    # A pin present in the old checkpoint must not silently disappear.
    if saved is not None and saved['sha256'].keys() - hashes.keys():
        raise ValueError('Resume inputs no longer cover the recorded hashes')

    if resume_checkpoint is not None:
        missing_proof = set(unpinned)
        if saved is not None:
            missing_proof.update(saved['unpinned'])
            missing_proof.update(hashes.keys() - saved['sha256'].keys())
        if missing_proof and not args.allow_unpinned_resume:
            raise ValueError('Resume inputs lack verifiable hashes: ' + ', '.join(sorted(missing_proof)))
        if saved is None or missing_proof:
            print('WARNING: Resuming with unverified legacy inputs by explicit request.', flush=True)
    return {'data_root': data_root, 'sha256': hashes, 'unpinned': sorted(unpinned)}


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    args = parse_args()
    args.protocol_version = PROTOCOL_VERSION
    if args.test_manifest:
        raise ValueError('v3_clean forbids --test_manifest during training; final scoring is external.')
    if args.teacher_query_only and args.teacher_query_duplicate:
        raise ValueError('Choose at most one teacher input ablation.')
    if args.episode_seed is None:
        args.episode_seed = args.seed

    setup_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    data_root = args.data_root or os.environ.get(
        'PLANTSEG_DATA_ROOT',
        'data/plantseg',
    )
    resume_checkpoint = load_resume_checkpoint(args)
    teacher_checkpoint, bpe_path = resolve_teacher_assets(args)
    resume_inputs = bind_resume_inputs(args, data_root, teacher_checkpoint, bpe_path, resume_checkpoint)

    run_name = args.run_name or (
        f"kd_match_yolo{args.yolo_version}{args.student_size}"
        f"_fw{args.feature_weight}_rw{args.relation_weight}"
        f"_tau{args.logit_temperature}_lr{args.lr}"
    )

    # Ablation tag
    ablation_tags = []
    if args.no_kd:
        ablation_tags.append('nokd')
    else:
        if args.no_logit_kd:
            ablation_tags.append('nologit')
        if args.no_feature_kd:
            ablation_tags.append('nofeat')
        if args.no_relation_kd:
            ablation_tags.append('norel')
    if args.adaptive_stable:
        ablation_tags.append('stable')
    if ablation_tags and not args.run_name:
        run_name += '_' + '_'.join(ablation_tags)

    print("=" * 60)
    print(f" KD: Match-Teacher → YOLO{args.yolo_version}{args.student_size}-seg")
    print("=" * 60)
    print(f" Run:         {run_name}")
    print(f" Dataset:     {args.dataset}")
    print(f" Match ckpt:  {args.match_ckpt}")
    print(f" Data:        {data_root}")
    print(f" Device:      {device}")
    print(f" LR:          {args.lr}")
    print(f" Epochs:      {args.epochs}")
    print(f" Min ckpt ep: {args.min_ckpt_epoch}")
    print(f" GT weight:   {args.gt_weight}")
    print(f" Feat weight: {args.feature_weight}")
    print(f" Rel weight:  {args.relation_weight}")
    print(f" Tau:         {args.logit_temperature}")
    if args.adaptive_kd:
        print(f" ** Adaptive KD: uncertainty-based dynamic loss weighting **")
        print(f" KD lambda:   {args.kd_lambda}")
        if args.adaptive_stable:
            print(f" ** Stabilized adaptive KD: EMA normalization, bounded log-variance, clipped weights **")
    if args.gradnorm:
        print(f" ** GradNorm KD: gradient-norm-balanced loss weighting (Chen et al. ICML 2018) **")
    if args.review_kd:
        print(f" ** Baseline: ReviewKD (cross-level feature review) **")
    if args.mgd_kd:
        print(f" ** Baseline: MGD (masked generative distillation) **")
    if args.no_kd:
        print(f" ** No-KD mode: GT supervision only **")
    else:
        disabled = []
        if args.no_logit_kd:
            disabled.append('LogitKD')
        if args.no_feature_kd:
            disabled.append('FeatureKD')
        if args.no_relation_kd:
            disabled.append('RelationKD')
        if disabled:
            print(f" ** Ablation: disabled {', '.join(disabled)} **")
        else:
            print(f" Full KD: Logit + Feature + Relation")
    print("=" * 60)

    # ---- Load Teacher: SAM3 (frozen) + MatchHead (frozen) ----
    # A No-KD baseline does not need the teacher at all.  Skipping this 3.3 GB
    # load also makes the controlled baseline affordable while retaining the
    # exact same student graph and optimizer protocol.
    print("\n[1/4] Loading Teacher (SAM3 + MatchHead)...")
    model = None
    match_head = None
    if args.no_kd:
        print("  No-KD baseline: teacher load and teacher forward skipped")
    else:
        model = build_sam3_image_model(
            bpe_path=bpe_path, checkpoint_path=teacher_checkpoint,
            load_from_HF=(not os.path.exists(teacher_checkpoint)), device=device,
        )
        model.eval()
        for param in model.parameters():
            param.requires_grad = False

        # Load MatchHead
        match_ckpt = torch.load(args.match_ckpt, map_location=device, weights_only=False)
        # C14 (additive): the C14 teachers store their width in the checkpoint, and
        # the query-only teacher is 256->256 while the privileged one stays 512->128.
        # Defaults reproduce the original 512/128 head exactly.
        _cfg = match_ckpt.get('config', {}) or {}
        match_head = MatchHead(in_channels=int(_cfg.get('in_channels', 512)),
                               hidden=int(_cfg.get('hidden', 128))).to(device)
        match_head.load_state_dict(match_ckpt['head_state'])
        match_head.eval()
        for param in match_head.parameters():
            param.requires_grad = False

        print(f"  Match head loaded from epoch {match_ckpt.get('epoch', '?')}")
        print(f"  Teacher params: SAM3 (~90M frozen) + MatchHead ({match_ckpt.get('n_params', 590081):,} frozen)")

    # ---- Load Student ----
    print(f"\n[2/4] Loading Student (YOLO{args.yolo_version}{args.student_size}-seg + SegDecoderHead)...")
    head_refine = False if args.no_head_refine else None
    head_hidden = args.head_hidden
    # If refine is explicitly disabled but hidden not set, default to 64 (old architecture)
    if head_refine is False and head_hidden is None:
        head_hidden = 64
    if args.match_student_init:
        setup_seed(args.seed)
    student = YOLOSegStudent(model_size=args.student_size,
                             pretrained=not args.no_pretrained and args.weight_path is None,
                             yolo_version=args.yolo_version,
                             weight_path=args.weight_path,
                             head_hidden=head_hidden, head_refine=head_refine).to(device)

    if args.student_init_ckpt:
        init_ckpt = torch.load(args.student_init_ckpt, map_location='cpu', weights_only=False)
        init_state = init_ckpt.get('student_state', init_ckpt)
        missing, unexpected = student.load_state_dict(init_state, strict=False)
        print(f"  Student initialization: {args.student_init_ckpt} "
              f"(missing={len(missing)}, unexpected={len(unexpected)})")

    # Freeze YOLO backbone+neck, only train adapters + seg_head
    # NOTE: Ultralytics YOLO.load sets all params to requires_grad=False,
    # so we must explicitly re-enable them when unfreezing.
    if args.unfreeze_backbone:
        for param in student.detect_model.parameters():
            param.requires_grad = True
    else:
        for param in student.detect_model.parameters():
            param.requires_grad = False
    trainable_params = [p for p in student.parameters() if p.requires_grad]
    student.train()

    _init_hasher = hashlib.sha256()
    for _name, _param in student.named_parameters():
        if _param.requires_grad:
            _init_hasher.update(_name.encode('utf-8'))
            _init_hasher.update(_param.detach().cpu().contiguous().numpy().tobytes())
    initial_trainable_sha256 = _init_hasher.hexdigest()
    print(f'  Initial trainable weights SHA256: {initial_trainable_sha256}')

    total_s = sum(p.numel() for p in trainable_params)
    total_all = sum(p.numel() for p in student.parameters())
    frozen_str = "unfrozen" if args.unfreeze_backbone else "frozen"
    print(f"  Trainable: {total_s/1e3:.1f}K / {total_all/1e6:.1f}M total (backbone {frozen_str})")

    # Teacher features are deterministic for an image and are shared by all
    # prevalence levels and seeds.  Keeping them as CPU float16 tensors avoids
    # repeating the expensive SAM3 forward pass on every epoch.  The cache is
    # optional so historical runs retain their original behaviour.
    teacher_cache_dir = None
    teacher_feat_cache_dir = None
    teacher_preresize_dir = None
    teacher_cache_mem = TensorByteCache(args.teacher_cache_ram_mb * 1024 * 1024)
    if args.teacher_cache_dir and not args.no_kd:
        teacher_cache_dir = os.path.abspath(args.teacher_cache_dir)
        # Support images are used only for nearest-neighbour matching and need
        # the final SAM feature map, not the complete multi-scale FPN.  Keep a
        # separate compact cache so a support lookup does not deserialize the
        # roughly 56 MiB query payload over the WSL 9P filesystem.
        teacher_feat_cache_dir = os.path.join(teacher_cache_dir, 'feat_only')
        os.makedirs(teacher_cache_dir, exist_ok=True)
        os.makedirs(teacher_feat_cache_dir, exist_ok=True)
        print(f"  Teacher feature cache: {teacher_cache_dir}; RAM limit={args.teacher_cache_ram_mb} MiB")
        print(f"  Support feature-only cache: {teacher_feat_cache_dir}")
        if args.teacher_preresize_cache:
            # Query FPN levels are only ever consumed after being resized to the
            # student grid, so the full-resolution levels are read every step to
            # produce a much smaller aligned tensor.  Cache the aligned tensor.
            # Generated lazily, in this process, on the GPU: computing the resize
            # on CPU is NOT bit-equivalent (FORENSIC_preresize_equivalence.md).
            teacher_preresize_dir = os.path.join(teacher_cache_dir, 'preresized')
            os.makedirs(teacher_preresize_dir, exist_ok=True)
            print(f"  Pre-resized query FPN cache: {teacher_preresize_dir}")

    def teacher_features(image_data, need_fpn=True):
        key = str(image_data.get('path') or image_data.get('name'))
        if teacher_cache_dir is None:
            return extract_features(model, image_data['image'], device, args.canvas_size)
        cache_name = hashlib.sha256(key.encode('utf-8')).hexdigest() + '.pt'
        cache_path = os.path.join(teacher_cache_dir, cache_name)
        # Support matching needs only `feat`; query feature KD needs the full
        # payload.  Separate memory keys prevent a compact support entry from
        # accidentally satisfying a later query request without its FPN.
        mem_key = key if need_fpn else 'feat_only:' + key
        feat_cache_path = (os.path.join(teacher_feat_cache_dir, cache_name)
                           if teacher_feat_cache_dir is not None else None)
        payload = teacher_cache_mem.get(mem_key)
        if payload is None:
            if not need_fpn and feat_cache_path is not None and os.path.exists(feat_cache_path):
                payload = torch.load(feat_cache_path, map_location='cpu', weights_only=False)
            elif os.path.exists(cache_path):
                full_payload = torch.load(cache_path, map_location='cpu', weights_only=False)
                if need_fpn:
                    payload = full_payload
                else:
                    payload = {'key': key, 'feat': full_payload['feat'].clone()}
                    if feat_cache_path is not None:
                        atomic_torch_save(payload, feat_cache_path)
            else:
                feat, out = extract_features(model, image_data['image'], device, args.canvas_size)
                raw_fpn = out.get('backbone_fpn', [])
                full_payload = {
                    'key': key,
                    'feat': feat.detach().cpu().half(),
                    'fpn': [f.detach().cpu().half() for f in raw_fpn],
                }
                atomic_torch_save(full_payload, cache_path)
                if need_fpn:
                    payload = full_payload
                else:
                    payload = {'key': key, 'feat': full_payload['feat'].clone()}
                    if feat_cache_path is not None:
                        atomic_torch_save(payload, feat_cache_path)
            teacher_cache_mem.put(mem_key, payload)
        feat = payload['feat'].float().to(device)
        if not need_fpn:
            return feat, {'backbone_fpn': []}
        fpn = [f.float().to(device) for f in payload.get('fpn', [])]
        if not fpn:
            fpn = [feat.unsqueeze(0)]
        return feat, {'backbone_fpn': fpn}

    def _fpn_to_4d(raw):
        out = []
        for f in raw:
            f32 = f.float() if f.dtype != torch.float32 else f
            if f32.dim() == 3:
                f32 = f32.unsqueeze(0)
            out.append(f32)
        return out

    def teacher_fpn_aligned(image_data, target_sizes):
        """Teacher FPN levels resized to the student's feature grid.

        Returns the same list the inline resize used to build: level i resized to
        target_sizes[i], for i < min(number of teacher levels, len(target_sizes)).

        The cache key carries the full target-size signature because that is
        configuration dependent (yolo_version / input_size / head_refine all move
        it); a key without it would silently serve wrongly shaped tensors.  Levels
        are stored as float32 -- float16 storage would add rounding the uncached
        path does not have.
        """
        if teacher_preresize_dir is None:
            raise RuntimeError('teacher_fpn_aligned needs --teacher_preresize_cache')

        key = str(image_data.get('path') or image_data.get('name'))
        sig = '|'.join('%dx%d' % (int(s[0]), int(s[1])) for s in target_sizes)
        tag = 'preresize:' + key + '|' + sig

        cached = teacher_cache_mem.get(tag)
        if cached is not None:
            return [t.to(device=device) for t in cached]

        path = os.path.join(
            teacher_preresize_dir,
            hashlib.sha256((key + '|' + sig).encode('utf-8')).hexdigest() + '.pt')
        if os.path.exists(path):
            levels = torch.load(path, map_location='cpu', weights_only=True)
        else:
            _, out = teacher_features(image_data)
            raw = _fpn_to_4d(out.get('backbone_fpn', []))
            if not raw:
                feat, _ = teacher_features(image_data, need_fpn=False)
                raw = [feat.unsqueeze(0)]
            levels = [F.interpolate(f, size=target_sizes[i], mode='bilinear',
                                    align_corners=False).detach().cpu()
                      for i, f in enumerate(raw) if i < len(target_sizes)]
            atomic_torch_save(levels, path)
        teacher_cache_mem.put(tag, levels)
        return [t.to(device=device) for t in levels]

    # ---- KD Loss ----
    kd_loss_fn = DistillationLoss(
        feature_weight=args.feature_weight,
        relation_weight=args.relation_weight,
        logit_temperature=args.logit_temperature,
        enable_logit_kd=not args.no_kd and not args.no_logit_kd,
        enable_feature_kd=not args.no_kd and not args.no_feature_kd,
        enable_relation_kd=not args.no_kd and not args.no_relation_kd,
        enable_review_kd=args.review_kd,
        enable_mgd_kd=args.mgd_kd,
        enable_attention_kd=args.attention_kd,
        adaptive=args.adaptive_kd,
        gradnorm=args.gradnorm,
        adaptive_stable=args.adaptive_stable,
        adaptive_ema_decay=args.adaptive_ema_decay,
        adaptive_logvar_min=args.adaptive_logvar_min,
        adaptive_logvar_max=args.adaptive_logvar_max,
        adaptive_weight_min=args.adaptive_weight_min,
        adaptive_weight_max=args.adaptive_weight_max,
        adaptive_regularizer=args.adaptive_regularizer,
    ).to(device)

    # ---- Optimizer: student + ALL KD loss params (feat_adapter, ABF, MGD gen,
    #      and adaptive log-variances when enabled) ----
    all_params = list(trainable_params) + list(kd_loss_fn.parameters())
    optimizer = torch.optim.AdamW(
        all_params, lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6,
    )
    # GradNorm: separate optimizer for task weights only (lr higher than main)
    gn_optimizer = None
    if args.gradnorm:
        gn_params = [p for n, p in kd_loss_fn.named_parameters() if n.startswith('gn_w_')]
        gn_optimizer = torch.optim.Adam(gn_params, lr=args.lr * 5.0)

    # protocol_v2: the log-variance parameters are projected back into
    # [min, max] after every optimizer step, so the weight, the stable arm's
    # quadratic anchor and the adaptive arm's linear anchor all read the same
    # bounded value.  Counting the moved elements makes the projection
    # observable instead of assumed -- a guard that never fires and a guard
    # that cannot fire look identical from the outside.
    projection_stats = {'applicable_steps': 0, 'elements_moved': 0}

    # protocol_v2 verification accumulators.  Lists are cleared at each
    # epoch boundary so the logged means are per-epoch, not cumulative.
    diag_optics = {
        'enabled': bool(args.diag_optics),
        'kd_grad_norm': [], 'eff_coeff': [], 'eff_grad_norm': [],
        'epoch_start_student': None, 'epoch_start_logvar': None,
    }

    # ---- Datasets ----
    print("\n[3/4] Loading datasets...")
    test_dataset = None
    if args.train_manifest or args.val_manifest or args.test_manifest:
        if not (args.train_manifest and args.val_manifest):
            raise ValueError('--train_manifest and --val_manifest must be provided together')
        train_dataset = ManifestEpisodeDataset(args.train_manifest, data_root=data_root,
                                               k_shot=args.k_shot)
        val_dataset = ManifestEpisodeDataset(args.val_manifest, data_root=data_root,
                                             k_shot=args.k_shot)
        if args.test_manifest:
            test_dataset = ManifestEpisodeDataset(args.test_manifest, data_root=data_root,
                                                  k_shot=args.k_shot)
        print(f"  Manifest train: {args.train_manifest}")
        print(f"  Manifest val:   {args.val_manifest}")
        if test_dataset is not None:
            print(f"  Manifest test:  {args.test_manifest}")
    elif args.dataset == 'mvtec':
        DS = _get_mvtec_dataset()
        train_dataset = DS(data_root=data_root, fold=args.fold, k_shot=args.k_shot, mode='train',
                           zero_gt_ratio=args.zero_gt_ratio, seed=args.seed)
        val_dataset   = DS(data_root=data_root, fold=args.fold, k_shot=args.k_shot, mode='val',
                           zero_gt_ratio=args.zero_gt_ratio, seed=321)
    elif args.dataset == 'isic':
        DS = _get_isic_dataset()
        train_dataset = DS(data_root=data_root, fold=args.fold, k_shot=args.k_shot, mode='train', seed=args.seed)
        val_dataset   = DS(data_root=data_root, fold=args.fold, k_shot=args.k_shot, mode='val',   seed=321)
    else:
        train_dataset = PlantSegFSSDataset(
            data_root=data_root, fold=args.fold, k_shot=args.k_shot, mode='train', seed=args.seed)
        val_dataset   = PlantSegFSSDataset(
            data_root=data_root, fold=args.fold, k_shot=args.k_shot, mode='val',   seed=321)
    train_size = min(args.max_train_episodes, len(train_dataset))
    print(f"  Train: {train_size} episodes/epoch")
    print(f"  Val:   {len(val_dataset)} episodes")
    if test_dataset is not None:
        print(f"  Test:  {len(test_dataset)} episodes")

    os.makedirs(args.save_dir, exist_ok=True)

    # ---- Resume from checkpoint if specified ----
    start_epoch = 0
    best_fb_iou = float('-inf')
    log_data = []
    if resume_checkpoint is not None:
        print(f"\n  Resuming from {args.resume} ...")
        ckpt = resume_checkpoint
        del resume_checkpoint
        if ckpt['initial_trainable_sha256'] != initial_trainable_sha256:
            raise ValueError('Resume initial trainable weights differ')
        student.load_state_dict(ckpt['student_state'], strict=True)
        if 'kd_loss_state' in ckpt:
            kd_loss_fn.load_state_dict(ckpt['kd_loss_state'])
            # protocol_v2: v1 bounded each *use* of the log-variance rather
            # than the parameter, so a v1 checkpoint may legitimately hold
            # values outside [min, max].  Resuming one would silently carry
            # the defect forward, so this raises.  A non-adaptive arm has no
            # log-variance parameters and nothing to gate.
            if kd_loss_fn.adaptive:
                kd_loss_fn.assert_log_var_bounds(state_dict=ckpt['kd_loss_state'])
        start_epoch = ckpt.get('epoch', 0)
        if 'optimizer' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer'])
        if 'scheduler' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler'])
        if gn_optimizer is not None and ckpt.get('gn_optimizer') is not None:
            gn_optimizer.load_state_dict(ckpt['gn_optimizer'])
        best_fb_iou = ckpt.get('best_fb_iou', best_fb_iou)
        log_data = ckpt.get('log_data', log_data)
        best_path = os.path.join(args.save_dir, f"best_{run_name}.pt")
        if best_fb_iou == float('-inf') and os.path.exists(best_path):
            best_ckpt = torch.load(best_path, map_location='cpu', weights_only=False)
            best_fb_iou = best_ckpt.get('metrics', {}).get('FB-IoU', best_fb_iou)
        if 'rng_state' in ckpt:
            state = ckpt['rng_state']
            random.setstate(state['python'])
            np.random.set_state(state['numpy'])
            torch.set_rng_state(state['torch'].cpu())
            if torch.cuda.is_available() and state.get('cuda'):
                torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda']])
        else:
            print('  WARNING: legacy checkpoint has no RNG state; resume is not bitwise identical.')
        print(f"  Resumed at epoch {start_epoch}")
        del ckpt

    # ---- Training loop ----
    print("\n[4/4] Starting KD training (Match teacher)...")
    _last_ckpt_time = time.time()

    # Student/teacher initialization is already fixed by --seed. From here onward,
    # an optional --episode_seed controls only episode order and runtime randomness.
    if (args.match_student_init or args.episode_seed != args.seed) and not args.resume:
        setup_seed(args.episode_seed)
    trace_path = os.path.join(args.save_dir, f'{run_name}_steps.jsonl')
    trace_fp = open(trace_path, 'a', encoding='utf-8', buffering=1)

    for epoch in range(start_epoch, args.epochs):
        proj_at_epoch_start = projection_stats['elements_moved']
        if diag_optics['enabled']:
            with torch.no_grad():
                diag_optics['epoch_start_student'] = [p.detach().clone()
                                                      for p in trainable_params]
            diag_optics['epoch_start_logvar'] = (kd_loss_fn.log_var_values()
                                                 if kd_loss_fn.adaptive else None)

        student.train()
        optimizer.zero_grad()

        indices = list(range(len(train_dataset)))
        random.shuffle(indices)
        indices = indices[:train_size]

        epoch_loss = 0.0
        epoch_gt_loss = 0.0
        epoch_logit_kd = 0.0
        epoch_feat_kd = 0.0
        epoch_rel_kd = 0.0
        epoch_norm_logit = 0.0
        epoch_norm_feat = 0.0
        epoch_norm_rel = 0.0
        epoch_review_kd = 0.0
        epoch_mgd_kd = 0.0
        step_count = 0

        pbar = tqdm(indices, desc=f"Epoch {epoch+1}/{args.epochs}")

        for step_i, idx in enumerate(pbar):
            try:
                ref_datas, target_datas, cat_id, cls_name = train_dataset[idx]
                support_datas = ref_datas if isinstance(ref_datas, list) else [ref_datas]
                target_data = target_datas[0]

                # ---- Teacher forward (frozen, no grad) ----
                if args.no_kd:
                    # DistillationLoss returns zero for all disabled terms;
                    # keep a shape-compatible placeholder for interpolation.
                    t_logits = torch.zeros(1, 1, 1, 1, device=device)
                    t_feats = []
                else:
                    query_img = target_data['image']
                    if teacher_preresize_dir is not None:
                        # The FPN levels are only needed after the student forward,
                        # where their target sizes are known.  Deferring them lets
                        # this step read the ~2.5 MiB feature-only entry instead of
                        # the ~55.7 MiB full payload.
                        q_feat, q_backbone_out = teacher_features(target_data, need_fpn=False)
                    else:
                        q_feat, q_backbone_out = teacher_features(target_data)

                    # Average the support-conditioned teacher outputs across
                    # all requested shots. The student remains query-only.
                    support_logits = []
                    with torch.no_grad():
                        for ref_data in support_datas[:args.k_shot]:
                            support_mask = (ref_data['mask'] > 0).astype(np.uint8)
                            s_feat, _ = teacher_features(ref_data, need_fpn=False)
                            if args.teacher_query_only:
                                # Sensitivity: query feature alone, 256-channel head.
                                match_input = q_feat.unsqueeze(0)
                            elif args.teacher_query_duplicate:
                                # Primary control: identical 512/128 head and no support.
                                # Both slots are active; no zero-filled/dead kernel half.
                                match_input = torch.cat([q_feat, q_feat], dim=0).unsqueeze(0)
                            else:
                                match_input = compute_match_feat(s_feat, support_mask, q_feat, device)
                            support_logits.append(match_head(match_input.float()).float())
                        if support_logits:
                            t_logits = torch.stack(support_logits, dim=0).mean(dim=0)
                        else:
                            t_logits = torch.zeros(1, 1, 1, 1, device=device)

                    # Teacher FPN features for feature KD — ensure float32 and 4D
                    if teacher_preresize_dir is not None:
                        t_feats = None   # resolved once the student grid is known
                    else:
                        t_feats_raw = q_backbone_out.get('backbone_fpn', [])
                        t_feats = _fpn_to_4d(t_feats_raw)
                        if not t_feats:
                            t_feats = [q_feat.float().unsqueeze(0)]

                # ---- Student forward ----
                img_tensor, gt_mask, orig_size = prepare_student_input(
                    target_data, student.input_size, device,
                )
                img_tensor = img_tensor.to(device)
                gt_mask = gt_mask.to(device)

                s_logits, s_feats = student(img_tensor)
                if s_logits is None or s_feats is None:
                    raise RuntimeError("Incomplete training episode")

                # ---- Spatial alignment ----
                t_logits_resized = F.interpolate(
                    t_logits, size=s_logits.shape[-2:],
                    mode='bilinear', align_corners=False,
                )

                # Resize teacher features to match student feature sizes (both 4D)
                t_feats_aligned = []
                if s_feats:
                    if t_feats is None:
                        t_feats_aligned = teacher_fpn_aligned(
                            target_data, [tuple(f.shape[-2:]) for f in s_feats])
                    else:
                        for i, tf in enumerate(t_feats):
                            if i < len(s_feats):
                                target_size = s_feats[i].shape[-2:]
                                tf_resized = F.interpolate(
                                    tf, size=target_size,
                                    mode='bilinear', align_corners=False,
                                )
                                t_feats_aligned.append(tf_resized)

                # Resize GT mask to student output resolution for loss
                gt_mask_lowres = F.interpolate(
                    gt_mask, size=s_logits.shape[-2:], mode='nearest',
                )

                # ---- Compute losses ----
                gt_loss = segmentation_loss(s_logits, gt_mask_lowres)

                kd_losses = kd_loss_fn(
                    s_logits, t_logits_resized,
                    s_feats if s_feats else [],
                    t_feats_aligned,
                    mask=gt_mask,
                )

                total_loss = args.gt_weight * gt_loss + args.kd_lambda * kd_losses['total']

                loss = total_loss / args.accum_steps
                loss.backward()

                epoch_loss += total_loss.item()
                epoch_gt_loss += gt_loss.item()
                epoch_logit_kd += kd_losses['logit_kd'].item() if torch.is_tensor(kd_losses['logit_kd']) else kd_losses['logit_kd']
                epoch_feat_kd += kd_losses['feature_kd'].item() if torch.is_tensor(kd_losses['feature_kd']) else kd_losses['feature_kd']
                epoch_rel_kd += kd_losses['relation_kd'].item() if torch.is_tensor(kd_losses['relation_kd']) else kd_losses['relation_kd']
                epoch_norm_logit += kd_losses.get('normalized_logit_kd', kd_losses['logit_kd']).item() if torch.is_tensor(kd_losses.get('normalized_logit_kd', kd_losses['logit_kd'])) else kd_losses.get('normalized_logit_kd', kd_losses['logit_kd'])
                epoch_norm_feat += kd_losses.get('normalized_feature_kd', kd_losses['feature_kd']).item() if torch.is_tensor(kd_losses.get('normalized_feature_kd', kd_losses['feature_kd'])) else kd_losses.get('normalized_feature_kd', kd_losses['feature_kd'])
                epoch_norm_rel += kd_losses.get('normalized_relation_kd', kd_losses['relation_kd']).item() if torch.is_tensor(kd_losses.get('normalized_relation_kd', kd_losses['relation_kd'])) else kd_losses.get('normalized_relation_kd', kd_losses['relation_kd'])
                epoch_review_kd += kd_losses.get('review_kd', torch.tensor(0.0)).item() if torch.is_tensor(kd_losses.get('review_kd', torch.tensor(0.0))) else kd_losses.get('review_kd', 0.0)
                epoch_mgd_kd += kd_losses.get('mgd_kd', torch.tensor(0.0)).item() if torch.is_tensor(kd_losses.get('mgd_kd', torch.tensor(0.0))) else kd_losses.get('mgd_kd', 0.0)
                step_count += 1

                optim_grad_norm = None
                if step_count % args.accum_steps == 0:
                    optim_grad_norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0))
                    optimizer.step()
                    if kd_loss_fn.adaptive:
                        projection_stats['applicable_steps'] += 1
                        projection_stats['elements_moved'] += kd_loss_fn.project_log_vars()
                    optimizer.zero_grad()
                    # GradNorm: update task weights after main optimizer step
                    if args.gradnorm and gn_optimizer is not None:
                        gn_optimizer.zero_grad()
                        gn_loss, _ = kd_loss_fn.gradnorm_loss(
                            {k: None for k in ['logit', 'feat', 'rel']}  # simplified: use loss-based heuristic
                        )
                        # Heuristic: push weights to balance loss magnitudes
                        if kd_losses['logit_kd'] > 0 and kd_losses['feature_kd'] > 0:
                            ratio = kd_losses['logit_kd'].item() / max(kd_losses['feature_kd'].item(), 1e-7)
                            gn_loss = (kd_loss_fn.gn_w_logit - torch.log(torch.tensor(max(ratio, 1.0)))) ** 2 * 0.01
                            gn_loss = gn_loss + (kd_loss_fn.gn_w_feat - torch.log(torch.tensor(max(1.0/ratio, 1.0)))) ** 2 * 0.01
                            gn_loss.backward()
                            gn_optimizer.step()

                _trace = {
                    'epoch': epoch + 1,
                    'step': step_count,
                    'manifest_index': int(idx),
                    'total_loss': float(total_loss.detach()),
                    'gt_loss': float(gt_loss.detach()),
                    'preclip_grad_norm': optim_grad_norm,
                }
                for _key in ('logit_kd', 'feature_kd', 'relation_kd',
                             'normalized_logit_kd', 'normalized_feature_kd',
                             'normalized_relation_kd', 'w_logit', 'w_feat', 'w_rel'):
                    _value = kd_losses.get(_key)
                    if _value is not None:
                        _trace[_key] = float(_value.detach()) if torch.is_tensor(_value) else float(_value)
                if kd_loss_fn.adaptive:
                    _trace['log_var'] = kd_loss_fn.log_var_values()
                    if getattr(kd_loss_fn, 'adaptive_stable', False):
                        _trace['adaptive_scale'] = {
                            _n: float(getattr(kd_loss_fn, f'adaptive_scale_{_n}').detach())
                            for _n in ('logit', 'feat', 'rel')}
                trace_fp.write(json.dumps(_trace) + '\n')

                if step_count % args.log_interval == 0:
                    if diag_optics['enabled']:
                        # closed form, no second backward: d/ds of
                        # tau^2 * mean(KL) is (tau/N)(p_s - p_t)
                        with torch.no_grad():
                            g = (args.logit_temperature / s_logits.numel()) * (
                                torch.sigmoid(s_logits / args.logit_temperature)
                                - torch.sigmoid(t_logits_resized / args.logit_temperature))
                            gnorm = float(g.norm())
                        diag_optics['kd_grad_norm'].append(gnorm)
                        if args.adaptive_kd and 'w_logit' in kd_losses:
                            wL = float(kd_losses['w_logit'].detach())
                            if args.adaptive_stable:
                                # the normalization is applied only under
                                # adaptive_stable, so only then does the
                                # chain factor carry the EMA denominator
                                sc = float(getattr(kd_loss_fn, 'adaptive_scale_logit').detach())
                                coeff = wL / max(sc, 1e-30)
                            else:
                                coeff = wL
                            diag_optics['eff_coeff'].append(coeff)
                            diag_optics['eff_grad_norm'].append(
                                coeff * args.kd_lambda * gnorm)
                    postfix = {
                        'loss': f'{epoch_loss / step_count:.4f}',
                        'gt': f'{epoch_gt_loss / step_count:.4f}',
                        'kd_logit': f'{epoch_logit_kd / step_count:.4f}',
                        'kd_feat': f'{epoch_feat_kd / step_count:.4f}',
                        'kd_rel': f'{epoch_rel_kd / step_count:.4f}',
                    }
                    if epoch_review_kd > 0:
                        postfix['kd_rev'] = f'{epoch_review_kd / step_count:.4f}'
                    if epoch_mgd_kd > 0:
                        postfix['kd_mgd'] = f'{epoch_mgd_kd / step_count:.4f}'
                    if args.adaptive_kd and 'w_logit' in kd_losses:
                        wL_val = kd_losses['w_logit'].item()
                        wF_val = kd_losses['w_feat'].item()
                        wR_val = kd_losses['w_rel'].item()
                        postfix['wL'] = f'{wL_val:.3f}'
                        postfix['wF'] = f'{wF_val:.3f}'
                        postfix['wR'] = f'{wR_val:.3f}'
                    if args.gradnorm and 'w_logit' in kd_losses:
                        gL_val = kd_losses['w_logit'].item()
                        gF_val = kd_losses['w_feat'].item()
                        postfix['gL'] = f'{gL_val:.3f}'
                        postfix['gF'] = f'{gF_val:.3f}'
                    pbar.set_postfix(postfix)

            except Exception as e:
                if args.train_manifest:
                    raise RuntimeError(
                        f'Frozen training episode {idx} failed at epoch {epoch + 1}'
                    ) from e
                if step_count < 5:
                    import traceback
                    traceback.print_exc()
                continue

        # End of epoch
        if step_count % args.accum_steps != 0:
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            optimizer.step()
            if kd_loss_fn.adaptive:
                projection_stats['applicable_steps'] += 1
                projection_stats['elements_moved'] += kd_loss_fn.project_log_vars()
            optimizer.zero_grad()

        scheduler.step()
        avg_loss = epoch_loss / max(step_count, 1)

        log_entry = {
            'epoch': epoch + 1,
            'train_steps': step_count,
            'teacher_cache_mib': teacher_cache_mem.bytes / 2**20,
            'teacher_cache_peak_mib': teacher_cache_mem.peak_bytes / 2**20,
            'train_loss': avg_loss,
            'gt_loss': epoch_gt_loss / max(step_count, 1),
            'kd_logit': epoch_logit_kd / max(step_count, 1),
            'kd_feature': epoch_feat_kd / max(step_count, 1),
            'kd_relation': epoch_rel_kd / max(step_count, 1),
            'kd_logit_normalized': epoch_norm_logit / max(step_count, 1),
            'kd_feature_normalized': epoch_norm_feat / max(step_count, 1),
            'kd_relation_normalized': epoch_norm_rel / max(step_count, 1),
        }

        # protocol_v2 diagnostics.  Emitted only for adaptive arms, so a no-KD
        # log stays structurally identical to its v1 counterpart -- which is
        # what makes 'the no-KD path is unaffected' checkable.
        if kd_loss_fn.adaptive:
            log_entry['log_var'] = kd_loss_fn.log_var_values()
            log_entry['logvar_projected_epoch'] = (
                projection_stats['elements_moved'] - proj_at_epoch_start)
            log_entry['logvar_projected_total'] = projection_stats['elements_moved']
            log_entry['logvar_projection_steps'] = projection_stats['applicable_steps']
            if getattr(kd_loss_fn, 'adaptive_stable', False):
                # the normalization denominator the raw loss was divided by,
                # so w and w/scale are both recoverable from the log
                log_entry['adaptive_scale'] = {
                    n: float(getattr(kd_loss_fn, f'adaptive_scale_{n}').item())
                    for n in ('logit', 'feat', 'rel')}

        if diag_optics['enabled'] and diag_optics['epoch_start_student'] is not None:
            with torch.no_grad():
                upd = torch.sqrt(sum(((p.detach() - q) ** 2).sum() for p, q in
                                     zip(trainable_params, diag_optics['epoch_start_student'])))
                base = torch.sqrt(sum((q ** 2).sum()
                                      for q in diag_optics['epoch_start_student']))
            log_entry['diag_student_update_norm'] = float(upd)
            log_entry['diag_student_update_rel'] = float(upd) / max(float(base), 1e-30)
            if kd_loss_fn.adaptive and diag_optics['epoch_start_logvar'] is not None:
                now_lv = kd_loss_fn.log_var_values()
                log_entry['diag_logvar_update_norm'] = float(torch.tensor(
                    [now_lv[n] - diag_optics['epoch_start_logvar'][n]
                     for n in ('logit', 'feat', 'rel')]).norm())
            for key, out_key in (('kd_grad_norm', 'diag_kd_logit_grad_norm'),
                                 ('eff_coeff', 'diag_eff_coeff'),
                                 ('eff_grad_norm', 'diag_eff_grad_norm')):
                vals = diag_optics[key]
                if vals:
                    log_entry[out_key + '_mean'] = sum(vals) / len(vals)
                    log_entry[out_key + '_max'] = max(vals)
                    log_entry[out_key + '_min'] = min(vals)
            print('  [diag] student ||dtheta||/||theta||=%.3e  logvar ||dx||=%.3e  '
                  'eff_coeff mean/min/max=%.4g/%.4g/%.4g  ||dL_logit/ds||=%.3e  '
                  'effective KD grad norm=%.3e'
                  % (log_entry.get('diag_student_update_rel', float('nan')),
                     log_entry.get('diag_logvar_update_norm', float('nan')),
                     log_entry.get('diag_eff_coeff_mean', float('nan')),
                     log_entry.get('diag_eff_coeff_min', float('nan')),
                     log_entry.get('diag_eff_coeff_max', float('nan')),
                     log_entry.get('diag_kd_logit_grad_norm_mean', float('nan')),
                     log_entry.get('diag_eff_grad_norm_mean', float('nan'))))
            for key in ('kd_grad_norm', 'eff_coeff', 'eff_grad_norm'):
                diag_optics[key] = []

        if (epoch + 1) % args.val_interval == 0:
            val_loss = validate(
                student, val_dataset, device, max_episodes=args.val_episodes,
            )
            log_entry['val_loss'] = val_loss
            extra = ""
            if args.adaptive_kd and hasattr(kd_loss_fn, 'log_var_logit'):
                wL = kd_loss_fn.adaptive_weight('logit').item()
                wF = kd_loss_fn.adaptive_weight('feat').item()
                wR = kd_loss_fn.adaptive_weight('rel').item()
                log_entry['w_logit'] = wL
                log_entry['w_feat'] = wF
                log_entry['w_rel'] = wR
                extra = f", adapt_w=[L:{wL:.3f} F:{wF:.3f} R:{wR:.3f}]"
            if args.gradnorm and hasattr(kd_loss_fn, 'gn_w_logit'):
                wL = F.softplus(kd_loss_fn.gn_w_logit).item() + 1e-6
                wF = F.softplus(kd_loss_fn.gn_w_feat).item() + 1e-6
                log_entry['w_logit'] = wL
                log_entry['w_feat'] = wF
                log_entry['w_rel'] = 0.0
                extra = f", gradnorm_w=[L:{wL:.3f} F:{wF:.3f}]"
            print(f"\nEpoch {epoch+1}: train={avg_loss:.4f}, val={val_loss:.4f}, "
                  f"gt={log_entry['gt_loss']:.4f}, kd_logit={log_entry['kd_logit']:.4f}, "
                  f"kd_feat={log_entry['kd_feature']:.4f}, kd_rel={log_entry['kd_relation']:.4f}{extra}")

            # Evaluate mIoU every epoch
            metrics = eval_miou(student, val_dataset, device, max_episodes=args.val_episodes)
            log_entry['mIoU'] = metrics['mIoU']
            log_entry['FB-IoU'] = metrics['FB-IoU']
            log_entry['nz_mIoU'] = metrics['nz_mIoU']
            log_entry['nz_FB-IoU'] = metrics['nz_FB-IoU']
            log_entry['nz_count'] = metrics['nz_count']
            log_entry['n_eval'] = metrics['n_eval']
            log_entry['empty_total'] = metrics['empty_total']
            log_entry['empty_fired'] = metrics['empty_fired']
            log_entry['empty_image_FPR'] = metrics['empty_image_FPR']

            fb_iou_val = metrics['FB-IoU']
            # Only save best checkpoint AFTER min_ckpt_epoch to avoid the
            # silent epoch-1 model getting 96-98% FB-IoU on zero-GT-dominated data
            if epoch + 1 >= args.min_ckpt_epoch and fb_iou_val > best_fb_iou:
                best_fb_iou = fb_iou_val
                ckpt_path_out = os.path.join(args.save_dir, f"best_{run_name}.pt")
                atomic_torch_save({
                    'epoch': epoch + 1,
                    'student_state': student.state_dict(),
                    'val_loss': val_loss,
                    'metrics': metrics,
                    'config': vars(args),
                    'teacher': 'match',
                }, ckpt_path_out)
                print(f"  -> Best checkpoint (epoch {epoch+1}, "
                      f"FB-IoU={fb_iou_val:.2f}%, nz_FB-IoU={metrics['nz_FB-IoU']:.2f}%): {ckpt_path_out}")
            print(f"  -> mIoU={metrics['mIoU']:.2f}%, FB-IoU={fb_iou_val:.2f}%, "
                  f"nz_mIoU={metrics['nz_mIoU']:.2f}%, nz_FB-IoU={metrics['nz_FB-IoU']:.2f}% "
                  f"(nz={metrics['nz_count']}/{metrics['n_eval']})")
        else:
            print(f"\nEpoch {epoch+1}: train={avg_loss:.4f}")

        log_data.append(log_entry)

        latest_path = os.path.join(args.save_dir, f'latest_{run_name}.pt')
        rng_state = {'python': random.getstate(), 'numpy': np.random.get_state(),
                     'torch': torch.get_rng_state(),
                     'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
        epoch_payload = {
            'epoch': epoch + 1,
            'student_state': student.state_dict(),
            'train_loss': avg_loss,
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'rng_state': rng_state,
            'kd_loss_state': kd_loss_fn.state_dict(),
            'gn_optimizer': gn_optimizer.state_dict() if gn_optimizer is not None else None,
            'best_fb_iou': best_fb_iou,
            'log_data': log_data,
            'initial_trainable_sha256': initial_trainable_sha256,
            'config': vars(args),
            'resume_inputs': resume_inputs,
        }
        atomic_torch_save(epoch_payload, latest_path)
        # Keep every epoch, not only latest/best: validation-only selection and
        # full trajectory audits must remain possible after the run finishes.
        epoch_path = os.path.join(args.save_dir, f'epoch_{epoch+1:02d}_{run_name}.pt')
        atomic_torch_save(epoch_payload, epoch_path)

        # Periodic checkpoint every 3 hours
        now = time.time()
        if now - _last_ckpt_time >= 10800:  # 3 hours
            period_path = os.path.join(args.save_dir, f'periodic_{run_name}_ep{epoch+1}.pt')
            atomic_torch_save({
                'epoch': epoch + 1,
                'student_state': student.state_dict(),
                'train_loss': avg_loss,
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'rng_state': rng_state,
                'kd_loss_state': kd_loss_fn.state_dict(),
                'gn_optimizer': gn_optimizer.state_dict() if gn_optimizer is not None else None,
                'best_fb_iou': best_fb_iou,
                'log_data': log_data,
            }, period_path)
            _last_ckpt_time = now
            print(f"  -> Periodic checkpoint saved: {period_path}")

    # Final evaluation
    print("\n[Final] Running mIoU evaluation on best checkpoint...")
    best_ckpt = os.path.join(args.save_dir, f"best_{run_name}.pt")
    final_metrics = {}
    final_test_metrics = {}
    if os.path.exists(best_ckpt):
        ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
        student.load_state_dict(ckpt['student_state'], strict=True)
        student.eval()
        final_metrics = eval_miou(student, val_dataset, device, max_episodes=args.val_episodes)
        print(f"  Final mIoU:      {final_metrics['mIoU']:.2f}%")
        print(f"  Final FB-IoU:    {final_metrics['FB-IoU']:.2f}%")
        print(f"  Final nz_mIoU:   {final_metrics['nz_mIoU']:.2f}% (non-zero GT only)")
        print(f"  Final nz_FB-IoU: {final_metrics['nz_FB-IoU']:.2f}% (non-zero GT only)")
        if test_dataset is not None:
            final_test_metrics = eval_miou(student, test_dataset, device,
                                           max_episodes=args.val_episodes)
            print(f"  Test mIoU:       {final_test_metrics['mIoU']:.2f}%")
            print(f"  Test FB-IoU:     {final_test_metrics['FB-IoU']:.2f}%")
            print(f"  Test nz_mIoU:    {final_test_metrics['nz_mIoU']:.2f}% "
                  f"(n={final_test_metrics['nz_count']})")
            print(f"  Test nz_FB-IoU:  {final_test_metrics['nz_FB-IoU']:.2f}%")

    trace_fp.close()

    # Save log
    log_path = os.path.join(args.save_dir, f'{run_name}_log.json')
    log_summary = {
        'protocol_version': PROTOCOL_VERSION,
        'run_name': run_name,
        'config': vars(args),
        'initial_trainable_sha256': initial_trainable_sha256,
        'resume_inputs': resume_inputs,
        'step_trace': trace_path,
        'best_fb_iou': best_fb_iou,
        'final_metrics': final_metrics,
        'final_test_metrics': final_test_metrics,
        'epochs': log_data,
    }
    with open(log_path, 'w') as f:
        json.dump(log_summary, f, indent=2)

    print("\n" + "=" * 60)
    print(" KD Training Complete (Match Teacher)!")
    print(f" Run:            {run_name}")
    print(f" Best FB-IoU:   {best_fb_iou:.2f}%")
    if final_metrics:
        print(f" Final mIoU:      {final_metrics['mIoU']:.2f}%")
        print(f" Final FB-IoU:    {final_metrics['FB-IoU']:.2f}%")
        print(f" Final nz_mIoU:   {final_metrics['nz_mIoU']:.2f}% (non-zero GT)")
        print(f" Final nz_FB-IoU: {final_metrics['nz_FB-IoU']:.2f}% (non-zero GT)")
    print(f" Checkpoints:    {args.save_dir}")
    print(f" Log:            {log_path}")
    print("=" * 60)


if __name__ == '__main__':
    main()
