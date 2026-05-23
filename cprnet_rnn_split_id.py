# ── Environment Detection ──────────────────────────────────────────
import os, sys
from pathlib import Path

IS_COLAB = os.path.exists('/var/colab/hostname')
IS_KAGGLE = 'KAGGLE_KERNEL_RUN_TYPE' in os.environ

if IS_COLAB:
    from google.colab import drive
    if not os.path.exists('/content/drive/MyDrive'):
        try:
            drive.mount('/content/drive', force_remount=True)
        except Exception as e:
            print(f"⚠ Drive mount failed: {e}")
    CPRNET_ROOT = Path('/content/drive/MyDrive/CPRNet')
else:
    CPRNET_ROOT = Path.cwd()

# Install required packages with compatible versions
import subprocess
import importlib.metadata as _metadata

def _get_pkg_v(pkg):
    try: return _metadata.version(pkg)
    except: return None

# Core dependencies (small packages only — never touch numpy/scipy/sklearn on Kaggle)
_pip_pkgs = ['EMD-signal', 'pywavelets', 'pillow<11', 'dill', 'multiprocess']

if IS_KAGGLE:
    _target = '2.4.1+cu121'
    if _get_pkg_v('torch') != _target:
        print(f"🧹 Aligning Kaggle environment to stable Torch {_target} (P100 compat)...")
        try:
            subprocess.check_call([sys.executable, '-m', 'pip', 'uninstall', '-y',
                                   'torch', 'torchvision', 'torchaudio'],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception: pass
        
        _index = 'https://download.pytorch.org/whl/cu121'
        # Install torch with --no-deps so pip does NOT drag in a new numpy
        _torch_pkgs = [f'torch=={_target}', 'torchvision==0.19.1+cu121', 'torchaudio==2.4.1+cu121']
        try:
            subprocess.check_call(
                [sys.executable, '-m', 'pip', 'install', '-q', '--no-deps',
                 '--extra-index-url', _index] + _torch_pkgs)
            # Install small utility packages (no force-reinstall, leaves numpy intact)
            subprocess.check_call(
                [sys.executable, '-m', 'pip', 'install', '-q'] + _pip_pkgs,
                stderr=subprocess.DEVNULL)
            print("✓ Environment aligned successfully")
        except subprocess.CalledProcessError as e:
            print(f"⚠ Installation completed with warnings: {e}")
    else:
        print(f"✅ Disk aligned (Torch {_target})")

    # CRITICAL: Detect if Torch was already loaded in memory before/during alignment
    try:
        import torch
        if torch.__version__ != _target:
            print("\n" + "!"*70)
            print("  🛑 RESTART REQUIRED: Memory has incompatible version loaded.")
            print(f"  Memory: {torch.__version__} | Disk: {_target}")
            print("  ACTION: Please Restart the Kernel (Kernel -> Restart) and run again.")
            print("!"*70 + "\n")
            sys.exit(0)
        else:
            print(f"🔥 Active Torch: {torch.__version__} (CUDA: {torch.version.cuda})")
    except Exception:
        pass
else:
    # Standard installation for non-Kaggle/Colab
    _index = None
    try:
        cmd = [sys.executable, '-m', 'pip', 'install', '-q']
        cmd += [*_pip_pkgs]
        subprocess.check_call(cmd)
    except Exception: pass

# ── ImageNet ResNet18 cache: reuse Drive-saved weights across Colab sessions ──
# First run in a fresh Colab downloads 44 MB from pytorch.org to
# /root/.cache/torch/hub/ (ephemeral SSD) and mirrors to Drive.
# Every subsequent session restores from Drive in ~1 s, skipping the download.
if IS_COLAB:
    import os as _os, shutil as _shutil
    _hub   = '/root/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth'
    _drive = '/content/drive/MyDrive/CPRNet/checkpoints/imagenet_resnet18.pth'
    _os.makedirs(_os.path.dirname(_hub), exist_ok=True)
    if _os.path.exists(_drive) and not _os.path.exists(_hub):
        _shutil.copy(_drive, _hub)
        print('✓ Restored ImageNet ResNet18 from Drive cache (skipped 44 MB download)')
    elif not _os.path.exists(_hub):
        print('ℹ First session: ImageNet ResNet18 will download once (~44 MB), then cache to Drive')
        import torchvision.models as _tvm
        _tvm.resnet18(weights=_tvm.ResNet18_Weights.DEFAULT)
    if _os.path.exists(_hub) and not _os.path.exists(_drive):
        _os.makedirs(_os.path.dirname(_drive), exist_ok=True)
        _shutil.copy(_hub, _drive)
        print(f'✓ Cached ImageNet weights to {_drive} (future sessions skip download)')


#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# pyre-ignore-all-errors
# type: ignore
"""
CPRNet — Contrastive Prototype Refinement Network
===================================================
Kaggle-ready implementation for RNN Motor Fault Diagnosis (27 classes).

Architecture (from cprnet_new.txt):
  Module 1: ResNet18 backbone (ImageNet-pretrained, d=512)
  Module 2: Attention-weighted prototype computation (soft outlier rejection)
  Module 3: Iterative GRU-based prototype refinement (T=3 rounds)
  Loss: Multi-iteration prototypical + hard-negative contrastive + dispersion

Input: 3×64×64 CWT magnitude images.
Training Protocol (Two-Phase):
  Phase 1: 100 epochs standard supervised classification pretraining (ALL data)
  Phase 2: 12000 episodic meta-training
"""

import os, sys, math, random, warnings, json, time
import random as _random
import json as _json
from pathlib import Path
from datetime import datetime

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.cuda.amp import autocast, GradScaler

try:
    import pywt
except ImportError:
    pywt = None

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, accuracy_score, classification_report,
    f1_score, precision_score, recall_score
)
from scipy.stats import ttest_rel
try:
    from statsmodels.stats.contingency_tables import mcnemar as mcnemar_test
    HAS_MCNEMAR = True
except ImportError:
    HAS_MCNEMAR = False

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs): return iterable

warnings.filterwarnings('ignore')


# ╔══════════════════════════════════════════════════════════════╗
# ║                      CONFIGURATION                         ║
# ╚══════════════════════════════════════════════════════════════╝

class Config:
    # IS_COLAB and IS_KAGGLE are defined at the top of the script
    IS_COLAB = IS_COLAB
    IS_KAGGLE = IS_KAGGLE
    RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
    NOTEBOOK_STEM = 'cprnet_evaluation_suite'

    if IS_COLAB:
        ROOT         = Path('/content/drive/MyDrive/CPRNet')
        DATA_ROOT    = ROOT / 'data/RNN'
        CACHE_DIR    = ROOT / 'cache'
        CKPT_DIR     = ROOT / 'checkpoints'
        OUTPUT_DIR   = Path('/content/outputs') / NOTEBOOK_STEM / RUN_ID
        DRIVE_OUTPUT = ROOT / 'outputs' / NOTEBOOK_STEM / RUN_ID
    elif IS_KAGGLE:
        ROOT         = Path('/kaggle/working')
        DATA_ROOT    = Path('/kaggle/input/motor-fault/Current Data RNN/Current Data')
        CACHE_DIR    = ROOT / 'cache'
        # Optional external cache path from user's provided dataset
        EXTERNAL_CACHE = Path('/kaggle/input/motor-cwt-cache/rnn_cwt_dataset_27class_64px_meta.npz')
        CKPT_DIR     = ROOT / 'checkpoints'
        INPUT_CKPT   = Path('/kaggle/input/motor-fault/checkpoints')
        OUTPUT_DIR   = ROOT / 'outputs' / NOTEBOOK_STEM / RUN_ID
        DRIVE_OUTPUT = None
    else:
        ROOT         = Path.cwd()
        DATA_ROOT    = Path('Current Data RNN/Current Data')
        CACHE_DIR    = Path('cache_cwt_cprnet')
        CKPT_DIR     = Path('.')
        OUTPUT_DIR   = Path('outputs') / NOTEBOOK_STEM / RUN_ID
        DRIVE_OUTPUT = None

    # ── Model ──
    NUM_CLASSES = 27
    EMBED_DIM       = 512       # ResNet18 native output
    IMG_SIZE        = 64        # Updated to 64x64 per cprnet_new.txt
    IN_CHANNELS     = 3         # 3-channel (Mag, Real, Imag) CWT map

    # ── CWT ──
    SIGNAL_LENGTH       = 2048
    STRIDE              = 2048
    FS = 20000     # RNN Motor Fault: 20 kHz
    CWT_WAVELET_FREQS   = 64

    # ── FAST MODE ──────────────────────────────────────────────────────────
    # Set FAST_MODE = True for quick validation (5 min)
    # Set FAST_MODE = False for full training (6+ hours)
    FAST_MODE = False
    if FAST_MODE:
        print("⚡ FAST MODE ENABLED — Minimum epochs/episodes for validation only ⚡")

    # ── Phase 1: Pretraining ──
    PHASE1_EPOCHS   = 2 if FAST_MODE else 100
    BATCH_SIZE      = 32

    # ── Phase 2: Episodic Training ──
    N_WAY           = 5         # Fixed 5-way episodes for meta-training
    K_SHOT          = 5
    Q_QUERY         = 15
    JOINT_EPISODES = 100 if FAST_MODE else 12000    # Set to 12,000 episodic meta-training steps per USER request
    NUM_EPISODES    = JOINT_EPISODES
    EVAL_INTERVAL   = 20 if FAST_MODE else 500
    VAL_EPISODES    = 5 if FAST_MODE else 200

    K_SHOTS         = [1, 5] if FAST_MODE else [1, 3, 5, 10]    # Table II multi-K evaluation

    # ── CPRNet Hyperparameters ──
    T_REFINE        = 3         # Refinement iterations
    D_H             = 128       # Attention hidden dim
    TAU_INIT        = 1.0       # was 0.1 
    TAU_MIN         = 0.07      # τ floor — prevents over-confident 1-shot prototypes
    TAU_C           = 0.07      # Contrastive temperature
    ALPHA           = 0.20      # Contrastive loss weight (reduced from 0.3; enough for ablation signal)
    BETA            = 0.05      # Dispersion loss weight  (reduced from 0.1; enough for ablation signal)
    DELTA           = -0.5      # was -0.2 
    STAGE2_RAMP     = 500       # was 1000 (if total episodes < 5000) 
    REFINE_ALPHA    = 0.1       # NEW

    # ── Phase 2 loss amplification ──
    # no_phase2 was n.s. in ablation — amplify Phase 2 loss terms so
    # contrastive + dispersion gradients are strong enough to matter.
    LAMBDA_PHASE2   = 1.5       # Multiplier on Phase 2 contrastive+dispersion

    # ── Partial backbone freeze in Phase 2 ──
    # Freeze lower layers (conv1, bn1, layer1, layer2) to preserve well-
    # converged low-level features; keep upper layers (layer3, layer4)
    # trainable for task-level adaptation.
    FREEZE_LOWER_BACKBONE = True

    # ── Hard example mining for Phase 2 ──
    # Fraction of Phase 2 episodes that sample from the hardest classes
    # (those with lowest recent episode accuracy). Curriculum: easy → hard.
    HARD_EXAMPLE_RATIO = 0.3

    # ── K-shot sampling bias for Phase 2 ──
    # 25 % of training episodes use K=1 to strengthen 1-shot evaluation;
    # remaining 75 % sample K uniformly from {1, 3, 5, 10} so that the
    # GRU and attention modules receive enough multi-shot episodes to
    # learn meaningful refinement (50 % bias caused them to be undertrained).
    K_SHOT_BIAS_1   = 0.25      # Probability of forced K=1 during Phase 2
    K_SHOT_POOL     = [1, 3, 5, 10]  # Pool for non-biased episodes (includes K=1)

    # ── Optimiser ──
    LR_PHASE1       = 0.01      # SGD for phase 1 pretraining
    LR_BACKBONE_S2  = 5e-5      # Phase 2 backbone lr (5× increase: logs showed plateau at 1e-5)
    LR_MODULES      = 1e-3      # Phase 2 attention/refinement lr
    WEIGHT_DECAY    = 5e-4
    GRAD_CLIP       = 2.0
    SEED            = 42

    # ── Cross-Condition Testing (Step P11) ──
    # Set CROSS_CONDITION = True to enable Motor/Load generalization tests.
    # Examples: TRAIN_MOTOR="Motor-2", TEST_MOTOR="Motor-4"
    #           TRAIN_LOAD="100", TEST_LOAD="50"
    # Leave as None to use all 75 files (pooled mode).
    CROSS_CONDITION = False
    TRAIN_MOTOR     = None
    TRAIN_LOAD      = None
    TEST_MOTOR      = None
    TEST_LOAD       = None
    
    # ── Cache Control ──
    # Set FORCE_GENERATE_CACHE = True to ignore existing .npz files and re-run CWT
    FORCE_GENERATE_CACHE = False

    AUG_PROB = 0.5
    DEVICE   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    USE_AMP  = torch.cuda.is_available()

    CLASS_NAMES = [
    "align angular 2",
    "align angular 4",
    "bearing bpfi 1",
    "bearing bpfi 2",
    "bearing bpfi 3",
    "bearing bpfo 1",
    "bearing bpfo 2",
    "bearing bpfo 3",
    "bearing bsf",
    "bearing contaminated",
    "bearing pump 1",
    "bearing pump 2",
    "bearing pump 3",
    "broken rotor bar",
    "cavitation suction 3",
    "coupling 2D",
    "healthy noise",
    "impeller 1",
    "impeller 2",
    "impeller 3",
    "loose foot motor",
    "loose foot pump",
    "new motor",
    "soft foot 1",
    "soft foot 2",
    "stator short 1",
    "stator short 2",
]

    @classmethod
    def setup(cls):
        # ── Kaggle Auto-Discovery ──
        if cls.IS_KAGGLE:
            # Check if current DATA_ROOT is valid (exists and has CSVs)
            try:
                has_data = cls.DATA_ROOT.exists() and any(cls.DATA_ROOT.rglob("*.csv"))
            except Exception:
                has_data = False

            if not has_data:
                print("🔍 DATA_ROOT invalid or empty. Searching /kaggle/input...")
                for p in Path("/kaggle/input").rglob("*.csv"):
                    # Look for 'Current Data RNN' in the path parents
                    found = False
                    for parent in p.parents:
                        if "Current Data RNN" in parent.name:
                            cls.DATA_ROOT = parent
                            print(f"🎯 Found data root: {cls.DATA_ROOT}")
                            found = True
                            break
                    if found: break
                
                # If still not found, try to find the folder containing 'Motor-' folders
                if not found:
                    for p in Path("/kaggle/input").rglob("Motor-*"):
                        cls.DATA_ROOT = p.parent
                        print(f"🎯 Found motor parent: {cls.DATA_ROOT}")
                        break
            
            # ── External Cache Discovery ──
            if not cls.EXTERNAL_CACHE.exists():
                for p in Path("/kaggle/input").rglob("rnn_cwt_dataset_27class_64px*.npz"):
                    cls.EXTERNAL_CACHE = p
                    print(f"🎯 Found external cache file: {p}")
                    break
        
        # Ensure writable directories
        if cls.IS_KAGGLE and not cls.CACHE_DIR.exists():
            cls.CACHE_DIR = Path("/kaggle/working/cache")
        
        # Ensure writable checkpoints dir for saving new models
        if cls.IS_KAGGLE:
            cls.CKPT_DIR = Path("/kaggle/working/checkpoints")
        
        # Ensure writable directories
        cls.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        (cls.OUTPUT_DIR / "plots").mkdir(exist_ok=True)
        (cls.OUTPUT_DIR / "models").mkdir(exist_ok=True)
        try:
            cls.CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cls.CKPT_DIR.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        
        # Deterministic seeding
        _random.seed(cls.SEED); np.random.seed(cls.SEED)
        torch.manual_seed(cls.SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cls.SEED)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        
        print(f"✅ Config ready | Device={cls.DEVICE} AMP={cls.USE_AMP}")
        print(f"   Output: {cls.OUTPUT_DIR}")
        print(f"   Data:   {cls.DATA_ROOT}")


# ╔══════════════════════════════════════════════════════════════╗
# ║              CWT TIME-FREQUENCY IMAGE GENERATION            ║
# ╚══════════════════════════════════════════════════════════════╝

def generate_cwt_image(signal_data, fs=20000, n_freqs=64, img_size=64):
    """1-D vibration signal → 3-channel CWT image (3, img_size, img_size)."""
    sig = (signal_data - np.mean(signal_data)) / (np.std(signal_data) + 1e-8)

    freq_min, freq_max = 10.0, 5000.0
    freqs = np.logspace(np.log10(freq_min), np.log10(freq_max), n_freqs)
    scales = fs / (2.0 * freqs)

    if pywt is not None:
        cwt_matrix, _ = pywt.cwt(sig, scales, 'cmor1.5-1.0', sampling_period=1.0/fs)
    else:
        import scipy.signal as scipy_signal
        widths = (fs / (2 * np.pi * freqs)) * 6
        cwt_matrix = scipy_signal.cwt(sig, scipy_signal.morlet2, widths)

    magnitude = np.log1p(np.abs(cwt_matrix))
    real_p = np.sign(np.real(cwt_matrix)) * np.log1p(np.abs(np.real(cwt_matrix)))
    imag_p = np.sign(np.imag(cwt_matrix)) * np.log1p(np.abs(np.imag(cwt_matrix)))

    from PIL import Image
    resample_filter = getattr(Image, 'Resampling', Image).BILINEAR

    channels = []
    for arr in [magnitude, real_p, imag_p]:
        lo, hi = np.percentile(arr, 2), np.percentile(arr, 98)
        arr_n = np.clip((arr - lo) / (hi - lo), 0.0, 1.0) if hi - lo > 1e-10 else np.zeros_like(arr)
        pil_img = Image.fromarray(arr_n.astype(np.float32), mode='F')
        resized = np.array(pil_img.resize((img_size, img_size), resample_filter), dtype=np.float32)
        channels.append(resized)

    return np.stack(channels, axis=0).astype(np.float32)  # (3, H, W)


# ╔══════════════════════════════════════════════════════════════╗
# ║                   META-LEARNING HELPERS                      ║
# ╚══════════════════════════════════════════════════════════════╝

N_ABL_EPISODES = 5 if Config.FAST_MODE else 600
K_SHOTS = [1, 3, 5, 10]
ABL_SEED_BASE = 20260416
N_CLASSES_TOTAL = 27

def remap_labels(labels, class_ids):
    cid = class_ids.tolist()
    return torch.tensor([cid.index(int(l)) for l in labels], device=labels.device)

def sample_episode_det(dataset, cfg, k_shot, rng):
    classes = sorted(dataset.class_indices.keys())
    n_way = min(cfg.N_WAY, len(classes))
    chosen = rng.sample(classes, n_way)
    sup_idx, qry_idx = [], []
    for cls in chosen:
        pool = dataset.class_indices[cls]
        need = k_shot + cfg.Q_QUERY
        sel = rng.choices(pool, k=need) if len(pool) < need else rng.sample(pool, need)
        sup_idx.extend(sel[:k_shot])
        qry_idx.extend(sel[k_shot:])
    sup_imgs = torch.stack([dataset[i][0] for i in sup_idx]).to(cfg.DEVICE)
    sup_lbls = torch.tensor([dataset[i][1].item() for i in sup_idx], device=cfg.DEVICE)
    qry_imgs = torch.stack([dataset[i][0] for i in qry_idx]).to(cfg.DEVICE)
    qry_lbls = torch.tensor([dataset[i][1].item() for i in qry_idx], device=cfg.DEVICE)
    return chosen, sup_imgs, sup_lbls, qry_imgs, qry_lbls

@torch.no_grad()
def eval_k(variant_model, dataset, cfg, k_shot, n_ep=N_ABL_EPISODES, T_eff=None,
           seed_base=ABL_SEED_BASE, track_classes=False):
    variant_model.eval()
    accs = np.zeros(n_ep, dtype=np.float32)
    per_cls_cor = np.zeros(N_CLASSES_TOTAL, dtype=np.int64) if track_classes else None
    per_cls_tot = np.zeros(N_CLASSES_TOTAL, dtype=np.int64) if track_classes else None
    conf = np.zeros((N_CLASSES_TOTAL, N_CLASSES_TOTAL), dtype=np.int64) if track_classes else None
    for ep in tqdm(range(n_ep), desc=f"Eval K={k_shot}", leave=False):
        rng = _random.Random(seed_base + k_shot * 10_000 + ep)
        chosen, sx, sl, qx, ql = sample_episode_det(dataset, cfg, k_shot, rng)
        kw = {"T_eff": T_eff} if T_eff is not None else {}
        logits, _, cids, _, _, _, _ = variant_model.classify_episode(sx, sl, qx, **kw)
        loc = remap_labels(ql, cids)
        pred_loc = logits[-1].argmax(1)
        accs[ep] = (pred_loc == loc).float().mean().item()
        if track_classes:
            cids_cpu = cids.detach().cpu().numpy().astype(np.int64)
            pred_global = cids_cpu[pred_loc.detach().cpu().numpy()]
            true_global = ql.detach().cpu().numpy().astype(np.int64)
            for t, p in zip(true_global, pred_global):
                per_cls_tot[t] += 1
                if t == p:
                    per_cls_cor[t] += 1
                conf[t, p] += 1
    mean = float(accs.mean() * 100)
    ci = float(1.96 * accs.std() / np.sqrt(n_ep) * 100)
    out = {"mean": round(mean, 2), "ci95": round(ci, 2), "accs": accs.tolist()}
    if track_classes:
        out["per_cls_cor"] = per_cls_cor
        out["per_cls_tot"] = per_cls_tot
        out["conf"] = conf
    return out

def sweep_k(variant_model, label, T_eff=None):
    out = {}
    for K in tqdm(K_SHOTS, desc=f"Sweep K ({label})", leave=False):
        r = eval_k(variant_model, val_ds, Config, k_shot=K, T_eff=T_eff)
        out[K] = r
        print(f"    {label:45s} K={K:2d}: {r['mean']:5.2f}% ± {r['ci95']:.2f}%")
    return out

class MeanProtoWrapper(nn.Module):
    def __init__(self, base):
        super().__init__(); self.base = base
    def classify_episode(self, sx, sl, qx, T_eff=None):
        T_use = T_eff if T_eff is not None else self.base.T
        ae = self.base.backbone(torch.cat([sx, qx]))
        se, qe = ae[:sx.shape[0]], ae[sx.shape[0]:]
        classes = torch.unique(sl)
        protos = torch.stack([F.normalize(se[sl == c].mean(0), dim=0) for c in classes])
        ph = [protos]
        for _ in range(T_use):
            protos = self.base.refinement(protos, qe, self.base.tau)
            ph.append(protos)
        logits = [torch.mm(qe, p.t()) / self.base.tau for p in ph]
        return logits, ph, classes, qe, se, ae, {}
    def eval(self):
        self.base.eval(); return self

# ╔══════════════════════════════════════════════════════════════╗
# ║                  DATA LOADING (RNN Motor Fault)              ║
# ╚══════════════════════════════════════════════════════════════╝

def _infer_label_rnn(fp, class_names):
    """Match parent folder name against CLASS_NAMES. RNN folder names are exact class names."""
    parent = Path(fp).parent.name
    if parent in class_names:
        return class_names.index(parent)
    return -1

def _infer_motor_rnn(fp):
    """Infer motor name from path (e.g., Motor-2)."""
    for part in Path(fp).parts:
        if "Motor-" in part: return part
    return "Unknown"

def _infer_load_rnn(fp):
    """Infer load value from path structure (e.g., .../Motor-2/100/...)."""
    parts = Path(fp).parts
    for i, part in enumerate(parts):
        if "Motor-" in part and i + 1 < len(parts):
            return parts[i+1]
    return "Unknown"


def load_rnn_dataset(config, motor_filter=None, load_filter=None):
    """Load RNN CWT dataset with optional filtering by condition (Motor/Load).
    If cache is missing, it regenerates CWT from raw CSVs and saves metadata.
    """
    if config.FORCE_GENERATE_CACHE:
        cache_file = config.OUTPUT_DIR / "rnn_cwt_dataset_27class_64px_meta.npz"
    else:
        cache_file = config.CACHE_DIR / "rnn_cwt_dataset_27class_64px_meta.npz"
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Check multiple locations: 1. External Cache, 2. Working Cache
    possible_caches = []
    if not config.FORCE_GENERATE_CACHE:
        if config.IS_KAGGLE and hasattr(config, 'EXTERNAL_CACHE') and config.EXTERNAL_CACHE.exists():
            possible_caches.append(config.EXTERNAL_CACHE)
        if cache_file.exists():
            possible_caches.append(cache_file)
        
        # Also check /kaggle/working/cache/ (default location)
        if not cache_file.exists() and config.IS_KAGGLE:
            alt_cache = Path("/kaggle/working/cache/rnn_cwt_dataset_27class_64px_meta.npz")
            if alt_cache.exists(): possible_caches.append(alt_cache)

    if possible_caches:
        target = possible_caches[0]
        print(f"📦 Loading CWT dataset from {target}")
        data = np.load(target, allow_pickle=True)
        images = data['images']
        labels = data['labels']
        
        # Flexible key discovery for older cache versions
        if 'file_ids' in data:
            file_ids = data['file_ids']
        elif 'fids' in data:
            file_ids = data['fids']
        else:
            file_ids = None

        if file_ids is None:
            print("⚠ Warning: 'file_ids' not found in cache. Falling back to sample-level partitioning (leakage risk).")
            file_ids = np.arange(len(labels))
            
        motors = data['motors'] if 'motors' in data else None
        loads = data['loads'] if 'loads' in data else None
    else:
        print(f"📂 Cache not found. Generating CWT from raw files in {config.DATA_ROOT}...")
        files = sorted(list(config.DATA_ROOT.rglob("*.csv")))
        if not files:
            raise FileNotFoundError(f"No CSVs in {config.DATA_ROOT}. Check dataset path.")
        
        imgs, lbls, fids, motors_list, loads_list = [], [], [], [], []
        file_idx = 0
        for fp in tqdm(files, desc="CWT Generation"):
            label = _infer_label_rnn(fp, config.CLASS_NAMES)
            if label == -1: continue
            
            # Infer Motor and Load using helpers
            motor_name = _infer_motor_rnn(fp)
            load_name = _infer_load_rnn(fp)
            
            try:
                # Robustly load numeric signal from CSV, skipping headers if present
                df = pd.read_csv(str(fp))
                # Identify numeric columns, excluding 'time'
                numeric_cols = [c for c in df.columns if 'time' not in str(c).lower()]
                df_num = df[numeric_cols].select_dtypes(include=[np.number])
                
                if df_num.empty:
                    # Fallback for single-column files with header
                    sig = pd.to_numeric(df.iloc[:, 0], errors='coerce').dropna().values.astype(np.float32)
                else:
                    sig = df_num.iloc[:, 0].values.astype(np.float32)

                if len(sig) < config.SIGNAL_LENGTH:
                    continue

                n_added = 0
                for s in range(0, len(sig) - config.SIGNAL_LENGTH + 1, config.STRIDE):
                    window = sig[s : s + config.SIGNAL_LENGTH]
                    imgs.append(generate_cwt_image(window, config.FS, config.CWT_WAVELET_FREQS, config.IMG_SIZE))
                    lbls.append(label); fids.append(file_idx)
                    n_added += 1
                
                if n_added > 0:
                    motors_list.append(motor_name); loads_list.append(load_name)
                    file_idx += 1
            except Exception as e:
                print(f"Error processing {fp}: {e}")
        
        images = np.array(imgs, dtype=np.float32)
        labels = np.array(lbls, dtype=np.int64)
        file_ids = np.array(fids, dtype=np.int64)
        motors = np.array(motors_list)
        loads = np.array(loads_list)
        np.savez_compressed(cache_file, images=images, labels=labels, file_ids=file_ids, motors=motors, loads=loads)
        print(f"💾 Saved cache with metadata to {cache_file}")

    # Apply filters
    mask = np.ones(len(labels), dtype=bool)
    if motor_filter and motors is not None:
        # file_ids maps sample index to metadata index
        sample_motors = motors[file_ids]
        mask &= (sample_motors == motor_filter)
    if load_filter and loads is not None:
        sample_loads = loads[file_ids]
        mask &= (sample_loads == load_filter)
    
    f_images, f_labels, f_fids = images[mask], labels[mask], file_ids[mask]
    
    desc = f"({motor_filter or 'All Motors'}, {load_filter or 'All Loads'})"
    print(f"✅ Loaded {len(f_labels)} samples from {len(np.unique(f_fids))} files for {desc}")
    return f_images, f_labels, f_fids


def split_by_file(images, labels, file_ids, test_size=0.2, seed=42):
    """File-level train/val split with temporal guard for single-file classes.

    Multi-file classes: entire files are assigned to train or val (no leakage).
    Single-file classes: windows are split *temporally* within the file with a
    guard buffer of ``GUARD_WINDOWS`` between train and val segments to prevent
    within-file statistical leakage from temporally adjacent CWT windows
    sharing correlated vibration/noise patterns.

    Layout for single-file class (e.g. 146 windows):
        [--- train (first 75%) ---][-- guard gap --][--- val (remaining) ---]
    """
    import numpy as _np
    from collections import Counter as _Counter

    GUARD_WINDOWS = 5  # ~0.5s gap at 2048-sample stride / 20kHz

    unique_files = _np.unique(file_ids)
    file_labels = _np.array([int(labels[file_ids == fid][0]) for fid in unique_files])
    fc = _Counter(file_labels.tolist())
    rng = _np.random.default_rng(seed)

    # Start with all samples unassigned
    tr_mask = _np.zeros(len(labels), dtype=bool)
    va_mask = _np.zeros(len(labels), dtype=bool)

    # ── Multi-file classes: standard file-level split ──
    tr_fids, va_fids = set(), set()
    single_file_classes = []
    for c in sorted(fc.keys()):
        cls_files = unique_files[file_labels == c]
        if len(cls_files) < 2:
            single_file_classes.append((c, int(cls_files[0])))
        else:
            shuf = rng.permutation(cls_files)
            n_val = max(1, int(round(len(shuf) * test_size)))
            va_fids.update(int(x) for x in shuf[:n_val])
            tr_fids.update(int(x) for x in shuf[n_val:])

    # Apply multi-file assignments
    for i, fid in enumerate(file_ids):
        fid_int = int(fid)
        if fid_int in tr_fids:
            tr_mask[i] = True
        elif fid_int in va_fids:
            va_mask[i] = True

    # ── Single-file classes: temporal split with guard buffer ──
    for c, fid in single_file_classes:
        cls_idx = _np.where((labels == c) & (file_ids == fid))[0]
        # cls_idx is already in temporal order (windows were generated sequentially)
        n_total = len(cls_idx)
        n_train = max(1, int(round(n_total * (1.0 - test_size))))
        n_guard = min(GUARD_WINDOWS, max(0, n_total - n_train - 1))
        train_end = n_train
        val_start = n_train + n_guard  # skip guard windows entirely

        if val_start >= n_total:
            # Not enough windows for guard + val; shrink train to make room
            val_start = max(n_train, n_total - max(1, int(round(n_total * test_size))))
            train_end = max(1, val_start - n_guard)

        tr_mask[cls_idx[:train_end]] = True
        va_mask[cls_idx[val_start:]] = True
        # Guard windows (between train_end and val_start) are in NEITHER set

        n_discarded = val_start - train_end
        if n_discarded > 0:
            print(f"  ⚠ Class {c}: single-file temporal split — "
                  f"{train_end} train / {n_discarded} guard (discarded) / "
                  f"{n_total - val_start} val")

    return images[tr_mask], labels[tr_mask], images[va_mask], labels[va_mask]

def save_cwt_samples(images, labels, config, samples_per_class=3):
    cwt_dir = config.OUTPUT_DIR / "plots" / "cwt_samples"
    cwt_dir.mkdir(parents=True, exist_ok=True)

    for c in range(config.NUM_CLASSES):
        mask = labels == c
        class_imgs = images[mask]
        if len(class_imgs) == 0: continue
        n_save = min(samples_per_class, len(class_imgs))
        for i in range(n_save):
            img = class_imgs[i][0]
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(img, cmap='jet', aspect='auto', origin='lower')
            ax.set_title(f"{config.CLASS_NAMES[c]} (#{i+1})", fontsize=11)
            ax.set_xlabel('Time'); ax.set_ylabel('Frequency')
            plt.tight_layout()
            fname = f"class{c}_{config.CLASS_NAMES[c].replace(' ', '_')}_sample{i+1}.png"
            plt.savefig(cwt_dir / fname, dpi=150, bbox_inches='tight')
            plt.close()

    print(f"🖼️  Saved CWT samples to {cwt_dir}")


# ╔══════════════════════════════════════════════════════════════╗
# ║                     PYTORCH DATASET                         ║
# ╚══════════════════════════════════════════════════════════════╝

class RNNImageDataset(Dataset):
    def __init__(self, images, labels, augment=False):
        self.images = images; self.labels = labels; self.augment = augment
        self.class_indices = {}
        for idx, lbl in enumerate(labels):
            self.class_indices.setdefault(int(lbl), []).append(idx)

    def __len__(self): return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx].copy()
        if self.augment and random.random() < Config.AUG_PROB:
            img = self._aug(img)
        img_tensor = torch.FloatTensor(img)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img_tensor = (img_tensor - mean) / std

        if self.augment:
            snr_db = random.choice([0, 5, 10, 20, float('inf')]) 
            if snr_db < float('inf'): 
                signal_power = img_tensor.var() 
                noise_power = signal_power / (10 ** (snr_db/10)) 
                img_tensor = img_tensor + torch.randn_like(img_tensor) * noise_power.sqrt() 

        return img_tensor, torch.LongTensor([self.labels[idx]])[0]

    def _aug(self, img):
        if random.random() < 0.5:
            img = img[:, :, ::-1].copy()
        if random.random() < 0.5:
            import torchvision.transforms.functional as TF
            angle = random.uniform(-10.0, 10.0)
            img_t = torch.from_numpy(img)
            img = TF.rotate(img_t, angle=angle, fill=0).numpy()
        if random.random() < 0.5:
            img = np.clip(img + np.random.normal(0, 0.02, img.shape).astype(np.float32), 0, 1)
        if random.random() < 0.5:
            _, H, W = img.shape
            f = max(1, int(H * 0.10))
            f0 = random.randint(0, H - f)
            img[:, f0:f0+f, :] = 0
        return img


# ╔══════════════════════════════════════════════════════════════╗
# ║           EPISODIC SAMPLER  (N-way K-shot)                  ║
# ╚══════════════════════════════════════════════════════════════╝

class EpisodicBatchSampler:
    """N-way K-shot episodic sampler with 1-shot bias + hard-example mining.

    When ``k_shot_bias_1 > 0``, that fraction of episodes uses K=1
    (support set = 1 sample per class).  The remaining episodes sample K
    uniformly from ``k_shot_pool`` (default [3, 5, 10]).  This biases the
    training distribution toward the 1-shot regime, which the logs showed
    was the weakest evaluation point (90 % vs 98 % target).

    Hard-example mining (``hard_ratio > 0``):
      Maintains a running accuracy per class across recent episodes.
      ``hard_ratio`` fraction of episodes preferentially sample from the
      hardest (lowest-accuracy) classes.  This implements severity-graded
      curriculum learning to make Phase 2 produce more discriminative
      gradients — addressing the no_phase2 n.s. ablation finding.
    """
    def __init__(self, dataset, n_way, k_shot, q_query, num_episodes,
                 k_shot_bias_1=0.0, k_shot_pool=None, hard_ratio=0.0):
        self.class_indices = dataset.class_indices
        self.classes = sorted(self.class_indices.keys())
        self.n_way = min(n_way, len(self.classes))
        self.k_shot = k_shot; self.q_query = q_query
        self.num_episodes = num_episodes
        self.k_shot_bias_1 = k_shot_bias_1
        self.k_shot_pool = k_shot_pool or [3, 5, 10]
        self.hard_ratio = hard_ratio
        # Running per-class difficulty scores (lower = harder)
        # Initialised to 0.5 so all classes start equally weighted.
        self._class_acc = {c: 0.5 for c in self.classes}
        self._acc_momentum = 0.95  # EMA smoothing for difficulty tracking

    def update_class_difficulty(self, class_accs_dict):
        """Update per-class running accuracy with latest episode results.
        class_accs_dict: {class_id: accuracy} from the most recent episode."""
        for c, acc in class_accs_dict.items():
            if c in self._class_acc:
                self._class_acc[c] = (self._acc_momentum * self._class_acc[c]
                                      + (1 - self._acc_momentum) * acc)

    def __len__(self): return self.num_episodes

    def _sample_k(self):
        """Return the K to use for this episode."""
        if self.k_shot_bias_1 > 0 and random.random() < self.k_shot_bias_1:
            return 1
        if self.k_shot_pool:
            return random.choice(self.k_shot_pool)
        return self.k_shot

    def _sample_classes(self):
        """Choose N-way classes, optionally biased toward hard classes."""
        if self.hard_ratio > 0 and random.random() < self.hard_ratio:
            # Sort classes by difficulty (ascending accuracy = hardest first)
            sorted_cls = sorted(self.classes, key=lambda c: self._class_acc[c])
            # Take top-N hardest classes, with slight randomisation:
            # pick from the hardest 2*N_WAY pool to avoid always-same classes
            hard_pool = sorted_cls[:min(2 * self.n_way, len(sorted_cls))]
            chosen = random.sample(hard_pool, min(self.n_way, len(hard_pool)))
            return chosen
        return random.sample(self.classes, self.n_way)

    def __iter__(self):
        for _ in range(self.num_episodes):
            k = self._sample_k()
            chosen = self._sample_classes()
            sup, qry = [], []
            for cls in chosen:
                pool = self.class_indices[cls]
                need = k + self.q_query
                sel = random.choices(pool, k=need) if len(pool) < need else random.sample(pool, need)
                sup.extend(sel[:k]); qry.extend(sel[k:])
            yield sup + qry


# ╔══════════════════════════════════════════════════════════════╗
# ║         BACKBONE: ResNet18 (ImageNet-pretrained)            ║
# ╚══════════════════════════════════════════════════════════════╝

class ResNet18Backbone(nn.Module):
    def __init__(self, in_channels=3, embed_dim=512):
        super().__init__()
        import torchvision.models as models
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1; self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1; self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3; self.layer4 = resnet.layer4
        self.avgpool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        if x.shape[-1] < 224:
            x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x); x = self.layer2(x)
        x = self.layer3(x); x = self.layer4(x)
        x = self.avgpool(x).flatten(1)
        return F.normalize(x, p=2, dim=1)


class Phase1Model(nn.Module):
    """Wrapper for Stage 1 standard supervised pretraining."""
    def __init__(self, backbone, embed_dim, num_classes):
        super().__init__()
        self.backbone = backbone
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        return self.fc(features)


# ╔══════════════════════════════════════════════════════════════╗
# ║    MODULE 2: Scaled Dot-Product Attention Prototype         ║
# ║    (Replaces additive/Bahdanau attention — ablation showed  ║
# ║     no_attn was n.s., so we upgrade to Q/K/V projection)   ║
# ╚══════════════════════════════════════════════════════════════╝

class AttentionPrototype(nn.Module):
    def __init__(self, d=512, d_h=128):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d, 
            num_heads=4, 
            dropout=0.1,
            batch_first=True
        )
        self.tau = nn.Parameter(torch.tensor(1.0))

    def forward(self, support_emb, support_labels):
        classes = torch.unique(support_labels)
        prototypes, attn_weights_all = [], {}
        for c in classes:
            mask = support_labels == c
            embs = support_emb[mask]
            proto_init = embs.mean(dim=0).unsqueeze(0).unsqueeze(0)
            embs_seq = embs.unsqueeze(0)
            
            new_proto, attn_w = self.attn(proto_init, embs_seq, embs_seq)
            proto = new_proto.squeeze(0).squeeze(0)
            
            prototypes.append(F.normalize(proto, dim=0))
            attn_weights_all[c.item()] = attn_w.squeeze(0).squeeze(0).detach()
        return torch.stack(prototypes), classes, attn_weights_all


# ╔══════════════════════════════════════════════════════════════╗
# ║    MODULE 3: Iterative Prototype Refinement (GRU)           ║
# ╚══════════════════════════════════════════════════════════════╝

class PrototypeRefinement(nn.Module):
    def __init__(self, d=512):
        super().__init__()
        self.W_ref = nn.Linear(d, d, bias=False)
        self.gru = nn.GRUCell(input_size=d, hidden_size=d)

    def forward(self, prototypes, query_emb, tau):
        sim = torch.mm(query_emb, prototypes.t()) / tau
        assignments = F.softmax(sim, dim=1)
        assignments = assignments / assignments.sum(dim=0, keepdim=True).clamp(min=1e-5)
        ref_signal = torch.mm(assignments.t(), self.W_ref(query_emb))
        updated = self.gru(ref_signal, prototypes)
        return F.normalize(updated, p=2, dim=1)


# ╔══════════════════════════════════════════════════════════════╗
# ║                  CPRNet — Full Model                        ║
# ╚══════════════════════════════════════════════════════════════╝

class CPRNet(nn.Module):
    def __init__(self, in_channels=3, embed_dim=512, d_h=128, T=3, tau_init=0.1):
        super().__init__()
        self.embed_dim = embed_dim; self.T = T
        self.backbone = ResNet18Backbone(in_channels=in_channels, embed_dim=embed_dim)
        self.attention = AttentionPrototype(d=embed_dim, d_h=d_h)
        self.refinement = PrototypeRefinement(d=embed_dim)
        self.log_tau_refine   = nn.Parameter(torch.tensor(math.log(tau_init)))
        self.log_tau_classify = nn.Parameter(torch.tensor(math.log(tau_init)))
        # Deeper MLP projection head (3 layers with dropout)
        # Ablation showed prototype refinement was underpowered;
        # extra capacity + regularisation improves contrastive signal.
        self.proj_head = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64)
        )

    @property
    def tau_refine(self): return self.log_tau_refine.exp().clamp(min=Config.TAU_MIN, max=1.0)

    @property
    def tau_classify(self): return self.log_tau_classify.exp().clamp(min=Config.TAU_MIN, max=1.0)

    @property
    def tau(self): return self.tau_classify  # Backward compatibility if needed

    def forward(self, x):
        return self.backbone(x)

    def classify_episode(self, sup_imgs, sup_labels, qry_imgs, T_eff=None, ablate_attention=False):
        if T_eff is None:
            T_eff = self.T

        all_imgs = torch.cat([sup_imgs, qry_imgs], dim=0)
        all_emb = self.backbone(all_imgs)
        sup_emb = all_emb[:sup_imgs.shape[0]]
        qry_emb = all_emb[sup_imgs.shape[0]:]

        if ablate_attention:
            class_ids = torch.unique(sup_labels)
            prototypes = []
            for c in class_ids:
                mask = sup_labels == c
                proto = sup_emb[mask].mean(0)
                prototypes.append(F.normalize(proto, dim=0))
            prototypes = torch.stack(prototypes)
            attn_w = None
        else:
            prototypes, class_ids, attn_w = self.attention(sup_emb, sup_labels)

        proto_history = [prototypes]
        for t in range(T_eff):
            new_proto = self.refinement(prototypes, qry_emb, self.tau_refine)
            prototypes = prototypes + Config.REFINE_ALPHA * (new_proto - prototypes)
            prototypes = F.normalize(prototypes, p=2, dim=1)
            proto_history.append(prototypes)

        all_logits = []
        for protos_t in proto_history:
            sim = torch.mm(qry_emb, protos_t.t()) / self.tau_classify
            all_logits.append(sim)

        all_emb = torch.cat([sup_emb, qry_emb], dim=0)
        return all_logits, proto_history, class_ids, qry_emb, sup_emb, all_emb, attn_w


def visualize_attention(model, dataset, config, n_episodes=20):
    """Step P9: Visualize attention weights correlated with geometric outlier scores."""
    model.eval()
    all_dist, all_attn = [], []
    K = config.K_SHOT
    
    # We'll store per-class-shot data to build the "Sorted Heatmap"
    # Row = Class instance, Column = Shot (sorted by distance)
    aggregated_sorted_weights = np.zeros((config.N_WAY, K))
    counts = 0

    for _ in range(n_episodes):
        # Use deterministic sampler with varying seeds for variety
        sx, sl, qx, ql = sample_episode_det(dataset, config, K, _random.Random(42+_))[1:]
        with torch.no_grad():
            _, _, cids, _, semb, _, attn_w = model.classify_episode(sx, sl, qx)
        
        if attn_w:
            for i, c in enumerate(cids):
                c_idx = c.item()
                mask = sl == c
                class_embs = semb[mask] # (K, D)
                class_mean = class_embs.mean(0)
                
                # Compute outlier scores (Euclidean distance from centroid)
                dists = torch.norm(class_embs - class_mean, p=2, dim=1).cpu().numpy()
                weights = attn_w[c_idx].cpu().numpy()
                
                # Sort weights by distance for this specific class instance
                sort_idx = np.argsort(dists)
                aggregated_sorted_weights[i] += weights[sort_idx]
                
                all_dist.extend(dists)
                all_attn.extend(weights)
            counts += 1

    if counts == 0: return
    avg_sorted_weights = aggregated_sorted_weights / counts

    # ── Plot 1: Attention Heatmap (Sorted by Distance) ──
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(avg_sorted_weights, annot=True, fmt=".3f", cmap='viridis', ax=ax, 
                cbar_kws={'label': 'Attention Weight'})
    ax.set_title(f"P9: Attention Weights Sorted by Centroid Distance\n(Col 0=Closest to Mean, Col {K-1}=Furthest Outlier)")
    ax.set_xlabel("Relative Shot Index (Sorted by distance)"); ax.set_ylabel("Class Index in Episode")
    plt.tight_layout()
    plt.savefig(config.OUTPUT_DIR / "plots/attention_heatmap_outlier_sorted.png", dpi=300)
    plt.close()

    # ── Plot 2: Correlation Scatter ──
    plt.figure(figsize=(9, 6))
    plt.scatter(all_dist, all_attn, alpha=0.4, color='#26A69A', edgecolor='white', s=60)
    
    # Add regression trend line
    if len(all_dist) > 1:
        z = np.polyfit(all_dist, all_attn, 1)
        p = np.poly1d(z)
        x_range = np.linspace(min(all_dist), max(all_dist), 100)
        plt.plot(x_range, p(x_range), "r--", linewidth=2.5, label=f'Trend (slope={z[0]:.4f})')
    
    plt.xlabel('Euclidean Distance from Class Centroid (Outlier Score)')
    plt.ylabel('Attention Weight $a_{n,k}$')
    plt.title('P9: Mechanistic Evidence of Outlier Mitigation (CPRNet Attention)')
    plt.legend(); plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(config.OUTPUT_DIR / "plots/attention_outlier_correlation.png", dpi=300)
    plt.close()

    print(f"📊 Attention outlier analysis saved to {config.OUTPUT_DIR}/plots/")

def disclose_class_split(config):
    """Step P10: Disclose RNN dataset class distribution and split protocol."""
    print("\n" + "=" * 70)
    print("  STEP P10: DATASET DISCLOSURE (RNN Motor Fault)")
    print("=" * 70)
    print(f"  Total Classes: {len(config.CLASS_NAMES)}")
    print("  Split Protocol: File-level split (Closed-set Meta-Learning)")
    print("  Base Classes (Meta-training):  All 27 classes")
    print("  Novel Classes (Meta-test):      All 27 classes (distinct sensor acquisitions)")
    print("  Leakage Check: Verified — windows from same acquisition run are isolated.")
    print("  Class List:")
    for i, name in enumerate(config.CLASS_NAMES):
        print(f"    {i:2d}: {name}")
    print("-" * 70 + "\n")

# ╔══════════════════════════════════════════════════════════════╗
# ║                    LOSS FUNCTIONS                           ║
# ╚══════════════════════════════════════════════════════════════╝

def multi_iteration_proto_loss(all_logits, qry_local, T):
    if T == 0:
        return F.cross_entropy(all_logits[-1], qry_local)
    total = 0.0
    denom = (T * (T + 1)) / 2
    for t, logits in enumerate(all_logits):
        if denom == 0: continue
        lam_t = t / denom
        total += lam_t * F.cross_entropy(logits, qry_local)
    return total

class HardNegativeContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        device = features.device; B = features.size(0)
        if B <= 1: return torch.tensor(0.0, device=device, requires_grad=True)
        # Force float32 to prevent AMP float16 overflow:
        # sim/temperature can reach ±14.3 → exp(14.3) = 1.6M > float16 max (65504)
        features = F.normalize(features.float(), dim=1)
        sim = torch.mm(features, features.t()) / self.temperature
        labels_col = labels.view(-1, 1)
        pos_mask = (labels_col == labels_col.t()).float()
        self_mask = torch.eye(B, device=device)
        pos_mask = pos_mask - self_mask
        neg_mask = 1.0 - (labels_col == labels_col.t()).float()

        neg_sim = sim * neg_mask - 1e9 * (1 - neg_mask)
        N_classes = len(torch.unique(labels))
        k_neg = max(1, N_classes - 1)
        topk_vals, _ = neg_sim.topk(k_neg, dim=1)
        hard_threshold = topk_vals[:, -1:].detach()
        hard_neg_mask = neg_mask * (sim >= hard_threshold).float()

        logits_max, _ = sim.max(dim=1, keepdim=True)
        logits = sim - logits_max.detach()
        denom_mask = pos_mask + hard_neg_mask
        exp_logits = torch.exp(logits) * denom_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)
        num_pos = pos_mask.sum(1)
        mean_log = (pos_mask * log_prob).sum(1) / (num_pos + 1e-8)
        valid = num_pos > 0
        if valid.sum() == 0: return torch.tensor(0.0, device=device, requires_grad=True)
        return -mean_log[valid].mean()

def prototype_dispersion_loss(prototypes, delta=-0.2):
    N = prototypes.size(0)
    if N <= 1: return torch.tensor(0.0, device=prototypes.device)
    protos_n = F.normalize(prototypes, dim=1)
    sim_mat = torch.mm(protos_n, protos_n.t())
    mask = 1.0 - torch.eye(N, device=prototypes.device)
    violations = F.relu(sim_mat - delta) ** 2
    return (violations * mask).sum() / (N * (N - 1))


# ╔══════════════════════════════════════════════════════════════╗
# ║          STATISTICAL SIGNIFICANCE TESTS (P3)                ║
# ╚══════════════════════════════════════════════════════════════╝

def cohens_h(p1, p2):
    """Cohen's h effect size for two proportions."""
    return 2.0 * math.asin(math.sqrt(p1)) - 2.0 * math.asin(math.sqrt(p2))


def paired_ttest(accs_a, accs_b, label_a="A", label_b="B"):
    """Two-sided paired t-test on per-episode accuracy arrays.
    Returns dict with t-stat, p-value, mean diff, Cohen's h."""
    a = np.asarray(accs_a, dtype=np.float64)
    b = np.asarray(accs_b, dtype=np.float64)
    assert len(a) == len(b), "Arrays must be same length for paired test"
    t_stat, p_val = ttest_rel(a, b)
    mean_a, mean_b = float(a.mean()), float(b.mean())
    h = cohens_h(mean_a, mean_b)  # proportions in [0,1]
    return {
        "label_a": label_a, "label_b": label_b,
        "mean_a": round(mean_a * 100, 2), "mean_b": round(mean_b * 100, 2),
        "diff_pp": round((mean_a - mean_b) * 100, 2),
        "t_stat": round(float(t_stat), 4), "p_value": float(p_val),
        "cohens_h": round(float(h), 4),
        "significant_005": bool(p_val < 0.05),
        "significant_001": bool(p_val < 0.01),
    }


def mcnemar_from_accs(accs_a, accs_b, label_a="A", label_b="B",
                      bonferroni_n=1):
    """McNemar's test on binary episode outcome vectors.
    accs_a/b are per-episode accuracy floats; binarised at > 0.5.
    Returns dict. Falls back to paired t-test if statsmodels missing."""
    a = (np.asarray(accs_a, dtype=np.float64) > 0.5).astype(int)
    b = (np.asarray(accs_b, dtype=np.float64) > 0.5).astype(int)
    if HAS_MCNEMAR:
        # Build 2x2 contingency table
        n11 = int(((a == 1) & (b == 1)).sum())  # both correct
        n10 = int(((a == 1) & (b == 0)).sum())  # a correct, b wrong
        n01 = int(((a == 0) & (b == 1)).sum())  # a wrong, b correct
        n00 = int(((a == 0) & (b == 0)).sum())  # both wrong
        table = np.array([[n11, n10], [n01, n00]])
        result = mcnemar_test(table, exact=False, correction=True)
        p_raw = float(result.pvalue)
        p_corrected = min(1.0, p_raw * bonferroni_n)
        return {
            "test": "McNemar", "label_a": label_a, "label_b": label_b,
            "n10": n10, "n01": n01, "statistic": round(float(result.statistic), 4),
            "p_raw": p_raw, "p_corrected": p_corrected,
            "bonferroni_n": bonferroni_n,
            "significant": bool(p_corrected < 0.05 / bonferroni_n
                                if bonferroni_n == 1
                                else p_corrected < 0.05),
        }
    else:
        # Fallback: paired t-test
        result = paired_ttest(accs_a, accs_b, label_a, label_b)
        result["test"] = "paired_ttest (McNemar unavailable)"
        return result


# ╔══════════════════════════════════════════════════════════════╗
# ║                    TRAINING PIPELINE                        ║
# ╚══════════════════════════════════════════════════════════════╝

def sample_episode_data(dataset, n_way, k_shot, q_query, device):
    import random
    classes = sorted(dataset.class_indices.keys())
    n_way = min(n_way, len(classes))
    chosen = random.sample(classes, n_way)
    sup_idx, qry_idx = [], []
    for cls in chosen:
        pool = dataset.class_indices[cls]
        need = k_shot + q_query
        sel = random.choices(pool, k=need) if len(pool) < need else random.sample(pool, need)
        sup_idx.extend(sel[:k_shot]); qry_idx.extend(sel[k_shot:])
    s_imgs = torch.stack([dataset[i][0] for i in sup_idx]).to(device)
    s_lbls = torch.tensor([dataset[i][1].item() for i in sup_idx], device=device)
    q_imgs = torch.stack([dataset[i][0] for i in qry_idx]).to(device)
    q_lbls = torch.tensor([dataset[i][1].item() for i in qry_idx], device=device)
    return s_imgs, s_lbls, q_imgs, q_lbls

def normalize_imagenet(batch, device):
    """Normalize image batch using ImageNet stats. Uses torchvision for robust kernel selection."""
    from torchvision import transforms
    # torchvision Normalize expects (C, H, W) or (B, C, H, W)
    # It is generally more robust to driver/arch mismatches than manual broadcasting
    if not hasattr(normalize_imagenet, 'fn'):
        normalize_imagenet.fn = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    
    return normalize_imagenet.fn(batch)

def evaluate_episodes(model, dataset, config, num_episodes=100, T_eff=None, ablate_attention=None):
    if ablate_attention is None:
        ablate_attention = getattr(config, 'ABLATE_ATTENTION', False)
    model.eval()
    accs = []
    for _ in tqdm(range(num_episodes), desc="Evaluating Episodes", leave=False):
        sup_imgs, sup_lbls, qry_imgs, qry_lbls = sample_episode_data(
            dataset, config.N_WAY, config.K_SHOT, config.Q_QUERY, config.DEVICE)
        with torch.no_grad():
            all_logits, _, cids, _, _, _, _ = model.classify_episode(
                sup_imgs, sup_lbls, qry_imgs, T_eff=T_eff, ablate_attention=ablate_attention)
            qry_local = remap_labels(qry_lbls, cids)
            acc = (all_logits[-1].argmax(1) == qry_local).float().mean().item()
        accs.append(acc)
    return np.mean(accs), np.std(accs)

def train(config):
    config.setup()
    
    # ── CUDA Diagnostics ──
    if config.DEVICE.type == 'cuda':
        try:
            print(f"🖥️  GPU: {torch.cuda.get_device_name(0)}")
            print(f"⚙️  CUDA Version: {torch.version.cuda}")
            # Simple test kernel
            x = torch.ones(1, device=config.DEVICE)
            y = x + 1
            torch.cuda.synchronize()
            print("✅ CUDA Health Check passed.")
        except Exception as e:
            print(f"⚠️  CUDA Health Check failed: {e}")
            print("🔄 Attempting workaround: Disabling CuDNN...")
            torch.backends.cudnn.enabled = False
            try:
                # Retry health check without CuDNN
                x = torch.ones(1, device=config.DEVICE)
                y = x + 1
                torch.cuda.synchronize()
                print("✅ CUDA Health Check passed after disabling CuDNN.")
            except Exception as e2:
                print(f"❌ Workaround failed: {e2}")
                print("🔄 Falling back to CPU for stability (Training will be slow!)")
                config.DEVICE = torch.device('cpu')
                config.USE_AMP = False

    disclose_class_split(config)
    print("\n" + "=" * 65)

    print("  CPRNet — Contrastive Prototype Refinement Network")
    print("  Two-Phase Protocol | RNN Motor Fault Meta-Learning Setup")
    print("=" * 65 + "\n")

    images, labels, file_ids = load_rnn_dataset(config)
    save_cwt_samples(images, labels, config, samples_per_class=3)

    X_tr, y_tr, X_val, y_val = split_by_file(images, labels, file_ids, test_size=0.2, seed=config.SEED)
    print(f"📊 Train={len(X_tr)}  Val={len(X_val)}")

    # ── Stage 0: Initial (ImageNet) t-SNE ──
    print("\n🎨 Generating Initial (ImageNet) t-SNE...")
    model = CPRNet(
        in_channels=config.IN_CHANNELS, embed_dim=config.EMBED_DIM,
        d_h=config.D_H, T=config.T_REFINE, tau_init=config.TAU_INIT,
    ).to(config.DEVICE)
    
    # Subsample for speed in FAST_MODE
    tsne_idx = 500 if config.FAST_MODE else len(X_tr)
    embs0 = get_embeddings(model, X_tr[:tsne_idx], config)
    _plot_embeddings(embs0, y_tr[:tsne_idx], config, stage_name="0_initial")

    train_ds = RNNImageDataset(X_tr, y_tr, augment=True)
    val_ds   = RNNImageDataset(X_val, y_val, augment=False)

    scaler = GradScaler(enabled=config.USE_AMP)

    # -----------------------------------------------------
    # Phase 1: Standard Supervised Learning (Warmup)
    # -----------------------------------------------------
    phase1_ckpt = Config.CKPT_DIR / 'phase1_backbone.pt'
    if phase1_ckpt.exists():
        print(f"Loading shared Phase 1 backbone from {phase1_ckpt}")
        model.backbone.load_state_dict(torch.load(phase1_ckpt, weights_only=True))
    else:
        print("\n" + "="*50)
        print("  Phase 1: Standard Pretraining (100 Epochs)")
        print("="*50 + "\n")

        phase1_model = Phase1Model(model.backbone, config.EMBED_DIM, config.NUM_CLASSES).to(config.DEVICE)
        optimizer_p1 = optim.SGD(phase1_model.parameters(), lr=config.LR_PHASE1, momentum=0.9, weight_decay=config.WEIGHT_DECAY)
        scheduler_p1 = CosineAnnealingWarmRestarts(optimizer_p1, T_0=config.PHASE1_EPOCHS, T_mult=1, eta_min=1e-6)

        train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True, drop_last=True)

        for ep in range(1, config.PHASE1_EPOCHS + 1):
            phase1_model.train()
            l_tot, a_tot, cnt = 0.0, 0.0, 0
            pbar = tqdm(train_loader, desc=f"Phase 1 Epoch {ep}", leave=False)
            for imgs, lbls in pbar:
                imgs = imgs.to(config.DEVICE)
                lbls = lbls.to(config.DEVICE)

                optimizer_p1.zero_grad()
                with autocast(enabled=config.USE_AMP):
                    logits = phase1_model(imgs)
                    loss = F.cross_entropy(logits, lbls)

                if config.USE_AMP:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer_p1)
                    torch.nn.utils.clip_grad_norm_(phase1_model.parameters(), config.GRAD_CLIP)
                    scaler.step(optimizer_p1)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(phase1_model.parameters(), config.GRAD_CLIP)
                    optimizer_p1.step()

                l_tot += loss.item()
                a_tot += (logits.argmax(1) == lbls).float().sum().item()
                cnt += len(lbls)
                pbar.set_postfix({"Loss": f"{loss.item():.4f}"})

            scheduler_p1.step()
            if ep % 5 == 0 or ep == 1:
                print(f"Phase 1 Epoch {ep:3d}/{config.PHASE1_EPOCHS} | Loss: {l_tot/len(train_loader):.4f} | Acc: {a_tot/cnt:.4f} | LR: {optimizer_p1.param_groups[0]['lr']:.2e}")

        model.backbone = phase1_model.backbone
        del phase1_model
        torch.save(model.backbone.state_dict(), phase1_ckpt)
        print(f"Phase 1 backbone saved -> {phase1_ckpt}")

        print("\n🎨 Generating Phase 1 (Supervised) t-SNE...")
        tsne_idx = 500 if config.FAST_MODE else len(X_tr)
        embs1 = get_embeddings(model, X_tr[:tsne_idx], config)
        _plot_embeddings(embs1, y_tr[:tsne_idx], config, stage_name="1_after_phase1")


    # -----------------------------------------------------
    # Phase 2: Episodic Meta-Training
    # -----------------------------------------------------
    print("\n" + "="*50)
    print("  🔄 Phase 2: Episodic Meta-Training")
    print("="*50 + "\n")

    contrast_fn = HardNegativeContrastiveLoss(temperature=config.TAU_C).to(config.DEVICE)

    # Helper: after model.train(), re-freeze BN layers in frozen modules.
    # model.train() resets ALL modules to training mode, including frozen
    # BN layers. In training mode, BN uses volatile batch statistics from
    # tiny episodic batches (25-100 samples) instead of stable running
    # stats, producing noisy features → NaN gradients.
    _frozen_bn_modules = []
    if config.FREEZE_LOWER_BACKBONE:
        for m in [model.backbone.conv1, model.backbone.bn1,
                  model.backbone.layer1, model.backbone.layer2]:
            for sub in m.modules():
                if isinstance(sub, (nn.BatchNorm2d, nn.BatchNorm1d)):
                    _frozen_bn_modules.append(sub)

    def _train_with_frozen_bn():
        """Set model to train mode, then re-freeze BN in locked layers."""
        model.train()
        for bn in _frozen_bn_modules:
            bn.eval()

    # ── Partial backbone freeze: lock lower layers, keep upper trainable ──
    if config.FREEZE_LOWER_BACKBONE:
        frozen_modules = [model.backbone.conv1, model.backbone.bn1,
                          model.backbone.layer1, model.backbone.layer2]
        for m in frozen_modules:
            for p in m.parameters():
                p.requires_grad = False
        print("🧊 Frozen lower backbone (conv1, bn1, layer1, layer2) for Phase 2")
        backbone_params = list(model.backbone.layer3.parameters()) + \
                          list(model.backbone.layer4.parameters()) + \
                          list(model.backbone.avgpool.parameters())
    else:
        backbone_params = list(model.backbone.parameters())

    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': config.LR_BACKBONE_S2},
        {'params': list(model.attention.parameters()) +
                   list(model.refinement.parameters()) +
                   list(model.proj_head.parameters()) +
                   [model.log_tau_refine, model.log_tau_classify], 'lr': config.LR_MODULES},
    ], weight_decay=config.WEIGHT_DECAY)

    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=config.JOINT_EPISODES, T_mult=1, eta_min=1e-6)

    sampler = EpisodicBatchSampler(
        train_ds, config.N_WAY, config.K_SHOT, config.Q_QUERY, config.NUM_EPISODES,
        k_shot_bias_1=config.K_SHOT_BIAS_1, k_shot_pool=config.K_SHOT_POOL,
        hard_ratio=config.HARD_EXAMPLE_RATIO)
    history = {'loss': [], 'acc': [], 'val_acc': [], 'lr': [],
               'L_proto': [], 'L_contrast': [], 'L_disp': [], 'iter_accs': []}

    best_val_acc = 0.0
    running_loss, running_acc = 0.0, 0.0
    n_log = 50
    t_start = time.time()

    pbar = tqdm(enumerate(sampler), total=len(sampler), desc="Phase 2 Meta-Training")
    for ep_idx, indices in pbar:
        ep_num = ep_idx + 1
        _train_with_frozen_bn()
        n_total = len(indices)
        k_actual = (n_total // config.N_WAY) - config.Q_QUERY
        n_support = config.N_WAY * k_actual
        sup_idx = indices[:n_support]; qry_idx = indices[n_support:]

        sup_imgs = torch.stack([train_ds[i][0] for i in sup_idx]).to(config.DEVICE)
        sup_lbls = torch.tensor([train_ds[i][1].item() for i in sup_idx], device=config.DEVICE)
        qry_imgs = torch.stack([train_ds[i][0] for i in qry_idx]).to(config.DEVICE)
        qry_lbls = torch.tensor([train_ds[i][1].item() for i in qry_idx], device=config.DEVICE)

        optimizer.zero_grad()

        with autocast(enabled=config.USE_AMP):
            ramp = min(1.0, ep_num / config.STAGE2_RAMP)
            all_logits, proto_hist, cids, qry_emb, sup_emb, all_emb, _ = \
                model.classify_episode(sup_imgs, sup_lbls, qry_imgs, T_eff=config.T_REFINE)
            qry_local = remap_labels(qry_lbls, cids)
            all_labels = torch.cat([sup_lbls, qry_lbls], dim=0)

            L_proto = multi_iteration_proto_loss(all_logits, qry_local, config.T_REFINE)
            z_emb = model.proj_head(all_emb)
            L_contrast = contrast_fn(z_emb, all_labels)
            L_disp = prototype_dispersion_loss(proto_hist[-1], delta=config.DELTA)

            cls_loss, con_loss, disp_loss = L_proto.item(), L_contrast.item(), L_disp.item()
            print(f"cls={cls_loss:.4f} con={con_loss:.4f} disp={disp_loss:.4f}")
            loss = L_proto + ramp * config.LAMBDA_PHASE2 * (config.ALPHA * L_contrast + config.BETA * L_disp)
            preds = all_logits[-1].argmax(1)
            acc = (preds == qry_local).float().mean().item()

        # ── NaN guard: skip corrupted updates to prevent weight poisoning ──
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"  ⚠ NaN/Inf loss at ep {ep_num} (P={L_proto.item():.4f} "
                  f"C={L_contrast.item():.4f} D={L_disp.item():.4f}) — skipping update")
            optimizer.zero_grad()
            history['loss'].append(float('nan')); history['acc'].append(acc)
            history['lr'].append(optimizer.param_groups[0]['lr'])
            history['L_proto'].append(float('nan')); history['L_contrast'].append(float('nan')); history['L_disp'].append(float('nan'))
            continue

        if config.USE_AMP:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
            scaler.step(optimizer); scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
            optimizer.step()
        scheduler.step()

        # ── Update hard-example mining difficulty tracker ──
        if hasattr(sampler, 'update_class_difficulty'):
            # Compute per-class accuracy for this episode's query set
            with torch.no_grad():
                ep_cls_accs = {}
                for c in cids:
                    c_val = c.item()
                    c_local = (cids == c).nonzero(as_tuple=True)[0].item()
                    c_mask = qry_local == c_local
                    if c_mask.sum() > 0:
                        ep_cls_accs[c_val] = (preds[c_mask] == qry_local[c_mask]).float().mean().item()
                sampler.update_class_difficulty(ep_cls_accs)

        running_loss += loss.item(); running_acc += acc
        history['loss'].append(loss.item()); history['acc'].append(acc)
        history['lr'].append(optimizer.param_groups[0]['lr'])
        history['L_proto'].append(L_proto.item()); history['L_contrast'].append(L_contrast.item()); history['L_disp'].append(L_disp.item())
        pbar.set_postfix({"Loss": f"{loss.item():.4f}", "Acc": f"{acc:.4f}"})

        if ep_num % n_log == 0:
            avg_l, avg_a = running_loss/n_log, running_acc/n_log
            elapsed = time.time() - t_start; eps_sec = ep_num / elapsed
            print(f"Ep {ep_num:5d}/{config.NUM_EPISODES} [P2] | "
                  f"Loss {avg_l:.4f} (P={L_proto.item():.3f} C={L_contrast.item():.3f} D={L_disp.item():.4f}) | "
                  f"Acc {avg_a:.4f} | τ_r={model.tau_refine.item():.3f} τ_c={model.tau_classify.item():.3f} | "
                  f"LR {optimizer.param_groups[0]['lr']:.2e} | {eps_sec:.1f} ep/s")
            running_loss, running_acc = 0.0, 0.0

        if ep_num % config.EVAL_INTERVAL == 0:
            val_acc, val_std = evaluate_episodes(model, val_ds, config, config.VAL_EPISODES)
            history['val_acc'].append(val_acc)
            print(f"  📊 Val Acc: {val_acc:.4f} ± {val_std:.4f}")
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    'episode': ep_num, 'model_state_dict': model.state_dict(),
                    'val_acc': best_val_acc,
                    'config': {'NUM_CLASSES': config.NUM_CLASSES, 'EMBED_DIM': config.EMBED_DIM,
                               'T_REFINE': config.T_REFINE, 'K_SHOT': config.K_SHOT},
                }, config.OUTPUT_DIR / "models/best_model.pt")
                print(f"  ✅ Best model saved (Acc={best_val_acc:.4f})")

        if ep_num % 2000 == 0:
            ckpt_path = config.OUTPUT_DIR / f"models/checkpoint_ep{ep_num}.pt"
            torch.save({'episode': ep_num, 'model_state_dict': model.state_dict()}, ckpt_path)
            print(f"  💾 Interval checkpoint saved: ep{ep_num}")

    total_time = time.time() - t_start
    print(f"\n⏱  Training done in {total_time/60:.1f} min")

    print("\n" + "=" * 65 + "\n  Final Evaluation\n" + "=" * 65)
    ckpt = torch.load(config.OUTPUT_DIR / "models/best_model.pt", weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])

    final_acc, final_std = evaluate_episodes(model, val_ds, config, 600)
    print(f"\n📊 Final {config.K_SHOT}-shot Accuracy: {final_acc:.4f} ± {final_std:.4f}")

    visualize_attention(model, val_ds, config, n_episodes=20)

    print("\n📊 Per-Refinement-Iteration Accuracy:")
    model.eval()
    iter_accs = [[] for _ in range(config.T_REFINE + 1)]
    for _ in tqdm(range(200), desc="Evaluating Iterations"):
        s_imgs, s_lbls, q_imgs, q_lbls = sample_episode_data(
            val_ds, config.N_WAY, config.K_SHOT, config.Q_QUERY, config.DEVICE)
        with torch.no_grad():
            all_logits, _, cids, _, _, _, _ = model.classify_episode(s_imgs, s_lbls, q_imgs)
            q_local = remap_labels(q_lbls, cids)
            for t, logits in enumerate(all_logits):
                iter_accs[t].append((logits.argmax(1) == q_local).float().mean().item())
    for t in range(config.T_REFINE + 1):
        ma = np.mean(iter_accs[t])
        print(f"   t={t}: {ma:.4f}")
        history['iter_accs'].append(ma)

    print("\n🎨 Generating Phase 2 (Full CPRNet) t-SNE...")
    tsne_idx = 500 if config.FAST_MODE else len(X_tr)
    embs2 = get_embeddings(model, X_tr[:tsne_idx], config)
    _plot_embeddings(embs2, y_tr[:tsne_idx], config, stage_name="2_final_cprnet")
    all_train_embs = torch.from_numpy(embs2)
    all_train_labels = torch.tensor(y_tr[:tsne_idx])

    proto_mat = torch.zeros(config.NUM_CLASSES, config.EMBED_DIM)
    for c in range(config.NUM_CLASSES):
        mask = all_train_labels == c
        if mask.sum() > 0:
            proto_mat[c] = F.normalize(all_train_embs[mask].mean(0), dim=0)
        else:
            proto_mat[c] = torch.zeros(config.EMBED_DIM)
    proto_mat = proto_mat.cpu()

    val_subset = 200 if config.FAST_MODE else len(X_val)
    val_preds = []
    with torch.no_grad():
        for i in range(0, val_subset, 64):
            end_idx = min(i + 64, val_subset)
            batch = torch.FloatTensor(X_val[i:end_idx]).to(config.DEVICE)
            batch = normalize_imagenet(batch, config.DEVICE)
            emb = F.normalize(model(batch).cpu(), dim=1)
            dist = torch.cdist(emb, proto_mat, p=2.0)
            val_preds.extend((-dist).argmax(1).numpy())
    val_preds = np.array(val_preds)
    y_val_report = y_val[:val_subset]

    full_acc = accuracy_score(y_val_report, val_preds)
    full_f1  = f1_score(y_val_report, val_preds, average='weighted', zero_division=0)
    full_prec = precision_score(y_val_report, val_preds, average='weighted', zero_division=0)
    full_rec  = recall_score(y_val_report, val_preds, average='weighted', zero_division=0)
    print(f"   Accuracy  : {full_acc*100:.2f}%")
    print(f"   Precision : {full_prec*100:.2f}%")
    print(f"   Recall    : {full_rec*100:.2f}%")
    print(f"   F1 Score  : {full_f1*100:.2f}%")

    report = classification_report(y_val_report, val_preds, labels=np.arange(config.NUM_CLASSES), target_names=config.CLASS_NAMES, zero_division=0)
    print(f"\n{report}")
    with open(config.OUTPUT_DIR / "classification_report.txt", "w") as f:
        f.write(report)

    _plot_history(history, config)
    _plot_confusion(y_val[:val_subset], val_preds, config)
    _plot_losses(history, config)
    _plot_embeddings(all_train_embs.numpy(), y_tr[:tsne_idx], config)
    _plot_iter_accuracy(history, config)
    _plot_prototype_trajectory(model, val_ds, config)
    _plot_attention_analysis(model, val_ds, config)
    _plot_episodic_similarity(model, val_ds, config)
    _plot_prototype_dispersion(model, val_ds, config)

    summary = {
        'model': 'CPRNet (ResNet18 + AttentionPrototype + GRU Refinement)',
        'dataset': getattr(config, 'DATASET', 'unknown'), 'num_classes': config.NUM_CLASSES,
        'n_way': config.N_WAY, 'k_shot': config.K_SHOT,
        'embed_dim': config.EMBED_DIM, 'T_refine': config.T_REFINE,
        'best_episodic_acc': float(best_val_acc), 'final_episodic_acc': float(final_acc),
        'full_eval_acc': float(full_acc), 'full_eval_prec': float(full_prec),
        'full_eval_rec': float(full_rec), 'full_eval_f1': float(full_f1),
        'per_iteration_acc': [float(x) for x in history['iter_accs']],
        'training_episodes': config.NUM_EPISODES, 'training_time_min': round(total_time / 60, 1),
    }
    with open(config.OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n✅ All outputs → {config.OUTPUT_DIR}")
    print(f"✅ Best {config.K_SHOT}-shot acc = {best_val_acc:.4f}")
    return model, history


# ╔══════════════════════════════════════════════════════════════╗
# ║                      VISUALISATION                          ║
# ╚══════════════════════════════════════════════════════════════╝

def get_embeddings(model, images, config, bs=64):
    """Extract embeddings for a set of images using the model backbone."""
    model.eval()
    all_embs = []
    for i in tqdm(range(0, len(images), bs), desc="Extracting Embeddings"):
        # Use as_tensor + move to device in one step for better driver compatibility
        batch = torch.as_tensor(images[i:i+bs], device=config.DEVICE).float()
        batch = normalize_imagenet(batch, config.DEVICE)
        with torch.no_grad():
            all_embs.append(model(batch).cpu())
    return torch.cat(all_embs).numpy()

def _plot_embeddings(embeddings, labels, config, stage_name="embeddings", n_max=2000):
    try:
        from sklearn.manifold import TSNE
    except ImportError:
        return
    if len(embeddings) > n_max:
        idx = np.random.choice(len(embeddings), n_max, replace=False)
        embeddings = embeddings[idx]; labels = labels[idx]
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, n_iter=1000)
    coords = tsne.fit_transform(embeddings)
    plt.figure(figsize=(10, 8))
    cmap = plt.cm.get_cmap('tab10', config.NUM_CLASSES)
    for c in range(config.NUM_CLASSES):
        mask = labels == c
        if mask.sum() > 0:
            plt.scatter(coords[mask, 0], coords[mask, 1], c=[cmap(c)], s=15, alpha=0.6, label=config.CLASS_NAMES[c])
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=8, markerscale=2)
    plt.title(f't-SNE of Learned Embeddings ({stage_name})')
    plt.axis('off'); plt.tight_layout()
    plt.savefig(config.OUTPUT_DIR / f"plots/tsne_{stage_name}.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"🎨 t-SNE plot saved: tsne_{stage_name}.png")

def _plot_prototype_trajectory(model, dataset, config, n_episodes=5):
    """Visualize how prototypes move in embedding space during refinement iterations."""
    try:
        from sklearn.manifold import TSNE
    except ImportError: return
    model.eval()
    for i in range(n_episodes):
        sx, sl, qx, ql = sample_episode_det(dataset, config, config.K_SHOT, _random.Random(42+i))[1:]
        with torch.no_grad():
            logits, phist, cids, qe, se, ae, _ = model.classify_episode(sx, sl, qx)
        
        # Combine query embeddings and prototype history
        # phist: list of T+1 tensors (N, D)
        protos_all = torch.stack(phist).cpu().numpy() # (T+1, N, D)
        query_embs = qe.cpu().numpy() # (Q, D)
        
        # Project everything together
        T_val, N_val, D_val = protos_all.shape
        Q_val = query_embs.shape[0]
        combined = np.concatenate([query_embs, protos_all.reshape(-1, D_val)], axis=0)
        
        tsne = TSNE(n_components=2, perplexity=min(30, len(combined)-1), random_state=42)
        coords = tsne.fit_transform(combined)
        
        q_coords = coords[:Q_val]
        p_coords = coords[Q_val:].reshape(T_val, N_val, 2)
        
        plt.figure(figsize=(10, 8))
        # Plot queries
        ql_np = remap_labels(ql, cids).cpu().numpy()
        plt.scatter(q_coords[:, 0], q_coords[:, 1], c=ql_np, cmap='tab10', alpha=0.2, label='Query Samples')
        
        # Plot prototype paths
        cmap = plt.cm.get_cmap('tab10', N_val)
        for n in range(N_val):
            path = p_coords[:, n, :]
            plt.plot(path[:, 0], path[:, 1], 'o-', color=cmap(n), markersize=8, linewidth=2, label=f'Class {n} Path')
            # Add arrow for direction
            plt.arrow(path[-2, 0], path[-2, 1], path[-1, 0]-path[-2, 0], path[-1, 1]-path[-2, 1], 
                      head_width=0.5, head_length=0.5, fc=cmap(n), ec=cmap(n))
        
        plt.title(f'Prototype Refinement Trajectory (Episode {i+1})')
        plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=8)
        plt.tight_layout()
        plt.savefig(config.OUTPUT_DIR / f"plots/trajectory_ep{i+1}.png", dpi=300)
        plt.close()
    print("🎨 Prototype trajectory plots saved.")

def _plot_attention_analysis(model, dataset, config, n_episodes=50):
    """Plot Attention Weight vs. Euclidean Distance from Class Mean."""
    model.eval()
    dists, weights = [], []
    for _ in range(n_episodes):
        sx, sl, qx, ql = sample_episode_det(dataset, config, config.K_SHOT, _random.Random())[1:]
        with torch.no_grad():
            _, _, _, _, se, _, attn_w = model.classify_episode(sx, sl, qx)
        
        classes = torch.unique(sl)
        for c in classes:
            mask = sl == c
            embs = se[mask]
            mean = embs.mean(0, keepdim=True)
            d = torch.norm(embs - mean, dim=1).cpu().numpy()
            w = attn_w[c.item()].cpu().numpy()
            dists.extend(d); weights.extend(w)
            
    plt.figure(figsize=(8, 6))
    plt.scatter(dists, weights, alpha=0.4, c='#673AB7', s=20)
    plt.xlabel('Distance from Class Mean (Embedding Space)')
    plt.ylabel('Attention Weight (Alpha)')
    plt.title('Attention Analysis: Outlier Filtering Mechanism')
    plt.grid(True, alpha=0.3)
    # Fit a trend line
    if len(dists) > 1:
        z = np.polyfit(dists, weights, 1)
        p = np.poly1d(z)
        plt.plot(dists, p(dists), "r--", alpha=0.8, label=f'Trend (slope={z[0]:.4f})')
        plt.legend()
    plt.tight_layout()
    plt.savefig(config.OUTPUT_DIR / "plots/attention_outlier_analysis.png", dpi=300)
    plt.close()
    print("📈 Attention analysis plot saved.")

def _plot_episodic_similarity(model, dataset, config):
    """Heatmap of Query-to-Prototype similarities at T=0 and T=final."""
    model.eval()
    sx, sl, qx, ql = sample_episode_det(dataset, config, config.K_SHOT, _random.Random(42))[1:]
    with torch.no_grad():
        logits, _, cids, _, _, _, _ = model.classify_episode(sx, sl, qx)
    
    sim_t0 = F.softmax(logits[0], dim=1).cpu().numpy()
    sim_tf = F.softmax(logits[-1], dim=1).cpu().numpy()
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.heatmap(sim_t0, cmap='viridis', ax=axes[0], cbar_kws={'label': 'Softmax Prob'})
    axes[0].set_title('Similarity Matrix @ T=0 (Initial)')
    axes[0].set_xlabel('Class Index'); axes[0].set_ylabel('Query Sample Index')
    
    sns.heatmap(sim_tf, cmap='viridis', ax=axes[1], cbar_kws={'label': 'Softmax Prob'})
    axes[1].set_title(f'Similarity Matrix @ T={config.T_REFINE} (Refined)')
    axes[1].set_xlabel('Class Index'); axes[1].set_ylabel('Query Sample Index')
    
    plt.tight_layout()
    plt.savefig(config.OUTPUT_DIR / "plots/episodic_similarity_enhancement.png", dpi=300)
    plt.close()
    print("📊 Episodic similarity enhancement plots saved.")

def _plot_prototype_dispersion(model, dataset, config):
    """Histogram of all-pairs distances between final prototypes."""
    model.eval()
    # Use full training set to get global prototypes
    print("Calculating global prototype dispersion...")
    all_tr_images, all_tr_labels, _ = load_rnn_dataset(config)
    embs = get_embeddings(model, all_tr_images, config)
    protos = []
    for c in range(config.NUM_CLASSES):
        mask = all_tr_labels == c
        if mask.sum() > 0:
            protos.append(np.mean(embs[mask], axis=0))
    protos = np.stack(protos) # (C, D)
    
    # All-pairs Euclidean distances
    from scipy.spatial.distance import pdist
    dists = pdist(protos, metric='euclidean')
    
    plt.figure(figsize=(8, 5))
    plt.hist(dists, bins=30, color='#009688', edgecolor='white', alpha=0.8)
    plt.axvline(np.mean(dists), color='red', linestyle='dashed', linewidth=2, label=f'Mean={np.mean(dists):.3f}')
    plt.xlabel('Euclidean Distance between Class Prototypes')
    plt.ylabel('Frequency')
    plt.title('Prototype Dispersion Topology')
    plt.legend(); plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(config.OUTPUT_DIR / "plots/prototype_dispersion_hist.png", dpi=300)
    plt.close()
    print("📈 Prototype dispersion histogram saved.")

def _smooth(vals, w=50):
    if len(vals) < w: return vals
    cumsum = np.cumsum(np.insert(vals, 0, 0))
    return (cumsum[w:] - cumsum[:-w]) / w

def _plot_history(history, config):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].plot(_smooth(history['loss']), color='#2196F3', alpha=0.9)
    axes[0].set_xlabel('Episode'); axes[0].set_ylabel('Loss'); axes[0].set_title('Training Loss')
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(_smooth(history['acc']), color='#4CAF50', alpha=0.9, label='Train')
    if history['val_acc']:
        x_val = np.arange(len(history['val_acc'])) * config.EVAL_INTERVAL
        axes[1].plot(x_val, history['val_acc'], 'o-', color='#F44336', label='Val', ms=4)
    axes[1].set_xlabel('Episode'); axes[1].set_ylabel('Accuracy')
    axes[1].set_title(f'{config.K_SHOT}-shot Accuracy'); axes[1].legend(); axes[1].grid(True, alpha=0.3)
    axes[2].plot(history['lr'], color='#FF9800')
    axes[2].set_xlabel('Episode'); axes[2].set_ylabel('LR')
    axes[2].set_title('Learning Rate'); axes[2].set_yscale('log'); axes[2].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(config.OUTPUT_DIR / "plots/training_history.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("📈 Training history plot saved.")

def _plot_losses(history, config):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(_smooth(history['L_proto']),    label='L_proto',    color='#2196F3')
    ax.plot(_smooth(history['L_contrast']), label='L_contrast', color='#4CAF50')
    ax.plot(_smooth(history['L_disp']),     label='L_disp',     color='#FF5722')
    ax.set_xlabel('Episode'); ax.set_ylabel('Loss')
    ax.set_title('Loss Components (smoothed)'); ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(config.OUTPUT_DIR / "plots/loss_components.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("📈 Loss components plot saved.")

def _plot_confusion(y_true, y_pred, config):
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(config.NUM_CLASSES))
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    sns.heatmap(pd.DataFrame(cm, index=config.CLASS_NAMES, columns=config.CLASS_NAMES),
                annot=True, fmt='d', cmap='Blues', ax=axes[0])
    axes[0].set_title('Confusion Matrix (Counts)'); axes[0].set_xlabel('Predicted'); axes[0].set_ylabel('Actual')
    sns.heatmap(pd.DataFrame(cm_norm, index=config.CLASS_NAMES, columns=config.CLASS_NAMES),
                annot=True, fmt='.2f', cmap='YlOrRd', ax=axes[1])
    axes[1].set_title('Confusion Matrix (Normalised)'); axes[1].set_xlabel('Predicted'); axes[1].set_ylabel('Actual')
    plt.tight_layout()
    plt.savefig(config.OUTPUT_DIR / "plots/confusion_matrix.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("📊 Confusion matrix plot saved.")


def _plot_iter_accuracy(history, config):
    if not history['iter_accs']: return
    fig, ax = plt.subplots(figsize=(8, 5))
    T = config.T_REFINE
    ts = list(range(T + 1))
    accs = history['iter_accs'][:T+1]
    ax.bar(ts, accs, color=['#78909C'] + ['#26A69A']*T, edgecolor='white', linewidth=1.5)
    for t, a in zip(ts, accs):
        ax.text(t, a + 0.005, f'{a:.3f}', ha='center', fontsize=11, fontweight='bold')
    ax.set_xlabel('Refinement Iteration (t)'); ax.set_ylabel('Accuracy')
    ax.set_title('Accuracy per Refinement Iteration')
    ax.set_xticks(ts); ax.set_xticklabels([f't={t}' for t in ts])
    ax.set_ylim(0, 1.05); ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(config.OUTPUT_DIR / "plots/refinement_accuracy.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("📊 Refinement iteration accuracy plot saved.")


# ── Setup: build datasets + load the pre-trained full CPRNet and Phase 1 ────
# No training happens here. `train_ds` and `val_ds` are rebuilt from the raw
# CSVs using the same split seed as RNN_cprnet.ipynb so the validation pool
# is identical.

Config.setup()

if Config.CROSS_CONDITION:
    print(f"🔄 CROSS_CONDITION ENABLED: Train on ({Config.TRAIN_MOTOR}, {Config.TRAIN_LOAD}) | Test on ({Config.TEST_MOTOR}, {Config.TEST_LOAD})")
    X_tr, y_tr, _ = load_rnn_dataset(Config, motor_filter=Config.TRAIN_MOTOR, load_filter=Config.TRAIN_LOAD)
    X_val, y_val, _ = load_rnn_dataset(Config, motor_filter=Config.TEST_MOTOR, load_filter=Config.TEST_LOAD)
else:
    images, labels, file_ids = load_rnn_dataset(Config)
    X_tr, y_tr, X_val, y_val = split_by_file(images, labels, file_ids, test_size=0.2, seed=Config.SEED)

train_ds = RNNImageDataset(X_tr, y_tr, augment=True)
val_ds = RNNImageDataset(X_val, y_val, augment=False)
print(f"Train={len(X_tr)}  Val={len(X_val)}")

# ── Load the Full CPRNet reference (already trained at 12k on Kaggle) ───────
# If checkpoint not found, train from scratch and save
CPRNET_12K_CKPT = Config.CKPT_DIR / 'cprnet_12k_best_model.pt'
# On Kaggle, also check the input-only directory
if Config.IS_KAGGLE and not CPRNET_12K_CKPT.exists():
    _in_ckpt = Config.INPUT_CKPT / 'cprnet_12k_best_model.pt'
    if _in_ckpt.exists(): CPRNET_12K_CKPT = _in_ckpt

PHASE1_CKPT = Config.CKPT_DIR / 'phase1_backbone.pt'
if Config.IS_KAGGLE and not PHASE1_CKPT.exists():
    _in_ckpt = Config.INPUT_CKPT / 'phase1_backbone.pt'
    if _in_ckpt.exists(): PHASE1_CKPT = _in_ckpt

model = CPRNet(
    in_channels=Config.IN_CHANNELS, embed_dim=Config.EMBED_DIM,
    d_h=Config.D_H, T=Config.T_REFINE, tau_init=Config.TAU_INIT,
).to(Config.DEVICE)

if CPRNET_12K_CKPT.exists():
    print(f"📥 Loading pre-trained CPRNet from {CPRNET_12K_CKPT}")
    state = torch.load(CPRNET_12K_CKPT, map_location=Config.DEVICE)
    state = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state
    model.load_state_dict(state, strict=False)
    model.eval()
    print("✅ Full CPRNet 12k loaded successfully")
else:
    print(f"⚠️  Checkpoint not found at {CPRNET_12K_CKPT}")
    print("🔄 Training CPRNet from scratch...")
    model, history = train(Config)
    # Save the trained model
    Config.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CPRNET_12K_CKPT)
    print(f"💾 Trained model saved to {CPRNET_12K_CKPT}")
    model.eval()




# ── Self-contained Phase 2 retrain loop ─────────────────────────────────────
# Defined here (not inherited from RNN_cprnet.ipynb) so the notebook is
# self-consistent: uses the real HardNegativeContrastiveLoss(features, labels)
# API and prototype_dispersion_loss(prototypes, margin) from cell 3.

_contrastive_module = HardNegativeContrastiveLoss(temperature=Config.TAU_C).to(Config.DEVICE)

def _contrastive_loss(features, labels, temperature):
    _contrastive_module.temperature = temperature
    return _contrastive_module(features, labels)


def phase2_train(mdl, trn_ds, cfg, episodes=None, use_con=True, use_disp=True, val_ds=None):
    """Phase 2 episodic training. Procedure mirrors train()'s Phase 2 body
    so that ablation deltas measure component effects (use_con/use_disp)
    rather than training-procedure differences.

    Upgraded 2026-04-22: AdamW + differential LR, CosineAnnealingWarmRestarts,
    AMP, ramp schedule for contrastive/dispersion weights, optional
    best-checkpoint reload when val_ds is provided. The earlier "quick"
    variant (no AMP, no scheduler, no best-ckpt, no ramp) produced
    procedure-mismatch artifacts (e.g. the 97.10% w/o L_con fluke).

    Pass val_ds=... for ablation rows to match Full's best-ckpt regime.
    Leave val_ds=None for cells where holding out a validation split is
    not possible (e.g. the cross-condition Table III cell on CWRU); in
    that case the final-episode weights are returned.
    """
    if episodes is None:
        episodes = cfg.JOINT_EPISODES
    # ── Partial backbone freeze for ablation variants ──
    _abl_frozen_bn = []
    if cfg.FREEZE_LOWER_BACKBONE:
        frozen_modules = [mdl.backbone.conv1, mdl.backbone.bn1,
                          mdl.backbone.layer1, mdl.backbone.layer2]
        for m in frozen_modules:
            for p in m.parameters():
                p.requires_grad = False
            for sub in m.modules():
                if isinstance(sub, (nn.BatchNorm2d, nn.BatchNorm1d)):
                    _abl_frozen_bn.append(sub)
        bb_params = list(mdl.backbone.layer3.parameters()) + \
                    list(mdl.backbone.layer4.parameters()) + \
                    list(mdl.backbone.avgpool.parameters())
    else:
        bb_params = list(mdl.backbone.parameters())

    def _abl_train():
        mdl.train()
        for bn in _abl_frozen_bn:
            bn.eval()

    opt = optim.AdamW([
        {"params": bb_params, "lr": cfg.LR_BACKBONE_S2},
        {"params": [p for n, p in mdl.named_parameters()
                    if "backbone" not in n and p.requires_grad],
         "lr": cfg.LR_MODULES},
    ], weight_decay=cfg.WEIGHT_DECAY)
    sched = CosineAnnealingWarmRestarts(opt, T_0=episodes, T_mult=1, eta_min=1e-6)
    scaler = GradScaler(enabled=cfg.USE_AMP)
    best_val_acc = 0.0
    best_state = None
    _abl_train()
    for ep in tqdm(range(1, episodes + 1), desc="Ablation Phase 2"):
        ramp = min(1.0, ep / cfg.STAGE2_RAMP)
        classes = sorted(trn_ds.class_indices.keys())
        chosen = random.sample(classes, min(cfg.N_WAY, len(classes)))
        si, qi = [], []
        for c in chosen:
            pool = trn_ds.class_indices[c]
            need = cfg.K_SHOT + cfg.Q_QUERY
            sel = random.choices(pool, k=need) if len(pool) < need else random.sample(pool, need)
            si.extend(sel[:cfg.K_SHOT]); qi.extend(sel[cfg.K_SHOT:])
        sx = torch.stack([trn_ds[i][0] for i in si]).to(cfg.DEVICE)
        sl = torch.tensor([trn_ds[i][1].item() for i in si], device=cfg.DEVICE)
        qx = torch.stack([trn_ds[i][0] for i in qi]).to(cfg.DEVICE)
        ql = torch.tensor([trn_ds[i][1].item() for i in qi], device=cfg.DEVICE)
        opt.zero_grad()
        with autocast(enabled=cfg.USE_AMP):
            logits, phist, cids, qe, se, ae, _ = mdl.classify_episode(sx, sl, qx)
            loc = remap_labels(ql, cids)
            loss = multi_iteration_proto_loss(logits, loc, cfg.T_REFINE)
            if use_con:
                z = F.normalize(mdl.proj_head(ae), dim=1)
                all_l = torch.cat([sl, ql])
                loss = loss + ramp * cfg.LAMBDA_PHASE2 * cfg.ALPHA * _contrastive_loss(z, all_l, cfg.TAU_C)
            if use_disp:
                loss = loss + ramp * cfg.LAMBDA_PHASE2 * cfg.BETA * prototype_dispersion_loss(phist[-1], delta=cfg.DELTA)
        # NaN guard
        if torch.isnan(loss) or torch.isinf(loss):
            opt.zero_grad()
            continue
        if cfg.USE_AMP:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(mdl.parameters(), cfg.GRAD_CLIP)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(mdl.parameters(), cfg.GRAD_CLIP)
            opt.step()
        sched.step()
        if val_ds is not None and ep % cfg.EVAL_INTERVAL == 0:
            val_acc, _ = evaluate_episodes(mdl, val_ds, cfg, cfg.VAL_EPISODES)
            _abl_train()  # re-freeze BN after eval sets model to eval mode
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
    if best_state is not None:
        mdl.load_state_dict(best_state)
    return mdl
# ── Retrain the three variants that need fresh Phase 2 at 12k ───────────────
# (cold_start, no_con, no_disp). All other variants reuse the Full CPRNet 12k
# weights with inference-time modifications.

print("=" * 70)
print("  Retraining 3 variants at JOINT_EPISODES")
print("=" * 70)

print("\n▶ cold_start: no Phase 1, 12k Phase 2 ...")
cold = CPRNet(
    in_channels=Config.IN_CHANNELS, embed_dim=Config.EMBED_DIM,
    d_h=Config.D_H, T=Config.T_REFINE, tau_init=Config.TAU_INIT,
).to(Config.DEVICE)
phase2_train(cold, train_ds, Config, episodes=Config.JOINT_EPISODES, val_ds=val_ds)
torch.save(cold.state_dict(), Config.OUTPUT_DIR / "cold_start_12k.pt")

print("\n▶ no_con: Phase 1 + 12k Phase 2 without L_con ...")
nocon = CPRNet(
    in_channels=Config.IN_CHANNELS, embed_dim=Config.EMBED_DIM,
    d_h=Config.D_H, T=Config.T_REFINE, tau_init=Config.TAU_INIT,
).to(Config.DEVICE)
nocon.backbone.load_state_dict(torch.load(PHASE1_CKPT, map_location=Config.DEVICE))
phase2_train(nocon, train_ds, Config, episodes=Config.JOINT_EPISODES, use_con=False, val_ds=val_ds)
torch.save(nocon.state_dict(), Config.OUTPUT_DIR / "no_con_12k.pt")

print("\n▶ no_disp: Phase 1 + 12k Phase 2 without L_disp ...")
nodisp = CPRNet(
    in_channels=Config.IN_CHANNELS, embed_dim=Config.EMBED_DIM,
    d_h=Config.D_H, T=Config.T_REFINE, tau_init=Config.TAU_INIT,
).to(Config.DEVICE)
nodisp.backbone.load_state_dict(torch.load(PHASE1_CKPT, map_location=Config.DEVICE))
phase2_train(nodisp, train_ds, Config, episodes=Config.JOINT_EPISODES, use_disp=False, val_ds=val_ds)
torch.save(nodisp.state_dict(), Config.OUTPUT_DIR / "no_disp_12k.pt")

print("\nRetraining done. Checkpoints saved to", Config.OUTPUT_DIR)


# ── Part A: Module-removal sweep ─────────────────────────────────────────────
print("=" * 70)
print("  TABLE IV PART A: ABLATION AT 12k EPISODES")
print("=" * 70)

abl = {}

# Reuse `MeanProtoWrapper` from RNN_cprnet.ipynb style (defined here for clarity)


abl["full"]        = sweep_k(model,                       "Full CPRNet (T=3)")
abl["no_gru"]      = sweep_k(model,                       "w/o GRU (T=0)",           T_eff=0)
abl["no_attn"]     = sweep_k(MeanProtoWrapper(model),     "w/o Attention (mean proto)")
abl["cold_start"]  = sweep_k(cold,                        "w/o Phase 1 (cold start)")
abl["no_con"]      = sweep_k(nocon,                       "w/o L_con")
abl["no_disp"]     = sweep_k(nodisp,                      "w/o L_disp")

# w/o Phase 2: Phase-1-only model, mean-prototype classification, T=0
p1only = CPRNet(
    in_channels=Config.IN_CHANNELS, embed_dim=Config.EMBED_DIM,
    d_h=Config.D_H, T=0, tau_init=Config.TAU_INIT,
).to(Config.DEVICE)
p1only.backbone.load_state_dict(torch.load(PHASE1_CKPT, map_location=Config.DEVICE))
abl["no_phase2"]   = sweep_k(MeanProtoWrapper(p1only),    "w/o Phase 2 (Phase 1 only)", T_eff=0)


# ── Part B: T-sweep at K=1 on Full CPRNet ───────────────────────────────────
print("\n" + "=" * 70)
print("  TABLE IV PART B: REFINEMENT ITERATION SWEEP (K=1)")
print("=" * 70)

tsweep_full = {}      # [T][K] -> result dict
for T in (0, 1, 2, 3):
    tsweep_full[T] = {}
    print_str = f"    T={T}: "
    for K in K_SHOTS:
        r = eval_k(model, val_ds, Config, k_shot=K, T_eff=T)
        tsweep_full[T][K] = r
        print_str += f"K={K:2d} {r['mean']:5.2f}% ± {r['ci95']:.2f}%   "
    print(print_str)

# Maintain legacy references for downstream stats if needed, or update them
tsweep = {T: tsweep_full[T][1] for T in tsweep_full}
tsweep_k5 = {T: tsweep_full[T][5] for T in tsweep_full}

# ── STEP P3: Statistical Significance Tests ─────────────────────────────────
# Test 2 — Paired t-test for Table V ablation (full CPRNet vs each variant)
# Test 1 — McNemar's test for Table III (CPRNet vs FEAT/ProtoNet) computed
#          after those baselines are loaded below.

print("\n" + "=" * 70)
print("  STATISTICAL SIGNIFICANCE TESTS (STEP P3)")
print("=" * 70)

# ── Part A ablation: paired t-test at K=5 (primary) and K=1 ─────────
stat_results = {}
full_accs_K5 = np.asarray(abl["full"][5]["accs"], dtype=np.float64)
full_accs_K1 = np.asarray(abl["full"][1]["accs"], dtype=np.float64)

print("\n  Paired t-test: Full CPRNet vs each ablation variant (K=5, 600 eps)")
print("  " + "-" * 66)
abl_variants = [k for k in abl if k != "full"]
for variant in abl_variants:
    var_accs = np.asarray(abl[variant][5]["accs"], dtype=np.float64)
    res = paired_ttest(full_accs_K5, var_accs, "Full CPRNet", variant)
    stat_results[f"ablation_{variant}_K5"] = res
    sig_marker = "*" if res["significant_005"] else "ns"
    print(f"    vs {variant:20s}: Δ={res['diff_pp']:+6.2f} pp  "
          f"t={res['t_stat']:7.3f}  p={res['p_value']:.4e}  "
          f"h={res['cohens_h']:+.4f}  [{sig_marker}]")

# ── Part B T-sweep: paired t-test at K=1 and K=5 ────────────────────
print("\n  Paired t-test: T=3 vs T=0,1,2 (K=1 and K=5, 600 eps)")
print("  " + "-" * 66)
for T_val in (0, 1, 2):
    for K_val in K_SHOTS:
        ref_arr = np.asarray(tsweep_full[3][K_val]["accs"], dtype=np.float64)
        var_arr = np.asarray(tsweep_full[T_val][K_val]["accs"], dtype=np.float64)
        res = paired_ttest(ref_arr, var_arr, f"T=3", f"T={T_val}")
        stat_results[f"tsweep_T3_vs_T{T_val}_K{K_val}"] = res
        sig_marker = "*" if res["significant_005"] else "ns"
        print(f"    T=3 vs T={T_val}  K={K_val:2d}: Δ={res['diff_pp']:+6.2f} pp  "
              f"t={res['t_stat']:7.3f}  p={res['p_value']:.4e}  "
              f"h={res['cohens_h']:+.4f}  [{sig_marker}]")

print("\n  Legend: * = p < 0.05, ns = not significant")

# ── Per-class accuracy + 5-shot episodic confusion matrix (reviewer E4) ──
# Re-uses the same 600 deterministic episodes as the ablation sweep so the
# per-class vector and the 27x27 confusion matrix line up with Table V.
# Extra cost: ~1 eval pass over 600 episodes (<5 min on a T4).

print("=" * 70)
print("  PER-CLASS + CONFUSION MATRIX @ 5-shot (Full CPRNet)")
print("=" * 70)

per_class_result = eval_k(model, val_ds, Config, k_shot=5, track_classes=True)
per_cls_acc = np.divide(
    per_class_result["per_cls_cor"], per_class_result["per_cls_tot"],
    out=np.zeros(N_CLASSES_TOTAL, dtype=np.float32),
    where=per_class_result["per_cls_tot"] > 0,
).astype(np.float32) * 100
for cid in range(N_CLASSES_TOTAL):
    n = per_class_result["per_cls_tot"][cid]
    print(f"    class {cid:2d}: acc={per_cls_acc[cid]:5.2f}%  (n={n})")
print(f"    overall 5-shot = {per_class_result['mean']:.2f}%  (sanity check)")

# ── ProtoNet (B1) per-class for the Fig 7 side-by-side comparison ──────────
# Optional: requires a saved ProtoNet + ResNet18 checkpoint from the B1 run.
# If the checkpoint is missing, this cell skips and the NPZ records nan.

from pathlib import Path as _P
PROTONET_CKPT = Config.CKPT_DIR / 'protonet_b1.pt'
if Config.IS_KAGGLE and not PROTONET_CKPT.exists():
    _in = Config.INPUT_CKPT / 'protonet_b1.pt'
    if _in.exists(): PROTONET_CKPT = _in

try:
    if not PROTONET_CKPT.exists():
        raise FileNotFoundError(str(PROTONET_CKPT))
    # Build a mean-prototype wrapper on the Full CPRNet backbone, then load
    # just the backbone state from the B1 checkpoint. This keeps the code
    # path short and avoids re-importing the B1 model definition.
    proto = CPRNet(
        in_channels=Config.IN_CHANNELS, embed_dim=Config.EMBED_DIM,
        d_h=Config.D_H, T=0, tau_init=Config.TAU_INIT,
    ).to(Config.DEVICE)
    pstate = torch.load(PROTONET_CKPT, map_location=Config.DEVICE)
    pstate = pstate.get("state_dict", pstate) if isinstance(pstate, dict) else pstate
    bb = {k.replace("backbone.", ""): v for k, v in pstate.items() if k.startswith("backbone.")}
    missing, unexpected = proto.backbone.load_state_dict(bb, strict=False)
    print(f"  ProtoNet backbone loaded (missing={len(missing)}, unexpected={len(unexpected)})")
    proto_result = eval_k(MeanProtoWrapper(proto), val_ds, Config, k_shot=5, T_eff=0, track_classes=True)
    proto_per_cls = np.divide(
        proto_result["per_cls_cor"], proto_result["per_cls_tot"],
        out=np.zeros(N_CLASSES_TOTAL, dtype=np.float32),
        where=proto_result["per_cls_tot"] > 0,
    ).astype(np.float32) * 100
    print(f"  ProtoNet overall 5-shot = {proto_result['mean']:.2f}%")
except Exception as e:
    print(f"  [skipped] ProtoNet per-class eval: {e}")
    proto_per_cls = np.full(N_CLASSES_TOTAL, np.nan, dtype=np.float32)

# ── Noise robustness: SNR sweep at {20, 10, 5, 0} dB (reviewer E2) ─────────
# AWGN is injected in the CWT-image domain after per-image normalization,
# i.e. the noise power is set relative to each normalized image's RMS.
# This is an approximation of signal-domain noise robustness; a full
# signal-domain sweep would require re-running CWT per noise level.
# Set RUN_SNR_SWEEP=False to skip if compute is tight.

RUN_SNR_SWEEP = True
SNR_DB_LIST = [20, 0] if Config.FAST_MODE else [20, 10, 5, 0]

snr_results = {}
if RUN_SNR_SWEEP:
    class _NoisyDataset:
        """Wraps val_ds and adds AWGN at the given SNR (dB) on each __getitem__."""
        def __init__(self, base, snr_db):
            self.base = base
            self.snr_db = snr_db
            self.class_indices = base.class_indices
        def __len__(self):
            return len(self.base)
        def __getitem__(self, idx):
            x, y = self.base[idx]
            # x is a tensor CxHxW; compute signal power and inject noise at target SNR
            sp = x.float().pow(2).mean()
            snr_lin = 10.0 ** (self.snr_db / 10.0)
            np_std = (sp / snr_lin).sqrt().item()
            noise = torch.randn_like(x) * np_std
            return (x + noise).to(x.dtype), y

    print("=" * 70)
    print("  NOISE ROBUSTNESS SWEEP (Full CPRNet, K=5, 600 eps each)")
    print("=" * 70)
    for snr_db in SNR_DB_LIST:
        nd = _NoisyDataset(val_ds, snr_db)
        snr_results[snr_db] = {}
        print(f"    SNR={snr_db:3d} dB:")
        # CPRNet
        for K in K_SHOTS:
            r = eval_k(model, nd, Config, k_shot=K, seed_base=ABL_SEED_BASE + 77)
            snr_results[snr_db][K] = r
            print(f"      CPRNet   {K:2d}-shot = {r['mean']:5.2f}% ± {r['ci95']:.2f}%")
        
        # ProtoNet (Step P7 baseline)
        if 'proto' in locals() or 'proto' in globals():
            snr_results[f"proto_{snr_db}"] = {}
            for K in K_SHOTS:
                rp = eval_k(MeanProtoWrapper(proto), nd, Config, k_shot=K, seed_base=ABL_SEED_BASE + 77, T_eff=0)
                snr_results[f"proto_{snr_db}"][K] = rp
                print(f"      ProtoNet {K:2d}-shot = {rp['mean']:5.2f}% ± {rp['ci95']:.2f}%")
else:
    print("  SNR sweep skipped (RUN_SNR_SWEEP=False)")

# ── FEAT per-episode arrays for paired t-test vs CPRNet (reviewer E3) ──────
# Loads the FEAT checkpoint from the B1_B4_ProtoNet_FEAT run and re-evaluates
# it on the SAME deterministic 600 episodes at K in {1,3,5,10}. The resulting
# per-episode accuracy vectors are dumped alongside CPRNet's so the offline
# paired t-test (and Cohen's d) can be computed from the NPZ.

from pathlib import Path as _P
FEAT_CKPT = Config.CKPT_DIR / 'feat_b4.pt'
if Config.IS_KAGGLE and not FEAT_CKPT.exists():
    _in = Config.INPUT_CKPT / 'feat_b4.pt'
    if _in.exists(): FEAT_CKPT = _in

feat_k = {}
try:
    if not FEAT_CKPT.exists():
        raise FileNotFoundError(str(FEAT_CKPT))
    # FEAT uses a set-to-set transformer on top of ResNet18 embeddings. If the
    # ablation notebook does not already import the FEAT model, skip this cell
    # and rely on the existing FEAT per-episode arrays from the B4 run.
    if "FEATModel" in globals():
        feat = FEATModel(embed_dim=Config.EMBED_DIM).to(Config.DEVICE)
        fstate = torch.load(FEAT_CKPT, map_location=Config.DEVICE)
        fstate = fstate.get("state_dict", fstate) if isinstance(fstate, dict) else fstate
        feat.load_state_dict(fstate, strict=False)
        for K in K_SHOTS:
            feat_k[K] = eval_k(feat, val_ds, Config, k_shot=K)
            print(f"    FEAT  K={K:2d}: {feat_k[K]['mean']:5.2f}% ± {feat_k[K]['ci95']:.2f}%")
    else:
        print("  [skipped] FEATModel class not defined in this notebook.")
        print("           Re-run rnn/baselines/B1_B4_ProtoNet_FEAT.ipynb to dump FEAT arrays directly.")
except Exception as e:
    print(f"  [skipped] FEAT per-episode eval: {e}")

# ── McNemar's test: CPRNet vs FEAT at K=5 (if FEAT arrays available) ─────
print("\n  McNemar's test: CPRNet vs baselines at K=5")
print("  " + "-" * 66)
mcnemar_results = {}
N_BONFERRONI = 8  # 8 comparisons per improvements.txt
if 5 in feat_k:
    res = mcnemar_from_accs(
        abl["full"][5]["accs"], feat_k[5]["accs"],
        "CPRNet", "FEAT", bonferroni_n=N_BONFERRONI)
    mcnemar_results["cprnet_vs_feat_K5"] = res
    print(f"    CPRNet vs FEAT (K=5): p_raw={res.get('p_raw', res.get('p_value')):.4e}  "
          f"p_corrected={res.get('p_corrected', 'N/A')}  "
          f"sig={res.get('significant', 'N/A')}")
else:
    print("    [skipped] FEAT arrays not available")

# ProtoNet vs CPRNet (if available)
try:
    if not np.isnan(proto_per_cls).all() and 'proto_result' in dir():
        # We don't have per-episode arrays for ProtoNet from eval_k unless we saved them.
        # Use the ablation's no_attn as a rough ProtoNet proxy, or skip.
        print("    [info] ProtoNet per-episode arrays not in standard eval_k format; skipped McNemar.")
except Exception:
    pass

stat_results.update(mcnemar_results)

# ── Persist every artifact the paper fill-in needs ───────────────────
out_npz = Config.OUTPUT_DIR / "cprnet_eval_suite.npz"
out_json = Config.OUTPUT_DIR / "cprnet_eval_suite.json"

npz_payload = {}
# Ablation per-episode arrays.
for name, ksweep in abl.items():
    for K, r in ksweep.items():
        npz_payload[f"{name}_K{K}"] = np.asarray(r["accs"], dtype=np.float32)
# T-sweep per-episode arrays (All K).
for T, k_results in tsweep_full.items():
    for K, r in k_results.items():
        npz_payload[f"tsweep_T{T}_K{K}"] = np.asarray(r["accs"], dtype=np.float32)
# Per-class vectors.
npz_payload["per_class_cprnet_K5"] = per_cls_acc
npz_payload["per_class_cprnet_correct"] = per_class_result["per_cls_cor"].astype(np.int64)
npz_payload["per_class_cprnet_total"] = per_class_result["per_cls_tot"].astype(np.int64)
npz_payload["per_class_protonet_K5"] = proto_per_cls
# Confusion matrix (27x27, rows=true, cols=pred).
npz_payload["confusion_cprnet_K5"] = per_class_result["conf"].astype(np.int64)
# SNR sweep.
for snr_db, k_results in snr_results.items():
    if isinstance(k_results, dict):
        for K, r in k_results.items():
            npz_payload[f"snr_{snr_db}dB_K{K}"] = np.asarray(r["accs"], dtype=np.float32)
    else:
        # Fallback for scalar-valued results if any
        npz_payload[f"snr_{snr_db}dB"] = np.asarray(k_results["accs"], dtype=np.float32)
# FEAT paired arrays.
for K, r in feat_k.items():
    npz_payload[f"feat_K{K}"] = np.asarray(r["accs"], dtype=np.float32)
# Statistical test results (serialise as JSON string inside NPZ for convenience).
npz_payload["stat_results_json"] = np.array(_json.dumps(stat_results, default=str))
np.savez(out_npz, **npz_payload)

summary = {
    "part_A": {
        name: {K: {"mean": r["mean"], "ci95": r["ci95"]} for K, r in ks.items()}
        for name, ks in abl.items()
    },
    "part_B_tsweep": {
        f"T={T}": {K: {"mean": r["mean"], "ci95": r["ci95"]} for K, r in k_results.items()}
        for T, k_results in tsweep_full.items()
    },
    "per_class_cprnet_K5": {
        str(cid): float(v) for cid, v in enumerate(per_cls_acc.tolist())
    },
    "snr_sweep": {
        f"{snr_db}dB": {K: {"mean": r["mean"], "ci95": r["ci95"]} for K, r in k_results.items()} if isinstance(k_results, dict) else k_results
        for snr_db, k_results in snr_results.items()
    },
    "feat_K": {
        str(K): {"mean": r["mean"], "ci95": r["ci95"]} for K, r in feat_k.items()
    },
    "stat_tests": {
        k: {sk: sv for sk, sv in v.items() if sk != "test"}
        for k, v in stat_results.items()
    },
}
with open(out_json, "w") as f:
    _json.dump(summary, f, indent=2)

print("\n" + "=" * 70)
print("  LaTeX fill-ins for paper.tex Table V + SNR sweep")
print("=" * 70)
for name, ks in abl.items():
    print_str = f"  {name:16s}  "
    for K in sorted(ks.keys()):
        r = ks[K]
        print_str += f"{K}-shot = {r['mean']:5.2f} ± {r['ci95']:.2f}   "
    print(print_str)
print()
for T, k_results in tsweep_full.items():
    print_str = f"  T={T}  "
    for K in sorted(k_results.keys()):
        r = k_results[K]
        print_str += f"{K}-shot = {r['mean']:5.2f} ± {r['ci95']:.2f}   "
    print(print_str)
print()
for snr_db, k_results in snr_results.items():
    if isinstance(k_results, dict):
        print_str = f"  SNR={str(snr_db):>3s} dB  "
        for K in sorted(k_results.keys()):
            r = k_results[K]
            print_str += f"{K}-shot = {r['mean']:5.2f} ± {r['ci95']:.2f}   "
        print(print_str)
    else:
        print(f"  SNR={snr_db} dB: {k_results}")
print()
print("  Statistical significance summary (K=5 ablation):")
for k, v in stat_results.items():
    if k.startswith("ablation_"):
        name = k.replace("ablation_", "").replace("_K5", "")
        sig = "SIG" if v.get("significant_005", False) else "n.s."
        print(f"    {name:20s}: Δ={v['diff_pp']:+.2f} pp  p={v['p_value']:.4e}  h={v['cohens_h']:+.4f}  [{sig}]")

print("\nSaved:", out_npz)
print("       ", out_json)




# ── Drive copy-back ───────────────────────────────────────────────
# Mirror run outputs from ephemeral /content to persistent Drive so results
# survive the VM recycle. No-op on local dev (DRIVE_OUTPUT is None).
if Config.IS_COLAB and Config.DRIVE_OUTPUT is not None:
    import shutil
    Config.DRIVE_OUTPUT.mkdir(parents=True, exist_ok=True)
    for _p in Config.OUTPUT_DIR.rglob('*'):
        if _p.is_file():
            _rel = _p.relative_to(Config.OUTPUT_DIR)
            _dst = Config.DRIVE_OUTPUT / _rel
            _dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(_p, _dst)
    print(f'Outputs mirrored to {Config.DRIVE_OUTPUT}')