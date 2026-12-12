"""Train the knee model: MRI in, 12 probabilities out.

knee_preproc.py turns each study into up to six volumes, one per plane and contrast. From each
volume we take K slices, and each slice goes in with its two neighbours as a 3-channel image:

    slices   -> ResNet50 -> attention over the slices       -> one vector per volume
    volumes  -> small transformer (missing volumes masked)  -> 12 logits

The targets are the language models' scores, kept as probabilities. A short speed test at the
start works out how many epochs fit in --time-budget-min.

Written to --out: the weights (model_fold{F}.pt), the predictions on the held-out fold
(oof_fold{F}.csv) and on the 58 labelled studies (gold_fold{F}.csv), and metrics_fold{F}.json.
"""
from __future__ import annotations

import argparse
import fnmatch
import io
import json
import math
import os
import time
import zipfile

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

LABELS = ['ACL', 'MCL', 'Medial Meniscus', 'Lateral Meniscus', 'Medial OA', 'Lateral OA',
          'PF OA', 'Effusion', 'Synovitis', "Baker's", 'Contusion', 'Fracture']
SLOTS = ["sag_fluid_fs", "sag_nonfluid_nofs", "cor_fluid_fs",      # same order as knee_preproc.SLOTS
         "cor_nonfluid_nofs", "axi_fluid_fs", "axi_nonfluid_nofs"]
SKIP_DIRS = ("competitions", "models", "rsna-knee-abnormality-detection")


def find_all(root: str, pattern: str) -> list[str]:
    hits = []
    for dirpath, dirnames, filenames in os.walk(root):
        if dirpath == root:
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]   # never walk the DICOMs
        hits += [os.path.join(dirpath, f) for f in fnmatch.filter(filenames, pattern)]
    return sorted(hits)


def auc(s, y) -> float:
    s, y = np.asarray(s, float), np.asarray(y, int)
    p, n = s[y == 1], s[y == 0]
    if len(p) == 0 or len(n) == 0:
        return float("nan")
    order = np.argsort(np.r_[p, n], kind="mergesort")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    allv = np.r_[p, n]                                   # average ranks for ties
    for v in np.unique(allv):
        m = allv == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return float((ranks[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


def pick_slices(D, k, train):
    if train:                                            # one random slice per equal-width bin
        edges = np.linspace(0, D, k + 1)
        return np.array([np.random.randint(int(a), max(int(a) + 1, int(b))) for a, b in zip(edges[:-1], edges[1:])]).clip(0, D - 1)
    return np.linspace(0, D - 1, k).round().astype(int)


def study_arrays(vols, k, img, train):
    """Canonical slot volumes (dict or NpzFile: slot -> (D, 256, 256) uint8) -> model inputs.
    Shared by training (KneeDataset) and the submission notebook, so test inputs are built
    exactly like validation inputs. Returns x (6, k, 3, img, img) uint8, mask (6,), pos (6, k)."""
    names = set(vols.files) if hasattr(vols, "files") else set(vols)
    x = np.zeros((len(SLOTS), k, 3, img, img), np.uint8)
    mask = np.zeros(len(SLOTS), bool)
    pos = np.zeros((len(SLOTS), k), np.float32)
    oy = ox = None                                   # crop offset: same for every slot of a study
    for si, s in enumerate(SLOTS):
        if s not in names:
            continue
        v = vols[s]
        D = len(v)
        if D == 0:
            continue
        if oy is None:                               # cache side length (256 or 384) decides the margin
            margin = max(v.shape[-1] - img, 0)
            oy, ox = (np.random.randint(0, margin + 1, 2) if train else (margin // 2, margin // 2))
        z = pick_slices(D, k, train)
        tri = np.stack([v[np.clip(z - 1, 0, D - 1)], v[z], v[np.clip(z + 1, 0, D - 1)]], axis=1)
        x[si] = tri[:, :, oy:oy + img, ox:ox + img]
        mask[si] = True
        pos[si] = z / max(D - 1, 1)
    if not mask.any():                                   # keep the transformer mask non-empty
        mask[SLOTS.index("axi_fluid_fs")] = True
    return x, mask, pos


class KneeDataset(Dataset):
    def __init__(self, studies, targets, zip_of, k, img, train):
        self.studies, self.targets, self.zip_of = list(studies), targets, zip_of
        self.k, self.img, self.train = k, img, train
        self._zips = {}                                   # opened lazily inside each worker

    def __len__(self):
        return len(self.studies)

    def _read(self, st):
        path = self.zip_of[st]
        if path not in self._zips:
            self._zips[path] = zipfile.ZipFile(path)
        return np.load(io.BytesIO(self._zips[path].read(f"{st}.npz")))

    def __getitem__(self, i):
        st = self.studies[i]
        try:
            vols = self._read(st)
        except Exception:
            vols = {}
        x, mask, pos = study_arrays(vols, self.k, self.img, self.train)
        t = self.targets[i] if self.targets is not None else np.zeros(len(LABELS), np.float32)
        return torch.from_numpy(x), torch.from_numpy(mask), torch.from_numpy(pos), torch.as_tensor(t, dtype=torch.float32), i


class HFEncoder(nn.Module):
    """A HuggingFace vision backbone (e.g. metaresearch/dinov2 PyTorch/small) behind the same
    surface timm gives us: .num_features, .pretrained_cfg, forward(x) -> (B, C).

    Loaded from a local directory, because the submission notebook has no internet. Features are
    the CLS token joined to the mean patch token, the usual way to read out DINOv2.
    """

    def __init__(self, path):
        super().__init__()
        from transformers import AutoModel
        self.bb = AutoModel.from_pretrained(path, local_files_only=True)
        hid = self.bb.config.hidden_size
        self.num_features = 2 * hid
        self.pretrained_cfg = {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)}
        print(f"HF encoder {os.path.basename(path)}: hidden {hid}, features {self.num_features}", flush=True)

    def forward(self, x):
        out = self.bb(pixel_values=x).last_hidden_state          # (B, 1 + N, hid)
        return torch.cat([out[:, 0], out[:, 1:].mean(1)], dim=-1)


def find_hf_dir(root, needle):
    """Find an attached HuggingFace model. Skips the competition folder, whose 819,000 image files
    take about 10 minutes to walk through."""
    hits = []
    for d, dirnames, fs in os.walk(root):
        if d == root:
            dirnames[:] = [x for x in dirnames if x not in ("competitions", "rsna-knee-abnormality-detection")]
        if "config.json" in fs and needle.lower() in d.lower():
            hits.append(d)
    assert hits, f"no directory containing config.json matching {needle!r} under {root} -- attach the model"
    return sorted(hits, key=len)[0]

class KneeNet(nn.Module):
    def __init__(self, backbone, pretrained, d=256, label_queries=False, img=224, hf_dir=""):
        super().__init__()
        if hf_dir:
            self.enc = HFEncoder(hf_dir)
        else:
            try:                                         # ViTs (DINOv2 is patch-14) need img_size at creation
                self.enc = timm.create_model(backbone, pretrained=pretrained, num_classes=0, img_size=img)
            except TypeError:                            # CNNs reject the kwarg
                self.enc = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        C = self.enc.num_features
        cfg = self.enc.pretrained_cfg if isinstance(self.enc.pretrained_cfg, dict) else dict(self.enc.pretrained_cfg)
        self.register_buffer("mean", torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(cfg.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1) * 255)
        self.proj = nn.Sequential(nn.Linear(C, d), nn.LayerNorm(d), nn.GELU())
        self.pos = nn.Linear(1, d)
        self.slot_emb = nn.Embedding(len(SLOTS), d)
        self.slice_attn = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))
        layer = nn.TransformerEncoderLayer(d, 4, d * 2, dropout=0.1, batch_first=True, norm_first=True)
        self.slot_tf = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.label_queries = label_queries
        if label_queries:                                # each label pools the slots it cares about
            self.q = nn.Parameter(torch.randn(len(LABELS), d) * 0.02)
            self.q_attn = nn.MultiheadAttention(d, 4, dropout=0.1, batch_first=True)
            self.norm_q = nn.LayerNorm(d)
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, 1))
        else:
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.2), nn.Linear(d, len(LABELS)))

    def forward(self, x, mask, pos, aug=False):
        B, S, K, _, H, W = x.shape
        sel = mask.nonzero(as_tuple=False)               # (M, 2): present (study, slot)
        imgs = x[sel[:, 0], sel[:, 1]].reshape(-1, 3, H, W).float()
        if aug:                                          # per-image contrast / brightness jitter
            n = imgs.shape[0]
            c = torch.empty(n, 1, 1, 1, device=imgs.device).uniform_(0.8, 1.2)
            b = torch.empty(n, 1, 1, 1, device=imgs.device).uniform_(-20, 20)
            m = imgs.mean(dim=(1, 2, 3), keepdim=True)
            imgs = ((imgs - m) * c + m + b).clamp(0, 255)
        imgs = ((imgs - self.mean) / self.std).contiguous(memory_format=torch.channels_last)
        feats = self.enc(imgs).float()
        M = sel.shape[0]
        f = self.proj(feats).view(M, K, -1) + self.pos(pos[sel[:, 0], sel[:, 1]].unsqueeze(-1))
        a = torch.softmax(self.slice_attn(f).squeeze(-1), dim=1)
        slot_vec = (a.unsqueeze(-1) * f).sum(1) + self.slot_emb(sel[:, 1])
        tokens = torch.zeros(B, S, slot_vec.shape[-1], device=x.device, dtype=slot_vec.dtype)
        tokens[sel[:, 0], sel[:, 1]] = slot_vec
        h = self.slot_tf(tokens, src_key_padding_mask=~mask)
        m = mask.unsqueeze(-1).to(h.dtype)
        if self.label_queries:
            q = self.q.unsqueeze(0).expand(B, -1, -1).to(h.dtype)          # (B, 12, d)
            attn, _ = self.q_attn(q, h, h, key_padding_mask=~mask, need_weights=False)
            out = self.head(self.norm_q(attn)).squeeze(-1)                  # (B, 12)
            assert out.shape == (B, len(LABELS)), out.shape
            return out
        return self.head((h * m).sum(1) / m.sum(1).clamp(min=1))


def loader(ds, bs, workers, shuffle):
    # Eval loaders are not persistent: their workers exit after each pass instead of holding
    # prefetched 16-slice batches in RAM for the rest of training.
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, pin_memory=torch.cuda.is_available(),
                      drop_last=shuffle, persistent_workers=shuffle and workers > 0,
                      prefetch_factor=(4 if shuffle else 2) if workers > 0 else None)


def mem_gb():
    try:
        import psutil
        me = psutil.Process()
        rss = sum(p.memory_info().rss for p in [me] + me.children(recursive=True)) / 1e9
        return f"rss_tree {rss:.1f} GB, avail {psutil.virtual_memory().available / 1e9:.1f} GB"
    except Exception:
        return "mem n/a"


@torch.no_grad()
def predict(model, dl, device, amp):
    model.eval()
    out = np.zeros((len(dl.dataset), len(LABELS)), np.float32)
    for x, mask, pos, _, idx in dl:
        x, mask, pos = x.to(device, non_blocking=True), mask.to(device), pos.to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            out[idx.numpy()] = torch.sigmoid(model(x, mask, pos).float()).cpu().numpy()
    return out


def freeze_encoder(enc, keep_last):
    """Freeze the backbone except its last `keep_last` transformer blocks and final norm.
    This is what makes a vision transformer fit on a T4 GPU. keep_last=0 freezes everything."""
    blocks = getattr(enc, "blocks", None)
    if blocks is None:                                   # HuggingFace layout
        blocks = getattr(getattr(getattr(enc, "bb", None), "encoder", None), "layer", None)
    assert blocks is not None, "freeze-blocks expects a ViT with .blocks or .bb.encoder.layer"
    for p in enc.parameters():
        p.requires_grad = False
    for blk in list(blocks)[len(blocks) - keep_last:] if keep_last else []:
        for p in blk.parameters():
            p.requires_grad = True
    for name in ("norm", "fc_norm", "head_norm", "layernorm"):
        mod = getattr(enc, name, None) or getattr(getattr(enc, "bb", None), name, None)
        if isinstance(mod, nn.Module):
            for p in mod.parameters():
                p.requires_grad = True
    n_tr = sum(p.numel() for p in enc.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in enc.parameters())
    print(f"freeze-blocks {keep_last}: encoder trainable {n_tr/1e6:.1f}M of {n_all/1e6:.1f}M", flush=True)

def load_init_weights(enc, path):
    """Replace timm's ImageNet weights with another checkpoint, such as RadImageNet's.

    Checkpoints name their layers differently. RadImageNet's ResNet50.pt numbers them
    (backbone.0, backbone.4) where timm names them (conv1, layer1), so we try a few renamings and
    keep the one that matches most tensors by name and shape. A poor match stops the run, so we
    never train an ImageNet model by mistake.
    """
    try:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        sd = torch.load(path, map_location="cpu", weights_only=False)
        print("init-weights: weights_only load failed, fell back to full unpickle", flush=True)
    if not isinstance(sd, dict):
        sd = sd.state_dict()
    for k in ("state_dict", "model", "model_state_dict", "net"):
        if k in sd and isinstance(sd[k], dict):
            sd = sd[k]
            break

    def strip(k):
        for pre in ("module.", "backbone.", "encoder.", "model.", "features."):
            if k.startswith(pre):
                return k[len(pre):]
        return k

    # torchvision resnet as a flat Sequential -> timm's named blocks
    seq2timm = {"0": "conv1", "1": "bn1", "4": "layer1", "5": "layer2", "6": "layer3", "7": "layer4"}

    def positional(k):
        head, _, rest = k.partition(".")
        return f"{seq2timm[head]}.{rest}" if head in seq2timm and rest else k

    own = enc.state_dict()
    best, best_name = {}, "none"
    for name, rename in (("as-is", lambda k: k), ("stripped", strip),
                         ("stripped+positional", lambda k: positional(strip(k)))):
        cand = {rename(k): v for k, v in sd.items()}
        fit = {k: v for k, v in cand.items() if k in own and own[k].shape == v.shape}
        print(f"init-weights: {name} -> {len(fit)}/{len(own)} tensors", flush=True)
        if len(fit) > len(best):
            best, best_name = fit, name

    enc.load_state_dict(best, strict=False)
    print(f"init-weights {os.path.basename(path)}: loaded {len(best)}/{len(own)} via {best_name}; "
          f"{len(own) - len(best)} left at the timm init", flush=True)
    assert len(best) >= 0.9 * len(own), (
        f"checkpoint matched only {len(best)}/{len(own)} tensors -- wrong key layout, refusing to "
        f"train a mostly-ImageNet model under an --init-weights label")
    assert any(k.startswith(("conv1", "stem", "patch_embed")) for k in best), "stem weights did not load"
    return len(best)


def build(args, device, n_steps):
    model = KneeNet(args.backbone, args.pretrained, label_queries=bool(args.label_queries),
                    img=args.img, hf_dir=args.hf_dir)
    if args.init_weights:
        load_init_weights(model.enc, find_all(args.input_root, args.init_weights)[0])
    if args.freeze_blocks >= 0:
        freeze_encoder(model.enc, args.freeze_blocks)
    model = model.to(device)
    model.enc.to(memory_format=torch.channels_last)
    enc_params = [p for p in model.enc.parameters() if p.requires_grad]
    ids = {id(p) for p in model.enc.parameters()}
    other = [p for p in model.parameters() if id(p) not in ids and p.requires_grad]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": args.lr_enc},
                             {"params": other, "lr": args.lr_head}], weight_decay=args.wd)
    warm = max(1, int(0.05 * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, max(0, s - warm) / max(1, n_steps - warm)))))
    return model, opt, sched


def train_steps(model, opt, sched, scaler, dl_iter_fn, n, device, amp, log_every=0, t_start=None):
    model.train()
    crit = nn.BCEWithLogitsLoss()
    losses = []
    for step in range(n):
        x, mask, pos, y, _ = dl_iter_fn()
        x, mask, pos, y = x.to(device, non_blocking=True), mask.to(device), pos.to(device), y.to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(x, mask, pos, aug=True)
        loss = crit(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        losses.append(loss.item())
        if log_every and (step + 1) % log_every == 0:
            print(f"    step {step + 1}/{n} loss {np.mean(losses[-log_every:]):.4f} "
                  f"({(time.time() - t_start) / 60:.1f} min)", flush=True)
    return float(np.mean(losses)) if losses else float("nan")


def cycle(dl):
    while True:
        for batch in dl:
            yield batch


def evaluate(preds, targets_soft, gold_preds=None, gold_y=None):
    hard = (targets_soft > 0.5).astype(int)
    per = {c: auc(preds[:, k], hard[:, k]) for k, c in enumerate(LABELS)}
    res = {"oof_macro_auc": float(np.nanmean(list(per.values()))), "oof_per_label": per}
    if gold_preds is not None:
        g = {c: auc(gold_preds[:, k], gold_y[:, k]) for k, c in enumerate(LABELS)}
        res.update(gold_macro_auc=float(np.nanmean(list(g.values()))), gold_per_label=g)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-root", default="/kaggle/input")
    ap.add_argument("--cache-filter", default="", help="substring of the cache zip path, e.g. cache384 "
                    "(needed when several caches are attached; resolutions must not be mixed)")
    ap.add_argument("--out", default="/kaggle/working" if os.path.isdir("/kaggle/working") else ".")
    ap.add_argument("--backbone", default="convnext_nano.in12k_ft_in1k")
    ap.add_argument("--pretrained", type=int, default=1)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--k-train", type=int, default=8)
    ap.add_argument("--k-eval", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--eval-batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--lr-enc", type=float, default=2e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--time-budget-min", type=float, default=100)
    ap.add_argument("--min-epochs", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=20)
    ap.add_argument("--probe-steps", type=int, default=30)
    ap.add_argument("--label-queries", type=int, default=0,
                    help="1: 12 label queries cross-attend over the slot tokens instead of one shared pooled vector")
    ap.add_argument("--tta", type=int, default=1,
                    help=">1: also report metrics averaged over N jittered passes (random slice picks + crop)")
    ap.add_argument("--hf-backbone", default="", help="substring of an attached HuggingFace model "
                    "directory (e.g. 'dinov2'); replaces the timm backbone and loads offline")
    ap.add_argument("--freeze-blocks", type=int, default=-1,
                    help="ViT only: freeze the backbone except its last N blocks (+ final norm). "
                    "-1 (default) fine-tunes everything")
    ap.add_argument("--init-weights", default="", help="filename of an encoder checkpoint (searched under "
                    "--input-root) loaded into the timm backbone after creation, e.g. RadImageNet's ResNet50.pt. "
                    "Replaces the ImageNet initialisation; the run fails fast if the key layout does not match")
    ap.add_argument("--labels", default="pseudo_labels_calibrated.csv",
                    help="filename of the primary training-target CSV (searched under --input-root)")
    ap.add_argument("--labels-rankmap", default="", help="filename of a reference label CSV; each label's "
                    "values are quantile-mapped onto the reference's distribution. Keeps the ranking of "
                    "--labels but restores the reference's dynamic range (averaging teachers compresses it)")
    ap.add_argument("--labels-extra", default="", help="filename of a second label CSV to blend in "
                    "(e.g. a public label set)")
    ap.add_argument("--blend", type=float, default=0.5, help="weight of --labels-extra in the blend")
    ap.add_argument("--target", choices=["calibrated", "hard"], default="calibrated",
                    help="hard: train on (calibrated > 0.5) 0/1 targets; validation metrics unchanged")
    ap.add_argument("--limit-studies", type=int, default=0, help="debug: cap train/val studies")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.hf_dir = find_hf_dir(args.input_root, args.hf_backbone) if args.hf_backbone else ""   # once, not per build()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # one GPU per process: much faster here than nn.DataParallel
    amp = device.type == "cuda"
    print(f"device {device} x{torch.cuda.device_count() if amp else 0} | {vars(args)}", flush=True)

    zips = [z for z in find_all(args.input_root, "cache_train_shard*of*.zip") if args.cache_filter in z]
    assert zips, f"no cache zips matching {args.cache_filter!r} -- attach the outputs of notebook 08"
    zip_of = {}
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            zip_of.update({n[:-4]: z for n in zf.namelist() if n.endswith(".npz")})
    folds = pd.read_csv(find_all(args.input_root, "folds.csv")[0])
    labels_path = find_all(args.input_root, args.labels)[0]
    labels = pd.read_csv(labels_path).set_index("StudyInstanceUID")
    print(f"labels: {labels_path} ({len(labels)} studies)", flush=True)
    if args.labels_extra:
        ex = pd.read_csv(find_all(args.input_root, args.labels_extra)[0]).set_index("StudyInstanceUID")[LABELS]
        common = labels.index.intersection(ex.index)
        before = labels.loc[common, LABELS].values
        blended = (1 - args.blend) * before + args.blend * ex.loc[common, LABELS].values
        print(f"blending {args.labels_extra} at w={args.blend} on {len(common)}/{len(labels)} studies; "
              f"mean |delta| {np.abs(blended - before).mean():.3f}; per-label corr "
              f"{np.mean([np.corrcoef(before[:, k], ex.loc[common, LABELS].values[:, k])[0, 1] for k in range(len(LABELS))]):.3f}",
              flush=True)
        labels.loc[common, LABELS] = blended

    if args.labels_rankmap:
        ref = pd.read_csv(find_all(args.input_root, args.labels_rankmap)[0]).set_index("StudyInstanceUID")[LABELS]
        for k in LABELS:
            v = labels[k].values.astype(np.float64)
            rank = np.argsort(np.argsort(v))                      # 0..n-1, ties broken arbitrarily
            q = np.sort(ref[k].values.astype(np.float64))         # reference marginal
            idx = np.round(rank * (len(q) - 1) / max(len(v) - 1, 1)).astype(int)
            labels[k] = q[idx]
        print(f"rank-mapped {args.labels} onto {args.labels_rankmap} marginals "
              f"(ranking preserved, dynamic range restored)", flush=True)

    comp = next(p for p in [f"{args.input_root}/competitions/rsna-knee-abnormality-detection",
                            f"{args.input_root}/rsna-knee-abnormality-detection", args.input_root]
                if os.path.exists(os.path.join(p, "train.csv")))
    train_csv = pd.read_csv(os.path.join(comp, "train.csv")).set_index("StudyInstanceUID")
    folds = folds[folds.StudyInstanceUID.isin(zip_of)]
    sides = set()
    for z in zips:                                   # one study per zip: all caches must share a side length
        with zipfile.ZipFile(z) as zf:
            n = next(x for x in zf.namelist() if x.endswith(".npz"))
            v = np.load(io.BytesIO(zf.read(n)))
            sides.update(v[k].shape[-1] for k in v.files)
    assert len(sides) == 1, f"attached caches have different image sizes {sides} -- attach one cache only"
    cache_px = sides.pop()
    assert args.img <= cache_px, f"--img {args.img} exceeds cache {cache_px}"
    print(f"cache: {len(zip_of)} studies in {len(zips)} zips at {cache_px}px; folds rows in cache: {len(folds)}", flush=True)

    tr = folds[(folds.fold >= 0) & (folds.fold != args.fold)].StudyInstanceUID.tolist()
    va = folds[folds.fold == args.fold].StudyInstanceUID.tolist()
    go = folds[folds.fold == -1].StudyInstanceUID.tolist()
    if args.limit_studies:
        tr, va, go = tr[:args.limit_studies], va[:args.limit_studies], go[:args.limit_studies]
    y_tr, y_va = labels.loc[tr, LABELS].values.astype(np.float32), labels.loc[va, LABELS].values.astype(np.float32)
    y_go = train_csv.loc[go, LABELS].values.astype(np.float32)
    print(f"fold {args.fold}: train {len(tr)}, val {len(va)}, gold {len(go)}", flush=True)

    y_tr_target = (y_tr > 0.5).astype(np.float32) if args.target == "hard" else y_tr
    ds_tr = KneeDataset(tr, y_tr_target, zip_of, args.k_train, args.img, train=True)
    dl_tr = loader(ds_tr, args.batch, args.workers, shuffle=True)
    dl_va = loader(KneeDataset(va, y_va, zip_of, args.k_eval, args.img, train=False), args.eval_batch, args.workers, shuffle=False)
    dl_go = loader(KneeDataset(go, y_go, zip_of, args.k_eval, args.img, train=False), args.eval_batch, args.workers, shuffle=False)
    steps_per_epoch = len(dl_tr)

    # ---- speed probe: real batches, real model; weights discarded afterwards ----
    # An OOM here halves --batch and retries, so a too-large batch costs a minute, not a run.
    OOM = getattr(torch, "OutOfMemoryError", RuntimeError)
    while True:
        scaler = torch.amp.GradScaler(enabled=amp)
        model, opt, sched = build(args, device, n_steps=10_000)
        it = cycle(dl_tr)
        warm = min(5, args.probe_steps)
        try:
            train_steps(model, opt, sched, scaler, lambda: next(it), warm, device, amp)
            if amp:
                torch.cuda.synchronize()
            tp = time.time()
            n_probe = max(1, args.probe_steps - warm)
            train_steps(model, opt, sched, scaler, lambda: next(it), n_probe, device, amp)
            if amp:
                torch.cuda.synchronize()
            sec_step = (time.time() - tp) / n_probe
            te = time.time()
            n_eval_probe = min(len(va), 4 * args.eval_batch)              # eval peaks higher: k_eval > k_train
            predict(model, loader(KneeDataset(va[:n_eval_probe], y_va[:n_eval_probe], zip_of, args.k_eval, args.img, False),
                                  args.eval_batch, args.workers, False), device, amp)
            sec_eval_study = (time.time() - te) / max(n_eval_probe, 1)
            break
        except OOM:
            del model, opt, sched, it
            if amp:
                torch.cuda.empty_cache()
            if args.batch <= 1:
                raise
            args.batch = max(1, args.batch // 2)
            args.eval_batch = max(1, min(args.eval_batch, args.batch))
            print(f"OOM in probe (warm-up, timing or eval) -> retrying with --batch {args.batch} --eval-batch {args.eval_batch}", flush=True)
            ds_tr = KneeDataset(tr, y_tr_target, zip_of, args.k_train, args.img, train=True)
            dl_tr = loader(ds_tr, args.batch, args.workers, shuffle=True)
            dl_va = loader(KneeDataset(va, y_va, zip_of, args.k_eval, args.img, train=False), args.eval_batch, args.workers, shuffle=False)
            dl_go = loader(KneeDataset(go, y_go, zip_of, args.k_eval, args.img, train=False), args.eval_batch, args.workers, shuffle=False)
            steps_per_epoch = len(dl_tr)
    mem = torch.cuda.max_memory_allocated() / 1e9 if amp else 0
    del model, opt, sched, it
    if amp:
        torch.cuda.empty_cache()

    epoch_min = steps_per_epoch * sec_step / 60
    evals_min = (2 * len(va) + len(go)) * sec_eval_study / 60 * 1.2       # 2 val evals + gold
    spent = (time.time() - t0) / 60
    epochs = int(np.clip((args.time_budget_min - spent - evals_min) // max(epoch_min, 1e-6), args.min_epochs, args.max_epochs))
    probe = {"sec_per_step": sec_step, "images_per_step_approx": args.batch * 5 * args.k_train,
             "epoch_min": epoch_min, "sec_eval_per_study": sec_eval_study, "max_mem_gb": mem, "epochs": epochs}
    print(f"probe: {sec_step:.2f} s/step x {steps_per_epoch} steps = {epoch_min:.1f} min/epoch; "
          f"eval {sec_eval_study:.2f} s/study; peak mem {mem:.1f} GB -> {epochs} epochs "
          f"(budget {args.time_budget_min} min, {spent:.1f} min spent)", flush=True)

    # ---- training ----
    total = epochs * steps_per_epoch
    model, opt, sched = build(args, device, n_steps=total)
    scaler = torch.amp.GradScaler(enabled=amp)
    it = cycle(dl_tr)
    history = []
    for ep in range(1, epochs + 1):
        loss = train_steps(model, opt, sched, scaler, lambda: next(it), steps_per_epoch, device, amp,
                           log_every=max(1, steps_per_epoch // 4), t_start=t0)
        row = {"epoch": ep, "train_loss": loss, "min": (time.time() - t0) / 60}
        if ep == epochs or ep == max(1, epochs // 2):
            p_va = predict(model, dl_va, device, amp)
            row.update({k: v for k, v in evaluate(p_va, y_va).items() if k == "oof_macro_auc"})
        history.append(row)
        print(f"  epoch {ep}/{epochs}: " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items())
              + f" | {mem_gb()}", flush=True)

    p_go = predict(model, dl_go, device, amp)
    res = evaluate(p_va, y_va, p_go, y_go)
    if args.tta > 1:                                     # jittered passes: train-style slice picks, averaged
        tta_va = np.mean([predict(model, loader(KneeDataset(va, y_va, zip_of, args.k_eval, args.img, True),
                                                args.eval_batch, args.workers, False), device, amp) for _ in range(args.tta)], axis=0)
        tta_go = np.mean([predict(model, loader(KneeDataset(go, y_go, zip_of, args.k_eval, args.img, True),
                                                args.eval_batch, args.workers, False), device, amp) for _ in range(args.tta)], axis=0)
        t = evaluate(tta_va, y_va, tta_go, y_go)
        res.update(tta_oof_macro_auc=t["oof_macro_auc"], tta_gold_macro_auc=t["gold_macro_auc"], tta_passes=args.tta)
        print(f"TTA x{args.tta}: OOF {t['oof_macro_auc']:.4f} (plain {res['oof_macro_auc']:.4f}), "
              f"gold {t['gold_macro_auc']:.4f} (plain {res['gold_macro_auc']:.4f})", flush=True)
        pd.DataFrame(tta_va, columns=LABELS).assign(StudyInstanceUID=va).to_csv(os.path.join(args.out, f"oof_tta_fold{args.fold}.csv"), index=False)
        pd.DataFrame(tta_go, columns=LABELS).assign(StudyInstanceUID=go).to_csv(os.path.join(args.out, f"gold_tta_fold{args.fold}.csv"), index=False)
    res.update(probe=probe, history=history, args=vars(args), minutes=(time.time() - t0) / 60,
               n_train=len(tr), n_val=len(va), n_gold=len(go))

    tag = f"fold{args.fold}"
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()},
               os.path.join(args.out, f"model_{tag}.pt"))
    pd.DataFrame(p_va, columns=LABELS).assign(StudyInstanceUID=va).to_csv(os.path.join(args.out, f"oof_{tag}.csv"), index=False)
    pd.DataFrame(p_go, columns=LABELS).assign(StudyInstanceUID=go).to_csv(os.path.join(args.out, f"gold_{tag}.csv"), index=False)
    json.dump(res, open(os.path.join(args.out, f"metrics_{tag}.json"), "w"), indent=2, default=float)

    print(f"\nOOF macro-AUC vs pseudo-labels (fold {args.fold}): {res['oof_macro_auc']:.4f}")
    print(f"gold-58 macro-AUC: {res['gold_macro_auc']:.4f}")
    print(pd.DataFrame({"oof_auc": res["oof_per_label"], "gold_auc": res["gold_per_label"]}).round(3).to_string())
    print(f"total {res['minutes']:.1f} min")


if __name__ == "__main__":
    main()
