"""
Based on code from https://github.com/yejy53/CVG-Text — thanks to the original authors.

Utility functions for D2Geo: logging, seeding, position embedding resizing,
and geographic hard negative sampling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import os
import sys
import logging
import re
from torch.utils.data import Sampler
from torchvision import transforms
from torchvision.transforms import Resize, CenterCrop


# ============================================================================
# Logging & Seeding
# ============================================================================

class PrintLogger:
    """Redirect stdout to both terminal and log file."""
    def __init__(self, logger):
        self.logger = logger
        self.terminal = sys.stdout

    def write(self, message):
        if message.strip() != "":
            self.logger.info(message.strip())

    def flush(self):
        pass


def setup_logging(logdir, safe_model_name, hyperparams):
    """Set up logging to file and console."""
    log_dir = os.path.join(logdir, safe_model_name)
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f'{hyperparams}.log')

    # Create logger first before redirecting stdout
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # Create file handler (write to log file)
    fh = logging.FileHandler(log_file, encoding='utf-8')
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter('%(message)s'))

    # Create console handler (write to terminal)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter('%(message)s'))

    # Add handlers (clear any existing first)
    logger.handlers.clear()
    logger.addHandler(fh)
    logger.addHandler(ch)

    # Redirect stdout to PrintLogger (will also write to log file via logger)
    sys.stdout = PrintLogger(logger)


def setup_seed(seed):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


# ============================================================================
# Position Embedding Utilities
# ============================================================================

def interpolate_pos_embedding(pos_embedding, new_seq_len):
    """Interpolate 1D position embedding to a new sequence length."""
    pos_embedding = pos_embedding.unsqueeze(0).permute(0, 2, 1)
    pos_embedding = F.interpolate(pos_embedding, size=new_seq_len,
                                   mode='linear', align_corners=False)
    pos_embedding = pos_embedding.permute(0, 2, 1).squeeze(0)
    return pos_embedding


def resize_image(processor, model):
    """Resize processor to double-width for street-view panoramas."""
    for t in processor.transforms:
        if isinstance(t, (Resize, CenterCrop)):
            if isinstance(t.size, int):
                original_size = t.size
            elif isinstance(t.size, tuple):
                original_size = t.size[0]
            t.size = (original_size, original_size * 2)
    print(f"Image size resized to: {original_size}x{original_size * 2}")
    return (original_size, original_size * 2)


def resize_img_pos_emb(model, image_height, image_width, rank=0):
    """Resize visual positional embedding for non-square inputs."""
    def _get_patch_size(model):
        if hasattr(model.visual, 'patch_embed') and hasattr(model.visual.patch_embed, 'patch_size'):
            ps = model.visual.patch_embed.patch_size
            return ps[0] if isinstance(ps, tuple) else ps
        elif hasattr(model.visual, 'conv1') and hasattr(model.visual.conv1, 'stride'):
            return model.visual.conv1.stride[0]
        raise ValueError("Cannot determine patch size")

    patch_size = _get_patch_size(model)
    new_h = image_height // patch_size
    new_w = image_width // patch_size

    original_pos = model.visual.positional_embedding
    device = original_pos.device

    cls_token = original_pos[:1, :]
    spatial = original_pos[1:, :]

    orig_h = new_h
    orig_w = spatial.size(0) // orig_h

    if orig_h == new_h and orig_w == new_w:
        return

    spatial = spatial.view(1, orig_h, orig_w, -1)
    new_spatial = F.interpolate(
        spatial.permute(0, 3, 1, 2), size=(new_h, new_w),
        mode='bicubic', align_corners=False
    ).permute(0, 2, 3, 1).view(new_h * new_w, -1)

    model.visual.positional_embedding = nn.Parameter(
        torch.cat([cls_token, new_spatial], dim=0).to(device))

    if rank == 0:
        print(f"Pos emb resized from {orig_h}x{orig_w} to {new_h}x{new_w}")


def resize_text_pos_emb_openclip(model, new_num_tokens=300):
    """Resize OpenCLIP text positional embedding and attention mask."""
    if hasattr(model, 'text'):
        text_encoder = model.text
    elif hasattr(model, 'encode_text'):
        text_encoder = model
    else:
        raise ValueError("Cannot find text encoder")

    if hasattr(text_encoder, 'positional_embedding'):
        old_emb = text_encoder.positional_embedding
        old_len = old_emb.shape[0]
        if new_num_tokens != old_len:
            new_emb = interpolate_pos_embedding(old_emb, new_num_tokens)
            text_encoder.positional_embedding = nn.Parameter(new_emb)
            if hasattr(text_encoder, 'context_length'):
                text_encoder.context_length = new_num_tokens

    # Fix attention mask
    def _fix_mask(obj, attr):
        if hasattr(obj, attr):
            mask = getattr(obj, attr)
            if mask is not None and mask.shape[0] != new_num_tokens:
                new_mask = _build_causal_mask(new_num_tokens, mask.device, mask.dtype)
                setattr(obj, attr, new_mask)

    _fix_mask(text_encoder, 'attn_mask')
    if hasattr(text_encoder, 'transformer'):
        _fix_mask(text_encoder.transformer, 'attn_mask')

    print(f"Text pos emb resized to {new_num_tokens}")
    return model


def _build_causal_mask(n, device, dtype):
    mask = torch.empty(n, n, device=device, dtype=dtype)
    mask.fill_(float("-inf"))
    mask.triu_(1)
    return mask


# ============================================================================
# Geo Hard Negative Sampler
# ============================================================================

class GeoHardNegativeSampler(Sampler):
    """
    Geography-aware batch sampler. For each anchor sample, selects
    geographically close negatives (within hard_radius but beyond
    safe_radius) to form hard negative batches for contrastive learning.
    """

    def __init__(self, gps_coords, batch_size, safe_radius=50, hard_radius=2000,
                 drop_last=False, coord_type='latlon'):
        self.num_samples = len(gps_coords)
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.safe_radius = safe_radius
        self.hard_radius = hard_radius
        self.coord_type = coord_type.lower()

        gps_coords = np.array(gps_coords, dtype=np.float64)

        if self.coord_type == 'latlon':
            self.lats_rad = np.radians(gps_coords[:, 0])
            self.lons_rad = np.radians(gps_coords[:, 1])
            self.utm_coords = None
        elif self.coord_type == 'utm':
            self.utm_coords = gps_coords
            self.lats_rad = None
            self.lons_rad = None
        else:
            raise ValueError(f"Unknown coord_type: {coord_type}")

    def _get_haversine_distances(self, anchor_idx):
        R = 6371000.0
        lat1 = self.lats_rad[anchor_idx]
        lon1 = self.lons_rad[anchor_idx]
        dlat = self.lats_rad - lat1
        dlon = self.lons_rad - lon1
        a = np.sin(dlat / 2.0)**2 + np.cos(lat1) * np.cos(self.lats_rad) * np.sin(dlon / 2.0)**2
        c = 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        return R * c

    def _get_euclidean_distances(self, anchor_idx):
        diff = self.utm_coords - self.utm_coords[anchor_idx]
        return np.sqrt(np.sum(diff ** 2, axis=1))

    def _get_distances(self, anchor_idx):
        if self.coord_type == 'latlon':
            return self._get_haversine_distances(anchor_idx)
        else:
            return self._get_euclidean_distances(anchor_idx)

    def __iter__(self):
        indices = np.random.permutation(self.num_samples)
        used_mask = np.zeros(self.num_samples, dtype=bool)

        for anchor_idx in indices:
            if used_mask[anchor_idx]:
                continue

            batch = [anchor_idx]
            used_mask[anchor_idx] = True

            dists = self._get_distances(anchor_idx)
            valid_mask = (dists > self.safe_radius) & (dists <= self.hard_radius) & (~used_mask)
            hard_negatives = np.where(valid_mask)[0]

            np.random.shuffle(hard_negatives)
            for neg_idx in hard_negatives:
                if len(batch) == self.batch_size:
                    break
                batch.append(neg_idx)
                used_mask[neg_idx] = True

            # Pad batch with unused samples if needed
            if len(batch) < self.batch_size:
                unused_idx = np.where(~used_mask)[0]
                need = self.batch_size - len(batch)
                if len(unused_idx) == 0:
                    if not self.drop_last and len(batch) > 0:
                        yield batch
                    break
                chosen = np.random.choice(
                    unused_idx, min(need, len(unused_idx)), replace=False)
                batch.extend(chosen.tolist())
                used_mask[chosen] = True

            yield batch

    def __len__(self):
        if self.drop_last:
            return self.num_samples // self.batch_size
        return (self.num_samples + self.batch_size - 1) // self.batch_size


def find_checkpoint(checkpoint_dir, version, expand, img_type):
    """Find the matching checkpoint file in a directory."""
    if expand:
        pattern = re.compile(rf"long_model_{version}_.*{img_type}.*\.pth")
    else:
        pattern = re.compile(rf"model_{version}_.*{img_type}.*\.pth")

    all_checkpoints = os.listdir(checkpoint_dir)
    matching = [ckpt for ckpt in all_checkpoints if pattern.match(ckpt)]
    if len(matching) == 0:
        print(f"No checkpoint found for version={version}, expand={expand}, img_type={img_type}")
        return 'model.pt'
    matching.sort()
    return matching[0]