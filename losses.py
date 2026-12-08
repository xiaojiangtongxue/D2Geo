"""
Based on code from https://github.com/yejy53/CVG-Text — thanks to the original authors.

Loss functions for D2Geo training: InfoNCE and GeoSoftInfoNCE with directional spatial decoding.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import math


def gather_tensor(tensor):
    """Gather tensors across all GPUs in distributed training."""
    if not dist.is_available() or not dist.is_initialized():
        return tensor

    world_size = dist.get_world_size()
    gather_list = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(gather_list, tensor)
    for rank in range(world_size):
        gather_list[rank] = tensor
    return torch.cat(gather_list, dim=0)


# ============================================================================
# GeoSoftInfoNCE: Geography-aware soft-label InfoNCE loss
# Based on Tobler's first law of geography — nearby image-text pairs should
# not be treated as pure negatives. Soft labels eliminate false negatives.
# ============================================================================

def haversine_batch(coords):
    """
    Compute pairwise Haversine distance matrix for a batch.
    Args:
        coords: [B, 2] tensor with [lat, lon] in degrees
    Returns:
        [B, B] distance matrix in meters
    """
    R = 6371000.0  # Earth radius (m)

    lat = torch.deg2rad(coords[:, 0])
    lon = torch.deg2rad(coords[:, 1])

    dlat = lat.unsqueeze(1) - lat.unsqueeze(0)
    dlon = lon.unsqueeze(1) - lon.unsqueeze(0)

    a = torch.sin(dlat / 2) ** 2 + \
        torch.cos(lat.unsqueeze(1)) * torch.cos(lat.unsqueeze(0)) * \
        torch.sin(dlon / 2) ** 2
    c = 2 * torch.arcsin(torch.sqrt(torch.clamp(a, 0, 1)))

    return R * c


def compute_geo_soft_labels(gps_coords, sigma=300.0, alpha=0.2, min_dist=50.0):
    """
    Compute geography-aware soft label matrix from GPS coordinates.

    Args:
        gps_coords: [B, 2] tensor with [lat, lon] in degrees
        sigma: distance decay temperature (meters). At 300m, weight ≈ exp(-1) ≈ 0.37
        alpha: soft label mixing ratio. 0.0 = pure hard labels, 1.0 = pure soft labels
        min_dist: minimum distance threshold (meters). Pairs closer than this are
                  treated as same location (no penalty).

    Returns:
        soft_labels: [B, B] row-normalized soft label matrix
    """
    B = gps_coords.shape[0]
    device = gps_coords.device

    # Compute geographic distance matrix
    dist_matrix = haversine_batch(gps_coords)

    # Geographic weight: closer → higher weight
    geo_weights = torch.exp(-dist_matrix / sigma)
    geo_weights.fill_diagonal_(1.0)

    # Treat nearby pairs as same location
    close_mask = dist_matrix < min_dist
    geo_weights = torch.where(close_mask, torch.ones_like(geo_weights), geo_weights)

    # Row-normalize
    geo_soft = geo_weights / geo_weights.sum(dim=-1, keepdim=True)

    # Mix with hard one-hot labels
    hard_labels = torch.eye(B, device=device)
    final_labels = (1 - alpha) * hard_labels + alpha * geo_soft
    final_labels = final_labels / final_labels.sum(dim=-1, keepdim=True)

    return final_labels


def geo_soft_info_nce_loss(features_i, features_t, logit_scale,
                           gps_coords=None, sigma=300.0, alpha=0.2):
    """
    Geography-aware soft InfoNCE loss using soft cross-entropy.

    When gps_coords is None or alpha == 0, reduces to standard InfoNCE.

    Args:
        features_i: [B, D] image features
        features_t: [B, D] text features
        logit_scale: scalar temperature parameter (exp(logit_scale))
        gps_coords: [B, 2] GPS coordinates (optional)
        sigma: distance decay temperature (m)
        alpha: soft label mixing ratio

    Returns:
        loss: scalar
    """
    features_i = F.normalize(features_i, dim=-1)
    features_t = F.normalize(features_t, dim=-1)

    if dist.is_available() and dist.is_initialized():
        all_feat_i = gather_tensor(features_i)
        all_feat_t = gather_tensor(features_t)
        all_gps = gather_tensor(gps_coords) if gps_coords is not None else None
    else:
        all_feat_i = features_i
        all_feat_t = features_t
        all_gps = gps_coords

    logits = logit_scale * (all_feat_i @ all_feat_t.t())

    if all_gps is not None and alpha > 0:
        # GeoSoft cross-entropy mode
        soft_labels = compute_geo_soft_labels(all_gps, sigma=sigma, alpha=alpha)
        log_p_i2t = F.log_softmax(logits, dim=-1)
        log_p_t2i = F.log_softmax(logits.t(), dim=-1)
        loss_i2t = -(soft_labels * log_p_i2t).sum(dim=-1).mean()
        loss_t2i = -(soft_labels * log_p_t2i).sum(dim=-1).mean()
        return (loss_i2t + loss_t2i) / 2.0
    else:
        # Standard InfoNCE
        labels = torch.arange(logits.shape[0]).long().to(logits.device)
        loss_i = F.cross_entropy(logits, labels)
        loss_t = F.cross_entropy(logits.t(), labels)
        return (loss_i + loss_t) / 2.0


# ============================================================================
# Feature extraction helpers
# ============================================================================

def get_image_dense(visual_encoder, images):
    """
    Extract both global (CLS) and dense (patch) features from visual encoder
    in a single forward pass.
    """
    x = visual_encoder.conv1(images)
    x = x.reshape(x.shape[0], x.shape[1], -1)
    x = x.permute(0, 2, 1)
    x = torch.cat([
        visual_encoder.class_embedding.to(x.dtype) +
        torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x
    ], dim=1)
    x = x + visual_encoder.positional_embedding.to(x.dtype)
    x = visual_encoder.ln_pre(x)
    x = x.permute(1, 0, 2)
    x = visual_encoder.transformer(x)
    x = x.permute(1, 0, 2)

    # Global CLS feature
    global_feat = visual_encoder.ln_post(x[:, 0, :])
    if visual_encoder.proj is not None:
        global_feat = global_feat @ visual_encoder.proj

    # Dense patch features
    patch_feats = visual_encoder.ln_post(x[:, 1:, :])
    if visual_encoder.proj is not None:
        patch_feats = patch_feats @ visual_encoder.proj

    return global_feat, patch_feats


# ============================================================================
# DSD training forward pass (GeoSoftInfoNCE version)
# ============================================================================

def dsd_geo_forward(model, bonus_module, batch, device, args):
    """
    D2Geo training forward pass with DSD and GeoSoftInfoNCE loss.

    Architecture:
      - Global CLS features → GeoSoftInfoNCE (geo-aware contrastive learning)
      - DSD directional features → auxiliary InfoNCE (independent gradients)
      - Total loss = loss_global + lambda_aux * loss_local

    The DSD module learns only through the auxiliary loss, preserving
    clean global CLS features. At inference, features are fused:
      final = base + alpha * bonus
    """
    images = batch['image'].to(device) if not isinstance(batch['image'], list) \
        else batch['image'][0].to(device)

    # Extract GPS coordinates for GeoSoftInfoNCE
    gps_coords = batch.get('gps', None)
    if gps_coords is not None:
        gps_coords = gps_coords.to(device)

    # GeoSoft hyperparameters
    geo_sigma = getattr(args, 'geo_soft_sigma', 600.0)
    geo_alpha_init = getattr(args, 'geo_soft_alpha', 0.3)
    geo_alpha_floor = getattr(args, 'geo_soft_alpha_floor', 0.05)

    # Cosine decay: geo_alpha_init → geo_alpha_floor over training
    current_epoch = getattr(args, 'current_epoch', 0)
    total_epochs = getattr(args, 'epochs', 60)
    geo_alpha = geo_alpha_floor + (geo_alpha_init - geo_alpha_floor) * \
        0.5 * (1 + math.cos(math.pi * current_epoch / total_epochs))

    # Parse text: global + directional (Left, Front, Right)
    # Handle collated structured text: may be (B, 4, seq_len) tensor
    text_data = batch['text']
    if isinstance(text_data, torch.Tensor):
        if text_data.dim() == 3 and text_data.shape[1] == 4:
            txt_g = text_data[:, 0, :].to(device)
            txt_l = text_data[:, 1, :].to(device)
            txt_f = text_data[:, 2, :].to(device)
            txt_r = text_data[:, 3, :].to(device)
        else:
            txt_g = text_data.to(device)
            txt_l, txt_f, txt_r = None, None, None
    elif isinstance(text_data, list) and len(text_data) >= 4:
        txt_g, txt_l, txt_f, txt_r = [t.to(device) for t in text_data]
    else:
        txt_g = text_data.to(device)
        txt_l, txt_f, txt_r = None, None, None

    txt_g = torch.squeeze(txt_g)
    if txt_l is not None:
        txt_l, txt_f, txt_r = torch.squeeze(txt_l), torch.squeeze(txt_f), torch.squeeze(txt_r)

    base_model = model.module if hasattr(model, 'module') else model
    logit_scale = base_model.logit_scale.exp().clamp(max=20)

    # === 1. Extract features ===
    global_img, patch_feats = get_image_dense(base_model.visual, images)
    global_txt = base_model.encode_text(txt_g)

    global_img = F.normalize(global_img, dim=-1)
    global_txt = F.normalize(global_txt, dim=-1)

    if dist.is_available() and dist.is_initialized():
        all_global_img = gather_tensor(global_img)
        all_global_txt = gather_tensor(global_txt)
        all_gps = gather_tensor(gps_coords) if gps_coords is not None else None
    else:
        all_global_img, all_global_txt = global_img, global_txt
        all_gps = gps_coords

    # === 2. Global loss (GeoSoftInfoNCE or standard InfoNCE) ===
    logits_global = logit_scale * (all_global_img @ all_global_txt.t())

    if all_gps is not None and geo_alpha > 0:
        soft_labels = compute_geo_soft_labels(all_gps, sigma=geo_sigma, alpha=geo_alpha)
        log_p_i2t = F.log_softmax(logits_global, dim=-1)
        log_p_t2i = F.log_softmax(logits_global.t(), dim=-1)
        loss_global = (-(soft_labels * log_p_i2t).sum(-1).mean()
                       + -(soft_labels * log_p_t2i).sum(-1).mean()) / 2.0
    else:
        labels = torch.arange(logits_global.shape[0]).long().to(device)
        loss_global = (F.cross_entropy(logits_global, labels)
                       + F.cross_entropy(logits_global.t(), labels)) / 2.0

    # === 3. Local loss (DSD with independent gradients) ===
    loss_local = torch.tensor(0.0, device=device)

    if bonus_module is not None and txt_l is not None:
        t_l = F.normalize(base_model.encode_text(txt_l), dim=-1)
        t_f = F.normalize(base_model.encode_text(txt_f), dim=-1)
        t_r = F.normalize(base_model.encode_text(txt_r), dim=-1)

        v_l, v_f, v_r = bonus_module(patch_feats)
        v_l = F.normalize(v_l, dim=-1)
        v_f = F.normalize(v_f, dim=-1)
        v_r = F.normalize(v_r, dim=-1)

        if dist.is_available() and dist.is_initialized():
            all_t_l, all_t_f, all_t_r = gather_tensor(t_l), gather_tensor(t_f), gather_tensor(t_r)
            all_v_l, all_v_f, all_v_r = gather_tensor(v_l), gather_tensor(v_f), gather_tensor(v_r)
        else:
            all_t_l, all_t_f, all_t_r = t_l, t_f, t_r
            all_v_l, all_v_f, all_v_r = v_l, v_f, v_r

        # Directional similarity fusion → independent InfoNCE
        logits_local = logit_scale * (
            all_v_l @ all_t_l.t() + all_v_f @ all_t_f.t() + all_v_r @ all_t_r.t()
        ) / 3.0

        if all_gps is not None and geo_alpha > 0:
            log_p_i2t = F.log_softmax(logits_local, dim=-1)
            log_p_t2i = F.log_softmax(logits_local.t(), dim=-1)
            loss_local = (-(soft_labels * log_p_i2t).sum(-1).mean()
                          + -(soft_labels * log_p_t2i).sum(-1).mean()) / 2.0
        else:
            labels = torch.arange(logits_local.shape[0]).long().to(device)
            loss_local = (F.cross_entropy(logits_local, labels)
                          + F.cross_entropy(logits_local.t(), labels)) / 2.0

    # === 4. Combine losses ===
    lambda_aux = 0.5
    total_loss = loss_global + lambda_aux * loss_local

    return total_loss


def clip_forward(model, batch, device, args=None):
    """
    Standard CLIP forward pass (baseline, no DSD).
    Used for pure InfoNCE training without directional decoding.
    """
    images = batch['image'].to(device)
    texts = batch['text'].to(device)

    base_model = model.module if hasattr(model, 'module') else model

    image_features = base_model.encode_image(images)
    if hasattr(args, 'model') and ('openclip' in args.model or 'eva' in args.model):
        text_features = base_model.encode_text(torch.squeeze(texts).to(device))
    else:
        text_features = base_model.encode_text(texts)
    logit_scale = base_model.logit_scale.exp()

    image_features = F.normalize(image_features, dim=-1)
    text_features = F.normalize(text_features, dim=-1)

    if dist.is_available() and dist.is_initialized():
        all_image_features = gather_tensor(image_features)
        all_text_features = gather_tensor(text_features)
    else:
        all_image_features = image_features
        all_text_features = text_features

    logits = logit_scale * (all_image_features @ all_text_features.t())
    labels = torch.arange(logits.shape[0]).long().to(logits.device)

    loss_i = F.cross_entropy(logits, labels)
    loss_t = F.cross_entropy(logits.t(), labels)
    return (loss_i + loss_t) / 2.0