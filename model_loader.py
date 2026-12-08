"""
Based on code from https://github.com/yejy53/CVG-Text — thanks to the original authors.

Model loader for CLIP and OpenCLIP models.
Provides unified interface for loading pretrained vision-language models
with support for text position embedding expansion and DSD evaluation.
"""

import torch
import torch.nn as nn
import clip
import open_clip
import yaml
import os
import copy
from dataclasses import dataclass

from utils import resize_image, resize_img_pos_emb, interpolate_pos_embedding, \
    resize_text_pos_emb_openclip
from evaluate import evaluate_clip, evaluate_clip_dsd

MAX_TEXT_LEN = 300


class CLIPPreprocessor:
    """Unified preprocessor for CLIP / OpenCLIP models."""

    def __init__(self, preprocess, expand_text, tokenizer=None):
        self.preprocess = preprocess
        self.expand_text = expand_text
        self.tokenizer = tokenizer

    def __call__(self, text, image=None):
        if image is not None:
            if isinstance(image, list):
                image = torch.stack([self.preprocess(i) for i in image])
            else:
                image = self.preprocess(image)

        if self.expand_text:
            if self.tokenizer is None:
                text_id = clip.tokenize(text, context_length=MAX_TEXT_LEN, truncate=True).squeeze(0)
            else:
                text_id = self.tokenizer(text, context_length=MAX_TEXT_LEN)
        else:
            if self.tokenizer is None:
                text_id = clip.tokenize(text, truncate=True).squeeze(0)
            else:
                text_id = self.tokenizer(text, context_length=77)

        if image is not None:
            return image, text_id
        else:
            return text_id


def load_model(model_name, expand_text=False, checkpoint_path='', is_stv=False, args=None):
    """
    Load a pretrained vision-language model.

    Args:
        model_name: one of 'clip-b/16', 'clip-l/14@336', 'openclip-l/14', 'openclip-h/14',
                    'eva2-clip-b/16', 'eva2-clip-l/14@336', 'blip-b'
        expand_text: expand text position embedding to MAX_TEXT_LEN
        checkpoint_path: optional path to load trained weights
        is_stv: street-view mode (loads additional panorama preprocessing)
        args: argparse.Namespace with training configuration

    Returns:
        model, preprocessor, evaluater_fn, forward_fn
    """
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    # Extend sys.path for custom modules if needed
    if "custom_paths" in config:
        import sys
        sys.path.extend(config["custom_paths"])

    pretrained_paths = config.get("pretrained_paths", {})
    tokenizer = None

    # ---- OpenAI CLIP models ----
    if model_name.lower() in ['clip-b/16', 'clip-l/14@336']:
        if model_name.lower() == 'clip-b/16':
            model_path = 'ViT-B/16'
        else:
            model_path = 'ViT-L/14@336px'

        model, preprocess = clip.load(model_path, device='cpu')
        model = model.float()

        if expand_text:
            _expand_clip_text_pos_emb(model)

    # ---- OpenCLIP models ----
    elif model_name.lower() == 'openclip-l/14':
        model, _, preprocess = open_clip.create_model_and_transforms(
            'ViT-L-14', pretrained=pretrained_paths.get("openclip_l14", "laion/CLIP-ViT-L-14-laion2B-s32B-b82K"))
        tokenizer = open_clip.get_tokenizer('ViT-L-14')
        model = model.float()

    elif model_name.lower() == 'openclip-h/14':
        model, _, preprocess = open_clip.create_model_and_transforms(
            'ViT-H-14', pretrained=pretrained_paths.get("openclip_h14", "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"))
        tokenizer = open_clip.get_tokenizer('ViT-H-14')
        model = model.float()

    # ---- EVA-02 CLIP models ----
    elif model_name.lower() == 'eva2-clip-b/16':
        model, _, preprocess = open_clip.create_model_and_transforms(
            "EVA02-B-16", pretrained=pretrained_paths.get("eva2_clip_b16", ""))
        tokenizer = open_clip.get_tokenizer("EVA02-B-16")
        model = model.float()

    elif model_name.lower() == 'eva2-clip-l/14@336':
        model, _, preprocess = open_clip.create_model_and_transforms(
            "EVA02-L-14", pretrained=pretrained_paths.get("eva2_clip_l14_336", ""))
        tokenizer = open_clip.get_tokenizer("EVA02-L-14")
        model = model.float()

    # ---- BLIP model ----
    elif model_name.lower() == 'blip-b':
        from transformers import BlipForImageTextRetrieval, BlipProcessor
        model_path = pretrained_paths.get("blip_b", "Salesforce/blip-itm-base-coco")
        model = BlipForImageTextRetrieval.from_pretrained(model_path, local_files_only=True)

        processor = BlipProcessor.from_pretrained(model_path)
        preprocessor = _BlipPreprocessor(processor, max_text_len=MAX_TEXT_LEN)
        evaluater_fn = _evaluate_blip_wrapper
        forward_fn = _blip_forward_wrapper

        if os.path.exists(checkpoint_path):
            _load_checkpoint(model, checkpoint_path)

        return model, preprocessor, evaluater_fn, forward_fn

    else:
        raise ValueError(f"Unknown model name: {model_name}")

    # ---- Common setup for CLIP/OpenCLIP ----
    if model_name.lower() in ['openclip-l/14', 'openclip-h/14',
                                'eva2-clip-b/16', 'eva2-clip-l/14@336']:
        if expand_text:
            model = resize_text_pos_emb_openclip(model)

    # Street-view image preprocessing
    if is_stv:
        img_size = resize_image(preprocess, model)
        print(f'Image size: {img_size}')
        resize_img_pos_emb(model, img_size[0], img_size[1])

    preprocessor = CLIPPreprocessor(preprocess, expand_text, tokenizer=tokenizer)

    # Select evaluator and forward function based on DSD mode
    if getattr(args, 'dsd', False):
        evaluater_fn = evaluate_clip_dsd
    else:
        evaluater_fn = evaluate_clip

    # Forward function is imported from losses module (set by train.py)
    forward_fn = None

    print(f"Model loaded. Total parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # Load checkpoint if provided
    if os.path.exists(checkpoint_path):
        _load_checkpoint(model, checkpoint_path)

    return model, preprocessor, evaluater_fn, forward_fn


def _expand_clip_text_pos_emb(model):
    """Expand CLIP text positional embedding to MAX_TEXT_LEN."""
    model.positional_embedding = nn.Parameter(
        interpolate_pos_embedding(model.positional_embedding, MAX_TEXT_LEN))
    mask = torch.empty(MAX_TEXT_LEN, MAX_TEXT_LEN)
    mask.fill_(float("-inf"))
    mask.triu_(1)
    for block in model.transformer.resblocks:
        block.attn_mask = mask
    print(f"Text position embedding expanded to {MAX_TEXT_LEN}")


def _load_checkpoint(model, checkpoint_path):
    """Load model and optionally spatial module weights from checkpoint."""
    print(f"Loading checkpoint from {checkpoint_path}...")
    state_dict = torch.load(checkpoint_path, map_location='cpu')
    if 'model_state_dict' in state_dict:
        model.load_state_dict(state_dict['model_state_dict'], strict=False)
    else:
        model.load_state_dict(state_dict, strict=False)
    print("Checkpoint loaded.")


# === BLIP wrappers (for compatibility) ===

class _BlipPreprocessor:
    def __init__(self, processor, max_text_len=35):
        self.processor = processor
        self.max_text_len = max_text_len

    def __call__(self, text, image):
        output = self.processor(
            text=[text], images=image, padding='max_length',
            return_tensors="pt", truncation=True, max_length=self.max_text_len
        )
        return output['pixel_values'].squeeze(0), output['input_ids'].squeeze(0)


def _evaluate_blip_wrapper(*args, **kwargs):
    """Stub for BLIP evaluation (use evaluate_clip as fallback)."""
    return evaluate_clip(*args, **kwargs)


def _blip_forward_wrapper(*args, **kwargs):
    """Stub for BLIP forward (use clip_forward as fallback)."""
    from losses import clip_forward
    return clip_forward(*args, **kwargs)