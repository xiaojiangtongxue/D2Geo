"""
Based on code from https://github.com/yejy53/CVG-Text — thanks to the original authors.

Evaluation functions for cross-view geo-localization.
Computes R@1, R@5, R@10, and L@50 metrics over GPS-constrained candidate sets.
"""

import os
import torch
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np
import csv
import json
import re
import math
from losses import gather_tensor, get_image_dense


def haversine(lat1, lon1, lat2, lon2):
    """Haversine distance in km between two GPS coordinates."""
    R = 6371
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + \
        math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def extract_lat_lon(filename):
    """Extract (lat, lon) from GPS-embedded filename."""
    base_name = os.path.basename(filename)
    match = re.match(r"([-+]?[0-9]*\.?[0-9]+),([-+]?[0-9]*\.?[0-9]+)", base_name)
    if match is None:
        raise ValueError(f"Cannot parse GPS from: {base_name}")
    return float(match.group(1)), float(match.group(2))


def evaluate_clip(model, dataloader, device, args=None,
                  output_csv_path=None, output_metrics_path=None):
    """
    Standard CLIP evaluation: extract image/text features, compute
    similarity matrix, then compute R@K and L@50 metrics.
    """
    model.to(device)
    model.eval()

    image_features_list = []
    text_features_list = []
    image_filenames_list = []
    texts_list = []

    print("Extracting image and text features...")
    for batch in tqdm(dataloader, desc="Processing"):
        images = batch['image'].to(device)
        texts = batch['text'].to(device) if not isinstance(batch['text'], list) \
            else batch['text'][0].to(device)

        if hasattr(args, 'model') and ('openclip' in args.model or 'eva' in args.model):
            texts = torch.squeeze(batch['text']).to(device)

        with torch.no_grad():
            image_features = model.encode_image(images)
            text_features = model.encode_text(texts)

        image_features_list.append(image_features.cpu())
        text_features_list.append(text_features.cpu())
        image_filenames_list.extend(batch['image_path'])
        texts_list.extend(batch['original_text'])

    image_features = torch.cat(image_features_list, dim=0)
    text_features = torch.cat(text_features_list, dim=0)

    image_features = F.normalize(image_features, dim=-1)
    text_features = F.normalize(text_features, dim=-1)
    similarities = image_features @ text_features.t()

    if args.dataset == 'CVG-Text':
        return cal_score(similarities, image_filenames_list, image_filenames_list,
                         texts_list, output_csv_path, output_metrics_path)
    elif args.dataset == 'CVACT-Text':
        return cal_score_utm(similarities, image_filenames_list, image_filenames_list,
                             texts_list, output_csv_path, output_metrics_path)


def evaluate_clip_dsd(model, bonus_module, dataloader, device, args=None,
                            output_csv_path=None, output_metrics_path=None, alpha=0.5):
    """
    DSD-augmented evaluation: global features + DSD directional bonus.
    Similarity = base_scores + alpha * bonus_scores
    """
    model.to(device)
    model.eval()
    if bonus_module is not None:
        bonus_module.to(device)
        bonus_module.eval()

    base_model = model.module if hasattr(model, 'module') else model

    all_global_img_feats = []
    all_global_txt_feats = []
    all_v_l, all_v_f, all_v_r = [], [], []
    all_t_feat_l, all_t_feat_f, all_t_feat_r = [], [], []
    image_filenames_list = []
    texts_list = []

    print("Extracting global & directional features...")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Processing"):
            images = batch['image'].to(device) if not isinstance(batch['image'], list) \
                else batch['image'][0].to(device)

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
                txt_l = torch.squeeze(txt_l)
                txt_f = torch.squeeze(txt_f)
                txt_r = torch.squeeze(txt_r)

            # Global features
            global_img_f = base_model.encode_image(images)
            global_txt_f = base_model.encode_text(txt_g)
            all_global_img_feats.append(global_img_f.cpu())
            all_global_txt_feats.append(global_txt_f.cpu())

            # DSD directional features
            if bonus_module is not None and txt_l is not None:
                _, patch_f = get_image_dense(base_model.visual, images)
                v_l, v_f, v_r = bonus_module(patch_f)
                t_l = base_model.encode_text(txt_l)
                t_f = base_model.encode_text(txt_f)
                t_r = base_model.encode_text(txt_r)

                all_v_l.append(F.normalize(v_l, dim=-1).cpu())
                all_v_f.append(F.normalize(v_f, dim=-1).cpu())
                all_v_r.append(F.normalize(v_r, dim=-1).cpu())
                all_t_feat_l.append(F.normalize(t_l, dim=-1).cpu())
                all_t_feat_f.append(F.normalize(t_f, dim=-1).cpu())
                all_t_feat_r.append(F.normalize(t_r, dim=-1).cpu())

            batch_img_path = batch['image_path']
            batch_orig_text = batch['original_text']
            image_filenames_list.extend(batch_img_path)
            texts_list.extend(batch_orig_text)

    # Concatenate
    all_global_img_feats = torch.cat(all_global_img_feats, dim=0).to(device)
    all_global_txt_feats = torch.cat(all_global_txt_feats, dim=0).to(device)

    all_global_img_feats = F.normalize(all_global_img_feats, dim=-1)
    all_global_txt_feats = F.normalize(all_global_txt_feats, dim=-1)
    base_scores = all_global_img_feats @ all_global_txt_feats.t()

    if bonus_module is not None and len(all_v_l) > 0:
        all_v_l = torch.cat(all_v_l, dim=0).to(device)
        all_v_f = torch.cat(all_v_f, dim=0).to(device)
        all_v_r = torch.cat(all_v_r, dim=0).to(device)
        all_t_feat_l = torch.cat(all_t_feat_l, dim=0).to(device)
        all_t_feat_f = torch.cat(all_t_feat_f, dim=0).to(device)
        all_t_feat_r = torch.cat(all_t_feat_r, dim=0).to(device)

        bonus_l = all_v_l @ all_t_feat_l.t()
        bonus_f = all_v_f @ all_t_feat_f.t()
        bonus_r = all_v_r @ all_t_feat_r.t()
        bonus_scores = (bonus_l + bonus_f + bonus_r) / 3.0
        similarities = base_scores + alpha * bonus_scores
    else:
        similarities = base_scores

    similarities = similarities.cpu()

    if args.dataset == 'CVG-Text':
        return cal_score(similarities, image_filenames_list, image_filenames_list,
                         texts_list, output_csv_path, output_metrics_path)
    elif args.dataset == 'CVACT-Text':
        return cal_score_utm(similarities, image_filenames_list, image_filenames_list,
                             texts_list, output_csv_path, output_metrics_path)


def cal_score(similarities, image_filenames_list, text_filenames_list, texts_list,
              output_csv_path=None, output_metrics_path=None, m=100):
    """
    Compute R@1, R@5, R@10, and L@50 metrics with GPS-guided candidate filtering.
    Uses top-m geographically closest candidates for each query.
    """
    overall_metrics = {"R@1": 0, "R@5": 0, "R@10": 0,
                       "L@50": 0, "L@100": 0, "L@150": 0,
                       "Deviation": 0, "Count": 0}

    total_samples = len(text_filenames_list)
    top_k_records = []

    print("Computing R@1, R@5, R@10 metrics...")
    for i in range(total_samples):
        original_lat, original_lon = extract_lat_lon(text_filenames_list[i])

        # Find top-m geographically closest candidates
        distances = []
        for j, image_filename in enumerate(image_filenames_list):
            lat, lon = extract_lat_lon(image_filename)
            distance = haversine(original_lat, original_lon, lat, lon)
            distances.append((distance, j))

        distances.sort(key=lambda x: x[0])
        closest_indices = [idx for _, idx in distances[:m]]
        sim = similarities[closest_indices, i].cpu().numpy()
        sorted_indices = np.argsort(-sim)
        best_matches = [os.path.basename(image_filenames_list[closest_indices[idx]])
                        for idx in sorted_indices]
        original_image_name = os.path.basename(text_filenames_list[i])

        # Remove duplicates
        best_matches = list(dict.fromkeys(best_matches))
        label = best_matches[0] == original_image_name

        # Deviation
        if best_matches[0] == original_image_name:
            deviation = 0
        else:
            lat_match, lon_match = extract_lat_lon(
                image_filenames_list[closest_indices[sorted_indices[0]]])
            deviation = haversine(original_lat, original_lon, lat_match, lon_match)

        # Update metrics
        overall_metrics["Count"] += 1
        overall_metrics["Deviation"] += deviation
        overall_metrics["L@50"] += int(deviation <= 0.05)
        overall_metrics["L@100"] += int(deviation <= 0.1)
        overall_metrics["L@150"] += int(deviation <= 0.15)
        overall_metrics["R@1"] += int(best_matches[0] == original_image_name)
        overall_metrics["R@5"] += int(original_image_name in best_matches[:5])
        overall_metrics["R@10"] += int(original_image_name in best_matches[:10])

        top_k_records.append({
            'original_image': original_image_name,
            'text': texts_list[i],
            'top_5_matches': best_matches[:5],
            'label': label
        })

    # Average
    def calc_avg(metrics):
        count = metrics["Count"]
        if count == 0:
            return metrics
        return {
            "R@1": (metrics["R@1"] / count) * 100,
            "R@5": (metrics["R@5"] / count) * 100,
            "R@10": (metrics["R@10"] / count) * 100,
            "L@50": (metrics["L@50"] / count) * 100,
            "L@100": (metrics["L@100"] / count) * 100,
            "L@150": (metrics["L@150"] / count) * 100,
            "Deviation": metrics["Deviation"] / count,
            "Count": count
        }

    overall_metrics = calc_avg(overall_metrics)

    print(f"\nOverall Results:")
    print(f"R@1: {overall_metrics['R@1']:.2f}%")
    print(f"R@5: {overall_metrics['R@5']:.2f}%")
    print(f"R@10: {overall_metrics['R@10']:.2f}%")
    print(f"Avg Deviation: {overall_metrics['Deviation']:.2f} km")
    print(f"L@50: {overall_metrics['L@50']:.2f}%")
    print(f"L@100: {overall_metrics['L@100']:.2f}%")
    print(f"L@150: {overall_metrics['L@150']:.2f}%")

    return overall_metrics['R@1'], overall_metrics['R@5'], \
        overall_metrics['R@10'], overall_metrics['L@50']


def calculate_utm_distance(x1, y1, x2, y2):
    """Calculate Euclidean distance in UTM coordinates (meters)."""
    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)


def cal_score_utm(similarities, image_filenames_list, text_filenames_list, texts_list,
                  output_csv_path=None, output_metrics_path=None, m=100):
    """
    Compute R@K and L@K metrics for CVACT-Text dataset using UTM coordinates.

    Differences from cal_score (Haversine-based):
      - Uses Euclidean distance on UTM coordinates rather than Haversine
      - Pre-extracts all coordinates for vectorized distance computation
      - Reports deviation in meters instead of kilometers
    """
    # Pre-extract all UTM coordinates
    print("Extracting UTM coordinates...")
    text_coords = []
    image_coords = []

    for filename in text_filenames_list:
        lat, lon = extract_lat_lon(filename)
        text_coords.append((lon, lat))

    for filename in image_filenames_list:
        lat, lon = extract_lat_lon(filename)
        image_coords.append((lon, lat))

    text_coords = np.array(text_coords)
    image_coords = np.array(image_coords)

    # Pre-compute all pairwise UTM distances (vectorized)
    print(f"Computing distance matrix ({len(text_coords)} x {len(image_coords)})...")
    all_distances = np.sqrt(
        np.sum((text_coords[:, np.newaxis, :] - image_coords[np.newaxis, :, :]) ** 2, axis=-1)
    )

    # Pre-basename all image filenames
    image_basenames = [os.path.basename(f) for f in image_filenames_list]

    # Metrics initialization
    overall_metrics = {"R@1": 0, "R@5": 0, "R@10": 0,
                       "L@50": 0, "L@100": 0, "L@150": 0,
                       "Deviation": 0, "Count": 0}
    top_k_records = []

    total_samples = len(text_filenames_list)

    print(f"Processing {total_samples} samples...")
    for i in range(total_samples):
        # Get top-m geographically closest candidates
        closest_indices = np.argsort(all_distances[i])[:m]

        # Get similarities for these candidates and sort by similarity
        sim = similarities[closest_indices, i]
        if hasattr(sim, 'cpu'):
            sim = sim.cpu().numpy()

        sorted_local = np.argsort(-sim)
        best_indices = closest_indices[sorted_local]

        # Build best matches list (de-duplicated)
        best_matches = [image_basenames[idx] for idx in best_indices]
        best_matches = list(dict.fromkeys(best_matches))
        original_image_name = os.path.basename(text_filenames_list[i])

        label = best_matches[0] == original_image_name

        # Calculate deviation in meters
        if label:
            deviation = 0
        else:
            lat_match, lon_match = extract_lat_lon(image_filenames_list[best_indices[0]])
            deviation = calculate_utm_distance(
                text_coords[i][0], text_coords[i][1], lon_match, lat_match)

        # Update metrics
        overall_metrics["Count"] += 1
        overall_metrics["Deviation"] += deviation
        overall_metrics["L@50"] += int(deviation <= 50)
        overall_metrics["L@100"] += int(deviation <= 100)
        overall_metrics["L@150"] += int(deviation <= 150)
        overall_metrics["R@1"] += int(label)
        overall_metrics["R@5"] += int(original_image_name in best_matches[:5])
        overall_metrics["R@10"] += int(original_image_name in best_matches[:10])

        top_k_records.append({
            'original_image': original_image_name,
            'text': texts_list[i],
            'top_5_matches': best_matches[:5],
            'label': label
        })

    # Aggregate
    def calc_avg(metrics):
        count = metrics["Count"]
        if count == 0:
            return metrics
        return {
            "R@1": (metrics["R@1"] / count) * 100,
            "R@5": (metrics["R@5"] / count) * 100,
            "R@10": (metrics["R@10"] / count) * 100,
            "L@50": (metrics["L@50"] / count) * 100,
            "L@100": (metrics["L@100"] / count) * 100,
            "L@150": (metrics["L@150"] / count) * 100,
            "Deviation": metrics["Deviation"] / count,
            "Count": count
        }

    overall_metrics = calc_avg(overall_metrics)

    print(f"\nOverall Results (UTM)::")
    print(f"R@1: {overall_metrics['R@1']:.2f}%")
    print(f"R@5: {overall_metrics['R@5']:.2f}%")
    print(f"R@10: {overall_metrics['R@10']:.2f}%")
    print(f"Avg Deviation: {overall_metrics['Deviation']:.2f} m")
    print(f"L@50 (within 50m): {overall_metrics['L@50']:.2f}%")
    print(f"L@100 (within 100m): {overall_metrics['L@100']:.2f}%")
    print(f"L@150 (within 150m): {overall_metrics['L@150']:.2f}%")

    # Save outputs
    if output_metrics_path:
        with open(output_metrics_path, 'w') as metrics_file:
            metrics_file.write("Overall Results (UTM):\n")
            for key, value in overall_metrics.items():
                metrics_file.write(f"{key}: {value:.2f}\n" if isinstance(value, float)
                                   else f"{key}: {value}\n")
        print(f"Metrics saved to {output_metrics_path}")

    if output_csv_path:
        with open(output_csv_path, 'w', newline='') as csvfile:
            fieldnames = ['original_image', 'text', 'top_5_matches', 'label']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for record in top_k_records:
                writer.writerow({
                    'original_image': record['original_image'],
                    'text': record['text'],
                    'top_5_matches': json.dumps(record['top_5_matches']),
                    'label': record['label']
                })
        print(f"Top-5 matching information saved to {output_csv_path}")

    return overall_metrics['R@1'], overall_metrics['R@5'], \
        overall_metrics['R@10'], overall_metrics['L@50']
