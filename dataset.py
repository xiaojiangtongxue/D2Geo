"""
Based on code from https://github.com/yejy53/CVG-Text — thanks to the original authors.

OSMTextImageDataset for CVG-Text and CVACT-Text cross-view geo-localization.
Supports structured text parsing (<LEFT>, <FRONT>, <RIGHT> directions) and GPS extraction.
"""

import os
import json
import torch
import re
import random
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF



def parse_struct_text(text):
    """
    Parse structured text with <LEFT>, <FRONT>, <RIGHT> tags.
    Returns three directional text strings.
    """
    left_match = re.search(r'<LEFT>(.*?)(?=<FRONT>|<RIGHT>|$)', text)
    front_match = re.search(r'<FRONT>(.*?)(?=<LEFT>|<RIGHT>|$)', text)
    right_match = re.search(r'<RIGHT>(.*?)(?=<LEFT>|<FRONT>|$)', text)

    t_left = left_match.group(1).strip() if left_match else ""
    t_front = front_match.group(1).strip() if front_match else ""
    t_right = right_match.group(1).strip() if right_match else ""

    return t_left, t_front, t_right


class OSMTextImageDataset(Dataset):
    """
    Cross-view dataset for satellite/street-view image ↔ text retrieval.

    Each sample provides:
      - image: satellite (or OSM) image
      - text: structured description with directional tags
      - gps: [lat, lon] extracted from filename for GeoSoftInfoNCE
    """

    def __init__(self, image_root_dirs, stv_root_dir, json_file_paths,
                 ori_json_file_paths, preprocessor=None, processor=None, args=None):
        self.image_root_dirs = image_root_dirs if isinstance(image_root_dirs, list) \
            else [image_root_dirs]
        self.json_file_paths = json_file_paths if isinstance(json_file_paths, list) \
            else [json_file_paths]

        self.split_struct_text = getattr(args, 'dsd', False)

        self.preprocessor = preprocessor
        self.processor = processor
        self.stv_root_dir = stv_root_dir
        self.dataset = getattr(args, 'dataset', 'CVG-Text')

        self.image = []
        self.text = []
        self.panoimage = []
        self.img2txt = {}
        self.txt2img = {}

        if self.split_struct_text:
            self.ori_text = []
            self.ori_json_file_paths = ori_json_file_paths if isinstance(ori_json_file_paths, list) \
                else [ori_json_file_paths]
            for json_fp, ori_json_fp, img_root in zip(
                    self.json_file_paths, self.ori_json_file_paths, self.image_root_dirs):
                with open(json_fp, 'r', encoding='utf-8') as f:
                    json_data = json.load(f)
                with open(ori_json_fp, 'r', encoding='utf-8') as f:
                    ori_json_data = json.load(f)

                for image_name, caption in json_data.items():
                    if self.dataset == 'CVACT-Text':
                        image_name_corr = image_name.split('_', 1)[1]
                        image_path = os.path.join(img_root, image_name_corr)
                        if os.path.exists(image_path):
                            self.image.append(os.path.join(img_root, image_name))
                            self.text.append(caption)
                            self.ori_text.append(ori_json_data[image_name])
                    else:
                        image_path = os.path.join(img_root, image_name)
                        if os.path.exists(image_path):
                            self.image.append(image_path)
                            self.text.append(caption)
                            self.ori_text.append(ori_json_data[image_name])

                    self.img2txt[len(self.image) - 1] = [len(self.text) - 1]
                    self.txt2img[len(self.text) - 1] = len(self.image) - 1
        else:
            for json_fp, img_root in zip(self.json_file_paths, self.image_root_dirs):
                with open(json_fp, 'r', encoding='utf-8') as f:
                    json_data = json.load(f)

                for image_name, caption in json_data.items():
                    if self.dataset == 'CVACT-Text':
                        image_name_corr = image_name.split('_', 1)[1]
                        image_path = os.path.join(img_root, image_name_corr)
                        if os.path.exists(image_path):
                            self.image.append(os.path.join(img_root, image_name))
                            self.text.append(caption)
                    else:
                        image_path = os.path.join(img_root, image_name)
                        if os.path.exists(image_path):
                            self.image.append(image_path)
                            self.text.append(caption)

                    self.img2txt[len(self.image) - 1] = [len(self.text) - 1]
                    self.txt2img[len(self.text) - 1] = len(self.image) - 1

    def __len__(self):
        return len(self.text)

    def __getitem__(self, idx):
        # Load image (handle CVACT-Text path format)
        if self.dataset == 'CVACT-Text':
            img_path = os.path.join(
                self.image[idx].split("\\")[0],
                self.image[idx].split("\\")[1].split('_', 1)[1]
            )
            image_ = Image.open(img_path).convert("RGB")
        else:
            image_ = Image.open(self.image[idx]).convert("RGB")

        text = self.text[idx]
        if self.split_struct_text:
            ori_text = self.ori_text[idx]

        # Parse structured text into directional components
        if self.split_struct_text:
            t_left, t_front, t_right = parse_struct_text(text)

        # Preprocess
        if self.preprocessor:
            if self.split_struct_text:
                image, ori_text_id = self.preprocessor(ori_text, image_)

                t_left_id = self.preprocessor(t_left)
                t_front_id = self.preprocessor(t_front)
                t_right_id = self.preprocessor(t_right)
            else:
                image, text_id = self.preprocessor(text, image_)

        if self.processor:
            output = self.processor(
                image_, text, return_tensors="pt",
                max_length=40, padding='max_length', truncation=True
            )
            for key, value in output.items():
                value = value.squeeze(0)
            return output

        # Extract GPS coordinates from filename
        gps = self._extract_gps(self.image[idx])

        if self.split_struct_text:
            return {
                'image': image,
                'text': [ori_text_id, t_left_id, t_front_id, t_right_id],
                'global_text': ori_text,
                'original_text': text,
                'image_path': self.image[idx],
                'gps': gps,
                'idx': idx
            }
        else:
            return {
                'image': image,
                'text': text_id,
                'original_text': text,
                'image_path': self.image[idx],
                'gps': gps,
                'idx': idx
            }

    def _extract_gps(self, image_path):
        """Extract [lat, lon] from GPS-embedded filename."""
        filename = os.path.basename(image_path)
        latlon_str = filename.split('_')[0] if '_' in filename else filename[:-4]
        try:
            lat_str, lon_str = latlon_str.split(',')
            return torch.tensor([float(lat_str), float(lon_str)], dtype=torch.float32)
        except (ValueError, IndexError):
            return torch.tensor([0.0, 0.0], dtype=torch.float32)