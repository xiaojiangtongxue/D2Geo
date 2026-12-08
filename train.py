"""
Based on code from https://github.com/yejy53/CVG-Text — thanks to the original authors.

D2Geo: Direction-aware Geo-Soft Contrastive Learning for Cross-view Geo-localization.
Main training script with DSD (Directional Spatial Decoder) and GeoSoftInfoNCE loss.
"""

import os
import yaml
import argparse
import torch
import numpy as np
from torch import optim
from torch.utils.data import DataLoader, Subset
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

from utils import setup_logging, setup_seed, GeoHardNegativeSampler
from dataset import OSMTextImageDataset
from model_loader import load_model
from dsd import DirectionalSpatialDecoder
from losses import clip_forward, dsd_geo_forward
from evaluate import evaluate_clip

setup_seed(42)


def load_config(args):
    """Load config YAML and return a flat path dictionary."""
    configyaml = 'CVACT-Text_dataset.yaml' if args.dataset == 'CVACT-Text' else 'config.yaml'
    with open(configyaml, 'r') as f:
        config = yaml.safe_load(f)

    paths = {}
    for key, value in config['paths'].items():
        if isinstance(value, str) and '{version}' in value:
            value = value.format(version=args.version)
        paths[key] = value

    # Also store pretrained paths and other metadata for convenience
    paths['_pretrained'] = config.get('pretrained_paths', {})
    paths['_custom'] = config.get('custom_paths', [])
    paths['_hf_endpoint'] = config.get('hf_endpoint', 'https://huggingface.co')

    return paths


def parse_args():
    parser = argparse.ArgumentParser(description="D2Geo Training")
    parser.add_argument('--lr', type=float, default=1e-5, help='learning rate')
    parser.add_argument('--batch_size', type=int, default=10, help='batch size for training')
    parser.add_argument('--epochs', type=int, default=40, help='number of epochs')

    parser.add_argument('--version', default='NewYork-mixed', type=str,
                        help='City version: NewYork, Tokyo, Brisbane, NewYork-mixed, etc.')
    parser.add_argument('--model', default='CLIP-L/14@336', type=str,
                        help='CLIP model: openclip-l/14, CLIP-L/14@336, blip-b, etc.')
    parser.add_argument('--expand', default=True, action='store_true')
    parser.add_argument('--img_type', default='sat', type=str, choices=['sat', 'osm', 'stv'])
    parser.add_argument('--logging', default=True, action='store_true')
    parser.add_argument('--resume', default=False, action='store_true')

    # Directional Spatial Decoder (also enables structured text labels)
    parser.add_argument('--dsd', action='store_true',
                        help='Enable DSD (Directional Spatial Decoder)')

    # Hard negative sampling
    parser.add_argument('--hard_negative', action='store_true')
    # GeoSoftInfoNCE
    parser.add_argument('--geo_soft', default=True, action='store_true',
                        help='Enable GeoSoftInfoNCE geo-aware soft label loss')
    parser.add_argument('--geo_soft_sigma', type=float, default=600.0,
                        help='Distance decay temperature (m). Weight ≈ 0.37 at this distance')
    parser.add_argument('--geo_soft_alpha', type=float, default=0.3,
                        help='Soft label mixing ratio. 0.0 = hard labels, 1.0 = pure soft labels')
    parser.add_argument('--geo_soft_alpha_floor', type=float, default=0.05,
                        help='Floor for cosine decay of alpha')

    # Multi-city training
    parser.add_argument('--allcity', default=False, action='store_true', help='Enable multi-city training')
    parser.add_argument('--allcitymixed', default=False, action='store_true', help='Enable multi-city training with mixed versions (Pano+Single-view)')

    # Dataset selection
    parser.add_argument('--dataset', default='CVACT-Text', type=str,
                        choices=['CVG-Text', 'CVACT-Text'])
    parser.add_argument('--note', default='d2geo', type=str)

    args = parser.parse_args()

    # Enforce dependencies
    if args.dataset == 'CVACT-Text' and args.img_type == 'osm':
        parser.error("--img_type osm is not supported for CVACT-Text dataset. Use 'sat' instead.")

    if not args.hard_negative:
        args.geo_soft = False

    return args


def build_dataloaders(args, preprocessor, paths):
    """Build train/test dataloaders from config paths."""
    # Select image root
    root_map = {'sat': 'sat_root_dir', 'osm': 'osm_root_dir', 'stv': 'stv_root_dir'}
    root_dir = paths.get(root_map.get(args.img_type, 'sat_root_dir'), '')
    stv_root_dir = paths.get('stv_root_dir', '')

    trainset_path_raw = paths.get('trainset_path', '')
    testset_path_raw = paths.get('testset_path', '')

    if args.dataset == 'CVACT-Text':
        # ============================================================
        # CVACT-Text: single dataset, no city split, no {version}
        # ============================================================
        trainset_path = trainset_path_raw
        testset_path = testset_path_raw
        ori_trainset_path = trainset_path_raw
        ori_testset_path = testset_path_raw

        if args.dsd:
            trainset_path = trainset_path.replace('train', 'train_with_geoentity_struct')
            testset_path = testset_path.replace('test', 'test_with_geoentity_struct')

        # Test loader
        testset = OSMTextImageDataset(
            root_dir, stv_root_dir, testset_path, ori_testset_path,
            preprocessor=preprocessor, args=args
        )
        testloader = DataLoader(testset, batch_size=16, num_workers=4, shuffle=False)

        # Train set
        trainset = OSMTextImageDataset(
            root_dir, stv_root_dir, trainset_path, ori_trainset_path,
            preprocessor=preprocessor, args=args
        )

    else:
        # ============================================================
        # CVG-Text
        # ============================================================
        cities = ['NewYork', 'Tokyo', 'Brisbane'] if (args.allcity or args.allcitymixed) else [args.version]
        suffixes = ['', '-photos'] if (args.allcitymixed or args.version.endswith('-mixed')) else ['']

        # Root base: allcity modes always use sat_root_dir; otherwise use selected img_type root
        root_base = paths['sat_root_dir'] if (args.allcity or args.allcitymixed) else root_dir

        trainset_path, testset_path, root_dir = [], [], []

        for city in cities:
            for suffix in suffixes:
                trainset_path.append(
                    trainset_path_raw.replace('-mixed', suffix).replace('{version}', city))
                testset_path.append(
                    testset_path_raw.replace('-mixed', suffix).replace('{version}', city))
                root_dir.append(
                    root_base.replace('-mixed', suffix).replace('{version}', city))

        # Flatten back to scalar when there's only one element
        if len(trainset_path) == 1:
            trainset_path = trainset_path[0]
            testset_path = testset_path[0]
            root_dir = root_dir[0]

        # Replace paths for structured labels
        ori_trainset_path = trainset_path
        ori_testset_path = testset_path

        if args.dsd:
            if isinstance(trainset_path, list):
                trainset_path = [p.replace('train', 'train_with_geoentity_struct') for p in trainset_path]
                testset_path = [p.replace('test', 'test_with_geoentity_struct') for p in testset_path]
            else:
                trainset_path = trainset_path.replace('train', 'train_with_geoentity_struct')
                testset_path = testset_path.replace('test', 'test_with_geoentity_struct')

        # Build test set/loader
        if args.allcitymixed:
            all_city = ['NewYork', 'Tokyo', 'Brisbane']
            testset, testloader = [], []
            for i in range(len(all_city)):
                if args.dsd:
                    ts = OSMTextImageDataset(
                        [root_dir[i], root_dir[i + 3]], stv_root_dir,
                        [testset_path[i], testset_path[i + 3]],
                        [ori_testset_path[i], ori_testset_path[i + 3]],
                        preprocessor=preprocessor, args=args
                    )
                else:
                    ts = OSMTextImageDataset(
                        [root_dir[i], root_dir[i + 3]], stv_root_dir,
                        [testset_path[i], testset_path[i + 3]],
                        ori_testset_path, preprocessor=preprocessor, args=args
                    )
                testset.append(ts)
                testloader.append(DataLoader(ts, batch_size=16, num_workers=4, shuffle=False))
        elif args.allcity:
            testset, testloader = [], []
            for i, tsp in enumerate(testset_path):
                ts = OSMTextImageDataset(
                    root_dir[i], stv_root_dir, tsp,
                    ori_testset_path[i] if args.dsd else ori_testset_path,
                    preprocessor=preprocessor, args=args
                )
                testset.append(ts)
                testloader.append(DataLoader(ts, batch_size=16, num_workers=4, shuffle=False))
        else:
            testset = OSMTextImageDataset(
                root_dir, stv_root_dir, testset_path, ori_testset_path,
                preprocessor=preprocessor, args=args
            )
            testloader = DataLoader(testset, batch_size=16, num_workers=4, shuffle=False)

        # Build train set
        trainset = OSMTextImageDataset(
            root_dir, stv_root_dir, trainset_path, ori_trainset_path,
            preprocessor=preprocessor, args=args
        )

    # Build train loader (with or without hard negative sampling)
    # (shared between CVG-Text and CVACT-Text)
    if args.hard_negative:
        print("Extracting GPS coordinates for hard negative sampling...")
        gps_coords = []
        for img_path in trainset.image:
            filename = os.path.basename(img_path)
            latlon_str = filename.split('_')[0] if '_' in filename else filename[:-4]
            lat_str, lon_str = latlon_str.split(',')
            gps_coords.append([float(lat_str), float(lon_str)])

        gps_coords = np.array(gps_coords)
        geo_sampler = GeoHardNegativeSampler(
            gps_coords=gps_coords,
            batch_size=args.batch_size,
            safe_radius=5,
            hard_radius=1000,
            coord_type='utm' if args.dataset == 'CVACT-Text' else 'latlon')
        trainloader = DataLoader(trainset, batch_sampler=geo_sampler,
                                 num_workers=4, pin_memory=True)
    else:
        trainloader = DataLoader(trainset, batch_size=args.batch_size,
                                 num_workers=4, shuffle=True, pin_memory=True)

    return trainloader, testloader, trainset, testset


def main():
    args = parse_args()
    paths = load_config(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    model, preprocessor, evaluater, forward_fn = load_model(
        args.model, checkpoint_path='', expand_text=args.expand,
        is_stv=(args.img_type == 'stv'), args=args
    )

    # Build DSD module (auto-detect grid_size from visual encoder)
    spatial_module = None
    if args.dsd:
        visual_config = getattr(model.visual, 'image_size', None)
        if visual_config is None:
            # Fallback: infer from positional embedding (CLS + N patches)
            pos_emb_len = model.visual.positional_embedding.shape[0] - 1
            grid_size = int(pos_emb_len ** 0.5)
            img_size = None
            patch_size = None
        else:
            if isinstance(visual_config, (list, tuple)):
                img_size = visual_config[0]
            else:
                img_size = visual_config
            patch_size = getattr(model.visual, 'patch_size', 14)
            grid_size = img_size // patch_size if isinstance(patch_size, int) else img_size // 14

        spatial_module = DirectionalSpatialDecoder(
            dim=model.visual.output_dim,
            num_heads=8, num_layers=2, grid_size=grid_size
        ).to(device)

        if img_size is not None:
            print(f"DSD module built with grid_size={grid_size} (img_size={img_size}, patch_size={patch_size})")
        else:
            print(f"DSD module built with grid_size={grid_size} (inferred from positional embedding)")

    # Set all parameters trainable
    for param in model.parameters():
        param.requires_grad = True
    model.to(device)

    # Optimizer (DSD gets higher LR)
    if args.dsd:
        optimizer = torch.optim.AdamW([
            {'params': filter(lambda p: p.requires_grad, model.parameters()), 'lr': args.lr},
            {'params': spatial_module.parameters(), 'lr': 1e-4}
        ], weight_decay=0.01)
    else:
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-3)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = GradScaler()

    # Resume from checkpoint
    start_epoch = 0
    if args.resume:
        checkpoint_path = input("Enter checkpoint path: ")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        if args.dsd and 'spatial_module_state_dict' in checkpoint:
            spatial_module.load_state_dict(checkpoint['spatial_module_state_dict'])

    # Build dataloaders
    trainloader, testloader, trainset, testset = build_dataloaders(args, preprocessor, paths)

    # Logging setup
    version = args.version
    safe_model_name = args.model.replace('/', '_')
    hyperparams = f"{args.note}_{args.model.replace('/','_')}_{version}_lr_{args.lr}_bs_{args.batch_size}_expand_{args.expand}_dsd_{args.dsd}_{args.img_type}_{args.dataset}_hard_negative_{args.hard_negative}_geo_soft_s{int(args.geo_soft_sigma)}_a{args.geo_soft_alpha}"

    checkpoint_dir = paths.get('checkpoint_dir', './checkpoints')
    log_dir = './logs'
    if args.logging:
        setup_logging(log_dir, safe_model_name, hyperparams)

    writer = SummaryWriter(log_dir='tflogs/' + hyperparams)

    print(args)
    print(f"Train images: {len(trainset)}, Test images: {len(testset)}")

    # ---- Zero-shot evaluation ----
    print("\n||----- ZERO-SHOT EVALUATION -----||")
    do_evaluate(model, spatial_module, testloader, evaluater, device, args)

    # ---- Training loop ----
    best_test_r_at_1 = 0
    best_epoch = 0

    for epoch in range(start_epoch, args.epochs):
        total_loss = 0
        step = 0
        args.current_epoch = epoch

        model.train()
        if args.dsd:
            spatial_module.train()

        writer.add_scalar('Training/LearningRate', scheduler.get_last_lr()[0], epoch + 1)

        for batch in tqdm(trainloader, desc=f"Epoch {epoch+1}/{args.epochs}"):
            optimizer.zero_grad()

            with autocast():
                if args.dsd:
                    loss = dsd_geo_forward(model, spatial_module, batch, device, args)
                else:
                    loss = clip_forward(model, batch, device, args)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            step += 1

            # break;

        scheduler.step()

        avg_loss = total_loss / step
        writer.add_scalar('Training/Loss', avg_loss, epoch + 1)
        print(f"Epoch {epoch+1}/{args.epochs}: Loss = {avg_loss:.4f}")

        # Evaluate every epoch
        print("||----- EVALUATION -----||")
        r_at_1, r_at_5, r_at_10, l_at_50 = do_evaluate(
            model, spatial_module, testloader, evaluater, device, args
        )

        writer.add_scalar('Testing/R@1', r_at_1, epoch + 1)
        writer.add_scalar('Testing/R@5', r_at_5, epoch + 1)
        writer.add_scalar('Testing/R@10', r_at_10, epoch + 1)
        writer.add_scalar('Testing/L@50', l_at_50, epoch + 1)

        # Save best checkpoint
        if r_at_1 > best_test_r_at_1:
            best_test_r_at_1 = r_at_1
            best_epoch = epoch

            if args.logging:
                os.makedirs(os.path.join(checkpoint_dir, safe_model_name), exist_ok=True)
                ckpt_path = os.path.join(checkpoint_dir, safe_model_name,
                                         f'{hyperparams}_best.pt')
                checkpoint = {
                    'epoch': best_epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_test_r_at_1': best_test_r_at_1,
                }
                if args.dsd:
                    checkpoint['spatial_module_state_dict'] = spatial_module.state_dict()
                torch.save(checkpoint, ckpt_path)
                print(f"New best model saved: R@1 = {best_test_r_at_1:.2f}%")

    # Rename final checkpoint
    if args.logging:
        final_ckpt = os.path.join(
            checkpoint_dir, safe_model_name,
            f'long_model_{version}_{hyperparams}_epoch{best_epoch}_{best_test_r_at_1:.2f}.pth'
        )
        os.rename(ckpt_path, final_ckpt)

    writer.close()


def do_evaluate(model, spatial_module, testloader, evaluater, device, args):
    """Helper to run evaluation, handling allcity and mixed modes."""
    if args.allcitymixed or args.allcity:
        all_city = ['NewYork', 'Tokyo', 'Brisbane']
        r1_list, r5_list, r10_list, l50_list = [], [], [], []
        if not isinstance(testloader, list):
            return evaluater(model=model, bonus_module=spatial_module,
                             dataloader=testloader, device=device, args=args)
        for i in range(len(testloader)):
            city_name = all_city[i % len(all_city)]
            print(f"\n{city_name}:")
            if args.dsd:
                r1, r5, r10, l50 = evaluater(
                    model=model, bonus_module=spatial_module,
                    dataloader=testloader[i] if isinstance(testloader, list) else testloader,
                    device=device, args=args
                )
            else:
                r1, r5, r10, l50 = evaluater(
                    model=model,
                    dataloader=testloader[i] if isinstance(testloader, list) else testloader,
                    device=device, args=args
                )
            r1_list.append(r1)
            r5_list.append(r5)
            r10_list.append(r10)
            l50_list.append(l50)
        return np.mean(r1_list), np.mean(r5_list), np.mean(r10_list), np.mean(l50_list)
    else:
        if args.dsd:
            return evaluater(model=model, bonus_module=spatial_module,
                             dataloader=testloader, device=device, args=args)
        else:
            return evaluater(model=model, dataloader=testloader,
                             device=device, args=args)


if __name__ == "__main__":
    main()