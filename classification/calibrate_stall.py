"""
STALL is training-free: instead of train.py, its whitening and calibration scores are fitted on
the DecepTIV Real train clips (no fake videos are used). Saves the official .npz params to
ckpts/STALL/all/<category>/stall_params.npz, which test.py loads with --ckpt_dir all/<category>.
"""
import argparse
import os
import numpy as np
import torch
import yaml
from tqdm import tqdm
from utils import load_model_from_config, init_seed, get_dirs
from video_dataset import VideoDataset
from prepare_data import NUM_WORKERS
from detectors.stall_detector import create_dinov3_transform

def main(args):

    with open(args.detector_config, 'r') as f:
        config = yaml.safe_load(f)
    init_seed(config)
    model = load_model_from_config(config)
    base_dir = os.path.join(args.base_dir, "Dataset")
    split_file_real = get_dirs(dir=base_dir, dataset="Real", category=args.category, split_type="train")
    dataset_real = VideoDataset(root_dir=base_dir,
                                detector_name=config['model']['name'],
                                transform=create_dinov3_transform(config['resolution']),
                                split_file=split_file_real,
                                clip_size=config['backbone']['clip_size'],
                                clips_sampled=args.frames_sampled_real)
    loader = torch.utils.data.DataLoader(dataset_real, batch_size=config['calib_batchsize'],
                                         num_workers=NUM_WORKERS, pin_memory=True)
    print(f"Calibration: {len(dataset_real)} clips from {len(split_file_real)} real train videos")
    embs = []
    for data in tqdm(loader):
        embs.append(model.embed(data['img'].cuda()))
    # (N, T, D)
    embs = np.concatenate(embs)
    params = model.fit(embs)
    save_dir = os.path.join(args.base_dir, "classification/ckpts", config['model']['name'], "all", args.category)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, config['ckpt_test'])
    np.savez(save_path, **params)
    print(f"Saved calibration params to {save_path}")
    for k, v in params.items():
        print(f"  {k}: {v.shape} {v.dtype}")

if __name__ == '__main__':

    p = argparse.ArgumentParser(description="Calibration of STALL on DecepTIV real train videos.")
    p.add_argument("--base_dir", type=str, default="/sotossta/DecepTIV", help="The base directory")
    p.add_argument("--category", type=str, choices=["Firefighter", "Weather", "Soldier", "all"], default="all",
                   help="Category of dataset")
    p.add_argument("--frames_sampled_real", type=int, default=1, help="Clips sampled per real video")
    p.add_argument('--detector_config', type=str,
                    default='/sotossta/DecepTIV/classification/configs/stall.yaml',
                    help='path to detector YAML file')
    args = p.parse_args()
    print(args)
    main(args)
