"""
Reference:
@inproceedings{hayun2026trainingfreedetectiongeneratedvideos,
  title={Training-free Detection of Generated Videos via Spatial-Temporal Likelihoods},
  author={{Ben Hayun}, Omer and Betser, Roy and Levi, Meir Yossef and Kassel, Levi and Gilboa, Guy},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2026}
}

Uses the official code from github repo: https://github.com/OmerBenHayun/STALL
(commit bfcc603, copied unchanged into stall_util/, licence CC BY-NC 4.0, see stall_util/LICENSE.txt)

Notes:
Training-free: calibrate_stall.py fits the whitening and calibration scores on DecepTIV Real train clips
with the official build_params, instead of the VATEX calibration set used in the paper.
Clips are the benchmark's 8 consecutive frames instead of 16 frames at 8 fps.
STALL scores higher = more likely real, so prob (fake) = 1 - final_score.
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn

CLASSIFICATION_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(CLASSIFICATION_DIR, "stall_util"))
from stall import STALL, load_dinov3_model, create_dinov3_transform
from create_params import build_params


class STALL_Detector(nn.Module):
    def __init__(self,config):
        super(STALL_Detector, self).__init__()

        self.config = config
        device = "cuda" if torch.cuda.is_available() else "cpu"
        # Official DINOv3 ViT-L/16 loader, frozen. Relative paths are relative to classification/
        self.backbone, _ = load_dinov3_model(device, repo_dir=os.path.join(CLASSIFICATION_DIR, config["backbone"]["dino_repo"]),
                                             weights=os.path.join(CLASSIFICATION_DIR, config["backbone"]["dino_weights"]))
        for param in self.backbone.parameters():
            param.requires_grad = False
        # Official scorer, set by load_checkpoint or calibration
        self.stall = None

    def train(self, mode=True):
        # Nothing is trained, the backbone always stays in eval mode
        super(STALL_Detector, self).train(mode)
        self.backbone.eval()
        return self

    def set_params(self, data_dict):
        # data_dict: mu_spat, W_spat, calib_ll_spat, mu_temp, W_temp, calib_ll_temp (official .npz format)
        self.stall = STALL(device=None, data_dict=data_dict, spat_agg=self.config["model"]["spat_agg"],
                           temp_agg=self.config["model"]["temp_agg"], load_dino=False)

    @torch.no_grad()
    def embed(self, x):
        #x -> (B, T, C, H, W), frames already transformed with create_dinov3_transform
        b, t = x.shape[:2]
        embs = self.backbone(x.reshape(b * t, *x.shape[2:]))
        # (B*T, D) -> (B, T, D)
        return embs.reshape(b, t, -1).cpu().numpy()

    def fit(self, embs):
        # Official calibration on real embeddings (N, T, D)
        params = build_params(embs)
        self.set_params(params)
        return params

    def forward(self,x):

        embs = self.embed(x)
        result = self.stall._scores_from_embs(embs)
        final_score = torch.from_numpy(np.asarray(result["final_score"], dtype=np.float32)).to(x.device)
        # Probability of fake for the benchmark
        prob = 1 - final_score

        # Build prediction dictionary
        pred_dict = {
            'cls': torch.stack([final_score, prob], dim=1),
            'prob': prob,
            'feat': torch.from_numpy(embs).to(x.device)
        }

        return pred_dict
