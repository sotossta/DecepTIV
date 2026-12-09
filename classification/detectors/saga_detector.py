"""
Reference:
@inproceedings{kundu2026saga,
  title={SAGA: Source Attribution of Generative AI Videos},
  author={Kundu, Rohit and Mohanty, Vishal and Xiong, Hao and Jia, Shan and Balachandran, Athula and Roy-Chowdhury, Amit K},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2026}
}

Notes:
Re-implementation of the Stage-1 real/fake (BIN-L) model, no official code is available.
Frozen SigLIP-So400m/14 (378px) frame tokens -> 1 spatial block per frame -> mean over tokens ->
sinusoidal temporal encoding -> 5 temporal blocks -> mean over frames -> linear classifier.
Choices not given in the paper: pre-norm blocks, dropout 0.1, mean pooling over frames.
These give the 95.64M trainable parameters reported in the supplementary.
Trained with the benchmark protocol (Adam, lr 1e-4, batch 16) instead of the paper's (AdamW, lr 1e-5, batch 64).
"""

import math
import torch
import torch.nn as nn
from torch.nn import functional as F
import importlib


class SAGA_Detector(nn.Module):
    def __init__(self,config):
        super(SAGA_Detector, self).__init__()

        self.backbone = self.build_backbone(config)
        self.loss_func = self.build_loss(config)
        self.num_classes = config["backbone"]["num_classes"]
        embed_dim = self.backbone.embed_dim
        self.vid_transformer = VideoTransformer(embed_dim=embed_dim, spatial_depth=config["model"]["spatial_depth"],
                                                temporal_depth=config["model"]["temporal_depth"],
                                                num_heads=config["model"]["num_heads"], mlp_ratio=config["model"]["mlp_ratio"],
                                                dropout=config["model"]["dropout"], num_frames=config["backbone"]["clip_size"])
        self.fc = nn.Linear(embed_dim,self.num_classes)

    def build_loss(self, config):
        """
        Dynamically import and return the loss function based on the config.
        """
        loss_func_name = config['loss_func']
        module_name = f"losses.{loss_func_name.lower()}_loss"
        class_name = loss_func_name.capitalize() + "_Loss"
        module = importlib.import_module(module_name)
        loss_class = getattr(module, class_name)
        return loss_class()

    def get_losses(self, label, pred):
        loss = self.loss_func(pred, label)
        return loss

    def build_backbone(self,config):
        # prepare the backbone
        backbone_name = config["backbone"]["name"]
        backbone_module = importlib.import_module(f".{backbone_name.lower()}", package="networks")
        backbone_class = getattr(backbone_module, f"{backbone_name}")
        backbone = backbone_class(config["backbone"])
        return backbone

    def forward(self,x):
        #x -> (B, T, C, H, W)
        sequence_output = self.backbone(x)
        video_level_features = self.vid_transformer(sequence_output, x.shape[0])
        cls = self.fc(video_level_features)
        # Probability score for binary classification
        prob = torch.softmax(cls, dim=1)[:, 1]

        # Build prediction dictionary
        pred_dict = {
            'cls': cls,
            'prob': prob,
            'feat': video_level_features
        }

        return pred_dict

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features, act_layer=nn.GELU, drop=0.):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class Attention(nn.Module):
    def __init__(self, dim, num_heads, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        self.attn_drop = attn_drop
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        # (B, N, 3*dim) -> (3, B, NH, N, HD)    NH = number of heads, HD = head dimension
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # Fused scaled dot-product attention, the spatial block attends over 729 tokens per frame
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.)
        # (B, NH, N, HD) -> (B, N, dim)
        out = out.transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out

class Block(nn.Module):
    """ Pre-norm transformer encoder block """
    def __init__(self, dim, num_heads, mlp_ratio=4, drop=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm_attn = norm_layer(dim)
        self.attn = Attention(dim=dim, num_heads=num_heads, attn_drop=drop, proj_drop=drop)
        self.norm_mlp = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)

    def forward(self, x):
        x = x + self.attn(self.norm_attn(x))
        x = x + self.mlp(self.norm_mlp(x))
        return x

def sinusoidal_encoding(num_frames, dim):
    # P(m, 2r) = sin(m / 10000^(2r/d)), P(m, 2r+1) = cos(m / 10000^(2r/d))
    position = torch.arange(num_frames).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
    encoding = torch.zeros(num_frames, dim)
    encoding[:, 0::2] = torch.sin(position * div_term)
    encoding[:, 1::2] = torch.cos(position * div_term)
    return encoding

class VideoTransformer(nn.Module):
    """
    Spatial encoder within each frame, then temporal encoder across frames
    """
    def __init__(self, embed_dim, spatial_depth=1, temporal_depth=5, num_heads=12, mlp_ratio=4, dropout=0.1, num_frames=8):
        super().__init__()
        self.spatial_blocks = nn.ModuleList([
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, drop=dropout)
            for i in range(spatial_depth)])
        # Fixed (non-learnable) temporal encoding, not stored in checkpoints
        self.register_buffer("time_embed", sinusoidal_encoding(num_frames, embed_dim), persistent=False)
        self.time_drop = nn.Dropout(p=dropout)
        self.temporal_blocks = nn.ModuleList([
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, drop=dropout)
            for i in range(temporal_depth)])

    def forward(self, x, B):
        # x shape: (B*T, N, dim)  where N=num_patches per frame
        for blk in self.spatial_blocks:
            x = blk(x)
        # (B*T, N, dim) -> (B, T, dim)
        x = x.mean(dim=1).reshape(B, -1, x.shape[-1])
        x = x + self.time_embed[:x.shape[1]]
        x = self.time_drop(x)
        for blk in self.temporal_blocks:
            x = blk(x)
        # (B, T, dim) -> (B, dim)
        return x.mean(dim=1)
