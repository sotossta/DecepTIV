"""
Frozen SigLIP vision encoder loaded from timm
"""
import torch
from torch import nn
import timm

class Siglip(nn.Module):
    def __init__(self, siglip_config):
        super(Siglip, self).__init__()
        self.siglip_model = timm.create_model(siglip_config['pretrained'], pretrained=True, num_classes=0)
        self.siglip_model.eval()
        for param in self.siglip_model.parameters():
            param.requires_grad = False
        self.embed_dim = self.siglip_model.embed_dim
        self.chunk_size = siglip_config['chunk_size']
        self.amp = siglip_config['amp']

    def train(self, mode=True):
        # The encoder is frozen, so it stays in eval mode while the detector trains
        super(Siglip, self).train(mode)
        self.siglip_model.eval()
        return self

    @torch.no_grad()
    def features(self, input):

        b, t, _, h, w = input.shape
        images = input.reshape(b * t, 3, h, w)
        sequence_output = []
        # Encode the frames in chunks to bound memory, bf16 only for the frozen encoder
        with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=self.amp):
            for chunk in images.split(self.chunk_size):
                sequence_output.append(self.siglip_model.forward_features(chunk))
        # (b*t, num_patches, embed_dim)
        return torch.cat(sequence_output).float()

    def forward(self, input):

        return self.features(input)
