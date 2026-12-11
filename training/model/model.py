"""Mouth-ROI video -> per-frame phoneme logits (CTC). Small, trained from scratch, non-causal, no streaming.

(B, T, 88, 88) uint8-scaled floats -> Conv3d stem -> small 2D ResNet per frame -> 256-d frame vectors
-> transformer encoder (full attention over the clip) -> Linear(n_tok). ~6M parameters at the defaults.
"""
import torch
import torch.nn as nn


class Block(nn.Module):
    def __init__(self, cin, cout, stride, drop=0.0):
        super().__init__()
        self.drop = nn.Dropout2d(drop)  # channel dropout on the block output; has no parameters, so state_dicts are unchanged
        self.f = nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                               nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))
        self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return self.drop(torch.relu(self.f(x) + self.skip(x)))


class LipCTC(nn.Module):
    def __init__(self, n_tok=41, d=256, layers=6, heads=4, ff=1024, drop=0.1, width=32, cnn_drop=0.0, emb_drop=0.0):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv3d(1, w, (5, 7, 7), (1, 2, 2), (2, 3, 3), bias=False), nn.BatchNorm3d(w), nn.ReLU(inplace=True),
                                  nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)))  # 88 -> 44 -> 22
        self.res = nn.Sequential(Block(w, 2 * w, 2, cnn_drop), Block(2 * w, 4 * w, 2, cnn_drop), Block(4 * w, 8 * w, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.proj = nn.Linear(8 * w, d)
        self.pos = nn.Conv1d(d, d, 15, padding=7, groups=d)  # relative position information for the transformer
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, ff, drop, activation="gelu", batch_first=True, norm_first=True), layers)
        self.emb_drop = nn.Dropout(emb_drop)  # on the frame embeddings entering the encoder and the ones entering the classifier
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, n_tok)

    def forward(self, x, lengths):
        """x (B,T,H,W) in [-0.5, 0.5]; lengths (B,) valid frames. Returns logits (B,T,n_tok)."""
        b, t = x.shape[:2]
        f = self.stem(x.unsqueeze(1))                    # (B, C, T, h, w)
        f = f.transpose(1, 2).reshape(b * t, *f.shape[1:2], *f.shape[3:])
        f = self.proj(self.res(f)).view(b, t, -1)        # (B, T, d)
        f = f + self.pos(f.transpose(1, 2)).transpose(1, 2)
        pad = torch.arange(t, device=x.device)[None] >= lengths[:, None]
        return self.out(self.emb_drop(self.norm(self.enc(self.emb_drop(f), src_key_padding_mask=pad))))
