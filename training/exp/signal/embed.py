"""Frozen pretrained embeddings of the 96x96 mouth crops -> data/interim/signal/emb_{resnet18,dinov2s}.npy"""
import sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F, torchvision

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parents[3]
which = sys.argv[1]
X = np.load(ROOT / "data/interim/signal/crops.npz")["rgb96"]
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
out = []
if which == "resnet18":
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT).eval(); size = 128
    def f(x):
        x = m.maxpool(m.relu(m.bn1(m.conv1(x)))); x = m.layer2(m.layer1(x)); l3 = m.layer3(x); l4 = m.layer4(l3)
        return torch.cat([l3.mean((2, 3)), l4.mean((2, 3))], 1)  # 256 + 512
else:
    from transformers import AutoModel
    m = AutoModel.from_pretrained("facebook/dinov2-small").eval(); size = 112
    def f(x):
        h = m(pixel_values=x).last_hidden_state
        return torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)  # 384 + 384
with torch.no_grad():
    for i in range(0, len(X), 64):
        x = torch.from_numpy(X[i:i + 64]).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False)
        out.append(f((x - mean) / std).numpy())
        if i % 1024 == 0: print(which, i, flush=True)
np.save(ROOT / f"data/interim/signal/emb_{which}.npy", np.concatenate(out).astype(np.float32))
