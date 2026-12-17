import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps


class GradCAM:
    """Grad-CAM (Selvaraju et al., 2017) on the last conv block of a torchvision ResNet."""

    def __init__(self, model, layer=None):
        self.model = model
        self.layer = layer if layer is not None else model.layer4[-1]
        self.acts = self.grads = None
        self.layer.register_forward_hook(self._fwd)

    def _fwd(self, module, inp, out):
        self.acts = out
        out.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x, class_idx=None):
        self.model.eval()
        self.model.zero_grad()
        with torch.enable_grad():
            logits = self.model(x)
            probs = logits.softmax(1)[0].detach().cpu().numpy()
            if class_idx is None:
                class_idx = int(logits.argmax(1).item())
            logits[0, class_idx].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx, probs


def overlay(gray_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """gray_rgb: HxWx3 float in [0,1]; returns blended heatmap image."""
    heat = colormaps["jet"](cam)[..., :3]
    return np.clip((1 - alpha) * gray_rgb + alpha * heat, 0, 1)
