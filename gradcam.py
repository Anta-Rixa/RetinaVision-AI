import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self.h1 = target_layer.register_forward_hook(self._forward)
        self.h2 = target_layer.register_full_backward_hook(self._backward)

    def _forward(self, module, inputs, output):
        self.activations = output

    def _backward(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, x, class_idx):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        logits[:, class_idx].sum().backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        self.h1.remove(); self.h2.remove()
        return cam

def overlay_heatmap(image, cam, alpha=0.4):
    import matplotlib.cm as cm
    image = image.convert("RGB").resize((224, 224))
    heat = (cm.get_cmap("jet")(cam)[..., :3] * 255).astype(np.uint8)
    return Image.blend(image, Image.fromarray(heat).resize(image.size), alpha)
