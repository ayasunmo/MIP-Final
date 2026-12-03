import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cnn import PneumoniaCNN
from src.preprocessing import preprocess

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)


class GradCAM:
    """Gradient-weighted Class Activation Mapping for PneumoniaCNN."""

    def __init__(self, model: PneumoniaCNN, target_layer: torch.nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None

        self.fwd_hook = target_layer.register_forward_hook(self._save_activation)
        self.bwd_hook = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor: torch.Tensor, target_class: int = 1) -> np.ndarray:
        self.model.zero_grad()
        logits = self.model(input_tensor)
        score = logits[:, target_class].sum()
        score.backward()

        # Global-average-pool gradients across spatial dims (H, W) -> (1, C, 1, 1)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        # Upsample 7x7 activation map back to 28x28 input resolution
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

    def close(self):
        self.fwd_hook.remove()
        self.bwd_hook.remove()


def load_test_clahe():
    images = np.load(DATA_DIR / "test_images.npy")
    labels = np.load(DATA_DIR / "test_labels.npy").reshape(-1).astype(np.int64)
    if images.ndim == 4 and images.shape[-1] == 1:
        images = images.squeeze(-1)
    if images.dtype != np.uint8:
        scale = 255.0 if images.max() <= 1.0 else 1.0
        images = np.clip(images * scale, 0, 255).astype(np.uint8)
    processed = np.stack([preprocess(img, method="clahe") for img in images])
    return processed, labels


def main():
    ckpt_path = RESULTS_DIR / "cnn_clahe.pt"
    if not ckpt_path.exists():
        ckpt_path = RESULTS_DIR / "cnn_baseline.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError("No saved CNN checkpoint found in outputs/results/.")

    model = PneumoniaCNN().to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()

    # model.features[8] is the final Conv2d(64, 128, kernel_size=3, padding=1)
    gradcam = GradCAM(model, target_layer=model.features[8])

    test_images, test_labels = load_test_clahe()
    tensor_x = torch.from_numpy(test_images).unsqueeze(1).float() / 255.0

    with torch.no_grad():
        probs = torch.softmax(model(tensor_x.to(DEVICE)), dim=1)[:, 1].cpu().numpy()
    preds = (probs >= 0.5).astype(int)

    # Select 2 representative examples from each outcome quadrant
    categories = [
        ("True Positive (Pneumonia)", np.where((preds == 1) & (test_labels == 1))[0], True),
        ("True Negative (Normal)", np.where((preds == 0) & (test_labels == 0))[0], False),
        ("False Positive (Alarm)", np.where((preds == 1) & (test_labels == 0))[0], True),
        ("False Negative (Missed)", np.where((preds == 0) & (test_labels == 1))[0], False),
    ]

    fig, axes = plt.subplots(4, 4, figsize=(10.5, 10.5))
    for row_idx, (cat_name, indices, high_prob_first) in enumerate(categories):
        if len(indices) == 0:
            continue
        sorted_idx = indices[np.argsort(-probs[indices] if high_prob_first else probs[indices])][:2]

        for pair_i, sample_idx in enumerate(sorted_idx):
            img_np = test_images[sample_idx]
            inp = tensor_x[sample_idx : sample_idx + 1].to(DEVICE)
            heatmap = gradcam.generate(inp, target_class=1)

            col_orig = pair_i * 2
            col_cam = pair_i * 2 + 1

            axes[row_idx, col_orig].imshow(img_np, cmap="gray")
            axes[row_idx, col_orig].set_title(
                f"{cat_name.split(' (')[0]} #{sample_idx}\nP(Pneu)={probs[sample_idx]:.2f}",
                fontsize=8.5,
            )
            axes[row_idx, col_orig].axis("off")

            axes[row_idx, col_cam].imshow(img_np, cmap="gray")
            axes[row_idx, col_cam].imshow(heatmap, cmap="jet", alpha=0.45)
            axes[row_idx, col_cam].set_title("Grad-CAM Focus", fontsize=8.5)
            axes[row_idx, col_cam].axis("off")

    gradcam.close()
    fig.suptitle(
        f"PneumoniaCNN Grad-CAM Explainability ({ckpt_path.name} on Test Set)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    out_path = FIGURES_DIR / "cnn_gradcam.png"
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved Grad-CAM visualization to {out_path}")


if __name__ == "__main__":
    main()