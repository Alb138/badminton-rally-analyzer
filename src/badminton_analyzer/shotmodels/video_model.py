"""Shot type from the hitter clip: torchvision's R(2+1)D-18, pretrained on Kinetics-400, new classifier head."""
from torch import nn
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18


def build_video_model(n_classes: int = 8, pretrained: bool = True, dropout: float = 0.5) -> nn.Module:
    """(B, 3, 16, 112, 112) Kinetics-normalised clips -> (B, n_classes) logits."""
    model = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None)
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, n_classes))
    return model
