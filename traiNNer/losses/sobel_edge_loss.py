import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

from traiNNer.utils.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register()
class SobelEdgeLoss(nn.Module):
    def __init__(self, loss_weight: float = 1.0) -> None:
        super().__init__()
        self.loss_weight = loss_weight

        sobel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        # Both kernels in one (2, 1, 3, 3) weight: one conv yields [gx, gy].
        self.sobel_xy = nn.Buffer(torch.cat([sobel_x, sobel_y]) / 4.0)

    def forward(self, pred: Tensor, gt: Tensor) -> Tensor:
        # Luma, the zero-padded conv and the subtraction are all linear, so the
        # gradient of the residual equals the difference of the gradients.
        d = pred - gt
        d_luma = 0.299 * d[:, 0:1] + 0.587 * d[:, 1:2] + 0.114 * d[:, 2:3]
        grad = F.conv2d(d_luma, self.sobel_xy, padding=1)
        # reduce in fp32, as F.mse_loss does under autocast
        return grad.float().square().mean()
