import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

GROUPS = 3
CURVES = 10  # most curves in a group
MAX_RADIUS = 3.5  # GT px at scale 2
MAX_EDGE = 2.9


def _shrink(x: Tensor, scale: int) -> Tensor:
    """Bicubic downscale as Pillow does it: width first, rounded to 8 bits after each direction."""
    h, w = x.shape[2:]
    x = (
        x * 255
    ).round()  # whole numbers, so that halves are exact and round up as in Pillow
    for size in ((h, w // scale), (h // scale, w // scale)):
        x = F.interpolate(
            x, size=size, mode="bicubic", antialias=True, align_corners=False
        )
        x = (x + 0.5).floor().clamp(0, 255)
    return x / 255


class ThinLines(nn.Module):
    """Draws thin smooth curves in random colours on a random part of a batch (RGB in [0, 1]).

    Photos have few thin coloured lines, and some networks then learn poorly to restore the colour of
    such lines from half resolution chroma. Per picked sample: 1 to 3 groups of 3 to 10 nearly parallel
    curves, a colour, a width and a spacing (4 to 16 GT px at scale 2) per group. Some samples (`flat_prob`) get a patch of flat
    colour behind the lines. The lines are antialiased, 1.5 to 7 GT px wide at scale 2 (scaled along with
    `scale`), taper towards their ends and have edges 1.4 to 2.9 px wide, as clean digital drawings do.

    The LQ of a picked sample is the bicubic downscale of its new GT, lines and image together, the way
    Pillow makes it. So the given LQs must be plain bicubic downscales too: other degradations would be
    lost on the picked samples.
    """

    def __init__(self, prob: float, scale: int, flat_prob: float = 0.5) -> None:
        super().__init__()
        for name, p in (("line_prob", prob), ("line_flat_prob", flat_prob)):
            if not 0 <= p <= 1:
                raise ValueError(f"{name} must be from 0 to 1, got {p}")
        self.prob = prob
        self.scale = scale
        self.flat_prob = flat_prob

    def coverage(self, n: int, h: int, w: int, dev: torch.device) -> Tensor:
        """Coverage (n, 1, h, w) of one group of curves per sample."""

        def u(lo: float, hi: float, *shape: int) -> Tensor:
            return torch.empty(n, *shape, device=dev).uniform_(lo, hi)

        px = self.scale / 2
        size = torch.tensor([h, w], dtype=torch.float32).to(dev, non_blocking=True)
        ctrl = u(-0.15, 1.15, 1, 4, 2) * size
        angle = u(0, 2 * torch.pi, 1)
        # as many groups from 4 to 8 px apart as from 8 to 16: closely packed lines are the hard ones
        spacing = 4 * 2 ** u(0, 2, 1) * px
        step = torch.stack((angle.sin(), angle.cos()), -1) * spacing[..., None]
        order = torch.arange(CURVES, device=dev).view(1, -1, 1) - CURVES / 2
        wobble = torch.randn(n, CURVES, 4, 2, device=dev) * u(0, 0.35, 1, 1, 1)
        wobble = wobble * spacing[..., None, None]
        ctrl = ctrl + (order * step)[:, :, None] + wobble
        # points at most about 0.5 px apart: a cubic is no longer than its control polygon
        count = min(int(2.2 * (h + w)), 2400)
        if dev.type == "cpu" and self.scale > 2:
            count //= 2  # still finer than the lines' own softness
        t = torch.linspace(0, 1, count, device=dev)
        s = 1 - t
        basis = torch.stack((s**3, 3 * s**2 * t, 3 * s * t**2, t**3), 0)
        pts = torch.einsum("nckd,kp->ncpd", ctrl, basis)
        # at most 60% of the spacing, or a tight group would become one blob
        widest = (0.3 * spacing[..., None] / px).clamp_max(MAX_RADIUS)
        radius = (0.75 + u(0, 1, 1, 1) * (widest - 0.75)) * px
        taper = 1 - u(0, 0.7, CURVES, 1) * (2 * t - 1).abs() ** u(2, 8, CURVES, 1)
        radius = radius * taper
        used = torch.arange(CURVES, device=dev).view(1, -1, 1) < torch.randint(
            3, CURVES + 1, (n, 1, 1), device=dev
        )
        edge = u(1.4, MAX_EDGE, 1, 1, 1) * px

        # signed distance to the nearest line: each point writes to the pixels around it
        far = MAX_EDGE * px
        r = int(MAX_RADIUS * px + far / 2 + 1)
        off = torch.arange(-r, r + 1)
        off = torch.cartesian_prod(off, off)  # q, 2
        off = off[off.square().sum(1) <= r * r].to(dev, non_blocking=True)
        row = w + 2 * r
        out = torch.full((n, (h + 2 * r) * row), far, device=dev)
        base = pts.round()
        inside = ((base >= -r) & (base <= size - 1 + r)).all(-1) & used
        base = torch.minimum(base.clamp_min(0), size - 1)
        if dev.type == "cpu":  # picking the points that count is worth it here
            i, j, k = inside.nonzero(as_tuple=True)
            at = base[i, j, k]
            near = off.to(at.dtype)
            d = (near + (at - pts[i, j, k])[:, None]).square().sum(-1).sqrt()
            d = d - radius[i, j, k][:, None]
            first = i * out.shape[1] + ((at[:, 0] + r) * row + at[:, 1] + r).long()
            idx = first[:, None] + off[:, 0] * row + off[:, 1]
            out.view(-1).scatter_reduce_(0, idx.view(-1), d.view(-1), "amin")
            return self._soft(out, r, h, w, edge)
        # one point per row, one pixel around it per column
        d = torch.hypot(*(off + (base - pts)[..., None, :]).unbind(-1))
        d = torch.where(inside, -radius, far)[..., None] + d
        first = (base[..., 0] + r) * row + base[..., 1] + r
        idx = first.long()[..., None] + off[:, 0] * row + off[:, 1]
        out.scatter_reduce_(1, idx.flatten(1), d.flatten(1), "amin")
        return self._soft(out, r, h, w, edge)

    @staticmethod
    def _soft(d: Tensor, r: int, h: int, w: int, edge: Tensor) -> Tensor:
        d = d.view(len(d), 1, h + 2 * r, w + 2 * r)[:, :, r : r + h, r : r + w]
        x = (0.5 - d / (1.5 * edge)).clamp(0, 1)
        return x * x * (3 - 2 * x)  # steepest slope 1 / edge

    def patch(self, n: int, h: int, w: int, dev: torch.device) -> Tensor:
        """Coverage (n, 1, h, w) of a rounded, turned box, often larger than the crop."""

        def u(lo: float, hi: float) -> Tensor:
            return torch.empty(n, 1, 1, device=dev).uniform_(lo, hi)

        y = torch.arange(h, device=dev).view(1, -1, 1) - u(0.2, 0.8) * h
        x = torch.arange(w, device=dev).view(1, 1, -1) - u(0.2, 0.8) * w
        a = u(0, torch.pi)
        p = torch.stack((y * a.cos() + x * a.sin(), x * a.cos() - y * a.sin()), 1).abs()
        half = torch.stack((u(0.25, 1), u(0.25, 1)), 1) * min(h, w)
        q = p - half * 0.8
        d = torch.hypot(*q.clamp_min(0).split(1, 1)) + q.amax(1, True).clamp_max(0)
        d = d - 0.2 * half.amin(1, True)
        x = (0.5 - d / (1.5 * self.scale)).clamp(0, 1)
        return x * x * (3 - 2 * x)

    @torch.no_grad()
    def draw(self, img: Tensor) -> Tensor:
        """Every image of the batch (RGB in [0, 1], at `scale` times the LQ's size) with lines on it."""
        k, _, h, w = img.shape
        dev = img.device

        def colour() -> Tensor:
            return torch.rand(k, 3, 1, 1, device=dev)

        flat = torch.rand(k, 1, 1, 1, device=dev) < self.flat_prob
        img = torch.lerp(img, colour(), self.patch(k, h, w, dev) * flat)
        groups = torch.randint(1, GROUPS + 1, (k, 1, 1, 1), device=dev)
        used = GROUPS if dev.type != "cpu" else int(groups.max())
        for g in range(used):
            img = torch.lerp(img, colour(), self.coverage(k, h, w, dev) * (g < groups))
        return (img * 255).round() / 255

    @torch.no_grad()
    def forward(self, lq: Tensor, gt: Tensor) -> tuple[Tensor, Tensor]:
        n, c, h, w = gt.shape
        s = self.scale
        if c != 3 or lq.shape[1] != 3:
            raise ValueError(f"line_prob needs RGB images, got {c} channels")
        if (h, w) != (lq.shape[2] * s, lq.shape[3] * s):
            raise ValueError(f"line_prob needs an LQ of 1/{s} of the GT's size")
        # picked on the CPU: reading a choice made on the GPU would wait for the last step
        pick = (torch.rand(n) < self.prob).nonzero()[:, 0]
        k = len(pick)
        if k == 0:
            return lq, gt
        dev = gt.device
        pick = pick.to(dev, non_blocking=True)
        with torch.autocast(dev.type, enabled=False):
            m = (
                4 * s
            )  # the downscale sees past the crop, as it did when the LQ was made
            old = F.pad(gt[pick].float(), (m,) * 4, mode="replicate")
            new = self.draw(old)
            small = _shrink(new, s)[..., 4:-4, 4:-4]
            # next to the crop's edge the downscale needs pixels the crop doesn't have; the
            # given LQ has seen them, so there it only gets the change
            edge = torch.ones_like(small[:1, :1], dtype=torch.bool)
            edge[..., 2:-2, 2:-2] = False
            change = small - _shrink(old, s)[..., 4:-4, 4:-4]
            changed = lq[pick].float() + change
            small = torch.where(edge, (changed.clamp(0, 1) * 255).round() / 255, small)
        lq, gt = lq.clone(), gt.clone()
        lq[pick] = small.to(lq.dtype)
        gt[pick] = new[..., m:-m, m:-m].to(gt.dtype)
        return lq, gt
