"""Phase 9 actor interface. All outputs here precede total action saturation."""
from torch import nn


P5_SHA256 = "426b8f0440b87c421c1faa709bea29bdbe184bd12578ef0bcd3189b81cc048f6"
ALPHAS = (.02, .04, .08)


def make_actor():
    """Network matching both the frozen P5 and the residual actor state dicts."""
    return nn.Sequential(nn.Linear(57, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(),
                         nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 12))


def compose(obs, base_raw, residual_sample, alpha):
    """Gate on scaled vx. The environment clips the combined action once."""
    return base_raw + (obs[:, 54:55] > 2.e-4).to(base_raw.dtype) * alpha * residual_sample.clamp(-1., 1.)


class Combined(nn.Module):
    """Mean-action evaluation and ONNX export for a single residual controller."""
    def __init__(self, base, residual, alpha):
        super().__init__()
        self.base = base.eval().requires_grad_(False)
        self.residual = residual
        self.alpha = float(alpha)

    def forward(self, obs):
        return compose(obs, self.base(obs), self.residual(obs), self.alpha)
