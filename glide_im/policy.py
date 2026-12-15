"""GLIDE-IM policy: the encoder plus one scoring head on [z_i || z_G || c_i] and a learned neighbour discount."""
import torch
import torch.nn as nn

from .encoder import Encoder

C_DIM = 6   # conditioning inputs c_i (see selection.cond)


def mlp(i, o, h=64):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class GLIDEPolicy(nn.Module):
    """The graph is re-encoded every round with the seed indicator and the activation estimate as inputs."""
    def __init__(self, d=32):
        super().__init__()
        self.enc = Encoder(d=d, d_in=3)
        self.head = mlp(2 * d + C_DIM, 1)
        self.beta_nb = nn.Parameter(torch.tensor(0.0))   # neighbour discount, softplus(beta_nb) >= 0


def resolve_device(device=None):
    """'auto' (or None) picks the first GPU when PyTorch sees one; any other value is passed to torch.device."""
    if device is None or device == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(device)


def policy_device(pol):
    return next(pol.parameters()).device


def load_policy(path, variant='full', device=None):
    """Load a trained checkpoint (a state_dict) and move it to `device` ('auto', 'cuda', 'cuda:1', ...; None leaves
    it where torch.load put it). variant='full' is GLIDE-IM; other names are the variants of glide_im.variants."""
    if variant == 'full':
        pol = GLIDEPolicy()
    else:
        from .variants import build
        pol = build(variant)
    pol.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    pol.eval()
    if device is not None:
        pol = pol.to(resolve_device(device))
    return pol
