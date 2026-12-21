"""Exercise the actual Implement asset with both full and partial tiles."""
import sys
from pathlib import Path
import torch
from asc.experimental import asctile as a

sys.path.insert(0, str(Path(__file__).resolve().parents[2] /
                       "skills/asctile-implement-operator/assets"))
from elementwise import elementwise_flat

def exercise(bad):
    x = torch.arange(97, dtype=torch.float32)
    b = torch.full_like(x, 2.0)
    y = torch.full_like(x, -1000)
    return y, x + b, lambda: elementwise_flat[1](x, b, y, len(x), 64, 2, 1)
