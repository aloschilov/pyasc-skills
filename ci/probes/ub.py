"""Hold input size fixed. Only the tile width changes."""
import torch
from asc.experimental import asctile as a

@a.jit
def tiled(x: a.GlobalAddress, y: a.GlobalAddress, tile: a.ConstExpr[int]):
    src = a.global_tensor(x, [65536])
    dst = a.global_tensor(y, [65536])
    for i in a.range(65536 // tile, unroll_factor=1):
        v = a.copy_in(src, [i * tile], [tile])
        a.copy_out(v + 1.0, dst, [i * tile])

def exercise(bad):
    x = torch.arange(65536, dtype=torch.float32)
    y = torch.zeros_like(x)
    return y, x + 1, lambda: tiled[1](x, y, 65536 if bad else 1024)
