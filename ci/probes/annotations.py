"""String annotations on JIT parameters prevent argument splitting."""
import torch
from asc.experimental import asctile as a

@a.jit
def quoted(x: a.GlobalAddress, y: a.GlobalAddress, tile: "a.ConstExpr"):
    v = a.copy_in(a.global_tensor(x, [tile]), [0], [tile])
    a.copy_out(v + 1.0, a.global_tensor(y, [tile]), [0])

@a.jit
def typed(x: a.GlobalAddress, y: a.GlobalAddress, tile: a.ConstExpr[int]):
    v = a.copy_in(a.global_tensor(x, [tile]), [0], [tile])
    a.copy_out(v + 1.0, a.global_tensor(y, [tile]), [0])

def exercise(bad):
    x = torch.arange(64, dtype=torch.float32)
    y = torch.full_like(x, -99)
    fn = quoted if bad else typed
    return y, x + 1, lambda: fn[1](x, y, x.numel())
