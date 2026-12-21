"""Runtime while in a JIT body vs. bounded iteration, as in TopK."""
import torch
from asc.experimental import asctile as a

@a.jit
def unsupported(x: a.GlobalAddress, y: a.GlobalAddress, n: int):
    src = a.global_tensor(x, [128])
    dst = a.global_tensor(y, [128])
    i = n - 2
    while i < n:
        v = a.copy_in(src, [i * 64], [64])
        a.copy_out(v, dst, [i * 64])
        i = i + 1

@a.jit
def bounded(x: a.GlobalAddress, y: a.GlobalAddress, n: int):
    src = a.global_tensor(x, [128])
    dst = a.global_tensor(y, [128])
    for i in a.range(n, unroll_factor=1):
        v = a.copy_in(src, [i * 64], [64])
        a.copy_out(v, dst, [i * 64])

def exercise(bad):
    x = torch.arange(128, dtype=torch.float32)
    y = torch.full_like(x, -1)
    fn = unsupported if bad else bounded
    return y, x, lambda: fn[1](x, y, 2)
