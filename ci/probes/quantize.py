"""Check only already rounded, representable inputs, not general quantization."""
import torch
from asc.experimental import asctile as a

@a.jit
def quantize(x: a.GlobalAddress, y: a.GlobalAddress, direct: a.ConstExpr[int]):
    v = a.copy_in(a.global_tensor(x, [256]), [0], [256])
    if direct:
        q = a.cast(v, a.int8, round_mode=a.RoundMode.Rint)
    else:
        half = a.cast(v, a.float16, round_mode=a.RoundMode.Rint)
        q = a.cast(half, a.int8, round_mode=a.RoundMode.Rint)
    a.copy_out(q, a.global_tensor(y, [256]), [0])

def exercise(bad):
    x = torch.arange(-128, 128, dtype=torch.float32)
    y = torch.zeros(256, dtype=torch.int8)
    return y, x.to(torch.int8), lambda: quantize[1](x, y, int(bad))
