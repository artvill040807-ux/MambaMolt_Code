"""hr_gdnp.py with P k in one Triton kernel."""

import os
import hr_dec
import hr_gdnp
from hr_pk import pk_fused


def _pk(self, o, qkv):
    pc = self.PC[o]
    return pk_fused(qkv, pc, self.HK, self.N, pc.shape[-1] // self.N, BM=32, BN=64, BK=32, num_warps=4)


hr_gdnp.HRGdnDecoder.pk = _pk

_SW = int(os.environ.get("HR_SWEEPS", "6"))
if _SW != 6:
    _init0 = hr_dec.HRGroupDecoder.__init__

    def _init_sw(self, *a, **kw):
        if len(a) < 7:  # sweeps is the 8th parameter (tab, max_seqs, G, overlap, mtarget, NG, sweeps)
            kw.setdefault("sweeps", _SW)
        _init0(self, *a, **kw)

    hr_dec.HRGroupDecoder.__init__ = _init_sw
    print(f"[hr_gdnpf] Jacobi sweeps = {_SW}", flush=True)
