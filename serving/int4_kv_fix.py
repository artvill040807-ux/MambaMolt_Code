"""Works around a bug in the INT4 KV rotation of vLLM 0.32, for this process only.

hadacore_transform gives a wrong last row when the number of rows is not a multiple of 4. With 2 KV heads (Nemotron 3 Super) this
happens whenever a step holds an odd number of tokens; models with 4 or 8 KV heads are not affected. The rows are padded with zeros
to a multiple of 8 and the padding is dropped afterwards. Import this module before the MambaMolt modules.
"""

import atexit
import torch
import vllm.v1.attention.ops.int4_per_token_head as ops

_transform = ops.fast_hadamard_transform
_count = {"calls": 0, "padded": 0}


def fast_hadamard_transform(x):
    d = x.shape[-1]
    n = x.numel() // d
    pad = -n % 8
    _count["calls"] += 1
    if pad == 0:
        return _transform(x)
    _count["padded"] += 1
    rows = x.reshape(n, d)
    return _transform(torch.cat([rows, rows.new_zeros(pad, d)]))[:n].reshape(x.shape)


ops.fast_hadamard_transform = fast_hadamard_transform
atexit.register(lambda: print(f"[INT4-KV-FIX] calls {_count['calls']}, padded {_count['padded']}", flush=True))
print("[INT4-KV-FIX] on", flush=True)
