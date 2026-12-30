"""KL column of Table 4: runs a perplexity script unchanged and records KL(Dense || row) for every token.

usage: kl_record.py SCRIPT.py [arguments]

The perplexity scripts score every token with torch.nn.functional.cross_entropy. Here that call also reads the logits:
the Dense run writes them to KL_FILE (FP16), and the run of a row compares its own logits with that file.
env: KL_MODE=dense|row, KL_MODEL=nano|qwen, KL_ROW (name printed), KL_FILE (Dense logits, about 70 GiB for nano and 133 GiB for
qwen), KL_TEXTS and KL_TOKENS (texts, tokens per text), KL_OUT (per-token results, .pt)
"""

import atexit, math, os, runpy, shutil, sys
import numpy as np, torch, torch.nn.functional as F

env = os.environ
DENSE, NANO = env['KL_MODE'] == 'dense', env['KL_MODEL'] == 'nano'
FILE, OUT = env['KL_FILE'], env['KL_OUT']
TEXTS, TOKENS = int(env['KL_TEXTS']), int(env['KL_TOKENS'])
STEP = 2048  # rows of logits handled at a time
cross_entropy = F.cross_entropy
position = 0  # in values of KL_FILE
logits = None
scores, targets = [], []


def open_file(vocab):
    if not DENSE:
        return np.memmap(FILE, dtype=np.float16, mode='r')
    size = TEXTS * TOKENS * vocab
    free = shutil.disk_usage(os.path.dirname(FILE)).free
    if free < 2 * size:
        raise SystemExit(f'KL_FILE needs {2 * size / 2**30:.0f} GiB, {free / 2**30:.0f} GiB free; set KL_DIR')
    return np.memmap(FILE + '.part', dtype=np.float16, mode='w+', shape=(size,))


def recording(x, y, *args, **kwargs):
    global position, logits
    vocab = x.shape[-1]
    if logits is None:
        logits = open_file(vocab)
    # the Mamba-2 script pads its batch by repeating the last text
    z, t = (x[:TEXTS], y[:TEXTS]) if NANO else (x, y)
    assert len(t) % TEXTS == 0
    out = torch.zeros(3, len(t), device=x.device)  # KL, top-1 differs, NLL
    for s in range(0, len(t), STEP):
        part = z[s : s + STEP]
        e = s + len(part)
        ref = logits[position : position + part.numel()]
        assert len(ref) == part.numel(), 'KL_FILE is too small'
        position += part.numel()
        q = F.log_softmax(part.float(), -1)
        out[2, s:e] = -q.gather(1, t[s:e, None])[:, 0]
        if DENSE:
            half = part.half()
            assert torch.isfinite(half).all()
            ref[:] = half.flatten().cpu().numpy()
        else:
            p = F.log_softmax(torch.from_numpy(np.array(ref)).to(x.device).view(-1, vocab).float(), -1)
            out[0, s:e] = (p.exp() * (p - q)).sum(-1)
            out[1, s:e] = (p.argmax(-1) != q.argmax(-1)).float()
    scores.append(out.view(3, TEXTS, -1).cpu())
    targets.append(t.view(TEXTS, -1).cpu())
    return cross_entropy(x, y, *args, **kwargs)


def report():
    if not scores:
        print('[KL-ERROR] nothing recorded')
        return
    z, y = torch.cat(scores, 2), torch.cat(targets, 1)
    if z.shape[1:] != (TEXTS, TOKENS):
        print('[KL-ERROR] incomplete run', tuple(z.shape))
        return
    if DENSE:
        logits.flush()
        torch.save(y, FILE + '.tokens')
        os.replace(FILE + '.part', FILE)
    elif not torch.equal(torch.load(FILE + '.tokens'), y):
        print('[KL-ERROR] the texts differ from the Dense run')
        return
    if not torch.isfinite(z).all():
        print('[STOP] nan/inf in the logits')
        return
    kl, differs, nll = z.double()
    torch.save({'kl': z[0].clone(), 'differs': z[1].bool(), 'nll': z[2].clone()}, OUT)
    print(
        f"[KL] {env['KL_ROW']} KL {kl.mean():.5f} | PPL {math.exp(nll.mean()):.4f} | top-1 differs {100 * differs.mean():.2f}% | "
        f"{TEXTS} texts x {TOKENS} tokens | by text " + ' '.join(f'{v:.4f}' for v in kl.mean(1).tolist()),
        flush=True,
    )


if __name__ == '__main__':
    F.cross_entropy = recording
    atexit.register(report)
    sys.argv = sys.argv[1:]
    sys.path[0] = os.path.dirname(os.path.abspath(sys.argv[0]))
    runpy.run_path(sys.argv[0], run_name='__main__')
