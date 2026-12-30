"""Per-head ranks as a harness method: hr:<allocation JSON>#<name>"""

import os, json, types
import torch, torch.nn.functional as F
import granite_common as GC

DENSE = 99
HR_FP32 = {int(x) for x in os.environ.get("HR_FP32", "").split(",") if x}
HR_SW = {
    int(k): int(v) for k, v in (kv.split(":") for kv in os.environ.get("HR_SWEEPS", "").split(",") if kv)
}
HR_FUSED = os.environ.get("HR_FUSED", "0") == "1"  # 1: hr_fused engine


def _read(spec):
    path, name = spec[3:].rsplit("#", 1)
    return json.load(open(os.path.expanduser(path)))[name]


def avg_rank(spec):
    flat = [x for v in _read(spec).values() for x in v]
    return sum(flat) / len(flat)


def load_alloc(spec, NL):
    al = _read(spec)
    assert len(al) == NL, f"allocation has {len(al)} layers != {NL}"
    if sorted(map(int, al)) != list(range(NL)):
        ks = sorted(al, key=int)
        al = {str(i): al[k] for i, k in enumerate(ks)}
    assert DENSE not in {
        x for v in al.values() for x in v
    }, "dense (99) allocation is not supported on the hr path"
    return al


class HR:
    def __init__(self, al, B, H, L):
        self.al, self.B, self.H = al, B, H
        ks = sorted({x for v in al.values() for x in v})
        self.ks, self.kmax, self.idx, self.nreal, self.eng, self.cfg = ks, max(ks), {}, {}, {}, {}
        self.fused = None
        if HR_FUSED:
            assert not HR_FP32 and not HR_SW, "HR_FUSED does not support HR_FP32/HR_SWEEPS"
            import hr_fused as HF

            self.fused = HF.HRFused(
                al, B, L, GC.PE, GC.N, GC.SWEEPS, GC.FDT, GC.SDT, GC.GL, GC.USE_GRAPH, GC.OVERLAP
            )
            self.desc = "fused | " + self.fused.describe()
            return
        for r in ks:
            rows = [
                (torch.tensor(al[str(l)], device=GC.dev).repeat(B) == r).nonzero().squeeze(1)
                for l in range(L)
            ]
            M = max(1, max(x.numel() for x in rows))
            self.nreal[r] = [x.numel() for x in rows]
            self.idx[r] = [
                torch.cat(
                    [
                        x,
                        (x[:1] if x.numel() else torch.zeros(1, dtype=torch.long, device=GC.dev)).expand(
                            M - x.numel()
                        ),
                    ]
                )
                for x in rows
            ]
            old = (GC.FDT, GC.SDT, GC.SWEEPS)
            if r in HR_FP32:
                GC.FDT = GC.SDT = torch.float32
            if r in HR_SW:
                GC.SWEEPS = HR_SW[r]
            self.eng[r] = GC.RankEngine(r, M, L)
            self.cfg[r] = (str(GC.FDT).replace("torch.", ""), GC.SWEEPS)
            GC.FDT, GC.SDT, GC.SWEEPS = old
        self.desc = ", ".join(
            f"r{r}×{self.idx[r][0].numel()} rows({self.cfg[r][0]},sw{self.cfg[r][1]})" for r in ks
        )

    def sync(self):
        if self.fused is not None:
            self.fused.sync()
        for e in self.eng.values():
            e.sync()


def hr_ref(G, state, x, dt, A, B, C, D=None, z=None, dt_bias=None, dt_softplus=False, **kw):
    b, h, p = x.shape
    dtf = dt.float()
    if dt_bias is not None:
        dtf = dtf + dt_bias.float()
    if dt_softplus:
        dtf = F.softplus(dtf)
    dth = dtf[..., 0] if dtf.dim() == 3 else dtf
    d = torch.exp(dth * A.float().reshape(h, -1)[:, 0])
    g = B.shape[1]
    Bh = B.float().repeat_interleave(h // g, dim=1)
    Ch = C.float().repeat_interleave(h // g, dim=1)
    pv = x.float() * dth[..., None]
    key = state.data_ptr()
    if key not in G.layer_of:
        G.layer_of[key] = len(G.layer_of)
    l = G.layer_of[key]
    BH = b * h
    pp, qq = F.pad(pv.reshape(BH, GC.P), (0, GC.PE - GC.P)).contiguous(), Bh.reshape(BH, GC.N).contiguous()
    cc, dd = Ch.reshape(BH, GC.N).contiguous(), d.reshape(BH).contiguous()
    if l not in G.fact:
        if b != G.hrs.B:
            assert l == 0, f"batch changed in the middle of a sequence (layer {l})"
            G.hrs.sync()
            G.hrs = HR(G.hrs.al, b, h, G.NL)
            print(f"[HR] engine rebuilt for batch {b}: {G.hrs.desc}", flush=True)
        old = (GC.FDT, GC.SDT)
        GC.FDT = GC.SDT = torch.float32
        U, S, V = GC.handoff(state, G.hrs.kmax)
        GC.FDT, GC.SDT = old
        if G.hrs.fused is not None:
            G.hrs.fused.set_state(l, U, S, V)
        for r, e in G.hrs.eng.items():
            i = G.hrs.idx[r][l]
            e.set_state(l, U[i, :r].contiguous(), S[i, :r].contiguous(), V[i, :r].contiguous())
        G.fact[l] = True
    if G.hrs.fused is not None:
        y = G.hrs.fused.step_layer(l, pp, qq, cc, dd)
    else:
        y = torch.empty(BH, GC.PE, device=pp.device, dtype=torch.float32)
    for r, e in G.hrs.eng.items():
        i = G.hrs.idx[r][l]
        n = G.hrs.nreal[r][l]
        yr = e.step_layer(l, pp[i], qq[i], cc[i], dd[i])
        if n:
            y[i[:n]] = yr[:n].float()
    y = y[:, : GC.P].reshape(b, h, GC.P)
    if D is not None:
        Df = D.float()
        Df = Df[:, None] if Df.dim() == 1 else Df
        y = y + x.float() * Df
    if z is not None:
        y = y * F.silu(z.float())
    return y.to(x.dtype)


def uninstall(G):
    if getattr(G, "hrs", None) is not None:
        G.hrs.sync()
    G.hrs = None
    G.__dict__.pop("_ref", None)


def install(G, spec, batch):
    uninstall(G)
    al = load_alloc(spec, G.NL)
    G.hrs = HR(al, batch, len(al["0"]), G.NL)
    G._ref = types.MethodType(hr_ref, G)
    print(f"[HR] {spec} | mean rank {avg_rank(spec):.2f} | {G.hrs.desc}", flush=True)
