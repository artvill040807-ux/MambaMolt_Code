"""Decoder with per-head ranks: rank tables, layer groups and the handoff from the prefill state."""

import os
import torch
import cupy as cp
import triton
from hr_vllm import JAC_SRC, JACW_SRC, _hr_readout, _hr_k3, _cp_stream
from hr_k3c import build_hl, launch_k3c
from hr_k23 import K23, init_k23, launch_k23

K3C = os.environ.get("HR_K3C", "1") == "1"  # 1: one K3 kernel per rank class
K3G = os.environ.get("HR_K3G", "0") == "1"  # 1: run K3c once per layer group and rank class (hr_k3g.py)
from hr_k3g import launch_k3g, PSPLIT
from hr_vllm import _hr_readout_ps
from hr_store import S32, SR, put_s, get_s

GMAX_M = int(
    os.environ.get('HR_GMAX_M', '0')
)  # >0: maximum number of matrices per layer group (replaces MOLT_SOLO_M, MOLT_MTARGET)
assert not (S32 or SR) or (K3C and not K23), 'MOLT_S32 / MOLT_SR: K3c and K3G only'
if K3G:
    print("[HR] K3G=1: K3c runs per layer group (hr_k3g)", flush=True)
WARP_MIN_N = int(os.environ.get("HR_WARP_MIN_N", "10"))  # classes with n >= this use the warp Jacobi
HR_SKIP = os.environ.get("HR_SKIP", "")  # timing only: skips truncation, outputs are wrong
HR_NOWAIT = (
    os.environ.get("HR_NOWAIT", "0") == "1"
)  # timing bound only: do not wait for the double buffer (wrong outputs)
if HR_NOWAIT:
    print("[HR] !!! HR_NOWAIT=1: no buffer wait (timing bound only, wrong outputs)", flush=True)
if HR_SKIP:
    print(f"[HR] !!! HR_SKIP={HR_SKIP}: truncation skipped (timing bound only, wrong outputs)", flush=True)


class HRTables:
    """ranks: list over Mamba layers (execution order) of per-head ranks (0..15)."""

    def __init__(self, ranks, H=128, P=64, N=128, dev="cuda"):
        L = len(ranks)
        assert all(len(r) == H for r in ranks), "rank table head count != H"
        self.L, self.H, self.P, self.N = L, H, P, N
        self.ranks = [list(r) for r in ranks]
        self.classes = sorted({x for r in ranks for x in r})  # rank values present, e.g. [1, 2, 4, 8, 15]
        assert max(self.classes) <= 15
        NR = self.NR = len(self.classes)
        ci = {x: i for i, x in enumerate(self.classes)}
        RT = [sum(r) for r in ranks]
        self.RT, self.RTMAX = RT, max(RT)
        off, pos, cnt = [], [], []
        for r in ranks:
            o, c, ps = 0, [0] * NR, []
            offl = []
            for x in r:
                offl.append(o)
                o += x
                ps.append(c[ci[x]])
                c[ci[x]] += 1
            off.append(offl)
            pos.append(ps)
            cnt.append(c)
        pref = [[0] * NR]
        for l in range(L):
            pref.append([pref[-1][i] + cnt[l][i] for i in range(NR)])
        self.cnt, self.pref = cnt, pref  # python copies (host-side launch sizes)
        it = lambda v: torch.tensor(v, dtype=torch.int32, device=dev).contiguous()
        self.RK = it(ranks).view(-1)
        self.OFF = it(off).view(-1)
        self.RI = it([[ci[x] for x in r] for r in ranks]).view(-1)
        self.POS = it(pos).view(-1)
        self.CNT = it(cnt).view(-1)
        self.PREF = it(pref).view(-1)
        # handoff / dense-rebuild gather tables per layer
        self.pack = []
        for l, r in enumerate(ranks):
            rows_h = torch.tensor(
                [h for h, x in enumerate(r) for _ in range(x)], dtype=torch.long, device=dev
            )
            rows_j = torch.tensor(
                [j for h, x in enumerate(r) for j in range(x)], dtype=torch.long, device=dev
            )
            small = [h for h, x in enumerate(r) if 0 < x <= 8]
            big = [h for h, x in enumerate(r) if x > 8]
            self.pack.append(
                dict(rows_h=rows_h, rows_j=rows_j, small=small, big=big, kbig=max([r[h] for h in big] or [0]))
            )


class HRGroupDecoder:
    def __init__(self, tab, max_seqs, G=6, overlap=False, mtarget=None, NG=8, sweeps=6, verbose=True):
        self.t = tab
        assert not (S32 or SR) or type(self).__module__ in (
            'hr_gdn',
            'hr_gdnp',
            'hr_dec',
            'hr_mambap',
        ), 'MOLT_S32 / MOLT_SR: hr_gdn, hr_gdnp and Mamba-2 decoders only'
        H, P, N = tab.H, tab.P, tab.N
        self.H, self.P, self.N, self.HPG, self.G = H, P, N, H // NG, G
        _qg = int(os.environ.get("HR_QB_GRP", "1") or 1)
        assert self.HPG % _qg == 0, f"HR_QB_GRP={_qg} must divide the group size {self.HPG}"
        if _qg > 1:
            print(f"[HR] QB rows shared by {_qg} heads", flush=True)
        self.n_layers, self.overlap, self.max_seqs = tab.L, overlap, max_seqs
        _mp = os.environ.get("MOLT_GS2_MASK", "")
        _gm = int(os.environ.get("MOLT_GS2", "0"))
        if _mp:
            _m = torch.load(_mp)["mask"]
            assert tuple(_m.shape) == (tab.L, H), f"mask shape {tuple(_m.shape)} != {(tab.L, H)}"
            self._gsm = _m.to(torch.int8).flatten().contiguous().cuda()
            print(f"[MOLT-GS2] mask {_mp}: {int(_m.sum())}/{_m.numel()} heads", flush=True)
        else:
            self._gsm = torch.zeros(1, dtype=torch.int8, device="cuda")
        assert _gm != 3 or _mp, "MOLT_GS2=3 needs MOLT_GS2_MASK"
        assert type(self).__name__ != "HRGroupDecoder" or _gm in (
            0,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
        ), "the Mamba readout supports MOLT_GS2 0 to 8"
        self.mtarget = int(mtarget or os.environ.get("MOLT_MTARGET", "49152"))
        self.msolo = int(os.environ.get("MOLT_SOLO_M", "16384"))
        if GMAX_M:
            self.mtarget, self.msolo = GMAX_M, GMAX_M + 1
        self.skip_last = (
            os.environ.get("MOLT_SKIP_LAST", "0") == "1"
        )  # timing only: drop last group truncation (upper bound)
        if self.skip_last:
            print("[MOLT_SKIP_LAST] HRGroupDecoder: last group truncation OFF", flush=True)
        # capacity per rank class: the largest group
        cap = [1] * tab.NR
        for nd in range(1, max_seqs + 1):
            Ge = self.g_eff(nd * H)
            for gs in range(0, tab.L, Ge):
                ge = min(gs + Ge, tab.L)
                for i in range(tab.NR):
                    cap[i] = max(cap[i], nd * (tab.pref[ge][i] - tab.pref[gs][i]))
        self.cap = cap
        nsz = [x + 1 for x in tab.classes]
        r0w, r0s, a, s = [], [], 0, 0
        for i in range(tab.NR):
            r0w.append(a)
            a += nsz[i] * nsz[i] * cap[i]
            r0s.append(s)
            s += nsz[i] * cap[i]
        dev = "cuda"
        self.CAPT = torch.tensor(cap, dtype=torch.int32, device=dev)
        self.R0W = torch.tensor(r0w, dtype=torch.int64, device=dev)
        self.R0S = torch.tensor(r0s, dtype=torch.int64, device=dev)
        self.r0w, self.r0s = r0w, r0s
        self.HL, self.hloff = build_hl(tab, dev)
        pcap = max(self.mtarget, max_seqs * H)
        self.warp = [n >= WARP_MIN_N for n in nsz]
        names = [f"hr_jac<{n},{sweeps}>" for n, w in zip(nsz, self.warp) if not w] + [f"hr_jac16w<{sweeps}>"]
        mod = cp.RawModule(code=JAC_SRC + JACW_SRC, options=("-std=c++14",), name_expressions=names)
        part = []  # round-robin column pairs, 15 rounds x 16
        for rd in range(15):
            arr = [0] + [1 + (k + rd) % 15 for k in range(15)]
            pr = [0] * 16
            for i in range(8):
                pr[arr[i]], pr[arr[15 - i]] = arr[15 - i], arr[i]
            part += pr
        cp.ndarray((240,), cp.int32, mod.get_global("PART"))[...] = cp.asarray(part, dtype=cp.int32)
        self.fns = [
            mod.get_function(f"hr_jac16w<{sweeps}>") if w else mod.get_function(f"hr_jac<{n},{sweeps}>")
            for n, w in zip(nsz, self.warp)
        ]
        self.nsz = nsz
        self.k23 = False
        if K23:
            init_k23(self, sweeps)
        if verbose:
            print(
                f"[HR] classes {tab.classes} | RT per layer min/max {min(tab.RT)}/{tab.RTMAX} (avg rank "
                f"{sum(tab.RT) / tab.L / H:.2f}) | cap {cap} | buffers {(a * 3 + s) * 4 * 2 / 2**20:.1f} MiB x2 | "
                f"regs {[f.num_regs for f in self.fns]} spill {[f.local_size_bytes for f in self.fns]}",
                flush=True,
            )
        self.defer = (
            overlap and os.environ.get("MOLT_DEFER", "0") == "1"
        )  # last group truncation -> next step (timing prototype)
        self.bufs = []
        for _ in range(3 if self.defer else 2):
            Wb = torch.empty(a, device=dev)
            Ub = torch.empty(a, device=dev)
            Rb = torch.empty(a, device=dev)
            Sb = torch.empty(s, device=dev)
            views = [
                tuple(cp.asarray(t)[o:] for t, o in ((Wb, r0w[i]), (Ub, r0w[i]), (Rb, r0w[i]), (Sb, r0s[i])))
                for i in range(tab.NR)
            ]
            self.bufs.append(
                dict(
                    W=Wb,
                    U=Ub,
                    R=Rb,
                    S=Sb,
                    views=views,
                    pending=[],
                    PB=torch.empty(pcap, P, device=dev),
                    QB=torch.empty(-(-pcap // int(os.environ.get("HR_QB_GRP", "1") or 1)), N, device=dev),
                    PA=torch.zeros(pcap, 16, device=dev),
                )
            )
        _n = int(
            os.environ.get("MOLT_SIDE_SMS", "0") or 0
        )  # SM partitioning: put the side stream in a green context of n SMs
        self._gc = None
        if overlap and _n > 0:
            from torch.cuda.green_contexts import GreenContext

            self._gc = GreenContext.create(num_sms=_n)
            print(f"[HR] side stream SMs={_n} (green context)", flush=True)
        self.side = (self._gc.Stream() if self._gc is not None else torch.cuda.Stream()) if overlap else None
        self.ev = [torch.cuda.Event(), torch.cuda.Event()] if overlap else None
        self.dpend, self.dwait = None, False
        if self.defer:
            self.ev3 = torch.cuda.Event()
            self.didx = torch.zeros(G, max_seqs, dtype=torch.int32, device=dev)
            print(
                "[MOLT_DEFER] HRGroupDecoder: last group truncation deferred to next step (3 buffer sets)",
                flush=True,
            )

    def g_eff(self, M):
        return 1 if M >= self.msolo else max(1, min(self.G, self.mtarget // M))

    def layer(self, o, cache16, idx, x, dt, dt_bias, A, Dsk, Bm, Cm, out):
        t, H, P, N = self.t, self.H, self.P, self.N
        nd = x.shape[0]
        M = nd * H
        assert nd <= self.max_seqs
        Ge = self.g_eff(M)
        g, j = divmod(o, Ge)
        gs = g * Ge
        Gg = min(Ge, self.n_layers - gs)
        last = self.defer and gs + Gg == self.n_layers
        if self.defer and o == 0:
            self._launch_deferred(nd)
        buf = self.bufs[2] if last else self.bufs[g % 2]
        if j == 0:
            buf["pending"] = []
            if self.overlap and g >= 2 and not HR_NOWAIT and not last:
                torch.cuda.current_stream().wait_event(self.ev[g % 2])
            if last and self.dwait:
                torch.cuda.current_stream().wait_event(self.ev3)
                self.dwait = False
        (_hr_readout_ps if PSPLIT and P == 80 and os.environ.get("HR_PSPLIT_RO") == "1" else _hr_readout)[
            (M,)
        ](
            x,
            x.stride(0),
            dt,
            dt.stride(0),
            dt_bias,
            A,
            Dsk,
            Bm,
            Cm,
            Bm.stride(0),
            idx,
            cache16,
            cache16.stride(0),
            out,
            out.stride(0),
            buf["W"],
            buf["PB"],
            buf["QB"],
            j * M,
            t.RK,
            t.OFF,
            t.RI,
            t.POS,
            t.CNT,
            t.PREF,
            self.CAPT,
            self.R0W,
            t.NR,
            o,
            gs,
            t.RT[o],
            nd,
            GSM=self._gsm,
            PA=buf["PA"],
            H=H,
            P=P,
            PE=triton.next_power_of_2(P),
            N=N,
            HPG=self.HPG,
            KP=16,
            num_warps=MAMBA_WARPS,
        )
        if last:
            n = idx.shape[0]
            assert n <= self.max_seqs, (n, self.max_seqs)
            self.didx[j, :n].copy_(idx)
            idx = self.didx[j, :n]
        buf["pending"].append((cache16, idx, j, o))
        if last and j == Gg - 1:
            self.dpend = nd
        elif j == Gg - 1 and not (self.skip_last and g * Ge + Gg == self.n_layers):
            if self.overlap:
                self.side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.side):
                    self._trunc_maybe(buf, nd, M, gs, gs + Gg)
                    self.ev[g % 2].record(self.side)
            else:
                self._trunc_maybe(buf, nd, M, gs, gs + Gg)
        if self.overlap and o == self.n_layers - 1:
            torch.cuda.current_stream().wait_stream(self.side)

    def _launch_deferred(self, nd):
        self.dwait = False
        if self.dpend is None:
            return
        if self.dpend != nd:
            if not getattr(self, "_dwarn", False):
                print(
                    f"[MOLT_DEFER] batch changed {self.dpend} -> {nd}: deferred truncation dropped (timing prototype)",
                    flush=True,
                )
                self._dwarn = True
            self.dpend = None
            return
        b3, M = self.bufs[2], nd * self.H
        Ge = self.g_eff(M)
        gs = ((self.n_layers - 1) // Ge) * Ge
        self.side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.side):
            self._trunc_maybe(b3, nd, M, gs, self.n_layers)
            self.ev3.record(self.side)
        self.dwait = True
        self.dpend = None

    def _trunc_maybe(self, buf, nd, M, gs, ge):
        if HR_SKIP == "all" or (HR_SKIP == "last" and ge == self.n_layers):
            return
        self._truncate(buf, nd, M, gs, ge)

    def _truncate(self, buf, nd, M, gs, ge):
        t = self.t
        if self.k23 and launch_k23(self, buf, nd, M, gs, ge):
            return
        with _cp_stream():
            for i in range(t.NR):
                Mi = nd * (t.pref[ge][i] - t.pref[gs][i])
                if Mi > 0:
                    w, u, r, s = buf["views"][i]
                    if self.warp[i]:
                        self.fns[i](
                            ((Mi * 16 + 127) // 128,),
                            (128,),
                            (w, u, r, s, cp.int32(Mi), cp.int32(self.cap[i]), cp.int32(self.nsz[i])),
                        )
                    else:
                        self.fns[i](
                            ((Mi + 63) // 64,), (64,), (w, u, r, s, cp.int32(Mi), cp.int32(self.cap[i]))
                        )
        if (
            K3G and K3C and HR_SKIP != "k3" and (len(buf["pending"]) > 1 or PSPLIT)
        ):  # groups of one layer use the per-layer path
            launch_k3g(self, buf, gs, nd, M)
            return
        for cache16, idx, j, o in (
            buf["pending"] if HR_SKIP != "k3" else []
        ):  # timing bound only: k3 = skip K3c
            if K3C:
                launch_k3c(self, buf, cache16, idx, j, o, gs, nd, M)
                continue
            _hr_k3[(M,)](
                cache16,
                cache16.stride(0),
                idx,
                buf["PB"],
                buf["QB"],
                buf["U"],
                buf["R"],
                buf["S"],
                j * M,
                t.RK,
                t.OFF,
                t.RI,
                t.POS,
                t.CNT,
                t.PREF,
                self.CAPT,
                self.R0W,
                self.R0S,
                t.NR,
                o,
                gs,
                t.RT[o],
                nd,
                H=self.H,
                P=self.P,
                PE=triton.next_power_of_2(self.P),
                N=self.N,
                KP=16,
                num_warps=1,
            )


MAMBA_WARPS = int(os.environ.get('MOLT_MAMBA_WARPS', '1'))  # warps of the Mamba-2 readout kernel
HO_CHUNK = int(
    os.environ.get("MOLT_HANDOFF_CHUNK", "128")
)  # requests per handoff chunk (bounds the temporary memory)


def hr_handoff(tab, topk_svd, final_states, idx, cache16, o):
    n = final_states.shape[0]
    for c0 in range(0, n, HO_CHUNK):
        _hr_handoff1(tab, topk_svd, final_states[c0 : c0 + HO_CHUNK], idx[c0 : c0 + HO_CHUNK], cache16, o)


def _hr_handoff1(tab, topk_svd, final_states, idx, cache16, o):
    """Dense states [n, H, P, N] -> packed factors of layer o in cache16[idx]"""
    pk, P, N, RT = tab.pack[o], tab.P, tab.N, tab.RT[o]
    n = final_states.shape[0]
    U = torch.zeros(n, tab.H, 16, P, device=final_states.device)
    S = torch.zeros(n, tab.H, 16, device=final_states.device)
    V = torch.zeros(n, tab.H, 16, N, device=final_states.device)
    for heads, k in ((pk["small"], 8), (pk["big"], pk["kbig"])):
        if heads and n:
            hh = torch.tensor(heads, device=final_states.device)
            u, s, v = topk_svd(final_states[:, hh], k, oversample=(16 if k <= 8 else 32) - k)
            U[:, hh, :k], S[:, hh, :k], V[:, hh, :k] = u, s, v
    rh, rj = pk["rows_h"], pk["rows_j"]
    cache16[idx, : RT * P] = U[:, rh, rj].reshape(n, -1).half()
    cache16[idx, RT * P : RT * (P + N)] = V[:, rh, rj].reshape(n, -1).half()
    put_s(cache16, idx, RT * (P + N), S[:, rh, rj])


def hr_dense(tab, cache16, idx, o):
    """Packed factors of layer o -> dense states [n, H, P, N]"""
    pk, P, N, RT = tab.pack[o], tab.P, tab.N, tab.RT[o]
    n = idx.numel()
    U = cache16[idx, : RT * P].float().view(n, RT, P)
    V = cache16[idx, RT * P : RT * (P + N)].float().view(n, RT, N)
    S = get_s(cache16, idx, RT * (P + N), RT)
    contrib = (U * S[..., None])[..., :, None] * V[..., None, :]
    return torch.zeros(n, tab.H, P, N, device=cache16.device).index_add_(1, pk["rows_h"], contrib)
