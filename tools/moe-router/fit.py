#!/usr/bin/env python3
"""Fit the router adapter for the cross-layer prefetch of llama_moe_stream (LLAMA_MOE_STREAM_PREFETCH_ADAPTER) from a
recording of llama-moe-router-record.

usage: fit.py DIR MODEL.gguf [SHARD.gguf ...] [-o ADAPTER.gguf]

For every pair of MoE layers the picks of the router of layer L + 1 are predicted from what is known at layer L:
  today    the router of L + 1 on the router input of L, with the ratio of the norm weights (only for L + 1)
  next     the router of L + 1 on the estimate of its input
  adapter  a matrix and an offset fitted by ridge regression, from the estimate to the logits of the router of L + 1
  ffn      the estimate with the output of all the experts of L: a ceiling, not available in time
The same for the picks of layer L + 2 (--ahead), without the ceiling: a prefetch can start one layer earlier.
The files of the recording named "train" are for training, the others are only scored.

Only the experts outside of a cache matter: a prefetch reads nothing for the others. The cache is simulated as the CACHED
part of the experts with the most use, half-life 48 tokens. The two visits of a looped layer share it, and what the first one
reads is there for the second. A logistic function per layer turns the margin of a score to
the predicted cut into the probability of a pick, the experts above one probability are read. The table shows the share of
the picks outside of the cache that are found, by the share of the reads that are in vain.
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("dir")
ap.add_argument("model", nargs="+")
ap.add_argument("-o", "--out")
ap.add_argument("--type", default="Q8_0", choices=["F16", "Q8_0", "Q4_0"])
ap.add_argument("--cached", type=float, default=0.3)
ap.add_argument("--layers", default="", help="only these layers L, comma separated")
ap.add_argument("--ahead", default="1,2", help="predict the layers L + 1 and L + 2")
ap.add_argument("-j", type=int, default=4, help="layers at the same time")
ap.add_argument("-t", type=int, default=4, help="threads per layer")
args = ap.parse_args()

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = str(args.t)

import numpy as np
from scipy.linalg import cho_factor, cho_solve

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf

META   = json.load(open(f"{args.dir}/meta.json"))
ORDER  = [il for il, _ in META["layers"]]  # the layers in the order in which they are computed
WEIGHT = dict(META["layers"])              # the layer whose weights each one uses: a looped model computes some twice
VAIN   = (0.1, 0.2, 0.3, 0.4, 0.5)
KS     = (4, 6, 8)
SPANS  = {}
_o = 0
for _f in META["files"]:
    SPANS[_f["name"]] = (_o, _o + _f["tokens"])
    _o += _f["tokens"]


class Model:
    def __init__(self, paths):
        self.t, kv = {}, {}
        for p in paths:
            r = gguf.GGUFReader(p)
            for k, f in r.fields.items():
                if len(f.data) == 1 and (k == "general.architecture" or ".expert_" in k):
                    kv[k] = f.contents()
            for t in r.tensors:
                if t.name.endswith((".ffn_gate_inp.weight", ".exp_probs_b.bias")):
                    self.t[t.name] = np.squeeze(gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32))
        self.arch   = kv["general.architecture"]
        self.n_used = kv[f"{self.arch}.expert_used_count"]
        self.func   = kv[f"{self.arch}.expert_gating_func"]
        if self.func not in (2, 4):
            sys.exit(f"gating function {self.func} is not supported")

    def score(self, logits, il):
        p = 1/(1 + np.exp(-logits)) if self.func == 2 else np.sqrt(np.logaddexp(0, logits))
        return p + self.t.get(f"blk.{WEIGHT[il]}.exp_probs_b.bias", 0)


def load(name, a, b):
    ne = META["tensors"][name]
    if not name.startswith("next."):
        return np.fromfile(f"{args.dir}/{name}", np.float16, (b - a)*ne, offset=a*ne*2).reshape(-1, ne).astype(np.float32)
    row = np.dtype([("d", np.float16), ("q", np.int8, 32)]) # Q8_0
    x   = np.fromfile(f"{args.dir}/{name}", row, (b - a)*ne//32, offset=a*ne//32*row.itemsize)
    return (x["q"]*x["d"].astype(np.float32)[:, None]).reshape(-1, ne)


def topk(s, k):
    i = np.argpartition(-s, min(k, s.shape[1] - 1), axis=1)[:, :k]
    return np.take_along_axis(i, np.argsort(-np.take_along_axis(s, i, 1), axis=1), 1)


def mask(ids, n):
    m = np.zeros((ids.shape[0], n), bool)
    np.put_along_axis(m, ids, True, 1)
    return m


def cold_mask(visits, freq, at):
    """visits: the picks [n, n_expert] of every visit of a layer, in their order: the experts that are not cached before visit at"""
    n, ne = visits[0].shape
    c     = max(1, int(args.cached*ne))
    decay = 2**(-1/48)
    s     = freq/max(freq.sum(), 1e-9)*sum(v[0].sum() for v in visits)/(1 - decay)
    cold  = np.ones_like(visits[0])
    for i in range(n):
        s = s*decay
        for v in visits[:at]:
            s = s + v[i]
        cold[i, np.argpartition(-s, c)[:c]] = False
        for v in visits[:at]:
            cold[i, v[i]] = False
        for v in visits[at:]:
            s = s + v[i]
    return cold


def ridge(X, R):
    """R ~ X D, the strength chosen on the last eighth. D for all the rows, and D without them"""
    d, nh = X.shape[1], len(X)//8
    G, B  = X.T @ X, X.T @ R
    Xh, Rh = X[-nh:], R[-nh:]
    Gt, Bt = G - Xh.T @ Xh, B - Xh.T @ Rh
    mean, best = np.trace(G)/d, None

    def solve(G, B, lam):
        A = G.copy()
        A[np.diag_indices(d)] += lam*mean
        return cho_solve(cho_factor(A, lower=True, overwrite_a=True), B)
    for lam in (0.03, 0.1, 0.3, 1.0, 3.0):
        D = solve(Gt, Bt, lam)
        e = float(((Rh - Xh @ D)**2).mean())
        if best is None or e < best[0]:
            best = (e, lam, D)
    return solve(G, B, best[1]), best[2], nh


def candidates(M, logits, il, cold, picks):
    """of the 2*n_used best experts of each token, as in the server: the margins, if they were picked, the rank"""
    s    = M.score(logits, il)
    ids  = topk(s, 2*M.n_used)
    top  = np.take_along_axis(s, ids, 1)
    cut  = top[:, M.n_used - 1:M.n_used + 1].mean(1, keepdims=True)
    keep = np.take_along_axis(cold, ids, 1)
    rank = np.broadcast_to(np.arange(ids.shape[1]), ids.shape)
    return (top - cut)[keep], np.take_along_axis(picks, ids, 1)[keep].astype(np.float32), rank[keep]


def features(m):
    return np.stack([m, np.minimum(m, 0), np.ones_like(m)], 1).astype(np.float64)


def calibrate(m, y):
    """p = sigmoid(w0 m + w1 min(m, 0) + w2)"""
    sd = m.std() + 1e-9
    X  = features(m/sd)
    w  = np.zeros(3)
    for _ in range(50):
        p = 1/(1 + np.exp(-np.clip(X @ w, -30, 30)))
        w += 0.8*np.linalg.solve((X*(p*(1 - p) + 1e-6)[:, None]).T @ X + 1e-2*np.eye(3), X.T @ (y - p) - 1e-2*w)
    return w/np.array([sd, sd, 1])


def layer(job):
    ahead, il = job
    t0 = time.time()
    M  = Model(args.model)
    nx = ORDER[ORDER.index(il) + ahead]
    W0 = M.t[f"blk.{WEIGHT[nx]}.ffn_gate_inp.weight"]
    ne = W0.shape[0]
    visits = [v for v in ORDER if WEIGHT[v] == WEIGHT[nx]]

    def picks(v, name):
        return mask(topk(M.score(load(f"logits.{v}", *SPANS[name]), v), M.n_used), ne)

    def data(name, freq=None):
        Ps   = [picks(v, name) for v in visits]
        at   = visits.index(nx)
        freq = sum(P.sum(0) for P in Ps).astype(np.float64) if freq is None else freq
        return Ps[at], cold_mask(Ps, freq, at), freq

    Y = load(f"logits.{nx}", *SPANS["train"])
    P, cold, freq = data("train")

    X      = load(f"next.{il}", *SPANS["train"])
    mx     = X.mean(0)
    base   = X @ W0.T
    my     = (Y - base).mean(0)
    D, Dh, nh = ridge(X - mx, Y - base - my)
    r2     = 1 - float(((Y - base - my - (X - mx) @ Dh)[-nh:]**2).mean()/((Y - base - my)[-nh:]**2).mean())
    W, c   = (W0 + D.T).astype(np.float32), (my - mx @ D).astype(np.float32)
    # calibrated on the rows that the matrix did not see
    held   = {"adapter": base[-nh:] + (X[-nh:] - mx) @ Dh + my, "next": base[-nh:]}
    del X, base
    b, e   = SPANS["train"]
    if ahead == 1:
        held["today"] = load(f"log_today.{il}", e - nh, e)
        held["ffn"]   = load(f"log_ffn.{il}", e - nh, e)
    cal    = {n: calibrate(*candidates(M, l, nx, cold[-nh:], P[-nh:])[:2]) for n, l in held.items()}

    out = {}
    q   = {t: gguf.GGMLQuantizationType[t] for t in ("Q8_0", "Q4_0")}
    for name in SPANS:
        if name == "train":
            continue
        Pe, ce, _ = data(name, freq)
        Xe = load(f"next.{il}", *SPANS[name])
        lg = {"today": load(f"log_today.{il}", *SPANS[name])} if ahead == 1 else {}
        lg.update({"next": Xe @ W0.T, "adapter": Xe @ W.T + c})
        for t, qt in q.items():
            lg[f"adapter {t}"] = Xe @ gguf.quants.dequantize(gguf.quants.quantize(W, qt), qt).T + c
        if ahead == 1:
            lg["ffn"] = load(f"log_ffn.{il}", *SPANS[name])
        r = {}
        for n, l in lg.items():
            m, y, rank = candidates(M, l, nx, ce, Pe)
            p = 1/(1 + np.exp(-np.clip(features(m) @ cal[n.split(" ")[0]], -30, 30)))
            r[n] = p.astype(np.float32), y, [(float(y[rank < k].sum()), int((rank < k).sum())) for k in KS]
        out[name] = r, int((Pe & ce).sum()), int(Pe.sum()), len(Pe)
    print(f"layer {il} + {ahead}: {100*r2:.0f}% of the rest explained, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
    return il, out, W, c, cal["adapter"], ahead


def table(R):
    for name in R[0][1]:
        n_cold = sum(r[1][name][1] for r in R)
        print(f"\n== {name}: {R[0][1][name][3]} tokens, {len(R)} layers, {100*n_cold/sum(r[1][name][2] for r in R):.0f}% of the picks are not cached")
        print(f"{'found at vain':14s}" + "".join(f"  {100*v:3.0f}%" for v in VAIN) + " |  p > 0.3: found vain |" + "".join(f" K={k}: found vain |" for k in KS))
        for n in R[0][1][name][0]:
            p  = np.concatenate([r[1][name][0][n][0] for r in R])
            y  = np.concatenate([r[1][name][0][n][1] for r in R])
            o  = np.argsort(-p)
            tp = np.cumsum(y[o], dtype=np.float64)
            vain = 1 - tp/np.arange(1, len(o) + 1)
            row  = [tp[np.nonzero(vain <= v)[0][-1]]/n_cold if (vain <= v).any() else 0 for v in VAIN]
            i    = max(int((p > 0.3).sum()) - 1, 0)
            ks   = np.sum([r[1][name][0][n][2] for r in R], 0)
            print(f"{n:14s}" + "".join(f" {100*x:5.1f}" for x in row) + f" |          {100*tp[i]/n_cold:5.1f} {100*vain[i]:4.0f} |" +
                  "".join(f"      {100*h/n_cold:5.1f} {100*(1 - h/max(t, 1)):4.0f} |" for h, t in ks))


def main():
    ils = [il for il in ORDER if f"next.{il}" in META["tensors"]]
    if args.layers:
        ils = [il for il in ils if str(il) in args.layers.split(",")]
    aheads = [int(a) for a in args.ahead.split(",")]
    jobs   = [(a, il) for a in aheads for il in ils if ORDER.index(il) + a < len(ORDER)]
    with ProcessPoolExecutor(args.j) as ex:
        R = list(ex.map(layer, jobs))
    for a in aheads:
        print(f"\n#### layer L + {a}")
        table([r for r in R if r[5] == a])
    if args.out:
        q = gguf.GGMLQuantizationType[args.type]
        w = gguf.GGUFWriter(args.out, "moe-router-adapter")
        w.add_string("moe_router_adapter.model_arch", Model(args.model).arch)
        w.add_string("moe_router_adapter.input", "next")
        for il, _, W, c, cal, a in R:
            name = f"blk.{il}.moe_next{a if a > 1 else ''}_gate"
            w.add_tensor(f"{name}.weight", gguf.quants.quantize(W, q), raw_dtype=q)
            w.add_tensor(f"{name}.bias", c)
            w.add_tensor(f"{name}.cal", cal.astype(np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        print(f"\nwrote {args.out}: {os.path.getsize(args.out)/2**20:.1f} MiB")


if __name__ == "__main__":
    main()
