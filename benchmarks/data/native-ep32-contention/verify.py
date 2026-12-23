"""Recompute the NL27T overlap contrasts on CPU from anonymous, ordered tile ranges."""

import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def check(v, s):
    if not v:
        raise ValueError(s)


def ratio(n, d):
    return float(n / d) if d > 0 else np.nan


def pct(a, p=50):
    return np.percentile(a, p) if np.size(a) else np.nan


def sw(j):
    return (j // 56 * 4 + j % 4, j // 4 % 14) if j < 168 else divmod(j, 14)


def load(out):
    src = json.loads((out / "source.json").read_bytes())
    for fn in ("windows.csv", "dw1.csv.gz", "estimates.csv"):
        check(
            hashlib.sha256(
                (out / fn).read_bytes().replace(b"\r\n", b"\n")
                if fn.endswith(".csv")
                else (out / fn).read_bytes()
            ).hexdigest()
            == src["anonymous_sha256"][fn],
            "checksum",
        )
    dims = (7, 4, 32, 32, 8)
    time = np.zeros(dims + (4,), dtype=np.float64)
    keys = np.full(dims[:-1], -1, dtype=np.int64)
    win = np.full(dims[:3] + (8,), np.nan)
    seen = set()
    ns = 0
    book = {}
    shape_table = {}
    with (out / "windows.csv").open(encoding="ascii", newline="") as f:
        c = csv.reader(f)
        next(c)
        for row in c:
            r, i, m, j = map(int, row[:4])
            check(
                m == src["seq"][i] and 0 <= r < 32 and j == src["seq"][:i].count(m) and (r, i) not in seen,
                "frame key",
            )
            seen.add((r, i))
            win[m, j, r] = list(map(float, row[4:]))
        check(len(seen) == len(src["seq"]) * 32, "missing frames")
    with gzip.open(out / "dw1.csv.gz", "rt", encoding="ascii", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            r, i, m, j, g, e = map(int, row[:6])
            b, cols = row[6:8]
            check(
                (r, i) in seen
                and (g, e) == divmod(ns % 256, 8)
                and m == src["seq"][i]
                and j == src["seq"][:i].count(m),
                "range key",
            )
            check(row[8] == "4096", "K")
            ns += 1
            if (g, b) not in book:
                ids = [(a, q) for a in range(8) for q in range((g - 196 * a) % 32, 196, 32)]
                n = 0 if b == "-" else len(b.split("|"))
                check(b == ("|".join(f"{a}:{q}" for a, q in ids[:n]) or "-"), "borrow signature")
                book[g, b] = len(book)
                shape_table[g, b] = [
                    "|".join("%d:%d" % sw(q) for a, q in ids[n:] if a == k) for k in range(8)
                ]
            if e == 0:
                check(keys[m, j, r, g] < 0, "duplicate AIC")
                keys[m, j, r, g] = book[g, b]
            check(
                keys[m, j, r, g] == book[g, b] and shape_table[g, b][e] == cols, "wrong owner, column or K"
            )
            x, y, ov, weighted = map(int, row[9:])
            u = win[m, j, r, 2:4]
            check(
                ov == max(0, min(u[1], y) - max(u[0], x))
                and 0 <= weighted <= 32 * ov
                and (y > x) == bool(cols),
                "interval",
            )
            time[m, j, r, g, e] = x, y, ov, weighted / 32
    check(ns == len(seen) * 256, "range count")
    return src, win / 1000, time / 1000, keys


def draws():
    rnd = np.random.default_rng(271112)
    return (
        rnd.multinomial(4, [0.25] * 4, 3000)[:, :, None]
        * rnd.multinomial(32, [1 / 32] * 32, 3000)[:, None, :]
    ).astype(float)


def CI(n, d, weights):
    ns = np.einsum("ijk,jk->i", weights, n)
    ds = np.einsum("ijk,jk->i", weights, d)
    if not (ds > 0).any():
        return [np.nan, np.nan]
    return np.percentile(ns[ds > 0] / ds[ds > 0], [2.5, 97.5])


def sum2(x):
    return x.sum(axis=(-1, -2))


def paired(win, time, keys, a, c, weights, signed=False):
    A = time[a]
    C = time[c]
    span = A[..., 2] - C[..., 2]
    busy = A[..., 3] - C[..., 3]
    xa = A[..., 1] - A[..., 0]
    xc = C[..., 1] - C[..., 0]
    same = keys[a] == keys[c]
    clean_frames = (C[..., 2] == 0).all(axis=(-2, -1))
    if not signed:
        # Never treat a nonzero-load capture as isolated. Late control anomalies
        # exclude the full rank frame rather than a conveniently selected tile.
        same &= clean_frames[..., None]
    usable = same[..., None] & (xa > 0) & (xc > 0)
    pre = usable & (A[..., 1] <= win[a, ..., 2, None, None]) & (C[..., 1] <= win[c, ..., 2, None, None])
    same_all = same.all(-1)

    # For each core use uncontaminated pre-exposure time of its own matched experts.
    def residual(t, v, prior):
        q = (v * prior).sum(-1)
        factor = (t * prior).sum(-1) / np.where(q > 0, q, 1.0)
        return t - factor[..., None] * v, q > 0

    corrected, has_pre = residual(xa, xc, pre)
    post = usable & (A[..., 0] >= win[a, ..., 3, None, None]) & (span == 0) & has_pre[..., None]
    if signed:
        post &= C[..., 0] >= win[c, ..., 3, None, None]
    if not signed:
        check(clean_frames.any(), f"no clean control mode {c}")
    ok = usable & has_pre[..., None]
    hit = ok & (abs(span) > 1e-9)
    # Direct model uses the net excess time during ranges intersecting U.
    # Signed contrasts use slopes; summing signed exposures would cancel.
    w = span if signed else np.ones_like(span)
    nw = busy if signed else np.ones_like(busy)
    denom = sum2(hit * span * w)
    dwt = sum2(hit * busy * nw)
    numer = sum2(hit * corrected * w)
    raw = sum2(hit * (xa - xc) * w)
    nw_num = sum2(hit * corrected * nw)
    # Two control captures compared at the same target expert mask.
    # Rotate only within same pinned no-overlap control, with a second loan-key check.
    alt = np.roll(xc, 1, axis=0)
    same_alt = keys[c] == np.roll(keys[c], 1, axis=0)
    if not signed:
        same_alt &= np.roll(clean_frames, 1, axis=0)[..., None]
    null_res, ok_null = residual(xc, alt, pre)
    eligible = hit & same_alt[..., None] & ok_null[..., None]
    null_n = sum2(eligible * null_res * w)
    null_d = sum2(eligible * span * w)
    if signed:
        null_d *= 0
        null_n *= 0
    null_all = np.divide(null_n, null_d, out=np.full_like(null_n, np.nan), where=null_d > 0)
    post_n = sum2(corrected * post)
    post_d = sum2(xc * post)
    # Fixed expert set avoids selecting only ranges that grew into the measured
    # exposure window. Expert 0 is an independent pre-window drift correction.
    k = np.arange(8)
    fixed_res, pre0 = residual(xa, xc, pre & (k == 0))
    fixed = usable & pre0[..., None] & (k >= 1)
    fixed_loss = ratio((fixed_res * fixed).sum(), (fixed * span).sum()) if not signed else np.nan
    fixed_raw = ratio(((xa - xc) * usable).sum(), (usable * span).sum()) if not signed else np.nan
    pooled = ratio(numer.sum(), denom.sum())
    lo, hi = CI(numer, denom, weights)
    zn, zx = CI(null_n, null_d, weights)
    reps = [ratio(numer[i].sum(), denom[i].sum()) for i in range(4)]
    strict = ratio(numer[same_all].sum(), denom[same_all].sum())
    neg = ratio(null_n.sum(), null_d.sum())
    result = dict(
        arm=a,
        control=c,
        design="signed_shift" if signed else "vs_clear",
        core_pairs=int(same.sum()),
        matched_rank_pairs=int(same_all.sum()),
        exposed_ranges=int(hit.sum()),
        eligible_cores=int(hit.any(-1).sum()),
        avg_overlap_us=ratio(sum2(A[..., 2] * hit).sum(), hit.any(-1).sum()),
        nominal_loss=pooled,
        p025=lo,
        p975=hi,
        loss_without_drift_correction=ratio(raw.sum(), denom.sum()),
        fixed_experts_1_to_7=fixed_loss,
        all_experts_raw=fixed_raw,
        control_exclusions=int((~clean_frames).sum()) if not signed else 0,
        loss_active_lane=ratio(nw_num.sum(), dwt.sum()),
        loss_all_borrows_match_rank=strict,
        placebo=neg,
        placebo025=zn,
        placebo975=zx,
        placebo_abs_p50=pct(abs(null_all[np.isfinite(null_all)])),
        post_error=ratio(post_n.sum(), post_d.sum()),
        **{"rep" + str(i): v for i, v in enumerate(reps)},
    )
    return result


def main():
    _, windows, timings, keys = load(HERE)
    weights = draws()
    with (HERE / "estimates.csv").open(encoding="ascii", newline="") as handle:
        expectations = list(csv.DictReader(handle))
    pairs = [(1, 3), (5, 3), (2, 4), (6, 4), (1, 5), (2, 6)]
    check([(int(row["arm"]), int(row["control"])) for row in expectations] == pairs, "contrast list")
    contrasts = []
    for (arm, ctrl), expected in zip(pairs, expectations):
        result = paired(windows, timings, keys, arm, ctrl, weights, ctrl in (5, 6))
        for key, value in result.items():
            stored = expected[key]
            if isinstance(value, str):
                check(value == stored, key)
            elif math.isfinite(value):
                check(math.isclose(float(stored), value, abs_tol=1e-7), f"contrast {arm}/{ctrl}, {key}")
            else:
                check(not stored, key)
        contrasts.append(
            {k: result[k] for k in ("arm", "control", "core_pairs", "nominal_loss", "p025", "p975")}
        )
    print(
        json.dumps({"verified": True, "rank_frames": 864, "contrasts": contrasts}, allow_nan=False, indent=2)
    )


if __name__ == "__main__":
    main()
