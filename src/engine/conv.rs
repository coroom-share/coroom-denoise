use crate::config::{BINS, F1, PRE_K, STRIDE};

use crate::kernels::Kern;
use crate::vec8::{F8, apply, apply_mut, c8, c8m, silu8};

pub fn pack_pre(w: &[f32], c1: usize) -> Vec<[F8; PRE_K]> {
    (0..c1 / 8)
        .map(|n| std::array::from_fn(|kk| std::array::from_fn(|l| w[kk * c1 + n * 8 + l])))
        .collect()
}

#[inline(always)]
pub fn pre<K: Kern>(
    k: K,
    spec: &[f32],
    w: &[[F8; PRE_K]],
    bias: &[f32],
    out: &mut [f32],
    c1: usize,
) {
    for f in 0..F1 {
        let mut row = [0.0f32; PRE_K];
        for i in 0..2 * STRIDE {
            let (ch, phase) = (i % 2, i / 2);
            for j in 0..2 {
                let idx = (STRIDE * (f + j) + phase) as isize - 2;
                row[i * 2 + j] = if (0..BINS as isize).contains(&idx) {
                    spec[ch * BINS + idx as usize]
                } else {
                    0.0
                };
            }
        }
        let o = c8m(&mut out[f * c1..(f + 1) * c1]);
        for ((acc, b), wn) in o.iter_mut().zip(c8(&bias[..c1])).zip(w) {
            let mut v = *b;
            for (&a, wk) in row.iter().zip(wn) {
                v = k.fma8([a; 8], *wk, v);
            }
            *acc = v;
        }
    }
}

#[inline(always)]
pub fn silu_skip<K: Kern>(k: K, buf: &mut [f32], skip: &mut [u16]) {
    apply_mut(
        buf,
        #[inline(always)]
        |v| silu8(k, v),
    );
    apply(
        buf,
        skip,
        #[inline(always)]
        |v| k.f2h8(v),
    );
}

const XS: usize = (F1 + 1).div_ceil(8) * 8 + 8;
const CP: usize = XS - 8;

pub fn up_tmp(c1: usize) -> usize {
    c1 * XS + 8 * CP
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn up<K: Kern>(
    k: K,
    inp: &[f32],
    w: &[f32],
    bias: &[f32],
    out: &mut [f32],
    c1: usize,
    t: &mut [f32],
) {
    let (xt, acc) = t.split_at_mut(c1 * XS);
    for (i, x) in xt.as_chunks_mut::<XS>().0.iter_mut().enumerate() {
        x.fill(0.0);
        for (f, v) in x[1..F1 + 1].iter_mut().enumerate() {
            *v = inp[f * c1 + i];
        }
    }
    for f0 in (0..CP).step_by(8) {
        let mut a: [[F8; 4]; 2] = std::array::from_fn(|o| [[bias[o]; 8]; 4]);
        for (x, ww) in xt.as_chunks::<XS>().0.iter().zip(w.as_chunks::<16>().0) {
            let xl: F8 = x[f0..f0 + 8].try_into().unwrap_or_else(|_| unreachable!());
            let xh: F8 = x[f0 + 1..f0 + 9]
                .try_into()
                .unwrap_or_else(|_| unreachable!());
            for (ao, wo) in a.iter_mut().zip(ww.as_chunks::<8>().0) {
                for (r, ar) in ao.iter_mut().enumerate() {
                    *ar = k.add8(*ar, k.mul8([wo[r + STRIDE]; 8], xl));
                    *ar = k.add8(*ar, k.mul8([wo[r]; 8], xh));
                }
            }
        }
        for (o, ao) in a.iter().enumerate() {
            for (r, ar) in ao.iter().enumerate() {
                acc[(o * 4 + r) * CP + f0..][..8].copy_from_slice(ar);
            }
        }
    }
    for o in 0..2 {
        for p in 0..BINS {
            let (f, r) = ((p + 2) / STRIDE, (p + 2) % STRIDE);
            out[o * BINS + p] = acc[(o * 4 + r) * CP + f];
        }
    }
}

#[inline(always)]
pub fn mask(spec: &[f32], m: &[f32], out: &mut [f32]) {
    for f in 0..BINS {
        let (sr, si, mr, mi) = (spec[f], spec[BINS + f], m[f], m[BINS + f]);
        out[f] = sr.mul_add(mr, -(si * mi));
        out[BINS + f] = sr.mul_add(mi, si * mr);
    }
}
