use crate::kernels::Kern;
use crate::vec8::{F8, apply4, c8, q127x8, reduce, sat8x8};

#[derive(Clone, Copy, Debug)]
pub struct ActQ {
    pub scale: f32,
    pub zp: i32,
}

#[inline(always)]
pub fn pick(vmin: f32, vmax: f32) -> ActQ {
    let lo = if vmin > 0.0 { 0.0 } else { vmin };
    let hi = if vmax < 0.0 { 0.0 } else { vmax };
    let mut span = hi - lo;
    if span < 1e-12 {
        span = 1e-12;
    }
    let scale = span / 255.0;
    let zp = ((-lo / scale).round() as i32).clamp(0, 255);
    ActQ { scale, zp }
}

#[inline(always)]
fn scan<K: Kern, T: Copy>(k: K, p: &[T], first: f32, conv: impl Fn([T; 8]) -> F8) -> (f32, f32) {
    let (mut lo, mut hi) = ([[first; 8]; 4], [[first; 8]; 4]);
    let (c4, rest) = c8(p).as_chunks::<4>();
    for s in c4 {
        for ((l, h), v) in lo.iter_mut().zip(hi.iter_mut()).zip(s) {
            let v = conv(*v);
            (*l, *h) = (k.min8(*l, v), k.max8(*h, v));
        }
    }
    let r = &p[(p.len() / 8) * 8..];
    let tail = (!r.is_empty()).then(|| std::array::from_fn(|i| r[i.min(r.len() - 1)]));
    for v in rest.iter().chain(tail.as_ref()) {
        let v = conv(*v);
        (lo[0], hi[0]) = (k.min8(lo[0], v), k.max8(hi[0], v));
    }
    let l = k.min8(k.min8(lo[0], lo[1]), k.min8(lo[2], lo[3]));
    let h = k.max8(k.max8(hi[0], hi[1]), k.max8(hi[2], hi[3]));
    reduce(l, h)
}

#[inline(always)]
pub fn min_max<K: Kern>(k: K, p: &[f32]) -> (f32, f32) {
    scan(k, p, p[0], |v| v)
}

#[inline(always)]
pub fn min_max_h<K: Kern>(k: K, p: &[u16]) -> (f32, f32) {
    let first = k.h2f8([p[0]; 8])[0];
    scan(k, p, first, |v| k.h2f8(v))
}

#[inline(always)]
pub fn quant<K: Kern>(k: K, p: &[f32], out: &mut [i8], inv: f32, zp_off: i32) {
    let zof = zp_off as f32;
    let f = |v: F8| k.fma8(v, [inv; 8], [zof; 8]);
    apply4(
        p,
        out,
        #[inline(always)]
        |v| k.q32(v.map(f), -127),
        #[inline(always)]
        |v| q127x8(k, f(v)),
    );
}

#[inline(always)]
pub fn quant_h<K: Kern>(k: K, p: &[u16], out: &mut [i8], inv: f32, zp_off: i32) {
    let zof = zp_off as f32;
    let f = |v: [u16; 8]| k.fma8(k.h2f8(v), [inv; 8], [zof; 8]);
    apply4(
        p,
        out,
        #[inline(always)]
        |v| k.q32(v.map(f), -128),
        #[inline(always)]
        |v| sat8x8(k, f(v)),
    );
}

#[inline(always)]
pub fn dynamic<K: Kern>(k: K, p: &[f32], out: &mut [i8]) -> ActQ {
    let (lo, hi) = min_max(k, p);
    let q = pick(lo, hi);
    quant(k, p, out, 1.0 / q.scale, q.zp - 128);
    q
}

#[inline(always)]
pub fn dynamic_h<K: Kern>(k: K, p: &[u16], out: &mut [i8]) -> ActQ {
    let (lo, hi) = min_max_h(k, p);
    let q = pick(lo, hi);
    quant_h(k, p, out, 1.0 / q.scale, q.zp - 128);
    q
}

#[inline(always)]
fn scatter<T: Copy + Default, K: Kern>(
    k: K,
    a: &[T],
    m: usize,
    kd: usize,
    out: &mut [i8],
    q: ActQ,
    conv: impl Fn([T; 8]) -> F8,
) {
    assert!(m.is_multiple_of(8) && kd.is_multiple_of(8));
    let (inv, zof) = (1.0 / q.scale, (q.zp - 128) as f32);
    for (kb, rows) in a[..m * kd].chunks_exact(8 * m).enumerate() {
        for cb in 0..m / 8 {
            let mut t = [0u64; 8];
            for (tr, row) in t.iter_mut().zip(rows.chunks_exact(m)) {
                let v = k.fma8(conv(c8(row)[cb]), [inv; 8], [zof; 8]);
                *tr = u64::from_le_bytes(q127x8(k, v).map(|b| b as u8));
            }
            let t = transpose8(t);
            let dst = out[cb * 8 * kd..(cb + 1) * 8 * kd].chunks_exact_mut(kd);
            for (o, w) in dst.zip(t) {
                o[kb * 8..kb * 8 + 8].copy_from_slice(&w.to_le_bytes().map(|b| b as i8));
            }
        }
    }
}

#[inline(always)]
fn swap(t: &mut [u64; 8], pairs: [usize; 4], d: usize, s: u32, m: u64) {
    for r in pairs {
        let (a, b) = (t[r], t[r + d]);
        t[r] = (a & m) | ((b & m) << s);
        t[r + d] = ((a >> s) & m) | (b & !m);
    }
}

#[inline(always)]
fn transpose8(mut t: [u64; 8]) -> [u64; 8] {
    swap(&mut t, [0, 1, 2, 3], 4, 32, 0x0000_0000_FFFF_FFFF);
    swap(&mut t, [0, 1, 4, 5], 2, 16, 0x0000_FFFF_0000_FFFF);
    swap(&mut t, [0, 2, 4, 6], 1, 8, 0x00FF_00FF_00FF_00FF);
    t
}

#[inline(always)]
pub fn transposed<K: Kern>(k: K, a: &[f32], m: usize, kd: usize, out: &mut [i8]) -> ActQ {
    let (lo, hi) = min_max(k, &a[..m * kd]);
    let q = pick(lo, hi);
    scatter(
        k,
        a,
        m,
        kd,
        out,
        q,
        #[inline(always)]
        |v| v,
    );
    q
}

#[inline(always)]
pub fn transposed_h<K: Kern>(k: K, a: &[u16], m: usize, kd: usize, out: &mut [i8]) -> ActQ {
    let (lo, hi) = min_max_h(k, &a[..m * kd]);
    let q = pick(lo, hi);
    scatter(
        k,
        a,
        m,
        kd,
        out,
        q,
        #[inline(always)]
        |v| k.h2f8(v),
    );
    q
}

#[inline(always)]
pub fn concat<K: Kern>(k: K, a: &[f32], b: &[u16], m: usize, kh: usize, out: &mut [i8]) -> ActQ {
    let (la, ha) = min_max(k, &a[..m * kh]);
    let (lb, hb) = min_max_h(k, &b[..m * kh]);
    let lo = if la < lb { la } else { lb };
    let hi = if ha > hb { ha } else { hb };
    let q = pick(lo, hi);
    let inv = 1.0 / q.scale;
    for r in 0..m {
        let dst = &mut out[r * 2 * kh..(r + 1) * 2 * kh];
        let (da, db) = dst.split_at_mut(kh);
        quant(k, &a[r * kh..(r + 1) * kh], da, inv, q.zp - 128);
        quant_h(k, &b[r * kh..(r + 1) * kh], db, inv, q.zp - 128);
    }
    q
}
