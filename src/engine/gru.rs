use super::linear::Scratch;
use crate::kernels::Kern;
use crate::kernels::V16;
use crate::model::{Gru, QLayer};
use crate::quant::{self, ActQ};
use crate::vec8::{F8, c8, c8m};
use crate::vec16::{sigmoid16, tanh16};

pub struct GruBuf {
    ih: Vec<i32>,
    cs_ih: Vec<f32>,
    be_ih: Vec<f32>,
    cs_hh: Vec<f32>,
    be_hh: Vec<f32>,
}

impl GruBuf {
    pub fn new(f2: usize, d: usize) -> GruBuf {
        GruBuf {
            ih: vec![0; f2 * 3 * d],
            cs_ih: vec![0.0; 3 * d],
            be_ih: vec![0.0; 3 * d],
            cs_hh: vec![0.0; 3 * d],
            be_hh: vec![0.0; 3 * d],
        }
    }
}

#[inline(always)]
fn scales(l: &QLayer, q: ActQ, cs: &mut [f32], be: &mut [f32]) {
    let k = (128 - q.zp) as f32;
    for n in 0..l.n {
        cs[n] = l.scales[n] * q.scale;
        be[n] = (cs[n] * k).mul_add(l.row_sums[n] as f32, 0.0);
    }
}

#[inline(always)]
fn seg(v: &[f32], i: usize, d: usize) -> &[F8] {
    &c8(&v[i * d..(i + 1) * d])[..d / 8]
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn gru<K: Kern>(
    k: K,
    g: &Gru,
    x: &[f32],
    h: &mut [u16],
    h32: &mut [f32],
    f2: usize,
    d: usize,
    sc: &mut Scratch,
    gb: &mut GruBuf,
) {
    let n = f2 * d;
    let d3 = 3 * d;
    let (xq, hq) = sc.aq.split_at_mut(n);
    let qx = quant::dynamic(k, &x[..n], &mut xq[..n]);
    let qh = quant::dynamic_h(k, &h[..n], &mut hq[..n]);
    scales(&g.ih, qx, &mut gb.cs_ih, &mut gb.be_ih);
    scales(&g.hh, qh, &mut gb.cs_hh, &mut gb.be_hh);
    let c = &mut sc.c32[..f2 * d3];
    k.gemm(&xq[..n], f2, d, &g.ih.w, d3, &mut gb.ih);
    k.gemm(&hq[..n], f2, d, &g.hh.w, d3, c);
    let (b_ih, b_hh) = (
        g.ih.bias.as_deref().unwrap_or(&[]),
        g.hh.bias.as_deref().unwrap_or(&[]),
    );
    let (cr0, cr1, cr2) = (
        seg(&gb.cs_hh, 0, d),
        seg(&gb.cs_hh, 1, d),
        seg(&gb.cs_hh, 2, d),
    );
    let (br0, br1, br2) = (
        seg(&gb.be_hh, 0, d),
        seg(&gb.be_hh, 1, d),
        seg(&gb.be_hh, 2, d),
    );
    let (ci0, ci1, ci2) = (
        seg(&gb.cs_ih, 0, d),
        seg(&gb.cs_ih, 1, d),
        seg(&gb.cs_ih, 2, d),
    );
    let (bi0, bi1, bi2) = (
        seg(&gb.be_ih, 0, d),
        seg(&gb.be_ih, 1, d),
        seg(&gb.be_ih, 2, d),
    );
    let (bs0, bs1) = (seg(&g.b_sum, 0, d), seg(&g.b_sum, 1, d));
    let (bi, bh) = (seg(b_ih, 2, d), seg(b_hh, 2, d));
    for r in 0..f2 {
        let ih = &gb.ih[r * d3..(r + 1) * d3];
        let (i0, i1, i2) = (segi(ih, 0, d), segi(ih, 1, d), segi(ih, 2, d));
        let cc = &c[r * d3..(r + 1) * d3];
        let (h0, h1, h2) = (segi(cc, 0, d), segi(cc, 1, d), segi(cc, 2, d));
        let hr = &mut c8m(&mut h[r * d..(r + 1) * d])[..d / 8];
        let out = &mut c8m(&mut h32[r * d..(r + 1) * d])[..d / 8];
        for j in 0..d.div_ceil(16) {
            let hh = |v: &[[i32; 8]], s: &[F8], b: &[F8]| {
                k.fma16(k.i2f16(two(v, j)), two(s, j), two(b, j))
            };
            let gate = |x: V16, y: V16, b: &[F8]| k.add16(k.add16(x, y), two(b, j));
            let (x0, x1) = (hh(i0, ci0, bi0), hh(i1, ci1, bi1));
            let rg = sigmoid16(k, gate(x0, hh(h0, cr0, br0), bs0));
            let zg = sigmoid16(k, gate(x1, hh(h1, cr1, br1), bs1));
            let hn = hh(h2, cr2, br2);
            let (x2, b2, c2) = (hh(i2, ci2, bi2), two(bi, j), two(bh, j));
            let nn = tanh16(k, k.fma16(rg, k.add16(hn, c2), k.add16(x2, b2)));
            let o = k.fma16(zg, k.sub16(k.h2f16(two(hr, j)), nn), nn);
            let hv = k.f2h16(o);
            for (l, (ov, hvl)) in o.iter().zip(hv).enumerate().take(out.len() - 2 * j) {
                (out[2 * j + l], hr[2 * j + l]) = (*ov, hvl);
            }
        }
    }
}

#[inline(always)]
fn two<T: Copy>(s: &[T], j: usize) -> [T; 2] {
    [s[2 * j], *s.get(2 * j + 1).unwrap_or(&s[2 * j])]
}

#[inline(always)]
fn segi(v: &[i32], i: usize, d: usize) -> &[[i32; 8]] {
    &c8(&v[i * d..(i + 1) * d])[..d / 8]
}
