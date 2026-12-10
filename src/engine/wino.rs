use crate::kernels::Kern;
use crate::kernels::V16;
use crate::model::Wino;
use crate::vec8::{F8, c32, c32m};
use crate::vec16::{p16, p16m, silu16};

pub struct WinoBuf {
    dq: Vec<i8>,
    u: Vec<i32>,
    cs: Vec<f32>,
}

impl WinoBuf {
    pub fn new(freq: usize, c: usize) -> WinoBuf {
        WinoBuf {
            dq: vec![0; 2 * freq * c],
            u: vec![0; 2 * freq * c],
            cs: vec![0.0; 4 * c],
        }
    }
}

const ZERO: [f32; 256] = [0.0; 256];

#[inline(always)]
fn rows(inp: &[f32], freq: usize, c: usize, t: usize) -> [&[f32]; 4] {
    let row = |r: usize| &inp[r * c..(r + 1) * c];
    let z = &ZERO[..c];
    [
        if t > 0 { row(2 * t - 1) } else { z },
        row(2 * t),
        row(2 * t + 1),
        if 2 * t + 2 < freq { row(2 * t + 2) } else { z },
    ]
}

#[inline(always)]
fn ch8(x: &[f32]) -> F8 {
    x.try_into().unwrap_or_else(|_| unreachable!())
}

#[inline(always)]
fn each_tap<K: Kern>(k: K, r: [&[f32]; 4], mut f: impl FnMut([F8; 4])) {
    let it = r[0].as_chunks::<8>().0.iter().zip(r[1].as_chunks::<8>().0);
    let it = it.zip(r[2].as_chunks::<8>().0.iter().zip(r[3].as_chunks::<8>().0));
    for ((v0, v1), (v2, v3)) in it {
        let (v0, v1, v2, v3) = (ch8(v0), ch8(v1), ch8(v2), ch8(v3));
        f([
            k.sub8(v0, v2),
            k.add8(v1, v2),
            k.sub8(v2, v1),
            k.sub8(v1, v3),
        ]);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn wino<K: Kern>(
    k: K,
    w: &Wino,
    inp: &[f32],
    out: &mut [f32],
    skip: Option<&mut [u16]>,
    freq: usize,
    c: usize,
    b: &mut WinoBuf,
) {
    assert!(c.is_multiple_of(32));
    let nt = freq / 2;
    let plane = nt * c;
    let mut lanes = [[0.0f32; 8]; 4];
    for t in 0..nt {
        each_tap(
            k,
            rows(inp, freq, c, t),
            #[inline(always)]
            |d| {
                for i in 0..4 {
                    lanes[i] = k.max8(lanes[i], d[i].map(f32::abs));
                }
            },
        );
    }
    let mx: [f32; 4] = std::array::from_fn(|i| reduce(lanes[i]));
    let mut inv = [0.0f32; 4];
    for i in 0..4 {
        let m = if mx[i] == 0.0 { 1.0 } else { mx[i] };
        let qs = m / 127.0;
        inv[i] = 127.0 / m;
        for (n, s) in w.parts[i].scales.iter().enumerate() {
            b.cs[i * c + n] = qs * s;
        }
    }
    let (p01, p23) = b.dq[..4 * plane].split_at_mut(2 * plane);
    let (p0, p1) = p01.split_at_mut(plane);
    let (p2, p3) = p23.split_at_mut(plane);
    let it = p0.chunks_exact_mut(c).zip(p1.chunks_exact_mut(c));
    let it = it.zip(p2.chunks_exact_mut(c).zip(p3.chunks_exact_mut(c)));
    for (t, ((d0, d1), (d2, d3))) in it.enumerate() {
        let r = rows(inp, freq, c, t);
        let it = c32(r[0])
            .iter()
            .zip(c32(r[1]))
            .zip(c32(r[2]).iter().zip(c32(r[3])));
        let ot = c32m(d0)
            .iter_mut()
            .zip(c32m(d1))
            .zip(c32m(d2).iter_mut().zip(c32m(d3)));
        for (((v0, v1), (v2, v3)), ((o0, o1), (o2, o3))) in it.zip(ot) {
            let q = |t: [F8; 4], i: usize| k.q32(t.map(|x| k.mul8(x, [inv[i]; 8])), -127);
            *o0 = q(std::array::from_fn(|j| k.sub8(v0[j], v2[j])), 0);
            *o1 = q(std::array::from_fn(|j| k.add8(v1[j], v2[j])), 1);
            *o2 = q(std::array::from_fn(|j| k.sub8(v2[j], v1[j])), 2);
            *o3 = q(std::array::from_fn(|j| k.sub8(v1[j], v3[j])), 3);
        }
    }
    for i in 0..4 {
        let dq = &b.dq[i * plane..(i + 1) * plane];
        k.gemm(
            dq,
            nt,
            c,
            &w.parts[i].w,
            c,
            &mut b.u[i * plane..(i + 1) * plane],
        );
    }
    let (cs, u) = (&b.cs, &b.u);
    let (s0, s1, s2, s3) = (
        &cs[..c],
        &cs[c..2 * c],
        &cs[2 * c..3 * c],
        &cs[3 * c..4 * c],
    );
    let bias = &w.bias[..c];
    let mut skip = skip;
    let (s0, s1, s2, s3, bias) = (p16(s0).0, p16(s1).0, p16(s2).0, p16(s3).0, p16(bias).0);
    let ng = |x: V16| -> V16 { x.map(|h| h.map(|v| -v)) };
    for t in 0..nt {
        let row = |i: usize| p16(&u[i * plane + t * c..i * plane + (t + 1) * c]).0;
        let (oe, oo) = out[2 * t * c..(2 * t + 2) * c].split_at_mut(c);
        let it = row(0).iter().zip(row(1)).zip(row(2).iter().zip(row(3)));
        let it = it.zip(s0.iter().zip(s1)).zip(s2.iter().zip(s3)).zip(bias);
        let it = it.zip(p16m(oe).0.iter_mut().zip(p16m(oo).0.iter_mut()));
        for ((((((u0, u1), (u2, u3)), (c0, c1)), (c2, c3)), bb), (de, dd)) in it {
            let (a0, a1, a2, a3) = (k.i2f16(*u0), k.i2f16(*u1), k.i2f16(*u2), k.i2f16(*u3));
            let m1 = k.mul16(a1, *c1);
            let ye = k.add16(k.fma16(a0, *c0, m1), k.fma16(a2, *c2, *bb));
            let yo = k.add16(k.fma16(ng(a3), *c3, k.fma16(ng(a2), *c2, m1)), *bb);
            (*de, *dd) = (silu16(k, ye), silu16(k, yo));
        }
        if let Some(sk) = skip.as_deref_mut() {
            let (he, ho) = sk[2 * t * c..(2 * t + 2) * c].split_at_mut(c);
            for (src, dst) in [(&*oe, he), (&*oo, ho)] {
                for (x, h) in p16(src).0.iter().zip(p16m(dst).0.iter_mut()) {
                    *h = k.f2h16(*x);
                }
            }
        }
    }
}

#[inline(always)]
fn reduce(v: F8) -> f32 {
    v.iter().fold(0.0, |a, &x| if a > x { a } else { x })
}
