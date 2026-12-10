use crate::kernels::Kern;
use crate::kernels::V16;
use crate::math::vmax;
use crate::model::QLayer;
use crate::quant::ActQ;
use crate::vec8::F8;
use crate::vec16::{p16, p16m, silu16};

pub const STORE: u8 = 0;
pub const SILU: u8 = 1;
pub const ACC: u8 = 2;
pub const TRACK: u8 = 3;

pub struct Scratch {
    pub aq: Vec<i8>,
    pub c32: Vec<i32>,
    pub cs: Vec<f32>,
    pub be: Vec<f32>,
}

impl Scratch {
    pub fn new(aq: usize, c32: usize, n: usize) -> Scratch {
        Scratch {
            aq: vec![0; aq],
            c32: vec![0; c32],
            cs: vec![0.0; n],
            be: vec![0.0; n],
        }
    }
}

#[inline(always)]
pub fn prep(l: &QLayer, q: ActQ, cs: &mut [f32], be: &mut [f32], always: bool) -> bool {
    for (c, &s) in cs.iter_mut().zip(&l.scales) {
        *c = s * q.scale;
    }
    if q.zp == 128 && !always {
        return match &l.bias {
            Some(b) => {
                be.copy_from_slice(b);
                true
            }
            None => false,
        };
    }
    let k = (128 - q.zp) as f32;
    for n in 0..l.n {
        let b = l.bias.as_ref().map_or(0.0, |b| b[n]);
        be[n] = (cs[n] * k).mul_add(l.row_sums[n] as f32, b);
    }
    true
}

#[inline(always)]
fn one<K: Kern, const E: u8>(
    k: K,
    c: [[i32; 8]; 2],
    sb: [V16; 2],
    has: bool,
    o: V16,
    lanes: &mut F8,
) -> V16 {
    let v = k.i2f16(c);
    let v = if has {
        k.fma16(v, sb[0], sb[1])
    } else {
        k.mul16(v, sb[0])
    };
    match E {
        SILU => silu16(k, v),
        ACC => k.add16(o, v),
        TRACK => {
            let m = k.max8(*lanes, v[0].map(f32::abs));
            *lanes = k.max8(m, v[1].map(f32::abs));
            v
        }
        _ => v,
    }
}

#[inline(always)]
fn epi<K: Kern, const E: u8>(
    k: K,
    c: &[i32],
    cs: &[f32],
    be: &[f32],
    has: bool,
    out: &mut [f32],
) -> F8 {
    let n = cs.len();
    assert!(n.is_multiple_of(8) && be.len() == n);
    let ((cp, ct), (bp, bt)) = (p16(cs), p16(be));
    let mut lanes = [0.0f32; 8];
    for (c, o) in c.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
        let ((ci, cit), (op, ot)) = (p16(c), p16m(o));
        for (((c, o), s), b) in ci.iter().zip(op).zip(cp).zip(bp) {
            *o = one::<K, E>(k, *c, [*s, *b], has, *o, &mut lanes);
        }
        for (((c, o), s), b) in cit.iter().zip(ot).zip(ct).zip(bt) {
            *o = one::<K, E>(k, [*c; 2], [[*s; 2], [*b; 2]], has, [*o; 2], &mut lanes)[0];
        }
    }
    lanes
}

#[inline(always)]
pub fn run<K: Kern, const E: u8>(
    k: K,
    s: &mut Scratch,
    l: &QLayer,
    q: ActQ,
    m: usize,
    out: &mut [f32],
) -> f32 {
    let n = l.n;
    let has = prep(l, q, &mut s.cs[..n], &mut s.be[..n], false);
    k.gemm(&s.aq[..m * l.k], m, l.k, &l.w, n, &mut s.c32[..m * n]);
    let lanes = epi::<K, E>(
        k,
        &s.c32[..m * n],
        &s.cs[..n],
        &s.be[..n],
        has,
        &mut out[..m * n],
    );
    lanes.iter().fold(0.0, |a, &v| vmax(a, v))
}
