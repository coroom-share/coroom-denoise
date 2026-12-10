use super::linear::{ACC, Scratch, TRACK, run};
use crate::config::Config;
use crate::kernels::Kern;
use crate::model::RfBlock;
use crate::quant;
use crate::vec8::{F8, apply4, fast_exp8, i2f, sat8x8};
use crate::vec16::{exp16, p16, p16m, s16};

pub struct AttnBuf {
    qkv: Vec<f32>,
    qkv_q: Vec<i8>,
    qp: Vec<i8>,
    kp: Vec<i8>,
    vp: Vec<i8>,
    scores: Vec<i32>,
    sq: Vec<i8>,
    erow: Vec<f32>,
    comb: Vec<f32>,
    sv: Vec<i32>,
    attn: Vec<f32>,
}

impl AttnBuf {
    pub fn new(cfg: &Config) -> AttnBuf {
        let (f2, c2) = (cfg.f2, cfg.c2);
        AttnBuf {
            qkv: vec![0.0; f2 * 3 * c2],
            qkv_q: vec![0; f2 * 3 * c2],
            qp: vec![0; f2 * cfg.hd_pad_k()],
            kp: vec![0; f2 * cfg.hd_pad_k()],
            vp: vec![0; cfg.hd_pad_v() * f2],
            scores: vec![0; f2 * f2],
            sq: vec![0; f2 * f2],
            erow: vec![0.0; f2 * f2],
            comb: vec![0.0; f2],
            sv: vec![0; f2 * cfg.hd_pad_v()],
            attn: vec![0.0; f2 * c2],
        }
    }
}

#[inline(always)]
fn fin(lanes: F8, inv_s: f32) -> f32 {
    let v: [f32; 4] = std::array::from_fn(|i| lanes[i] + lanes[i + 4]);
    let sum = ((v[0] + v[1]) + (v[2] + v[3])) + 0.0;
    (1.0 / sum) * inv_s
}

#[inline(always)]
fn softmax<K: Kern>(k: K, s: &[i32], e: &mut [f32], comb: &mut [f32], o: &mut [i8], sc: [f32; 2]) {
    let f2 = comb.len();
    let rows = s.chunks_exact(f2).zip(e.chunks_exact_mut(f2));
    for ((sr, er), cm) in rows.zip(comb.iter_mut()) {
        let mut l = [0.0f32; 8];
        let ((sp, st), (ep, et)) = (p16(sr), p16m(er));
        for (a, x) in sp.iter().zip(ep) {
            let e = exp16(k, k.mul16(k.i2f16(*a), s16(sc[0])));
            *x = e;
            l = k.add8(k.add8(l, e[0]), e[1]);
        }
        for (a, x) in st.iter().zip(et) {
            let ea = fast_exp8(k, k.mul8(i2f(*a), [sc[0]; 8]));
            *x = ea;
            l = k.add8(l, ea);
        }
        *cm = fin(l, sc[1]);
    }
    let rows = e.chunks_exact(f2).zip(o.chunks_exact_mut(f2));
    for ((er, or), &c) in rows.zip(comb.iter()) {
        let f = |v: F8| k.mul8(v, [c; 8]);
        apply4(
            er,
            or,
            #[inline(always)]
            |v| k.q32(v.map(f), -128),
            #[inline(always)]
            |v| sat8x8(k, f(v)),
        );
    }
}

#[inline(always)]
fn take<const N: usize>(r: &[i8], at: usize) -> [i8; N] {
    match r.get(at..at + N) {
        Some(s) => s.try_into().unwrap_or_else(|_| unreachable!()),
        None => std::array::from_fn(|i| r.get(at + i).copied().unwrap_or(0)),
    }
}

#[inline(always)]
pub fn mhsa<K: Kern>(
    k: K,
    blk: &RfBlock,
    rf_b: &mut [f32],
    cfg: &Config,
    sc: &mut Scratch,
    ab: &mut AttnBuf,
) {
    let (f2, c2, hd) = (cfg.f2, cfg.c2, cfg.head_dim);
    assert!(f2.is_multiple_of(8));
    let (hdk, hdv, c3) = (cfg.hd_pad_k(), cfg.hd_pad_v(), 3 * c2);
    let q = quant::dynamic(k, &rf_b[..f2 * c2], &mut sc.aq);
    let mx = run::<K, TRACK>(k, sc, &blk.qkv, q, f2, &mut ab.qkv);
    let qkv_scale = (if mx == 0.0 { 1.0 } else { mx }) / 127.0;
    quant::quant(k, &ab.qkv, &mut ab.qkv_q, 1.0 / qkv_scale, 0);
    let s_scale = 1.0f32 / 127.0;
    let qk_cs = qkv_scale * qkv_scale * (1.0 / (hd as f32).sqrt());
    let inv_s = 1.0 / s_scale;
    let sv_cs = s_scale * qkv_scale;
    for h in 0..cfg.heads {
        let kg = hdk / 4;
        let head = |m: usize| &ab.qkv_q[m * c3 + h * 3 * hd..m * c3 + (h + 1) * 3 * hd];
        let rows = ab.qkv_q.chunks_exact(c3).zip(ab.qp.chunks_exact_mut(hdk));
        for (m, (row, qb)) in rows.enumerate() {
            let (rq, rk) = (&row[h * 3 * hd..][..hd], &row[h * 3 * hd + hd..][..hd]);
            let kb = &mut ab.kp[(m / 8) * kg * 32 + (m % 8) * 4..];
            for (g, (qd, kd)) in qb
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(kb.chunks_mut(32))
                .enumerate()
            {
                qd.copy_from_slice(&take::<4>(rq, g * 4));
                kd[..4].copy_from_slice(&take::<4>(rk, g * 4));
            }
        }
        for m4 in 0..f2 / 4 {
            let rv: [&[i8]; 4] = std::array::from_fn(|r| &head(4 * m4 + r)[2 * hd..]);
            for d8 in 0..hdv / 8 {
                let blk: [[i8; 8]; 4] = std::array::from_fn(|r| take::<8>(rv[r], d8 * 8));
                let at = d8 * f2 * 8 + m4 * 32;
                let dst: &mut [i8; 32] = (&mut ab.vp[at..at + 32])
                    .try_into()
                    .unwrap_or_else(|_| unreachable!());
                *dst = std::array::from_fn(|i| blk[i % 4][i / 4]);
            }
        }
        k.gemm(&ab.qp, f2, hdk, &ab.kp, f2, &mut ab.scores);
        softmax(
            k,
            &ab.scores,
            &mut ab.erow,
            &mut ab.comb,
            &mut ab.sq,
            [qk_cs, inv_s],
        );
        k.gemm(&ab.sq, f2, f2, &ab.vp, hdv, &mut ab.sv);
        for (dst, src) in ab.attn.chunks_exact_mut(c2).zip(ab.sv.chunks_exact(hdv)) {
            for (o, &v) in dst[h * hd..(h + 1) * hd].iter_mut().zip(&src[..hd]) {
                *o = v as f32 * sv_cs;
            }
        }
    }
    let q = quant::dynamic(k, &ab.attn, &mut sc.aq);
    run::<K, ACC>(k, sc, &blk.attn_fc, q, f2, rf_b);
}
