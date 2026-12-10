mod attn;
mod build;
mod conv;
mod gru;
mod linear;
mod wino;

use crate::config::{self, F1};
use crate::kernels::Kern;
use crate::model::Model;
use crate::quant;
use crate::stft::Stft;
use attn::AttnBuf;
use gru::GruBuf;
use linear::{ACC, SILU, STORE, Scratch, run};
use wino::{WinoBuf, wino};

pub struct Engine {
    pub model: Model,
    pub stft: Stft,
    pub wide: bool,
    spec: Vec<f32>,
    spec_out: Vec<f32>,
    mask: Vec<f32>,
    buf_a: Vec<f32>,
    buf_b: Vec<f32>,
    skips: Vec<Vec<u16>>,
    lin_t: Vec<f32>,
    up_t: Vec<f32>,
    pre_wt: Vec<[[f32; 8]; config::PRE_K]>,
    rf_b: Vec<f32>,
    gru_h: Vec<Vec<u16>>,
    h32: Vec<f32>,
    sc: Scratch,
    gb: GruBuf,
    ab: AttnBuf,
    wb: WinoBuf,
}

impl Engine {
    #[inline(always)]
    pub fn frame<K: Kern>(&mut self, k: K, input: &[f32], output: &mut [f32]) {
        let m = &self.model;
        let cfg = m.cfg;
        let (c1, c2, f2) = (cfg.c1, cfg.c2, cfg.f2);
        let sc = &mut self.sc;
        let (buf_a, buf_b, skips) = (&mut self.buf_a, &mut self.buf_b, &mut self.skips);
        k.stage(
            #[inline(always)]
            || self.stft.analyze(input, &mut self.spec),
        );
        k.stage(
            #[inline(always)]
            || conv::pre(k, &self.spec, &self.pre_wt, &m.pre_b, buf_a, c1),
        );
        k.stage(
            #[inline(always)]
            || conv::silu_skip(k, buf_a, &mut skips[0]),
        );
        for (i, w) in m.enc.iter().enumerate() {
            let (src, dst) = if i % 2 == 0 {
                (&*buf_a, &mut *buf_b)
            } else {
                (&*buf_b, &mut *buf_a)
            };
            let skip = Some(&mut skips[i + 1][..]);
            k.stage(
                #[inline(always)]
                || wino(k, w, src, dst, skip, F1, c1, &mut self.wb),
            );
        }
        k.stage(
            #[inline(always)]
            || {
                let q = quant::transposed_h(k, &skips[cfg.enc_blocks], c1, F1, &mut sc.aq);
                run::<K, STORE>(k, sc, &m.rf_pre_lin, q, c1, &mut self.lin_t);
                let q = quant::transposed(k, &self.lin_t, f2, c1, &mut sc.aq);
                run::<K, STORE>(k, sc, &m.rf_pre_conv, q, f2, &mut self.rf_b);
            },
        );
        for (blk, h) in m.rf.iter().zip(self.gru_h.iter_mut()) {
            let (rf_b, h32, gb) = (&mut self.rf_b, &mut self.h32, &mut self.gb);
            k.stage(
                #[inline(always)]
                || gru::gru(k, &blk.gru, rf_b, h, h32, f2, c2, sc, gb),
            );
            k.stage(
                #[inline(always)]
                || {
                    let q = quant::dynamic(k, h32, &mut sc.aq);
                    run::<K, ACC>(k, sc, &blk.rnn_fc, q, f2, rf_b);
                    if let Some(pe) = &blk.pe {
                        for (v, p) in rf_b.iter_mut().zip(pe) {
                            *v += *p;
                        }
                    }
                },
            );
            k.stage(
                #[inline(always)]
                || attn::mhsa(k, blk, rf_b, &cfg, sc, &mut self.ab),
            );
        }
        k.stage(
            #[inline(always)]
            || {
                let q = quant::transposed(k, &self.rf_b, c2, f2, &mut sc.aq);
                run::<K, STORE>(k, sc, &m.rf_post_lin, q, c2, &mut self.lin_t);
                let q = quant::transposed(k, &self.lin_t, F1, c2, &mut sc.aq);
                run::<K, STORE>(k, sc, &m.rf_post_conv, q, F1, buf_a);
            },
        );
        let ne = cfg.enc_blocks;
        for i in 0..ne {
            k.stage(
                #[inline(always)]
                || {
                    let q = quant::concat(k, buf_a, &skips[ne - i], F1, c1, &mut sc.aq);
                    run::<K, SILU>(k, sc, &m.dec_1x1[i], q, F1, buf_b);
                },
            );
            k.stage(
                #[inline(always)]
                || wino(k, &m.dec_3x3[i], buf_b, buf_a, None, F1, c1, &mut self.wb),
            );
        }
        k.stage(
            #[inline(always)]
            || {
                let q = quant::concat(k, buf_a, &skips[0], F1, c1, &mut sc.aq);
                run::<K, SILU>(k, sc, &m.dec_post, q, F1, buf_b);
            },
        );
        k.stage(
            #[inline(always)]
            || {
                conv::up(
                    k,
                    buf_b,
                    &m.up_w,
                    &m.up_b,
                    &mut self.mask,
                    c1,
                    &mut self.up_t,
                )
            },
        );
        k.stage(
            #[inline(always)]
            || {
                conv::mask(&self.spec, &self.mask, &mut self.spec_out);
                self.stft.synthesize(&self.spec_out, output, self.wide);
            },
        );
    }
}
