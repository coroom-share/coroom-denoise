use super::Engine;
use super::attn::AttnBuf;
use super::conv;
use super::gru::GruBuf;
use super::linear::Scratch;
use super::wino::WinoBuf;
use crate::config::{F1, N_FFT};
use crate::model::Model;
use crate::stft::Stft;

impl Engine {
    pub fn new(model: Model) -> Engine {
        let cfg = model.cfg;
        let (c1, c2, f2) = (cfg.c1, cfg.c2, cfg.f2);
        let fc1 = F1 * c1;
        Engine {
            stft: Stft::new(cfg.hop),
            wide: false,
            spec: vec![0.0; N_FFT],
            spec_out: vec![0.0; N_FFT],
            mask: vec![0.0; N_FFT],
            buf_a: vec![0.0; fc1],
            buf_b: vec![0.0; fc1],
            skips: vec![vec![0; fc1]; cfg.enc_blocks + 1],
            lin_t: vec![0.0; (c1 * f2).max(c2 * F1)],
            up_t: vec![0.0; conv::up_tmp(c1)],
            pre_wt: conv::pack_pre(&model.pre_w, c1),
            rf_b: vec![0.0; f2 * c2],
            gru_h: vec![vec![0; f2 * c2]; cfg.rf_blocks],
            h32: vec![0.0; f2 * c2],
            sc: Scratch::new(2 * fc1, fc1.max(f2 * 3 * c2), 3 * c2.max(c1)),
            gb: GruBuf::new(f2, c2),
            ab: AttnBuf::new(&cfg),
            wb: WinoBuf::new(F1, c1),
            model,
        }
    }

    pub fn reset(&mut self) {
        self.stft.reset();
        for h in &mut self.gru_h {
            h.fill(0);
        }
    }
}
