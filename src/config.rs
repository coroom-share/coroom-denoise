use crate::Variant;

pub const N_FFT: usize = 1024;
pub const BINS: usize = 512;
pub const F1: usize = 128;
pub const STRIDE: usize = 4;
pub const PRE_K: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub hop: usize,
    pub c1: usize,
    pub enc_blocks: usize,
    pub c2: usize,
    pub f2: usize,
    pub rf_blocks: usize,
    pub heads: usize,
    pub head_dim: usize,
}

impl Config {
    pub fn of(variant: Variant) -> Config {
        match variant {
            Variant::Medium => Config {
                hop: 320,
                c1: 96,
                enc_blocks: 3,
                c2: 72,
                f2: 72,
                rf_blocks: 4,
                heads: 4,
                head_dim: 18,
            },
            Variant::Large => Config {
                hop: 200,
                c1: 128,
                enc_blocks: 4,
                c2: 96,
                f2: 96,
                rf_blocks: 5,
                heads: 4,
                head_dim: 24,
            },
        }
    }

    pub fn hd_pad_k(&self) -> usize {
        self.head_dim.div_ceil(4) * 4
    }

    pub fn hd_pad_v(&self) -> usize {
        self.head_dim.div_ceil(8) * 8
    }
}
