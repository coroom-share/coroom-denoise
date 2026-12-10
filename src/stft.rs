use crate::config::{BINS, N_FFT};
use crate::fft::Fft;
use crate::math::{exp2, log2, vmax};
use std::f64::consts::PI;

const HALF_IN: f32 = 0.5 * (0.3 - 1.0);
const HALF_OUT: f32 = 0.5 * (1.0 / 0.3 - 1.0);

pub struct Stft {
    pub fft: Fft,
    hop: usize,
    win: Vec<f32>,
    win_out: Vec<f32>,
    cache_in: Vec<f32>,
    cache_out: Vec<f32>,
    buf: Vec<f32>,
    re: Vec<f32>,
    im: Vec<f32>,
}

impl Stft {
    pub fn new(hop: usize) -> Stft {
        let win: Vec<f32> = (0..N_FFT)
            .map(|n| {
                let c = (2.0 * PI * n as f64 / N_FFT as f64).cos();
                (-0.5f64).mul_add(c, 0.5) as f32
            })
            .collect();
        let k = N_FFT.div_ceil(hop);
        let mut fold = vec![0.0f32; 4 * N_FFT];
        for f in 0..2 * k - 1 {
            for n in 0..N_FFT {
                fold[f * hop + n] = win[n].mul_add(win[n], fold[f * hop + n]);
            }
        }
        let start = (k - 1) * hop;
        let inv_n = 1.0f32 / N_FFT as f32;
        let win_out = (0..N_FFT)
            .map(|n| (win[n] / fold[start + n]) * inv_n)
            .collect();
        let cl = N_FFT - hop;
        Stft {
            fft: Fft::new(),
            hop,
            win,
            win_out,
            cache_in: vec![0.0; cl],
            cache_out: vec![0.0; cl],
            buf: vec![0.0; N_FFT],
            re: vec![0.0; BINS + 1],
            im: vec![0.0; BINS + 1],
        }
    }

    pub fn reset(&mut self) {
        self.cache_in.fill(0.0);
        self.cache_out.fill(0.0);
    }

    #[inline(always)]
    pub fn analyze(&mut self, input: &[f32], spec: &mut [f32]) {
        let cl = N_FFT - self.hop;
        self.buf[..cl].copy_from_slice(&self.cache_in);
        self.buf[cl..].copy_from_slice(&input[..self.hop]);
        self.cache_in
            .copy_from_slice(&self.buf[self.hop..self.hop + cl]);
        for (b, w) in self.buf.iter_mut().zip(&self.win) {
            *b *= *w;
        }
        self.fft.forward(&self.buf, &mut self.re, &mut self.im);
        let (sr, si) = spec.split_at_mut(BINS);
        for f in 0..BINS {
            let (re, im) = (self.re[f], self.im[f]);
            let mag = re.mul_add(re, im * im);
            let factor = exp2(HALF_IN * log2(vmax(mag, 1e-10)));
            sr[f] = re * factor;
            si[f] = im * factor;
        }
    }

    #[inline(always)]
    pub fn synthesize(&mut self, spec: &[f32], output: &mut [f32], wide: bool) {
        let (sr, si) = spec.split_at(BINS);
        for f in 0..BINS {
            let (re, im) = (sr[f], si[f]);
            let mag = re.mul_add(re, im * im);
            let factor = exp2(HALF_OUT * log2(vmax(mag, 1e-20)));
            let factor = if mag >= 1e-20 { factor } else { 0.0 };
            self.re[f] = re * factor;
            self.im[f] = im * factor;
        }
        self.fft
            .inverse(&self.re, &self.im, 0.0, &mut self.buf, wide);
        let cl = N_FFT - self.hop;
        for n in 0..N_FFT {
            self.buf[n] = if n < cl {
                self.buf[n].mul_add(self.win_out[n], self.cache_out[n])
            } else {
                self.buf[n] * self.win_out[n]
            };
        }
        output[..self.hop].copy_from_slice(&self.buf[..self.hop]);
        self.cache_out.copy_from_slice(&self.buf[self.hop..]);
    }
}
