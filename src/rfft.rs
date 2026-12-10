use crate::fft::{Fft, HALF, cmul_wide};

impl Fft {
    #[inline(always)]
    pub fn forward(&mut self, input: &[f32], out_re: &mut [f32], out_im: &mut [f32]) {
        for k in 0..HALF {
            self.wr[k] = input[2 * k];
            self.wi[k] = input[2 * k + 1];
        }
        self.complex(false);
        let (zr, zi) = (&self.zr, &self.zi);
        out_re[0] = zr[0] + zi[0];
        out_im[0] = 0.0;
        for k in 1..HALF {
            let (kr, ki, nr, ni) = (zr[k], zi[k], zr[HALF - k], zi[HALF - k]);
            let sum = (0.5 * (kr + nr), 0.5 * (ki - ni));
            let dif = (0.5 * (kr - nr), 0.5 * (ki + ni));
            let d = cmul_wide(dif, (self.rf_re[k], self.rf_im[k]));
            out_re[k] = sum.0 + d.1;
            out_im[k] = sum.1 - d.0;
        }
    }

    #[inline(always)]
    pub fn inverse(&mut self, in_re: &[f32], in_im: &[f32], nyq: f32, out: &mut [f32], wide: bool) {
        self.zr[0] = in_re[0] + nyq;
        self.zi[0] = in_re[0] - nyq;
        for k in 1..HALF {
            let (kr, ki, nr, ni) = (in_re[k], in_im[k], in_re[HALF - k], in_im[HALF - k]);
            let sum = (kr + nr, ki - ni);
            let dif = (kr - nr, ki + ni);
            let tw = (self.rf_re[k], 0.0 - self.rf_im[k]);
            let mut d = cmul_wide(dif, tw);
            if wide && (k == 509 || k == 510) {
                d.1 = dif.1.mul_add(tw.0, dif.0 * tw.1);
            }
            self.zr[k] = sum.0 - d.1;
            self.zi[k] = sum.1 + d.0;
        }
        for v in self.zi.iter_mut() {
            *v = 0.0 - *v;
        }
        self.complex(true);
        for k in 0..HALF {
            out[2 * k] = self.wr[k];
            out[2 * k + 1] = 0.0 - self.wi[k];
        }
    }
}
