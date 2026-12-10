use std::f64::consts::PI;

pub const HALF: usize = 512;
const Q: usize = HALF / 4;

type C = (f32, f32);

pub struct Fft {
    r4_re: Vec<f32>,
    r4_im: Vec<f32>,
    r4_off: [usize; 4],
    r2_re: Vec<f32>,
    r2_im: Vec<f32>,
    pub rf_re: Vec<f32>,
    pub rf_im: Vec<f32>,
    bufs: [Vec<f32>; 4],
    pub zr: Vec<f32>,
    pub zi: Vec<f32>,
    pub wr: Vec<f32>,
    pub wi: Vec<f32>,
}

fn angle(num: f64, den: f64) -> (f32, f32) {
    let a = -2.0 * PI * num / den;
    let (c, s) = crate::trig::cos_sin(a);
    (c as f32, s as f32)
}

#[inline(always)]
pub fn cmul_wide(a: C, b: C) -> C {
    (a.0.mul_add(b.0, -(a.1 * b.1)), a.0.mul_add(b.1, a.1 * b.0))
}

#[inline(always)]
fn cmul_narrow(a: C, b: C) -> C {
    ((-a.1).mul_add(b.1, a.0 * b.0), a.1.mul_add(b.0, a.0 * b.1))
}

#[inline(always)]
fn bfly(a0: C, b1: C, b2: C, b3: C) -> [C; 4] {
    let t0 = (a0.0 + b2.0, a0.1 + b2.1);
    let t1 = (a0.0 - b2.0, a0.1 - b2.1);
    let t2 = (b1.0 + b3.0, b1.1 + b3.1);
    let t3 = (b1.0 - b3.0, b1.1 - b3.1);
    [
        (t0.0 + t2.0, t0.1 + t2.1),
        (t1.0 + t3.1, t1.1 - t3.0),
        (t0.0 - t2.0, t0.1 - t2.1),
        (t1.0 - t3.1, t1.1 + t3.0),
    ]
}

#[inline(always)]
fn seg(v: &[f32], at: usize, len: usize) -> &[f32] {
    &v[at..at + len]
}

impl Fft {
    pub fn new() -> Fft {
        let mut r4_re = vec![0.0; 1024];
        let mut r4_im = vec![0.0; 1024];
        let mut r4_off = [0; 4];
        let (mut off, mut l) = (0, 1);
        for o in r4_off.iter_mut() {
            *o = off;
            for q in 1..=3 {
                for k in 0..l {
                    let (c, s) = angle(q as f64 * k as f64, (4 * l) as f64);
                    r4_re[off + (q - 1) * l + k] = c;
                    r4_im[off + (q - 1) * l + k] = s;
                }
            }
            off += 3 * l;
            l *= 4;
        }
        let (r2_re, r2_im) = (0..HALF / 2).map(|k| angle(k as f64, HALF as f64)).unzip();
        let (rf_re, rf_im) = (0..HALF).map(|k| angle(k as f64, 1024.0)).unzip();
        Fft {
            r4_re,
            r4_im,
            r4_off,
            r2_re,
            r2_im,
            rf_re,
            rf_im,
            bufs: std::array::from_fn(|_| vec![0.0; HALF]),
            zr: vec![0.0; HALF],
            zi: vec![0.0; HALF],
            wr: vec![0.0; HALF],
            wi: vec![0.0; HALF],
        }
    }

    #[inline(always)]
    fn radix4(&mut self, src: usize, l: usize, s: usize) {
        if l >= 8 {
            self.radix4_with::<true>(src, l, s);
        } else {
            self.radix4_with::<false>(src, l, s);
        }
    }

    #[inline(always)]
    fn radix4_with<const WIDE: bool>(&mut self, src: usize, l: usize, s: usize) {
        let [b0, b1, b2, b3] = &mut self.bufs;
        let (ir, ii, or, oi) = if src == 0 {
            (&*b0, &*b1, b2, b3)
        } else {
            (&*b2, &*b3, b0, b1)
        };
        let off = self.r4_off[s];
        let tw = |t, q: usize| seg(t, off + (q - 1) * l, l);
        let (w1r, w2r, w3r) = (tw(&self.r4_re, 1), tw(&self.r4_re, 2), tw(&self.r4_re, 3));
        let (w1i, w2i, w3i) = (tw(&self.r4_im, 1), tw(&self.r4_im, 2), tw(&self.r4_im, 3));
        let mul = |a: C, b: C| {
            if WIDE {
                cmul_wide(a, b)
            } else {
                cmul_narrow(a, b)
            }
        };
        for j in 0..HALF / (4 * l) {
            let at = |v, q: usize| seg(v, j * l + q * Q, l);
            let (a0r, a1r, a2r, a3r) = (at(ir, 0), at(ir, 1), at(ir, 2), at(ir, 3));
            let (a0i, a1i, a2i, a3i) = (at(ii, 0), at(ii, 1), at(ii, 2), at(ii, 3));
            let (o_r, o_i) = (
                &mut or[j * 4 * l..(j + 1) * 4 * l],
                &mut oi[j * 4 * l..(j + 1) * 4 * l],
            );
            let (o0r, rest) = o_r.split_at_mut(l);
            let (o1r, rest) = rest.split_at_mut(l);
            let (o2r, o3r) = rest.split_at_mut(l);
            let (o0i, rest) = o_i.split_at_mut(l);
            let (o1i, rest) = rest.split_at_mut(l);
            let (o2i, o3i) = rest.split_at_mut(l);
            for k in 0..l {
                let o = bfly(
                    (a0r[k], a0i[k]),
                    mul((a1r[k], a1i[k]), (w1r[k], w1i[k])),
                    mul((a2r[k], a2i[k]), (w2r[k], w2i[k])),
                    mul((a3r[k], a3i[k]), (w3r[k], w3i[k])),
                );
                (o0r[k], o0i[k]) = o[0];
                (o1r[k], o1i[k]) = o[1];
                (o2r[k], o2i[k]) = o[2];
                (o3r[k], o3i[k]) = o[3];
            }
        }
    }

    #[inline(always)]
    pub fn complex(&mut self, inverse_input: bool) {
        let (ir, ii) = if inverse_input {
            (&self.zr, &self.zi)
        } else {
            (&self.wr, &self.wi)
        };
        let [b0, b1, _, _] = &mut self.bufs;
        for j in 0..Q {
            let a = |q: usize| (ir[j + q * Q], ii[j + q * Q]);
            let o = bfly(a(0), a(1), a(2), a(3));
            for (q, v) in o.iter().enumerate() {
                b0[4 * j + q] = v.0;
                b1[4 * j + q] = v.1;
            }
        }
        let mut src = 0;
        let mut l = 4;
        for s in 1..4 {
            self.radix4(src, l, s);
            src = 2 - src;
            l *= 4;
        }
        let (ar, ai) = (&self.bufs[src], &self.bufs[src + 1]);
        let (or, oi) = if inverse_input {
            (&mut self.wr, &mut self.wi)
        } else {
            (&mut self.zr, &mut self.zi)
        };
        for k in 0..HALF / 2 {
            let bw = cmul_wide((ar[k + 256], ai[k + 256]), (self.r2_re[k], self.r2_im[k]));
            or[k] = ar[k] + bw.0;
            oi[k] = ai[k] + bw.1;
            or[k + 256] = ar[k] - bw.0;
            oi[k + 256] = ai[k] - bw.1;
        }
    }
}

impl Default for Fft {
    fn default() -> Self {
        Fft::new()
    }
}
