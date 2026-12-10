use super::Kern;
use crate::math::{cvt, f2h, h2f, vmax, vmin};
use crate::model::NR;

#[derive(Clone, Copy)]
pub struct Scalar;

#[inline(always)]
pub fn gemm_ref(a: &[i8], m: usize, k: usize, w: &[i8], n: usize, c: &mut [i32]) {
    let groups = k / 4;
    for bn in 0..n / NR {
        let blk = &w[bn * groups * NR * 4..(bn + 1) * groups * NR * 4];
        for r in 0..m {
            let row = &a[r * k..(r + 1) * k];
            let mut acc = [0i32; NR];
            for g in 0..groups {
                let x = &row[g * 4..g * 4 + 4];
                let wg = &blk[g * NR * 4..(g + 1) * NR * 4];
                for (l, s) in acc.iter_mut().enumerate() {
                    let wl = &wg[l * 4..l * 4 + 4];
                    *s += (0..4).map(|i| x[i] as i32 * wl[i] as i32).sum::<i32>();
                }
            }
            c[r * n + bn * NR..r * n + bn * NR + NR].copy_from_slice(&acc);
        }
    }
}

impl Kern for Scalar {
    #[inline(always)]
    fn gemm(self, a: &[i8], m: usize, k: usize, w: &[i8], n: usize, c: &mut [i32]) {
        gemm_ref(a, m, k, w, n, c);
    }

    #[inline(always)]
    fn rcp8(self, x: [f32; 8]) -> [f32; 8] {
        x.map(rcp_impl)
    }

    #[inline(always)]
    fn cvt8(self, x: [f32; 8]) -> [i32; 8] {
        x.map(cvt)
    }

    #[inline(always)]
    fn min8(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        std::array::from_fn(|i| vmin(a[i], b[i]))
    }

    #[inline(always)]
    fn max8(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        std::array::from_fn(|i| vmax(a[i], b[i]))
    }

    #[inline(always)]
    fn add8(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        std::array::from_fn(|i| a[i] + b[i])
    }

    #[inline(always)]
    fn sub8(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        std::array::from_fn(|i| a[i] - b[i])
    }

    #[inline(always)]
    fn mul8(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        std::array::from_fn(|i| a[i] * b[i])
    }

    #[inline(always)]
    fn fma8(self, a: [f32; 8], b: [f32; 8], c: [f32; 8]) -> [f32; 8] {
        std::array::from_fn(|i| a[i].mul_add(b[i], c[i]))
    }

    #[inline(always)]
    fn q8(self, x: [f32; 8], lo: i8) -> [i8; 8] {
        x.map(|v| cvt(v).clamp(lo as i32, 127) as i8)
    }

    #[inline(always)]
    fn q32(self, x: [[f32; 8]; 4], lo: i8) -> [[i8; 8]; 4] {
        x.map(|v| self.q8(v, lo))
    }

    #[inline(always)]
    fn h2f8(self, x: [u16; 8]) -> [f32; 8] {
        x.map(h2f)
    }

    #[inline(always)]
    fn f2h8(self, x: [f32; 8]) -> [u16; 8] {
        x.map(f2h)
    }

    #[inline(always)]
    fn stage<R>(self, f: impl FnOnce() -> R) -> R {
        f()
    }
}

#[cfg(target_arch = "x86_64")]
pub use super::x86::rcp as rcp_impl;

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
pub fn rcp_impl(x: f32) -> f32 {
    1.0 / x
}
