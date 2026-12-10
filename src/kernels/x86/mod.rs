mod avx2;
mod avx512;
mod cast;
mod cpu;
mod vnni;
#[macro_use]
mod wide;

#[cfg(feature = "reference")]
use super::Scalar;
use super::{Kern, Tier, V16};
use crate::engine::Engine;
use cast::{from_b32, from_ph, from_ps, from_si, to_ph, to_ps};
pub use cpu::available;
use cpu::{FTZ_DAZ, csr_get, csr_set};
use std::arch::x86_64::*;

#[cfg(feature = "reference")]
#[inline(always)]
pub fn rcp(x: f32) -> f32 {
    // SAFETY: SSE is part of the x86_64 baseline, so these intrinsics are
    // always supported.
    unsafe { _mm_cvtss_f32(_mm_rcp_ss(_mm_set_ss(x))) }
}

macro_rules! tier {
    ($name:ident, $frame:ident, $stage:ident, $feat:literal, $gemm:path $(, $wide:ident)?) => {
        #[derive(Clone, Copy)]
        pub struct $name(());

        impl Kern for $name {
            #[inline(always)]
            fn gemm(self, a: &[i8], m: usize, k: usize, w: &[i8], n: usize, c: &mut [i32]) {
                // SAFETY: values of this type are only built inside $frame, which
                // runs only after `available` confirmed the CPU features.
                unsafe { $gemm(a, m, k, w, n, c) }
            }

            #[inline(always)]
            fn rcp8(self, x: [f32; 8]) -> [f32; 8] {
                // SAFETY: values of this type exist only where AVX was confirmed.
                unsafe { from_ps(_mm256_rcp_ps(to_ps(x))) }
            }

            #[inline(always)]
            fn cvt8(self, x: [f32; 8]) -> [i32; 8] {
                // SAFETY: values of this type exist only where AVX was confirmed.
                unsafe { from_si(_mm256_cvtps_epi32(to_ps(x))) }
            }

            #[inline(always)]
            fn min8(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
                // SAFETY: values of this type exist only where AVX was confirmed.
                unsafe { from_ps(_mm256_min_ps(to_ps(a), to_ps(b))) }
            }

            #[inline(always)]
            fn max8(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
                // SAFETY: values of this type exist only where AVX was confirmed.
                unsafe { from_ps(_mm256_max_ps(to_ps(a), to_ps(b))) }
            }

            #[inline(always)]
            fn add8(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
                // SAFETY: values of this type exist only where AVX was confirmed.
                unsafe { from_ps(_mm256_add_ps(to_ps(a), to_ps(b))) }
            }

            #[inline(always)]
            fn sub8(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
                // SAFETY: values of this type exist only where AVX was confirmed.
                unsafe { from_ps(_mm256_sub_ps(to_ps(a), to_ps(b))) }
            }

            #[inline(always)]
            fn mul8(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
                // SAFETY: values of this type exist only where AVX was confirmed.
                unsafe { from_ps(_mm256_mul_ps(to_ps(a), to_ps(b))) }
            }

            #[inline(always)]
            fn fma8(self, a: [f32; 8], b: [f32; 8], c: [f32; 8]) -> [f32; 8] {
                // SAFETY: values of this type exist only where FMA was confirmed.
                unsafe { from_ps(_mm256_fmadd_ps(to_ps(a), to_ps(b), to_ps(c))) }
            }

            #[inline(always)]
            fn q8(self, x: [f32; 8], lo: i8) -> [i8; 8] {
                // SAFETY: values of this type exist only where AVX2 was confirmed.
                unsafe {
                    let v = _mm256_cvtps_epi32(to_ps(x));
                    let lanes = (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
                    let w = _mm_packs_epi32(lanes.0, lanes.1);
                    let b = _mm_max_epi8(_mm_packs_epi16(w, w), _mm_set1_epi8(lo));
                    (_mm_cvtsi128_si64(b) as u64).to_le_bytes().map(|x| x as i8)
                }
            }

            #[inline(always)]
            fn q32(self, x: [[f32; 8]; 4], lo: i8) -> [[i8; 8]; 4] {
                // SAFETY: values of this type exist only where AVX2 was confirmed.
                unsafe {
                    let v = x.map(|r| _mm256_cvtps_epi32(to_ps(r)));
                    let ab = _mm256_packs_epi32(v[0], v[1]);
                    let cd = _mm256_packs_epi32(v[2], v[3]);
                    let idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
                    let p = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(ab, cd), idx);
                    from_b32(_mm256_max_epi8(p, _mm256_set1_epi8(lo)))
                }
            }

            #[inline(always)]
            fn h2f8(self, x: [u16; 8]) -> [f32; 8] {
                // SAFETY: values of this type exist only where F16C was confirmed.
                unsafe { from_ps(_mm256_cvtph_ps(to_ph(x))) }
            }

            #[inline(always)]
            fn f2h8(self, x: [f32; 8]) -> [u16; 8] {
                // SAFETY: values of this type exist only where F16C was confirmed.
                unsafe { from_ph(_mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(to_ps(x))) }
            }

            #[inline(always)]
            fn stage<R>(self, f: impl FnOnce() -> R) -> R {
                // SAFETY: values of this type exist only where the features were confirmed.
                unsafe { $stage(f) }
            }

            $($wide!();)?
        }

        #[target_feature(enable = $feat)]
        #[inline(never)]
        unsafe fn $stage<R>(f: impl FnOnce() -> R) -> R {
            f()
        }

        #[target_feature(enable = $feat)]
        unsafe fn $frame(e: &mut Engine, input: &[f32], output: &mut [f32]) {
            e.frame($name(()), input, output)
        }
    };
}

tier!(Avx2, frame_avx2, stage_avx2, "avx2,fma,f16c", avx2::gemm);
tier!(
    AvxVnni,
    frame_vnni,
    stage_vnni,
    "avx2,fma,f16c,avxvnni",
    vnni::gemm
);
tier!(
    Avx512,
    frame_avx512,
    stage_avx512,
    "avx2,fma,f16c,avx512f,avx512bw,avx512vl",
    avx512::gemm,
    wide_methods
);

pub fn run(tier: Tier, e: &mut Engine, input: &[f32], output: &mut [f32]) {
    let old = csr_get();
    csr_set(old | FTZ_DAZ);
    match tier {
        #[cfg(feature = "reference")]
        Tier::Scalar => e.frame(Scalar, input, output),
        Tier::Avx2 if available(tier) => {
            // SAFETY: the required CPU features were just confirmed.
            unsafe { frame_avx2(e, input, output) }
        }
        Tier::AvxVnni if available(tier) => {
            // SAFETY: the required CPU features were just confirmed.
            unsafe { frame_vnni(e, input, output) }
        }
        Tier::Avx512Vnni if available(tier) => {
            // SAFETY: the required CPU features were just confirmed.
            unsafe { frame_avx512(e, input, output) }
        }
        _ => unreachable!("tier {} is not available", tier.name()),
    }
    csr_set(old);
}
