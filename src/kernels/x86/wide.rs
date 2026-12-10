use super::super::V16;
use std::arch::x86_64::*;
use std::mem::transmute;

#[inline(always)]
fn ps(x: V16) -> __m512 {
    // SAFETY: both types are 64 bytes and every bit pattern is valid in each.
    unsafe { transmute::<V16, __m512>(x) }
}

#[inline(always)]
fn v16(x: __m512) -> V16 {
    // SAFETY: both types are 64 bytes and every bit pattern is valid in each.
    unsafe { transmute::<__m512, V16>(x) }
}

macro_rules! bin {
    ($f:ident, $op:ident) => {
        #[inline(always)]
        pub fn $f(a: V16, b: V16) -> V16 {
            // SAFETY: only called from the AVX-512 tier, built where AVX-512F was confirmed.
            v16(unsafe { $op(ps(a), ps(b)) })
        }
    };
}

bin!(add, _mm512_add_ps);
bin!(sub, _mm512_sub_ps);
bin!(mul, _mm512_mul_ps);
bin!(min, _mm512_min_ps);
bin!(max, _mm512_max_ps);

#[inline(always)]
pub fn fma(a: V16, b: V16, c: V16) -> V16 {
    // SAFETY: only called from the AVX-512 tier, built where AVX-512F was confirmed.
    v16(unsafe { _mm512_fmadd_ps(ps(a), ps(b), ps(c)) })
}

#[inline(always)]
pub fn cvt(x: V16) -> [[i32; 8]; 2] {
    // SAFETY: only called from the AVX-512 tier; the result is 64 plain bytes.
    unsafe { transmute::<__m512i, [[i32; 8]; 2]>(_mm512_cvtps_epi32(ps(x))) }
}

#[inline(always)]
pub fn i2f(x: [[i32; 8]; 2]) -> V16 {
    // SAFETY: only called from the AVX-512 tier; the input is 64 plain bytes.
    v16(unsafe { _mm512_cvtepi32_ps(transmute::<[[i32; 8]; 2], __m512i>(x)) })
}

#[inline(always)]
pub fn h2f(x: [[u16; 8]; 2]) -> V16 {
    // SAFETY: only called from the AVX-512 tier; the input is 32 plain bytes.
    v16(unsafe { _mm512_cvtph_ps(transmute::<[[u16; 8]; 2], __m256i>(x)) })
}

#[inline(always)]
pub fn f2h(x: V16) -> [[u16; 8]; 2] {
    // SAFETY: only called from the AVX-512 tier; the result is 32 plain bytes.
    unsafe {
        let h = _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(ps(x));
        transmute::<__m256i, [[u16; 8]; 2]>(h)
    }
}

macro_rules! wide_methods {
    () => {
        #[inline(always)]
        fn add16(self, a: V16, b: V16) -> V16 {
            wide::add(a, b)
        }
        #[inline(always)]
        fn sub16(self, a: V16, b: V16) -> V16 {
            wide::sub(a, b)
        }
        #[inline(always)]
        fn mul16(self, a: V16, b: V16) -> V16 {
            wide::mul(a, b)
        }
        #[inline(always)]
        fn fma16(self, a: V16, b: V16, c: V16) -> V16 {
            wide::fma(a, b, c)
        }
        #[inline(always)]
        fn min16(self, a: V16, b: V16) -> V16 {
            wide::min(a, b)
        }
        #[inline(always)]
        fn max16(self, a: V16, b: V16) -> V16 {
            wide::max(a, b)
        }
        #[inline(always)]
        fn cvt16(self, x: V16) -> [[i32; 8]; 2] {
            wide::cvt(x)
        }
        #[inline(always)]
        fn i2f16(self, x: [[i32; 8]; 2]) -> V16 {
            wide::i2f(x)
        }
        #[inline(always)]
        fn h2f16(self, x: [[u16; 8]; 2]) -> V16 {
            wide::h2f(x)
        }
        #[inline(always)]
        fn f2h16(self, x: V16) -> [[u16; 8]; 2] {
            wide::f2h(x)
        }
    };
}
