use std::arch::x86_64::*;

#[inline(always)]
pub fn to_ps(x: [f32; 8]) -> __m256 {
    // SAFETY: both types are 32 bytes and every bit pattern is valid in each.
    unsafe { std::mem::transmute::<[f32; 8], __m256>(x) }
}

#[inline(always)]
pub fn from_ps(x: __m256) -> [f32; 8] {
    // SAFETY: both types are 32 bytes and every bit pattern is valid in each.
    unsafe { std::mem::transmute::<__m256, [f32; 8]>(x) }
}

#[inline(always)]
pub fn from_si(x: __m256i) -> [i32; 8] {
    // SAFETY: both types are 32 bytes and every bit pattern is valid in each.
    unsafe { std::mem::transmute::<__m256i, [i32; 8]>(x) }
}

#[inline(always)]
pub fn to_ph(x: [u16; 8]) -> __m128i {
    // SAFETY: both types are 16 bytes and every bit pattern is valid in each.
    unsafe { std::mem::transmute::<[u16; 8], __m128i>(x) }
}

#[inline(always)]
pub fn from_ph(x: __m128i) -> [u16; 8] {
    // SAFETY: both types are 16 bytes and every bit pattern is valid in each.
    unsafe { std::mem::transmute::<__m128i, [u16; 8]>(x) }
}

#[inline(always)]
pub fn from_b32(x: __m256i) -> [[i8; 8]; 4] {
    // SAFETY: both types are 32 bytes and every bit pattern is valid in each.
    unsafe { std::mem::transmute::<__m256i, [[i8; 8]; 4]>(x) }
}
