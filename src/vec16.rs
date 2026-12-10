use crate::kernels::{Kern, V16};

#[inline(always)]
fn splat(v: f32) -> V16 {
    [[v; 8]; 2]
}

#[inline(always)]
fn poly<K: Kern>(k: K, x2: V16, c: [f32; 3]) -> V16 {
    let p = k.fma16(splat(c[0]), x2, splat(c[1]));
    k.fma16(p, x2, splat(c[2]))
}

#[inline(always)]
pub fn sigmoid16<K: Kern>(k: K, x: V16) -> V16 {
    let x2 = k.mul16(x, x);
    let num = k.mul16(poly(k, x2, [0.009_509_85, 6.024_522_3, 238.132]), x);
    let den = poly(k, x2, [0.742_875_6, 103.342, 952.724]);
    let v = k.fma16(num, k.rcp16(den), splat(0.5));
    k.max16(splat(0.0), k.min16(splat(1.0), v))
}

#[inline(always)]
pub fn silu16<K: Kern>(k: K, x: V16) -> V16 {
    k.mul16(x, sigmoid16(k, x))
}

#[inline(always)]
pub fn tanh16<K: Kern>(k: K, x: V16) -> V16 {
    let x2 = k.mul16(x, x);
    let num = k.mul16(poly(k, x2, [0.608_630_4, 96.392_36, 952.528]), x);
    let den = poly(k, x2, [11.886_009, 413.368, 952.724]);
    let v = k.mul16(num, k.rcp16(den));
    k.max16(splat(-1.0), k.min16(splat(1.0), v))
}

#[inline(always)]
pub fn exp16<K: Kern>(k: K, x: V16) -> V16 {
    let c = k.min16(k.max16(x, splat(-87.0)), splat(88.0));
    let y = k.fma16(c, splat(12_102_203.0), splat(1_064_866_816.0));
    k.cvt16(y).map(|h| h.map(|v| f32::from_bits(v as u32)))
}

#[inline(always)]
pub fn s16(v: f32) -> V16 {
    splat(v)
}

#[inline(always)]
pub fn p16<T>(s: &[T]) -> (&[[[T; 8]; 2]], &[[T; 8]]) {
    let (c, _) = s.as_chunks::<8>();
    c.as_chunks::<2>()
}

#[inline(always)]
pub fn p16m<T>(s: &mut [T]) -> (&mut [[[T; 8]; 2]], &mut [[T; 8]]) {
    let (c, _) = s.as_chunks_mut::<8>();
    c.as_chunks_mut::<2>()
}
