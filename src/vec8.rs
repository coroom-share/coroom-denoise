use crate::kernels::Kern;
use crate::math::{vmax, vmin};

pub type F8 = [f32; 8];

#[inline(always)]
fn poly<K: Kern>(k: K, x2: F8, c: [f32; 3]) -> F8 {
    let p = k.fma8([c[0]; 8], x2, [c[1]; 8]);
    k.fma8(p, x2, [c[2]; 8])
}

#[inline(always)]
pub fn sigmoid8<K: Kern>(k: K, x: F8) -> F8 {
    let x2 = k.mul8(x, x);
    let num = k.mul8(poly(k, x2, [0.009_509_85, 6.024_522_3, 238.132]), x);
    let den = poly(k, x2, [0.742_875_6, 103.342, 952.724]);
    let v = k.fma8(num, k.rcp8(den), [0.5; 8]);
    k.max8([0.0; 8], k.min8([1.0; 8], v))
}

#[inline(always)]
pub fn silu8<K: Kern>(k: K, x: F8) -> F8 {
    k.mul8(x, sigmoid8(k, x))
}

#[inline(always)]
pub fn fast_exp8<K: Kern>(k: K, x: F8) -> F8 {
    let c = k.min8(k.max8(x, [-87.0; 8]), [88.0; 8]);
    let y = k.fma8(c, [12_102_203.0; 8], [1_064_866_816.0; 8]);
    k.cvt8(y).map(|v| f32::from_bits(v as u32))
}

#[inline(always)]
pub fn q127x8<K: Kern>(k: K, x: F8) -> [i8; 8] {
    k.q8(x, -127)
}

#[inline(always)]
pub fn sat8x8<K: Kern>(k: K, x: F8) -> [i8; 8] {
    k.q8(x, -128)
}

#[inline(always)]
pub fn apply<T: Copy + Default, U: Copy + Default>(
    src: &[T],
    dst: &mut [U],
    f: impl Fn([T; 8]) -> [U; 8],
) {
    let n = src.len().min(dst.len());
    let (src, dst) = (&src[..n], &mut dst[..n]);
    let (sc, s) = src.as_chunks::<8>();
    let (dc, d) = dst.as_chunks_mut::<8>();
    for (s, d) in sc.iter().zip(dc) {
        *d = f(*s);
    }
    if !s.is_empty() {
        let mut a = [T::default(); 8];
        a[..s.len()].copy_from_slice(s);
        d.copy_from_slice(&f(a)[..s.len()]);
    }
}

#[inline(always)]
pub fn apply4<T: Copy + Default, U: Copy + Default>(
    src: &[T],
    dst: &mut [U],
    f4: impl Fn([[T; 8]; 4]) -> [[U; 8]; 4],
    f: impl Fn([T; 8]) -> [U; 8],
) {
    let n = src.len().min(dst.len());
    let m = n / 32 * 32;
    let s4 = c8(&src[..m]).as_chunks::<4>().0;
    for (s, d) in s4.iter().zip(c8m(&mut dst[..m]).as_chunks_mut::<4>().0) {
        *d = f4(*s);
    }
    apply(&src[m..n], &mut dst[m..n], f);
}

#[inline(always)]
pub fn apply_mut(buf: &mut [f32], f: impl Fn(F8) -> F8) {
    let (c, d) = buf.as_chunks_mut::<8>();
    for chunk in c {
        *chunk = f(*chunk);
    }
    if !d.is_empty() {
        let mut a = [0.0f32; 8];
        a[..d.len()].copy_from_slice(d);
        let r = f(a);
        let len = d.len();
        d.copy_from_slice(&r[..len]);
    }
}

#[inline(always)]
pub fn reduce(lo: F8, hi: F8) -> (f32, f32) {
    let l = lo.iter().fold(lo[0], |a, &v| vmin(a, v));
    let h = hi.iter().fold(hi[0], |a, &v| vmax(a, v));
    (l, h)
}

#[inline(always)]
pub fn c8<T>(s: &[T]) -> &[[T; 8]] {
    s.as_chunks::<8>().0
}

#[inline(always)]
pub fn c8m<T>(s: &mut [T]) -> &mut [[T; 8]] {
    s.as_chunks_mut::<8>().0
}

#[inline(always)]
pub fn i2f(x: [i32; 8]) -> F8 {
    x.map(|v| v as f32)
}

#[inline(always)]
pub fn c32<T>(s: &[T]) -> &[[[T; 8]; 4]] {
    c8(s).as_chunks::<4>().0
}

#[inline(always)]
pub fn c32m<T>(s: &mut [T]) -> &mut [[[T; 8]; 4]] {
    c8m(s).as_chunks_mut::<4>().0
}
