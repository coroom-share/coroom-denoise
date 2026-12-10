use std::arch::x86_64::*;
use std::mem::MaybeUninit;

const MR: usize = 4;
const KMAX: usize = 1024;

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn rows<const R: usize>(a: *const i16, k: usize, w: *const i8, n: usize, c: *mut i32) {
    for bn in 0..n / 8 {
        // SAFETY: the caller checked that w holds k * n bytes, so block bn
        // spans k * 8 bytes starting at bn * k * 8.
        let wb = unsafe { w.add(bn * k * 8) };
        let mut lo = [_mm256_setzero_si256(); R];
        let mut hi = [_mm256_setzero_si256(); R];
        for g in 0..k / 4 {
            // SAFETY: g * 32 + 32 <= k * 8 stays inside block bn, and row i of
            // the widened buffer has k values, so the read at i * k + 4 * g fits.
            unsafe {
                let wl = _mm256_cvtepi8_epi16(_mm_loadu_si128(wb.add(g * 32) as *const __m128i));
                let wh =
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(wb.add(g * 32 + 16) as *const __m128i));
                for i in 0..R {
                    let q = (a.add(i * k + 4 * g) as *const i64).read_unaligned();
                    let av = _mm256_set1_epi64x(q);
                    lo[i] = _mm256_add_epi32(lo[i], _mm256_madd_epi16(wl, av));
                    hi[i] = _mm256_add_epi32(hi[i], _mm256_madd_epi16(wh, av));
                }
            }
        }
        for i in 0..R {
            let h = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_hadd_epi32(lo[i], hi[i]));
            // SAFETY: row i and columns bn * 8 .. bn * 8 + 8 lie inside the
            // output rows the caller handed in.
            unsafe { _mm256_storeu_si256(c.add(i * n + bn * 8) as *mut __m256i, h) };
        }
    }
}

#[target_feature(enable = "avx2")]
pub unsafe fn gemm(a: &[i8], m: usize, k: usize, w: &[i8], n: usize, c: &mut [i32]) {
    assert!(k.is_multiple_of(4) && k <= KMAX && n.is_multiple_of(8));
    assert!(a.len() >= m * k && w.len() >= k * n && c.len() >= m * n);
    let mut buf = MaybeUninit::<[i16; MR * KMAX]>::uninit();
    let bp = buf.as_mut_ptr() as *mut i16;
    let (wp, cp) = (w.as_ptr(), c.as_mut_ptr());
    let mut r = 0;
    while r < m {
        let rows_n = (m - r).min(MR);
        for (i, &v) in a[r * k..(r + rows_n) * k].iter().enumerate() {
            // SAFETY: i < MR * k <= MR * KMAX, inside the stack buffer.
            unsafe { bp.add(i).write(v as i16) };
        }
        // SAFETY: the first rows_n * k buffer values were just written, rows
        // r .. r + rows_n are inside c, and w was checked above.
        unsafe {
            if rows_n == MR {
                rows::<MR>(bp, k, wp, n, cp.add(r * n));
            } else {
                for i in 0..rows_n {
                    rows::<1>(bp.add(i * k), k, wp, n, cp.add((r + i) * n));
                }
            }
        }
        r += rows_n;
    }
}
