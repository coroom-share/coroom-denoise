use std::arch::x86_64::*;
use std::mem::MaybeUninit;

const MR: usize = 4;
const KMAX: usize = 1024;
const NMAX: usize = 1024;

#[inline]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn colsums(k: usize, w: *const i8, n: usize, corr: *mut i32) {
    let ones = _mm256_set1_epi8(1);
    for bn in 0..n / 8 {
        let mut sum = _mm256_setzero_si256();
        for g in 0..k / 4 {
            // SAFETY: block bn spans k * 8 bytes of w, and g * 32 + 32 <= k * 8.
            let wv = unsafe { _mm256_loadu_si256(w.add(bn * k * 8 + g * 32) as *const __m256i) };
            sum = _mm256_dpbusd_avx_epi32(sum, ones, wv);
        }
        // SAFETY: corr holds n values and bn * 8 + 8 <= n.
        unsafe {
            _mm256_storeu_si256(
                corr.add(bn * 8) as *mut __m256i,
                _mm256_slli_epi32::<7>(sum),
            )
        };
    }
}

#[inline]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn tile<const R: usize, const B: usize>(
    a: *const u8,
    k: usize,
    w: *const i8,
    corr: *const i32,
    n: usize,
    c: *mut i32,
) {
    let mut acc = [[_mm256_setzero_si256(); B]; R];
    for g in 0..k / 4 {
        // SAFETY: the caller passes w at the start of B consecutive blocks of
        // k * 8 bytes each, and every row of a has k bytes.
        unsafe {
            let wv: [__m256i; B] = std::array::from_fn(|b| {
                _mm256_loadu_si256(w.add(b * k * 8 + g * 32) as *const __m256i)
            });
            for (i, row) in acc.iter_mut().enumerate() {
                let q = (a.add(i * k + 4 * g) as *const i32).read_unaligned();
                let av = _mm256_set1_epi32(q);
                for (s, &wb) in row.iter_mut().zip(&wv) {
                    *s = _mm256_dpbusd_avx_epi32(*s, av, wb);
                }
            }
        }
    }
    for (i, row) in acc.iter().enumerate() {
        for (b, s) in row.iter().enumerate() {
            // SAFETY: corr and c cover the B * 8 columns of this tile in row i.
            unsafe {
                let cv = _mm256_loadu_si256(corr.add(b * 8) as *const __m256i);
                _mm256_storeu_si256(
                    c.add(i * n + b * 8) as *mut __m256i,
                    _mm256_sub_epi32(*s, cv),
                );
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn rows<const R: usize>(
    a: *const u8,
    k: usize,
    w: *const i8,
    corr: *const i32,
    n: usize,
    c: *mut i32,
) {
    let blocks = n / 8;
    for bp in 0..blocks / 2 {
        // SAFETY: blocks 2 * bp and 2 * bp + 1 are inside w, corr and c.
        unsafe {
            tile::<R, 2>(
                a,
                k,
                w.add(bp * 16 * k),
                corr.add(bp * 16),
                n,
                c.add(bp * 16),
            )
        };
    }
    if blocks % 2 == 1 {
        let bn = blocks - 1;
        // SAFETY: block bn is inside w, corr and c.
        unsafe { tile::<R, 1>(a, k, w.add(bn * 8 * k), corr.add(bn * 8), n, c.add(bn * 8)) };
    }
}

#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn gemm(a: &[i8], m: usize, k: usize, w: &[i8], n: usize, c: &mut [i32]) {
    assert!(k.is_multiple_of(4) && k <= KMAX && n.is_multiple_of(8) && n <= NMAX);
    assert!(a.len() >= m * k && w.len() >= k * n && c.len() >= m * n);
    let mut buf = MaybeUninit::<[u8; MR * KMAX]>::uninit();
    let mut corr = MaybeUninit::<[i32; NMAX]>::uninit();
    let (bp, crp) = (buf.as_mut_ptr() as *mut u8, corr.as_mut_ptr() as *mut i32);
    let (wp, cp) = (w.as_ptr(), c.as_mut_ptr());
    // SAFETY: w holds k * n bytes and corr has room for n <= NMAX values.
    unsafe { colsums(k, wp, n, crp) };
    let mut r = 0;
    while r < m {
        let rows_n = (m - r).min(MR);
        for (i, &v) in a[r * k..(r + rows_n) * k].iter().enumerate() {
            // SAFETY: i < MR * k <= MR * KMAX, inside the stack buffer.
            unsafe { bp.add(i).write(v as u8 ^ 0x80) };
        }
        // SAFETY: the first rows_n * k buffer bytes and all n corrections
        // were written above, rows r .. r + rows_n are inside c, and w was checked.
        unsafe {
            if rows_n == MR {
                rows::<MR>(bp, k, wp, crp, n, cp.add(r * n));
            } else {
                for i in 0..rows_n {
                    rows::<1>(bp.add(i * k), k, wp, crp, n, cp.add((r + i) * n));
                }
            }
        }
        r += rows_n;
    }
}
