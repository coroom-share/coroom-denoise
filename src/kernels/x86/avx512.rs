use std::arch::x86_64::*;
use std::mem::MaybeUninit;

const MR: usize = 8;
const KMAX: usize = 1024;
const NMAX: usize = 1024;

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn colsums(k: usize, w: *const i8, n: usize, corr: *mut i32) {
    let ones = _mm256_set1_epi8(1);
    for bn in 0..n / 8 {
        let mut sum = _mm256_setzero_si256();
        for g in 0..k / 4 {
            // SAFETY: block bn spans k * 8 bytes of w, and g * 32 + 32 <= k * 8.
            let wv = unsafe { _mm256_loadu_si256(w.add(bn * k * 8 + g * 32) as *const __m256i) };
            sum = _mm256_dpbusd_epi32(sum, ones, wv);
        }
        let v = _mm256_slli_epi32::<7>(sum);
        // SAFETY: corr holds n values and bn * 8 + 8 <= n.
        unsafe { _mm256_storeu_si256(corr.add(bn * 8) as *mut __m256i, v) };
    }
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn tile16<const R: usize, const B: usize>(
    a: *const u8,
    k: usize,
    w: *const i8,
    corr: *const i32,
    n: usize,
    c: *mut i32,
) {
    let mut acc = [[_mm512_setzero_si512(); B]; R];
    for g in 0..k / 4 {
        // SAFETY: the caller passes w at the start of 2 * B consecutive blocks
        // of k * 8 bytes each, and every row of a has k bytes.
        unsafe {
            let wv: [__m512i; B] = std::array::from_fn(|b| {
                let lo = _mm256_loadu_si256(w.add(2 * b * k * 8 + g * 32) as *const __m256i);
                let hi = _mm256_loadu_si256(w.add((2 * b + 1) * k * 8 + g * 32) as *const __m256i);
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
            });
            for (i, row) in acc.iter_mut().enumerate() {
                let q = (a.add(i * k + 4 * g) as *const i32).read_unaligned();
                let av = _mm512_set1_epi32(q);
                for (s, &wb) in row.iter_mut().zip(&wv) {
                    *s = _mm512_dpbusd_epi32(*s, av, wb);
                }
            }
        }
    }
    for (i, row) in acc.iter().enumerate() {
        for (b, s) in row.iter().enumerate() {
            // SAFETY: corr and c cover the B * 16 columns of this tile in row i.
            unsafe {
                let cv = _mm512_loadu_si512(corr.add(b * 16) as *const __m512i);
                let dst = c.add(i * n + b * 16) as *mut __m512i;
                _mm512_storeu_si512(dst, _mm512_sub_epi32(*s, cv));
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn tile8<const R: usize>(
    a: *const u8,
    k: usize,
    w: *const i8,
    corr: *const i32,
    n: usize,
    c: *mut i32,
) {
    let mut acc = [_mm256_setzero_si256(); R];
    for g in 0..k / 4 {
        // SAFETY: the caller passes w at a block start with k * 8 readable
        // bytes, and every row of a has k bytes.
        unsafe {
            let wv = _mm256_loadu_si256(w.add(g * 32) as *const __m256i);
            for (i, s) in acc.iter_mut().enumerate() {
                let q = (a.add(i * k + 4 * g) as *const i32).read_unaligned();
                *s = _mm256_dpbusd_epi32(*s, _mm256_set1_epi32(q), wv);
            }
        }
    }
    for (i, s) in acc.iter().enumerate() {
        // SAFETY: corr and c cover the 8 columns of this block in row i.
        unsafe {
            let cv = _mm256_loadu_si256(corr as *const __m256i);
            _mm256_storeu_si256(c.add(i * n) as *mut __m256i, _mm256_sub_epi32(*s, cv));
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn rows<const R: usize>(
    a: *const u8,
    k: usize,
    w: *const i8,
    corr: *const i32,
    n: usize,
    c: *mut i32,
) {
    let blocks = n / 8;
    let mut bn = 0;
    while bn + 6 <= blocks {
        // SAFETY: blocks bn .. bn + 6 are inside w, corr and c.
        unsafe {
            let (wb, cb) = (w.add(bn * 8 * k), corr.add(bn * 8));
            tile16::<R, 3>(a, k, wb, cb, n, c.add(bn * 8))
        };
        bn += 6;
    }
    while bn + 4 <= blocks {
        // SAFETY: blocks bn .. bn + 4 are inside w, corr and c.
        unsafe {
            let (wb, cb) = (w.add(bn * 8 * k), corr.add(bn * 8));
            tile16::<R, 2>(a, k, wb, cb, n, c.add(bn * 8))
        };
        bn += 4;
    }
    if bn + 2 <= blocks {
        // SAFETY: blocks bn .. bn + 2 are inside w, corr and c.
        unsafe {
            let (wb, cb) = (w.add(bn * 8 * k), corr.add(bn * 8));
            tile16::<R, 1>(a, k, wb, cb, n, c.add(bn * 8))
        };
        bn += 2;
    }
    if bn < blocks {
        // SAFETY: block bn is inside w, corr and c.
        unsafe { tile8::<R>(a, k, w.add(bn * 8 * k), corr.add(bn * 8), n, c.add(bn * 8)) };
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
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
