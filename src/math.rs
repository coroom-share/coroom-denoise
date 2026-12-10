#[inline(always)]
pub fn vmin(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

#[inline(always)]
pub fn vmax(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

#[inline(always)]
pub fn cvt(x: f32) -> i32 {
    if (-2_147_483_648.0..2_147_483_648.0).contains(&x) {
        x.round_ties_even() as i32
    } else {
        i32::MIN
    }
}

#[inline(always)]
pub fn log2(x: f32) -> f32 {
    let bits = x.to_bits();
    let e = (bits >> 23) as i32 - 127;
    let y = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000) - 1.0;
    let p = 0.055_009_14f32
        .mul_add(y, -0.206_522_59)
        .mul_add(y, 0.479_176_4)
        .mul_add(y, -0.715_675_2)
        .mul_add(y, 1.442_568);
    y.mul_add(p, e as f32)
}

#[inline(always)]
pub fn exp2(x: f32) -> f32 {
    let x = vmin(vmax(x, -126.0), 127.0);
    let fk = x.floor();
    let k = cvt(fk);
    let r = x - fk;
    let p = 0.009_618f32
        .mul_add(r, 0.055_504_1)
        .mul_add(r, 0.240_226_5)
        .mul_add(r, std::f32::consts::LN_2)
        .mul_add(r, 1.0);
    p * f32::from_bits(((k + 127) as u32) << 23)
}

#[inline(always)]
#[cfg(feature = "reference")]
pub fn f2h(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x007F_FFFF;
    if exp == 0xff {
        return sign
            | 0x7c00
            | if man != 0 {
                0x200 | (man >> 13) as u16
            } else {
                0
            };
    }
    let e = exp - 112;
    if e >= 31 {
        return sign | 0x7c00;
    }
    let (r, rem, half) = if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x0080_0000;
        let shift = (14 - e) as u32;
        (m >> shift, m & ((1 << shift) - 1), 1u32 << (shift - 1))
    } else {
        (((e as u32) << 10) | (man >> 13), man & 0x1fff, 0x1000)
    };
    let up = rem > half || (rem == half && r & 1 == 1);
    sign | (r + up as u32) as u16
}

#[inline(always)]
#[cfg(feature = "reference")]
pub fn h2f(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match exp {
        0 if man == 0 => sign,
        0 => {
            let z = man.leading_zeros() - 21;
            sign | ((113 - z) << 23) | (((man << z) & 0x3ff) << 13)
        }
        31 => sign | 0x7f80_0000 | (man << 13),
        _ => sign | ((exp + 112) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}
