use super::super::Tier;
use std::arch::asm;

pub const FTZ_DAZ: u32 = 0x8040;

pub fn csr_get() -> u32 {
    let mut v: u32 = 0;
    // SAFETY: stmxcsr writes 4 bytes to a valid, aligned local u32.
    unsafe { asm!("stmxcsr [{}]", in(reg) &mut v, options(nostack, preserves_flags)) };
    v
}

pub fn csr_set(v: u32) {
    // SAFETY: ldmxcsr reads 4 bytes from a valid local u32; only rounding and
    // denormal control bits change, and the caller restores the old value.
    unsafe { asm!("ldmxcsr [{}]", in(reg) &v, options(nostack, readonly, preserves_flags)) };
}

pub fn available(t: Tier) -> bool {
    let base = is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c");
    match t {
        #[cfg(feature = "reference")]
        Tier::Scalar => true,
        Tier::Avx2 => base,
        Tier::AvxVnni => base && is_x86_feature_detected!("avxvnni"),
        Tier::Avx512Vnni => {
            base && is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("avx512vnni")
        }
    }
}
