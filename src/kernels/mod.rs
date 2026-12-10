#[cfg(feature = "reference")]
mod scalar;
#[cfg(target_arch = "x86_64")]
mod x86;

use crate::engine::Engine;
#[cfg(feature = "reference")]
pub use scalar::Scalar;

pub type V16 = [[f32; 8]; 2];

pub trait Kern: Copy {
    fn gemm(self, a: &[i8], m: usize, k: usize, w: &[i8], n: usize, c: &mut [i32]);
    fn rcp8(self, x: [f32; 8]) -> [f32; 8];
    fn cvt8(self, x: [f32; 8]) -> [i32; 8];
    fn min8(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8];
    fn max8(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8];
    fn add8(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8];
    fn sub8(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8];
    fn mul8(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8];
    fn fma8(self, a: [f32; 8], b: [f32; 8], c: [f32; 8]) -> [f32; 8];
    fn q8(self, x: [f32; 8], lo: i8) -> [i8; 8];
    fn q32(self, x: [[f32; 8]; 4], lo: i8) -> [[i8; 8]; 4];
    fn h2f8(self, x: [u16; 8]) -> [f32; 8];
    fn f2h8(self, x: [f32; 8]) -> [u16; 8];
    fn stage<R>(self, f: impl FnOnce() -> R) -> R;

    fn add16(self, a: V16, b: V16) -> V16 {
        [self.add8(a[0], b[0]), self.add8(a[1], b[1])]
    }
    fn sub16(self, a: V16, b: V16) -> V16 {
        [self.sub8(a[0], b[0]), self.sub8(a[1], b[1])]
    }
    fn mul16(self, a: V16, b: V16) -> V16 {
        [self.mul8(a[0], b[0]), self.mul8(a[1], b[1])]
    }
    fn fma16(self, a: V16, b: V16, c: V16) -> V16 {
        [self.fma8(a[0], b[0], c[0]), self.fma8(a[1], b[1], c[1])]
    }
    fn min16(self, a: V16, b: V16) -> V16 {
        [self.min8(a[0], b[0]), self.min8(a[1], b[1])]
    }
    fn max16(self, a: V16, b: V16) -> V16 {
        [self.max8(a[0], b[0]), self.max8(a[1], b[1])]
    }
    fn rcp16(self, x: V16) -> V16 {
        x.map(|v| self.rcp8(v))
    }
    fn cvt16(self, x: V16) -> [[i32; 8]; 2] {
        x.map(|v| self.cvt8(v))
    }
    fn i2f16(self, x: [[i32; 8]; 2]) -> V16 {
        x.map(|v| v.map(|i| i as f32))
    }
    fn h2f16(self, x: [[u16; 8]; 2]) -> V16 {
        x.map(|v| self.h2f8(v))
    }
    fn f2h16(self, x: V16) -> [[u16; 8]; 2] {
        x.map(|v| self.f2h8(v))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    #[cfg(feature = "reference")]
    Scalar,
    Avx2,
    AvxVnni,
    Avx512Vnni,
}

impl Tier {
    pub const ALL: &'static [Tier] = &[
        #[cfg(feature = "reference")]
        Tier::Scalar,
        Tier::Avx2,
        Tier::AvxVnni,
        Tier::Avx512Vnni,
    ];

    pub fn name(self) -> &'static str {
        match self {
            #[cfg(feature = "reference")]
            Tier::Scalar => "scalar",
            Tier::Avx2 => "avx2",
            Tier::AvxVnni => "avxvnni",
            Tier::Avx512Vnni => "avx512vnni",
        }
    }

    pub fn parse(name: &str) -> Option<Tier> {
        Tier::ALL.iter().copied().find(|t| t.name() == name)
    }

    pub fn available(self) -> bool {
        match self {
            #[cfg(feature = "reference")]
            Tier::Scalar => true,
            #[cfg(target_arch = "x86_64")]
            t => x86::available(t),
            #[cfg(not(target_arch = "x86_64"))]
            _ => false,
        }
    }

    pub fn best() -> Option<Tier> {
        [Tier::Avx512Vnni, Tier::AvxVnni, Tier::Avx2]
            .into_iter()
            .find(|t| t.available())
    }
}

pub fn run(tier: Tier, e: &mut Engine, input: &[f32], output: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    x86::run(tier, e, input, output);
    #[cfg(not(target_arch = "x86_64"))]
    {
        #[cfg(feature = "reference")]
        if tier == Tier::Scalar {
            e.frame(Scalar, input, output);
            return;
        }
        unreachable!("tier {} is not available", tier.name());
    }
}
