mod blob;
mod bundled;
mod config;
pub(crate) mod engine;
mod fft;
mod kernels;
mod math;
mod model;
mod onnx;
mod quant;
mod rfft;
mod stft;
mod vec16;
mod vec8;

use engine::Engine;
pub use kernels::Tier;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    Medium,
    Large,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadMagic,
    Truncated,
    SizeMismatch,
    TierUnavailable(Tier),
    Unsupported,
    Onnx(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadMagic => write!(f, "weights: bad magic"),
            Error::Truncated => write!(f, "weights: truncated"),
            Error::SizeMismatch => write!(f, "weights: size does not match the variant"),
            Error::TierUnavailable(t) => {
                write!(f, "tier {} is not available on this CPU", t.name())
            }
            Error::Unsupported => {
                write!(
                    f,
                    "this CPU has no supported tier (needs AVX2, FMA and F16C)"
                )
            }
            Error::Onnx(m) => write!(f, "onnx: {m}"),
        }
    }
}

impl std::error::Error for Error {}

pub struct Enhancer {
    engine: Engine,
    tier: Tier,
}

impl Enhancer {
    pub fn new(variant: Variant, weights: &[u8]) -> Result<Enhancer, Error> {
        let tier = Tier::best().ok_or(Error::Unsupported)?;
        let model = blob::parse(config::Config::of(variant), weights)?;
        let mut engine = Engine::new(model);
        engine.wide = Tier::Avx512Vnni.available();
        Ok(Enhancer { engine, tier })
    }

    pub fn frame_size(&self) -> usize {
        self.engine.model.cfg.hop
    }

    pub fn tier(&self) -> Tier {
        self.tier
    }

    pub fn set_tier(&mut self, tier: Tier) -> Result<(), Error> {
        if !tier.available() {
            return Err(Error::TierUnavailable(tier));
        }
        self.tier = tier;
        Ok(())
    }

    pub fn process(&mut self, input: &[f32], output: &mut [f32]) {
        let hop = self.frame_size();
        assert!(input.len() >= hop && output.len() >= hop, "frame too short");
        kernels::run(
            self.tier,
            &mut self.engine,
            &input[..hop],
            &mut output[..hop],
        );
    }

    pub fn reset(&mut self) {
        self.engine.reset();
    }
}

impl Enhancer {
    pub fn from_onnx(variant: Variant, model: &[u8]) -> Result<Enhancer, Error> {
        Enhancer::new(variant, &Enhancer::onnx_to_q8(variant, model)?)
    }

    pub fn onnx_to_q8(variant: Variant, model: &[u8]) -> Result<Vec<u8>, Error> {
        onnx::to_q8(model, &config::Config::of(variant))
    }
}
