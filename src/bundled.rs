use crate::{Enhancer, Error, Variant};

const MEDIUM: &[u8] = include_bytes!("../models/fastenhancer_m.onnx");

const LARGE: &[u8] = include_bytes!("../models/fastenhancer_l.onnx");

impl Variant {
    pub fn model(self) -> &'static [u8] {
        match self {
            Variant::Medium => MEDIUM,
            Variant::Large => LARGE,
        }
    }
}

impl Enhancer {
    pub fn bundled(variant: Variant) -> Result<Enhancer, Error> {
        Enhancer::from_onnx(variant, variant.model())
    }
}
