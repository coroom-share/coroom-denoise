#![allow(dead_code)]

use coroom_denoise::{Enhancer, Tier, Variant};
use std::path::PathBuf;

pub fn fixture(name: &str) -> Vec<u8> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}

pub fn input() -> Vec<f32> {
    fixture("synth.i16")
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
        .collect()
}

pub fn f32s(name: &str) -> Vec<f32> {
    fixture(name)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub fn weights(variant: Variant) -> Vec<u8> {
    Enhancer::onnx_to_q8(variant, variant.model()).expect("bundled model converts")
}

pub fn run(e: &mut Enhancer, input: &[f32]) -> Vec<f32> {
    let hop = e.frame_size();
    let mut out = vec![0.0; input.len()];
    for (i, o) in input.chunks_exact(hop).zip(out.chunks_exact_mut(hop)) {
        e.process(i, o);
    }
    out
}

pub fn enhance(variant: Variant, weights: &[u8], tier: Tier, input: &[f32]) -> Vec<f32> {
    let mut e = Enhancer::new(variant, weights).expect("weights parse");
    e.set_tier(tier).expect("tier available");
    run(&mut e, input)
}

pub fn mismatches(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

pub fn available() -> Vec<Tier> {
    Tier::ALL
        .iter()
        .copied()
        .filter(|t| t.available())
        .collect()
}
