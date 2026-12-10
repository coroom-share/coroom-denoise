mod common;

use common::{available, enhance, f32s, input, mismatches, weights};
use coroom_denoise::{Enhancer, Tier, Variant};

fn matches_reference(variant: Variant, reference: &str) {
    let w = weights(variant);
    let (inp, want) = (input(), f32s(reference));
    for tier in available() {
        let got = enhance(variant, &w, tier, &inp);
        assert_eq!(
            mismatches(&got, &want),
            0,
            "{variant:?} {} differs from the reference",
            tier.name()
        );
    }
}

#[test]
fn medium_matches_the_reference_on_every_tier() {
    matches_reference(Variant::Medium, "synth_medium.f32");
}

#[test]
fn large_matches_the_reference_on_every_tier() {
    matches_reference(Variant::Large, "synth_large.f32");
}

#[test]
fn reset_restores_the_initial_state() {
    let w = weights(Variant::Medium);
    let inp = input();
    let mut e = Enhancer::new(Variant::Medium, &w).expect("weights parse");
    let first = common::run(&mut e, &inp[..48_000]);
    e.reset();
    let again = common::run(&mut e, &inp[..48_000]);
    assert_eq!(mismatches(&first, &again), 0);
}

#[test]
fn frame_sizes_follow_the_variant() {
    for (variant, hop) in [(Variant::Medium, 320), (Variant::Large, 200)] {
        let w = weights(variant);
        let e = Enhancer::new(variant, &w).expect("weights parse");
        assert_eq!(e.frame_size(), hop);
        assert!(e.tier().available());
    }
}

#[test]
fn wrong_weights_are_rejected() {
    let w = weights(Variant::Medium);
    assert!(Enhancer::new(Variant::Large, &w).is_err());
    assert!(Enhancer::new(Variant::Medium, &w[..w.len() / 2]).is_err());
    assert!(Enhancer::new(Variant::Medium, b"not weights").is_err());
}

#[test]
fn unavailable_tiers_are_refused() {
    let w = weights(Variant::Medium);
    let mut e = Enhancer::new(Variant::Medium, &w).expect("weights parse");
    for &tier in Tier::ALL {
        assert_eq!(e.set_tier(tier).is_ok(), tier.available());
    }
}

#[cfg(not(feature = "reference"))]
#[test]
fn scalar_tier_is_test_only() {
    assert!(Tier::parse("scalar").is_none());
    assert!(Tier::ALL.iter().all(|t| t.name() != "scalar"));
}
