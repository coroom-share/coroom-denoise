mod common;

use common::{available, enhance, input, mismatches, weights};
use coroom_denoise::Variant;

#[test]
fn all_tiers_agree_bit_for_bit() {
    let inp = input();
    for variant in [Variant::Medium, Variant::Large] {
        let w = weights(variant);
        let tiers = available();
        let base = enhance(variant, &w, tiers[0], &inp);
        for &tier in &tiers[1..] {
            let got = enhance(variant, &w, tier, &inp);
            assert_eq!(
                mismatches(&base, &got),
                0,
                "{variant:?} {} differs",
                tier.name()
            );
        }
    }
}
