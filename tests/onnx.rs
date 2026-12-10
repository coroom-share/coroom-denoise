use coroom_denoise::{Enhancer, Variant};
use sha2::{Digest, Sha256};

fn digest(variant: Variant) -> String {
    let blob = Enhancer::onnx_to_q8(variant, variant.model()).expect("convert");
    Sha256::digest(&blob)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[test]
fn the_medium_weights_match_faster_enhancer_c() {
    assert_eq!(
        digest(Variant::Medium),
        "d6f98e186bee6ed655b52a2edf5f707ccf761c755bb69de8de7f68cad42d7837"
    );
}

#[test]
fn the_large_weights_match_faster_enhancer_c() {
    assert_eq!(
        digest(Variant::Large),
        "f8518541a0b879a57d8646f1396522be7629c7e0367117f631a01b08d45bfeb3"
    );
}

#[test]
fn bundled_models_load() {
    for variant in [Variant::Medium, Variant::Large] {
        assert!(Enhancer::bundled(variant).is_ok());
    }
}
