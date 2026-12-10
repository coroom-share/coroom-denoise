use coroom_denoise::{Enhancer, Tier, Variant};
use std::process::ExitCode;
use std::time::Instant;

fn load(variant: Variant, path: &str) -> Result<Enhancer, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let e = if path.ends_with(".onnx") {
        Enhancer::from_onnx(variant, &bytes)
    } else {
        Enhancer::new(variant, &bytes)
    };
    e.map_err(|e| e.to_string())
}

fn run(args: &[String]) -> Result<(), String> {
    if args.len() < 5 {
        return Err(
            "usage: coroom-denoise-run <medium|large> <weights.q8|model.onnx> <in.f32> <out.f32> [tier]"
                .into(),
        );
    }
    let variant = match args[1].as_str() {
        "medium" | "m" => Variant::Medium,
        "large" | "l" => Variant::Large,
        v => return Err(format!("unknown variant {v}")),
    };
    let mut enh = load(variant, &args[2])?;
    if let Some(name) = args.get(5) {
        let tier = Tier::parse(name).ok_or(format!("unknown tier {name}"))?;
        enh.set_tier(tier).map_err(|e| e.to_string())?;
    }
    let raw = std::fs::read(&args[3]).map_err(|e| format!("{}: {e}", args[3]))?;
    let input: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let hop = enh.frame_size();
    let frames = input.len() / hop;
    let silence = vec![0.0f32; hop];
    let mut scratch = vec![0.0f32; hop];
    for _ in 0..128 {
        enh.process(&silence, &mut scratch);
    }
    enh.reset();
    let mut output = vec![0.0f32; frames * hop];
    let mut times = Vec::with_capacity(frames);
    let start = Instant::now();
    for (i, o) in input.chunks_exact(hop).zip(output.chunks_exact_mut(hop)) {
        let t = Instant::now();
        enh.process(i, o);
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let total = start.elapsed().as_secs_f64();
    let bytes: Vec<u8> = output.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&args[4], bytes).map_err(|e| format!("{}: {e}", args[4]))?;
    let period = hop as f64 / 48.0;
    eprintln!(
        "tier {} frames {} hop {} ({:.3} ms budget)",
        enh.tier().name(),
        frames,
        hop,
        period
    );
    if frames > 200 {
        let mut ss = times[200..].to_vec();
        ss.sort_by(f64::total_cmp);
        let p = |q: f64| ss[(ss.len() as f64 * q) as usize];
        let mean = ss.iter().sum::<f64>() / ss.len() as f64;
        eprintln!(
            "steady state [200..{frames}]: mean {mean:.3} p50 {:.3} p95 {:.3} p99 {:.3} max {:.3} ms (RTF p50 {:.4})",
            p(0.50),
            p(0.95),
            p(0.99),
            ss[ss.len() - 1],
            p(0.50) / period
        );
    }
    eprintln!(
        "wall {:.3} s for {:.3} s of audio",
        total,
        frames as f64 * period / 1e3
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
