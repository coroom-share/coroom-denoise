use crate::config::{Config, PRE_K};

pub const NR: usize = 8;

pub struct QLayer {
    pub n: usize,
    pub k: usize,
    pub w: Vec<i8>,
    pub scales: Vec<f32>,
    pub row_sums: Vec<i32>,
    pub bias: Option<Vec<f32>>,
}

pub struct Wino {
    pub parts: [QLayer; 4],
    pub bias: Vec<f32>,
}

pub struct Gru {
    pub ih: QLayer,
    pub hh: QLayer,
    pub b_sum: Vec<f32>,
}

pub struct RfBlock {
    pub gru: Gru,
    pub rnn_fc: QLayer,
    pub qkv: QLayer,
    pub attn_fc: QLayer,
    pub pe: Option<Vec<f32>>,
}

pub struct Model {
    pub cfg: Config,
    pub pre_w: Vec<f32>,
    pub pre_b: Vec<f32>,
    pub enc: Vec<Wino>,
    pub rf_pre_lin: QLayer,
    pub rf_pre_conv: QLayer,
    pub rf: Vec<RfBlock>,
    pub rf_post_lin: QLayer,
    pub rf_post_conv: QLayer,
    pub dec_1x1: Vec<QLayer>,
    pub dec_3x3: Vec<Wino>,
    pub dec_post: QLayer,
    pub up_w: Vec<f32>,
    pub up_b: Vec<f32>,
}

pub fn packed_size(k: usize, n: usize) -> usize {
    k.div_ceil(4) * 4 * n.div_ceil(NR) * NR
}

pub fn packed_index(k: usize, row: usize, col: usize) -> usize {
    let groups = k.div_ceil(4);
    (row / NR) * groups * NR * 4 + (col / 4) * NR * 4 + (row % NR) * 4 + col % 4
}

pub fn row_sums(w: &[i8], n: usize, k: usize) -> Vec<i32> {
    (0..n)
        .map(|r| (0..k).map(|c| w[packed_index(k, r, c)] as i32).sum())
        .collect()
}

pub fn unpack_row(layer: &QLayer, row: usize, out: &mut [f32]) {
    let s = layer.scales[row];
    for (c, o) in out.iter_mut().enumerate().take(layer.k) {
        *o = s * layer.w[packed_index(layer.k, row, c)] as f32;
    }
}

pub fn pack_w(w: &[f32], n: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    let scales: Vec<f32> = (0..n)
        .map(|r| {
            let m = w[r * k..(r + 1) * k]
                .iter()
                .fold(0.0f32, |m, &v| if v.abs() > m { v.abs() } else { m });
            if m == 0.0 { 1.0 } else { m / 127.0 }
        })
        .collect();
    let mut packed = vec![0i8; packed_size(k, n)];
    for r in 0..n {
        for c in 0..k {
            let q = (w[r * k + c] / scales[r]).round() as i32;
            packed[packed_index(k, r, c)] = q.clamp(-127, 127) as i8;
        }
    }
    (packed, scales)
}

pub fn derive_wino(layer: &QLayer, ci: usize) -> [QLayer; 4] {
    let co = layer.n;
    let mut row = vec![0.0f32; layer.k];
    let mut g: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; co * ci]);
    for n in 0..co {
        unpack_row(layer, n, &mut row);
        for c in 0..ci {
            let (w0, w1, w2) = (row[c * 3], row[c * 3 + 1], row[c * 3 + 2]);
            g[0][n * ci + c] = w0;
            g[1][n * ci + c] = 0.5 * (w0 + w1 + w2);
            g[2][n * ci + c] = 0.5 * (w0 - w1 + w2);
            g[3][n * ci + c] = w2;
        }
    }
    g.map(|m| {
        let (w, scales) = pack_w(&m, co, ci);
        QLayer {
            n: co,
            k: ci,
            row_sums: Vec::new(),
            w,
            scales,
            bias: None,
        }
    })
}

pub fn pack_pre(w: &[f32], c1: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; c1 * PRE_K];
    for n in 0..c1 {
        for k in 0..PRE_K {
            out[k * c1 + n] = w[n * PRE_K + k];
        }
    }
    out
}
