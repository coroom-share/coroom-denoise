use crate::Error;
use crate::config::{Config, PRE_K};
use crate::model::{
    Gru, Model, QLayer, RfBlock, Wino, derive_wino, pack_pre, packed_size, row_sums,
};

pub const MAGIC: &[u8; 8] = b"FM_W8_03";

struct Reader<'a> {
    data: &'a [u8],
    off: usize,
}

impl<'a> Reader<'a> {
    fn bytes(&mut self, len: usize) -> Result<&'a [u8], Error> {
        let end = self.off.checked_add(len).ok_or(Error::Truncated)?;
        let s = self.data.get(self.off..end).ok_or(Error::Truncated)?;
        self.off = end;
        Ok(s)
    }

    fn f32s(&mut self, count: usize) -> Result<Vec<f32>, Error> {
        let b = self.bytes(count * 4)?;
        Ok(b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    fn layer(&mut self, n: usize, k: usize, bias: bool) -> Result<QLayer, Error> {
        let w: Vec<i8> = self
            .bytes(packed_size(k, n))?
            .iter()
            .map(|&b| b as i8)
            .collect();
        let scales = self.f32s(n)?;
        let bias = if bias { Some(self.f32s(n)?) } else { None };
        Ok(QLayer {
            n,
            k,
            row_sums: row_sums(&w, n, k),
            w,
            scales,
            bias,
        })
    }

    fn wino(&mut self, c: usize) -> Result<Wino, Error> {
        let mut layer = self.layer(c, 3 * c, true)?;
        let bias = layer.bias.take().unwrap_or_default();
        Ok(Wino {
            parts: derive_wino(&layer, c),
            bias,
        })
    }

    fn gru(&mut self, d: usize) -> Result<Gru, Error> {
        let ih = self.layer(3 * d, d, true)?;
        let hh = self.layer(3 * d, d, true)?;
        let b_sum = match (&ih.bias, &hh.bias) {
            (Some(a), Some(b)) => a.iter().zip(b).map(|(x, y)| x + y).collect(),
            _ => return Err(Error::Truncated),
        };
        Ok(Gru { ih, hh, b_sum })
    }
}

pub fn parse(cfg: Config, data: &[u8]) -> Result<Model, Error> {
    if data.len() < 12 || &data[..8] != MAGIC {
        return Err(Error::BadMagic);
    }
    let mut r = Reader { data, off: 12 };
    let (c1, c2, f2) = (cfg.c1, cfg.c2, cfg.f2);
    let f1 = crate::config::F1;
    let pre = r.f32s(c1 * PRE_K)?;
    let pre_b = r.f32s(c1)?;
    let enc = (0..cfg.enc_blocks)
        .map(|_| r.wino(c1))
        .collect::<Result<Vec<_>, _>>()?;
    let rf_pre_lin = r.layer(f2, f1, false)?;
    let rf_pre_conv = r.layer(c2, c1, true)?;
    let mut rf = Vec::with_capacity(cfg.rf_blocks);
    for blk in 0..cfg.rf_blocks {
        let gru = r.gru(c2)?;
        let rnn_fc = r.layer(c2, c2, true)?;
        let qkv = r.layer(3 * c2, c2, false)?;
        let attn_fc = r.layer(c2, c2, true)?;
        let pe = if blk == 0 {
            Some(r.f32s(f2 * c2)?)
        } else {
            None
        };
        rf.push(RfBlock {
            gru,
            rnn_fc,
            qkv,
            attn_fc,
            pe,
        });
    }
    let rf_post_lin = r.layer(f1, f2, false)?;
    let rf_post_conv = r.layer(c1, c2, true)?;
    let mut dec_1x1 = Vec::new();
    let mut dec_3x3 = Vec::new();
    for _ in 0..cfg.enc_blocks {
        dec_1x1.push(r.layer(c1, 2 * c1, true)?);
        dec_3x3.push(r.wino(c1)?);
    }
    let dec_post = r.layer(c1, 2 * c1, true)?;
    let up_w = r.f32s(c1 * 2 * 8)?;
    let up_b = r.f32s(2)?;
    if r.off != data.len() {
        return Err(Error::SizeMismatch);
    }
    Ok(Model {
        cfg,
        pre_w: pack_pre(&pre, c1),
        pre_b,
        enc,
        rf_pre_lin,
        rf_pre_conv,
        rf,
        rf_post_lin,
        rf_post_conv,
        dec_1x1,
        dec_3x3,
        dec_post,
        up_w,
        up_b,
    })
}
