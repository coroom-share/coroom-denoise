use crate::Error;
use crate::blob::MAGIC;
use crate::config::{Config, F1};
use crate::model::{NR, packed_index, packed_size};

fn lround(x: f32) -> i64 {
    if x >= 0.0 {
        (x + 0.5).floor() as i64
    } else {
        -((-x + 0.5).floor() as i64)
    }
}

struct Walker<'a> {
    src: &'a [f32],
    off: usize,
    out: Vec<u8>,
}

impl Walker<'_> {
    fn take(&mut self, n: usize) -> Result<&[f32], Error> {
        let s = self
            .src
            .get(self.off..self.off + n)
            .ok_or_else(|| Error::Onnx("weight stream too short".into()))?;
        self.off += n;
        Ok(s)
    }

    fn floats(&mut self, n: usize) -> Result<(), Error> {
        let mut bytes = Vec::with_capacity(n * 4);
        for v in self.take(n)? {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.out.extend_from_slice(&bytes);
        Ok(())
    }

    fn layer(&mut self, n: usize, k: usize, bias: bool) -> Result<(), Error> {
        let w = self.take(n * k)?.to_vec();
        let mut packed = vec![0i8; packed_size(k, n.div_ceil(NR) * NR)];
        let mut scales = Vec::with_capacity(n);
        for (r, row) in w.chunks_exact(k).enumerate() {
            let mx = row.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let s = if mx == 0.0 { 1.0 } else { mx / 127.0 };
            for (c, &v) in row.iter().enumerate() {
                packed[packed_index(k, r, c)] = lround(v / s).clamp(-127, 127) as i8;
            }
            scales.push(s);
        }
        self.out.extend(packed.iter().map(|&b| b as u8));
        self.out.extend(scales.iter().flat_map(|s| s.to_le_bytes()));
        if bias {
            self.floats(n)?;
        }
        Ok(())
    }
}

pub fn q8_blob(src: &[f32], cfg: &Config) -> Result<Vec<u8>, Error> {
    let (c1, c2, f2) = (cfg.c1, cfg.c2, cfg.f2);
    let mut w = Walker {
        src,
        off: 0,
        out: Vec::new(),
    };
    w.out.extend_from_slice(MAGIC);
    w.out.extend_from_slice(&1u32.to_le_bytes());
    w.floats(c1 * 16 + c1)?;
    for _ in 0..cfg.enc_blocks {
        w.layer(c1, 3 * c1, true)?;
    }
    w.layer(f2, F1, false)?;
    w.layer(c2, c1, true)?;
    for blk in 0..cfg.rf_blocks {
        w.layer(3 * c2, c2, true)?;
        w.layer(3 * c2, c2, true)?;
        w.layer(c2, c2, true)?;
        w.layer(3 * c2, c2, false)?;
        w.layer(c2, c2, true)?;
        if blk == 0 {
            w.floats(f2 * c2)?;
        }
    }
    w.layer(F1, f2, false)?;
    w.layer(c1, c2, true)?;
    for _ in 0..cfg.enc_blocks {
        w.layer(c1, 2 * c1, true)?;
        w.layer(c1, 3 * c1, true)?;
    }
    w.layer(c1, 2 * c1, true)?;
    w.floats(c1 * 16 + 2)?;
    if w.off != src.len() {
        return Err(Error::Onnx("weight stream has trailing data".into()));
    }
    Ok(w.out)
}
