use super::proto::{Graph, Tensor};
use crate::Error;
use crate::config::{Config, F1};

fn missing(what: &str) -> Error {
    Error::Onnx(format!("missing {what}"))
}

struct Out<'a> {
    g: &'a Graph<'a>,
    data: Vec<f32>,
}

impl<'a> Out<'a> {
    fn tensor(&self, name: &str) -> Result<&'a Tensor<'a>, Error> {
        self.g.inits.get(name).ok_or_else(|| missing(name))
    }

    fn put(&mut self, t: &Tensor, numel: usize) -> Result<Vec<f32>, Error> {
        let v = t.values()?;
        if v.len() != numel || t.dims.iter().product::<u64>() != numel as u64 {
            return Err(Error::Onnx(
                "tensor shape does not match the variant".into(),
            ));
        }
        Ok(v)
    }

    fn init(&mut self, name: &str, numel: usize) -> Result<(), Error> {
        let v = self.put(self.tensor(name)?, numel)?;
        self.data.extend_from_slice(&v);
        Ok(())
    }

    fn matmul_t(&mut self, sub: &str, rows: usize, cols: usize) -> Result<(), Error> {
        let t = self
            .g
            .nodes
            .iter()
            .filter(|n| n.op == "MatMul" && n.name.contains(sub))
            .find_map(|n| n.inputs.get(1).and_then(|w| self.g.inits.get(w)))
            .ok_or_else(|| missing(sub))?;
        if t.dims != [rows as u64, cols as u64] {
            return Err(Error::Onnx(format!("unexpected shape for {sub}")));
        }
        let v = self.put(t, rows * cols)?;
        for c in 0..cols {
            self.data.extend((0..rows).map(|r| v[r * cols + c]));
        }
        Ok(())
    }

    fn gru(&mut self, blk: usize, d: usize) -> Result<(), Error> {
        let target = format!("/rf_block.{blk}/rnn/GRU");
        let n = self
            .g
            .nodes
            .iter()
            .find(|n| n.op == "GRU" && n.name == target)
            .ok_or_else(|| missing(&target))?;
        let input = |i: usize| -> Result<&'a Tensor<'a>, Error> {
            let name = n.inputs.get(i).ok_or_else(|| missing("GRU input"))?;
            self.g.inits.get(*name).ok_or_else(|| missing(name))
        };
        let (wih, whh, b) = (input(1)?, input(2)?, input(3)?);
        let wih = self.put(wih, 3 * d * d)?;
        let whh = self.put(whh, 3 * d * d)?;
        let b = self.put(b, 6 * d)?;
        for (w, bias) in [(&wih, &b[..3 * d]), (&whh, &b[3 * d..])] {
            for gate in [1, 0, 2] {
                self.data
                    .extend_from_slice(&w[gate * d * d..(gate + 1) * d * d]);
            }
            for gate in [1, 0, 2] {
                self.data.extend_from_slice(&bias[gate * d..(gate + 1) * d]);
            }
        }
        Ok(())
    }
}

pub fn fp32_stream(g: &Graph, cfg: &Config) -> Result<Vec<f32>, Error> {
    let (c1, c2, f2) = (cfg.c1, cfg.c2, cfg.f2);
    let mut o = Out {
        g,
        data: Vec::new(),
    };
    o.init("enc_pre.0.weight", c1 * 16)?;
    o.init("enc_pre.0.bias", c1)?;
    for i in 0..cfg.enc_blocks {
        o.init(&format!("encoder.{i}.0.weight"), c1 * c1 * 3)?;
        o.init(&format!("encoder.{i}.0.bias"), c1)?;
    }
    o.matmul_t("/rf_pre/rf_pre.0/MatMul", F1, f2)?;
    o.init("rf_pre.1.weight", c2 * c1)?;
    o.init("rf_pre.1.bias", c2)?;
    for i in 0..cfg.rf_blocks {
        o.gru(i, c2)?;
        o.init(&format!("/rf_block.{i}/rnn_fc/MatMul_weight"), c2 * c2)?;
        o.init(&format!("rf_block.{i}.rnn_fc.bias"), c2)?;
        o.matmul_t(&format!("/rf_block.{i}/attn/qkv/MatMul"), c2, 3 * c2)?;
        o.init(&format!("/rf_block.{i}/attn_fc/MatMul_weight"), c2 * c2)?;
        o.init(&format!("rf_block.{i}.attn_fc.bias"), c2)?;
        if i == 0 {
            o.init("rf_block.0.pe", f2 * c2)?;
        }
    }
    o.matmul_t("/rf_post/rf_post.0/MatMul", f2, F1)?;
    o.init("rf_post.1.weight", c1 * c2)?;
    o.init("rf_post.1.bias", c1)?;
    for i in 0..cfg.enc_blocks {
        o.init(&format!("decoder.{i}.0.weight"), c1 * 2 * c1)?;
        o.init(&format!("decoder.{i}.0.bias"), c1)?;
        o.init(&format!("decoder.{i}.2.weight"), c1 * c1 * 3)?;
        o.init(&format!("decoder.{i}.2.bias"), c1)?;
    }
    o.init("dec_post.0.weight", c1 * 2 * c1)?;
    o.init("dec_post.0.bias", c1)?;
    o.init("dec_post.2.weight", c1 * 16)?;
    o.init("dec_post.2.bias", 2)?;
    Ok(o.data)
}
