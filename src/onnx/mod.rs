mod export;
mod proto;
mod quantize;

use crate::Error;
use crate::config::Config;

pub fn to_q8(model: &[u8], cfg: &Config) -> Result<Vec<u8>, Error> {
    let g = proto::graph(model)?;
    let stream = export::fp32_stream(&g, cfg)?;
    quantize::q8_blob(&stream, cfg)
}
