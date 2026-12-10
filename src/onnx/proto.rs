use crate::Error;
use std::collections::HashMap;

pub enum Value<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
    Fixed,
}

pub struct Fields<'a> {
    buf: &'a [u8],
    pos: usize,
}

fn bad(what: &str) -> Error {
    Error::Onnx(format!("malformed protobuf ({what})"))
}

impl<'a> Fields<'a> {
    pub fn new(buf: &'a [u8]) -> Fields<'a> {
        Fields { buf, pos: 0 }
    }

    fn varint(&mut self) -> Result<u64, Error> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = *self.buf.get(self.pos).ok_or_else(|| bad("varint"))?;
            self.pos += 1;
            v |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err(bad("varint too long"))
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], Error> {
        let end = self.pos.checked_add(len).ok_or_else(|| bad("length"))?;
        let s = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| bad("truncated"))?;
        self.pos = end;
        Ok(s)
    }

    pub fn next_field(&mut self) -> Result<Option<(u64, Value<'a>)>, Error> {
        if self.pos >= self.buf.len() {
            return Ok(None);
        }
        let key = self.varint()?;
        let value = match key & 7 {
            0 => Value::Varint(self.varint()?),
            1 => {
                self.take(8)?;
                Value::Fixed
            }
            2 => {
                let len = usize::try_from(self.varint()?).map_err(|_| bad("length"))?;
                Value::Bytes(self.take(len)?)
            }
            5 => {
                self.take(4)?;
                Value::Fixed
            }
            _ => return Err(bad("wire type")),
        };
        Ok(Some((key >> 3, value)))
    }
}

fn text(b: &[u8]) -> Result<&str, Error> {
    std::str::from_utf8(b).map_err(|_| bad("utf-8"))
}

pub struct Node<'a> {
    pub name: &'a str,
    pub op: &'a str,
    pub inputs: Vec<&'a str>,
}

pub struct Tensor<'a> {
    pub dims: Vec<u64>,
    pub dtype: u64,
    pub raw: Option<&'a [u8]>,
    pub floats: Vec<f32>,
}

impl Tensor<'_> {
    pub fn values(&self) -> Result<Vec<f32>, Error> {
        if self.dtype != 1 {
            return Err(Error::Onnx("tensor is not float32".into()));
        }
        match self.raw {
            Some(r) if r.len() % 4 == 0 => Ok(r
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            Some(_) => Err(bad("raw_data length")),
            None => Ok(self.floats.clone()),
        }
    }
}

pub struct Graph<'a> {
    pub nodes: Vec<Node<'a>>,
    pub inits: HashMap<&'a str, Tensor<'a>>,
}

fn node(buf: &[u8]) -> Result<Node<'_>, Error> {
    let mut n = Node {
        name: "",
        op: "",
        inputs: Vec::new(),
    };
    let mut f = Fields::new(buf);
    while let Some((num, v)) = f.next_field()? {
        if let Value::Bytes(b) = v {
            match num {
                1 => n.inputs.push(text(b)?),
                3 => n.name = text(b)?,
                4 => n.op = text(b)?,
                _ => {}
            }
        }
    }
    Ok(n)
}

fn tensor(buf: &[u8]) -> Result<(&str, Tensor<'_>), Error> {
    let mut t = Tensor {
        dims: Vec::new(),
        dtype: 0,
        raw: None,
        floats: Vec::new(),
    };
    let mut name = "";
    let mut f = Fields::new(buf);
    while let Some((num, v)) = f.next_field()? {
        match (num, v) {
            (1, Value::Varint(d)) => t.dims.push(d),
            (1, Value::Bytes(b)) => {
                let mut p = Fields::new(b);
                while p.pos < b.len() {
                    t.dims.push(p.varint()?);
                }
            }
            (2, Value::Varint(d)) => t.dtype = d,
            (4, Value::Bytes(b)) => t.floats.extend(
                b.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
            ),
            (8, Value::Bytes(b)) => name = text(b)?,
            (9, Value::Bytes(b)) => t.raw = Some(b),
            (13 | 14, _) => {
                return Err(Error::Onnx("external tensor data is not supported".into()));
            }
            _ => {}
        }
    }
    Ok((name, t))
}

pub fn graph(model: &[u8]) -> Result<Graph<'_>, Error> {
    let mut f = Fields::new(model);
    let mut body = None;
    while let Some((num, v)) = f.next_field()? {
        if let (7, Value::Bytes(b)) = (num, v) {
            body = Some(b);
        }
    }
    let body = body.ok_or_else(|| Error::Onnx("model has no graph".into()))?;
    let mut g = Graph {
        nodes: Vec::new(),
        inits: HashMap::new(),
    };
    let mut f = Fields::new(body);
    while let Some((num, v)) = f.next_field()? {
        match (num, v) {
            (1, Value::Bytes(b)) => g.nodes.push(node(b)?),
            (5, Value::Bytes(b)) => {
                let (name, t) = tensor(b)?;
                g.inits.insert(name, t);
            }
            _ => {}
        }
    }
    Ok(g)
}
