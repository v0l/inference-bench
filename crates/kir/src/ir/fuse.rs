use super::{Buffer, Kernel, Scope, Space, Stage};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Decision {
    InTile,
    Recompute { blocks: u64, reread_bytes: u64 },
    Split(String),
}

fn reads_whole(k: &Kernel, buf: &str) -> Result<bool, String> {
    let b = k.buffer(buf).ok_or_else(|| format!("kernel {} reads no {buf}", k.name))?;
    let [width] = b.dims.as_slice() else { return Ok(false) };
    let mut whole = false;
    for s in &k.body {
        Stage::walk(std::slice::from_ref(s), &mut |st| {
            if let Stage::Loop { axis, body, .. } = st
                && body.iter().any(|x| matches!(x, Stage::Dot { b, .. } if b.buf == buf))
                && k.extent(axis).ok() == Some(*width)
            {
                whole = true;
            }
        });
    }
    Ok(whole)
}

pub fn decide(producer: &Kernel, consumer: &Kernel, value: &str, input: &str) -> Result<Decision, String> {
    if !producer.writes(value) {
        return Ok(Decision::Split(format!("{} writes no {value}", producer.name)));
    }
    if !consumer.reads(input) {
        return Ok(Decision::Split(format!("{} reads no {input}", consumer.name)));
    }
    if !producer.is_light() {
        return Ok(Decision::Split(format!("{} and {} are both heavy", producer.name, consumer.name)));
    }
    if producer.blocks()? != 1 {
        return Ok(Decision::Split(format!("{} spans {} blocks; a consumer block needs every one", producer.name, producer.blocks()?)));
    }
    if !reads_whole(consumer, input)? {
        return Ok(Decision::Split(format!("{} reads only part of {input}", consumer.name)));
    }
    let blocks = consumer.blocks()?;
    if blocks == 1 {
        return Ok(Decision::InTile);
    }
    let inputs: u64 = producer.buffers.iter().filter(|b| b.name != value && producer.reads(&b.name)).map(Buffer::bytes).sum();
    Ok(Decision::Recompute { blocks, reread_bytes: (blocks - 1) * inputs })
}

pub fn recompute(consumer: Kernel, producer: &Kernel, value: &str, input: &str) -> Result<Kernel, String> {
    match decide(producer, &consumer, value, input)? {
        Decision::Split(reason) => return Err(format!("pass fuse: {} cannot take {} as a prologue: {reason}", consumer.name, producer.name)),
        Decision::InTile | Decision::Recompute { .. } => {}
    }
    let mut k = consumer;
    for a in &producer.axes {
        match k.axes.iter().find(|b| b.name == a.name) {
            Some(b) if k.extent(&b.name)? == producer.extent(&a.name)? => {}
            Some(b) => return Err(format!("pass fuse: axis {} is {} in {} and {} in {}", a.name, b.extent, k.name, a.extent, producer.name)),
            None => k.axes.push(a.clone()),
        }
    }
    let slot = k.buffers.iter().position(|b| b.name == input).expect("decide checked the read");
    if k.buffer(value).is_some() {
        return Err(format!("pass fuse: {} already has a buffer {value}", k.name));
    }
    let staged = Buffer { name: value.to_string(), space: Space::Staged, ..k.buffers[slot].clone() };
    k.buffers[slot] = staged;
    let body = Stage::rename_buf(std::mem::take(&mut k.body), input, value);
    let mut extra = Vec::new();
    for b in producer.buffers.iter().filter(|b| b.name != value) {
        match k.buffer(&b.name) {
            Some(have) if have == b => {}
            Some(_) => return Err(format!("pass fuse: {} and {} disagree on buffer {}", k.name, producer.name, b.name)),
            None => extra.push(b.clone()),
        }
    }
    k.buffers.splice(slot..slot, extra);
    k.consts.extend(producer.consts.iter().filter(|(n, _)| k.constant(n).is_none()).cloned().collect::<Vec<_>>());
    k.body = producer.body.iter().cloned().chain([Stage::Barrier { scope: Scope::Block }]).chain(body).collect();
    Ok(k)
}
