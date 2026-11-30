use super::{Access, Buffer, Form, Ix, Kernel, Owner, Region, Schedule, Scope, Space, Stage};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Decision {
    InTile,
    Recompute { blocks: u64, reread_bytes: u64 },
    Split(String),
}

fn reads_whole(k: &Kernel, buf: &str) -> Result<bool, String> {
    let b = k.buffer(buf).ok_or_else(|| format!("kernel {} reads no {buf}", k.name))?;
    let width = match b.dims.as_slice() {
        [w] => *w,
        [_, w] if k.regions.iter().any(|r| r.bufs[0] == buf) => *w,
        _ => return Ok(false),
    };
    let mut whole = false;
    for s in &k.body {
        Stage::walk(std::slice::from_ref(s), &mut |st| {
            if let Stage::Loop { axis, body, .. } = st
                && k.extent(axis).ok() == Some(width)
                && Stage::any(body, &|x| matches!(x, Stage::Dot { b, .. } if b.buf == buf) || matches!(x, Stage::Load { src, .. } if src.buf == buf))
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
    if let Some(region) = consumer.regions.iter().find(|r| r.bufs[0] == input).cloned() {
        return recompute_rows(consumer, producer, value, input, &region);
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

fn recompute_rows(consumer: Kernel, producer: &Kernel, value: &str, input: &str, region: &Region) -> Result<Kernel, String> {
    let mut k = consumer;
    let src = k.buffer(input).cloned().expect("decide checked the read");
    let rows = region.rows;
    let width = src.dims[1];
    if producer.buffers.iter().any(|b| b.name == input && b.dims != [width]) {
        return Err(format!("pass fuse: {} reads rows of {width}, {} normalises another width", k.name, producer.name));
    }
    if k.buffer(value).is_some() {
        return Err(format!("pass fuse: {} already has a buffer {value}", k.name));
    }
    let row = region.at.subst("r", &Ix::var("pr"));
    let lift_row = |a: Access| -> Access {
        if a.buf == input {
            Access { map: std::iter::once(Ix::var("m")).chain(a.map).collect(), ..a }
        } else if a.buf == value {
            Access { map: std::iter::once(Ix::var("pr")).chain(a.map).collect(), ..a }
        } else {
            a
        }
    };
    let mut per_row = vec![Stage::Let { var: "m".into(), value: row }];
    per_row.extend(Stage::map_access(producer.body.clone(), &lift_row));
    let pro = Stage::Loop { var: "pr".into(), axis: "rows".into(), start: Ix::lit(0), end: Ix::lit(rows as i64), step: Ix::lit(1), schedule: Schedule::Serial, owner: Owner::Block, body: per_row };
    let staged = Buffer::flat(value, Space::Staged, &[rows, width], Form::F32)?;
    let err = std::cell::RefCell::new(None);
    let body = Stage::map_access(std::mem::take(&mut k.body), &|a| {
        if a.buf != input {
            return a;
        }
        match region.at.unify(&a.map[0], "r") {
            Some(Some(local)) => Access { buf: value.to_string(), map: vec![local, a.map[1].clone()], width: a.width },
            _ => {
                err.borrow_mut().get_or_insert(format!("pass fuse: {} reads {input} at {} outside its row region", k.name, a.map[0]));
                a
            }
        }
    });
    if let Some(e) = err.into_inner() {
        return Err(e);
    }
    for b in producer.buffers.iter().filter(|b| b.name != value && b.name != input) {
        match k.buffer(&b.name) {
            Some(have) if have == b => {}
            Some(_) => return Err(format!("pass fuse: {} and {} disagree on buffer {}", k.name, producer.name, b.name)),
            None => k.buffers.push(b.clone()),
        }
    }
    k.buffers.push(staged);
    k.consts.extend(producer.consts.iter().filter(|(n, _)| k.constant(n).is_none()).cloned().collect::<Vec<_>>());
    k.regions.retain(|r| r.bufs[0] != input);
    let at = body.iter().position(|s| !matches!(s, Stage::Let { .. })).unwrap_or(body.len());
    let mut out: Vec<Stage> = body[..at].to_vec();
    out.push(pro);
    out.push(Stage::Barrier { scope: Scope::Block });
    out.extend(body[at..].iter().cloned());
    k.body = out;
    Ok(k)
}
