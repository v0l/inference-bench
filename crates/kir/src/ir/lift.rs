use super::{Access, Axis, Buffer, By, Form, Grid, Ix, Kernel, Owner, ReduceOp, Schedule, Scope, Space, Stage, reg};
use crate::compose::{Stage as Light, Tile};
use crate::expr::Expr;

pub fn axis(name: &str, extent: u64) -> Axis {
    Axis { name: name.to_string(), extent: Expr::Lit(extent.to_string()) }
}

pub fn width_to(e: &Expr, axis: &str) -> Expr {
    match e {
        Expr::Width => Expr::Name(axis.to_string()),
        Expr::Neg(a) => Expr::Neg(Box::new(width_to(a, axis))),
        Expr::Bin(op, a, b) => Expr::Bin(*op, Box::new(width_to(a, axis)), Box::new(width_to(b, axis))),
        Expr::Call(f, args) => Expr::Call(f, args.iter().map(|a| width_to(a, axis)).collect()),
        e => e.clone(),
    }
}

pub fn thread_loop(var: &str, axis: &str, body: Vec<Stage>) -> Stage {
    Stage::Loop { var: var.into(), axis: axis.into(), start: Ix::var("thread"), end: Ix::var(axis), step: Ix::var("threads"), schedule: Schedule::Thread, owner: Owner::Thread, body }
}

pub fn tile_map(tile: &Tile, var: &str) -> Result<Ix, String> {
    let mut out = Ix::lit(0);
    for (i, at) in tile.at.iter().enumerate() {
        let mode = tile.layout.mode(i).ok_or_else(|| format!("tile {} has no mode {i}", tile.layout))?;
        let leaves = mode.leaves();
        let [(_, stride)] = leaves.as_slice() else { return Err(format!("tile mode {mode} is not one leaf")) };
        let coord = match at.parse::<i64>() {
            Ok(v) => Ix::lit(v),
            Err(_) => Ix::var(var),
        };
        out = out.plus(coord.times(*stride as i64));
    }
    Ok(out)
}

pub fn domain(stages: &[Light], n: u64) -> Result<u64, String> {
    let tiles: Vec<&Tile> = stages
        .iter()
        .filter_map(|s| match s {
            Light::TileLoad { tile: Some(t), .. } | Light::TileStore { tile: Some(t), .. } => Some(t),
            _ => None,
        })
        .collect();
    match tiles.first() {
        None => Ok(n),
        Some(t) => {
            let d = t.layout.mode(0).map(|m| m.size()).ok_or_else(|| format!("tile {} has no modes", t.layout))?;
            if tiles.iter().any(|o| o.layout.mode(0).map(|m| m.size()) != Some(d)) {
                return Err("the epilogue tiles iterate different domains".into());
            }
            Ok(d)
        }
    }
}

pub struct Bufs<'a> {
    pub fragment: &'a str,
    pub acc: &'a str,
    pub store_form: &'a dyn Fn(&str) -> Form,
}

pub fn columns(stages: &[Light], var: &str, bufs: &Bufs) -> Result<Vec<Stage>, String> {
    let map = |tile: &Option<Tile>| -> Result<Vec<Ix>, String> {
        Ok(vec![match tile {
            Some(t) => tile_map(t, var)?,
            None => Ix::var(var),
        }])
    };
    let mut out = Vec::new();
    for s in stages {
        out.push(match s {
            Light::TileLoad { dst, src, tile, .. } => {
                let buf = if src == bufs.acc { bufs.fragment } else { src.as_str() };
                Stage::Load { dst: dst.clone(), src: Access::new(buf, map(tile)?), via: super::Via::Plain }
            }
            Light::Epilogue { dst, expr, .. } => Stage::Map { dst: dst.clone(), expr: expr.clone() },
            Light::TileStore { dst, value, tile } => Stage::Store { dst: Access::new(dst, map(tile)?), value: value.clone(), form: (bufs.store_form)(dst), by: By::Lane0 },
            s => return Err(format!("a column epilogue has no lowering for {s:?}")),
        });
    }
    Ok(out)
}

fn scalar(expr: &Expr, scalars: &[String], consts: &[&str], axis: &str) -> bool {
    let mut names = Vec::new();
    expr.names(&mut names);
    names.retain(|n| !consts.contains(&n.as_str()) && n != axis);
    names.iter().all(|n| scalars.contains(n))
}

pub fn light(name: &str, stages: &[Light], width: u64, warps: u32, consts: &[&str]) -> Result<Kernel, String> {
    const AXIS: &str = "k";
    const VAR: &str = "c";
    let mut body = Vec::new();
    let mut seg: Vec<Stage> = Vec::new();
    let mut scalars: Vec<String> = Vec::new();
    let mut bufs: Vec<(String, bool)> = Vec::new();
    let mut note = |n: &str, written: bool| {
        if let Some(b) = bufs.iter_mut().find(|(b, _)| b == n) {
            b.1 |= written;
        } else {
            bufs.push((n.to_string(), written));
        }
    };
    let at = || vec![Ix::var(VAR)];
    for s in stages {
        match s {
            Light::TileLoad { dst, src, tile: None, .. } => {
                note(src, false);
                seg.push(Stage::Load { dst: dst.clone(), src: Access::new(src, at()), via: super::Via::Plain });
            }
            Light::Epilogue { dst, expr, .. } => {
                let expr = width_to(expr, AXIS);
                if !scalars.is_empty() && scalar(&expr, &scalars, consts, AXIS) {
                    scalars.push(dst.clone());
                    body.push(Stage::Map { dst: dst.clone(), expr });
                } else {
                    seg.push(Stage::Map { dst: dst.clone(), expr });
                }
            }
            Light::BlockSum { dst, expr } => {
                let part = format!("{dst}_part");
                body.push(Stage::Map { dst: part.clone(), expr: Expr::Lit("0".into()) });
                seg.push(Stage::Map { dst: part.clone(), expr: Expr::Bin(crate::expr::Op::Add, Box::new(Expr::Name(part.clone())), Box::new(width_to(expr, AXIS))) });
                body.push(thread_loop(VAR, AXIS, std::mem::take(&mut seg)));
                body.push(Stage::Reduce { dst: reg(dst), value: reg(&part), scope: Scope::Block, op: ReduceOp::Sum });
                scalars.push(dst.clone());
            }
            Light::TileStore { dst, value, tile: None } => {
                note(dst, true);
                seg.push(Stage::Store { dst: Access::new(dst, at()), value: value.clone(), form: Form::F32, by: By::All });
            }
            s => return Err(format!("kernel {name}: a light row stage {s:?} has no IR lowering")),
        }
    }
    if !seg.is_empty() {
        body.push(thread_loop(VAR, AXIS, seg));
    }
    let buffers = bufs.iter().map(|(b, _)| Buffer::flat(b, Space::Global, &[width], Form::F32)).collect::<Result<_, _>>()?;
    Ok(Kernel {
        name: name.to_string(),
        axes: vec![axis(AXIS, width)],
        consts: Vec::new(),
        buffers,
        grid: Grid::new(AXIS, width, warps, 32),
        body,
        align: 0,
        regions: Vec::new(),
        hints: None,
        functions: Vec::new(),
    })
}
