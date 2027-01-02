use crate::vae::expr::{self, Env, Value};
use anyhow::{Context, Result, anyhow, ensure};
use kir::nest::{Nest, Scope, Tensor};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Step {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub call: Option<String>,
    #[serde(rename = "let", skip_serializing_if = "Vec::is_empty")]
    pub lets: Vec<(String, String)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repeat: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub var: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub when: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub needs: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Blocks {
    pub functions: BTreeMap<String, String>,
    pub block: BTreeMap<String, Vec<Step>>,
}

pub type Symbols = BTreeMap<String, f64>;
pub type Tensors = BTreeMap<String, Tensor>;

#[derive(Clone, Debug)]
pub struct Launch {
    pub nest: Nest,
    pub symbols: Symbols,
}

#[derive(Clone, Debug, Default)]
pub struct Program {
    pub launches: Vec<Launch>,
}

pub fn bind(lets: &[(String, String)], env: &Env) -> Result<Env> {
    let mut env = env.clone();
    for (k, v) in lets {
        let value = match v.strip_prefix('\'').and_then(|v| v.strip_suffix('\'')) {
            Some(text) => Value::Text(expr::interpolate(text, &env)?),
            None => expr::eval(v, &env)?,
        };
        env.insert(k.clone(), value);
    }
    Ok(env)
}

impl Blocks {
    pub fn program(&self, entry: &str, env: &Env, has: &dyn Fn(&str) -> bool) -> Result<Program> {
        let mut p = Program::default();
        self.unroll(entry, env, has, 0, &mut p).with_context(|| format!("block {entry}"))?;
        Ok(p)
    }

    fn unroll(&self, name: &str, env: &Env, has: &dyn Fn(&str) -> bool, depth: usize, out: &mut Program) -> Result<()> {
        ensure!(depth < 16, "block {name} nests too deep");
        for s in self.block.get(name).with_context(|| format!("block {name} is not defined"))? {
            for i in 0..s.repeat.as_deref().map_or(Ok(1), |r| expr::count(r, env))? {
                let mut env = env.clone();
                env.extend(s.var.clone().map(|v| (v, Value::Num(i as f64))));
                let env = bind(&s.lets, &env)?;
                let skip = s.when.as_deref().map_or(Ok(false), |w| expr::number(w, &env).map(|v| v == 0.0))?;
                let missing = s.needs.as_deref().map_or(Ok(false), |n| expr::interpolate(n, &env).map(|n| !has(&n)))?;
                if skip || missing {
                    continue;
                }
                match (&s.run, &s.call) {
                    (Some(text), None) => out.launches.push(self.launch(text, &env)?),
                    (None, Some(block)) => self.unroll(block, &env, has, depth + 1, out)?,
                    _ => anyhow::bail!("a step of block {name} has exactly one of run and call"),
                }
            }
        }
        Ok(())
    }

    fn launch(&self, text: &str, env: &Env) -> Result<Launch> {
        let text = kir::nest::expand(&expr::interpolate(text, env)?, &self.functions).map_err(|e| anyhow!(e))?;
        let nest = Nest::parse(&text).map_err(|e| anyhow!(e))?;
        let known = |n: String| env.get(&n).and_then(|v| v.num().ok()).map(|v| (n, v));
        let symbols = nest.symbols().into_iter().filter_map(known).collect();
        Ok(Launch { nest, symbols })
    }
}

impl Program {
    pub fn reads(&self) -> BTreeSet<String> {
        self.launches.iter().flat_map(|l| l.nest.buffers()).collect()
    }

    pub fn check(&self, known: &dyn Fn(&str) -> bool) -> Result<()> {
        let mut written = BTreeSet::new();
        for l in &self.launches {
            for b in l.nest.buffers() {
                ensure!(written.contains(&b) || known(&b), "{:?} reads {b}, which is neither a weight nor written before", l.nest.text);
            }
            written.insert(l.nest.out.buf.clone());
        }
        Ok(())
    }

    pub fn run(&self, weights: &Tensors, state: &mut Tensors, symbols: &Symbols) -> Result<()> {
        for l in &self.launches {
            let made = l.nest.run(&World { tensors: [state, weights], symbols: [&l.symbols, symbols] }).map_err(|e| anyhow!(e))?;
            state.insert(l.nest.out.buf.clone(), made);
        }
        Ok(())
    }
}

pub struct World<'a> {
    pub tensors: [&'a Tensors; 2],
    pub symbols: [&'a Symbols; 2],
}

impl Scope for World<'_> {
    fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.iter().find_map(|t| t.get(name))
    }

    fn symbol(&self, name: &str) -> Option<f64> {
        self.symbols.iter().find_map(|s| s.get(name)).copied()
    }
}
