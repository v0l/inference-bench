use crate::rdma::{LinkOptions, Transport};
use crate::spec::Spec;
use crate::stage::{bytes_f32, f32_bytes, generate};
use crate::weights::Checkpoint;
use crate::wire::{Chain, Input, Message, StageClient, StageHandler, StageServer};
use anyhow::{Context, Result, ensure};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const FRAME_SIZES: [usize; 7] = [0, 4, 20 * 1024, (1 << 20) - 3, 1 << 20, (1 << 20) + 1, 5 << 20];
pub const EMBED_LAYERS: [u32; 2] = [0, 1];

pub fn payload(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i * 31 + 7) as u8).collect()
}

pub fn prompt(n: usize, vocab: usize) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + 11) % vocab as u32).collect()
}

pub struct Fixture {
    pub hidden: usize,
    pub vocab: usize,
    pub layers: u32,
    embed: Vec<f32>,
    norm: Vec<f32>,
    head: Vec<f32>,
    eps: f32,
}

impl Fixture {
    pub fn load(dir: &Path) -> Result<Fixture> {
        let json = std::fs::read_to_string(dir.join("config.json")).with_context(|| dir.join("config.json").display().to_string())?;
        let spec = Spec::from_hf_config(&json)?;
        let ck = Checkpoint::open(dir)?;
        let root = ck.root();
        let (hidden, vocab) = (spec.dims.hidden, spec.dims.vocab);
        let embed_name = format!("{root}.embed_tokens.weight");
        let embed = ck.f32_values(&embed_name, &[vocab, hidden])?;
        let head = if spec.dims.tie_embeddings { embed.clone() } else { ck.f32_values("lm_head.weight", &[vocab, hidden])? };
        let offset = if spec.norm.unit_offset { 1.0 } else { 0.0 };
        let norm = ck.f32_values(&format!("{root}.norm.weight"), &[hidden])?.into_iter().map(|w| w + offset).collect();
        let layers = spec.layers.count as u32;
        ensure!(layers > EMBED_LAYERS[1], "{} has {layers} layers, the check needs at least two", dir.display());
        Ok(Fixture { hidden, vocab, layers, embed, norm, head, eps: spec.norm.eps as f32 })
    }

    pub fn embed(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(tokens.len() * self.hidden);
        for &t in tokens {
            ensure!((t as usize) < self.vocab, "token {t} is outside the vocabulary of {}", self.vocab);
            out.extend_from_slice(&self.embed[t as usize * self.hidden..(t as usize + 1) * self.hidden]);
        }
        Ok(out)
    }

    pub fn next_token(&self, last_row: &[f32]) -> u32 {
        let rms = (last_row.iter().map(|x| x * x).sum::<f32>() / self.hidden as f32 + self.eps).sqrt();
        let x: Vec<f32> = last_row.iter().zip(&self.norm).map(|(v, w)| v / rms * w).collect();
        let mut best = (0u32, f32::NEG_INFINITY);
        for (i, row) in self.head.chunks_exact(self.hidden).enumerate() {
            let logit: f32 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
            if logit > best.1 {
                best = (i as u32, logit);
            }
        }
        best.0
    }

    pub fn reference(&self, prompt: &[u32], new_tokens: usize) -> Result<Vec<u32>> {
        let mut last = *prompt.last().context("an empty prompt")?;
        let mut out = Vec::with_capacity(new_tokens);
        for _ in 0..new_tokens {
            last = self.next_token(&self.embed(&[last])?);
            out.push(last);
        }
        Ok(out)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Embed,
    Head,
}

pub struct FixtureStage {
    fixture: Arc<Fixture>,
    role: Role,
}

impl FixtureStage {
    pub fn new(fixture: Arc<Fixture>, role: Role) -> FixtureStage {
        FixtureStage { fixture, role }
    }

    fn forward(&self, input: Input) -> Result<Message> {
        let started = Instant::now();
        let us = || started.elapsed().as_micros() as u32;
        match (self.role, input) {
            (Role::Embed, Input::Tokens(tokens)) => {
                let data = f32_bytes(&self.fixture.embed(&tokens)?);
                Ok(Message::Output { rows: tokens.len() as u32, data, compute_us: us() })
            }
            (Role::Embed, Input::Hidden { rows, data }) => Ok(Message::Output { rows, data, compute_us: us() }),
            (Role::Head, Input::Hidden { rows, data }) => {
                let x = bytes_f32(&data)?;
                let h = self.fixture.hidden;
                ensure!(rows >= 1 && x.len() == rows as usize * h, "{rows} rows of {} floats is not a hidden state of width {h}", x.len());
                let token = self.fixture.next_token(&x[x.len() - h..]);
                Ok(Message::Token { token, compute_us: us() })
            }
            (role, _) => anyhow::bail!("the {role:?} stage cannot take that input"),
        }
    }
}

impl StageHandler for FixtureStage {
    fn ready(&self) -> Message {
        let (start, end) = match self.role {
            Role::Embed => (EMBED_LAYERS[0], EMBED_LAYERS[1]),
            Role::Head => (EMBED_LAYERS[1], self.fixture.layers),
        };
        Message::Ready { layer_start: start, layer_end: end, hidden: self.fixture.hidden as u32 }
    }

    fn handle(&self, message: Message) -> Message {
        let reply = match message {
            Message::Forward { input, .. } => self.forward(input),
            Message::Free { .. } | Message::Cancel { .. } => Ok(Message::Ack),
            Message::Assign { layer_start, layer_end } => match self.ready() {
                ready @ Message::Ready { layer_start: s, layer_end: e, .. } if (s, e) == (layer_start, layer_end) => Ok(ready),
                _ => Err(anyhow::anyhow!("this stage serves fixed layers")),
            },
            other => Err(anyhow::anyhow!("unexpected {other:?}")),
        };
        reply.unwrap_or_else(|e| Message::Error { message: format!("{e:#}") })
    }
}

pub struct Stages {
    pub embed: StageServer,
    pub head: StageServer,
}

pub fn serve(fixture: Arc<Fixture>, ip: &str, ports: [u16; 2], key: &[u8], link: &LinkOptions) -> Result<Stages> {
    let embed = StageServer::start_with(&format!("{ip}:{}", ports[0]), key, Arc::new(FixtureStage::new(fixture.clone(), Role::Embed)), link.clone())?;
    let head = StageServer::start_with(&format!("{ip}:{}", ports[1]), key, Arc::new(FixtureStage::new(fixture, Role::Head)), link.clone())?;
    Ok(Stages { embed, head })
}

#[derive(Debug, Default)]
pub struct Report {
    pub lines: Vec<String>,
}

impl Report {
    fn say(&mut self, line: String) {
        tracing::info!("{line}");
        self.lines.push(line);
    }
}

pub struct Drive<'a> {
    pub fixture: &'a Fixture,
    pub stages: [String; 2],
    pub key: &'a [u8],
    pub transport: Transport,
    pub connect_wait: Duration,
    pub prompt_len: usize,
    pub new_tokens: usize,
    pub pings: usize,
}

fn link(transport: Transport) -> LinkOptions {
    LinkOptions { transport, library: None, gpu_direct: false }
}

fn median(mut v: Vec<Duration>) -> Duration {
    v.sort();
    v[v.len() / 2]
}

impl Drive<'_> {
    fn chain(&self, transport: Transport) -> Result<Chain> {
        let ranges = [(EMBED_LAYERS[0] as usize, EMBED_LAYERS[1] as usize), (EMBED_LAYERS[1] as usize, self.fixture.layers as usize)];
        Chain::connect_assigned_with(&self.stages, &ranges, self.key, Duration::from_secs(10), &link(transport))
    }

    fn wait_for_stages(&self) -> Result<()> {
        let until = Instant::now() + self.connect_wait;
        for addr in &self.stages {
            loop {
                match StageClient::connect(addr, self.key, Duration::from_secs(2)) {
                    Ok(_) => break,
                    Err(e) if Instant::now() < until => {
                        tracing::debug!(%addr, error = %format!("{e:#}"), "waiting for the stage");
                        std::thread::sleep(Duration::from_millis(200));
                    }
                    Err(e) => return Err(e.context(format!("stage {addr} did not come up within {:?}", self.connect_wait))),
                }
            }
        }
        Ok(())
    }

    pub fn run(&self) -> Result<Report> {
        let mut report = Report::default();
        self.wait_for_stages()?;
        let prompt = prompt(self.prompt_len, self.fixture.vocab);
        let expected = self.fixture.reference(&prompt, self.new_tokens)?;

        let mut chain = self.chain(self.transport)?;
        let kinds = chain.is_rdma();
        if self.transport == Transport::Rdma {
            ensure!(kinds.iter().all(|r| *r), "a stage link is not rdma: {kinds:?}");
        }
        let generated = generate(&mut chain, 0, &prompt, self.new_tokens, 8)?;
        ensure!(generated.tokens == expected, "pipeline tokens {:?} differ from the fixture reference {expected:?}", generated.tokens);
        let mut tcp = self.chain(Transport::Tcp)?;
        let over_tcp = generate(&mut tcp, 0, &prompt, self.new_tokens, 8)?;
        ensure!(over_tcp.tokens == generated.tokens, "tcp tokens {:?} differ from {:?} tokens {:?}", over_tcp.tokens, self.transport, generated.tokens);
        report.say(format!(
            "pipeline: {} stages over {:?} (rdma {kinds:?}), prompt {} tokens, {} new tokens equal the fixture reference and tcp: {:?}",
            chain.len(),
            self.transport,
            prompt.len(),
            generated.tokens.len(),
            generated.tokens
        ));
        drop((chain, tcp));

        let mut fast = StageClient::connect_with(&self.stages[0], self.key, Duration::from_secs(10), &link(self.transport))?;
        let mut plain = StageClient::connect(&self.stages[0], self.key, Duration::from_secs(10))?;
        ensure!(self.transport != Transport::Rdma || fast.is_rdma(), "the frame client is not rdma");
        ensure!(fast.ready == plain.ready, "ready differs: {:?} and {:?}", fast.ready, plain.ready);
        for bytes in FRAME_SIZES {
            let data = payload(bytes);
            let message = Message::Forward { slot: 1, position: 3, input: Input::Hidden { rows: (bytes / 4) as u32, data: data.clone() }, decode: false };
            let a = fast.call(&message)?;
            let b = plain.call(&message)?;
            ensure!(a == b, "{bytes} byte frame differs between {:?} and tcp", self.transport);
            ensure!(matches!(&a, Message::Output { rows, data: back, .. } if *rows == (bytes / 4) as u32 && *back == data), "{bytes} byte frame came back changed");
        }
        report.say(format!("frames: {} sizes up to {} bytes round trip equal over {:?} and tcp", FRAME_SIZES.len(), FRAME_SIZES.iter().max().unwrap(), self.transport));

        let hop = Message::Forward { slot: 0, position: 0, input: Input::Hidden { rows: 1, data: payload(self.fixture.hidden * 4 * 20) }, decode: true };
        for (name, client) in [("tcp", &mut plain), ("link", &mut fast)] {
            client.ping()?;
            let pings = median((0..self.pings).map(|_| client.ping()).collect::<Result<_>>()?);
            let started = Instant::now();
            for _ in 0..self.pings {
                client.call(&hop)?;
            }
            let per = started.elapsed() / self.pings as u32;
            report.say(format!(
                "hop {name} ({}): ping median {:.1} us, 20 rows of hidden {:.1} us per round trip",
                if client.is_rdma() { "rdma" } else { "tcp" },
                pings.as_secs_f64() * 1e6,
                per.as_secs_f64() * 1e6
            ));
        }
        drop((fast, plain));

        if self.transport != Transport::Tcp {
            let auto = StageClient::connect_with(&self.stages[0], self.key, Duration::from_secs(10), &link(Transport::Auto))?;
            ensure!(auto.is_rdma(), "auto did not pick rdma");
            report.say("auto: picks rdma".into());
        }
        let refused = StageClient::connect_with(&self.stages[0], b"not-the-key", Duration::from_secs(5), &link(self.transport));
        ensure!(refused.is_err(), "a wrong key was accepted");
        report.say("wrong key: refused before the link is set up".into());
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Fixture {
        Fixture::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-qwen3.5")).unwrap()
    }

    #[test]
    fn the_fixture_reference_is_deterministic_and_in_the_vocabulary() {
        let f = tiny();
        assert_eq!((f.hidden, f.vocab, f.layers), (256, 1024, 3));
        let p = prompt(12, f.vocab);
        let a = f.reference(&p, 8).unwrap();
        assert_eq!(a, f.reference(&p, 8).unwrap());
        assert!(a.iter().all(|t| (*t as usize) < f.vocab));
        assert!(f.embed(&[1024]).is_err());
    }

    #[test]
    fn fixture_stages_over_tcp_give_the_reference_tokens() {
        let f = Arc::new(tiny());
        let stages = serve(f.clone(), "127.0.0.1", [0, 0], b"k", &LinkOptions::default()).unwrap();
        let addrs = [stages.embed.addr().to_string(), stages.head.addr().to_string()];
        let drive = Drive { fixture: &f, stages: addrs, key: b"k", transport: Transport::Tcp, connect_wait: Duration::from_secs(5), prompt_len: 12, new_tokens: 8, pings: 20 };
        let report = drive.run().unwrap();
        assert!(report.lines[0].contains("equal the fixture reference"), "{:?}", report.lines);
        assert!(report.lines.iter().any(|l| l.starts_with("wrong key")));
    }
}
