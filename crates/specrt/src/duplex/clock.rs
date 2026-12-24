use std::collections::{BTreeMap, VecDeque};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

pub type SessionId = u64;

#[derive(Clone, Debug, PartialEq)]
pub struct Out {
    pub audio: Vec<f32>,
    pub token: Option<u32>,
    pub text: String,
    pub index: u64,
    pub late: bool,
    pub done: bool,
    pub error: Option<String>,
    pub input: Option<u64>,
}

pub struct StartRequest {
    pub options: super::StartOptions,
    pub card_fields: std::collections::BTreeMap<String, String>,
    pub prompt: Option<super::prompt::Prompt>,
    pub resume: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Control {
    Say(String),
    Mode(super::Mode),
    Interrupt,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Reply {
    Done,
    Queued(usize),
    Said { said: String, unsaid: usize },
}

pub trait FrameEngine {
    fn step(&mut self, frames: &[(SessionId, Vec<f32>)]) -> anyhow::Result<Vec<(SessionId, Out)>>;

    fn start(&mut self, _request: StartRequest) -> anyhow::Result<(SessionId, Out)> {
        anyhow::bail!("this frame engine does not start sessions")
    }

    fn control(&mut self, _id: SessionId, _control: Control) -> anyhow::Result<Reply> {
        anyhow::bail!("this frame engine takes no control messages")
    }

    fn end(&mut self, _id: SessionId) -> anyhow::Result<()> {
        Ok(())
    }

    fn park(&mut self, id: SessionId) -> anyhow::Result<String> {
        self.end(id)?;
        anyhow::bail!("this frame engine keeps no snapshots")
    }
}

type Started = anyhow::Result<(SessionId, Out)>;

pub enum Event {
    Open(SessionId),
    Audio(SessionId, Vec<f32>),
    Close(SessionId),
    Start(StartRequest, Sender<Out>, Sender<Started>),
    Control(SessionId, Control, Sender<anyhow::Result<Reply>>),
    Park(SessionId, Sender<anyhow::Result<String>>),
}

#[derive(Default)]
struct Uplink {
    pending: Vec<f32>,
    frames: VecDeque<(u64, Vec<f32>)>,
    due: u64,
    skip: u64,
    received: u64,
}

pub struct Clock {
    pub frame: Duration,
    pub samples: usize,
    pub max_queue: usize,
}

impl Clock {
    fn tick(&self, start: Instant, n: u64) -> Instant {
        start + self.frame * n as u32
    }
}

pub struct Stats {
    pub steps: u64,
    pub late_frames: u64,
    pub dropped_input: u64,
    pub step_secs: Vec<f64>,
}

trait Time {
    fn now(&mut self) -> Instant;
    fn recv(&mut self, events: &Receiver<Event>, wait: Duration) -> Result<Event, RecvTimeoutError>;
}

struct Wall;

impl Time for Wall {
    fn now(&mut self) -> Instant {
        Instant::now()
    }

    fn recv(&mut self, events: &Receiver<Event>, wait: Duration) -> Result<Event, RecvTimeoutError> {
        events.recv_timeout(wait)
    }
}

pub fn run(engine: &mut dyn FrameEngine, clock: &Clock, events: Receiver<Event>, out: Sender<(SessionId, Out)>, until: Option<Instant>) -> anyhow::Result<Stats> {
    run_on(&mut Wall, engine, clock, events, out, until)
}

fn run_on(time: &mut dyn Time, engine: &mut dyn FrameEngine, clock: &Clock, events: Receiver<Event>, out: Sender<(SessionId, Out)>, until: Option<Instant>) -> anyhow::Result<Stats> {
    let start = time.now();
    let mut ups: BTreeMap<SessionId, Uplink> = BTreeMap::new();
    let mut sinks: BTreeMap<SessionId, Sender<Out>> = BTreeMap::new();
    let mut stats = Stats { steps: 0, late_frames: 0, dropped_input: 0, step_secs: Vec::new() };
    let mut tick = 1u64;
    loop {
        if until.is_some_and(|u| time.now() >= u) {
            return Ok(stats);
        }
        let deadline = clock.tick(start, tick);
        loop {
            let wait = deadline.saturating_duration_since(time.now());
            match time.recv(&events, wait) {
                Ok(Event::Open(id)) => {
                    ups.insert(id, Uplink { due: tick, ..Uplink::default() });
                }
                Ok(Event::Audio(id, pcm)) => {
                    if let Some(u) = ups.get_mut(&id) {
                        u.pending.extend(pcm);
                        while u.pending.len() >= clock.samples {
                            let f: Vec<f32> = u.pending.drain(..clock.samples).collect();
                            u.frames.push_back((u.received, f));
                            u.received += 1;
                            if u.frames.len() > clock.max_queue {
                                u.frames.pop_front();
                                stats.dropped_input += 1;
                            }
                        }
                    }
                }
                Ok(Event::Close(id)) => {
                    ups.remove(&id);
                    sinks.remove(&id);
                    if let Err(e) = engine.end(id) {
                        tracing::debug!(session = id, error = %e, "ending a duplex session");
                    }
                }
                Ok(Event::Park(id, reply)) => {
                    ups.remove(&id);
                    sinks.remove(&id);
                    let parked = engine.park(id);
                    if parked.is_err() {
                        let _ = engine.end(id);
                    }
                    let _ = reply.send(parked);
                }
                Ok(Event::Start(request, frames, reply)) => match engine.start(request) {
                    Ok((id, first)) => {
                        ups.insert(id, Uplink { due: tick + 1, ..Uplink::default() });
                        sinks.insert(id, frames);
                        if reply.send(Ok((id, first))).is_err() {
                            ups.remove(&id);
                            sinks.remove(&id);
                            let _ = engine.end(id);
                        }
                    }
                    Err(e) => {
                        let _ = reply.send(Err(e));
                    }
                },
                Ok(Event::Control(id, control, reply)) => {
                    let _ = reply.send(engine.control(id, control));
                }
                Err(RecvTimeoutError::Timeout) => break,
                Err(RecvTimeoutError::Disconnected) => return Ok(stats),
            }
        }
        let now_tick = tick;
        tick += 1;
        let mut batch = Vec::new();
        let mut inputs: BTreeMap<SessionId, u64> = BTreeMap::new();
        for (&id, u) in ups.iter_mut() {
            if u.due > now_tick {
                continue;
            }
            while u.skip > 0 && u.frames.len() > 1 {
                u.frames.pop_front();
                u.skip -= 1;
                stats.dropped_input += 1;
            }
            let frame = match u.frames.pop_front() {
                Some((i, f)) => {
                    inputs.insert(id, i);
                    f
                }
                None => vec![0.0; clock.samples],
            };
            batch.push((id, frame));
        }
        if batch.is_empty() {
            continue;
        }
        let began = time.now();
        let produced = match engine.step(&batch) {
            Ok(p) => p,
            Err(e) => {
                let why = format!("{e:#}");
                tracing::error!(error = %why, sessions = batch.len(), "a duplex step failed, its sessions end");
                batch
                    .iter()
                    .map(|(id, _)| {
                        (*id, Out { audio: Vec::new(), token: None, text: String::new(), index: 0, late: false, done: true, error: Some(format!("the frame step failed: {why}")), input: None })
                    })
                    .collect()
            }
        };
        let ended = time.now();
        stats.step_secs.push(ended.duration_since(began).as_secs_f64());
        stats.steps += 1;
        let behind = ended.saturating_duration_since(clock.tick(start, tick)).as_nanos() / clock.frame.as_nanos().max(1);
        for (id, mut o) in produced {
            o.input = inputs.get(&id).copied();
            if behind > 0 {
                o.late = true;
                stats.late_frames += 1;
            }
            if o.done {
                ups.remove(&id);
                let _ = engine.end(id);
            }
            match sinks.get(&id) {
                Some(sink) => {
                    if sink.send(o).is_err() {
                        ups.remove(&id);
                        sinks.remove(&id);
                        let _ = engine.end(id);
                    }
                }
                None => {
                    if out.send((id, o)).is_err() {
                        return Ok(stats);
                    }
                }
            }
        }
        if behind > 0 {
            tick += behind as u64;
            for u in ups.values_mut() {
                u.skip += behind as u64;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::channel;

    struct Fake {
        delay: Duration,
        slow_at: Option<(u64, Duration)>,
        steps: u64,
        seen: Vec<(SessionId, f32)>,
    }

    impl FrameEngine for Fake {
        fn step(&mut self, frames: &[(SessionId, Vec<f32>)]) -> anyhow::Result<Vec<(SessionId, Out)>> {
            self.steps += 1;
            let d = match self.slow_at {
                Some((at, d)) if at == self.steps => d,
                _ => self.delay,
            };
            std::thread::sleep(d);
            Ok(frames
                .iter()
                .map(|(id, f)| {
                    self.seen.push((*id, f[0]));
                    (*id, Out { audio: f.clone(), token: None, text: String::new(), index: self.steps, late: false, done: false, error: None, input: None })
                })
                .collect())
        }
    }

    fn clock() -> Clock {
        Clock { frame: Duration::from_millis(20), samples: 4, max_queue: 4 }
    }

    struct Virtual(Instant);

    impl Time for Virtual {
        fn now(&mut self) -> Instant {
            self.0
        }

        fn recv(&mut self, events: &Receiver<Event>, wait: Duration) -> Result<Event, RecvTimeoutError> {
            events.try_recv().map_err(|_| {
                self.0 += wait;
                RecvTimeoutError::Timeout
            })
        }
    }

    #[test]
    fn every_open_session_gets_one_frame_per_tick_and_silence_when_its_input_is_missing() {
        let (tx, rx) = channel();
        let (otx, orx) = channel();
        tx.send(Event::Open(1)).unwrap();
        tx.send(Event::Open(2)).unwrap();
        tx.send(Event::Audio(1, vec![7.0; 8])).unwrap();
        let mut e = Fake { delay: Duration::ZERO, slow_at: None, steps: 0, seen: Vec::new() };
        let mut time = Virtual(Instant::now());
        let until = time.0 + Duration::from_millis(110);
        let stats = run_on(&mut time, &mut e, &clock(), rx, otx, Some(until)).unwrap();
        let outs: Vec<(SessionId, Out)> = orx.try_iter().collect();
        assert_eq!(stats.steps, 6);
        let ones: Vec<f32> = e.seen.iter().filter(|s| s.0 == 1).map(|s| s.1).collect();
        assert_eq!(ones, [7.0, 7.0, 0.0, 0.0, 0.0, 0.0], "two real frames then silence");
        assert_eq!(e.seen.iter().filter(|s| s.0 == 2).map(|s| s.1).collect::<Vec<_>>(), [0.0; 6]);
        assert_eq!((outs.iter().filter(|o| o.0 == 1).count(), outs.iter().filter(|o| o.0 == 2).count()), (6, 6));
        assert_eq!(stats.late_frames, 0);
    }

    #[test]
    fn a_late_engine_sends_what_it_has_marks_it_late_and_never_blocks_the_input_side() {
        let (tx, rx) = channel();
        let (otx, orx) = channel();
        tx.send(Event::Open(1)).unwrap();
        let mut e = Fake { delay: Duration::from_millis(1), slow_at: Some((2, Duration::from_millis(70))), steps: 0, seen: Vec::new() };
        let sender = std::thread::spawn(move || {
            let started = Instant::now();
            let mut worst = Duration::ZERO;
            for i in 0..12 {
                let t = Instant::now();
                tx.send(Event::Audio(1, vec![i as f32; 4])).unwrap();
                worst = worst.max(t.elapsed());
                std::thread::sleep(Duration::from_millis(20));
            }
            (started.elapsed(), worst)
        });
        let stats = run(&mut e, &clock(), rx, otx, Some(Instant::now() + Duration::from_secs(5))).unwrap();
        let (_, worst_send) = sender.join().unwrap();
        let outs: Vec<(SessionId, Out)> = orx.try_iter().collect();
        assert!(worst_send < Duration::from_millis(5), "sending input waited {worst_send:?}");
        assert!(stats.late_frames >= 1, "the slow step is reported late");
        assert!(outs.iter().any(|o| o.1.late));
        assert!(stats.dropped_input >= 1, "the backlog is cut so latency comes back");
        assert!(outs.iter().filter(|o| !o.1.late).count() >= 3, "frames after the slow step are on time again");
        let newest = outs.iter().filter_map(|o| o.1.input).max().unwrap();
        assert!(newest >= 8, "input sent while the engine was late still arrives, newest {newest}");
    }

    #[test]
    fn a_full_input_queue_drops_the_oldest_frame() {
        let (tx, rx) = channel();
        let (otx, orx) = channel();
        tx.send(Event::Open(9)).unwrap();
        tx.send(Event::Audio(9, (0..40).map(|i| (i / 4) as f32).collect())).unwrap();
        let mut e = Fake { delay: Duration::ZERO, slow_at: None, steps: 0, seen: Vec::new() };
        let stats = run(&mut e, &clock(), rx, otx, Some(Instant::now() + Duration::from_millis(30))).unwrap();
        let _ = orx.try_iter().count();
        assert_eq!(stats.dropped_input, 6);
        assert_eq!(e.seen[0], (9, 6.0), "the newest four frames are kept");
    }

    #[test]
    fn a_started_session_gets_its_frames_on_its_own_sink_and_control_replies_come_back() {
        struct Starts {
            next: SessionId,
            ended: Vec<SessionId>,
            said: Vec<String>,
        }
        impl FrameEngine for Starts {
            fn step(&mut self, frames: &[(SessionId, Vec<f32>)]) -> anyhow::Result<Vec<(SessionId, Out)>> {
                Ok(frames.iter().map(|(id, f)| (*id, Out { audio: f.clone(), token: Some(1), text: "a".into(), index: 1, late: false, done: false, error: None, input: None })).collect())
            }
            fn start(&mut self, _: StartRequest) -> anyhow::Result<(SessionId, Out)> {
                self.next += 1;
                Ok((self.next, Out { audio: vec![9.0; 4], token: Some(0), text: String::new(), index: 0, late: false, done: false, error: None, input: None }))
            }
            fn control(&mut self, _: SessionId, c: Control) -> anyhow::Result<Reply> {
                if let Control::Say(t) = c {
                    self.said.push(t);
                }
                Ok(Reply::Queued(2))
            }
            fn end(&mut self, id: SessionId) -> anyhow::Result<()> {
                self.ended.push(id);
                Ok(())
            }
        }
        let (tx, rx) = channel();
        let (otx, orx) = channel();
        let (ftx, frx) = channel();
        let (stx, srx) = channel();
        let (ctx, crx) = channel();
        tx.send(Event::Start(StartRequest { options: Default::default(), card_fields: Default::default(), prompt: None, resume: None }, ftx, stx)).unwrap();
        let driver = std::thread::spawn(move || {
            let (id, first) = srx.recv().unwrap().unwrap();
            assert_eq!(first.audio, vec![9.0; 4]);
            tx.send(Event::Audio(id, vec![3.0; 4])).unwrap();
            tx.send(Event::Control(id, Control::Say("hi".into()), ctx)).unwrap();
            assert_eq!(crx.recv().unwrap().unwrap(), Reply::Queued(2));
            let got = frx.recv_timeout(Duration::from_millis(200)).unwrap();
            assert_eq!(got.audio, vec![3.0; 4]);
            tx.send(Event::Close(id)).unwrap();
            std::thread::sleep(Duration::from_millis(50));
            id
        });
        let mut e = Starts { next: 0, ended: Vec::new(), said: Vec::new() };
        run(&mut e, &clock(), rx, otx, Some(Instant::now() + Duration::from_millis(150))).unwrap();
        let id = driver.join().unwrap();
        assert_eq!(orx.try_iter().count(), 0, "a started session's frames go to its own sink");
        assert_eq!((e.said, e.ended), (vec!["hi".to_string()], vec![id]));
    }

    #[test]
    fn a_done_frame_closes_the_session() {
        struct Ends;
        impl FrameEngine for Ends {
            fn step(&mut self, frames: &[(SessionId, Vec<f32>)]) -> anyhow::Result<Vec<(SessionId, Out)>> {
                Ok(frames.iter().map(|(id, _)| (*id, Out { audio: Vec::new(), token: None, text: String::new(), index: 0, late: false, done: true, error: None, input: None })).collect())
            }
        }
        let (tx, rx) = channel();
        let (otx, orx) = channel();
        tx.send(Event::Open(3)).unwrap();
        run(&mut Ends, &clock(), rx, otx, Some(Instant::now() + Duration::from_millis(80))).unwrap();
        assert_eq!(orx.try_iter().count(), 1);
    }
}
