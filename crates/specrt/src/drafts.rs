use crate::spec::MAX_DRAFT_TOKENS;
use std::collections::HashMap;

const RING: usize = 8;
const PRIOR_WEIGHT: f64 = 2.0;
const SWITCH_GAIN: f64 = 1.03;
const FIRST_RETEST: u64 = 16;
const MAX_FAILED_RETESTS: u32 = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Positions {
    tried: [u32; MAX_DRAFT_TOKENS],
    accepted: [u32; MAX_DRAFT_TOKENS],
}

impl Positions {
    pub fn record(&mut self, k: usize, accepted: usize) {
        for j in 0..k.min(accepted + 1).min(MAX_DRAFT_TOKENS) {
            self.tried[j] += 1;
            if j < accepted {
                self.accepted[j] += 1;
            }
        }
    }

    pub fn tried(&self, position: usize) -> u32 {
        self.tried[position]
    }

    fn alpha(&self, position: usize, prior: f64) -> f64 {
        (self.accepted[position] as f64 + PRIOR_WEIGHT * prior) / (self.tried[position] as f64 + PRIOR_WEIGHT)
    }
}

#[derive(Debug, Default)]
struct Ring(Vec<f64>);

impl Ring {
    fn push(&mut self, v: f64) {
        if self.0.len() == RING {
            self.0.remove(0);
        }
        self.0.push(v);
    }

    fn latest(&self, n: usize) -> Ring {
        Ring(self.0[self.0.len().saturating_sub(n)..].to_vec())
    }

    fn lower_median(&self) -> f64 {
        let mut v = self.0.clone();
        v.sort_by(f64::total_cmp);
        v[(v.len() - 1) / 2]
    }

    fn median(&self) -> f64 {
        let mut v = self.0.clone();
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    }
}

#[derive(Debug)]
struct Retest {
    since: u64,
    interval: u64,
    failed: u32,
}

impl Default for Retest {
    fn default() -> Self {
        Retest { since: 0, interval: FIRST_RETEST, failed: 0 }
    }
}

#[derive(Debug, Clone, Copy)]
struct Trial {
    rows: usize,
    k: usize,
    left: u8,
}

#[derive(Debug)]
pub struct DraftChooser {
    kmax: usize,
    costs: HashMap<(usize, usize), Ring>,
    global: Positions,
    retests: HashMap<usize, Retest>,
    trial: Option<Trial>,
    last: usize,
    warm: bool,
    chosen: [u64; MAX_DRAFT_TOKENS + 1],
    first_seen: std::collections::HashSet<(usize, usize)>,
}

impl DraftChooser {
    pub fn new(kmax: usize) -> Self {
        let kmax = kmax.min(MAX_DRAFT_TOKENS);
        DraftChooser {
            kmax,
            costs: HashMap::new(),
            global: Positions::default(),
            retests: HashMap::new(),
            trial: None,
            last: 0,
            warm: false,
            chosen: [0; MAX_DRAFT_TOKENS + 1],
            first_seen: Default::default(),
        }
    }

    pub fn chosen(&self) -> [u64; MAX_DRAFT_TOKENS + 1] {
        self.chosen
    }

    pub fn global(&self) -> &Positions {
        &self.global
    }

    pub fn expected_tokens(&self, p: &Positions, k: usize) -> f64 {
        let mut chain = 1.0;
        let mut total = 1.0;
        for j in 0..k {
            chain *= p.alpha(j, self.global.alpha(j, 0.5));
            total += chain;
        }
        total
    }

    pub fn cost(&self, rows: usize, k: usize) -> Option<f64> {
        if let Some(r) = self.costs.get(&(rows, k)) {
            return Some(r.median());
        }
        let mut seen: Vec<(usize, f64)> = self.costs.iter().filter(|((_, kk), _)| *kk == k).map(|((n, _), r)| (*n, r.median())).collect();
        if seen.is_empty() {
            return None;
        }
        seen.sort_by_key(|s| s.0);
        let below = seen.iter().rev().find(|s| s.0 < rows);
        let above = seen.iter().find(|s| s.0 > rows);
        Some(match (below, above) {
            (Some(&(n0, t0)), Some(&(n1, t1))) => t0 + (t1 - t0) * (rows - n0) as f64 / (n1 - n0) as f64,
            (Some(&(_, t)), None) | (None, Some(&(_, t))) => t,
            (None, None) => unreachable!("a cost row exists"),
        })
    }

    fn measured(&self, k: usize) -> bool {
        self.costs.keys().any(|(_, kk)| *kk == k)
    }

    fn score(&self, rows: &[Positions], k: usize) -> Option<f64> {
        let cost = self.cost(rows.len(), k)?.max(1e-9);
        let tokens = if k == 0 { rows.len() as f64 } else { rows.iter().map(|p| self.expected_tokens(p, k)).sum() };
        Some(tokens / cost)
    }

    fn best(&self, rows: &[Positions]) -> usize {
        let mut best = (0, f64::MIN);
        for k in 0..=self.kmax {
            if let Some(s) = self.score(rows, k)
                && s > best.1
            {
                best = (k, s);
            }
        }
        best.0
    }

    fn best_drafting(&self, rows: &[Positions]) -> usize {
        (1..=self.kmax).filter_map(|k| self.score(rows, k).map(|s| (k, s))).max_by(|a, b| a.1.total_cmp(&b.1)).map_or(self.kmax, |b| b.0)
    }

    pub fn choose(&mut self, rows: &[Positions]) -> usize {
        let k = self.pick(rows);
        self.warm = k == 0 || k <= self.last;
        self.last = k;
        self.chosen[k] += 1;
        k
    }

    fn pick(&mut self, rows: &[Positions]) -> usize {
        if let Some(mut t) = self.trial {
            if t.left > 0 {
                t.left -= 1;
                self.trial = Some(t);
                return t.k;
            }
            self.trial = None;
            let failed = self.best(rows) == 0;
            let r = self.retests.entry(t.rows).or_default();
            if failed {
                r.failed += 1;
                r.interval *= 2;
            } else {
                *r = Retest::default();
            }
        }
        if let Some(k) = (0..=self.kmax).rev().find(|&k| !self.measured(k)) {
            return k;
        }
        let mut best = self.best(rows);
        if best != self.last
            && let (Some(now), Some(cur)) = (self.score(rows, best), self.score(rows, self.last))
            && now < cur * SWITCH_GAIN
        {
            best = self.last;
        }
        if best == 0 {
            let r = self.retests.entry(rows.len()).or_default();
            if r.failed < MAX_FAILED_RETESTS {
                r.since += 1;
                if r.since >= r.interval {
                    r.since = 0;
                    let k = self.best_drafting(rows);
                    self.costs.remove(&(rows.len(), k));
                    self.trial = Some(Trial { rows: rows.len(), k, left: 1 });
                    return k;
                }
            }
        }
        best
    }

    pub fn note_plain(&mut self) {
        self.last = 0;
    }

    pub fn observe(&mut self, rows: usize, k: usize, secs: f64) {
        if !self.warm || secs <= 0.0 {
            return;
        }
        if self.first_seen.insert((rows, k)) {
            return;
        }
        self.costs.entry((rows, k)).or_default().push(secs);
    }

    pub fn observe_accepts(&mut self, k: usize, accepted: &[usize]) {
        for &a in accepted {
            self.global.record(k, a);
        }
    }
}

const ROW_SHARE: f64 = 0.15;
const LOAD_WEIGHT: f64 = 0.1;
const OUTLOOK_WEIGHT: f64 = 0.3;
const CHANCE_EDGES: [f64; 8] = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995];
const CHANCE_PRIOR: f64 = 10.0;
const CHANCE_DECAY: f64 = 0.98;
const FIRST_PROBE: u32 = 8;
const LAST_PROBE: u32 = 128;
const PLAIN_EVERY: u32 = 64;
const PLAIN_ROUNDS: usize = 3;
const JUDGED_ROUNDS: u32 = 8;
const FIRST_HOLD: u32 = 32;
const LAST_HOLD: u32 = 1024;
const PARKED_HOLD: u32 = 1024;
const LAST_PARKED_HOLD: u32 = 1 << 16;
const STEADY_ROUNDS: u32 = 16;
const IDLE_ROUNDS: u32 = 32;
const DRAFT_GAIN: f64 = 1.1;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Residency {
    #[default]
    Fixed,
    Parked,
    Waking,
    Awake,
    Refused,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Wake {
    Ready,
    Loading,
    Refused,
}

#[derive(Debug, Default)]
struct Verdict {
    rounds: u32,
    idle: u32,
    tokens: Vec<usize>,
    secs: f64,
    held: u32,
    hold: u32,
}

#[derive(Debug, Default)]
struct RowCosts {
    seen: std::collections::HashSet<usize>,
    at: std::collections::BTreeMap<usize, Ring>,
}

impl RowCosts {
    fn push(&mut self, rows: usize, secs: f64) {
        if secs > 0.0 && !self.seen.insert(rows) {
            self.at.entry(rows).or_default().push(secs);
        }
    }

    fn points(&self) -> std::collections::BTreeMap<usize, f64> {
        self.at.iter().map(|(&n, r)| (n, r.lower_median())).collect()
    }

    fn latest(&self) -> std::collections::BTreeMap<usize, f64> {
        self.at.iter().map(|(&n, r)| (n, r.latest(PLAIN_ROUNDS).lower_median())).collect()
    }
}

fn cost_at(points: &std::collections::BTreeMap<usize, f64>, rows: usize) -> Option<f64> {
    if let Some(&t) = points.get(&rows) {
        return Some(t);
    }
    let (&n0, &t0) = points.iter().next()?;
    let (&n1, &t1) = points.iter().next_back()?;
    let slope = if n1 > n0 { ((t1 - t0) / (n1 - n0) as f64).max(0.0) } else { t0 * ROW_SHARE / n0 as f64 };
    let below = points.range(..rows).next_back();
    let above = points.range(rows..).next();
    Some(match (below, above) {
        (Some((&a, &ta)), Some((&b, &tb))) => ta + (tb - ta) * (rows - a) as f64 / (b - a) as f64,
        (Some((&a, &ta)), None) => ta + slope * (rows - a) as f64,
        (None, Some((&b, &tb))) => (tb - slope * (b - rows) as f64).max(tb * rows as f64 / b as f64),
        (None, None) => return None,
    })
}

#[derive(Debug, Default)]
struct Calibration([(f64, f64); CHANCE_EDGES.len() + 1]);

impl Calibration {
    fn bin(stated: f64) -> usize {
        CHANCE_EDGES.iter().take_while(|&&e| stated >= e).count()
    }

    fn chance(&self, stated: f64) -> f64 {
        let (hits, tried) = self.0[Self::bin(stated)];
        (hits + CHANCE_PRIOR * stated) / (tried + CHANCE_PRIOR)
    }

    fn record(&mut self, stated: f64, hit: bool) {
        let (hits, tried) = &mut self.0[Self::bin(stated)];
        *hits = *hits * CHANCE_DECAY + f64::from(u8::from(hit));
        *tried = *tried * CHANCE_DECAY + 1.0;
    }
}

#[derive(Clone, Debug, Default)]
pub struct Outlook {
    chances: Vec<f64>,
    skipped: u32,
    probe_after: u32,
}

impl Outlook {
    pub fn asked(&mut self, drafted: bool) {
        self.skipped = if drafted { 0 } else { self.skipped + 1 };
    }

    fn due(&self) -> bool {
        self.chances.is_empty() || self.skipped >= self.probe_after.max(FIRST_PROBE)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct WindowRow<'a> {
    pub outlook: &'a Outlook,
    pub sampled: bool,
    pub room: usize,
}

#[derive(Debug, Default)]
pub struct WindowChooser {
    plain: RowCosts,
    verify: RowCosts,
    draft: RowCosts,
    load_per_row: f64,
    plain_run: usize,
    residency: Residency,
    steady: (usize, u32),
    unshared: RowCosts,
    calibration: [Calibration; 2],
    since_plain: HashMap<usize, u32>,
    verdicts: HashMap<usize, Verdict>,
    chosen: std::collections::BTreeMap<usize, u64>,
}

pub fn stated_chance(confidence: f32) -> f64 {
    1.0 / (1.0 + (-f64::from(confidence)).exp())
}

impl WindowChooser {
    pub fn new(parks: bool) -> Self {
        WindowChooser { residency: if parks { Residency::Parked } else { Residency::Fixed }, ..Default::default() }
    }

    fn held(&self, sequences: usize) -> bool {
        self.verdicts.iter().any(|(&n, v)| v.held > 0 && (n == sequences || (n > 1 && n < sequences && self.residency != Residency::Fixed)))
    }

    pub fn residency(&mut self, sequences: usize) -> Option<bool> {
        if self.steady.0 != sequences {
            self.steady = (sequences, 0);
        }
        self.steady.1 += 1;
        let wanted = sequences == 1 || !self.held(sequences);
        let settled = self.steady.1 > STEADY_ROUNDS;
        match self.residency {
            Residency::Waking if wanted => Some(true),
            Residency::Parked if wanted && settled => Some(true),
            Residency::Waking | Residency::Awake if !wanted && settled => Some(false),
            _ => None,
        }
    }

    pub fn woken(&mut self, wake: Wake) {
        self.residency = match wake {
            Wake::Ready => Residency::Awake,
            Wake::Loading => Residency::Waking,
            Wake::Refused => Residency::Refused,
        };
    }

    pub fn parked(&mut self) {
        self.residency = Residency::Parked;
    }

    pub fn chosen(&self) -> &std::collections::BTreeMap<usize, u64> {
        &self.chosen
    }

    fn verify_points(&self) -> std::collections::BTreeMap<usize, f64> {
        let mut points = self.plain.latest();
        points.extend(self.verify.points());
        points
    }

    fn plain_secs(&self, rows: usize) -> Option<f64> {
        let points = self.plain.latest();
        let points = if points.is_empty() { self.verify_points() } else { points };
        let shared = cost_at(&points, rows)? + self.load_per_row * rows as f64;
        Some(self.unshared.points().get(&rows).map_or(shared, |&t| t.min(shared)))
    }

    fn best_windows(&self, chances: &[Vec<f64>], spent: f64) -> Option<(Vec<usize>, f64)> {
        let seqs = chances.len();
        let points = self.verify_points();
        let mut windows = vec![0; seqs];
        let mut tokens = vec![1.0; seqs];
        let mut joint: Vec<f64> = chances.iter().map(|c| c.first().copied().unwrap_or(0.0)).collect();
        let plain = self.plain_secs(seqs)?;
        let mut best = (windows.clone(), (plain + spent) * seqs as f64);
        let saved = |t: f64, p: f64| 1.0 / t - 1.0 / (t + p);
        for extra in 1..=chances.iter().map(Vec::len).sum::<usize>() {
            let open = (0..seqs).filter(|&i| windows[i] < chances[i].len());
            let i = open.max_by(|&a, &b| saved(tokens[a], joint[a]).total_cmp(&saved(tokens[b], joint[b])))?;
            tokens[i] += joint[i];
            windows[i] += 1;
            joint[i] *= chances[i].get(windows[i]).copied().unwrap_or(0.0);
            let rows = seqs + extra;
            let round = cost_at(&points, rows)? + self.load_per_row * rows as f64 + spent;
            let waited = round * tokens.iter().map(|t| 1.0 / t).sum::<f64>();
            let slowest = round / tokens.iter().copied().fold(f64::INFINITY, f64::min);
            if waited < best.1 && slowest <= plain {
                best = (windows.clone(), waited);
            }
        }
        Some(best)
    }

    pub fn sequences(&mut self, rows: &[WindowRow]) -> Vec<bool> {
        let since = self.since_plain.entry(rows.len()).or_default();
        *since += 1;
        if *since > PLAIN_EVERY || !self.plain.at.contains_key(&rows.len()) {
            return vec![false; rows.len()];
        }
        let held = self.held(rows.len());
        self.verdicts.iter_mut().filter(|(n, _)| **n <= rows.len()).for_each(|(_, v)| v.held = v.held.saturating_sub(1));
        if held || !matches!(self.residency, Residency::Fixed | Residency::Awake) {
            return vec![false; rows.len()];
        }
        self.pick(rows)
    }

    fn pick(&self, rows: &[WindowRow]) -> Vec<bool> {
        let open: Vec<bool> = rows.iter().map(|r| r.room > 0).collect();
        let none = vec![false; rows.len()];
        let Some(plain) = self.plain_secs(rows.len()) else { return none };
        let fresh: Vec<bool> = rows.iter().map(|r| r.room > 0 && r.outlook.due()).collect();
        let gain = |r: &WindowRow| r.outlook.chances.iter().take(r.room).scan(1.0, |j, p| Some(std::mem::replace(j, *j * p) * p)).sum::<f64>();
        let mut order: Vec<usize> = (0..rows.len()).filter(|&i| open[i] && !fresh[i]).collect();
        order.sort_by(|&a, &b| gain(&rows[b]).total_cmp(&gain(&rows[a])));
        let drafts = self.draft.points();
        let mut chances: Vec<Vec<f64>> = vec![Vec::new(); rows.len()];
        let mut best = (0, rows.len() as f64 * plain / DRAFT_GAIN);
        for (s, &i) in order.iter().enumerate() {
            chances[i] = rows[i].outlook.chances.iter().take(rows[i].room).copied().collect();
            let spent = cost_at(&drafts, s + 1).unwrap_or(0.0);
            if let Some((_, waited)) = self.best_windows(&chances, spent)
                && waited < best.1
            {
                best = (s + 1, waited);
            }
        }
        let mut out = fresh;
        for &i in &order[..best.0] {
            out[i] = true;
        }
        out
    }

    pub fn windows(&mut self, rows: &[WindowRow], stated: &[Vec<f64>]) -> Vec<usize> {
        let chances: Vec<Vec<f64>> = rows.iter().zip(stated).map(|(r, s)| s.iter().take(r.room).map(|&p| self.calibration[usize::from(r.sampled)].chance(p)).collect()).collect();
        let windows = self.best_windows(&chances, 0.0).map_or_else(|| vec![0; rows.len()], |b| b.0);
        for &w in &windows {
            *self.chosen.entry(w).or_default() += 1;
        }
        windows
    }

    pub fn look_ahead(&self, outlook: &mut Outlook, sampled: bool, stated: &[f64], used: bool) {
        outlook.probe_after = if used { FIRST_PROBE } else { (outlook.probe_after.max(FIRST_PROBE) * 2).min(LAST_PROBE) };
        let now = stated.iter().map(|&p| self.calibration[usize::from(sampled)].chance(p));
        if outlook.chances.len() == stated.len() {
            for (o, p) in outlook.chances.iter_mut().zip(now) {
                *o += (p - *o) * OUTLOOK_WEIGHT;
            }
        } else {
            outlook.chances = now.collect();
        }
    }

    pub fn observe_round(&mut self, tokens: &[usize], secs: f64) {
        let sequences = tokens.len();
        let Some(plain) = self.plain_secs(sequences) else { return };
        let v = self.verdicts.entry(sequences).or_default();
        v.rounds += 1;
        v.idle = 0;
        v.tokens.resize(sequences, 0);
        v.tokens.iter_mut().zip(tokens).for_each(|(sum, t)| *sum += t);
        v.secs += secs;
        if v.rounds < JUDGED_ROUNDS {
            return;
        }
        let slower = v.secs * DRAFT_GAIN > plain * v.tokens.iter().copied().min().unwrap_or(0) as f64;
        let (first, last) = if self.residency != Residency::Fixed && sequences > 1 { (PARKED_HOLD, LAST_PARKED_HOLD) } else { (FIRST_HOLD, LAST_HOLD) };
        let hold = if slower { (v.hold * 2).clamp(first, last) } else { 0 };
        *v = Verdict { held: hold, hold, ..Default::default() };
    }

    pub fn observe_draft(&mut self, sequences: usize, secs: f64) {
        self.draft.push(sequences, secs);
    }

    pub fn observe_plain(&mut self, rows: usize, secs: f64, load: f64) {
        let since = self.since_plain.entry(rows).or_default();
        self.plain_run = if *since > PLAIN_EVERY { self.plain_run + 1 } else { PLAIN_ROUNDS };
        if self.plain_run >= PLAIN_ROUNDS {
            *since = 0;
            self.plain_run = 0;
        }
        self.plain.push(rows, secs - load);
        if self.residency == Residency::Parked {
            self.unshared.push(rows, secs);
        }
        if self.residency == Residency::Awake && rows > 1 {
            let v = self.verdicts.entry(rows).or_default();
            v.idle += 1;
            if v.held == 0 && v.idle >= IDLE_ROUNDS {
                let hold = (v.hold * 2).clamp(PARKED_HOLD, LAST_PARKED_HOLD);
                *v = Verdict { held: hold, hold, ..Default::default() };
            }
        }
        self.observe_load(rows, load);
    }

    pub fn observe_verify(&mut self, rows: usize, secs: f64, load: f64) {
        self.verify.push(rows, secs - load);
        self.observe_load(rows, load);
    }

    fn observe_load(&mut self, rows: usize, load: f64) {
        self.load_per_row += (load / rows.max(1) as f64 - self.load_per_row) * LOAD_WEIGHT;
    }

    pub fn observe_accepts(&mut self, sampled: bool, stated: &[f64], accepted: usize) {
        for (j, &p) in stated.iter().enumerate().take(accepted + 1) {
            self.calibration[usize::from(sampled)].record(p, j < accepted);
        }
    }
}

#[cfg(test)]
mod window_tests {
    use super::*;

    struct World {
        base: f64,
        row: f64,
        draft: f64,
        load: f64,
    }

    impl World {
        fn step(&self, c: &mut WindowChooser, outlooks: &mut [Outlook], stated: &[Vec<f64>], accept: &[usize]) -> (f64, usize) {
            let n = outlooks.len();
            let secs = |rows: usize| self.base + self.row * rows as f64 + self.load * rows as f64;
            let load = |rows: usize| self.load * rows as f64;
            let rows: Vec<WindowRow> = outlooks.iter().map(|outlook| WindowRow { outlook, sampled: false, room: 5 }).collect();
            let who = c.sequences(&rows);
            for (o, &w) in outlooks.iter_mut().zip(&who) {
                o.asked(w);
            }
            let rows: Vec<WindowRow> = outlooks.iter().map(|outlook| WindowRow { outlook, sampled: false, room: 5 }).collect();
            let mut spent = 0.0;
            if who.iter().any(|&w| w) {
                let drafted = who.iter().filter(|&&w| w).count();
                spent = self.draft * (1.0 + drafted as f64 / 4.0);
                c.observe_draft(drafted, spent);
                let given: Vec<Vec<f64>> = stated.iter().zip(&who).map(|(s, &w)| if w { s.clone() } else { Vec::new() }).collect();
                let windows = c.windows(&rows, &given);
                for (i, o) in outlooks.iter_mut().enumerate().filter(|(i, _)| who[*i]) {
                    c.look_ahead(o, false, &given[i], windows[i] > 0);
                }
                let extra: usize = windows.iter().sum();
                if extra > 0 {
                    c.observe_verify(n + extra, secs(n + extra), load(n + extra));
                    let mut tokens = n;
                    for (i, &w) in windows.iter().enumerate() {
                        c.observe_accepts(false, &given[i][..w], accept[i].min(w));
                        tokens += accept[i].min(w);
                    }
                    c.observe_round(&windows.iter().zip(accept).map(|(&w, &a)| 1 + a.min(w)).collect::<Vec<_>>(), spent + secs(n + extra));
                    return (spent + secs(n + extra), tokens);
                }
            }
            c.observe_plain(n, secs(n), load(n));
            (spent + secs(n), n)
        }

        fn rate(&self, stated: &[Vec<f64>], accept: &[usize], steps: usize) -> (f64, WindowChooser) {
            let mut c = WindowChooser::default();
            let mut outlooks = vec![Outlook::default(); stated.len()];
            let (mut time, mut tokens) = (0.0, 0);
            for _ in 0..steps {
                let (t, n) = self.step(&mut c, &mut outlooks, stated, accept);
                time += t;
                tokens += n;
            }
            (tokens as f64 / time, c)
        }

        fn plain(&self, n: usize) -> f64 {
            n as f64 / (self.base + (self.row + self.load) * n as f64)
        }
    }

    #[test]
    fn hopeless_drafts_cost_next_to_nothing_at_any_batch() {
        for n in [1, 2, 8] {
            for load in [0.0, 0.01] {
                let w = World { base: 0.02, row: 0.004, draft: 0.006, load };
                let (rate, _) = w.rate(&vec![vec![0.05; 5]; n], &vec![0; n], 512);
                assert!(rate > 0.98 * w.plain(n), "{n} sequences, load {load}: {rate} against {}", w.plain(n));
            }
        }
    }

    #[test]
    fn an_overconfident_drafter_is_found_out() {
        let w = World { base: 0.02, row: 0.004, draft: 0.006, load: 0.0 };
        for n in [1, 8] {
            let (early, _) = w.rate(&vec![vec![0.9; 5]; n], &vec![0; n], 512);
            assert!(early > 0.92 * w.plain(n), "{n} sequences, first 512 steps: {early} against {}", w.plain(n));
            let (rate, _) = w.rate(&vec![vec![0.9; 5]; n], &vec![0; n], 4096);
            assert!(rate > 0.98 * w.plain(n), "{n} sequences: {rate} against {}", w.plain(n));
        }
    }

    #[test]
    fn sure_drafts_fill_the_block_alone_and_in_a_batch() {
        let w = World { base: 0.02, row: 0.002, draft: 0.004, load: 0.0 };
        for n in [1, 8] {
            let (rate, c) = w.rate(&vec![vec![0.99; 5]; n], &vec![5; n], 256);
            assert!(c.chosen()[&5] > 200, "{n} sequences: {:?}", c.chosen());
            assert!(rate > 1.5 * w.plain(n), "{n} sequences: {rate} against {}", w.plain(n));
        }
    }

    #[test]
    fn a_batch_drafts_only_when_every_sequence_gains() {
        let w = World { base: 0.02, row: 0.001, draft: 0.004, load: 0.0 };
        for (chance, accept, drafts) in [(0.02, 0, false), (0.99, 5, true)] {
            let mut c = WindowChooser::default();
            let mut outlooks = vec![Outlook::default(); 4];
            let stated = [vec![0.99; 5], vec![chance; 5], vec![0.99; 5], vec![chance; 5]];
            for _ in 0..100 {
                w.step(&mut c, &mut outlooks, &stated, &[5, accept, 5, accept]);
            }
            let rows: Vec<WindowRow> = outlooks.iter().map(|outlook| WindowRow { outlook, sampled: false, room: 5 }).collect();
            let windows = c.windows(&rows, &stated);
            assert_eq!(windows.iter().all(|&w| w > 0), drafts, "{windows:?}");
            assert_eq!(windows.iter().any(|&w| w > 0), drafts, "{windows:?}");
        }
    }

    #[test]
    fn drafting_resumes_when_the_text_turns_predictable() {
        let w = World { base: 0.02, row: 0.002, draft: 0.004, load: 0.0 };
        let mut c = WindowChooser::default();
        let mut outlooks = vec![Outlook::default()];
        for _ in 0..600 {
            w.step(&mut c, &mut outlooks, &[vec![0.02; 5]], &[0]);
        }
        let mut tokens = 0;
        for _ in 0..2 * LAST_PROBE {
            tokens += w.step(&mut c, &mut outlooks, &[vec![0.99; 5]], &[5]).1;
        }
        assert!(tokens as u32 > 3 * LAST_PROBE, "{tokens}");
    }

    #[test]
    fn drafting_stops_when_plain_rounds_get_cheaper() {
        let slow = World { base: 0.06, row: 0.004, draft: 0.004, load: 0.0 };
        let fast = World { base: 0.01, row: 0.004, draft: 0.004, load: 0.0 };
        let mut c = WindowChooser::default();
        let mut outlooks = vec![Outlook::default(); 8];
        let stated = vec![vec![0.7, 0.4, 0.2, 0.1, 0.1]; 8];
        let accept = [1; 8];
        let mut run = |w: &World, steps: usize| {
            let (mut time, mut tokens) = (0.0, 0);
            for _ in 0..steps {
                let (t, n) = w.step(&mut c, &mut outlooks, &stated, &accept);
                time += t;
                tokens += n;
            }
            tokens as f64 / time
        };
        let before = run(&slow, 300);
        assert!(before > 1.05 * slow.plain(8), "{before} against {}", slow.plain(8));
        run(&fast, 2 * PLAIN_EVERY as usize);
        let after = run(&fast, 300);
        assert!(after > 0.97 * fast.plain(8), "{after} against {}", fast.plain(8));
    }

    #[test]
    fn drafting_that_measures_slower_than_plain_is_held_off() {
        let mut c = WindowChooser::default();
        let outlook = Outlook { chances: vec![0.95; 5], ..Default::default() };
        let rows = [WindowRow { outlook: &outlook, sampled: false, room: 5 }; 8];
        let (mut time, mut tokens) = (0.0, 0);
        for _ in 0..600 {
            let drafts = c.sequences(&rows).iter().any(|&d| d);
            let (secs, got) = if drafts { (0.1, 9) } else { (0.06, 8) };
            if drafts {
                c.observe_round(&[2, 1, 1, 1, 1, 1, 1, 1], secs);
            } else {
                c.observe_plain(8, secs, 0.0);
            }
            time += secs;
            tokens += got;
        }
        let plain = 8.0 / 0.06;
        assert!(tokens as f64 / time > 0.95 * plain, "{} against {plain}", tokens as f64 / time);
    }

    #[test]
    fn a_batch_that_drafts_slower_gives_the_memory_back_and_one_request_takes_it_again() {
        let mut c = WindowChooser::new(true);
        let outlook = Outlook { chances: vec![0.95; 5], ..Default::default() };
        let (mut moves, mut awake) = (Vec::new(), false);
        for (n, rounds) in [(8, 600), (1, 100), (8, 300)] {
            let rows = vec![WindowRow { outlook: &outlook, sampled: false, room: 5 }; n];
            for _ in 0..rounds {
                match c.residency(n) {
                    Some(true) => {
                        c.woken(Wake::Ready);
                        awake = true;
                        moves.push((n, true));
                    }
                    Some(false) => {
                        c.parked();
                        awake = false;
                        moves.push((n, false));
                    }
                    None => {}
                }
                if c.sequences(&rows).iter().any(|&d| d) {
                    assert!(awake, "drafted while parked");
                    c.observe_round(&vec![if n == 1 { 5 } else { 2 }; n], if n == 1 { 0.05 } else { 0.16 });
                } else {
                    c.observe_plain(n, 0.02 + 0.005 * n as f64, 0.0);
                }
            }
        }
        assert_eq!(moves, [(8, true), (8, false), (1, true), (8, false)]);
    }

    #[test]
    fn a_batch_that_never_drafts_gives_the_memory_back() {
        let mut c = WindowChooser::new(true);
        c.woken(Wake::Ready);
        let outlook = Outlook { chances: vec![0.02; 5], ..Default::default() };
        let rows = [WindowRow { outlook: &outlook, sampled: false, room: 5 }; 8];
        let parked = (0..200).find(|_| {
            let park = c.residency(8) == Some(false);
            assert!(c.sequences(&rows).iter().all(|&d| !d));
            c.observe_plain(8, 0.06, 0.0);
            park
        });
        assert!(parked.is_some_and(|r| r <= IDLE_ROUNDS + STEADY_ROUNDS), "{parked:?}");
    }

    #[test]
    fn a_gain_within_the_noise_is_not_worth_drafting_for() {
        let mut c = WindowChooser::default();
        let outlook = Outlook { chances: vec![0.95; 5], ..Default::default() };
        let rows = [WindowRow { outlook: &outlook, sampled: false, room: 5 }];
        let drafted = (0..600)
            .filter(|_| {
                let drafts = c.sequences(&rows)[0];
                if drafts {
                    c.observe_round(&[2], 0.058);
                } else {
                    c.observe_plain(1, 0.030, 0.0);
                }
                drafts
            })
            .count();
        assert!(drafted < 60, "{drafted}");
    }

    #[test]
    fn a_sure_sequence_does_not_hold_up_the_ones_that_cannot_draft() {
        let mut c = WindowChooser::default();
        for rows in [8, 48] {
            for _ in 0..3 {
                c.observe_plain(8, 0.064, 0.0);
                c.observe_verify(rows, 0.064 + 0.004 * (rows - 8) as f64, 0.0);
            }
        }
        let outlook = Outlook::default();
        let rows = [WindowRow { outlook: &outlook, sampled: false, room: 5 }; 8];
        let waited = |windows: &[usize], tokens: &dyn Fn(usize) -> f64| {
            let extra: usize = windows.iter().sum();
            (0.064 + 0.004 * extra as f64) * windows.iter().enumerate().map(|(i, &w)| if i < 2 { 1.0 / tokens(w) } else { 1.0 }).sum::<f64>()
        };
        let stated: Vec<Vec<f64>> = (0..8).map(|i| vec![if i < 2 { 0.999 } else { 0.01 }; 5]).collect();
        let windows = c.windows(&rows, &stated);
        assert!(waited(&windows, &|w| 1.0 + w as f64) <= 8.0 * 0.064, "{windows:?}");
        assert!(windows.iter().sum::<usize>() < 10, "{windows:?}");
    }

    #[test]
    fn a_new_batch_size_decodes_plainly_until_its_cost_is_known_and_again_every_so_often() {
        let w = World { base: 0.02, row: 0.002, draft: 0.004, load: 0.0 };
        let mut c = WindowChooser::default();
        let mut outlooks = vec![Outlook::default(); 8];
        let mut plain = Vec::new();
        for round in 0..4 * PLAIN_EVERY {
            if w.step(&mut c, &mut outlooks, &vec![vec![0.99; 5]; 8], &[5; 8]).1 == 8 {
                plain.push(round);
            }
        }
        assert_eq!(plain[..2], [0, 1]);
        assert_eq!(plain[2..].len() % PLAIN_ROUNDS, 0, "{plain:?}");
        assert!(plain[2..].chunks(PLAIN_ROUNDS).all(|c| c[PLAIN_ROUNDS - 1] == c[0] + PLAIN_ROUNDS as u32 - 1), "{plain:?}");
        assert!((2..=4).contains(&(plain[2..].len() / PLAIN_ROUNDS)), "{plain:?}");
    }

    #[test]
    fn a_sequence_left_out_of_a_drafting_batch_is_asked_again() {
        let w = World { base: 0.02, row: 0.002, draft: 0.004, load: 0.0 };
        let mut c = WindowChooser::default();
        let mut outlooks = vec![Outlook::default(); 2];
        for _ in 0..200 {
            w.step(&mut c, &mut outlooks, &[vec![0.99; 5], vec![0.02; 5]], &[5, 0]);
        }
        let mut tokens = 0;
        for _ in 0..2 * LAST_PROBE {
            tokens += w.step(&mut c, &mut outlooks, &[vec![0.99; 5], vec![0.99; 5]], &[5, 5]).1;
        }
        assert!(tokens as u32 > 9 * 2 * LAST_PROBE, "{tokens}");
    }

    #[test]
    fn a_window_never_passes_the_room_a_request_has_left() {
        let w = World { base: 0.02, row: 0.001, draft: 0.001, load: 0.0 };
        let (_, mut c) = w.rate(&[vec![0.99; 5], vec![0.99; 5]], &[5, 5], 50);
        let outlook = Outlook { chances: vec![0.99; 5], ..Outlook::default() };
        let rows = [WindowRow { outlook: &outlook, sampled: false, room: 2 }, WindowRow { outlook: &outlook, sampled: false, room: 1 }];
        assert_eq!(c.pick(&rows), [true, true]);
        assert_eq!(c.windows(&rows, &[vec![0.99; 5], vec![0.99; 5]]), [2, 1]);
    }

    #[test]
    fn one_slow_step_does_not_price_a_row_count_out() {
        let mut costs = RowCosts::default();
        for secs in [9.0, 0.02, 5.0] {
            costs.push(4, secs);
        }
        assert_eq!(cost_at(&costs.points(), 4), Some(0.02));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(n: usize, accept: usize, k: usize, times: usize) -> Vec<Positions> {
        let mut p = Positions::default();
        for _ in 0..times {
            p.record(k, accept);
        }
        vec![p; n]
    }

    fn feed(c: &mut DraftChooser, n: usize, k: usize, secs: f64, accept: usize, times: usize) {
        for _ in 0..times {
            c.costs.entry((n, k)).or_default().push(secs);
            c.observe_accepts(k, &vec![accept; n]);
        }
    }

    #[test]
    fn laplace_prior_gives_half_before_any_data() {
        let c = DraftChooser::new(3);
        let p = Positions::default();
        assert!((c.expected_tokens(&p, 3) - (1.0 + 0.5 + 0.25 + 0.125)).abs() < 1e-9);
    }

    #[test]
    fn positions_count_the_first_rejected_draft_as_tried() {
        let mut p = Positions::default();
        p.record(3, 1);
        assert_eq!((p.tried(0), p.tried(1), p.tried(2)), (1, 1, 0));
        assert_eq!((p.accepted[0], p.accepted[1]), (1, 0));
    }

    #[test]
    fn cost_interpolates_between_row_counts_and_stays_flat_past_the_deepest() {
        let mut c = DraftChooser::new(2);
        c.costs.entry((1, 2)).or_default().push(10.0);
        c.costs.entry((5, 2)).or_default().push(30.0);
        assert_eq!(c.cost(3, 2), Some(20.0));
        assert_eq!(c.cost(8, 2), Some(30.0));
        assert_eq!(c.cost(5, 1), None);
    }

    #[test]
    fn picks_no_drafts_when_verify_is_expensive() {
        let mut c = DraftChooser::new(3);
        feed(&mut c, 8, 0, 0.020, 0, 4);
        for k in 1..=3 {
            feed(&mut c, 8, k, 0.060 + 0.010 * k as f64, 1, 4);
        }
        assert_eq!(c.choose(&rows(8, 1, 3, 20)), 0);
    }

    #[test]
    fn picks_three_when_acceptance_is_high_and_verify_is_cheap() {
        let mut c = DraftChooser::new(3);
        feed(&mut c, 1, 0, 0.020, 0, 4);
        for k in 1..=3 {
            feed(&mut c, 1, k, 0.021 + 0.001 * k as f64, 3, 4);
        }
        assert_eq!(c.choose(&rows(1, 3, 3, 30)), 3);
    }

    #[test]
    fn a_settled_count_is_left_when_acceptance_collapses() {
        let mut c = DraftChooser::new(3);
        let cost = [0.010, 0.011, 0.012, 0.013];
        let mut seqs = vec![Positions::default(); 4];
        let run = |c: &mut DraftChooser, seqs: &mut Vec<Positions>, steps: usize, accept: usize| {
            let mut ks = Vec::new();
            for _ in 0..steps {
                let k = c.choose(seqs);
                c.observe(4, k, cost[k]);
                if k > 0 {
                    let a = accept.min(k);
                    c.observe_accepts(k, &[a; 4]);
                    for p in seqs.iter_mut() {
                        p.record(k, a);
                    }
                }
                ks.push(k);
            }
            ks
        };
        run(&mut c, &mut seqs, 60, 3);
        assert!(c.choose(&seqs) == 3);
        seqs = vec![Positions::default(); 4];
        let ks = run(&mut c, &mut seqs, 200, 0);
        assert!(ks[100..].iter().all(|&k| k != 3), "{:?}", &ks[100..]);
    }

    #[test]
    fn explores_every_draft_count_before_deciding() {
        let mut c = DraftChooser::new(3);
        let r = rows(2, 0, 1, 0);
        let mut seen = Vec::new();
        for _ in 0..8 {
            let k = c.choose(&r);
            seen.push(k);
            c.observe(2, k, 0.01);
        }
        for k in 0..=3 {
            assert!(seen.contains(&k), "{seen:?}");
        }
    }

    fn simulate(c: &mut DraftChooser, n: usize, steps: usize, cost: [f64; 3], accept: usize) -> Vec<usize> {
        let mut ks = Vec::new();
        let mut seqs = vec![Positions::default(); n];
        for _ in 0..steps {
            let k = c.choose(&seqs);
            c.observe(n, k, cost[k]);
            if k > 0 {
                let a = accept.min(k);
                c.observe_accepts(k, &vec![a; n]);
                for p in &mut seqs {
                    p.record(k, a);
                }
            }
            ks.push(k);
        }
        ks
    }

    #[test]
    fn a_no_draft_choice_is_retested_on_a_doubling_schedule_then_retired() {
        let mut c = DraftChooser::new(2);
        let ks = simulate(&mut c, 4, 400, [0.010, 0.050, 0.060], 0);
        let late: Vec<usize> = (12..ks.len()).filter(|&i| ks[i] > 0 && ks[i - 1] == 0).collect();
        assert_eq!(late.len(), 3, "{ks:?}");
        assert!(late[1] - late[0] < late[2] - late[1], "{late:?}");
        assert!(ks[late[2] + 40..].iter().all(|&k| k == 0));
    }

    #[test]
    fn a_retest_notices_that_verify_became_cheap() {
        let mut c = DraftChooser::new(2);
        simulate(&mut c, 4, 40, [0.010, 0.050, 0.060], 2);
        let ks = simulate(&mut c, 4, 200, [0.010, 0.011, 0.012], 2);
        assert_eq!(*ks.last().unwrap(), 2, "{ks:?}");
    }
}
