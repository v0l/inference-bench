use super::graph::{Language, SegmentRules, TextRules};
use super::search::{Token, Transducer};
use super::vad::{self, Vad};
use anyhow::Result;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    pub words: Vec<Word>,
    pub tokens: Vec<Token>,
}

#[derive(Clone, Debug, PartialEq)]
struct Draft {
    text: String,
    first: usize,
    last: usize,
    last_letter: usize,
    tokens: Vec<Token>,
}

const WORD_START: char = '▁';

fn drafts(pieces: &[String], tokens: &[Token], silent: &[u32]) -> Vec<Draft> {
    let mut out: Vec<Draft> = Vec::new();
    for k in tokens.iter().filter(|k| !silent.contains(&k.id)) {
        let piece = &pieces[k.id as usize];
        match out.last_mut() {
            Some(word) if !piece.starts_with(WORD_START) => {
                word.text.push_str(piece);
                word.last = k.frame;
                if piece.chars().any(char::is_alphanumeric) {
                    word.last_letter = k.frame;
                }
                word.tokens.push(*k);
            }
            _ => out.push(Draft { text: piece.replace(WORD_START, ""), first: k.frame, last: k.frame, last_letter: k.frame, tokens: vec![*k] }),
        }
    }
    out.retain(|w| !w.text.is_empty());
    out
}

fn ends_sentence(word: &str, rules: &TextRules) -> bool {
    word.strip_suffix(['"', '»']).unwrap_or(word).ends_with(|c| rules.ends.contains(c))
}

fn capitalised(word: &str) -> String {
    match word.char_indices().find(|(_, c)| c.is_alphanumeric()) {
        Some((i, c)) if c.is_alphabetic() => format!("{}{}{}", &word[..i], c.to_uppercase(), &word[i + c.len_utf8()..]),
        _ => word.to_string(),
    }
}

fn balance_quotes(words: &mut Vec<Draft>) {
    for w in words.iter_mut() {
        let from = w.text.find(char::is_alphanumeric).unwrap_or(w.text.len());
        let mut text = w.text[..from].replace('»', "«") + &w.text[from..];
        let to = text.char_indices().rev().find(|(_, c)| c.is_alphanumeric()).map_or(0, |(i, c)| i + c.len_utf8());
        text = text[..to].to_string() + &text[to..].replace('«', "»");
        w.text = text;
    }
    let mut open = Vec::new();
    for (i, w) in words.iter_mut().enumerate() {
        w.text.retain(|c| {
            if c == '«' {
                open.push(i);
            }
            c != '»' || open.pop().is_some()
        });
    }
    for i in open {
        if let Some(at) = words[i].text.rfind('«') {
            words[i].text.remove(at);
        }
    }
    words.retain(|w| !w.text.is_empty());
}

fn compress(pcm: &[f32], voiced: &[bool], from: usize, r: &SegmentRules) -> (Vec<f32>, Vec<usize>) {
    let n = voiced.len();
    let first = voiced.iter().position(|v| *v);
    let mut keep = Vec::new();
    let mut i = 0;
    while i < n {
        if voiced[i] {
            keep.push(i);
            i += 1;
            continue;
        }
        let end = voiced[i..].iter().position(|v| *v).map_or(n, |p| i + p);
        let leading = first.is_none_or(|f| i < f);
        keep.extend((i..end).filter(|k| {
            let (after, before) = (k - i, end - k);
            let short = if leading { before <= r.lead } else { end - i <= r.pause_max || after < r.pause_keep || before <= r.pause_keep };
            short || (end == n && after < r.pause_keep)
        }));
        i = end;
    }
    let pad = first.map_or(0, |f| r.lead_min.saturating_sub(keep.iter().position(|k| *k >= f).unwrap_or(keep.len())));
    let mut out = vec![0f32; pad * r.frame];
    keep.iter().for_each(|k| out.extend_from_slice(&pcm[k * r.frame..(k + 1) * r.frame]));
    out.resize(out.len() + r.tail, 0.0);
    let start = from + keep.first().copied().unwrap_or(0);
    (out, std::iter::repeat_n(start, pad).chain(keep.into_iter().map(|k| from + k)).collect())
}

fn longest_pause(words: &[Draft], seconds: f64) -> Option<usize> {
    let gaps = words.windows(2).map(|w| w[1].first as f64 * seconds - w[0].last as f64 * seconds);
    gaps.enumerate().fold((0.0, None), |(top, at), (i, g)| if g > top { (g, Some(i)) } else { (top, at) }).1
}

fn between(words: &[Draft], j: usize, seconds: f64) -> usize {
    let middle = (words[j].last as f64 * seconds + words[j + 1].first as f64 * seconds) / 2.0;
    (middle / seconds + 0.5) as usize
}

fn spans(words: &[Draft], from: i64, voiced: &[bool], lag: i64, touch: i64) -> Vec<(i64, i64)> {
    let silent = |f: i64| usize::try_from(f).ok().and_then(|f| voiced.get(f)) == Some(&false);
    let (mut from, mut out) = (from, Vec::<(i64, i64)>::new());
    for w in words {
        let mut a = (w.first as i64 - lag).max(from);
        let mut b = (w.last_letter as i64 + 1 - lag).max(a + 1);
        while b - a > 1 && silent(a) {
            a += 1;
        }
        while b - a > 1 && silent(b - 1) {
            b -= 1;
        }
        out.push((a, b));
        from = b;
    }
    for i in 1..out.len() {
        if out[i].0 - out[i - 1].1 <= touch {
            out[i - 1].1 = out[i].0;
        }
    }
    out
}

fn shown(text: &str, language: &Language) -> String {
    match language.quotes {
        Some((open, close)) => text.replace('«', &open.to_string()).replace('»', &close.to_string()),
        None => text.to_string(),
    }
}

pub struct Recognizer {
    pub model: Transducer,
    vad: Vad,
}

impl Recognizer {
    pub fn open(source: &Path) -> Result<Recognizer> {
        let model = Transducer::open(source)?;
        let detector = vad::find(source, &model.plan.spec.vad.file).or_else(|_| {
            let candidates: Vec<PathBuf> = if super::pack::is_pack(source) {
                vec![source.parent().unwrap_or(source).to_path_buf()]
            } else {
                vec![]
            };
            let mut last = None;
            for candidate in candidates {
                match vad::find(&candidate, &model.plan.spec.vad.file) {
                    Ok(found) => return Ok(found),
                    Err(e) => last = Some(e),
                }
            }
            Err(last.unwrap_or_else(|| anyhow::anyhow!("the speech detector {} is not in {} or its parent folder", model.plan.spec.vad.file, source.display())))
        })?;
        tracing::info!(model = %source.display(), detector = %detector.display(), languages = model.plan.languages.len(), "speech transducer loaded");
        Ok(Recognizer { vad: Vad::open(&detector, &model)?, model })
    }

    pub fn voiced(&self, pcm: &[f32]) -> Result<Vec<bool>> {
        self.vad.flags(pcm, self.model.plan.spec.segment.frame)
    }

    pub fn transcribe(&self, pcm: &[f32], language: usize) -> Result<Vec<Piece>> {
        let r = &self.model.plan.spec.segment;
        let mut pcm = pcm.to_vec();
        pcm.resize(pcm.len().next_multiple_of(r.frame), 0.0);
        let voiced = self.voiced(&pcm)?;
        pieces(&self.model, &pcm, &voiced, language, |x| self.model.recognize(x, language))
    }
}

fn pieces(model: &Transducer, pcm: &[f32], voiced: &[bool], language: usize, recognize: impl Fn(&[f32]) -> Result<Vec<Token>>) -> Result<Vec<Piece>> {
    let (r, text) = (&model.plan.spec.segment, &model.plan.spec.text);
    let (seconds, lang) = (model.plan.frame_seconds(), &model.plan.languages[language]);
    let lag = (r.lag / seconds).round() as i64;
    let n = voiced.len();
    let mut out = Vec::new();
    let (mut open, mut context, mut ended, mut last_end) = (0usize, 0usize, true, 0i64);
    while let Some(first) = voiced.iter().skip(open).position(|v| *v).map(|p| open + p) {
        let (mut to, mut quiet) = (first, 0);
        while to < n && to < first + r.cap && quiet < r.quiet {
            quiet = if voiced[to] { 0 } else { quiet + 1 };
            to += 1;
        }
        let finished = quiet >= r.quiet;
        let cut_short = !finished && to < n;
        let from = open.saturating_sub(context);
        let (x, map) = compress(&pcm[from * r.frame..to * r.frame], &voiced[from..to], from, r);
        let tokens: Vec<Token> = recognize(&x)?.into_iter().map(|t| Token { frame: map[t.frame.min(map.len() - 1)], ..t }).collect();
        let mut words = drafts(&model.pieces, &tokens, &text.silent);
        words.retain(|w| w.first >= open);
        let (keep, next, left) = if !cut_short || words.len() < 2 {
            if let Some(w) = words.last_mut().filter(|w| finished && !ends_sentence(&w.text, text)) {
                w.text = format!("{}{}", w.text.trim_end_matches(|c| text.trim.contains(c)), lang.full_stop);
            }
            (words.len(), to, 0)
        } else if let Some(j) = (0..words.len() - 1).rev().find(|j| ends_sentence(&words[*j].text, text)) {
            (j + 1, between(&words, j, seconds), r.context_sentence)
        } else {
            let j = longest_pause(&words, seconds).unwrap_or(words.len() - 2);
            (j + 1, between(&words, j, seconds), r.context_pause)
        };
        (open, context) = (next.max(open + 1), left);
        words.truncate(keep);
        let Some(last) = words.last() else { continue };
        let ends = ends_sentence(&last.text, text);
        if ended {
            words[0].text = capitalised(&words[0].text);
        }
        ended = ends;
        balance_quotes(&mut words);
        let times = spans(&words, last_end, voiced, lag, r.touch);
        last_end = times.last().map_or(last_end, |t| t.1);
        let tokens = words.iter().flat_map(|w| w.tokens.iter().copied()).collect();
        let words = words.iter().zip(times).map(|(w, (a, b))| Word { text: shown(&w.text, lang), start: a as f64 * seconds, end: b as f64 * seconds }).collect();
        out.push(Piece { words, tokens });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str) -> Draft {
        Draft { text: text.into(), first: 0, last: 0, last_letter: 0, tokens: Vec::new() }
    }

    #[test]
    fn quotes_turn_to_face_their_word_and_lone_ones_go() {
        for (said, want) in [
            ("Проект «Кто сверху", "Проект Кто сверху"),
            ("Фильм Одиссея» собрал", "Фильм Одиссея собрал"),
            ("фильм »Одиссея« собрал", "фильм «Одиссея» собрал"),
            ("«Да», сказал он", "«Да», сказал он"),
            ("сказал « да", "сказал да"),
        ] {
            let mut words = said.split(' ').map(word).collect();
            balance_quotes(&mut words);
            assert_eq!(words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" "), want);
        }
    }

    #[test]
    fn a_sentence_starts_with_a_capital_but_not_inside_a_number() {
        assert_eq!(capitalised("20th"), "20th");
        assert_eq!(capitalised("«привет»"), "«Привет»");
    }

    fn rules() -> SegmentRules {
        let config = include_str!("../../../tests/fixtures/speech/zipformer-en-ru-uk/config.json");
        super::super::plan(&serde_json::from_str(config).unwrap()).unwrap().spec.segment
    }

    #[test]
    fn a_short_lead_is_padded_with_quiet_and_a_long_pause_is_cut() {
        let r = rules();
        let (x, map) = compress(&vec![0.0; 20 * r.frame], &[true; 20], 174, &r);
        assert_eq!((x.len(), map.len()), ((r.lead_min + 20) * r.frame + r.tail, r.lead_min + 20));
        assert!(map[..r.lead_min].iter().all(|f| *f == 174) && map[r.lead_min + 1] == 175);
        let voiced: Vec<bool> = (0..120).map(|i| !(10..110).contains(&i)).collect();
        let (_, map) = compress(&vec![0.0; 120 * r.frame], &voiced, 0, &r);
        assert_eq!(map.len(), r.lead_min + 20 + 2 * r.pause_keep);
    }
}
