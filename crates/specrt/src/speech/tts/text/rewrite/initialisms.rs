use super::super::Lang;

const SPELLED: &[&str] = &[
    "AI", "AMD", "API", "APU", "ATM", "BBC", "CEO", "CFO", "CIA", "CPU", "CTO", "COO", "DOE", "DOJ", "ECB", "EPA", "ETF", "EU", "FBI", "FDA", "GDP", "GPU", "IBM", "IMF", "IPO", "IRS", "KYC", "MOU",
    "NYC", "NYT", "SEC", "UAE", "UI", "UK", "UN", "URL", "USA", "USB", "UX",
];
const SOUNDS: &[&str] = &["BRR", "HMM", "MM", "MMM", "PFFT", "PM", "PSST", "SH", "SHH", "ZZZ"];
const LONGEST: usize = 5;

fn spell(letters: impl Iterator<Item = char>) -> String {
    letters.map(String::from).collect::<Vec<_>>().join("-")
}

fn dotted(body: &str) -> Option<String> {
    let parts: Vec<&str> = body.split('.').collect();
    let letter = |p: &&str| p.len() == 1 && p.bytes().all(|b| b.is_ascii_uppercase());
    (parts.len() > 1 && parts.iter().all(letter)).then(|| spell(parts.iter().flat_map(|p| p.chars())))
}

fn is_initialism(stem: &str) -> bool {
    if stem.len() < 2 || stem.len() > LONGEST || !stem.bytes().all(|b| b.is_ascii_uppercase()) {
        return false;
    }
    let roman = stem.bytes().all(|b| matches!(b, b'I' | b'V' | b'X'));
    let vowelless = !stem.contains(['A', 'E', 'I', 'O', 'U', 'Y']);
    SPELLED.contains(&stem) || vowelless && !roman && !SOUNDS.contains(&stem)
}

fn plain(body: &str) -> Option<String> {
    let stem = ["'s", "s"].iter().find_map(|end| body.strip_suffix(end)).unwrap_or(body);
    is_initialism(stem).then(|| format!("{}{}", spell(stem.chars()), &body[stem.len()..]))
}

pub(super) fn initialisms(word: &str, lang: Lang) -> Option<String> {
    if lang != Lang::En {
        return None;
    }
    let start = word.find(|c: char| c.is_alphanumeric())?;
    let end = word.trim_end_matches(|c: char| !c.is_alphanumeric()).len();
    let (lead, body, tail) = (&word[..start], &word[start..end], &word[end..]);
    let (spoken, tail) = match dotted(body) {
        Some(spoken) => (spoken, tail.strip_prefix('.').unwrap_or(tail)),
        None => (plain(body)?, tail),
    };
    Some(format!("{lead}{spoken}{tail}"))
}
