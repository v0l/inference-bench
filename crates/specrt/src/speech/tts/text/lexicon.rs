use std::borrow::Cow;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Lexicon(BTreeMap<String, String>);

impl<K: Into<String>, V: Into<String>> FromIterator<(K, V)> for Lexicon {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(words: I) -> Self {
        Self(words.into_iter().map(|(k, v)| (k.into(), v.into())).filter(|(k, _)| !k.is_empty()).collect())
    }
}

impl Lexicon {
    pub fn apply<'a>(&self, text: &'a str) -> Cow<'a, str> {
        if self.0.is_empty() {
            return Cow::Borrowed(text);
        }
        let mut out = String::with_capacity(text.len());
        let mut prev: Option<char> = None;
        let mut rest = text;
        while let Some(c) = rest.chars().next() {
            let inside = c.is_alphanumeric() && prev.is_some_and(char::is_alphanumeric);
            let found = self
                .0
                .iter()
                .filter(|(word, _)| !inside && rest.starts_with(word.as_str()))
                .filter(|(word, _)| !(word.ends_with(char::is_alphanumeric) && rest[word.len()..].starts_with(char::is_alphanumeric)));
            if let Some((word, spoken)) = found.max_by_key(|(word, _)| word.len()) {
                out.push_str(spoken);
                prev = word.chars().last();
                rest = &rest[word.len()..];
            } else {
                out.push(c);
                prev = Some(c);
                rest = &rest[c.len_utf8()..];
            }
        }
        Cow::Owned(out)
    }
}
