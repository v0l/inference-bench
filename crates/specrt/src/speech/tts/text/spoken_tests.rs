use super::{Lang, Lexicon, Rules, normalize_text};

fn say(text: &str) -> String {
    normalize_text(text, Lang::En, Rules::DEFAULT)
}

#[test]
fn a_known_initialism_with_vowels_is_spelled() {
    assert_eq!(say("signed the MOU on Tuesday"), "signed the M-O-U on Tuesday");
    assert_eq!(say("The new AI model in the UK."), "The new A-I model in the U-K.");
}

#[test]
fn an_initialism_with_no_vowel_is_spelled() {
    assert_eq!(say("BTC, (XRP) and \"SSH\"!"), "B-T-C, X-R-P, and \"S-S-H\"!");
}

#[test]
fn a_plural_or_possessive_initialism_is_spelled() {
    assert_eq!(say("Two CEOs, three GPUs and the BBC's man"), "Two C-E-Os, three G-P-Us and the B-B-C's man");
}

#[test]
fn a_dotted_initialism_is_spelled() {
    assert_eq!(say("The U.S. and the E.U. agreed."), "The U-S and the E-U agreed.");
    assert_eq!(say("made in the U.S.A."), "made in the U-S-A.");
}

#[test]
fn words_said_as_words_stay_words() {
    for text in ["NASA and NATO signed", "this is NOT ok", "BREAKING NEWS today", "Henry VIII and XVI", "Mr. MY BY GYM", "GPT-5 over USB-C"] {
        assert!(!say(text).contains("-A-") && !say(text).contains("N-") && !say(text).contains("V-"), "{text}: {}", say(text));
    }
    assert_eq!(say("NASA and NATO"), "NASA and NATO");
}

#[test]
fn initialisms_are_english_only_and_can_be_turned_off() {
    assert_eq!(normalize_text("die BBC", Lang::De, Rules::DEFAULT), "die BBC");
    assert_eq!(normalize_text("the BBC", Lang::En, Rules::NONE), "the BBC");
}

#[test]
fn an_unspaced_dash_is_a_pause() {
    assert_eq!(say("The vote failed—again—by two votes."), "The vote failed, again, by two votes.");
    assert_eq!(say("ten – twelve"), "ten, twelve");
    assert_eq!(say("pages 10–12"), "pages 10 12");
}

#[test]
fn a_bullet_or_bar_is_a_pause() {
    assert_eq!(say("• Markets rally • Rates hold | Storm"), "Markets rally, Rates hold, Storm");
}

#[test]
fn a_bracketed_citation_number_is_dropped() {
    assert_eq!(say("would proceed [1]."), "would proceed.");
    assert_eq!(say("proceed [2, 3] soon"), "proceed soon");
    assert_eq!(say("said [the plan] would"), "said the plan would");
}

#[test]
fn stacked_marks_are_one_mark() {
    assert_eq!(say("what?! Really?? Yes!!!"), "what? Really? Yes!");
}

#[test]
fn a_tilde_not_before_a_number_is_silent() {
    assert_eq!(say("$5 ~ soon"), "5 dollars soon");
}

#[test]
fn markdown_marks_are_not_read() {
    assert_eq!(say("> He said so."), "He said so.");
    assert_eq!(say("## Headlines\n\n[Markets](https://example.com/a_(b)) rally"), "Headlines. Markets rally");
    assert_eq!(say("> 5 percent"), say("\n> 5 percent"));
    assert_eq!(say("#FreeSpeech"), "#FreeSpeech");
}

#[test]
fn the_callers_lexicon_replaces_whole_words_only() {
    let lexicon: Lexicon = [("npub", "en pub"), ("sat", "satoshi"), ("C++", "C plus plus"), ("lightning network", "Lightning")].into_iter().collect();
    assert_eq!(lexicon.apply("Send your npub, not npubs; 1 sat (C++) on the lightning network."), "Send your en pub, not npubs; 1 satoshi (C plus plus) on the Lightning.");
    assert_eq!(Lexicon::default().apply("npub"), "npub");
}
