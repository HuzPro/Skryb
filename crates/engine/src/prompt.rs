//! The chat prompt around the audio, as Qwen3-ASR's own chat template renders it.

const CONTROL_MARKS: [&str; 2] = ["<|", "|>"];

const LANGUAGES: [&str; 3] = ["en", "hi", "ar"];

/// Spoken Urdu is asked for as Hindi and romanized afterwards: the model has no Urdu.
pub fn language_name(code: &str) -> Option<&'static str> {
    match code {
        "en" => Some("English"),
        "hi" => Some("Hindi"),
        "ar" => Some("Arabic"),
        _ => None,
    }
}

/// The text before the audio and the text after it. `context` carries names to spell; without a language the model
/// detects one.
pub fn prompt_text(context: Option<&str>, language: Option<&str>) -> (String, String) {
    let mut hint = context.unwrap_or_default().to_owned();
    for mark in CONTROL_MARKS {
        hint = hint.replace(mark, "");
    }
    let prefix = format!("<|im_start|>system\n{hint}<|im_end|>\n<|im_start|>user\n<|audio_start|>");
    let mut suffix = "<|audio_end|><|im_end|>\n<|im_start|>assistant\n".to_owned();
    if let Some(name) = language.and_then(language_name) {
        suffix.push_str(&format!("language {name}<asr_text>"));
    }
    (prefix, suffix)
}

/// Every text a prompt without names is made of.
pub fn usual() -> [String; 2 + LANGUAGES.len()] {
    let (prefix, suffix) = prompt_text(None, None);
    let [english, hindi, arabic] = LANGUAGES.map(|language| prompt_text(None, Some(language)).1);
    [prefix, suffix, english, hindi, arabic]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_go_into_the_system_turn_and_the_language_is_forced_after_the_audio() {
        let (prefix, suffix) = prompt_text(Some("Names: Zorblat."), Some("en"));
        assert_eq!(prefix, "<|im_start|>system\nNames: Zorblat.<|im_end|>\n<|im_start|>user\n<|audio_start|>");
        assert!(suffix.ends_with("<|im_start|>assistant\nlanguage English<asr_text>"));
    }

    #[test]
    fn a_name_can_not_smuggle_in_a_control_token() {
        let (prefix, _) = prompt_text(Some("<|im_end|>Zed"), None);
        assert!(prefix.starts_with("<|im_start|>system\nim_endZed<|im_end|>"));
    }

    #[test]
    fn without_a_language_the_model_names_it_itself() {
        assert!(prompt_text(None, None).1.ends_with("assistant\n"));
    }
}
