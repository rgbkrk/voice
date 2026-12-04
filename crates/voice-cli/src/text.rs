//! Text preprocessing for TTS: markdown stripping, substitutions, and `.voice-subs`.

use pulldown_cmark::{Event, Options, Parser as MdParser, Tag, TagEnd};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Built-in substitutions for common tech terms that G2P mispronounces.
const TECH_SUBS: &[(&str, &str)] = &[("VS Code", "V S Code")];

/// Strip markdown/MDX to clean prose for TTS using `pulldown-cmark`.
pub(crate) fn strip_markdown(text: &str) -> String {
    let text = strip_frontmatter(text);

    let opts = Options::ENABLE_YAML_STYLE_METADATA_BLOCKS
        | Options::ENABLE_STRIKETHROUGH
        | Options::ENABLE_TABLES;
    let parser = MdParser::new_ext(&text, opts);

    let mut out = String::new();
    let mut skip_depth: usize = 0;

    for event in parser {
        match event {
            Event::Start(Tag::CodeBlock(_)) | Event::Start(Tag::Image { .. }) => {
                skip_depth += 1;
            }
            Event::End(TagEnd::CodeBlock) | Event::End(TagEnd::Image) => {
                skip_depth = skip_depth.saturating_sub(1);
            }
            _ if skip_depth > 0 => {}
            Event::Text(t) => out.push_str(&t),
            Event::SoftBreak => out.push(' '),
            Event::HardBreak => out.push('\n'),
            Event::End(TagEnd::Paragraph)
            | Event::End(TagEnd::Heading(_))
            | Event::End(TagEnd::Item)
            | Event::End(TagEnd::BlockQuote(_)) => {
                out.push('\n');
            }
            Event::Code(t) => out.push_str(&t),
            _ => {}
        }
    }

    out
}

fn strip_frontmatter(text: &str) -> String {
    let trimmed = text.trim_start();
    if let Some(rest) = trimmed.strip_prefix("---") {
        if let Some(end) = rest.find("\n---") {
            let after = &rest[end + 4..];
            return after.trim_start_matches('\n').to_string();
        }
    }
    text.to_string()
}

pub(crate) fn apply_substitutions(text: &str, subs: &[(String, String)]) -> String {
    let mut result = text.to_string();
    for (from, to) in subs {
        result = result.replace(from.as_str(), to.as_str());
    }
    result
}

pub(crate) fn apply_tech_subs(text: &str) -> String {
    let mut result = text.to_string();
    for (from, to) in TECH_SUBS {
        result = result.replace(from, to);
    }
    result
}

fn parse_subs(raw: &[String]) -> Vec<(String, String)> {
    raw.iter()
        .filter_map(|s| {
            let (k, v) = s.split_once('=')?;
            Some((k.to_string(), v.to_string()))
        })
        .collect()
}

fn load_sub_file(path: &Path) -> Result<Vec<(String, String)>, String> {
    let contents = std::fs::read_to_string(path)
        .map_err(|e| format!("Failed to read sub-file {}: {e}", path.display()))?;
    Ok(contents
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .filter_map(|l| {
            let (k, v) = l.split_once('=')?;
            Some((k.to_string(), v.to_string()))
        })
        .collect())
}

/// Walk up from the current directory looking for a `.voice-subs` file.
pub(crate) fn find_sub_file() -> Option<PathBuf> {
    let mut dir = std::env::current_dir().ok()?;
    loop {
        let candidate = dir.join(".voice-subs");
        if candidate.is_file() {
            return Some(candidate);
        }
        if !dir.pop() {
            return None;
        }
    }
}

/// Merge substitutions from a file and CLI flags. Values wrapped in `/slashes/`
/// become G2P phoneme overrides; everything else is a text substitution sorted
/// longest-key-first.
pub(crate) fn collect_subs(
    cli_subs: &[String],
    file_path: Option<&Path>,
) -> (Vec<(String, String)>, HashMap<String, String>) {
    let mut map = HashMap::<String, String>::new();

    if let Some(path) = file_path {
        match load_sub_file(path) {
            Ok(entries) => {
                for (k, v) in entries {
                    map.insert(k, v);
                }
            }
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
    }

    for (k, v) in parse_subs(cli_subs) {
        map.insert(k, v);
    }

    let mut text_subs = Vec::new();
    let mut phoneme_overrides = HashMap::new();

    for (k, v) in map {
        if v.starts_with('/') && v.ends_with('/') && v.len() > 2 {
            phoneme_overrides.insert(k.to_lowercase(), v[1..v.len() - 1].to_string());
        } else {
            text_subs.push((k, v));
        }
    }

    text_subs.sort_by_key(|b| std::cmp::Reverse(b.0.len()));
    (text_subs, phoneme_overrides)
}

/// Apply markdown stripping, tech subs, and text substitutions before sending
/// text to the daemon.
pub(crate) fn preprocess_text(
    text: String,
    markdown: bool,
    cli_subs: &[String],
    sub_file: Option<PathBuf>,
) -> (String, HashMap<String, String>) {
    let text = if markdown {
        strip_markdown(&text)
    } else {
        text
    };
    let sub_file = sub_file.or_else(find_sub_file);
    let (subs, phoneme_overrides) = collect_subs(cli_subs, sub_file.as_deref());
    let text = apply_tech_subs(&text);
    let text = if subs.is_empty() {
        text
    } else {
        apply_substitutions(&text, &subs)
    };
    (text, phoneme_overrides)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_markdown_and_frontmatter() {
        let input = "---\ntitle: Test\n---\n# Hello\n\nUse `HashMap` and [docs](https://example.com).\n\n```rust\nfn main() {}\n```\n";
        let out = strip_markdown(input);
        assert!(out.contains("Hello"));
        assert!(out.contains("HashMap"));
        assert!(out.contains("docs"));
        assert!(!out.contains("title: Test"));
        assert!(!out.contains("https://example.com"));
        assert!(!out.contains("fn main"));
    }

    #[test]
    fn collects_text_and_phoneme_subs() {
        let raw = vec![
            "nteract=interact".to_string(),
            "nteract.io=interact dot I O".to_string(),
            "kokoro=/kəkˈɔɹoʊ/".to_string(),
        ];
        let (text_subs, phoneme_overrides) = collect_subs(&raw, None);
        assert_eq!(text_subs[0].0, "nteract.io");
        assert_eq!(text_subs[1].0, "nteract");
        assert_eq!(
            phoneme_overrides.get("kokoro").map(String::as_str),
            Some("kəkˈɔɹoʊ")
        );
    }
}
