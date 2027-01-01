use super::parse::control;
use super::{Match, Pattern};

enum Part {
    Text(String),
    Group(usize),
}

/// What a match is replaced with: text with `\1` or `\g<name>` where a group's text goes.
pub struct Template(Vec<Part>);

impl Template {
    pub fn new(template: &str, pattern: &Pattern) -> Result<Template, String> {
        let mut parts = Vec::new();
        let mut text = String::new();
        let mut rest = template.chars();
        while let Some(c) = rest.next() {
            if c != '\\' {
                text.push(c);
                continue;
            }
            let c = rest.next().ok_or("bad escape (end of pattern)")?;
            let group = match c {
                'g' => {
                    let after = rest.as_str().strip_prefix('<').ok_or("missing <")?;
                    let (name, after) = after.split_once('>').ok_or("missing >, unterminated name")?;
                    rest = after.chars();
                    let numbered = !name.is_empty() && name.bytes().all(|b| b.is_ascii_digit());
                    if numbered {
                        name.parse().map_err(|_| "invalid group reference")?
                    } else {
                        pattern.group_named(name).ok_or_else(|| format!("unknown group name {name:?}"))?
                    }
                }
                '0' => {
                    text.push(octal(&mut rest, 0)?);
                    continue;
                }
                '1'..='9' => {
                    let first = c as u32 - '0' as u32;
                    let next: Vec<u32> = digits_after(rest.as_str());
                    if first < 8 && next.len() == 2 && next.iter().all(|digit| *digit < 8) {
                        text.push(octal(&mut rest, first)?);
                        continue;
                    }
                    match next.first() {
                        Some(second) => {
                            rest.next();
                            (first * 10 + second) as usize
                        }
                        None => first as usize,
                    }
                }
                _ => {
                    match control(c) {
                        Some(control) => text.push(control),
                        None if c == 'b' => text.push('\u{8}'),
                        None if c == '\\' => text.push('\\'),
                        None if c.is_ascii_alphabetic() => {
                            return Err(format!("bad escape \\{c}"));
                        }
                        None => text.extend(['\\', c]),
                    }
                    continue;
                }
            };
            if group >= pattern.groups {
                return Err(format!("invalid group reference {group}"));
            }
            parts.push(Part::Text(std::mem::take(&mut text)));
            parts.push(Part::Group(group));
        }
        parts.push(Part::Text(text));
        Ok(Template(parts))
    }

    pub fn fill(&self, found: &Match) -> String {
        self.0
            .iter()
            .map(|part| match part {
                Part::Text(text) => text.as_str(),
                Part::Group(group) => found.group(*group).unwrap_or_default(),
            })
            .collect()
    }
}

fn digits_after(rest: &str) -> Vec<u32> {
    rest.chars().take(2).map_while(|c| c.to_digit(10)).collect()
}

fn octal(rest: &mut std::str::Chars, start: u32) -> Result<char, String> {
    let mut value = start;
    for _ in 0..2 {
        let Some(digit) = rest.as_str().chars().next().and_then(|c| c.to_digit(8)) else {
            break;
        };
        rest.next();
        value = value * 8 + digit;
    }
    if value > 0o377 {
        return Err("octal escape value outside of range 0-0o377".into());
    }
    char::from_u32(value).ok_or_else(|| "bad octal escape".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filled(pattern: &str, template: &str, text: &str) -> Result<String, String> {
        let pattern = Pattern::new(pattern)?;
        let template = Template::new(template, &pattern)?;
        Ok(pattern.replace_all(text, |found| template.fill(found)).into_owned())
    }

    #[test]
    fn groups_go_in_by_number_and_by_name_and_an_unmatched_one_is_empty() {
        let joined = filled(r"(?P<a>\w+)-(\w+)(!)?", r"\2\g<a>\3\g<0>\n\.", "left-right");
        assert_eq!(joined.as_deref(), Ok("rightleftleft-right\n\\."));
    }

    #[test]
    fn a_group_that_does_not_exist_or_an_unknown_escape_is_refused() {
        for broken in [r"\2", r"\g<b>", r"\g<9", r"\q", "\\"] {
            assert!(filled("(a)", broken, "a").is_err(), "{broken}");
        }
    }
}
