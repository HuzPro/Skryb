//! One JSON object from the window, read field by field with its type checked. What is wrong is named in a sentence.

use serde_json::{Map, Value};

pub(crate) struct Fields<'a> {
    object: &'a Map<String, Value>,
    name: String,
}

type Read<T> = Result<T, String>;

impl<'a> Fields<'a> {
    pub fn new(document: &'a Value, name: impl Into<String>) -> Read<Self> {
        let name = name.into();
        match document {
            Value::Object(object) => Ok(Self { object, name }),
            _ => Err(format!("{name} must be an object.")),
        }
    }

    pub fn object(&self) -> &'a Map<String, Value> {
        self.object
    }

    pub fn has(&self, key: &str) -> bool {
        self.object.contains_key(key)
    }

    pub fn section(&self, key: &str) -> Read<Self> {
        Self::new(self.get(key)?, format!("{}.{key}", self.name))
    }

    pub fn text(&self, key: &str) -> Read<&'a str> {
        self.get(key)?.as_str().ok_or_else(|| self.wrong(key, "text"))
    }

    pub fn flag(&self, key: &str) -> Read<bool> {
        self.get(key)?.as_bool().ok_or_else(|| self.wrong(key, "true or false"))
    }

    pub fn items(&self, key: &str) -> Read<&'a [Value]> {
        self.get(key)?.as_array().map(Vec::as_slice).ok_or_else(|| self.wrong(key, "a list"))
    }

    pub fn texts(&self, key: &str) -> Read<Vec<&'a str>> {
        let texts: Option<_> = self.items(key)?.iter().map(Value::as_str).collect();
        texts.ok_or_else(|| self.wrong(key, "a list of text"))
    }

    pub fn number(&self, key: &str) -> Read<f64> {
        self.get(key)?.as_f64().filter(|number| number.is_finite()).ok_or_else(|| self.wrong(key, "a number"))
    }

    pub fn whole(&self, key: &str) -> Read<i64> {
        self.get(key)?.as_i64().ok_or_else(|| self.wrong(key, "a whole number"))
    }

    pub fn one_of(&self, key: &str, choices: &[&'static str]) -> Read<&'static str> {
        let value = self.text(key)?;
        choices
            .iter()
            .find(|choice| **choice == value)
            .copied()
            .ok_or_else(|| self.wrong(key, &format!("one of {}", choices.join(", "))))
    }

    fn get(&self, key: &str) -> Read<&'a Value> {
        self.object.get(key).ok_or_else(|| format!("{}.{key} is missing.", self.name))
    }

    fn wrong(&self, key: &str, wanted: &str) -> String {
        format!("{}.{key} must be {wanted}.", self.name)
    }
}
