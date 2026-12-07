//! A tiny localisation layer: TOML catalogs (`i18n/<lang>.toml`) embedded in the binary,
//! `{name}` placeholders and CLDR plural forms for English and Polish.
//!
//! A catalog entry is either a plain string or a table of plural forms selected by the
//! `count` argument:
//!
//! ```toml
//! "status.waiting" = "Waiting for a recorder"
//! [pending]
//! one = "{count} new recording"
//! other = "{count} new recordings"
//! ```
//!
//! Lookups fall back to English, then to the key itself. Use the [`tr!`](crate::tr) macro.
//! Adding a language: add its catalog to [`Lang`], [`CATALOG_SOURCES`] and [`plural_category`].

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

/// UI languages with a catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Lang {
    En,
    Pl,
}

impl Lang {
    pub const ALL: [Lang; 2] = [Lang::En, Lang::Pl];

    /// The code stored in the settings (`UiPrefs::language`).
    pub fn code(self) -> &'static str {
        match self {
            Lang::En => "en",
            Lang::Pl => "pl",
        }
    }

    /// The language's own name (never translated).
    pub fn native_name(self) -> &'static str {
        match self {
            Lang::En => "English",
            Lang::Pl => "Polski",
        }
    }

    /// A language for a BCP 47-ish tag (`pl`, `pl-PL`, `pl_PL.UTF-8`); `None` if unsupported.
    pub fn from_tag(tag: &str) -> Option<Lang> {
        let primary = tag.split(['-', '_', '.']).next().unwrap_or("").to_ascii_lowercase();
        Lang::ALL.into_iter().find(|l| l.code() == primary)
    }

    /// Resolve a settings value: `"auto"` (or anything unknown) means the system language,
    /// falling back to English.
    pub fn resolve(setting: &str) -> Lang {
        Lang::from_tag(setting).unwrap_or_else(|| {
            sys_locale::get_locales().find_map(|tag| Lang::from_tag(&tag)).unwrap_or(Lang::En)
        })
    }

    fn index(self) -> u8 {
        self as u8
    }

    fn from_index(i: u8) -> Lang {
        if i == Lang::Pl as u8 { Lang::Pl } else { Lang::En }
    }
}

/// The embedded catalog sources.
const CATALOG_SOURCES: [(Lang, &str); 2] =
    [(Lang::En, include_str!("../i18n/en.toml")), (Lang::Pl, include_str!("../i18n/pl.toml"))];

/// CLDR plural categories used by our languages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Plural {
    One,
    Few,
    Many,
    Other,
}

impl Plural {
    fn key(self) -> &'static str {
        match self {
            Plural::One => "one",
            Plural::Few => "few",
            Plural::Many => "many",
            Plural::Other => "other",
        }
    }
}

/// The CLDR plural category of an integer count (cardinal numbers).
///
/// - English: `one` for 1, otherwise `other`.
/// - Polish: `one` for 1; `few` when n % 10 is 2–4 and n % 100 is not 12–14; otherwise `many`.
pub fn plural_category(lang: Lang, n: i64) -> Plural {
    let n = n.unsigned_abs();
    match lang {
        Lang::En => {
            if n == 1 {
                Plural::One
            } else {
                Plural::Other
            }
        }
        Lang::Pl => {
            let (m10, m100) = (n % 10, n % 100);
            if n == 1 {
                Plural::One
            } else if (2..=4).contains(&m10) && !(12..=14).contains(&m100) {
                Plural::Few
            } else {
                Plural::Many
            }
        }
    }
}

/// One catalog message.
#[derive(Debug, Clone, PartialEq)]
pub enum Message {
    Text(String),
    /// Plural forms by CLDR category name (`one`, `few`, `many`, `other`).
    Plural(HashMap<String, String>),
}

pub type Catalog = HashMap<String, Message>;

/// Parse a catalog. Nested tables other than plural forms are flattened with `.`
/// (`[settings] title = "…"` is the key `settings.title`).
pub fn parse_catalog(src: &str) -> Result<Catalog, toml::de::Error> {
    let table: toml::Table = toml::from_str(src)?;
    let mut out = Catalog::new();
    flatten("", &table, &mut out);
    Ok(out)
}

fn is_plural_table(t: &toml::Table) -> bool {
    !t.is_empty() && t.iter().all(|(k, v)| matches!(k.as_str(), "one" | "few" | "many" | "other") && v.is_str())
}

fn flatten(prefix: &str, table: &toml::Table, out: &mut Catalog) {
    for (k, v) in table {
        let key = if prefix.is_empty() { k.clone() } else { format!("{prefix}.{k}") };
        match v {
            toml::Value::String(s) => {
                out.insert(key, Message::Text(s.clone()));
            }
            toml::Value::Table(t) if is_plural_table(t) => {
                let forms = t.iter().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_owned()))).collect();
                out.insert(key, Message::Plural(forms));
            }
            toml::Value::Table(t) => flatten(&key, t, out),
            other => log::warn!("i18n: ignoring non-string value for {key}: {other}"),
        }
    }
}

fn catalogs() -> &'static HashMap<Lang, Catalog> {
    static CATALOGS: OnceLock<HashMap<Lang, Catalog>> = OnceLock::new();
    CATALOGS.get_or_init(|| {
        CATALOG_SOURCES
            .iter()
            .map(|(lang, src)| {
                let catalog = parse_catalog(src).unwrap_or_else(|e| {
                    log::error!("i18n: catalog {} is damaged: {e}", lang.code());
                    Catalog::new()
                });
                (*lang, catalog)
            })
            .collect()
    })
}

static CURRENT: AtomicU8 = AtomicU8::new(0);

/// Switch the UI language.
pub fn set_language(lang: Lang) {
    CURRENT.store(lang.index(), Ordering::Relaxed);
}

/// The UI language in effect.
pub fn language() -> Lang {
    Lang::from_index(CURRENT.load(Ordering::Relaxed))
}

/// Translate `key` in the current language. See [`tr_in`].
pub fn tr(key: &str, args: &[(&str, String)]) -> String {
    tr_in(language(), key, args)
}

/// Translate `key` in `lang`, with `{name}` placeholders filled from `args`. A plural message
/// picks its form from the `count` argument. Missing keys fall back to English, then the key.
pub fn tr_in(lang: Lang, key: &str, args: &[(&str, String)]) -> String {
    let cats = catalogs();
    let message = cats.get(&lang).and_then(|c| c.get(key)).or_else(|| cats.get(&Lang::En).and_then(|c| c.get(key)));
    let template = match message {
        None => return key.to_owned(),
        Some(Message::Text(s)) => s.as_str(),
        Some(Message::Plural(forms)) => {
            let n = args.iter().find(|(k, _)| *k == "count").and_then(|(_, v)| v.parse::<i64>().ok()).unwrap_or(0);
            let cat = plural_category(lang, n);
            forms
                .get(cat.key())
                .or_else(|| forms.get("other"))
                .or_else(|| forms.get("many"))
                .or_else(|| forms.values().next())
                .map(String::as_str)
                .unwrap_or(key)
        }
    };
    fill(template, args)
}

/// Replace `{name}` with its argument; unknown placeholders are left as they are.
pub fn fill(template: &str, args: &[(&str, String)]) -> String {
    let mut out = String::with_capacity(template.len() + 16);
    let mut rest = template;
    while let Some(start) = rest.find('{') {
        out.push_str(&rest[..start]);
        let after = &rest[start + 1..];
        match after.find('}') {
            Some(end) => {
                let name = &after[..end];
                match args.iter().find(|(k, _)| *k == name) {
                    Some((_, v)) => out.push_str(v),
                    None => {
                        out.push('{');
                        out.push_str(name);
                        out.push('}');
                    }
                }
                rest = &after[end + 1..];
            }
            None => {
                out.push_str(&rest[start..]);
                rest = "";
            }
        }
    }
    out.push_str(rest);
    out
}

/// `tr!("key")` or `tr!("key", name = value, count = n)`: the translated string.
#[macro_export]
macro_rules! tr {
    ($key:expr) => {
        $crate::i18n::tr($key, &[])
    };
    ($key:expr, $($name:ident = $value:expr),+ $(,)?) => {
        $crate::i18n::tr($key, &[$((stringify!($name), ($value).to_string())),+])
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn placeholders(s: &str) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        let mut rest = s;
        while let Some(start) = rest.find('{') {
            let after = &rest[start + 1..];
            let Some(end) = after.find('}') else { break };
            out.insert(after[..end].to_owned());
            rest = &after[end + 1..];
        }
        out
    }

    fn message_placeholders(m: &Message) -> BTreeSet<String> {
        match m {
            Message::Text(s) => placeholders(s),
            Message::Plural(forms) => forms.values().flat_map(|s| placeholders(s)).collect(),
        }
    }

    #[test]
    fn catalogs_parse() {
        for (lang, src) in CATALOG_SOURCES {
            let c = parse_catalog(src).unwrap_or_else(|e| panic!("{}: {e}", lang.code()));
            assert!(c.len() > 20, "{} catalog looks empty", lang.code());
        }
    }

    #[test]
    fn every_english_key_is_translated_with_the_same_placeholders() {
        let en = parse_catalog(CATALOG_SOURCES[0].1).unwrap();
        for (lang, src) in &CATALOG_SOURCES[1..] {
            let other = parse_catalog(src).unwrap();
            for (key, msg) in &en {
                let Some(t) = other.get(key) else { panic!("{}: missing key {key}", lang.code()) };
                assert_eq!(message_placeholders(msg), message_placeholders(t), "{}: placeholders differ in {key}", lang.code());
                assert_eq!(matches!(msg, Message::Plural(_)), matches!(t, Message::Plural(_)), "{}: plural-ness differs in {key}", lang.code());
            }
            for key in other.keys() {
                assert!(en.contains_key(key), "{}: extra key {key} not in en.toml", lang.code());
            }
        }
    }

    #[test]
    fn plural_messages_have_the_languages_forms() {
        let needed = [(Lang::En, vec!["one", "other"]), (Lang::Pl, vec!["one", "few", "many"])];
        for (lang, forms) in needed {
            let src = CATALOG_SOURCES.iter().find(|(l, _)| *l == lang).unwrap().1;
            for (key, msg) in parse_catalog(src).unwrap() {
                if let Message::Plural(f) = msg {
                    for form in &forms {
                        assert!(f.contains_key(*form), "{}: {key} lacks the {form} form", lang.code());
                    }
                }
            }
        }
    }

    #[test]
    fn polish_plural_rules() {
        let cat = |n| plural_category(Lang::Pl, n);
        assert_eq!(cat(1), Plural::One);
        for n in [2, 3, 4, 22, 23, 24, 102, 1004] {
            assert_eq!(cat(n), Plural::Few, "{n}");
        }
        for n in [0, 5, 11, 12, 13, 14, 15, 21, 25, 111, 112, 1000] {
            assert_eq!(cat(n), Plural::Many, "{n}");
        }
    }

    #[test]
    fn english_plural_rules() {
        assert_eq!(plural_category(Lang::En, 1), Plural::One);
        assert_eq!(plural_category(Lang::En, 0), Plural::Other);
        assert_eq!(plural_category(Lang::En, 2), Plural::Other);
    }

    #[test]
    fn plurals_and_placeholders_in_use() {
        let a = |n: i64| [("count", n.to_string())];
        assert_eq!(tr_in(Lang::En, "status.pending", &a(1)), "1 new recording");
        assert_eq!(tr_in(Lang::En, "status.pending", &a(3)), "3 new recordings");
        assert_eq!(tr_in(Lang::Pl, "status.pending", &a(1)), "1 nowe nagranie");
        assert_eq!(tr_in(Lang::Pl, "status.pending", &a(3)), "3 nowe nagrania");
        assert_eq!(tr_in(Lang::Pl, "status.pending", &a(5)), "5 nowych nagrań");
        assert_eq!(tr_in(Lang::Pl, "status.pending", &a(22)), "22 nowe nagrania");
    }

    #[test]
    fn fallbacks() {
        assert_eq!(tr_in(Lang::Pl, "no.such.key", &[]), "no.such.key");
        assert_eq!(fill("a {x} b {y}", &[("x", "1".into())]), "a 1 b {y}");
        assert_eq!(fill("open { brace", &[]), "open { brace");
    }

    #[test]
    fn language_tags() {
        assert_eq!(Lang::from_tag("pl-PL"), Some(Lang::Pl));
        assert_eq!(Lang::from_tag("pl_PL.UTF-8"), Some(Lang::Pl));
        assert_eq!(Lang::from_tag("en-GB"), Some(Lang::En));
        assert_eq!(Lang::from_tag("de-DE"), None);
        assert_eq!(Lang::resolve("pl"), Lang::Pl);
    }
}
