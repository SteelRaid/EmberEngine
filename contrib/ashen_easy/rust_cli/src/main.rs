//! ember -- Rust CLI for EmberEngine JSON scene specs.
//!
//!     ember check   scene.json [--json]
//!     ember preview scene.json [--json]
//!     ember film    scene.json [--json]
//!     ember presets [shapes|colors|materials|lighting|cameras|scenes|
//!                    shots|moves|aspects|easings] [--json]
//!     ember schema  [scene|protocol]
//!     ember render  scene.json --dry-run [--json]   (real render: Python SDK)
//!     ember version | help
//!
//! Zero dependencies (own JSON parser), so `cargo build --offline` works
//! anywhere. Validation mirrors `ashen_easy.cli_easy.validate_spec`
//! (same vocabularies, all errors collected in one pass); parity with the
//! Python validator is asserted by tests/test_wave26_sdk.py over a shared
//! corpus. The embedded schemas are generated from Python
//! (`scene_schema.write_schema_files`) and drift-checked by that test.
//! Exit codes: 0 ok, 1 spec error, 2 usage error. `-` reads stdin.

use std::collections::BTreeMap;
use std::io::Read;
use std::process::exit;

const VERSION: &str = "1.0.0";
const SCENE_SCHEMA: &str = include_str!("../scene.schema.json");
const PROTOCOL_SCHEMA: &str = include_str!("../protocol.schema.json");

const SHAPES: &[&str] = &["box", "cube", "cylinder", "cone", "sphere", "ball",
    "torus", "ring", "vase", "column", "prism", "roof", "text"];
const COLORS: &[&str] = &["black", "blue", "brown", "charcoal", "copper",
    "cream", "gold", "gray", "green", "grey", "lapis", "orange", "pink",
    "purple", "red", "sage", "sand", "silver", "sky", "stone", "teal",
    "terracotta", "white", "yellow"];
const MATERIALS: &[&str] = &["matte", "plastic", "glossy", "metal", "gold",
    "copper", "silver", "wood", "stone", "clay", "mirror"];
const LIGHTING: &[&str] = &["noon", "morning", "sunset", "overcast",
    "dramatic", "studio"];
const CAMERAS: &[&str] = &["hero", "front", "side", "back", "low", "top",
    "close", "wide"];
const SCENE_PRESETS: &[&str] = &["studio", "sunset", "colonnade", "product"];
const SHOTS: &[&str] = &["extreme_wide", "wide", "full", "medium_wide",
    "medium", "medium_close", "close_up", "extreme_close", "over_shoulder",
    "top_down", "low_angle", "aerial"];
const MOVES: &[&str] = &["still", "push", "pull", "dolly_in", "dolly_out",
    "orbit", "orbit_left", "orbit_right", "arc", "crane_up", "crane_down",
    "rise", "pan_left", "pan_right", "tilt_up", "tilt_down", "track_left",
    "track_right", "zoom_in", "zoom_out", "reveal", "flyover", "spiral",
    "handheld"];
const ASPECTS: &[&str] = &["16:9", "9:16", "1:1", "4:5", "4:3", "3:2",
    "2.39:1", "2.35:1", "1.85:1", "21:9", "vertical", "shorts", "reels",
    "square", "portrait", "cinema", "scope", "widescreen", "academy"];
const EASINGS: &[&str] = &["linear", "ease_in", "ease_out", "ease_in_out",
    "smooth"];
const TOP_KEYS: &[&str] = &["name", "preset", "lighting", "ground",
    "ground_size", "camera", "target", "distance", "fov", "width", "height",
    "output", "items", "objects", "video", "film", "shots"];
const ITEM_KEYS: &[&str] = &["shape", "at", "color", "material", "size",
    "radius", "height", "width", "depth", "tube", "rotate", "scale",
    "shadow", "sides", "profile", "name", "texture", "text", "font",
    "bevel", "align", "letter_spacing", "word_spacing", "line_spacing",
    "shear", "resolution"];
const CAMERA_KEYS: &[&str] = &["view", "target", "distance", "fov", "eye"];
const MATERIAL_KEYS: &[&str] = &["color", "roughness", "metallic", "grain",
    "reflection"];
const FILM_KEYS: &[&str] = &["shot", "name", "move", "seconds", "fps",
    "aspect", "lens_mm", "subject_height", "subject_width", "easing", "at"];

// ---------------------------------------------------------------------------
// Minimal JSON value + parser + writer (zero dependencies)
// ---------------------------------------------------------------------------
#[derive(Debug, Clone, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    fn as_obj(&self) -> Option<&Vec<(String, Json)>> {
        if let Json::Obj(p) = self { Some(p) } else { None }
    }
    fn as_arr(&self) -> Option<&Vec<Json>> {
        if let Json::Arr(a) = self { Some(a) } else { None }
    }
    fn as_str(&self) -> Option<&str> {
        if let Json::Str(s) = self { Some(s) } else { None }
    }
    fn as_num(&self) -> Option<f64> {
        if let Json::Num(n) = self { Some(*n) } else { None }
    }
    fn describe(&self) -> String {
        match self {
            Json::Null => "null".into(),
            Json::Bool(b) => b.to_string(),
            Json::Num(n) => fmt_num(*n),
            Json::Str(s) => format!("{s:?}"),
            Json::Arr(_) => "[...]".into(),
            Json::Obj(_) => "{...}".into(),
        }
    }
    fn to_string_compact(&self) -> String {
        match self {
            Json::Null => "null".into(),
            Json::Bool(b) => b.to_string(),
            Json::Num(n) => fmt_num(*n),
            Json::Str(s) => json_escape(s),
            Json::Arr(a) => format!("[{}]",
                a.iter().map(|v| v.to_string_compact()).collect::<Vec<_>>().join(",")),
            Json::Obj(p) => format!("{{{}}}",
                p.iter().map(|(k, v)| format!("{}:{}", json_escape(k),
                    v.to_string_compact())).collect::<Vec<_>>().join(",")),
        }
    }
}

fn fmt_num(n: f64) -> String {
    if n == n.trunc() && n.abs() < 1e15 {
        format!("{}", n as i64)
    } else {
        let s = format!("{n:.6}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn parse(text: &'a str) -> Result<Json, String> {
        let mut p = Parser { bytes: text.as_bytes(), pos: 0 };
        p.ws();
        let v = p.value()?;
        p.ws();
        if p.pos != p.bytes.len() {
            return Err(format!("trailing characters at byte {}", p.pos));
        }
        Ok(v)
    }
    fn ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\n' | b'\r') {
            self.pos += 1;
        }
    }
    fn peek(&self) -> Result<u8, String> {
        self.bytes.get(self.pos).copied()
            .ok_or_else(|| "unexpected end of JSON".to_string())
    }
    fn value(&mut self) -> Result<Json, String> {
        match self.peek()? {
            b'{' => {
                self.pos += 1;
                let mut pairs = Vec::new();
                self.ws();
                if self.peek()? == b'}' { self.pos += 1; return Ok(Json::Obj(pairs)); }
                loop {
                    self.ws();
                    let key = match self.value()? {
                        Json::Str(s) => s,
                        _ => return Err(format!("object key must be a string at byte {}", self.pos)),
                    };
                    self.ws();
                    if self.peek()? != b':' {
                        return Err(format!("expected ':' at byte {}", self.pos));
                    }
                    self.pos += 1;
                    self.ws();
                    let val = self.value()?;
                    pairs.push((key, val));
                    self.ws();
                    match self.peek()? {
                        b',' => self.pos += 1,
                        b'}' => { self.pos += 1; break; }
                        c => return Err(format!("expected ',' or '}}' at byte {}, got '{}'",
                            self.pos, c as char)),
                    }
                }
                Ok(Json::Obj(pairs))
            }
            b'[' => {
                self.pos += 1;
                let mut items = Vec::new();
                self.ws();
                if self.peek()? == b']' { self.pos += 1; return Ok(Json::Arr(items)); }
                loop {
                    self.ws();
                    items.push(self.value()?);
                    self.ws();
                    match self.peek()? {
                        b',' => self.pos += 1,
                        b']' => { self.pos += 1; break; }
                        c => return Err(format!("expected ',' or ']' at byte {}, got '{}'",
                            self.pos, c as char)),
                    }
                }
                Ok(Json::Arr(items))
            }
            b'"' => Ok(Json::Str(self.string()?)),
            b't' => self.literal("true", Json::Bool(true)),
            b'f' => self.literal("false", Json::Bool(false)),
            b'n' => self.literal("null", Json::Null),
            _ => self.number(),
        }
    }
    fn literal(&mut self, word: &str, value: Json) -> Result<Json, String> {
        if self.bytes[self.pos..].starts_with(word.as_bytes()) {
            self.pos += word.len();
            Ok(value)
        } else {
            Err(format!("invalid literal at byte {}", self.pos))
        }
    }
    fn string(&mut self) -> Result<String, String> {
        self.pos += 1; // opening quote
        let mut out = String::new();
        loop {
            let c = self.peek()?;
            self.pos += 1;
            match c {
                b'"' => break,
                b'\\' => {
                    let e = self.peek()?;
                    self.pos += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = |p: &mut Parser| -> Result<u32, String> {
                                let s = std::str::from_utf8(
                                    p.bytes.get(p.pos..p.pos + 4)
                                        .ok_or("bad \\u escape")?)
                                    .map_err(|_| "bad \\u escape")?;
                                p.pos += 4;
                                u32::from_str_radix(s, 16)
                                    .map_err(|_| "bad \\u escape".to_string())
                            };
                            let mut code = hex(self)?;
                            if (0xD800..0xDC00).contains(&code) {
                                // surrogate pair
                                if self.bytes.get(self.pos..self.pos + 2)
                                    == Some(b"\\u".as_slice()) {
                                    self.pos += 2;
                                    let low = hex(self)?;
                                    code = 0x10000
                                        + ((code - 0xD800) << 10)
                                        + (low.wrapping_sub(0xDC00) & 0x3FF);
                                }
                            }
                            out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                        }
                        _ => return Err(format!("bad escape at byte {}", self.pos)),
                    }
                }
                _ => {
                    // Re-decode one UTF-8 char starting at pos-1.
                    let start = self.pos - 1;
                    let rest = std::str::from_utf8(&self.bytes[start..])
                        .map_err(|_| "invalid UTF-8 in string".to_string())?;
                    let ch = rest.chars().next().unwrap();
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
        Ok(out)
    }
    fn number(&mut self) -> Result<Json, String> {
        let start = self.pos;
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos],
                b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
            self.pos += 1;
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos]).unwrap_or("");
        text.parse::<f64>().map(Json::Num)
            .map_err(|_| format!("invalid number at byte {start}"))
    }
}

// ---------------------------------------------------------------------------
// Validation (mirrors cli_easy.validate_spec)
// ---------------------------------------------------------------------------
fn suggest(word: &str, options: &[&str]) -> String {
    // Cheap did-you-mean: longest common prefix >= 2, else edit distance <= 2.
    let mut best: Option<(&str, usize)> = None;
    for opt in options {
        let d = edit_distance(word, opt);
        if d <= 2 && best.map_or(true, |(_, bd)| d < bd) {
            best = Some((opt, d));
        }
    }
    match best {
        Some((opt, _)) => format!(" Did you mean '{opt}'?"),
        None => String::new(),
    }
}

fn edit_distance(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![i];
        for j in 1..=b.len() {
            cur.push(std::cmp::min(
                std::cmp::min(prev[j] + 1, cur[j - 1] + 1),
                prev[j - 1] + usize::from(a[i - 1] != b[j - 1])));
        }
        prev = cur;
    }
    prev[b.len()]
}

fn unknown_keys(obj: &Json, valid: &[&str], where_: &str, errors: &mut Vec<String>) {
    if let Some(pairs) = obj.as_obj() {
        let mut bad: Vec<&str> = pairs.iter().map(|(k, _)| k.as_str())
            .filter(|k| !valid.contains(k)).collect();
        bad.sort_unstable();
        for key in bad {
            errors.push(format!("{where_}: unknown key '{key}'.{} Valid keys: {}.",
                suggest(key, valid), valid.join(", ")));
        }
    }
}

fn check_choice(value: &Json, options: &[&str], what: &str, where_: &str,
                errors: &mut Vec<String>) -> Option<String> {
    match value.as_str() {
        None => {
            errors.push(format!("{where_}: {what} must be a string, got {}. Valid: {}.",
                value.describe(), options.join(", ")));
            None
        }
        Some(s) => {
            let key = s.trim().to_lowercase();
            if options.contains(&key.as_str()) {
                Some(key)
            } else {
                errors.push(format!("{where_}: unknown {what} '{s}'.{} Valid: {}.",
                    suggest(&key, options), options.join(", ")));
                None
            }
        }
    }
}

fn is_hex_color(s: &str) -> bool {
    let hex = s.strip_prefix('#').unwrap_or(s);
    hex.len() == 6 && hex.chars().all(|c| c.is_ascii_hexdigit())
}

fn check_color(value: &Json, where_: &str, errors: &mut Vec<String>) {
    match value.as_str() {
        Some(s) if COLORS.contains(&s.trim().to_lowercase().as_str())
            || is_hex_color(s.trim()) => {}
        _ => errors.push(format!(
            "{where_}: unknown color {}. Use a name ({}) or '#rrggbb'.",
            value.describe(), COLORS.join(", "))),
    }
}

fn check_vec3(value: &Json, what: &str, where_: &str, errors: &mut Vec<String>)
    -> Option<[f64; 3]> {
    if let Some(a) = value.as_arr() {
        if a.len() == 3 {
            let nums: Vec<Option<f64>> = a.iter().map(|v| v.as_num()).collect();
            if nums.iter().all(|n| n.map_or(false, |x| x.is_finite())) {
                return Some([nums[0].unwrap(), nums[1].unwrap(), nums[2].unwrap()]);
            }
        }
    }
    errors.push(format!("{where_}: {what} must be three finite numbers, got {}.",
        value.describe()));
    None
}

fn check_positive(value: &Json, what: &str, where_: &str, errors: &mut Vec<String>) {
    match value.as_num() {
        Some(n) if n > 0.0 && n.is_finite() => {}
        _ => errors.push(format!("{where_}: {what} must be a positive number, got {}.",
            value.describe())),
    }
}

fn validate_item(item: &Json, index: usize, errors: &mut Vec<String>,
                 warnings: &mut Vec<String>) {
    let where_ = format!("items[{index}]");
    if item.as_obj().is_none() {
        errors.push(format!("{where_}: each item must be an object, got {}.",
            item.describe()));
        return;
    }
    unknown_keys(item, ITEM_KEYS, &where_, errors);
    let shape = item.get("shape").cloned().unwrap_or(Json::Str("box".into()));
    let shape = check_choice(&shape, SHAPES, "shape", &where_, errors);
    if let Some(at) = item.get("at") {
        if let Some(v) = check_vec3(at, "at", &where_, errors) {
            if v[2] < 0.0 {
                warnings.push(format!(
                    "{where_}: at z={} is below the ground (z=0); the base will be buried.",
                    fmt_num(v[2])));
            }
        }
    }
    if let Some(r) = item.get("rotate") {
        check_vec3(r, "rotate", &where_, errors);
    }
    if let Some(c) = item.get("color") {
        check_color(c, &where_, errors);
    }
    if let Some(m) = item.get("material") {
        match m {
            Json::Str(s) => {
                let key = s.trim().to_lowercase();
                if !MATERIALS.contains(&key.as_str())
                    && !COLORS.contains(&key.as_str()) && !is_hex_color(&key) {
                    errors.push(format!("{where_}: unknown material '{s}'.{} Valid materials: {} (or a colour name / '#rrggbb').",
                        suggest(&key, MATERIALS), MATERIALS.join(", ")));
                }
            }
            Json::Obj(_) => {
                unknown_keys(m, MATERIAL_KEYS, &format!("{where_}.material"), errors);
                if let Some(c) = m.get("color") {
                    check_color(c, &format!("{where_}.material"), errors);
                }
                for key in ["roughness", "metallic", "grain", "reflection"] {
                    if let Some(v) = m.get(key) {
                        match v.as_num() {
                            Some(n) if (0.0..=1.0).contains(&n) => {}
                            _ => errors.push(format!(
                                "{where_}.material: {key} must be a number 0..1, got {}.",
                                v.describe())),
                        }
                    }
                }
            }
            _ => errors.push(format!(
                "{where_}: material must be a preset name or an object, got {}.",
                m.describe())),
        }
    }
    if let Some(size) = item.get("size") {
        match size.as_num() {
            Some(_) => check_positive(size, "size", &where_, errors),
            None => {
                if let Some(v) = check_vec3(size, "size", &where_, errors) {
                    if v.iter().any(|x| *x <= 0.0) {
                        errors.push(format!("{where_}: size values must all be positive."));
                    }
                }
            }
        }
    }
    for key in ["radius", "height", "width", "depth", "tube"] {
        if let Some(v) = item.get(key) {
            check_positive(v, key, &where_, errors);
        }
    }
    if let Some(scale) = item.get("scale") {
        let ok = match scale {
            Json::Num(n) => *n > 0.0,
            Json::Arr(a) => a.len() == 3
                && a.iter().all(|v| v.as_num().map_or(false, |n| n > 0.0)),
            _ => false,
        };
        if !ok {
            errors.push(format!(
                "{where_}: scale must be a positive number or [x, y, z] positive numbers, got {}.",
                scale.describe()));
        }
    }
    if matches!(shape.as_deref(), Some("torus") | Some("ring")) {
        let radius = item.get("radius").and_then(|v| v.as_num()).unwrap_or(0.5);
        let tube = item.get("tube").and_then(|v| v.as_num()).unwrap_or(0.18);
        if tube >= radius {
            errors.push(format!(
                "{where_}: torus tube ({}) must be smaller than radius ({}).",
                fmt_num(tube), fmt_num(radius)));
        }
    }
    if let Some(sides) = item.get("sides") {
        match sides.as_num() {
            Some(n) if n == n.trunc() && n >= 3.0 => {}
            _ => errors.push(format!("{where_}: sides must be an integer >= 3, got {}.",
                sides.describe())),
        }
    }
    if let Some(shadow) = item.get("shadow") {
        if !matches!(shadow, Json::Bool(_)) {
            errors.push(format!("{where_}: shadow must be true or false, got {}.",
                shadow.describe()));
        }
    }
    if let Some(name) = item.get("name") {
        if name.as_str().is_none() {
            errors.push(format!("{where_}: name must be a string, got {}.",
                name.describe()));
        }
    }
    if shape.as_deref() == Some("text") {
        match item.get("text").and_then(|v| v.as_str()) {
            Some(t) if !t.trim().is_empty() => {}
            _ => errors.push(format!(
                "{where_}: text shape needs \"text\": \"ASHEN\".")),
        }
        for key in ["bevel", "letter_spacing", "word_spacing",
                    "line_spacing", "shear", "resolution"] {
            if let Some(v) = item.get(key) {
                if v.as_num().is_none() {
                    errors.push(format!("{where_}: {key} must be a number, got {}.",
                        v.describe()));
                }
            }
        }
        if let Some(align) = item.get("align") {
            if !matches!(align.as_str(), Some("left") | Some("center") | Some("right")) {
                errors.push(format!("{where_}: align must be left|center|right, got {}.",
                    align.describe()));
            }
        }
    }
    if let Some(profile) = item.get("profile") {
        let ok = profile.as_arr().map_or(false, |pts| pts.len() >= 3
            && pts.iter().all(|pt| pt.as_arr().map_or(false, |xy| xy.len() == 2
                && xy.iter().all(|v| v.as_num().is_some()))));
        if !ok {
            errors.push(format!(
                "{where_}: profile must be at least 3 [x, z] points, got {}.",
                profile.describe()));
        }
    }
}

fn validate_film(film: &Json, where_: &str, errors: &mut Vec<String>) {
    if film.as_obj().is_none() {
        errors.push(format!("{where_}: film must be an object, got {}.",
            film.describe()));
        return;
    }
    unknown_keys(film, FILM_KEYS, where_, errors);
    if let Some(shot) = film.get("shot") {
        // Aliases (cu, ms, ...) are accepted by the Python validator too.
        const ALIASES: &[&str] = &["ecu", "cu", "mcu", "ms", "mws", "ws", "ews",
            "establishing", "ots", "fs", "long", "cowboy", "closeup",
            "over_the_shoulder", "birds_eye", "hero_shot"];
        let mut all: Vec<&str> = SHOTS.to_vec();
        all.extend(ALIASES);
        check_choice(shot, &all, "shot size", where_, errors);
    }
    if let Some(m) = film.get("move") {
        check_choice(m, MOVES, "camera move", where_, errors);
    }
    if let Some(e) = film.get("easing") {
        check_choice(e, EASINGS, "easing", where_, errors);
    }
    if let Some(a) = film.get("aspect") {
        let s = a.as_str().unwrap_or("");
        if !ASPECTS.contains(&s.to_lowercase().as_str()) && !s.contains(':') {
            errors.push(format!("{where_}: unknown aspect {}. Valid aspects: {}.",
                a.describe(), ASPECTS.join(", ")));
        }
    }
    for key in ["seconds", "lens_mm", "subject_height", "subject_width"] {
        if let Some(v) = film.get(key) {
            check_positive(v, key, where_, errors);
        }
    }
    if let Some(fps) = film.get("fps") {
        match fps.as_num() {
            Some(n) if (1.0..=120.0).contains(&n) => {}
            _ => errors.push(format!("{where_}: fps must be 1..120, got {}.",
                fps.describe())),
        }
    }
}

/// Returns (errors, warnings) -- empty errors == valid. Mirrors Python.
fn validate_spec(spec: &Json) -> (Vec<String>, Vec<String>) {
    let mut errors = Vec::new();
    let mut warnings = Vec::new();
    let spec_owned;
    let spec = match spec {
        Json::Arr(items) => {
            spec_owned = Json::Obj(vec![("items".into(), Json::Arr(items.clone()))]);
            &spec_owned
        }
        Json::Obj(_) => spec,
        other => {
            return (vec![format!(
                "Scene spec must be an object or a list of items, got {}.",
                other.describe())], warnings);
        }
    };
    unknown_keys(spec, TOP_KEYS, "spec", &mut errors);
    if let Some(name) = spec.get("name") {
        if name.as_str().is_none() {
            errors.push(format!("spec: name must be a string, got {}.",
                name.describe()));
        }
    }
    let items = spec.get("items").or_else(|| spec.get("objects"));
    if spec.get("items").is_some() && spec.get("objects").is_some() {
        errors.push("spec: use either \"items\" or \"objects\", not both.".into());
    }
    let items: Option<&Vec<Json>> = match items {
        Some(v) => match v.as_arr() {
            Some(a) => Some(a),
            None => {
                errors.push(format!("spec: items must be a list of objects, got {}.",
                    v.describe()));
                None
            }
        },
        None => None,
    };

    let mut preset: Option<String> = None;
    if let Some(p) = spec.get("preset") {
        preset = check_choice(p, SCENE_PRESETS, "scene preset", "spec", &mut errors);
        let mixed: Vec<&str> = ["items", "objects", "lighting", "ground",
            "ground_size", "camera", "target", "distance", "fov"]
            .iter().filter(|k| spec.get(k).is_some()).copied().collect();
        if !mixed.is_empty() {
            errors.push(format!(
                "spec: \"preset\" builds a ready-made scene and cannot be combined with {}.",
                mixed.join(", ")));
        }
    } else if let Some(l) = spec.get("lighting") {
        check_choice(l, LIGHTING, "lighting preset", "spec", &mut errors);
    }
    if preset.is_none() {
        if let Some(g) = spec.get("ground") {
            if !matches!(g, Json::Null) {
                check_color(g, "spec (ground)", &mut errors);
            }
        }
        if let Some(gs) = spec.get("ground_size") {
            check_positive(gs, "ground_size", "spec", &mut errors);
        }
        // camera
        let mut eye: Option<[f64; 3]> = None;
        let mut target = [0.0, 0.0, 0.7];
        match spec.get("camera") {
            None => {}
            Some(Json::Str(_)) => {
                check_choice(spec.get("camera").unwrap(), CAMERAS,
                    "camera view", "spec", &mut errors);
            }
            Some(cam @ Json::Obj(_)) => {
                unknown_keys(cam, CAMERA_KEYS, "camera", &mut errors);
                if let Some(v) = cam.get("view") {
                    check_choice(v, CAMERAS, "camera view", "camera", &mut errors);
                }
                if let Some(t) = cam.get("target") {
                    if let Some(v) = check_vec3(t, "target", "camera", &mut errors) {
                        target = v;
                    }
                }
                if let Some(e) = cam.get("eye") {
                    eye = check_vec3(e, "eye", "camera", &mut errors);
                }
                if let Some(d) = cam.get("distance") {
                    check_positive(d, "distance", "camera", &mut errors);
                }
                if let Some(f) = cam.get("fov") {
                    check_fov(f, &mut errors);
                }
            }
            Some(other) => errors.push(format!(
                "spec: camera must be a view name or an object, got {}. Valid views: {}.",
                other.describe(), CAMERAS.join(", "))),
        }
        if let Some(t) = spec.get("target") {
            if let Some(v) = check_vec3(t, "target", "spec", &mut errors) {
                target = v;
            }
        }
        if let Some(d) = spec.get("distance") {
            check_positive(d, "distance", "spec", &mut errors);
        }
        if let Some(f) = spec.get("fov") {
            check_fov(f, &mut errors);
        }
        if let Some(e) = eye {
            if e == target {
                errors.push("camera: eye and target are the same point.".into());
            }
        }
    }
    if let Some(film) = spec.get("film") {
        validate_film(film, "film", &mut errors);
    }
    if let Some(shots) = spec.get("shots") {
        match shots.as_arr() {
            Some(list) if !list.is_empty() => {
                for (i, shot) in list.iter().enumerate() {
                    validate_film(shot, &format!("shots[{i}]"), &mut errors);
                }
            }
            _ => errors.push("spec: shots must be a non-empty list.".into()),
        }
    }
    for key in ["width", "height"] {
        if let Some(v) = spec.get(key) {
            match v.as_num() {
                Some(n) if n == n.trunc() && (16.0..=8192.0).contains(&n) => {}
                _ => errors.push(format!(
                    "spec: {key} must be an integer 16..8192, got {}.",
                    v.describe())),
            }
        }
    }
    if let Some(out) = spec.get("output") {
        match out.as_str() {
            Some(s) if s.to_lowercase().ends_with(".png") => {}
            _ => errors.push(format!("spec: output must be a .png path, got {}.",
                out.describe())),
        }
    }

    match items {
        Some(list) if !list.is_empty() => {
            let mut names: Vec<&str> = Vec::new();
            for (i, item) in list.iter().enumerate() {
                validate_item(item, i, &mut errors, &mut warnings);
                if let Some(n) = item.get("name").and_then(|v| v.as_str()) {
                    names.push(n);
                }
            }
            let mut dupes: Vec<&str> = names.iter()
                .filter(|n| names.iter().filter(|m| m == n).count() > 1)
                .copied().collect();
            dupes.sort_unstable();
            dupes.dedup();
            if !dupes.is_empty() {
                warnings.push(format!("spec: duplicate item name(s): {}.",
                    dupes.join(", ")));
            }
            if list.len() > 500 {
                warnings.push(format!(
                    "spec: {} items is a lot; rendering may be slow.", list.len()));
            }
        }
        _ => {
            if preset.is_none() && errors.is_empty() {
                warnings.push("spec: no items and no preset -- this renders an empty ground only.".into());
            }
        }
    }
    (errors, warnings)
}

fn check_fov(value: &Json, errors: &mut Vec<String>) {
    match value.as_num() {
        Some(n) if n > 1.0 && n < 175.0 => {}
        _ => errors.push(format!(
            "spec: fov must be between 1 and 175 degrees, got {}.",
            value.describe())),
    }
}

// ---------------------------------------------------------------------------
// Preview (counts + approx bounds; mirrors cli_easy.preview_spec geometry)
// ---------------------------------------------------------------------------
fn item_geometry(item: &Json) -> (f64, f64, f64) {
    let shape = item.get("shape").and_then(|v| v.as_str())
        .unwrap_or("box").to_lowercase();
    let size: [f64; 3] = match item.get("size") {
        Some(Json::Num(n)) => [*n, *n, *n],
        Some(Json::Arr(a)) if a.len() == 3 =>
            [a[0].as_num().unwrap_or(1.0), a[1].as_num().unwrap_or(1.0),
             a[2].as_num().unwrap_or(1.0)],
        _ => [item.get("width").and_then(|v| v.as_num()).unwrap_or(1.0),
              item.get("depth").and_then(|v| v.as_num()).unwrap_or(1.0),
              item.get("height").and_then(|v| v.as_num()).unwrap_or(1.0)],
    };
    let radius = item.get("radius").and_then(|v| v.as_num()).unwrap_or(
        if shape == "sphere" || shape == "ball" { size[0] / 2.0 } else { 0.5 });
    let height = item.get("height").and_then(|v| v.as_num()).unwrap_or(size[2]);
    let mut half = match shape.as_str() {
        "box" | "cube" | "prism" | "roof" => (size[0] / 2.0, size[1] / 2.0, size[2]),
        "sphere" | "ball" => (radius, radius, 2.0 * radius),
        "torus" | "ring" => {
            let tube = item.get("tube").and_then(|v| v.as_num()).unwrap_or(0.18);
            (radius + tube, radius + tube, 2.0 * tube)
        }
        "text" => {
            let size_em = match item.get("size") {
                Some(Json::Num(n)) => *n,
                _ => item.get("height").and_then(|v| v.as_num()).unwrap_or(1.0),
            };
            let text = item.get("text").and_then(|v| v.as_str()).unwrap_or("");
            let lines: Vec<&str> = text.split('\n').collect();
            let longest = lines.iter().map(|l| l.chars().count()).max().unwrap_or(0);
            (0.36 * size_em * longest as f64,
             item.get("depth").and_then(|v| v.as_num()).unwrap_or(0.2) / 2.0
                 + item.get("bevel").and_then(|v| v.as_num()).unwrap_or(0.0),
             size_em * lines.len() as f64)
        }
        _ => (radius, radius, height),
    };
    match item.get("scale") {
        Some(Json::Num(s)) if *s > 0.0 => {
            half = (half.0 * s, half.1 * s, half.2 * s);
        }
        Some(Json::Arr(a)) if a.len() == 3 => {
            let s: Vec<f64> = a.iter().map(|v| v.as_num().unwrap_or(1.0)).collect();
            if s.iter().all(|x| *x > 0.0) {
                half = (half.0 * s[0], half.1 * s[1], half.2 * s[2]);
            }
        }
        _ => {}
    }
    half
}

fn preview(spec: &Json) -> Json {
    let empty: Vec<Json> = Vec::new();
    let items = spec.get("items").or_else(|| spec.get("objects"))
        .and_then(|v| v.as_arr()).unwrap_or(&empty);
    let preset = spec.get("preset").and_then(|v| v.as_str())
        .map(|s| s.to_lowercase());
    let mut by_shape: BTreeMap<String, usize> = BTreeMap::new();
    for item in items {
        let shape = item.get("shape").and_then(|v| v.as_str())
            .unwrap_or("box").to_lowercase();
        *by_shape.entry(shape).or_insert(0) += 1;
    }
    let (object_count, bounds) = if let Some(p) = &preset {
        let count = match p.as_str() {
            "studio" | "product" => 3,
            "sunset" => 4,
            "colonnade" => 17,
            _ => 0,
        };
        (count, Json::Null)
    } else {
        let ground = if matches!(spec.get("ground"), Some(Json::Null)) { 0 } else { 1 };
        let count = ground + items.iter().map(|item| {
            if item.get("shape").and_then(|v| v.as_str())
                .map(|s| s.to_lowercase()).as_deref() == Some("column") { 3 } else { 1 }
        }).sum::<usize>();
        let mut lo: Option<[f64; 3]> = None;
        let mut hi: Option<[f64; 3]> = None;
        for item in items {
            let at = item.get("at").and_then(|v| v.as_arr())
                .map(|a| [a[0].as_num().unwrap_or(0.0),
                          a[1].as_num().unwrap_or(0.0),
                          a[2].as_num().unwrap_or(0.0)])
                .unwrap_or([0.0, 0.0, 0.0]);
            let (hx, hy, h) = item_geometry(item);
            let (l, u) = ([at[0] - hx, at[1] - hy, at[2]],
                          [at[0] + hx, at[1] + hy, at[2] + h]);
            lo = Some(match lo { None => l,
                Some(o) => [o[0].min(l[0]), o[1].min(l[1]), o[2].min(l[2])] });
            hi = Some(match hi { None => u,
                Some(o) => [o[0].max(u[0]), o[1].max(u[1]), o[2].max(u[2])] });
        }
        let bounds = match (lo, hi) {
            (Some(l), Some(u)) => Json::Obj(vec![
                ("min".into(), Json::Arr(l.iter()
                    .map(|v| Json::Num((v * 10000.0).round() / 10000.0)).collect())),
                ("max".into(), Json::Arr(u.iter()
                    .map(|v| Json::Num((v * 10000.0).round() / 10000.0)).collect())),
                ("note".into(), Json::Str("approx, ignoring rotate".into())),
            ]),
            _ => Json::Null,
        };
        (count, bounds)
    };
    Json::Obj(vec![
        ("ok".into(), Json::Bool(true)),
        ("name".into(), spec.get("name").cloned().unwrap_or(Json::Null)),
        ("preset".into(), preset.map(Json::Str).unwrap_or(Json::Null)),
        ("items".into(), Json::Num(items.len() as f64)),
        ("by_shape".into(), Json::Obj(by_shape.into_iter()
            .map(|(k, v)| (k, Json::Num(v as f64))).collect())),
        ("scene_objects".into(), Json::Num(object_count as f64)),
        ("bounds".into(), bounds),
        ("render".into(), Json::Obj(vec![
            ("output".into(), Json::Str(spec.get("output")
                .and_then(|v| v.as_str()).unwrap_or("ashen.png").into())),
            ("width".into(), Json::Num(spec.get("width")
                .and_then(|v| v.as_num()).unwrap_or(1280.0))),
            ("height".into(), Json::Num(spec.get("height")
                .and_then(|v| v.as_num()).unwrap_or(720.0))),
        ])),
    ])
}

fn presets(kind: &str) -> Option<Vec<(&'static str, Vec<&'static str>)>> {
    let all: Vec<(&str, Vec<&str>)> = vec![
        ("shots", SHOTS.to_vec()), ("moves", MOVES.to_vec()),
        ("aspects", ASPECTS.to_vec()), ("easings", EASINGS.to_vec()),
        ("scenes", SCENE_PRESETS.to_vec()), ("lighting", LIGHTING.to_vec()),
        ("cameras", CAMERAS.to_vec()), ("materials", MATERIALS.to_vec()),
        ("colors", COLORS.to_vec()), ("shapes", SHAPES.to_vec()),
    ];
    if kind == "all" {
        Some(all)
    } else {
        all.into_iter().find(|(k, _)| *k == kind).map(|e| vec![e])
    }
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------
fn usage() -> String {
    format!("ember {VERSION} -- EmberEngine scene-spec CLI (Rust, zero deps)\n\
        usage:\n  ember check   scene.json [--json]\n  \
        ember preview scene.json [--json]\n  \
        ember film    scene.json [--json]\n  \
        ember render  scene.json --dry-run [--json]\n  \
        ember presets [kind] [--json]\n  \
        ember schema  [scene|protocol]\n  \
        ember version | help\n\
        spec path '-' reads stdin. Exit: 0 ok, 1 spec error, 2 usage.")
}

fn fail(errors: &[String], warnings: &[String], as_json: bool) -> i32 {
    if as_json {
        let payload = Json::Obj(vec![
            ("ok".into(), Json::Bool(false)),
            ("errors".into(), Json::Arr(
                errors.iter().map(|e| Json::Str(e.clone())).collect())),
            ("warnings".into(), Json::Arr(
                warnings.iter().map(|w| Json::Str(w.clone())).collect())),
        ]);
        println!("{}", payload.to_string_compact());
    } else {
        for w in warnings { eprintln!("warning: {w}"); }
        for e in errors { eprintln!("error: {e}"); }
    }
    1
}

fn load_spec(path: &str) -> Result<Json, String> {
    let text = if path == "-" {
        let mut buf = String::new();
        std::io::stdin().read_to_string(&mut buf)
            .map_err(|e| format!("cannot read stdin: {e}"))?;
        buf
    } else {
        std::fs::read_to_string(path)
            .map_err(|e| format!("Cannot read scene spec '{path}': {e}. Fix: check the path, e.g. `ember check scene.json`."))?
    };
    let spec = Parser::parse(&text)
        .map_err(|e| format!("'{path}' is not valid JSON: {e}. Fix that spot and re-run `ember check`."))?;
    match spec {
        Json::Arr(items) => Ok(Json::Obj(vec![("items".into(), Json::Arr(items))])),
        Json::Obj(_) => Ok(spec),
        other => Err(format!(
            "Scene spec must be a JSON object (or a list of items), got {}.",
            other.describe())),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let as_json = args.iter().any(|a| a == "--json");
    let dry_run = args.iter().any(|a| a == "--dry-run");
    let positional: Vec<&str> = args.iter().map(|s| s.as_str())
        .filter(|a| !a.starts_with("--")).collect();
    let command = positional.first().copied().unwrap_or("");
    let code = run(command, &positional, as_json, dry_run);
    exit(code);
}

fn run(command: &str, positional: &[&str], as_json: bool, dry_run: bool) -> i32 {
    match command {
        "" | "help" | "--help" | "-h" => {
            println!("{}", usage());
            if command.is_empty() { 2 } else { 0 }
        }
        "version" | "--version" => {
            println!("ember {VERSION}");
            0
        }
        "schema" => {
            match positional.get(1).copied().unwrap_or("scene") {
                "scene" => { print!("{SCENE_SCHEMA}"); 0 }
                "protocol" => { print!("{PROTOCOL_SCHEMA}"); 0 }
                other => {
                    eprintln!("error: unknown schema '{other}'. Valid: scene, protocol.");
                    2
                }
            }
        }
        "presets" => {
            let kind = positional.get(1).copied().unwrap_or("all");
            match presets(kind) {
                None => {
                    eprintln!("error: unknown presets kind '{kind}'.");
                    2
                }
                Some(entries) => {
                    if as_json {
                        let obj = Json::Obj(vec![
                            ("ok".into(), Json::Bool(true)),
                            ("presets".into(), Json::Obj(entries.iter()
                                .map(|(k, v)| (k.to_string(), Json::Arr(
                                    v.iter().map(|s| Json::Str(s.to_string()))
                                        .collect())))
                                .collect())),
                        ]);
                        println!("{}", obj.to_string_compact());
                    } else {
                        for (k, v) in &entries {
                            println!("{k}: {}", v.join(", "));
                        }
                    }
                    0
                }
            }
        }
        "check" | "preview" | "film" | "render" => {
            let Some(path) = positional.get(1) else {
                eprintln!("error: {command} needs a scene spec path.\n{}", usage());
                return 2;
            };
            let spec = match load_spec(path) {
                Ok(s) => s,
                Err(e) => return fail(&[e], &[], as_json),
            };
            let (errors, warnings) = validate_spec(&spec);
            if !errors.is_empty() {
                return fail(&errors, &warnings, as_json);
            }
            match command {
                "check" => {
                    let items = spec.get("items").or_else(|| spec.get("objects"))
                        .and_then(|v| v.as_arr()).map(|a| a.len()).unwrap_or(0);
                    if as_json {
                        let payload = Json::Obj(vec![
                            ("ok".into(), Json::Bool(true)),
                            ("spec".into(), Json::Str(path.to_string())),
                            ("items".into(), Json::Num(items as f64)),
                            ("preset".into(), spec.get("preset").cloned()
                                .unwrap_or(Json::Null)),
                            ("warnings".into(), Json::Arr(warnings.iter()
                                .map(|w| Json::Str(w.clone())).collect())),
                        ]);
                        println!("{}", payload.to_string_compact());
                    } else {
                        println!("ok: {path} is valid ({items} item(s))");
                        for w in &warnings { println!("warning: {w}"); }
                    }
                    0
                }
                "film" => {
                    let film = spec.get("film").cloned().unwrap_or(Json::Obj(vec![]));
                    let seconds = film.get("seconds").and_then(|v| v.as_num())
                        .unwrap_or(4.0);
                    let fps = film.get("fps").and_then(|v| v.as_num()).unwrap_or(24.0);
                    let plan = Json::Obj(vec![
                        ("shot".into(), Json::Str(film.get("shot")
                            .and_then(|v| v.as_str()).unwrap_or("medium").into())),
                        ("move".into(), Json::Str(film.get("move")
                            .and_then(|v| v.as_str()).unwrap_or("still").into())),
                        ("seconds".into(), Json::Num(seconds)),
                        ("fps".into(), Json::Num(fps)),
                        ("frames".into(), Json::Num((seconds * fps).round())),
                    ]);
                    if as_json {
                        println!("{}", Json::Obj(vec![
                            ("ok".into(), Json::Bool(true)),
                            ("film".into(), plan)]).to_string_compact());
                    } else {
                        println!("film: {}", plan.to_string_compact());
                    }
                    0
                }
                "render" if !dry_run => fail(&[
                    "render: the Rust CLI validates/plans only; render via \
                     the Python SDK (ashen_easy.sdk.Scene.render) or \
                     `cli_easy.py render`. Re-run with --dry-run for the plan."
                        .into()], &warnings, as_json),
                _ => {
                    // preview, or render --dry-run
                    let mut plan = preview(&spec);
                    if command == "render" {
                        if let Json::Obj(pairs) = &mut plan {
                            pairs.push(("dry_run".into(), Json::Bool(true)));
                        }
                    }
                    if as_json {
                        println!("{}", plan.to_string_compact());
                    } else {
                        if command == "render" {
                            println!("dry-run: valid, nothing rendered or written.");
                        }
                        println!("items: {}", plan.get("items")
                            .map(|v| v.describe()).unwrap_or_default());
                        println!("scene objects: {}", plan.get("scene_objects")
                            .map(|v| v.describe()).unwrap_or_default());
                        if let Some(b) = plan.get("bounds") {
                            if !matches!(b, Json::Null) {
                                println!("bounds (approx): {}", b.to_string_compact());
                            }
                        }
                        for w in &warnings { println!("warning: {w}"); }
                    }
                    0
                }
            }
        }
        other => {
            eprintln!("error: unknown command '{other}'.\n{}", usage());
            2
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(text: &str) -> Json {
        Parser::parse(text).unwrap()
    }

    #[test]
    fn json_roundtrip() {
        let v = spec(r#"{"a":[1,2.5,"x\né","😀",true,null],"b":{"c":-3e2}}"#);
        let text = v.to_string_compact();
        assert_eq!(Parser::parse(&text).unwrap(), v);
        assert!(Parser::parse("{bad").is_err());
        assert!(Parser::parse("[1,]").is_err());
    }

    #[test]
    fn valid_scene_passes() {
        let (errors, _) = validate_spec(&spec(
            r#"{"lighting":"sunset","items":[{"shape":"sphere","radius":0.6,
                "at":[0,0,1],"color":"gold"}]}"#));
        assert!(errors.is_empty(), "{errors:?}");
    }

    #[test]
    fn all_errors_collected() {
        let (errors, _) = validate_spec(&spec(
            r#"{"bogus":1,"items":[{"shape":"pyramid","radius":-1},
                {"shape":"text"},{"shape":"torus","radius":0.5,"tube":0.9}]}"#));
        assert!(errors.len() >= 5, "{errors:?}");
    }

    #[test]
    fn preset_mixing_and_camera_rules() {
        let (errors, _) = validate_spec(&spec(
            r#"{"preset":"studio","items":[{"shape":"box"}]}"#));
        assert_eq!(errors.len(), 1);
        let (errors, _) = validate_spec(&spec(
            r#"{"camera":{"eye":[0,0,0.7],"target":[0,0,0.7]},
                "items":[{"shape":"box"}]}"#));
        assert!(errors.iter().any(|e| e.contains("same point")), "{errors:?}");
    }

    #[test]
    fn preview_counts_and_bounds() {
        let plan = preview(&spec(
            r#"{"items":[{"shape":"sphere","radius":0.6,"at":[0,0,1]},
                {"shape":"column","at":[2,0,0]}]}"#));
        assert_eq!(plan.get("items").unwrap().as_num(), Some(2.0));
        assert_eq!(plan.get("scene_objects").unwrap().as_num(), Some(5.0));
        let bounds = plan.get("bounds").unwrap();
        assert_eq!(bounds.get("max").unwrap().as_arr().unwrap()[2].as_num(),
            Some(2.2));
    }

    #[test]
    fn embedded_schema_is_valid_json() {
        let schema = Parser::parse(SCENE_SCHEMA).unwrap();
        assert!(schema.get("$defs").is_some());
        let protocol = Parser::parse(PROTOCOL_SCHEMA).unwrap();
        assert!(protocol.get("properties").is_some());
    }
}
