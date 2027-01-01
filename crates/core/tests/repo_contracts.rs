//! Workspace-wide repository contracts across UI types/routes, native build targets, crate isolation, licences, and installer layout.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;
use skryb_coach::{COACH_MODELS, CoachBrief, CoachEvent, CoachState, CoachStatus};
use skryb_core::bindings::{Action, Mode};
use skryb_core::models::{Engine, MODELS, Model, NATIVE_ARCHS, OFFERED_LANGUAGE_CODES};
use skryb_core::settings::{
    APPEARANCES, COLOURWAYS, DUCK_MODES, LANGUAGES, OFFERED_LANGUAGES, OutputMode, PasteMethod, THEMES,
    TranscriptionMode,
};
use skryb_place::PROGRAMS;
use skryb_update::installed_versions::{LEFT_BY_SETUPS_UP_TO_035, PYTHON_UP_TO_035};

const REQUIRED_NATIVE_DLLS: [&str; 21] = [
    "qasr.dll",
    "qasr_cuda.dll",
    "npk.dll",
    "npk_cuda.dll",
    "nd.dll",
    "nd_cuda.dll",
    "tdt_cpu.dll",
    "ct_cpu_sse41.dll",
    "ct_cpu_avx2.dll",
    "ct_cpu_avxvnni.dll",
    "ct_cpu_avx512.dll",
    "npk_cpu_sse41.dll",
    "npk_cpu_avx2.dll",
    "npk_cpu_avxvnni.dll",
    "npk_cpu_avx512.dll",
    "qasr_cpu_avx2.dll",
    "qasr_cpu_avxvnni.dll",
    "qasr_cpu_avx512.dll",
    "nd_cpu_avx2.dll",
    "nd_cpu_avxvnni.dll",
    "nd_cpu_avx512.dll",
];

const EXPECTED_SSE_EVENTS: [&str; 14] = [
    "app",
    "engine",
    "download",
    "meter",
    "capture",
    "hardware",
    "history",
    "settings",
    "microphones",
    "meeting",
    "coach",
    "heartbeat",
    "show",
    "quit",
];

const ALLOWED_SPDX_LICENSES: [&str; 17] = [
    "MIT",
    "MIT-0",
    "MIT-CMU",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "BSD-2-Clause-Patent",
    "ISC",
    "Zlib",
    "0BSD",
    "Unlicense",
    "BSL-1.0",
    "Unicode-3.0",
    "Unicode-DFS-2016",
    "CDLA-Permissive-2.0",
    "CC0-1.0",
    "FTL",
];

const ALLOWED_SPDX_EXCEPTIONS: [&str; 2] = ["LLVM-exception", "Unicode-3.0"];

// Upstream Tauri transitive MPL-2.0 crates allowed only inside ui/src-tauri, never in the root workspace.
const ALLOWED_TAURI_MPL_CRATES: [&str; 5] = ["cssparser", "cssparser-macros", "dtoa-short", "option-ext", "selectors"];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/core lives two levels below the repository root")
        .to_path_buf()
}

fn read_text(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()))
}

fn collect_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).unwrap_or_else(|err| panic!("failed to read dir {}: {err}", dir.display()));
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_files_recursive(&path, out);
        } else if path.is_file() {
            out.push(path);
        }
    }
}

fn extract_delimited_strings(text: &str, quote: u8) -> Vec<String> {
    let mut results = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == quote {
            i += 1;
            let start = i;
            while i < bytes.len() && bytes[i] != quote {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if i < bytes.len() {
                results.push(text[start..i].to_owned());
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    results
}

fn extract_quoted_strings(text: &str) -> Vec<String> {
    extract_delimited_strings(text, b'"')
}

fn extract_all_js_string_literals(text: &str) -> Vec<String> {
    let mut results = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        if matches!(bytes[i], b'"' | b'\'' | b'`') {
            let quote = bytes[i];
            i += 1;
            let start = i;
            while i < bytes.len() && bytes[i] != quote {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if i < bytes.len() {
                results.push(text[start..i].to_owned());
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    results
}

fn extract_ts_union(types_src: &str, type_name: &str) -> Vec<String> {
    let marker = format!("export type {type_name} =");
    let after = types_src.split(&marker).nth(1).unwrap_or_else(|| panic!("missing TS type {type_name}"));
    let body = after.split(';').next().unwrap_or("");
    extract_quoted_strings(body)
}

fn extract_ts_event_types(types_src: &str, type_name: &str) -> BTreeSet<String> {
    let marker = format!("export type {type_name} =");
    let after = types_src.split(&marker).nth(1).unwrap_or_else(|| panic!("missing TS type {type_name}"));
    let mut body = String::new();
    for line in after.lines() {
        body.push_str(line);
        body.push('\n');
        if line.trim_end().ends_with(';') {
            break;
        }
    }
    let mut kinds = BTreeSet::new();
    for piece in body.split("type: \"").skip(1) {
        if let Some(kind) = piece.split('"').next() {
            kinds.insert(kind.to_owned());
        }
    }
    kinds
}

fn normalize_ui_api_path(raw: &str) -> String {
    let without_query = raw.split('?').next().unwrap_or(raw);
    let mut out = String::new();
    let bytes = without_query.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'{' {
            i += 2;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'{' {
                    depth += 1;
                } else if bytes[i] == b'}' {
                    depth -= 1;
                }
                i += 1;
            }
            out.push_str("{param}");
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}

fn split_api_segments(normalized: &str) -> Vec<String> {
    normalized
        .trim_start_matches('/')
        .strip_prefix("api/")
        .unwrap_or_else(|| panic!("expected /api/... path, got {normalized:?}"))
        .split('/')
        .map(str::to_owned)
        .collect()
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$'
}

fn find_matching_delim(text: &str, open_pos: usize, open: u8, close: u8) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut i = open_pos;
    let mut depth = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        if matches!(bytes[i], b'"' | b'\'' | b'`') {
            let quote = bytes[i];
            i += 1;
            while i < bytes.len() && bytes[i] != quote {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            i = (i + 1).min(bytes.len());
            continue;
        }
        if bytes[i] == open {
            depth += 1;
        } else if bytes[i] == close {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

fn split_top_level_args(args_str: &str) -> Vec<String> {
    let mut args = Vec::new();
    let bytes = args_str.as_bytes();
    let mut start = 0usize;
    let mut paren = 0usize;
    let mut brace = 0usize;
    let mut bracket = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if matches!(bytes[i], b'"' | b'\'' | b'`') {
            let quote = bytes[i];
            i += 1;
            while i < bytes.len() && bytes[i] != quote {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            i = (i + 1).min(bytes.len());
            continue;
        }
        match bytes[i] {
            b'(' => paren += 1,
            b')' => paren = paren.saturating_sub(1),
            b'{' => brace += 1,
            b'}' => brace = brace.saturating_sub(1),
            b'[' => bracket += 1,
            b']' => bracket = bracket.saturating_sub(1),
            b',' if paren == 0 && brace == 0 && bracket == 0 => {
                args.push(args_str[start..i].trim().to_owned());
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    let tail = args_str[start..].trim();
    if !tail.is_empty() {
        args.push(tail.to_owned());
    }
    args
}

/// Extract `const <name> = <api-literal>` and `const <name> = (...) => <api-literal>` definitions with byte offsets.
fn collect_local_path_bindings(text: &str) -> Vec<(usize, String, String)> {
    let mut bindings = Vec::new();
    let mut offset = 0;
    while let Some(pos) = text[offset..].find("const ") {
        let abs = offset + pos;
        offset = abs + 6;
        if abs > 0 && is_ident_char(text.as_bytes()[abs - 1]) {
            continue;
        }
        let rest = &text[offset..];
        let name: String = rest.bytes().take_while(|&b| is_ident_char(b)).map(|b| b as char).collect();
        if name.is_empty() {
            continue;
        }
        let after_name = rest[name.len()..].trim_start();
        let Some(after_eq) = after_name.strip_prefix('=') else { continue };
        let mut rhs = after_eq.trim_start();
        // Skip arrow-function parameter list `(foo: Bar) => ` when present.
        if rhs.starts_with('(')
            && let Some(close) = find_matching_delim(rhs, 0, b'(', b')')
        {
            let after_params = rhs[close + 1..].trim_start();
            if let Some(after_arrow) = after_params.strip_prefix("=>") {
                rhs = after_arrow.trim_start();
            }
        }
        if let Some(&quote) = rhs.as_bytes().first()
            && matches!(quote, b'"' | b'\'' | b'`')
        {
            let inner_start = 1;
            let mut i = inner_start;
            let bytes = rhs.as_bytes();
            while i < bytes.len() && bytes[i] != quote {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if i < bytes.len() {
                let lit = &rhs[inner_start..i];
                if lit.starts_with("/api/") {
                    bindings.push((abs, name, normalize_ui_api_path(lit)));
                }
            }
        }
    }
    bindings
}

fn lookup_binding(bindings: &[(usize, String, String)], pos: usize, name: &str) -> Option<String> {
    bindings
        .iter()
        .rev()
        .find(|(def_pos, def_name, _)| *def_pos <= pos && def_name == name)
        .map(|(_, _, val)| val.clone())
}

/// Extract string/template values from a JS expression (handles literals, templates, ternaries, and bindings).
fn resolve_js_string_expr(expr: &str, pos: usize, bindings: &[(usize, String, String)], out: &mut Vec<String>) {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return;
    }
    // Strip outer parentheses.
    if trimmed.starts_with('(') && find_matching_delim(trimmed, 0, b'(', b')') == Some(trimmed.len() - 1) {
        resolve_js_string_expr(&trimmed[1..trimmed.len() - 1], pos, bindings, out);
        return;
    }
    // Handle top-level ternary `cond ? a : b`.
    if let Some((q_idx, c_idx)) = find_top_level_ternary(trimmed) {
        resolve_js_string_expr(&trimmed[q_idx + 1..c_idx], pos, bindings, out);
        resolve_js_string_expr(&trimmed[c_idx + 1..], pos, bindings, out);
        return;
    }
    let bytes = trimmed.as_bytes();
    // Direct `'...'`, `"..."`, or `` `...` `` literal.
    if matches!(bytes[0], b'"' | b'\'' | b'`')
        && let Some(end) = find_string_end(trimmed, 0)
        && end == trimmed.len() - 1
    {
        let inner = &trimmed[1..end];
        if inner.starts_with("/api/") {
            out.push(normalize_ui_api_path(inner));
            return;
        }
        // Template starting with `${<base>}...` or `${<base>(...)}...`.
        if bytes[0] == b'`'
            && let Some(after_dollar) = inner.strip_prefix("${")
            && let Some(close_brace) = after_dollar.find('}')
        {
            let head_expr = after_dollar[..close_brace].trim();
            let suffix = &after_dollar[close_brace + 1..];
            let base_ident: String = head_expr.bytes().take_while(|&b| is_ident_char(b)).map(|b| b as char).collect();
            if let Some(base_val) = lookup_binding(bindings, pos, &base_ident) {
                let combined = format!("{base_val}{}", normalize_ui_api_path(suffix));
                out.push(combined);
                return;
            }
            // Template `${base}/api/events?...`.
            if suffix.starts_with("/api/") {
                out.push(normalize_ui_api_path(suffix));
                return;
            }
        }
        // Relative suffix literal like `"/undo"` or `` `/lines/${id}/revert` `` (for wrapper helpers).
        if inner.starts_with('/') {
            out.push(normalize_ui_api_path(inner));
        } else if !inner.is_empty() && inner.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_') {
            out.push(inner.to_owned());
        }
        return;
    }
    // Identifier or function call `<ident>` / `<ident>(...)` bound to a `/api/...` path.
    let ident: String = trimmed.bytes().take_while(|&b| is_ident_char(b)).map(|b| b as char).collect();
    if !ident.is_empty()
        && (ident.len() == trimmed.len() || trimmed[ident.len()..].trim_start().starts_with('('))
        && let Some(val) = lookup_binding(bindings, pos, &ident)
    {
        out.push(val);
    }
}

fn find_string_end(text: &str, quote_pos: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let quote = bytes[quote_pos];
    let mut i = quote_pos + 1;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            i += 2;
        } else if bytes[i] == quote {
            return Some(i);
        } else {
            i += 1;
        }
    }
    None
}

fn find_top_level_ternary(expr: &str) -> Option<(usize, usize)> {
    let bytes = expr.as_bytes();
    let mut i = 0usize;
    let mut paren = 0usize;
    let mut brace = 0usize;
    let mut bracket = 0usize;
    let mut q_pos = None;
    let mut nested_q = 0usize;
    while i < bytes.len() {
        if matches!(bytes[i], b'"' | b'\'' | b'`') {
            i = find_string_end(expr, i).map_or(bytes.len(), |e| e + 1);
            continue;
        }
        match bytes[i] {
            b'(' => paren += 1,
            b')' => paren = paren.saturating_sub(1),
            b'{' => brace += 1,
            b'}' => brace = brace.saturating_sub(1),
            b'[' => bracket += 1,
            b']' => bracket = bracket.saturating_sub(1),
            b'?' if paren == 0 && brace == 0 && bracket == 0 => {
                // Skip optional chaining `?.` and nullish `??`.
                let next = bytes.get(i + 1).copied().unwrap_or(0);
                if next == b'.' || next == b'?' {
                    i += 2;
                    continue;
                }
                if q_pos.is_none() {
                    q_pos = Some(i);
                } else {
                    nested_q += 1;
                }
            }
            b':' if paren == 0 && brace == 0 && bracket == 0 && q_pos.is_some() => {
                if nested_q == 0 {
                    return Some((q_pos.unwrap(), i));
                }
                nested_q -= 1;
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn find_call_open_paren(text: &str, after_callee: usize) -> Option<usize> {
    let rest = &text[after_callee..];
    if rest.starts_with('(') {
        return Some(after_callee);
    }
    if rest.starts_with('<') {
        let mut depth = 0usize;
        for (idx, ch) in rest.char_indices() {
            match ch {
                '<' => depth += 1,
                '>' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        let tail = &rest[idx + 1..];
                        if tail.starts_with('(') {
                            return Some(after_callee + idx + 1);
                        }
                        return None;
                    }
                }
                '\n' => return None,
                _ => {}
            }
        }
    }
    None
}

/// Find every call `<fn_name>[<T>](args...)` in `text` and return `(call_pos, arg_list)`.
fn collect_function_calls(text: &str, fn_name: &str) -> Vec<(usize, Vec<String>)> {
    let mut calls = Vec::new();
    let mut offset = 0usize;
    while let Some(rel) = text[offset..].find(fn_name) {
        let abs = offset + rel;
        let after = abs + fn_name.len();
        offset = after;
        let before_ok = abs == 0 || (!is_ident_char(text.as_bytes()[abs - 1]) && text.as_bytes()[abs - 1] != b'.');
        if !before_ok {
            continue;
        }
        // Skip function declarations (`function fn_name(` or `const fn_name = (`).
        let before_trim = text[..abs].trim_end();
        if before_trim.ends_with("function") {
            continue;
        }
        if let Some(open) = find_call_open_paren(text, after)
            && let Some(close) = find_matching_delim(text, open, b'(', b')')
        {
            let args = split_top_level_args(&text[open + 1..close]);
            calls.push((abs, args));
        }
    }
    calls
}

/// Detect local/exported wrapper helpers inside `text` that forward a parameter into `api.<method>(...)`:
/// - `const <fn> = (<p>: string, ...) => ... api.<m>(<base> + <p>)`
/// - `const <fn> = (<p>: string) => ... api.<m>(\`${<base>}/${<p>}\`)`
/// - `const <fn> = (async )?(<p>: string) => ... api.<m>(<p>)`
/// - `function <Comp>({ <prop> }: ...) ... api.<m>(<prop>)`
/// - `export function <Fn>(..., <p>: string, ...) ... api.<m>(<p>)`
fn collect_wrapper_routes_for_file(
    text: &str,
    bindings: &[(usize, String, String)],
    routes: &mut BTreeSet<(String, String)>,
    exported_wrappers: &mut Vec<(String, usize, String)>,
) -> BTreeSet<usize> {
    let mut handled_calls = BTreeSet::new();
    let text_base = text.as_ptr() as usize;
    let api_calls = [
        ("api.get", "GET"),
        ("api.put", "PUT"),
        ("api.post", "POST"),
        ("api.del", "DELETE"),
        ("api.streamUrl", "GET"),
        ("api.refusal", "GET"),
    ];

    // 1. Scan `const <fn> = (...) => ...` declarations for local wrappers.
    let mut offset = 0usize;
    while let Some(rel) = text[offset..].find("const ") {
        let abs = offset + rel;
        offset = abs + 6;
        if abs > 0 && is_ident_char(text.as_bytes()[abs - 1]) {
            continue;
        }
        let rest = &text[offset..];
        let fn_name: String = rest.bytes().take_while(|&b| is_ident_char(b)).map(|b| b as char).collect();
        if fn_name.is_empty() {
            continue;
        }
        let after_name = rest[fn_name.len()..].trim_start();
        let Some(after_eq) = after_name.strip_prefix('=') else { continue };
        let after_async = after_eq.trim_start().strip_prefix("async").map_or(after_eq.trim_start(), str::trim_start);
        if !after_async.starts_with('(') {
            continue;
        }
        let Some(p_close) = find_matching_delim(after_async, 0, b'(', b')') else { continue };
        let params = split_top_level_args(&after_async[1..p_close]);
        let Some(first_param) = params.first() else { continue };
        let param_name = first_param.split(':').next().unwrap_or("").trim();
        if param_name.is_empty() || !param_name.bytes().all(is_ident_char) {
            continue;
        }
        let after_params = after_async[p_close + 1..].trim_start();
        let Some(arrow_pos) = after_params.find("=>") else { continue };
        if after_params[..arrow_pos].contains([';', '{']) {
            continue;
        }
        let mut body_start_slice = after_params[arrow_pos + 2..].trim_start();
        // Unwrap curried arrow functions such as `(verb: string) => async (event: MouseEvent) => { ... }`.
        loop {
            let candidate = body_start_slice.strip_prefix("async").map_or(body_start_slice, str::trim_start);
            if !candidate.starts_with('(') {
                break;
            }
            let Some(inner_close) = find_matching_delim(candidate, 0, b'(', b')') else { break };
            let after_inner = candidate[inner_close + 1..].trim_start();
            let Some(next_arrow) = after_inner.find("=>") else { break };
            if after_inner[..next_arrow].contains([';', '{']) {
                break;
            }
            body_start_slice = after_inner[next_arrow + 2..].trim_start();
        }
        let body = if body_start_slice.starts_with('{') {
            match find_matching_delim(body_start_slice, 0, b'{', b'}') {
                Some(end) => &body_start_slice[..=end],
                None => continue,
            }
        } else {
            body_start_slice.split(';').next().unwrap_or("")
        };
        let body_slice = if body.len() > 1500 { &body[..1500] } else { body };
        let body_base = body_slice.as_ptr() as usize - text_base;

        for &(callee, method) in &api_calls {
            let mut b_off = 0usize;
            while let Some(c_rel) = body_slice[b_off..].find(callee) {
                let c_after = b_off + c_rel + callee.len();
                b_off = c_after;
                let Some(open) = find_call_open_paren(body_slice, c_after) else { continue };
                let Some(close) = find_matching_delim(body_slice, open, b'(', b')') else { continue };
                let call_args = split_top_level_args(&body_slice[open + 1..close]);
                let Some(arg0) = call_args.first() else { continue };

                // Pattern A: `api.<m>(<param>)` -> forward every call `fn_name(<expr>)`
                if arg0 == param_name {
                    handled_calls.insert(body_base + c_after);
                    for (call_pos, args) in collect_function_calls(text, &fn_name) {
                        if let Some(a0) = args.first() {
                            let mut vals = Vec::new();
                            resolve_js_string_expr(a0, call_pos, bindings, &mut vals);
                            for v in vals {
                                if v.starts_with("/api/") {
                                    routes.insert((method.to_owned(), v));
                                }
                            }
                        }
                    }
                }
                // Pattern B: `api.<m>(<base> + <param>)` -> forward every `fn_name("/suffix")`
                else if let Some((lhs, rhs)) = arg0.split_once('+')
                    && rhs.trim() == param_name
                    && let Some(base_val) = lookup_binding(bindings, abs, lhs.trim())
                {
                    handled_calls.insert(body_base + c_after);
                    for (call_pos, args) in collect_function_calls(text, &fn_name) {
                        if let Some(a0) = args.first() {
                            let mut vals = Vec::new();
                            resolve_js_string_expr(a0, call_pos, bindings, &mut vals);
                            for v in vals {
                                if v.starts_with('/') {
                                    routes.insert((method.to_owned(), format!("{base_val}{v}")));
                                }
                            }
                        }
                    }
                }
                // Pattern C: `api.<m>(\`${<base>}/${<param>}\`)` -> forward every `fn_name("verb")`
                else if arg0.starts_with('`')
                    && arg0.ends_with('`')
                    && let Some(template) = arg0.strip_prefix('`').and_then(|s| s.strip_suffix('`'))
                    && let Some(after_head) = template.strip_prefix("${")
                    && let Some(head_end) = after_head.find('}')
                {
                    let base_name = after_head[..head_end].trim();
                    let rest_tpl = &after_head[head_end + 1..];
                    let expected_tail = format!("/${{{param_name}}}");
                    if rest_tpl == expected_tail
                        && let Some(base_val) = lookup_binding(bindings, abs, base_name)
                    {
                        handled_calls.insert(body_base + c_after);
                        for (call_pos, args) in collect_function_calls(text, &fn_name) {
                            if let Some(a0) = args.first() {
                                let mut vals = Vec::new();
                                resolve_js_string_expr(a0, call_pos, bindings, &mut vals);
                                for v in vals {
                                    if !v.starts_with('/') {
                                        routes.insert((method.to_owned(), format!("{base_val}/{v}")));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Scan `function <Name>(...) { ... }` for JSX prop wrappers and exported route wrappers.
    let mut fn_off = 0usize;
    while let Some(rel) = text[fn_off..].find("function ") {
        let abs = fn_off + rel;
        fn_off = abs + 9;
        if abs > 0 && is_ident_char(text.as_bytes()[abs - 1]) {
            continue;
        }
        let is_exported = text[..abs].trim_end().ends_with("export");
        let rest = &text[fn_off..];
        let name: String = rest.bytes().take_while(|&b| is_ident_char(b)).map(|b| b as char).collect();
        if name.is_empty() {
            continue;
        }
        let Some(open) = find_call_open_paren(rest, name.len()) else { continue };
        let Some(close) = find_matching_delim(rest, open, b'(', b')') else { continue };
        let params_raw = rest[open + 1..close].trim();
        let after_params = &rest[close + 1..];
        let Some(brace_rel) = after_params.find('{') else { continue };
        let Some(brace_end) = find_matching_delim(after_params, brace_rel, b'{', b'}') else { continue };
        let body = &after_params[brace_rel..=brace_end];
        let body_base = body.as_ptr() as usize - text_base;

        // React component with destructured `{ prop }` passed directly to `api.<m>(prop)`.
        if params_raw.starts_with('{')
            && let Some(prop_close) = params_raw.find('}')
        {
            let prop_name = params_raw[1..prop_close].trim();
            if !prop_name.is_empty() && prop_name.bytes().all(is_ident_char) {
                for &(callee, method) in &api_calls {
                    let mut matched_prop = false;
                    let mut b_off = 0usize;
                    while let Some(c_rel) = body[b_off..].find(callee) {
                        let c_after = b_off + c_rel + callee.len();
                        b_off = c_after;
                        if let Some(c_open) = find_call_open_paren(body, c_after)
                            && let Some(c_close) = find_matching_delim(body, c_open, b'(', b')')
                            && split_top_level_args(&body[c_open + 1..c_close]).first().map(String::as_str)
                                == Some(prop_name)
                        {
                            handled_calls.insert(body_base + c_after);
                            matched_prop = true;
                        }
                    }
                    if matched_prop {
                        // Scan JSX invocations `<Name prop={expr} />` or `<Name prop="..." />`.
                        let tag = format!("<{name} ");
                        let mut tag_off = 0usize;
                        while let Some(t_rel) = text[tag_off..].find(&tag) {
                            let t_abs = tag_off + t_rel + tag.len();
                            tag_off = t_abs;
                            let attr_prefix = format!("{prop_name}=");
                            let Some(a_rel) = text[t_abs..].find(&attr_prefix) else { continue };
                            let v_start = t_abs + a_rel + attr_prefix.len();
                            let v_slice = &text[v_start..];
                            let expr_str = if v_slice.starts_with('{') {
                                find_matching_delim(v_slice, 0, b'{', b'}').map(|e| &v_slice[1..e])
                            } else if v_slice.starts_with('"') || v_slice.starts_with('\'') {
                                find_string_end(v_slice, 0).map(|e| &v_slice[..=e])
                            } else {
                                None
                            };
                            if let Some(expr_str) = expr_str {
                                let mut vals = Vec::new();
                                resolve_js_string_expr(expr_str, t_abs, bindings, &mut vals);
                                for v in vals {
                                    if v.starts_with("/api/") {
                                        routes.insert((method.to_owned(), v));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // Exported helper function whose Nth parameter is forwarded to `api.<m>(param)`.
        else if is_exported {
            let params = split_top_level_args(params_raw);
            for (idx, param) in params.iter().enumerate() {
                let param_name = param.split(':').next().unwrap_or("").trim();
                if param_name.is_empty() || !param_name.bytes().all(is_ident_char) {
                    continue;
                }
                for &(callee, method) in &api_calls {
                    let mut b_off = 0usize;
                    while let Some(c_rel) = body[b_off..].find(callee) {
                        let c_after = b_off + c_rel + callee.len();
                        b_off = c_after;
                        if let Some(c_open) = find_call_open_paren(body, c_after)
                            && let Some(c_close) = find_matching_delim(body, c_open, b'(', b')')
                            && split_top_level_args(&body[c_open + 1..c_close]).first().map(String::as_str)
                                == Some(param_name)
                        {
                            handled_calls.insert(body_base + c_after);
                            exported_wrappers.push((name.clone(), idx, method.to_owned()));
                        }
                    }
                }
            }
        }
    }
    handled_calls
}

fn collect_ui_api_calls(ui_src: &Path) -> BTreeSet<(String, String)> {
    let mut files = Vec::new();
    collect_files_recursive(ui_src, &mut files);
    files.sort();

    let method_prefixes = [
        ("api.get", "GET"),
        ("api.put", "PUT"),
        ("api.post", "POST"),
        ("api.del", "DELETE"),
        ("api.streamUrl", "GET"),
        ("api.refusal", "GET"),
    ];

    type LocalPathBindings = Vec<(usize, String, String)>;
    let mut source_files: Vec<(PathBuf, String, LocalPathBindings)> = Vec::new();
    for file in files {
        let name = file.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if (!name.ends_with(".ts") && !name.ends_with(".tsx")) || name.contains(".test.") {
            continue;
        }
        let text = read_text(&file);
        let bindings = collect_local_path_bindings(&text);
        source_files.push((file, text, bindings));
    }

    let mut routes: BTreeSet<(String, String)> = BTreeSet::new();
    let mut exported_wrappers: Vec<(String, usize, String)> = Vec::new();
    let mut literals_seen: Vec<(PathBuf, String)> = Vec::new();

    // Pass 1: per-file wrappers, direct `api.<method>(...)` calls, and SSE `${base}/api/events` templates.
    for (file, text, bindings) in &source_files {
        let handled_calls = collect_wrapper_routes_for_file(text, bindings, &mut routes, &mut exported_wrappers);

        for &(callee, method) in &method_prefixes {
            let mut offset = 0usize;
            while let Some(pos) = text[offset..].find(callee) {
                let after = offset + pos + callee.len();
                offset = after;
                if handled_calls.contains(&after) {
                    continue;
                }
                if let Some(open) = find_call_open_paren(text, after)
                    && let Some(close) = find_matching_delim(text, open, b'(', b')')
                {
                    let args = split_top_level_args(&text[open + 1..close]);
                    if let Some(arg0) = args.first() {
                        let mut resolved = Vec::new();
                        resolve_js_string_expr(arg0, after, bindings, &mut resolved);
                        for path in resolved {
                            if path.starts_with("/api/") {
                                routes.insert((method.to_owned(), path));
                            }
                        }
                    }
                }
            }
        }

        // Catch EventSource template literals like `${base}/api/events?token=...`.
        for tpl in extract_delimited_strings(text, b'`') {
            if let Some(api_idx) = tpl.find("}/api/") {
                let path = normalize_ui_api_path(&tpl[api_idx + 1..]);
                routes.insert(("GET".to_owned(), path));
            }
        }

        // Record every single-, double-, and backtick-quoted literal starting with `/api/` for completeness check.
        for literal in extract_all_js_string_literals(text) {
            if literal.starts_with("/api/") {
                literals_seen.push((file.clone(), literal));
            }
        }
    }

    // Pass 2: cross-file exported route wrappers (e.g., `useSyncedDraft(..., "/api/dictionary", ...)`).
    for (_, text, bindings) in &source_files {
        for (wrapper_name, arg_idx, method) in &exported_wrappers {
            for (call_pos, args) in collect_function_calls(text, wrapper_name) {
                if let Some(arg) = args.get(*arg_idx) {
                    let mut vals = Vec::new();
                    resolve_js_string_expr(arg, call_pos, bindings, &mut vals);
                    for v in vals {
                        if v.starts_with("/api/") {
                            routes.insert((method.clone(), v));
                        }
                    }
                }
            }
        }
    }

    // Every standalone `/api/...` literal discovered in `ui/src` must resolve either to a route or a base prefix of routes.
    for (file, literal) in literals_seen {
        let norm = normalize_ui_api_path(&literal);
        let prefix = format!("{norm}/");
        let covered = routes.iter().any(|(_, path)| path == &norm || path.starts_with(&prefix));
        assert!(covered, "unclassified /api/ literal {literal:?} in {}", file.display());
    }

    routes
}

#[derive(Clone, Debug)]
enum RouteSegment {
    Literal(String),
    Any,
}

#[derive(Clone, Debug)]
struct RustRoute {
    method: String,
    segments: Vec<RouteSegment>,
}

impl RustRoute {
    fn matches(&self, method: &str, path_segments: &[String]) -> bool {
        if self.method != method || self.segments.len() != path_segments.len() {
            return false;
        }
        self.segments.iter().zip(path_segments).all(|(pat, actual)| match pat {
            RouteSegment::Literal(lit) => lit == actual,
            RouteSegment::Any => true,
        })
    }
}

fn parse_rust_match_routes(source: &str) -> Vec<RustRoute> {
    let mut routes = Vec::new();
    let bytes = source.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'(' && i + 1 < bytes.len() && bytes[i + 1] == b'"' {
            let m_start = i + 2;
            if let Some(m_rel_end) = source[m_start..].find('"') {
                let method = &source[m_start..m_start + m_rel_end];
                if matches!(method, "GET" | "POST" | "PUT" | "DELETE") {
                    let after_quote = &source[m_start + m_rel_end + 1..];
                    let trimmed = after_quote.trim_start();
                    if let Some(after_comma) = trimmed.strip_prefix(',') {
                        let trimmed2 = after_comma.trim_start();
                        if let Some(after_bracket) = trimmed2.strip_prefix('[')
                            && let Some(close_bracket) = after_bracket.find(']')
                        {
                            let inner = &after_bracket[..close_bracket];
                            expand_rust_pattern_segments(method, inner, &mut routes);
                            i = source.len() - after_bracket.len() + close_bracket + 1;
                            continue;
                        }
                    }
                }
            }
        }
        i += 1;
    }
    routes
}

fn expand_rust_pattern_segments(method: &str, inner: &str, out: &mut Vec<RustRoute>) {
    let mut choices_per_slot: Vec<Vec<RouteSegment>> = Vec::new();
    for raw_part in inner.split(',') {
        let part = raw_part.trim();
        if part.is_empty() {
            continue;
        }
        let pattern = part.split('@').next_back().unwrap_or(part).trim().trim_start_matches('(').trim_end_matches(')');
        let mut slot_options = Vec::new();
        for alt in pattern.split('|') {
            let alt = alt.trim();
            if alt.starts_with('"') && alt.ends_with('"') && alt.len() >= 2 {
                slot_options.push(RouteSegment::Literal(alt[1..alt.len() - 1].to_owned()));
            } else {
                slot_options.push(RouteSegment::Any);
            }
        }
        choices_per_slot.push(slot_options);
    }
    if choices_per_slot.is_empty() {
        return;
    }
    let mut expanded: Vec<Vec<RouteSegment>> = vec![Vec::new()];
    for slot in choices_per_slot {
        let mut next = Vec::new();
        for prefix in &expanded {
            for option in &slot {
                let mut row = prefix.clone();
                row.push(option.clone());
                next.push(row);
            }
        }
        expanded = next;
    }
    for segments in expanded {
        out.push(RustRoute { method: method.to_owned(), segments });
    }
}

fn collect_rust_api_routes(root: &Path) -> Vec<RustRoute> {
    let mut routes = Vec::new();
    for rel in [
        "crates/core/src/api/mod.rs",
        "crates/core/src/api/meetings.rs",
        "crates/core/src/api/intelligence.rs",
        "crates/core/src/api/translation.rs",
        "crates/coach/src/handlers.rs",
    ] {
        let src = read_text(&root.join(rel));
        routes.extend(parse_rust_match_routes(&src));
    }
    let http_src = read_text(&root.join("crates/core/src/api/http.rs"));
    if http_src.contains(r#"head.method == "GET" && head.path == "/api/events""#) {
        routes.push(RustRoute { method: "GET".to_owned(), segments: vec![RouteSegment::Literal("events".to_owned())] });
    }
    routes
}

fn parse_offered_ui_languages(transcription_tsx: &str) -> Vec<(String, String)> {
    let section = transcription_tsx
        .split("export const LANGUAGES = [")
        .nth(1)
        .expect("transcription.tsx must export LANGUAGES")
        .split("];")
        .next()
        .expect("LANGUAGES array must terminate");
    let mut pairs = Vec::new();
    for line in section.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        let quoted = extract_quoted_strings(trimmed);
        if quoted.len() >= 2 {
            pairs.push((quoted[0].clone(), quoted[1].clone()));
        }
    }
    pairs
}

fn parse_ui_model_ids(root: &Path) -> BTreeSet<String> {
    let mut ids = BTreeSet::new();
    let models_tsx = read_text(&root.join("ui/src/components/models.tsx"));
    let mut named_count = 0usize;
    for line in models_tsx.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("export const ")
            && let Some((ident, rhs)) = rest.split_once(" = \"")
            && ident.chars().all(|c| c.is_ascii_uppercase() || c == '_')
            && let Some(val) = rhs.split('"').next()
        {
            ids.insert(val.to_owned());
            named_count += 1;
        }
    }
    assert_eq!(named_count, 4, "models.tsx should export 4 model name constants");

    let transcription_tsx = read_text(&root.join("ui/src/pages/transcription.tsx"));
    let mut compared_count = 0usize;
    for piece in transcription_tsx.split("yours === \"").skip(1) {
        if let Some(val) = piece.split('"').next() {
            ids.insert(val.to_owned());
            compared_count += 1;
        }
    }
    assert_eq!(compared_count, 2, "transcription.tsx should compare against 2 literal model IDs");
    ids
}

#[test]
fn window_contract_matches_ui_types_models_languages_and_routes() {
    let root = repo_root();

    // 1. Offered dictation languages in UI match core constants in exact order.
    let transcription_tsx = read_text(&root.join("ui/src/pages/transcription.tsx"));
    let ui_languages = parse_offered_ui_languages(&transcription_tsx);
    let expected_offered: Vec<(String, String)> =
        OFFERED_LANGUAGES.iter().map(|&(code, label)| (code.to_owned(), label.to_owned())).collect();
    assert_eq!(ui_languages, expected_offered, "UI LANGUAGES must match OFFERED_LANGUAGES");
    let offered_codes: Vec<&str> = ui_languages.iter().map(|(c, _)| c.as_str()).collect();
    assert_eq!(offered_codes, OFFERED_LANGUAGE_CODES, "UI language codes must match OFFERED_LANGUAGE_CODES");
    for (code, label) in &ui_languages {
        assert!(
            LANGUAGES.iter().any(|&(c, l)| c == code && l == label),
            "UI language ({code}, {label}) missing from LANGUAGES"
        );
    }

    // 2. Model IDs and core enums match UI TypeScript unions.
    let ui_model_ids = parse_ui_model_ids(&root);
    let catalog_names: BTreeSet<&str> = MODELS.iter().map(|m| m.name).collect();
    for model_id in &ui_model_ids {
        assert!(Model::find(model_id).is_some(), "UI references unknown model {model_id:?}");
        assert!(catalog_names.contains(model_id.as_str()), "UI model {model_id:?} not in MODELS");
    }

    let types_ts = read_text(&root.join("ui/src/lib/types.ts"));
    assert_eq!(extract_ts_union(&types_ts, "Theme"), THEMES);
    assert_eq!(extract_ts_union(&types_ts, "Appearance"), APPEARANCES);
    assert_eq!(extract_ts_union(&types_ts, "Colourway"), COLOURWAYS);
    assert_eq!(extract_ts_union(&types_ts, "Duck"), DUCK_MODES);
    assert_eq!(extract_ts_union(&types_ts, "OutputMode"), OutputMode::NAMES);
    assert_eq!(extract_ts_union(&types_ts, "TranscriptionMode"), TranscriptionMode::NAMES);
    assert_eq!(extract_ts_union(&types_ts, "PasteMethod"), PasteMethod::NAMES);
    assert_eq!(extract_ts_union(&types_ts, "BindingMode"), Mode::NAMES);
    assert_eq!(extract_ts_union(&types_ts, "BindingAction"), Action::NAMES);
    assert_eq!(extract_ts_union(&types_ts, "CoachModel"), COACH_MODELS);

    for &engine_name in Engine::NAMES {
        let engine = Engine::from_name(engine_name).unwrap_or_else(|| panic!("invalid engine name {engine_name}"));
        assert_eq!(engine.name(), engine_name);
        assert!(!engine.descriptor().label.is_empty());
    }

    // 3. SSE event names and meeting/coach sub-event types match backend publishers.
    let sse_ts = read_text(&root.join("ui/src/lib/sse.ts"));
    let event_list_raw = sse_ts
        .split("export const EVENT_NAMES = [")
        .nth(1)
        .expect("sse.ts must export EVENT_NAMES")
        .split("];")
        .next()
        .expect("EVENT_NAMES must end with ];");
    let ui_events = extract_quoted_strings(event_list_raw);
    assert_eq!(ui_events, EXPECTED_SSE_EVENTS, "UI SSE EVENT_NAMES drifted from expected 14 events");

    let mut api_sources = String::new();
    for rel in [
        "crates/core/src/api/mod.rs",
        "crates/core/src/api/settings.rs",
        "crates/core/src/api/history.rs",
        "crates/core/src/api/meetings.rs",
        "crates/core/src/api/coach.rs",
        "crates/core/src/api/http.rs",
    ] {
        api_sources.push_str(&read_text(&root.join(rel)));
        api_sources.push('\n');
    }
    for event_name in EXPECTED_SSE_EVENTS {
        let published = api_sources.contains(&format!("publish(\"{event_name}\""))
            || api_sources.contains(&format!("frame(\"{event_name}\""))
            || api_sources.contains(&format!("event: {event_name}"));
        assert!(published, "SSE event {event_name:?} subscribed by UI is never emitted by crates/core/src/api/");
    }

    let ui_meeting_sub_events = extract_ts_event_types(&types_ts, "MeetingEvent");
    let expected_meeting_sub_events: BTreeSet<String> =
        ["status", "entry", "remove", "names", "started", "saved"].into_iter().map(str::to_owned).collect();
    assert_eq!(ui_meeting_sub_events, expected_meeting_sub_events);
    let meeting_events_ts = read_text(&root.join("ui/src/lib/meeting-events.ts"));
    for kind in ["status", "entry", "names", "started", "saved"] {
        assert!(meeting_events_ts.contains(&format!("\"{kind}\"")), "meeting-events.ts missing handler for {kind}");
    }
    let transcript_rs = read_text(&root.join("crates/meetings/src/transcript.rs"));
    for kind in ["entry", "remove", "names"] {
        assert!(
            transcript_rs.contains(&format!("\"type\": \"{kind}\"")),
            "crates/meetings/src/transcript.rs missing meeting sub-event {kind}"
        );
    }

    let ui_coach_sub_events = extract_ts_event_types(&types_ts, "CoachEvent");
    let coach_events_ts = read_text(&root.join("ui/src/lib/coach-events.ts"));
    let emitted_coach_types: BTreeSet<String> = [
        CoachEvent::Status {
            status: CoachStatus {
                enabled: false,
                configured: false,
                ready: false,
                hint: String::new(),
                model: COACH_MODELS[0].to_owned(),
                interval_seconds: 25,
                max_cost_usd: 2.5,
                auto_summarize: false,
            },
        },
        CoachEvent::Draft { draft: CoachBrief::default() },
        CoachEvent::State { id: "m".into(), coach: Box::new(CoachState::idle("m")) },
        CoachEvent::Summary { id: "m".into(), status: "ready".into(), error: String::new() },
    ]
    .iter()
    .map(|ev| serde_json::to_value(ev).unwrap()["type"].as_str().unwrap().to_owned())
    .collect();
    assert_eq!(ui_coach_sub_events, emitted_coach_types, "CoachEvent variants must match UI types.ts");
    for kind in &emitted_coach_types {
        assert!(
            coach_events_ts.contains(&format!("event.type === \"{kind}\"")),
            "coach-events.ts missing handler for {kind}"
        );
    }

    // 4. Every /api/... call discovered dynamically from ui/src is routed in crates/core/src/api/ (and crates/coach).
    let ui_routes = collect_ui_api_calls(&root.join("ui/src"));
    let rust_routes = collect_rust_api_routes(&root);
    assert!(ui_routes.len() >= 65, "expected at least 65 parsed UI API calls, found {}", ui_routes.len());
    assert!(rust_routes.len() >= 75, "expected at least 75 Rust API routes, found {}", rust_routes.len());

    // Sanity check that dynamically parsed wrapper/suffix routes were actually discovered from source.
    for required in [
        ("POST", "/api/models/{param}/pause"),
        ("POST", "/api/models/{param}/resume"),
        ("POST", "/api/meetings/{param}/lines/{param}/revert"),
        ("POST", "/api/meetings/{param}/undo"),
        ("POST", "/api/meetings/{param}/speakers/merge"),
        ("POST", "/api/meetings/{param}/open"),
        ("GET", "/api/meetings/{param}/audio.wav"),
        ("PUT", "/api/meetings/{param}/notes"),
        ("POST", "/api/people/suggestions/{param}/accept"),
        ("DELETE", "/api/people/suggestions/{param}"),
        ("POST", "/api/updates/install"),
    ] {
        assert!(
            ui_routes.contains(&(required.0.to_owned(), required.1.to_owned())),
            "UI parser failed to discover expected route {} {}",
            required.0,
            required.1
        );
    }

    let mut unmatched = Vec::new();
    for (method, path) in &ui_routes {
        let segments = split_api_segments(path);
        if !rust_routes.iter().any(|route| route.matches(method, &segments)) {
            unmatched.push(format!("{method} {path}"));
        }
    }
    assert!(unmatched.is_empty(), "UI calls API routes not handled by Rust backend:\n  {}", unmatched.join("\n  "));
}

fn extract_prefixed_tokens(text: &str, prefix: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut rest = text;
    while let Some(idx) = rest.find(prefix) {
        let tail = &rest[idx + prefix.len()..];
        let digits: String = tail.chars().take_while(char::is_ascii_digit).collect();
        if !digits.is_empty() {
            found.push(format!("{prefix}{digits}"));
        }
        rest = &rest[idx + prefix.len() + digits.len()..];
    }
    found
}

#[test]
fn native_chips_contract_matches_native_build_scripts() {
    let root = repo_root();

    // 1. AMD architectures in native/engine/amd_archs.sh match NATIVE_ARCHS gfx* entries in order.
    let amd_archs_sh = read_text(&root.join("native/engine/amd_archs.sh"));
    let mut amd_from_script = Vec::new();
    for line in amd_archs_sh.lines() {
        if line.starts_with("RX_")
            && let Some((_, rhs)) = line.split_once('=')
        {
            amd_from_script.extend(extract_prefixed_tokens(rhs, "gfx"));
        }
    }
    let expected_amd: Vec<String> =
        NATIVE_ARCHS.iter().copied().filter(|a| a.starts_with("gfx")).map(str::to_owned).collect();
    assert_eq!(amd_from_script, expected_amd, "amd_archs.sh targets must match NATIVE_ARCHS gfx*");

    for build_script in ["native/engine/build.sh", "native/parakeet/build.sh", "native/diar/build.sh"] {
        let text = read_text(&root.join(build_script));
        assert!(text.contains("amd_archs.sh"), "{build_script} must source amd_archs.sh");
        assert!(
            text.contains("--offload-arch=\"$AMD_ARCHS\""),
            "{build_script} must pass --offload-arch=\"$AMD_ARCHS\""
        );
    }

    // 2. NVIDIA architectures in native/cuda/build.py match NATIVE_ARCHS sm_* entries (accounting for forward-compat).
    let cuda_build_py = read_text(&root.join("native/cuda/build.py"));
    let mut cuda_from_script = BTreeSet::new();
    for piece in cuda_build_py.split("code=").skip(1) {
        if let Some(rest) = piece.strip_prefix("sm_") {
            let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
            if !digits.is_empty() {
                cuda_from_script.insert(format!("sm_{digits}"));
            }
        }
    }
    let expected_cuda: BTreeSet<String> = NATIVE_ARCHS
        .iter()
        .copied()
        .filter(|a| a.starts_with("sm_"))
        .map(|chip| match chip {
            "sm_87" => "sm_86",
            "sm_121" => "sm_120",
            other => other,
        })
        .map(str::to_owned)
        .collect();
    assert_eq!(cuda_from_script, expected_cuda, "native/cuda/build.py sm_* targets must match NATIVE_ARCHS");
    for dll in ["qasr_cuda.dll", "npk_cuda.dll", "nd_cuda.dll"] {
        assert!(cuda_build_py.contains(dll), "native/cuda/build.py must build {dll}");
    }

    // 3. crates/engine/src/dll_lookup.rs NATIVE_GPU_ARCHS matches skryb_core::models::NATIVE_ARCHS.
    let dll_lookup = read_text(&root.join("crates/engine/src/dll_lookup.rs"));
    let archs_block = dll_lookup
        .split("pub const NATIVE_GPU_ARCHS: &[&str] = &[")
        .nth(1)
        .expect("dll_lookup.rs must define NATIVE_GPU_ARCHS")
        .split("];")
        .next()
        .expect("NATIVE_GPU_ARCHS must terminate with ];");
    let engine_archs = extract_quoted_strings(archs_block);
    let core_archs: Vec<String> = NATIVE_ARCHS.iter().copied().map(str::to_owned).collect();
    assert_eq!(engine_archs, core_archs, "dll_lookup::NATIVE_GPU_ARCHS must match models::NATIVE_ARCHS");

    // 4. native/cpu/build.py and C sources produce the exact 14-DLL CPU matrix across all 4 engines.
    let cpu_dir = root.join("native/cpu");
    let cpu_sources: BTreeSet<String> = fs::read_dir(&cpu_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("c"))
        .filter_map(|p| p.file_stem().and_then(|s| s.to_str()).map(str::to_owned))
        .collect();
    let expected_cpu_sources: BTreeSet<String> =
        ["ct_cpu", "nd_cpu", "npk_cpu", "qasr_cpu"].into_iter().map(str::to_owned).collect();
    assert_eq!(cpu_sources, expected_cpu_sources, "native/cpu must contain all 4 CPU engine C sources");

    let cpu_build_py = read_text(&cpu_dir.join("build.py"));
    let shipped_line = cpu_build_py
        .lines()
        .find(|line| line.trim_start().starts_with("_SHIPPED ="))
        .expect("native/cpu/build.py must define _SHIPPED");
    let shipped_variants = extract_quoted_strings(shipped_line);
    assert_eq!(shipped_variants, ["avx2", "avxvnni", "avx512"]);

    let shipped_too_line = cpu_build_py
        .lines()
        .find(|line| line.trim_start().starts_with("_SHIPPED_TOO ="))
        .expect("native/cpu/build.py must define _SHIPPED_TOO");
    let mut cpu_matrix: BTreeSet<String> = BTreeSet::new();
    for source in &cpu_sources {
        for variant in &shipped_variants {
            cpu_matrix.insert(format!("{source}_{variant}.dll"));
        }
        let key = format!("\"{source}\":");
        if let Some(after_key) = shipped_too_line.split(&key).nth(1)
            && let Some(tuple_part) = after_key.split(')').next()
        {
            for extra in extract_quoted_strings(tuple_part) {
                cpu_matrix.insert(format!("{source}_{extra}.dll"));
            }
        }
    }
    let expected_cpu_dlls: BTreeSet<String> = REQUIRED_NATIVE_DLLS
        .iter()
        .copied()
        .filter(|dll| dll.contains("_cpu_") && *dll != "tdt_cpu.dll")
        .map(str::to_owned)
        .collect();
    assert_eq!(cpu_matrix.len(), 14, "expected 14 CPU engine DLLs from native/cpu/build.py");
    assert_eq!(cpu_matrix, expected_cpu_dlls, "native/cpu/build.py 14-DLL matrix must match staged CPU DLLs");

    let tdt_build_py = read_text(&root.join("native/tdt/build.py"));
    assert!(tdt_build_py.contains("tdt_cpu.dll"), "native/tdt/build.py must output tdt_cpu.dll");
}

fn strip_cpp_non_code(source: &str) -> String {
    let text = source.replace('\r', "");
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    let mut i = 0;
    let mut at_line_start = true;
    while i < bytes.len() {
        if at_line_start && (bytes[i] == b' ' || bytes[i] == b'\t') {
            out.push(' ');
            i += 1;
            continue;
        }
        if at_line_start && bytes[i] == b'#' {
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                    out.push(' ');
                    i += 2;
                } else if bytes[i] == b'\n' {
                    out.push('\n');
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            at_line_start = true;
            continue;
        }
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            out.push(' ');
            continue;
        }
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            out.push(' ');
            continue;
        }
        if bytes[i] == b'"' || bytes[i] == b'\'' {
            let quote = bytes[i];
            i += 1;
            while i < bytes.len() && bytes[i] != quote {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if i < bytes.len() {
                i += 1;
            }
            out.push(' ');
            at_line_start = false;
            continue;
        }
        let ch = bytes[i] as char;
        at_line_start = ch == '\n';
        out.push(ch);
        i += 1;
    }
    out
}

/// Returns whether a declaration's own storage is immutable (distinguishing `const int* p` from `const int* const p`).
fn is_immutable_const_decl(decl: &str) -> bool {
    let before_init = decl.split('=').next().unwrap_or(decl);
    let before_array = before_init.split('[').next().unwrap_or(before_init);
    let words: Vec<&str> = before_array.split_whitespace().collect();
    if words.contains(&"constexpr") {
        return true;
    }
    if !words.contains(&"const") {
        return false;
    }
    // If there is a `*` pointer declarator, the pointer itself is only const if `const` appears after the last `*`.
    if let Some((_, after_star)) = before_array.rsplit_once('*') {
        after_star.split_whitespace().any(|w| w == "const" || w == "constexpr")
    } else {
        true
    }
}

fn find_matching_open_paren(s: &str, close: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.get(close) != Some(&b')') {
        return None;
    }
    let mut depth = 0usize;
    let mut i = close + 1;
    while i > 0 {
        i -= 1;
        match bytes[i] {
            b')' => depth += 1,
            b'(' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

fn is_unnamed_cpp_param_type(p: &str) -> bool {
    matches!(
        p,
        "void"
            | "bool"
            | "char"
            | "short"
            | "int"
            | "long"
            | "float"
            | "double"
            | "unsigned"
            | "signed"
            | "size_t"
            | "ptrdiff_t"
            | "int8_t"
            | "uint8_t"
            | "int16_t"
            | "uint16_t"
            | "int32_t"
            | "uint32_t"
            | "int64_t"
            | "uint64_t"
    )
}

/// Heuristic to recognize C/C++ function declarations/definitions vs direct-initialized global variables.
fn looks_like_function_decl(part: &str) -> bool {
    let Some(close) = part.rfind(')') else { return false };
    let Some(open) = find_matching_open_paren(part, close) else { return false };
    let before_paren = part[..open].trim();
    // `int x = foo();` has `=` before `(`, and `int (*fp)(int)` ends with `)` before `(`: both are variables.
    if before_paren.is_empty() || before_paren.contains('=') || before_paren.ends_with(')') {
        return false;
    }
    let after_close = part[close + 1..].trim();
    // Allow trailing function qualifiers (`const`, `noexcept`, `override`, `final`, `= 0`, `= default`, `= delete`).
    if !after_close.is_empty()
        && !after_close
            .split_whitespace()
            .all(|w| matches!(w, "const" | "noexcept" | "override" | "final" | "=" | "0" | "default" | "delete"))
    {
        return false;
    }
    let params = part[open + 1..close].trim();
    if params.is_empty() || params == "void" {
        return true;
    }
    // A direct-initialized variable like `std::vector<int> buf(64)` has an argument that starts with a digit or lacks a type+name.
    params.split(',').all(|param| {
        let p = param.trim();
        !p.is_empty()
            && !p.as_bytes()[0].is_ascii_digit()
            && !p.starts_with('-')
            && !matches!(p, "true" | "false" | "nullptr")
            && (p == "..." || p.contains(' ') || p.contains('*') || p.contains('&') || is_unnamed_cpp_param_type(p))
    })
}

fn find_dll_global_variables(source: &str) -> Vec<String> {
    let code = strip_cpp_non_code(source);
    let mut findings = Vec::new();

    // 1. Mutable `static` declarations anywhere (including inside functions, and `static const T* p`).
    let mut rest = code.as_str();
    while let Some(idx) = rest.find("static") {
        let before_ok =
            idx == 0 || (!rest.as_bytes()[idx - 1].is_ascii_alphanumeric() && rest.as_bytes()[idx - 1] != b'_');
        let after_idx = idx + "static".len();
        let after_ok = after_idx < rest.len() && rest.as_bytes()[after_idx].is_ascii_whitespace();
        if before_ok && after_ok {
            let tail = rest[after_idx..].trim_start();
            let end = tail.find([';', '{', '}']).unwrap_or(tail.len());
            if tail.as_bytes().get(end) == Some(&b';') {
                let decl = tail[..end].trim();
                if !decl.is_empty() && !looks_like_function_decl(decl) && !is_immutable_const_decl(decl) {
                    findings.push(format!("static {decl};"));
                }
            }
        }
        rest = &rest[after_idx..];
    }

    // 2. File-scope (and namespace / extern "C") mutable variables, including `{...}` and `(...)` initializers.
    let mut flattened = String::with_capacity(code.len());
    let chars: Vec<char> = code.chars().collect();
    let mut i = 0;
    let mut brace_depth = 0usize;
    let mut transparent_braces: Vec<usize> = Vec::new();
    let mut skip_trailing_sep: Vec<bool> = Vec::new();
    while i < chars.len() {
        let ch = chars[i];
        if ch == '{' {
            let prefix = flattened.trim_end();
            let is_transparent = prefix.ends_with("extern")
                || prefix.ends_with("namespace")
                || prefix.rsplit_once("namespace").is_some_and(|(_, after)| {
                    let ident = after.trim();
                    !ident.is_empty() && ident.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                });
            if is_transparent && transparent_braces.len() == brace_depth {
                transparent_braces.push(brace_depth);
                let trim_at = flattened.rfind(';').map_or(0, |p| p + 1);
                flattened.truncate(trim_at);
                flattened.push(' ');
                skip_trailing_sep.push(false);
            } else if brace_depth == transparent_braces.len() {
                // Function bodies do not end with `;`, so emit `;` on `}`.
                // Type definitions and brace-initialized globals (`S s{1};`) keep waiting for their trailing `;`.
                let stmt_tail = prefix.rsplit(';').next().unwrap_or(prefix).trim();
                let is_fn_body = looks_like_function_decl(stmt_tail);
                skip_trailing_sep.push(!is_fn_body);
            } else {
                skip_trailing_sep.push(true);
            }
            brace_depth += 1;
            i += 1;
            continue;
        }
        if ch == '}' {
            if brace_depth > 0 {
                brace_depth -= 1;
                let keep_stmt = skip_trailing_sep.pop().unwrap_or(false);
                if transparent_braces.last() == Some(&brace_depth) {
                    transparent_braces.pop();
                    flattened.push(';');
                } else if brace_depth == transparent_braces.len() && !keep_stmt {
                    flattened.push(';');
                }
            }
            i += 1;
            continue;
        }
        if brace_depth == transparent_braces.len() {
            flattened.push(ch);
        }
        i += 1;
    }

    for stmt in flattened.split(';') {
        let part = stmt.trim();
        if part.is_empty() || looks_like_function_decl(part) {
            continue;
        }
        let first_word = part.split_whitespace().next().unwrap_or("");
        let is_non_var = matches!(first_word, "using" | "typedef" | "struct" | "class" | "enum" | "union" | "template")
            || is_immutable_const_decl(part);
        if !is_non_var {
            findings.push(part.to_owned());
        }
    }

    findings
}

fn tokenize_spdx(expr: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in expr.chars() {
        if ch == '(' || ch == ')' || ch == '/' {
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
            tokens.push(ch.to_string());
        } else if ch.is_whitespace() {
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
        } else {
            current.push(ch);
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

// Precedence (loosest to tightest): OR < AND < legacy '/' (OR) < WITH.
fn parse_spdx_or(tokens: &[String], pos: &mut usize, allow_mpl2: bool) -> bool {
    let mut value = parse_spdx_and(tokens, pos, allow_mpl2);
    while *pos < tokens.len() && tokens[*pos].eq_ignore_ascii_case("OR") {
        *pos += 1;
        let right = parse_spdx_and(tokens, pos, allow_mpl2);
        value = value || right;
    }
    value
}

fn parse_spdx_and(tokens: &[String], pos: &mut usize, allow_mpl2: bool) -> bool {
    let mut value = parse_spdx_slash(tokens, pos, allow_mpl2);
    while *pos < tokens.len() && tokens[*pos].eq_ignore_ascii_case("AND") {
        *pos += 1;
        let right = parse_spdx_slash(tokens, pos, allow_mpl2);
        value = value && right;
    }
    value
}

fn parse_spdx_slash(tokens: &[String], pos: &mut usize, allow_mpl2: bool) -> bool {
    let mut value = parse_spdx_atom(tokens, pos, allow_mpl2);
    while *pos < tokens.len() && tokens[*pos] == "/" {
        *pos += 1;
        let right = parse_spdx_atom(tokens, pos, allow_mpl2);
        value = value || right;
    }
    value
}

fn parse_spdx_atom(tokens: &[String], pos: &mut usize, allow_mpl2: bool) -> bool {
    if *pos >= tokens.len() {
        return false;
    }
    if tokens[*pos] == "(" {
        *pos += 1;
        let inner = parse_spdx_or(tokens, pos, allow_mpl2);
        if *pos >= tokens.len() || tokens[*pos] != ")" {
            return false;
        }
        *pos += 1;
        return inner;
    }
    let id = &tokens[*pos];
    if id == ")"
        || id == "/"
        || id.eq_ignore_ascii_case("AND")
        || id.eq_ignore_ascii_case("OR")
        || id.eq_ignore_ascii_case("WITH")
    {
        return false;
    }
    *pos += 1;
    if *pos < tokens.len() && tokens[*pos].eq_ignore_ascii_case("WITH") {
        *pos += 1;
        if *pos >= tokens.len() {
            return false;
        }
        let exception = &tokens[*pos];
        *pos += 1;
        if !ALLOWED_SPDX_EXCEPTIONS.iter().any(|allowed| allowed.eq_ignore_ascii_case(exception)) {
            return false;
        }
    }
    ALLOWED_SPDX_LICENSES.iter().any(|allowed| allowed.eq_ignore_ascii_case(id))
        || (allow_mpl2 && id.eq_ignore_ascii_case("MPL-2.0"))
}

fn is_allowed_spdx_expression(expr: &str, allow_mpl2: bool) -> bool {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return false;
    }
    let tokens = tokenize_spdx(trimmed);
    if tokens.is_empty() {
        return false;
    }
    let mut pos = 0;
    let allowed = parse_spdx_or(&tokens, &mut pos, allow_mpl2);
    allowed && pos == tokens.len()
}

fn parse_cargo_lock_external_packages(lock_src: &str) -> BTreeSet<String> {
    let mut packages = BTreeSet::new();
    let mut name = String::new();
    let mut version = String::new();
    let mut has_source = false;
    for raw_line in lock_src.lines() {
        let line = raw_line.trim();
        if line == "[[package]]" {
            if !name.is_empty() && !version.is_empty() && has_source {
                packages.insert(format!("{name}@{version}"));
            }
            name.clear();
            version.clear();
            has_source = false;
        } else if let Some(rest) = line.strip_prefix("name = \"")
            && let Some(val) = rest.strip_suffix('"')
        {
            val.clone_into(&mut name);
        } else if let Some(rest) = line.strip_prefix("version = \"")
            && let Some(val) = rest.strip_suffix('"')
        {
            val.clone_into(&mut version);
        } else if line.starts_with("source = \"") {
            has_source = true;
        }
    }
    if !name.is_empty() && !version.is_empty() && has_source {
        packages.insert(format!("{name}@{version}"));
    }
    packages
}

fn run_cargo_metadata(root: &Path, manifest: &Path) -> Value {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let manifest_str = manifest.to_string_lossy().into_owned();
    let mut output = Command::new(&cargo)
        .args(["metadata", "--manifest-path", &manifest_str, "--format-version", "1", "--locked", "--offline"])
        .current_dir(root)
        .output()
        .expect("failed to execute cargo metadata");
    if !output.status.success() {
        output = Command::new(&cargo)
            .args(["metadata", "--manifest-path", &manifest_str, "--format-version", "1", "--locked"])
            .current_dir(root)
            .output()
            .expect("failed to execute cargo metadata");
    }
    assert!(
        output.status.success(),
        "cargo metadata failed for {}: {}",
        manifest.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("cargo metadata returned invalid JSON")
}

fn audit_manifest_licenses(
    root: &Path,
    label: &str,
    manifest: &Path,
    lockfile: &Path,
    allowed_mpl_crates: &[&str],
) -> Value {
    let lock_external = parse_cargo_lock_external_packages(&read_text(lockfile));
    assert!(!lock_external.is_empty(), "{label} lockfile must contain resolved external dependencies");

    let meta = run_cargo_metadata(root, manifest);
    let workspace_members: BTreeSet<String> = meta["workspace_members"]
        .as_array()
        .expect("workspace_members array")
        .iter()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect();

    let mut resolved_licenses: BTreeMap<String, String> = BTreeMap::new();
    let mut disallowed = Vec::new();
    for pkg in meta["packages"].as_array().expect("packages array") {
        let id = pkg["id"].as_str().unwrap_or("");
        if workspace_members.contains(id) {
            continue;
        }
        let name = pkg["name"].as_str().unwrap_or("");
        let version = pkg["version"].as_str().unwrap_or("");
        let key = format!("{name}@{version}");
        let license = pkg["license"].as_str().unwrap_or("");
        resolved_licenses.insert(key.clone(), license.to_owned());
        let allow_mpl2 = allowed_mpl_crates.contains(&name);
        if !is_allowed_spdx_expression(license, allow_mpl2) {
            disallowed.push(format!("{key}: {license:?}"));
        }
    }
    let missing: Vec<&String> = lock_external.iter().filter(|k| !resolved_licenses.contains_key(*k)).collect();
    assert!(missing.is_empty(), "{label} Cargo.lock crates missing from metadata audit: {missing:?}");
    assert!(disallowed.is_empty(), "disallowed crate licences detected in {label}:\n  {}", disallowed.join("\n  "));
    meta
}

fn contains_forbidden_copyleft_word(text: &str) -> Option<String> {
    for raw in text.split(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '.') {
        let upper = raw.to_ascii_uppercase();
        if upper == "GPL"
            || upper == "AGPL"
            || upper == "LGPL"
            || upper == "MPL"
            || upper.starts_with("GPL-")
            || upper.starts_with("AGPL-")
            || upper.starts_with("LGPL-")
            || upper.starts_with("MPL-")
        {
            return Some(raw.to_owned());
        }
    }
    None
}

#[test]
fn native_crates_share_nothing_and_use_permissive_licenses() {
    let root = repo_root();

    // 1. Self-check SPDX evaluator (precedence, WITH exceptions, and copyleft rejection).
    for allowed in [
        "MIT",
        "Apache-2.0",
        "MIT OR Apache-2.0",
        "MIT/Apache-2.0",
        "Apache-2.0 / MIT",
        "(MIT OR Apache-2.0) AND Unicode-3.0",
        "MIT OR Apache-2.0 OR LGPL-2.1-or-later",
        "Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT",
        "Apache-2.0 WITH LLVM-exception",
        "BSD-2-Clause OR Apache-2.0 OR MIT",
        "BSD-3-Clause",
        "0BSD OR MIT OR Apache-2.0",
        "Unlicense OR MIT",
        "Apache-2.0 OR BSL-1.0",
        "Zlib",
        "ISC",
        "CDLA-Permissive-2.0",
    ] {
        assert!(is_allowed_spdx_expression(allowed, false), "expected permissive licence {allowed:?} to be allowed");
    }
    for forbidden in [
        "",
        "GPL-2.0-only",
        "GPL-3.0-or-later",
        "AGPL-3.0-only",
        "LGPL-2.1-only",
        "LGPL-3.0-or-later",
        "MPL-2.0",
        "MIT AND GPL-2.0-only",
        "MIT/Apache-2.0 AND GPL-3.0",
        "(MIT OR BSD-3-Clause) AND MPL-2.0",
        "MIT AND LGPL-2.1-only",
        "Apache-2.0 WITH Unknown-exception",
    ] {
        assert!(
            !is_allowed_spdx_expression(forbidden, false),
            "expected copyleft/invalid licence {forbidden:?} to be rejected"
        );
    }
    assert!(is_allowed_spdx_expression("MPL-2.0", true), "allowlisted Tauri MPL-2.0 should pass when allow_mpl2=true");
    assert!(!is_allowed_spdx_expression("GPL-3.0", true), "GPL must stay rejected even when allow_mpl2=true");

    // 2. Audit root workspace AND ui/src-tauri crates via cargo metadata.
    let root_meta =
        audit_manifest_licenses(&root, "root workspace", &root.join("Cargo.toml"), &root.join("Cargo.lock"), &[]);
    let _tauri_meta = audit_manifest_licenses(
        &root,
        "ui/src-tauri",
        &root.join("ui/src-tauri/Cargo.toml"),
        &root.join("ui/src-tauri/Cargo.lock"),
        &ALLOWED_TAURI_MPL_CRATES,
    );

    // 3. Enforce workspace crate isolation directly from cargo metadata across ALL workspace members.
    let workspace_ids: BTreeSet<&str> = root_meta["workspace_members"]
        .as_array()
        .expect("workspace_members")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    let mut checked_members = 0usize;
    for pkg in root_meta["packages"].as_array().expect("packages") {
        let id = pkg["id"].as_str().unwrap_or("");
        if !workspace_ids.contains(id) {
            continue;
        }
        checked_members += 1;
        let name = pkg["name"].as_str().unwrap_or("");
        let dep_names: BTreeSet<&str> =
            pkg["dependencies"].as_array().into_iter().flatten().filter_map(|d| d["name"].as_str()).collect();
        if !matches!(name, "skryb-app" | "skryb-host") {
            assert!(!dep_names.contains("skryb-app"), "workspace crate {name} must not depend on skryb-app");
        }
        // OpenVINO's asks it how to say an error of Windows in plain words.
        if !matches!(name, "skryb-app" | "skryb-cli" | "skryb-core" | "skryb-desktop" | "skryb-openvino") {
            assert!(
                !dep_names.contains("skryb-core"),
                "standalone workspace crate {name} must not depend on skryb-core (deps: {dep_names:?})"
            );
        }
        if name == "skryb-core" {
            assert!(!dep_names.contains("skryb-desktop"), "skryb-core must not depend on skryb-desktop");
        }
    }
    assert!(checked_members >= 16, "expected at least 16 workspace crates, checked {checked_members}");

    // 4. Native GPU engine DLL sources must keep zero mutable global/static state.
    for sample in [
        "float* room(size_t n) {\n    static float* kept = nullptr;\n    return kept;\n}",
        "void f() {\n    static const char* last = nullptr;\n}",
        "namespace {\nvoid run() {}\nstd::vector<void*> blocks;\n}",
        "static int calls = 0;",
        "const int* mutable_ptr = nullptr;",
        "int x = compute();",
        "S global_s{1};",
        "std::vector<int> buf(64);",
        "extern \"C\" {\nbool busy = false;\n}",
    ] {
        let wrapped = format!("#include <vector>\nconstexpr int kRows = 8;\n{sample}\nint next() {{ return 1; }}");
        assert!(
            !find_dll_global_variables(&wrapped).is_empty(),
            "mutable global scanner failed to catch synthetic sample: {sample}"
        );
    }
    // Char literal containing `"` and truly immutable const declarations must pass cleanly.
    let benign = r#"
        static constexpr int kLimit = 16;
        static const char* const kNames[] = {"a"};
        const char kQuote = '"';
        int next(int a, int b) { return a + b; }
    "#;
    assert!(
        find_dll_global_variables(benign).is_empty(),
        "mutable global scanner raised false positive: {:?}",
        find_dll_global_variables(benign)
    );

    for engine_dir in ["engine", "parakeet", "diar"] {
        let dir = root.join("native").join(engine_dir);
        let mut sources: Vec<PathBuf> = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.extension().and_then(|e| e.to_str()).is_some_and(|ext| ext == "h" || ext == "hpp" || ext == "hip")
            })
            .collect();
        sources.sort();
        assert!(!sources.is_empty(), "expected native sources in {}", dir.display());
        for source in sources {
            let globals = find_dll_global_variables(&read_text(&source));
            assert!(globals.is_empty(), "{} defines mutable DLL-wide variables: {globals:?}", source.display());
        }
    }

    // 5. Verify NOTICE, crates/*/THIRD-PARTY.txt, and native/ notices contain no forbidden copyleft licences.
    let mut third_party_files = vec![root.join("NOTICE")];
    for entry in fs::read_dir(root.join("crates")).unwrap().flatten() {
        let candidate = entry.path().join("THIRD-PARTY.txt");
        if candidate.is_file() {
            third_party_files.push(candidate);
        }
    }
    let native_root = root.join("native");
    let mut native_files = Vec::new();
    collect_files_recursive(&native_root, &mut native_files);
    for file in native_files {
        let rel = file.strip_prefix(&native_root).unwrap();
        if rel.components().any(|c| c.as_os_str().eq_ignore_ascii_case("build")) {
            continue;
        }
        let lower = file.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
        if lower.starts_with("license")
            || lower.starts_with("licence")
            || lower.starts_with("notice")
            || lower.starts_with("copying")
            || lower.starts_with("third-party")
        {
            third_party_files.push(file);
        }
    }
    assert!(third_party_files.len() >= 4, "expected NOTICE plus at least 3 crates/*/THIRD-PARTY.txt files");
    for file in third_party_files {
        let text = read_text(&file);
        if let Some(hit) = contains_forbidden_copyleft_word(&text) {
            panic!("forbidden copyleft token {hit:?} found in {}", file.display());
        }
    }
}

/// What a format string says: its characters, and nothing for each value.
fn parts_of_format(literal: &str) -> Vec<Option<char>> {
    let (mut parts, mut chars) = (Vec::new(), literal.chars().peekable());
    while let Some(next) = chars.next() {
        match next {
            '{' | '}' if chars.peek() == Some(&next) => parts.push(chars.next()),
            '{' => {
                chars.by_ref().find(|&one| one == '}');
                parts.push(None);
            }
            _ => parts.push(Some(next)),
        }
    }
    parts
}

/// Whether a line of that format can have `words` in it, with more than a third of them from the format itself.
/// `…` in them stands for a value, or the end of one.
fn can_say(format: &[Option<char>], words: &str) -> bool {
    // For each place in the format that the words may have got to, how many characters of its own it has given them.
    let mut reached: BTreeMap<usize, usize> = (0..format.len()).map(|at| (at, 0)).collect();
    for next in words.chars() {
        let mut now = BTreeMap::new();
        let mut reach = |at: usize, own: usize| {
            let most: &mut usize = now.entry(at).or_default();
            *most = own.max(*most);
        };
        for (at, own) in reached {
            match format.get(at) {
                Some(Some(letter)) if *letter == next => reach(at + 1, own + 1),
                Some(None) => {
                    if next != '…' {
                        reach(at, own);
                    }
                    reach(at + 1, own);
                }
                _ => {}
            }
        }
        reached = now;
    }
    reached.into_values().max().is_some_and(|own| own * 3 > words.chars().count())
}

/// The string that `code` begins with, as the program has it.
fn leading_string(code: &str) -> Option<String> {
    let (mut said, mut chars) = (String::new(), code.trim_start().strip_prefix('"')?.chars().peekable());
    while let Some(next) = chars.next() {
        match next {
            '"' => return Some(said),
            '\\' => match chars.next()? {
                '\r' | '\n' => while chars.next_if(|one| one.is_whitespace()).is_some() {},
                'n' => said.push('\n'),
                other => said.push(other),
            },
            _ => said.push(next),
        }
    }
    None
}

/// Every line the program writes into its log, as a format.
fn formats_of_the_log(root: &Path) -> Vec<Vec<Option<char>>> {
    let mut formats = Vec::new();
    let mut sources = Vec::new();
    for of_crate in fs::read_dir(root.join("crates")).unwrap().flatten() {
        collect_files_recursive(&of_crate.path().join("src"), &mut sources);
    }
    for source in sources.iter().filter(|source| source.extension().is_some_and(|kind| kind == "rs")) {
        let code = read_text(source);
        for level in ["debug!(", "info!(", "warn!(", "error!("] {
            for (at, _) in code.match_indices(level) {
                let Some(said) = leading_string(&code[at + level.len()..]) else { continue };
                // A text that is shown as well is made before.
                let made_before = said.strip_prefix('{').and_then(|name| name.strip_suffix('}')).and_then(|name| {
                    let (_, made) = code.split_once(&format!("let {name} = format!("))?;
                    leading_string(made)
                });
                formats.push(parts_of_format(&made_before.unwrap_or(said)));
            }
        }
    }
    formats
}

#[test]
fn the_walk_waits_only_for_what_the_log_says() {
    let root = repo_root();
    let formats = formats_of_the_log(&root);
    let (mut awaited, mut parts) = (0, Vec::new());
    collect_files_recursive(&root.join("tests").join("walk"), &mut parts);
    for part in parts.iter().filter(|part| part.extension().is_some_and(|kind| kind == "py")) {
        let code = read_text(part);
        for words in code.lines().filter_map(|line| line.strip_prefix("LOG_")?.split_once(" = ")) {
            let words = leading_string(words.1).unwrap();
            assert!(formats.iter().any(|format| can_say(format, &words)), "Skryb's log never says “{words}”");
            if let Some((model, engine)) = words.split_once(" is ready after …s, run by ") {
                assert!(Model::find(model).is_some(), "{words}");
                assert!(Engine::from_name(engine.trim_end_matches('.')).is_some(), "{words}");
            }
            awaited += 1;
        }
        for unchecked in ["wait_for_log(\"", "wait_for_log(f\"", "is_in(line, \""] {
            assert!(!code.contains(unchecked), "{} waits for a text that isn't among the LOG_ ones", part.display());
        }
    }
    assert!(awaited >= 10, "found only {awaited}");
}

#[test]
fn a_line_of_the_log_is_known_by_what_its_format_says() {
    let can = |format, words| can_say(&parts_of_format(format), words);
    assert!(can("{} is ready after {seconds:.2}s, run by {}.", "phonon is ready after …s, run by cpu_parakeet."));
    assert!(can("Put the {} hook back {reason} ({} so far)", "Put the keyboard hook back after missed input"));
    assert!(!can("{} is ready after {seconds:.2}s.", "phonon is ready after …s, run by cpu_parakeet."));
    assert!(!can("{error}", "Recording cancelled."), "anything can be in a value");
    assert!(!can("Recording stopped.", "Recording cancelled."));
}

#[test]
fn skryb_and_its_window_have_the_same_version() {
    let here = env!("CARGO_PKG_VERSION");
    for (file, line) in [
        ("ui/package.json", format!("  \"version\": \"{here}\",\n")),
        ("ui/src-tauri/tauri.conf.json", format!("  \"version\": \"{here}\",\n")),
        ("ui/src-tauri/Cargo.toml", format!("name = \"skryb-ui\"\nversion = \"{here}\"\n")),
    ] {
        assert!(read_text(&repo_root().join(file)).replace("\r\n", "\n").contains(&line), "{file} isn't {here}");
    }
}

#[test]
fn the_installer_brings_every_engine_and_deletes_by_name_what_the_program_does() {
    let root = repo_root();
    let build_ps1_path = root.join("scripts/build_installer.ps1");
    let build_ps1 = read_text(&build_ps1_path);
    for dll in REQUIRED_NATIVE_DLLS {
        assert!(build_ps1.contains(&format!("\"{dll}\"")), "scripts/build_installer.ps1 missing native DLL {dll}");
    }

    let iss = read_text(&root.join("installer/Skryb.iss"));
    // Windows lists Skryb by it, and setup finds the Skryb that is there. With another one there would be two.
    assert!(iss.contains("AppId={{9187E2EA-14AD-4006-88AB-4E230B8FF89C}"));
    let python = PYTHON_UP_TO_035.map(|name| format!("{PROGRAMS}\\{name}"));
    for (define, names) in [("LeftUpTo035", LEFT_BY_SETUPS_UP_TO_035.join(",")), ("PythonUpTo035", python.join(","))] {
        assert!(iss.contains(&format!("#define {define} \"{names}\"")), "installer/Skryb.iss: {define}");
    }

    // The licences it lets through.
    let escaped_ps1 = build_ps1_path.display().to_string().replace('\'', "''");
    let ps_cmd = format!(
        "$ErrorActionPreference='Stop'; \
        $t=$null; $e=$null; \
        $ast=[System.Management.Automation.Language.Parser]::ParseFile('{escaped_ps1}',[ref]$t,[ref]$e); \
        if($e.Count -gt 0){{ $e|Out-String|Write-Error; exit 1 }}; \
        $funcs=$ast.FindAll({{ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] }}, $true); \
        foreach($fn in $funcs){{ if($fn.Name -in @('Get-SpdxTokens','Parse-SpdxOr','Parse-SpdxAnd','Parse-SpdxSlash','Parse-SpdxAtom','Test-AllowedLicenseExpression')){{ Invoke-Expression $fn.Extent.Text }} }}; \
        $AllowedLicenses=[System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase); \
        foreach($id in @('MIT','Apache-2.0','BSD-3-Clause','Unicode-3.0')){{ [void]$AllowedLicenses.Add($id) }}; \
        $AllowedSpdxExceptions=[System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase); \
        foreach($ex in @('LLVM-exception','Unicode-3.0')){{ [void]$AllowedSpdxExceptions.Add($ex) }}; \
        if(Test-AllowedLicenseExpression 'MIT/Apache-2.0 AND GPL-3.0'){{ throw 'SPDX precedence bug' }}; \
        if(Test-AllowedLicenseExpression 'Apache-2.0 WITH Unknown-exception'){{ throw 'unknown WITH exception accepted' }}; \
        if(Test-AllowedLicenseExpression 'MPL-2.0'){{ throw 'MPL-2.0 accepted without -AllowMpl2' }}; \
        if(-not (Test-AllowedLicenseExpression 'MPL-2.0' -AllowMpl2)){{ throw 'MPL-2.0 rejected with -AllowMpl2' }}; \
        if(-not (Test-AllowedLicenseExpression 'Apache-2.0 WITH LLVM-exception')){{ throw 'LLVM-exception rejected' }}"
    );
    let parse_result = Command::new("pwsh")
        .args(["-NoProfile", "-Command", &ps_cmd])
        .output()
        .or_else(|_| Command::new("powershell.exe").args(["-NoProfile", "-Command", &ps_cmd]).output())
        .expect("pwsh or powershell.exe must be available to validate scripts/build_installer.ps1");
    assert!(
        parse_result.status.success(),
        "PowerShell validation failed for scripts/build_installer.ps1:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&parse_result.stdout),
        String::from_utf8_lossy(&parse_result.stderr)
    );
}
