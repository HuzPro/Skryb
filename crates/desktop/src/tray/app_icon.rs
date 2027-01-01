//! Repaints the installed app's multi-size `.ico` in the chosen colourway.

use std::fs;
use std::io;
use std::path::Path;
use std::sync::{Mutex, PoisonError};

use log::info;
use windows::Win32::Storage::FileSystem::{MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH, MoveFileExW};
use windows::Win32::UI::Shell::{SHCNE_ASSOCCHANGED, SHCNF_IDLIST, SHChangeNotify};
use windows::core::PCWSTR;

use crate::win::wide;

/// Standard Windows icon sizes written into `skryb.ico`, each rendered crisply on its own grid.
pub const ICO_SIZES: [u32; 8] = [16, 20, 24, 32, 40, 48, 64, 256];

type Rgb = (u8, u8, u8);
type Gradient = (Rgb, Rgb);

const GRID: f32 = 256.0;
const MIDDLE: f32 = GRID / 2.0;
const TILE_RADIUS: f32 = 58.0;
const BARS: [(f32, f32); 3] = [(56.0, 40.0), (86.0, 72.0), (116.0, 108.0)];
const BAR_WIDTH: f32 = 18.0;
const CARET_CENTRE: f32 = 176.0;
const CARET_TOP: f32 = 58.0;
const CARET_HEIGHT: f32 = 140.0;
const CARET_STEM: f32 = 18.0;
const CARET_SERIF: f32 = 48.0;
const CARET_CAP: f32 = 14.0;
const SUPERSAMPLE: u32 = 4;

const EMERALD: Gradient = ((52, 211, 153), (4, 120, 87));
const TERRACOTTA: Gradient = ((240, 148, 108), (165, 62, 24));
const INK: Gradient = ((96, 165, 250), (29, 78, 216));
const PLUM: Gradient = ((224, 154, 210), (126, 48, 112));
const GRAPHITE: Gradient = ((161, 161, 170), (63, 63, 70));

static PAINTING: Mutex<()> = Mutex::new(());

fn gradient_for(colourway: &str) -> Option<Gradient> {
    match colourway.to_ascii_lowercase().as_str() {
        "green" | "emerald" => Some(EMERALD),
        "terracotta" => Some(TERRACOTTA),
        "ink" => Some(INK),
        "plum" => Some(PLUM),
        "graphite" => Some(GRAPHITE),
        _ => None,
    }
}

/// Multi-size Windows `.ico` bytes for `colourway` (unknown colourways fall back to green).
pub fn app_icon_bytes(colourway: &str) -> Vec<u8> {
    let gradient = gradient_for(colourway).unwrap_or(EMERALD);
    encode_ico(&ICO_SIZES, gradient)
}

/// Repaints `path` atomically for `(theme, colourway, appearance)` and notifies Explorer via
/// `SHChangeNotify` if the file changed. Returns `Ok(true)` when rewritten, `Ok(false)` when unchanged.
pub fn repaint_app_icon(path: &Path, theme: &str, colourway: &str, appearance: &str) -> io::Result<bool> {
    repaint_app_icon_with_notify(path, theme, colourway, appearance, tell_shell_icons_changed)
}

fn repaint_app_icon_with_notify(
    path: &Path,
    theme: &str,
    colourway: &str,
    _appearance: &str,
    notify_shell: impl FnOnce(),
) -> io::Result<bool> {
    let _guard = PAINTING.lock().unwrap_or_else(PoisonError::into_inner);
    let chosen = if gradient_for(colourway).is_some() {
        colourway
    } else if gradient_for(theme).is_some() {
        theme
    } else {
        "green"
    };
    let data = app_icon_bytes(chosen);
    if path.is_file() && fs::read(path).is_ok_and(|existing| existing == data) {
        return Ok(false);
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let staged = staged_path(path);
    fs::write(&staged, &data)?;
    replace_atomically(&staged, path)?;
    notify_shell();
    info!("Painted the app icon {chosen}.");
    Ok(true)
}

fn staged_path(path: &Path) -> std::path::PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".tmp");
    path.with_file_name(name)
}

fn replace_atomically(staged: &Path, destination: &Path) -> io::Result<()> {
    let src = wide(&staged.to_string_lossy());
    let dst = wide(&destination.to_string_lossy());
    // SAFETY: both paths are NUL-terminated UTF-16 strings.
    let res = unsafe {
        MoveFileExW(PCWSTR(src.as_ptr()), PCWSTR(dst.as_ptr()), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)
    };
    if let Err(err) = res {
        let _ = fs::remove_file(staged);
        return Err(io::Error::from(err));
    }
    Ok(())
}

fn tell_shell_icons_changed() {
    // SAFETY: standard shell notification to flush cached shortcut icons.
    unsafe { SHChangeNotify(SHCNE_ASSOCCHANGED, SHCNF_IDLIST, None, None) };
}

fn encode_ico(sizes: &[u32], gradient: Gradient) -> Vec<u8> {
    let images: Vec<(u32, Vec<u8>)> = sizes.iter().map(|&size| (size, encode_dib_entry(size, gradient))).collect();
    let count = images.len() as u16;
    let header_len = 6 + 16 * images.len();
    let total_len = header_len + images.iter().map(|(_, data)| data.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total_len);

    // ICONDIR
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());

    // ICONDIRENTRY table
    let mut offset = header_len as u32;
    for (size, data) in &images {
        let dim = if *size >= 256 { 0u8 } else { *size as u8 };
        out.push(dim);
        out.push(dim);
        out.push(0); // color count
        out.push(0); // reserved
        out.extend_from_slice(&1u16.to_le_bytes()); // planes
        out.extend_from_slice(&32u16.to_le_bytes()); // bit count
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        offset += data.len() as u32;
    }

    for (_, data) in images {
        out.extend_from_slice(&data);
    }
    out
}

fn encode_dib_entry(size: u32, gradient: Gradient) -> Vec<u8> {
    let rgba = render_mark_rgba(size, gradient);
    let and_stride = size.div_ceil(32) * 4;
    let xor_bytes = size * size * 4;
    let and_bytes = and_stride * size;
    let mut out = Vec::with_capacity(40 + (xor_bytes + and_bytes) as usize);

    // BITMAPINFOHEADER (height is doubled to account for XOR + AND masks in ICO format)
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(size as i32).to_le_bytes());
    out.extend_from_slice(&((size * 2) as i32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
    out.extend_from_slice(&(xor_bytes + and_bytes).to_le_bytes());
    out.extend_from_slice(&[0u8; 16]);

    // XOR bitmap: bottom-up BGRA rows
    for y in (0..size).rev() {
        for x in 0..size {
            let idx = ((y * size + x) * 4) as usize;
            out.push(rgba[idx + 2]); // B
            out.push(rgba[idx + 1]); // G
            out.push(rgba[idx]); // R
            out.push(rgba[idx + 3]); // A
        }
    }

    // AND mask: bottom-up 1bpp rows, bit = 1 where pixel is fully transparent
    for y in (0..size).rev() {
        let mut row = vec![0u8; and_stride as usize];
        for x in 0..size {
            let alpha = rgba[((y * size + x) * 4 + 3) as usize];
            if alpha == 0 {
                row[(x / 8) as usize] |= 0x80 >> (x % 8);
            }
        }
        out.extend_from_slice(&row);
    }

    out
}

/// Renders the Skryb squircle tile + three sound bars + I-beam caret at `size x size` RGBA.
pub fn render_mark_rgba(size: u32, gradient: Gradient) -> Vec<u8> {
    let mut out = vec![0u8; (size * size * 4) as usize];
    let samples = (SUPERSAMPLE * SUPERSAMPLE) as f32;
    let inv_sub = 1.0 / SUPERSAMPLE as f32;
    let scale = GRID / size as f32;
    let ((lr, lg, lb), (dr, dg, db)) = gradient;
    let (lr, lg, lb) = (f32::from(lr), f32::from(lg), f32::from(lb));
    let (dr, dg, db) = (f32::from(dr), f32::from(dg), f32::from(db));

    for py in 0..size {
        for px in 0..size {
            let (mut r_acc, mut g_acc, mut b_acc, mut a_acc) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for sy in 0..SUPERSAMPLE {
                let gy = (py as f32 + (sy as f32 + 0.5) * inv_sub) * scale;
                for sx in 0..SUPERSAMPLE {
                    let gx = (px as f32 + (sx as f32 + 0.5) * inv_sub) * scale;
                    if !inside_rounded_rect(gx, gy, 0.0, 0.0, GRID, GRID, TILE_RADIUS) {
                        continue;
                    }
                    a_acc += 1.0;
                    if inside_mark(gx, gy) {
                        r_acc += 255.0;
                        g_acc += 255.0;
                        b_acc += 255.0;
                    } else {
                        let t = ((gx + gy) / (2.0 * GRID)).clamp(0.0, 1.0);
                        r_acc += lr + (dr - lr) * t;
                        g_acc += lg + (dg - lg) * t;
                        b_acc += lb + (db - lb) * t;
                    }
                }
            }
            let idx = ((py * size + px) * 4) as usize;
            if a_acc > 0.0 {
                out[idx] = (r_acc / a_acc).round().clamp(0.0, 255.0) as u8;
                out[idx + 1] = (g_acc / a_acc).round().clamp(0.0, 255.0) as u8;
                out[idx + 2] = (b_acc / a_acc).round().clamp(0.0, 255.0) as u8;
                out[idx + 3] = (a_acc / samples * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

fn inside_mark(x: f32, y: f32) -> bool {
    for (left, height) in BARS {
        let top = MIDDLE - height / 2.0;
        if inside_rounded_rect(x, y, left, top, left + BAR_WIDTH, top + height, BAR_WIDTH / 2.0) {
            return true;
        }
    }
    let left = CARET_CENTRE - CARET_SERIF / 2.0;
    let right = CARET_CENTRE + CARET_SERIF / 2.0;
    let stem_left = CARET_CENTRE - CARET_STEM / 2.0;
    let stem_right = CARET_CENTRE + CARET_STEM / 2.0;
    let top = CARET_TOP;
    let bottom = CARET_TOP + CARET_HEIGHT;
    let in_top_cap = x >= left && x <= right && y >= top && y <= top + CARET_CAP;
    let in_bottom_cap = x >= left && x <= right && y >= bottom - CARET_CAP && y <= bottom;
    let in_stem = x >= stem_left && x <= stem_right && y >= top + CARET_CAP && y <= bottom - CARET_CAP;
    in_top_cap || in_bottom_cap || in_stem
}

fn inside_rounded_rect(x: f32, y: f32, x0: f32, y0: f32, x1: f32, y1: f32, r: f32) -> bool {
    let cx = (x0 + x1) * 0.5;
    let cy = (y0 + y1) * 0.5;
    let hx = (x1 - x0) * 0.5 - r;
    let hy = (y1 - y0) * 0.5 - r;
    let dx = (x - cx).abs() - hx;
    let dy = (y - cy).abs() - hy;
    let outside = dx.max(0.0).hypot(dy.max(0.0));
    let inside = dx.max(dy).min(0.0);
    outside + inside <= r
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    #[test]
    fn app_icon_writes_valid_multisize_ico_atomically_and_skips_unchanged_repaint() {
        let dir = std::env::temp_dir().join(format!("skryb-app-icon-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let icon_path = dir.join("skryb.ico");
        let notifies = AtomicUsize::new(0);

        let changed = repaint_app_icon_with_notify(&icon_path, "default", "terracotta", "dark", || {
            notifies.fetch_add(1, Ordering::SeqCst);
        })
        .expect("painted");
        assert!(changed);
        assert_eq!(notifies.load(Ordering::SeqCst), 1);
        assert!(!staged_path(&icon_path).exists());

        let bytes = fs::read(&icon_path).expect("ico bytes");
        assert_eq!(u16::from_le_bytes([bytes[0], bytes[1]]), 0);
        assert_eq!(u16::from_le_bytes([bytes[2], bytes[3]]), 1);
        assert_eq!(u16::from_le_bytes([bytes[4], bytes[5]]), ICO_SIZES.len() as u16);
        let dims: Vec<u32> = (0..ICO_SIZES.len())
            .map(|i| {
                let d = bytes[6 + i * 16];
                if d == 0 { 256 } else { u32::from(d) }
            })
            .collect();
        assert_eq!(dims, ICO_SIZES);

        // Second paint with same colourway is a no-op (no rewrite, no shell notify).
        let changed_again = repaint_app_icon_with_notify(&icon_path, "default", "terracotta", "dark", || {
            notifies.fetch_add(1, Ordering::SeqCst);
        })
        .expect("checked");
        assert!(!changed_again);
        assert_eq!(notifies.load(Ordering::SeqCst), 1);

        // Different colourway produces distinct bytes and re-notifies.
        let changed_ink = repaint_app_icon_with_notify(&icon_path, "default", "ink", "light", || {
            notifies.fetch_add(1, Ordering::SeqCst);
        })
        .expect("repainted");
        assert!(changed_ink);
        assert_eq!(notifies.load(Ordering::SeqCst), 2);
        assert_ne!(fs::read(&icon_path).expect("ink bytes"), bytes);

        // Unknown colourway falls back to green.
        assert_eq!(app_icon_bytes("unknown-colourway"), app_icon_bytes("green"));

        let _ = fs::remove_dir_all(&dir);
    }
}
