//! The tray icon in each state, drawn beforehand for a dark and a light taskbar.
//!
//! `tray.icons` holds, for each picture in turn: how many frames, colours and different columns of
//! pixels it has; the colours; each column from top to bottom as runs of one colour (length less one
//! in 5 bits, colour in 11); and for each frame the 32 columns it is made of. Most frames share most
//! columns, which is why this is a seventh of the pixels.

use skryb_core::state::AppState;
use windows::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CreateBitmap, CreateDIBSection, DIB_RGB_COLORS, DeleteObject,
};
use windows::Win32::System::Registry::HKEY_CURRENT_USER;
use windows::Win32::UI::WindowsAndMessaging::{CreateIconIndirect, DestroyIcon, HICON, ICONINFO};

use crate::win::registry_number;

pub(super) const FRAME_MS: u32 = 80;
const SIZE: usize = 32;
const STATES: [AppState; 5] =
    [AppState::Loading, AppState::Idle, AppState::Recording, AppState::Transcribing, AppState::Error];
const PERSONALIZE: &str = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize";
/// Recording-red dot colours matching the light and dark tray palettes.
const BADGE_LIGHT: u32 = 0xFFD6_3A3A;
const BADGE_DARK: u32 = 0xFFFF_5959;

/// Rows from the top, one 0xAARRGGBB pixel after another.
type Frame = [u32; SIZE * SIZE];

/// The icon's frames for `state`, on the taskbar as it is coloured now.
#[allow(dead_code)]
pub(super) fn load(state: AppState) -> Vec<Icon> {
    load_for(state, false)
}

/// The icon's frames for `state`, with an optional bottom-right meeting recording dot.
pub(super) fn load_for(state: AppState, meeting: bool) -> Vec<Icon> {
    frames_for(taskbar_is_light(), state, meeting).iter().filter_map(Icon::new).collect()
}

/// The taskbar and tray follow the system switch, not the one for apps. Without one they are light.
fn taskbar_is_light() -> bool {
    registry_number(HKEY_CURRENT_USER, PERSONALIZE, "SystemUsesLightTheme").is_none_or(|light| light != 0)
}

fn frames(is_light: bool, state: AppState) -> Vec<Frame> {
    let place = STATES.iter().position(|known| *known == state).unwrap_or(0) + if is_light { STATES.len() } else { 0 };
    let mut packed = Packed(include_bytes!("tray.icons"));
    for _ in 0..place {
        picture(&mut packed);
    }
    picture(&mut packed)
}

fn frames_for(is_light: bool, state: AppState, meeting: bool) -> Vec<Frame> {
    let mut out = frames(is_light, state);
    if meeting {
        let dot = if is_light { BADGE_LIGHT } else { BADGE_DARK };
        for frame in &mut out {
            overlay_meeting_badge(frame, dot);
        }
    }
    out
}

/// Punches a transparent halo and draws a recording-red dot in the bottom-right corner.
fn overlay_meeting_badge(frame: &mut Frame, dot_colour: u32) {
    // At 32x32: diameter = round(32 * 0.42) = 13, ring = max(1, 32 / 16) = 2 -> box (19..=31, 19..=31).
    let centre = 25.0f32;
    let outer_r = 6.5f32;
    let inner_r = 4.5f32;
    let dot_r = (dot_colour >> 16) & 0xFF;
    let dot_g = (dot_colour >> 8) & 0xFF;
    let dot_b = dot_colour & 0xFF;

    for y in 18..SIZE {
        for x in 18..SIZE {
            let dist = (x as f32 - centre).hypot(y as f32 - centre);
            if dist <= inner_r - 0.5 {
                frame[y * SIZE + x] = dot_colour;
            } else if dist < inner_r + 0.5 {
                let alpha = ((inner_r + 0.5 - dist) * 255.0).round().clamp(0.0, 255.0) as u32;
                frame[y * SIZE + x] = (alpha << 24) | (dot_r << 16) | (dot_g << 8) | dot_b;
            } else if dist <= outer_r {
                frame[y * SIZE + x] = 0;
            }
        }
    }
}

fn picture(packed: &mut Packed) -> Vec<Frame> {
    let [frames, colours, columns] = [(); 3].map(|()| usize::from(packed.short()));
    let colours: Vec<u32> = (0..colours).map(|_| packed.long()).collect();
    let columns: Vec<[u32; SIZE]> = (0..columns)
        .map(|_| {
            let mut column = [0; SIZE];
            let mut filled = 0;
            while filled < SIZE {
                let run = usize::from(packed.short());
                let end = filled + (run >> 11) + 1;
                column[filled..end].fill(colours[run & 0x7FF]);
                filled = end;
            }
            column
        })
        .collect();
    (0..frames)
        .map(|_| {
            let mut frame = [0; SIZE * SIZE];
            for x in 0..SIZE {
                let column = &columns[usize::from(packed.short())];
                for (y, colour) in column.iter().enumerate() {
                    frame[y * SIZE + x] = *colour;
                }
            }
            frame
        })
        .collect()
}

struct Packed(&'static [u8]);

impl Packed {
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let (taken, rest) = self.0.split_first_chunk().expect("tray.icons is whole");
        self.0 = rest;
        *taken
    }
    fn short(&mut self) -> u16 {
        u16::from_le_bytes(self.take())
    }
    fn long(&mut self) -> u32 {
        u32::from_le_bytes(self.take())
    }
}

pub(super) struct Icon(HICON);

impl Icon {
    fn new(frame: &Frame) -> Option<Self> {
        let size = SIZE as i32;
        let header = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: size,
                // Negative: the rows start at the top.
                biHeight: -size,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bits = std::ptr::null_mut();
        // SAFETY: the bitmap Windows makes holds exactly one frame; both bitmaps are copied into the
        // icon and given up here.
        unsafe {
            let colour = CreateDIBSection(None, &header, DIB_RGB_COLORS, &mut bits, None, 0).ok()?;
            std::ptr::copy_nonoverlapping(frame.as_ptr(), bits.cast(), frame.len());
            let mask = CreateBitmap(size, size, 1, 1, None);
            let icon = CreateIconIndirect(&ICONINFO {
                fIcon: true.into(),
                hbmMask: mask,
                hbmColor: colour,
                ..Default::default()
            });
            let _ = DeleteObject(colour.into());
            let _ = DeleteObject(mask.into());
            icon.ok().map(Self)
        }
    }

    pub(super) fn handle(&self) -> HICON {
        self.0
    }
}

impl Drop for Icon {
    fn drop(&mut self) {
        // SAFETY: made by `new`, given up once.
        let _ = unsafe { DestroyIcon(self.0) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_packed_icons_are_the_original_ones_pixel_for_pixel() {
        let mut packed = Packed(include_bytes!("tray.icons"));
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        let mut frames = Vec::new();
        for _ in 0..2 * STATES.len() {
            let picture = picture(&mut packed);
            frames.push(picture.len());
            for byte in picture.iter().flatten().flat_map(|pixel| pixel.to_le_bytes()) {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
            }
        }
        assert_eq!(frames, [16, 1, 15, 16, 1, 16, 1, 15, 16, 1]);
        assert!(packed.0.is_empty());
        assert_eq!(hash, 0x32ba_96b5_d1c7_40a1);
    }

    #[test]
    fn a_light_taskbar_gets_its_own_icons() {
        for state in STATES {
            assert_ne!(frames(true, state), frames(false, state));
        }
    }

    #[test]
    fn meeting_badge_adds_recording_red_dot_in_bottom_right_corner() {
        for is_light in [true, false] {
            let expected_dot = if is_light { BADGE_LIGHT } else { BADGE_DARK };
            for state in STATES {
                let plain = frames_for(is_light, state, false);
                let badged = frames_for(is_light, state, true);
                assert_eq!(plain, frames(is_light, state));
                assert_ne!(badged, plain);
                assert_eq!(badged[0][25 * SIZE + 25], expected_dot);
                assert_eq!(badged[0][25 * SIZE + 19], 0);
            }
        }
    }
}
