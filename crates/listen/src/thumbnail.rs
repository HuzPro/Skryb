//! Video thumbnail extraction through the Windows Shell (`IShellItemImageFactory`),
//! scaled to at most 480 px on the long edge and saved atomically as RGB JPEG Q85.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use image::codecs::jpeg::JpegEncoder;
use image::{DynamicImage, RgbImage};
use log::info;
use windows::Win32::Foundation::SIZE;
use windows::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, DIB_RGB_COLORS, DeleteObject, GetDC, GetDIBits, HBITMAP, ReleaseDC,
};
use windows::Win32::Storage::FileSystem::{MOVEFILE_REPLACE_EXISTING, MoveFileExW};
use windows::Win32::System::Com::{COINIT_APARTMENTTHREADED, CoInitializeEx, CoUninitialize};
use windows::Win32::UI::Shell::{IShellItemImageFactory, SHCreateItemFromParsingName, SIIGBF_THUMBNAILONLY};
use windows::core::HSTRING;

use crate::error::{ListenError, Result};

pub const THUMBNAIL_JPG: &str = "thumbnail.jpg";
pub const LONG_EDGE: u32 = 480;
pub const JPEG_QUALITY: u8 = 85;

/// Save `source`'s picture as `thumbnail.jpg` inside `folder` (at most 480 px long edge, JPEG Q85).
///
/// Never returns an error: if the file has no thumbnail or saving fails, logs and returns `false`.
pub fn save_thumbnail(source: &Path, folder: &Path, grab: impl FnOnce(&Path, u32) -> Result<RgbImage>) -> bool {
    match write_thumbnail(source, folder, grab) {
        Ok(()) => true,
        Err(err) => {
            let name = source.file_name().map(|n| n.to_string_lossy()).unwrap_or_default();
            info!("No thumbnail for {name}: {err}");
            false
        }
    }
}

/// Save a thumbnail using the Windows Shell (`grab_shell_thumbnail`).
pub fn save_shell_thumbnail(source: &Path, folder: &Path) -> bool {
    save_thumbnail(source, folder, grab_shell_thumbnail)
}

fn write_thumbnail(source: &Path, folder: &Path, grab: impl FnOnce(&Path, u32) -> Result<RgbImage>) -> Result<()> {
    let image = grab(source, LONG_EDGE)?;
    let resized = if image.width() > LONG_EDGE || image.height() > LONG_EDGE {
        DynamicImage::ImageRgb8(image).thumbnail(LONG_EDGE, LONG_EDGE).to_rgb8()
    } else {
        image
    };
    let partial = folder.join(format!("{THUMBNAIL_JPG}.tmp"));
    let encode_res: Result<()> = (|| {
        let mut file = BufWriter::new(File::create(&partial)?);
        let encoder = JpegEncoder::new_with_quality(&mut file, JPEG_QUALITY);
        DynamicImage::ImageRgb8(resized)
            .write_with_encoder(encoder)
            .map_err(|e| ListenError::Runtime(format!("Could not encode JPEG thumbnail: {e}")))?;
        file.flush()?;
        Ok(())
    })();
    if let Err(err) = encode_res {
        let _ = fs::remove_file(&partial);
        return Err(err);
    }
    let target = folder.join(THUMBNAIL_JPG);
    // SAFETY: atomic replace on Windows even when destination already exists.
    unsafe {
        MoveFileExW(&HSTRING::from(partial.as_path()), &HSTRING::from(target.as_path()), MOVEFILE_REPLACE_EXISTING)
    }
    .map_err(|e| {
        let _ = fs::remove_file(&partial);
        ListenError::Runtime(format!("Could not place thumbnail: {e}"))
    })?;
    Ok(())
}

/// Ask Windows Explorer's Shell for `path`'s own thumbnail (never a generic file-type icon).
pub fn grab_shell_thumbnail(path: &Path, size: u32) -> Result<RgbImage> {
    // SAFETY: STA COM guard for Windows Shell calls, balanced on drop.
    let com_hr = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
    let _guard = StaGuard(com_hr.is_ok());

    // SAFETY: SHCreateItemFromParsingName + IShellItemImageFactory::GetImage(SIIGBF_THUMBNAILONLY).
    let bitmap = unsafe {
        let factory: IShellItemImageFactory = SHCreateItemFromParsingName(&HSTRING::from(path), None)
            .map_err(|e| ListenError::Runtime(format!("Shell item lookup failed: {e}")))?;
        factory
            .GetImage(SIZE { cx: size as i32, cy: size as i32 }, SIIGBF_THUMBNAILONLY)
            .map_err(|e| ListenError::Runtime(format!("No shell thumbnail available: {e}")))?
    };
    let _bmp_guard = BitmapGuard(bitmap);
    bitmap_to_rgb(bitmap)
}

struct StaGuard(bool);
impl Drop for StaGuard {
    fn drop(&mut self) {
        if self.0 {
            // SAFETY: balanced with CoInitializeEx.
            unsafe { CoUninitialize() };
        }
    }
}

struct BitmapGuard(HBITMAP);
impl Drop for BitmapGuard {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: frees the HBITMAP returned by IShellItemImageFactory::GetImage.
            let _ = unsafe { DeleteObject(self.0.into()) };
        }
    }
}

#[repr(C)]
struct BitmapInfoWithMasks {
    header: BITMAPINFOHEADER,
    // Reserve 3 DWORD colour masks for BI_BITFIELDS bitmaps returned by GetDIBits.
    masks: [u32; 3],
}

fn bitmap_to_rgb(bitmap: HBITMAP) -> Result<RgbImage> {
    const MAX_THUMB_DIM: u32 = 16_384;
    // SAFETY: acquires desktop DC, reads DIB header and top-down 32-bit BGRX pixels, releases DC.
    unsafe {
        let screen = GetDC(None);
        if screen.is_invalid() {
            return Err(ListenError::Runtime("Windows didn't give a device context for the thumbnail.".into()));
        }
        let result = (|| {
            let mut info = BitmapInfoWithMasks {
                header: BITMAPINFOHEADER { biSize: size_of::<BITMAPINFOHEADER>() as u32, ..Default::default() },
                masks: [0; 3],
            };
            if GetDIBits(screen, bitmap, 0, 0, None, (&raw mut info).cast::<BITMAPINFO>(), DIB_RGB_COLORS) == 0 {
                return Err(ListenError::Runtime("Windows didn't say how big the thumbnail is.".into()));
            }
            let width = info.header.biWidth.unsigned_abs();
            let height = info.header.biHeight.unsigned_abs();
            if width == 0 || height == 0 || width > MAX_THUMB_DIM || height > MAX_THUMB_DIM {
                return Err(ListenError::Runtime("Windows returned an empty or oversized thumbnail.".into()));
            }
            let height_i32 =
                i32::try_from(height).map_err(|_| ListenError::Runtime("Thumbnail dimensions overflowed.".into()))?;
            let bgrx_len = (width as usize)
                .checked_mul(height as usize)
                .and_then(|px| px.checked_mul(4))
                .ok_or_else(|| ListenError::Runtime("Thumbnail buffer size overflowed.".into()))?;
            let rgb_len = (width as usize)
                .checked_mul(height as usize)
                .and_then(|px| px.checked_mul(3))
                .ok_or_else(|| ListenError::Runtime("Thumbnail buffer size overflowed.".into()))?;
            info.header.biHeight = -height_i32;
            info.header.biBitCount = 32;
            info.header.biCompression = BI_RGB.0;
            info.header.biSizeImage = 0;
            let mut bgrx = vec![0u8; bgrx_len];
            let lines = GetDIBits(
                screen,
                bitmap,
                0,
                height,
                Some(bgrx.as_mut_ptr().cast()),
                (&raw mut info).cast::<BITMAPINFO>(),
                DIB_RGB_COLORS,
            );
            if lines != height_i32 {
                return Err(ListenError::Runtime("Windows didn't hand over the thumbnail's pixels.".into()));
            }
            let mut rgb = Vec::with_capacity(rgb_len);
            for pixel in bgrx.chunks_exact(4) {
                rgb.push(pixel[2]);
                rgb.push(pixel[1]);
                rgb.push(pixel[0]);
            }
            RgbImage::from_raw(width, height, rgb)
                .ok_or_else(|| ListenError::Runtime("Thumbnail dimensions didn't match pixels.".into()))
        })();
        let _ = ReleaseDC(None, screen);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn scratch_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "skryb-listen-thumb-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn thumbnail_scales_to_480_long_edge_and_writes_valid_jpeg_atomically() {
        let dir = scratch_dir("scale");
        let saved = save_thumbnail(Path::new("Weekly sync.mp4"), &dir, |_, _| {
            Ok(RgbImage::from_pixel(1920, 1080, Rgb([38, 104, 150])))
        });
        assert!(saved);
        let jpg_path = dir.join(THUMBNAIL_JPG);
        assert!(jpg_path.is_file());
        assert!(!dir.join(format!("{THUMBNAIL_JPG}.tmp")).exists());

        let bytes = fs::read(&jpg_path).unwrap();
        assert_eq!(&bytes[..2], &[0xFF, 0xD8]);
        let decoded = image::load_from_memory(&bytes).unwrap().to_rgb8();
        assert_eq!(decoded.dimensions(), (480, 270));
        let px = decoded.get_pixel(240, 135).0;
        assert!(
            (i32::from(px[0]) - 38).abs() < 10
                && (i32::from(px[1]) - 104).abs() < 10
                && (i32::from(px[2]) - 150).abs() < 10
        );
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn missing_thumbnail_writes_no_file_and_plain_wav_gets_no_generic_icon() {
        let dir = scratch_dir("none");
        let saved =
            save_thumbnail(Path::new("standup.mp3"), &dir, |_, _| Err(ListenError::Runtime("no picture".into())));
        assert!(!saved);
        assert!(!dir.join(THUMBNAIL_JPG).exists());

        // Plain audio file without embedded artwork: Shell with SIIGBF_THUMBNAILONLY must refuse generic icons.
        let wav = dir.join("plain.wav");
        fs::write(&wav, crate::playback::wav_header(16_000, 0)).unwrap();
        assert!(grab_shell_thumbnail(&wav, LONG_EDGE).is_err());
        let _ = fs::remove_dir_all(dir);
    }
}
