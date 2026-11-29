//! Portable FloatMap (PFM) HDR image loader.

use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

/// Errors returned when loading a PFM file.
#[derive(Debug, thiserror::Error)]
pub enum PfmError {
    /// I/O error.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    /// Invalid PFM header or syntax.
    #[error("invalid PFM format: {0}")]
    InvalidFormat(String),
}

/// Decoded PFM image data (top-to-bottom row-major `f32` pixels).
#[derive(Debug, Clone)]
pub struct PfmImage {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Channel count (1 for `Pf`, 3 for `PF`).
    pub channels: u32,
    /// Top-to-bottom float pixel data.
    pub data: Vec<f32>,
}

/// Load a PFM file from disk.
pub fn load_pfm(path: impl AsRef<Path>) -> Result<PfmImage, PfmError> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);

    let mut magic = String::new();
    reader.read_line(&mut magic)?;
    let channels = match magic.trim() {
        "PF" => 3_u32,
        "Pf" => 1_u32,
        other => {
            return Err(PfmError::InvalidFormat(format!("invalid magic '{other}'")));
        }
    };

    let mut dims = String::new();
    reader.read_line(&mut dims)?;
    let mut parts = dims.split_whitespace();
    let width: u32 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .filter(|&w| w > 0)
        .ok_or_else(|| PfmError::InvalidFormat("invalid width".to_owned()))?;
    let height: u32 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .filter(|&h| h > 0)
        .ok_or_else(|| PfmError::InvalidFormat("invalid height".to_owned()))?;

    let mut scale_line = String::new();
    reader.read_line(&mut scale_line)?;
    let scale: f32 = scale_line
        .trim()
        .parse()
        .map_err(|_| PfmError::InvalidFormat("invalid scale".to_owned()))?;
    let file_is_le = scale < 0.0;

    let nfloats = (width as usize) * (height as usize) * (channels as usize);
    let mut raw_bytes = vec![0_u8; nfloats * 4];
    reader.read_exact(&mut raw_bytes)?;

    let mut floats: Vec<f32> = raw_bytes
        .chunks_exact(4)
        .map(|chunk| {
            let arr = [chunk[0], chunk[1], chunk[2], chunk[3]];
            if file_is_le {
                f32::from_le_bytes(arr)
            } else {
                f32::from_be_bytes(arr)
            }
        })
        .collect();

    // PFM stores rows bottom-to-top; flip to top-to-bottom.
    let row_len = (width as usize) * (channels as usize);
    let h = height as usize;
    for y in 0..(h / 2) {
        let y2 = h - 1 - y;
        let (top, bot) = floats.split_at_mut(y2 * row_len);
        top[y * row_len..(y + 1) * row_len].swap_with_slice(&mut bot[..row_len]);
    }

    Ok(PfmImage {
        width,
        height,
        channels,
        data: floats,
    })
}
