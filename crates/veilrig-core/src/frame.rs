//! Captured frames and image encoding.

use crate::error::{Error, Result};
use crate::geometry::Rect;
use base64::{Engine, engine::general_purpose::STANDARD};
use image::{ExtendedColorType, ImageEncoder, codecs::jpeg::JpegEncoder};
use serde::{Deserialize, Serialize};

/// A raw RGBA frame (origin top-left, 4 bytes per pixel).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// 3x5 bitmaps of the digits 0-9 (one row per byte, bit 2 = left column).
const DIGITS: [[u8; 5]; 10] = [
    [0b111, 0b101, 0b101, 0b101, 0b111],
    [0b010, 0b110, 0b010, 0b010, 0b111],
    [0b111, 0b001, 0b111, 0b100, 0b111],
    [0b111, 0b001, 0b111, 0b001, 0b111],
    [0b101, 0b101, 0b111, 0b001, 0b001],
    [0b111, 0b100, 0b111, 0b001, 0b111],
    [0b111, 0b100, 0b111, 0b101, 0b111],
    [0b111, 0b001, 0b001, 0b001, 0b001],
    [0b111, 0b101, 0b111, 0b101, 0b111],
    [0b111, 0b101, 0b111, 0b001, 0b111],
];

/// An encoded image ready to send over the wire.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncodedImage {
    pub mime: String,
    /// Base64 (standard alphabet) of the image bytes.
    pub data: String,
    pub width: u32,
    pub height: u32,
}

impl EncodedImage {
    pub fn bytes(&self) -> Result<Vec<u8>> {
        STANDARD
            .decode(&self.data)
            .map_err(|e| Error::Other(format!("bad base64: {e}")))
    }
}

impl Frame {
    pub fn new(width: u32, height: u32, rgba: Vec<u8>) -> Result<Self> {
        if rgba.len() != (width as usize) * (height as usize) * 4 {
            return Err(Error::Other("frame buffer size mismatch".into()));
        }
        Ok(Self {
            width,
            height,
            rgba,
        })
    }

    /// Solid-colour frame; handy for tests and the mock platform.
    pub fn solid(width: u32, height: u32, rgba: [u8; 4]) -> Self {
        let mut buf = Vec::with_capacity((width * height * 4) as usize);
        for _ in 0..(width * height) {
            buf.extend_from_slice(&rgba);
        }
        Self {
            width,
            height,
            rgba: buf,
        }
    }

    pub fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let i = ((y * self.width + x) * 4) as usize;
        [
            self.rgba[i],
            self.rgba[i + 1],
            self.rgba[i + 2],
            self.rgba[i + 3],
        ]
    }

    /// Paint rectangles (given in this frame's coordinates, offset by `origin`) solid black.
    /// Used to redact sensitive regions *before* a frame leaves the machine.
    pub fn redact(&mut self, regions: &[Rect], origin: (i32, i32)) {
        let me = Rect::new(origin.0, origin.1, self.width, self.height);
        for r in regions {
            let Some(i) = me.intersect(r) else { continue };
            for y in i.y..i.y + i.height as i32 {
                for x in i.x..i.x + i.width as i32 {
                    let px = (x - origin.0) as u32;
                    let py = (y - origin.1) as u32;
                    let idx = ((py * self.width + px) * 4) as usize;
                    self.rgba[idx..idx + 4].copy_from_slice(&[0, 0, 0, 255]);
                }
            }
        }
    }

    /// Crop to a region (clamped to the frame).
    pub fn crop(&self, r: Rect) -> Result<Frame> {
        let me = Rect::new(0, 0, self.width, self.height);
        let i = me
            .intersect(&r)
            .ok_or_else(|| Error::InvalidAction("region outside screen".into()))?;
        let mut out = Vec::with_capacity((i.width * i.height * 4) as usize);
        for y in i.y..i.y + i.height as i32 {
            let start = ((y as u32 * self.width + i.x as u32) * 4) as usize;
            out.extend_from_slice(&self.rgba[start..start + (i.width * 4) as usize]);
        }
        Frame::new(i.width, i.height, out)
    }

    /// Nearest-neighbour-ish box downscale so the longest side is at most `max_side`.
    /// Returns self unchanged if already small enough.
    pub fn downscale(&self, max_side: u32) -> Frame {
        let longest = self.width.max(self.height);
        if max_side == 0 || longest <= max_side {
            return self.clone();
        }
        let scale = max_side as f64 / longest as f64;
        let nw = ((self.width as f64 * scale).round() as u32).max(1);
        let nh = ((self.height as f64 * scale).round() as u32).max(1);
        let mut out = vec![0u8; (nw * nh * 4) as usize];
        for y in 0..nh {
            let sy0 = (y as u64 * self.height as u64 / nh as u64) as u32;
            let sy1 = (((y + 1) as u64 * self.height as u64 / nh as u64) as u32)
                .max(sy0 + 1)
                .min(self.height);
            for x in 0..nw {
                let sx0 = (x as u64 * self.width as u64 / nw as u64) as u32;
                let sx1 = (((x + 1) as u64 * self.width as u64 / nw as u64) as u32)
                    .max(sx0 + 1)
                    .min(self.width);
                let mut acc = [0u32; 4];
                let mut n = 0u32;
                for sy in sy0..sy1 {
                    for sx in sx0..sx1 {
                        let p = self.pixel(sx, sy);
                        for c in 0..4 {
                            acc[c] += p[c] as u32;
                        }
                        n += 1;
                    }
                }
                let o = ((y * nw + x) * 4) as usize;
                for c in 0..4 {
                    out[o + c] = (acc[c] / n.max(1)) as u8;
                }
            }
        }
        Frame {
            width: nw,
            height: nh,
            rgba: out,
        }
    }

    /// Enlarge (bilinear) so the longest side is at least `min_side`, by at most `max_factor`.
    /// Zoomed-in crops of small interface parts are unreadable to a model at their native size.
    /// Returns self unchanged if already big enough.
    pub fn upscale_to(&self, min_side: u32, max_factor: u32) -> Frame {
        let longest = self.width.max(self.height);
        if min_side == 0 || longest == 0 || longest >= min_side {
            return self.clone();
        }
        let f = (min_side as f64 / longest as f64).min(max_factor.max(1) as f64);
        let nw = ((self.width as f64 * f).round() as u32).max(1);
        let nh = ((self.height as f64 * f).round() as u32).max(1);
        let mut out = vec![0u8; (nw * nh * 4) as usize];
        for y in 0..nh {
            let fy = ((y as f64 + 0.5) / f - 0.5).clamp(0.0, (self.height - 1) as f64);
            let y0 = fy.floor() as u32;
            let y1 = (y0 + 1).min(self.height - 1);
            let ty = fy - y0 as f64;
            for x in 0..nw {
                let fx = ((x as f64 + 0.5) / f - 0.5).clamp(0.0, (self.width - 1) as f64);
                let x0 = fx.floor() as u32;
                let x1 = (x0 + 1).min(self.width - 1);
                let tx = fx - x0 as f64;
                let (a, b, c, d) = (
                    self.pixel(x0, y0),
                    self.pixel(x1, y0),
                    self.pixel(x0, y1),
                    self.pixel(x1, y1),
                );
                let o = ((y * nw + x) * 4) as usize;
                for k in 0..4 {
                    let top = a[k] as f64 * (1.0 - tx) + b[k] as f64 * tx;
                    let bot = c[k] as f64 * (1.0 - tx) + d[k] as f64 * tx;
                    out[o + k] = (top * (1.0 - ty) + bot * ty).round() as u8;
                }
            }
        }
        Frame {
            width: nw,
            height: nh,
            rgba: out,
        }
    }

    /// Blend `rgb` over one pixel with `alpha` (0-255); out-of-range coordinates are ignored.
    fn blend(&mut self, x: i64, y: i64, rgb: [u8; 3], alpha: u32) {
        if x < 0 || y < 0 || x >= self.width as i64 || y >= self.height as i64 {
            return;
        }
        let i = ((y as u32 * self.width + x as u32) * 4) as usize;
        for (c, v) in rgb.iter().enumerate() {
            let old = self.rgba[i + c] as u32;
            self.rgba[i + c] = ((old * (255 - alpha) + *v as u32 * alpha) / 255) as u8;
        }
        self.rgba[i + 3] = 255;
    }

    /// Draw a faint coordinate grid: a line every `step` pixels, each labelled with its
    /// coordinate (x along the top, y down the left), so a model can read positions off the
    /// picture. `step == 0` or a frame too small for a label does nothing.
    pub fn draw_grid(&mut self, step: u32) {
        if step < 20 {
            return;
        }
        const LINE: [u8; 3] = [255, 0, 90];
        let mut v = step;
        while v < self.width {
            for y in 0..self.height as i64 {
                self.blend(v as i64, y, LINE, 70);
            }
            v += step;
        }
        let mut h = step;
        while h < self.height {
            for x in 0..self.width as i64 {
                self.blend(x, h as i64, LINE, 70);
            }
            h += step;
        }
        let mut v = step;
        while v < self.width {
            self.draw_label(v as i64 + 2, 1, v);
            v += step;
        }
        let mut h = step;
        while h < self.height {
            self.draw_label(1, h as i64 + 2, h);
            h += step;
        }
    }

    /// Number label (white digits on a dim box), 6x10 pixels per digit.
    fn draw_label(&mut self, x: i64, y: i64, n: u32) {
        let text = n.to_string();
        let w = text.len() as i64 * 7 + 1;
        for by in 0..12 {
            for bx in 0..w + 1 {
                self.blend(x - 1 + bx, y - 1 + by, [0, 0, 0], 170);
            }
        }
        for (i, ch) in text.bytes().enumerate() {
            let glyph = DIGITS[(ch - b'0') as usize];
            for (row, bits) in glyph.iter().enumerate() {
                for col in 0..3 {
                    if bits & (0b100 >> col) != 0 {
                        for dy in 0..2 {
                            for dx in 0..2 {
                                self.blend(
                                    x + i as i64 * 7 + col as i64 * 2 + dx,
                                    y + row as i64 * 2 + dy,
                                    [255, 255, 255],
                                    255,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// Cheap perceptual change metric in [0,1] against another frame of the same size
    /// (sampled; used to skip near-identical frames).
    pub fn diff_ratio(&self, other: &Frame) -> f32 {
        if self.width != other.width || self.height != other.height {
            return 1.0;
        }
        let total = (self.width as usize) * (self.height as usize);
        let step = (total / 4096).max(1);
        let mut changed = 0usize;
        let mut seen = 0usize;
        let mut i = 0usize;
        while i < total {
            let o = i * 4;
            let d: i32 = (0..3)
                .map(|c| (self.rgba[o + c] as i32 - other.rgba[o + c] as i32).abs())
                .sum();
            if d > 24 {
                changed += 1;
            }
            seen += 1;
            i += step;
        }
        changed as f32 / seen.max(1) as f32
    }

    pub fn to_png(&self) -> Result<EncodedImage> {
        let mut buf = Vec::new();
        image::codecs::png::PngEncoder::new(&mut buf)
            .write_image(
                &self.rgba,
                self.width,
                self.height,
                ExtendedColorType::Rgba8,
            )
            .map_err(|e| Error::Other(format!("png encode: {e}")))?;
        Ok(EncodedImage {
            mime: "image/png".into(),
            data: STANDARD.encode(buf),
            width: self.width,
            height: self.height,
        })
    }

    pub fn to_jpeg(&self, quality: u8) -> Result<EncodedImage> {
        let mut rgb = Vec::with_capacity((self.width * self.height * 3) as usize);
        for i in 0..(self.width as usize * self.height as usize) {
            rgb.extend_from_slice(&self.rgba[i * 4..i * 4 + 3]);
        }
        let mut buf = Vec::new();
        JpegEncoder::new_with_quality(&mut buf, quality.clamp(1, 100))
            .write_image(&rgb, self.width, self.height, ExtendedColorType::Rgb8)
            .map_err(|e| Error::Other(format!("jpeg encode: {e}")))?;
        Ok(EncodedImage {
            mime: "image/jpeg".into(),
            data: STANDARD.encode(buf),
            width: self.width,
            height: self.height,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redact_blacks_out_region() {
        let mut f = Frame::solid(10, 10, [255, 255, 255, 255]);
        f.redact(&[Rect::new(2, 2, 3, 3)], (0, 0));
        assert_eq!(f.pixel(3, 3), [0, 0, 0, 255]);
        assert_eq!(f.pixel(0, 0), [255, 255, 255, 255]);
        assert_eq!(f.pixel(5, 5), [255, 255, 255, 255]);
    }

    #[test]
    fn redact_respects_origin() {
        let mut f = Frame::solid(4, 4, [9, 9, 9, 255]);
        f.redact(&[Rect::new(100, 100, 2, 2)], (100, 100));
        assert_eq!(f.pixel(0, 0), [0, 0, 0, 255]);
        assert_eq!(f.pixel(3, 3), [9, 9, 9, 255]);
    }

    #[test]
    fn downscale_keeps_aspect() {
        let f = Frame::solid(2000, 1000, [1, 2, 3, 255]);
        let d = f.downscale(1000);
        assert_eq!((d.width, d.height), (1000, 500));
        assert_eq!(d.pixel(10, 10), [1, 2, 3, 255]);
    }

    #[test]
    fn crop_and_diff() {
        let a = Frame::solid(20, 20, [0, 0, 0, 255]);
        let mut b = a.clone();
        assert_eq!(a.diff_ratio(&b), 0.0);
        b.redact(&[], (0, 0));
        let w = Frame::solid(20, 20, [255, 255, 255, 255]);
        assert!(a.diff_ratio(&w) > 0.9);
        let c = a.crop(Rect::new(5, 5, 100, 100)).unwrap();
        assert_eq!((c.width, c.height), (15, 15));
    }

    #[test]
    fn grid_draws_lines_and_labels_only_where_expected() {
        let base = Frame::solid(300, 200, [255, 255, 255, 255]);
        let mut g = base.clone();
        g.draw_grid(100);
        // A line pixel away from labels is tinted; a pixel between lines is untouched.
        assert_ne!(g.pixel(100, 150), [255, 255, 255, 255]);
        assert_ne!(g.pixel(250, 100), [255, 255, 255, 255]);
        assert_eq!(g.pixel(150, 150), [255, 255, 255, 255]);
        assert_eq!(g.pixel(50, 50), [255, 255, 255, 255]);
        // The label box darkens the area right of the top of line x=100.
        assert!(g.pixel(102, 2)[0] < 100);
        // Same size, and a step of 0 (or tiny) is a no-op.
        assert_eq!((g.width, g.height), (300, 200));
        let mut n = base.clone();
        n.draw_grid(0);
        n.draw_grid(5);
        assert_eq!(n, base);
    }

    #[test]
    fn grid_does_not_defeat_change_detection() {
        let mut a = Frame::solid(300, 200, [255, 255, 255, 255]);
        let mut b = a.clone();
        a.draw_grid(100);
        b.draw_grid(100);
        assert_eq!(a.diff_ratio(&b), 0.0);
    }

    #[test]
    fn encodes() {
        let f = Frame::solid(8, 8, [10, 20, 30, 255]);
        assert!(
            f.to_png()
                .unwrap()
                .bytes()
                .unwrap()
                .starts_with(&[0x89, b'P'])
        );
        assert!(
            f.to_jpeg(80)
                .unwrap()
                .bytes()
                .unwrap()
                .starts_with(&[0xFF, 0xD8])
        );
    }

    #[test]
    fn upscale_enlarges_small_crops_and_keeps_big_ones() {
        let f = Frame::solid(90, 180, [10, 20, 30, 255]);
        let up = f.upscale_to(640, 6);
        assert_eq!(up.height, 640);
        assert_eq!(up.width, (90.0f64 * 640.0 / 180.0).round() as u32);
        assert_eq!(up.pixel(5, 5), [10, 20, 30, 255]);
        // The enlargement is capped, and big frames are untouched.
        assert_eq!(
            Frame::solid(10, 10, [0, 0, 0, 255])
                .upscale_to(640, 4)
                .width,
            40
        );
        assert_eq!(
            Frame::solid(800, 600, [0, 0, 0, 255])
                .upscale_to(640, 6)
                .width,
            800
        );
    }
}
