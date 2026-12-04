use crate::vision::{Frame, Patches, resize_bicubic_pil};
use crate::weights::{bf16_to_f32, f32_to_bf16};
use anyhow::{Context, Result, bail, ensure};

#[derive(Clone, Debug, PartialEq)]
pub struct PaddedConfig {
    pub patch_size: usize,
    pub downsample_ratio: usize,
    pub max_image_tokens: usize,
    pub min_pixels: usize,
    pub max_wh_ratio: Option<f64>,
    pub pad_value: u8,
}

impl PaddedConfig {
    pub fn from_vision_config(vc: &serde_json::Value) -> Result<Self> {
        let int = |k: &str| vc.get(k).and_then(|v| v.as_u64()).map(|v| v as usize).with_context(|| format!("vision_config has no {k}"));
        Ok(PaddedConfig {
            patch_size: int("patch_size")?,
            downsample_ratio: int("downsample_ratio")?,
            max_image_tokens: int("max_image_tokens")?,
            min_pixels: int("min_pixels")?,
            max_wh_ratio: vc.get("max_wh_ratio").and_then(|v| v.as_f64()),
            pad_value: 127,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PaddedGrid {
    pub vit: [usize; 2],
    pub llm: [usize; 2],
    pub pixels: [usize; 2],
}

pub fn image_tokens(llm_h: usize, llm_w: usize) -> usize {
    llm_h * (llm_w + 1) + 2
}

fn llm_grid(cfg: &PaddedConfig, best_h: usize, best_w: usize) -> [usize; 2] {
    let r = cfg.downsample_ratio;
    [(best_h / cfg.patch_size).div_ceil(r), (best_w / cfg.patch_size).div_ceil(r)]
}

fn solve_resize_ratio(cfg: &PaddedConfig, height: f64, width: f64) -> (usize, usize) {
    let (p, max) = (cfg.patch_size, cfg.max_image_tokens);
    let r = height / width;
    let max_w = (((max - 2) as f64) / r + 0.25).sqrt() - 0.5;
    let max_h = max_w * r;
    let cell = (p * cfg.downsample_ratio) as f64;
    if max_w < 1.0 {
        return ((max - 2) / 2 * cell as usize, cell as usize);
    }
    if max_h < 1.0 {
        return (cell as usize, (max - 3) * cell as usize);
    }
    let beta = (max_w.floor() * cell / width).min(max_h.floor() * cell / height);
    let snap = |v: f64| (((v * beta) / p as f64).floor() as usize) * p;
    (snap(height), snap(width))
}

pub fn plan_grid(cfg: &PaddedConfig, width: usize, height: usize) -> Result<PaddedGrid> {
    ensure!(width > 0 && height > 0, "empty image");
    let p = cfg.patch_size as f64;
    let (mut w, mut h) = (width as f64, height as f64);
    if let Some(limit) = cfg.max_wh_ratio
        && w > h * limit
    {
        w = h * limit;
    }
    if w * h < cfg.min_pixels as f64 {
        let ratio = (cfg.min_pixels as f64 / (w * h)).sqrt();
        w = (w * ratio).trunc();
        h = (h * ratio).trunc();
    }
    let mut best_w = ((w / p).ceil() * p) as usize;
    let mut best_h = ((h / p).ceil() * p) as usize;
    let mut llm = llm_grid(cfg, best_h, best_w);
    if image_tokens(llm[0], llm[1]) > cfg.max_image_tokens {
        (best_h, best_w) = solve_resize_ratio(cfg, h, w);
        llm = llm_grid(cfg, best_h, best_w);
        ensure!(image_tokens(llm[0], llm[1]) <= cfg.max_image_tokens, "image does not fit {} tokens", cfg.max_image_tokens);
    }
    Ok(PaddedGrid { vit: [best_h / cfg.patch_size, best_w / cfg.patch_size], llm, pixels: [best_h, best_w] })
}

fn round_half_even(x: f64) -> usize {
    let r = x.round();
    (if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 { r - x.signum() } else { r }) as usize
}

fn contain_size(h: usize, w: usize, target: [usize; 2]) -> (usize, usize) {
    let (th, tw) = (target[0], target[1]);
    let im_ratio = w as f64 / h as f64;
    let dest_ratio = tw as f64 / th as f64;
    if im_ratio == dest_ratio {
        return (th, tw);
    }
    if im_ratio > dest_ratio {
        let new_h = round_half_even(h as f64 / w as f64 * tw as f64);
        (new_h, tw)
    } else {
        let new_w = round_half_even(w as f64 / h as f64 * th as f64);
        (th, new_w)
    }
}

fn pad_to(frame: &Frame, grid: &PaddedGrid, fill: u8) -> Vec<u8> {
    let [th, tw] = grid.pixels;
    let (rh, rw) = contain_size(frame.height, frame.width, grid.pixels);
    let resized = if (rh, rw) == (frame.height, frame.width) { frame.rgb.clone() } else { resize_bicubic_pil(&frame.rgb, frame.height, frame.width, rh, rw) };
    if (rh, rw) == (th, tw) {
        return resized;
    }
    let mut out = vec![fill; th * tw * 3];
    let (x0, y0) = if rw != tw { (round_half_even((tw - rw) as f64 * 0.5), 0) } else { (0, round_half_even((th - rh) as f64 * 0.5)) };
    for y in 0..rh {
        let dst = ((y0 + y) * tw + x0) * 3;
        out[dst..dst + rw * 3].copy_from_slice(&resized[y * rw * 3..(y + 1) * rw * 3]);
    }
    out
}

fn bf16_value(v: u8) -> f32 {
    bf16_to_f32(f32_to_bf16(((v as f32 / 255.0) - 0.5) / 0.5))
}

pub fn preprocess_padded(cfg: &PaddedConfig, bytes: &[u8]) -> Result<(Patches, PaddedGrid)> {
    ensure!(image::guess_format(bytes).is_ok(), "the bytes are not a PNG, JPEG, GIF, BMP, TIFF or WebP image");
    let img = image::load_from_memory(bytes).context("decode image")?.to_rgb8();
    let frame = Frame { height: img.height() as usize, width: img.width() as usize, rgb: img.into_raw() };
    let grid = plan_grid(cfg, frame.width, frame.height)?;
    if let Some(limit) = cfg.max_wh_ratio
        && frame.width as f64 >= limit * frame.height as f64
    {
        bail!("max_wh_ratio images are stretched, not padded: not supported");
    }
    let pixels = pad_to(&frame, &grid, cfg.pad_value);
    Ok((patchify_padded(cfg, &pixels, grid), grid))
}

fn patchify_padded(cfg: &PaddedConfig, pixels: &[u8], grid: PaddedGrid) -> Patches {
    let p = cfg.patch_size;
    let [nh, nw] = grid.vit;
    let width = grid.pixels[1];
    let mut data = Vec::with_capacity(nh * nw * 3 * p * p);
    for by in 0..nh {
        for bx in 0..nw {
            for c in 0..3 {
                for py in 0..p {
                    for px in 0..p {
                        data.push(bf16_value(pixels[((by * p + py) * width + bx * p + px) * 3 + c]));
                    }
                }
            }
        }
    }
    Patches { grid: [1, nh, nw], data, layout: [0, 0] }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpanSlot {
    Start,
    Row(usize),
    Newline,
    End,
}

pub fn image_span(llm_h: usize, llm_w: usize) -> Vec<SpanSlot> {
    let mut out = Vec::with_capacity(image_tokens(llm_h, llm_w));
    out.push(SpanSlot::Start);
    for y in 0..llm_h {
        out.extend((0..llm_w).map(|x| SpanSlot::Row(y * llm_w + x)));
        out.push(SpanSlot::Newline);
    }
    out.push(SpanSlot::End);
    out
}

pub fn llm_tokens_of(patches: &Patches, ratio: usize) -> usize {
    let [_, h, w] = patches.grid;
    image_tokens(h.div_ceil(ratio), w.div_ceil(ratio))
}

pub fn expand_padded(prompt: &str, placeholder: &str, token: &str, ratio: usize, images: &[&Patches]) -> Result<String> {
    let mut out = String::with_capacity(prompt.len());
    let mut rest = prompt;
    for p in images {
        let at = rest.find(placeholder).context("prompt has fewer image placeholders than images")?;
        out.push_str(&rest[..at]);
        out.push_str(&token.repeat(llm_tokens_of(p, ratio)));
        rest = &rest[at + placeholder.len()..];
    }
    ensure!(!rest.contains(placeholder), "prompt has more image placeholders than images");
    out.push_str(rest);
    Ok(out)
}

pub fn plan_padded(ids: &[u32], image: u32, ratio: usize, images: &[&Patches], hashes: &[[u8; 32]]) -> Result<crate::vision::MediaPlan> {
    ensure!(images.len() == hashes.len(), "one hash per image");
    let mut positions: Vec<[i32; 4]> = (0..ids.len() as i32).map(|v| [v, v, v, -1]).collect();
    let mut tags = vec![0u32; ids.len()];
    let (mut next, mut row, mut i) = (0usize, 0i32, 0usize);
    while i < ids.len() {
        if ids[i] != image {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < ids.len() && ids[j] == image {
            j += 1;
        }
        let item = images.get(next).context("more image tokens than images")?;
        let want = llm_tokens_of(item, ratio);
        ensure!(j - i == want, "an image run of {} tokens, the padded layout needs {want}", j - i);
        for (k, p) in positions[i..j].iter_mut().enumerate() {
            p[3] = row + k as i32;
            tags[i + k] = crate::vision::row_tag(&hashes[next], k);
        }
        row += want as i32;
        next += 1;
        i = j;
    }
    ensure!(next == images.len(), "fewer image tokens than images");
    Ok(crate::vision::MediaPlan { positions, delta: 0, tags, embeds: std::sync::Arc::new(Vec::new()), deepstack: Vec::new(), spans: Vec::new() })
}

pub fn aligner_input(x: &[f32], channels: usize, h: usize, w: usize, ratio: usize) -> Vec<f32> {
    let (oh, ow) = (h.div_ceil(ratio), w.div_ceil(ratio));
    let width = channels * ratio * ratio;
    let mut out = vec![0f32; oh * ow * width];
    for by in 0..oh {
        for bx in 0..ow {
            let row = &mut out[(by * ow + bx) * width..(by * ow + bx + 1) * width];
            for c in 0..channels {
                for dy in 0..ratio {
                    for dx in 0..ratio {
                        let (y, xx) = (by * ratio + dy, bx * ratio + dx);
                        if y < h && xx < w {
                            row[(c * ratio + dy) * ratio + dx] = x[(y * w + xx) * channels + c];
                        }
                    }
                }
            }
        }
    }
    out
}
