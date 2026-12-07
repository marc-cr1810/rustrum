//! Turning the layer under the view into pixels.
//!
//! Two passes: the time axis is resampled into one spectrum per output column,
//! then the frequency axis is resampled and coloured. Both minify by averaging
//! and magnify by interpolating, so zooming out never aliases and zooming in
//! never blocks up before the analysis behind it runs out of detail.

use eframe::egui;

use crate::colormap::Colormap;

use super::WaterfallState;

/// Resolution of the combined colormap + gamma table used while colorizing.
pub(super) const SHADE_STEPS: usize = 1024;

/// Everything that affects the rendered pixels. Re-render only when it changes.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct RenderKey {
    pub(super) view: [f32; 4],
    pub(super) size: [usize; 2],
    pub(super) floor_db: f32,
    pub(super) ceiling_db: f32,
    pub(super) gamma: f32,
}

impl WaterfallState {
    /// Resample the visible region to `out_w` x `out_h`, handing back one row
    /// of dB values at a time. `false` if there was nothing to draw.
    ///
    /// Two passes: the time axis is resampled into one spectrum per output
    /// column, then the frequency axis is resampled into rows. What is on
    /// screen and what an export writes out are the same numbers from the same
    /// pass; the picture is only this with a colour looked up per value.
    pub(super) fn for_each_row(
        &mut self,
        out_w: usize,
        out_h: usize,
        mut emit: impl FnMut(usize, &[f32]),
    ) -> bool {
        if !self.has_data() || out_w == 0 || out_h == 0 {
            return false;
        }
        // Borrow the scratch buffer out of `self` so the levels stay readable.
        let mut col_buf = std::mem::take(&mut self.col_buf);

        // ── Pass 1: resample the time axis into per-column spectra ───────────
        // The bin count and the band they cover both come from whichever layer
        // we draw from: a zoomed-in detail layer may have been analyzed with a
        // shorter window, over a decimated slice of the spectrum.
        let (bins, src_lo, src_hi) = {
            // Scoped so the borrow ends before the buffer is put back.
            let source = self.pick_time_source(out_w);
            let bins = source.bins;
            let lf = source.frames;

            col_buf.clear();
            col_buf.resize(out_w * bins, 0.0);

            // Frame coordinates of the view within this source.
            let x0 = (self.view_x_start - source.frac_start) / source.frac_per_frame;
            let step = ((self.view_x_end - self.view_x_start) / source.frac_per_frame
                / out_w as f32)
                .max(f32::MIN_POSITIVE);

            for col in 0..out_w {
                let a = x0 + col as f32 * step;
                let dst = &mut col_buf[col * bins..(col + 1) * bins];

                if step >= 1.0 {
                    // Minifying: box-average every frame the column covers. Averaging
                    // (not max-hold) keeps the noise floor at its true level instead
                    // of pulling it up to meet the signal.
                    let f0 = (a.max(0.0) as usize).min(lf - 1);
                    let f1 = ((a + step).ceil().max(0.0) as usize).clamp(f0 + 1, lf);
                    for f in f0..f1 {
                        let src = &source.data[f * bins..(f + 1) * bins];
                        for (d, s) in dst.iter_mut().zip(src) {
                            *d += *s;
                        }
                    }
                    let inv = 1.0 / (f1 - f0) as f32;
                    for d in dst.iter_mut() {
                        *d *= inv;
                    }
                } else {
                    // Magnifying: interpolate between neighbouring frames.
                    let c = (a + step * 0.5 - 0.5).clamp(0.0, (lf - 1) as f32);
                    let f0 = c.floor() as usize;
                    let f1 = (f0 + 1).min(lf - 1);
                    let t = c - f0 as f32;
                    let s0 = &source.data[f0 * bins..(f0 + 1) * bins];
                    let s1 = &source.data[f1 * bins..(f1 + 1) * bins];
                    for (bin, d) in dst.iter_mut().enumerate() {
                        *d = s0[bin] + (s1[bin] - s0[bin]) * t;
                    }
                }
            }

            (bins, source.freq_lo, source.freq_hi)
        };
        self.active_bins = bins;
        self.active_band = src_hi - src_lo;

        // ── Pass 2: resample the frequency axis into rows ────────────────────
        let band_width = (src_hi - src_lo).max(f32::MIN_POSITIVE);
        let dy = (self.view_y_end - self.view_y_start) / out_h as f32;
        let bin_span = dy / band_width * bins as f32;
        let mut row = vec![0.0_f32; out_w];

        for r in 0..out_h {
            // Image space y (0 = top) maps to the band fraction (1 - y), since
            // bin 0 is the bottom of the layer's band; that fraction then maps
            // into the layer's own bins, which may only span part of the
            // spectrum.
            let bin_hi =
                (1.0 - (self.view_y_start + r as f32 * dy) - src_lo) / band_width * bins as f32;
            let bin_lo = bin_hi - bin_span;

            if bin_span >= 1.0 {
                let b0 = (bin_lo.max(0.0) as usize).min(bins - 1);
                let b1 = (bin_hi.ceil().max(0.0) as usize).clamp(b0 + 1, bins);
                let inv = 1.0 / (b1 - b0) as f32;

                for (col, out) in row.iter_mut().enumerate() {
                    let src = &col_buf[col * bins + b0..col * bins + b1];
                    let mut acc = 0.0;
                    for &v in src {
                        acc += v;
                    }
                    *out = acc * inv;
                }
            } else {
                let c = ((bin_lo + bin_hi) * 0.5 - 0.5).clamp(0.0, (bins - 1) as f32);
                let b0 = c.floor() as usize;
                let b1 = (b0 + 1).min(bins - 1);
                let t = c - b0 as f32;

                for (col, out) in row.iter_mut().enumerate() {
                    let base = col * bins;
                    *out = col_buf[base + b0] + (col_buf[base + b1] - col_buf[base + b0]) * t;
                }
            }

            emit(r, &row);
        }

        self.col_buf = col_buf;
        true
    }

    /// Resample the visible region into `pixels` at `out_w` x `out_h`.
    pub(super) fn render(&mut self, colormap: &dyn Colormap, out_w: usize, out_h: usize) {
        if !self.has_data() || out_w == 0 || out_h == 0 {
            return;
        }
        let shades = shade_table(colormap, self.gamma);
        let range = self.ceiling_db - self.floor_db;
        let inv_range = if range.abs() > 1e-6 { 1.0 / range } else { 0.0 };
        let floor_db = self.floor_db;

        // Borrowed out of `self` so the resampling pass can keep hold of it.
        let mut pixels = std::mem::take(&mut self.pixels);
        pixels.clear();
        pixels.resize(out_w * out_h * 4, 0);

        let drawn = self.for_each_row(out_w, out_h, |r, row| {
            let out_row = &mut pixels[r * out_w * 4..(r + 1) * out_w * 4];
            for (col, &v) in row.iter().enumerate() {
                let shade = shade_index(v, floor_db, inv_range);
                out_row[col * 4..col * 4 + 4].copy_from_slice(&shades[shade]);
            }
        });

        self.pixels = pixels;
        if drawn {
            self.tex_size = [out_w, out_h];
        }
    }

    /// Re-render and re-upload the texture if anything it depends on changed.
    pub(super) fn sync_texture(&mut self, ui: &egui::Ui, colormap: &dyn Colormap, out_w: usize, out_h: usize) {
        let key = RenderKey {
            view: [
                self.view_x_start,
                self.view_x_end,
                self.view_y_start,
                self.view_y_end,
            ],
            size: [out_w, out_h],
            floor_db: self.floor_db,
            ceiling_db: self.ceiling_db,
            gamma: self.gamma,
        };

        if self.last_key == Some(key) && self.texture.is_some() {
            return;
        }

        self.render(colormap, out_w, out_h);
        self.last_key = Some(key);

        let image = egui::ColorImage::from_rgba_unmultiplied(self.tex_size, &self.pixels);
        let options = egui::TextureOptions::LINEAR;
        match &mut self.texture {
            Some(handle) => handle.set(image, options),
            None => {
                self.texture = Some(ui.ctx().load_texture("waterfall", image, options));
            }
        }
    }
}

/// Build the colormap table with the contrast curve already baked in, so the
/// per-pixel path is a single array index.
pub(super) fn shade_table(colormap: &dyn Colormap, gamma: f32) -> Vec<[u8; 4]> {
    let lut = colormap.lut();
    (0..SHADE_STEPS)
        .map(|i| {
            let t = i as f32 / (SHADE_STEPS - 1) as f32;
            let shaped = if (gamma - 1.0).abs() < 1e-3 { t } else { t.powf(gamma) };
            lut[((shaped * 255.0 + 0.5) as usize).min(255)]
        })
        .collect()
}

/// Map a dB value onto an index into the shade table.
#[inline]
pub(super) fn shade_index(db: f32, floor_db: f32, inv_range: f32) -> usize {
    let t = ((db - floor_db) * inv_range).clamp(0.0, 1.0);
    (t * (SHADE_STEPS - 1) as f32) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::colormap;
    use crate::dsp::spectrum::Spectrogram;
    use crate::ui::waterfall::fixtures::*;

    #[test]
    fn render_orientation_and_extremes() {
        let bins = 64;
        let mut w = WaterfallState::new();
        w.load_frames(test_frames(200, bins), TEST_HOP);
        w.floor_db = -80.0;
        w.ceiling_db = 0.0;

        let (out_w, out_h) = (100, bins);
        w.render(colormap::default_colormap().as_ref(), out_w, out_h);
        assert_eq!(w.pixels.len(), out_w * out_h * 4);

        // The bright bin sits at bins/4 from the bottom, i.e. 3/4 down the image.
        let bright_row = out_h - 1 - bins / 4;
        let luma = |row: usize| {
            let p = (row * out_w + out_w / 2) * 4;
            w.pixels[p] as u32 + w.pixels[p + 1] as u32 + w.pixels[p + 2] as u32
        };
        assert!(
            luma(bright_row) > luma(bright_row - 4) * 2,
            "signal row is not brighter than the floor",
        );
    }

    #[test]
    fn zoomed_view_reads_full_resolution() {
        // Zooming into 1% of a long file must resolve individual frames rather
        // than magnifying a pre-baked, already-decimated image.
        let bins = 64;
        let num_frames = 20_000;
        let mut w = WaterfallState::new();
        w.load_frames(test_frames(num_frames, bins), TEST_HOP);
        w.floor_db = -80.0;
        w.ceiling_db = 0.0;
        w.view_x_start = 0.5;
        w.view_x_end = 0.5 + 20.0 / num_frames as f32; // 20 frames across

        // One output row per bin, so row and bin line up exactly.
        w.render(colormap::default_colormap().as_ref(), 400, bins);

        // Alternating frames means alternating bright/dark stripes must appear.
        let row = bins - 1 - bins / 4;
        let mut min = u32::MAX;
        let mut max = 0;
        for col in 0..400 {
            let p = (row * 400 + col) * 4;
            let l = w.pixels[p] as u32 + w.pixels[p + 1] as u32 + w.pixels[p + 2] as u32;
            min = min.min(l);
            max = max.max(l);
        }
        assert!(max > min * 2, "zoomed view lost per-frame detail");
    }

    #[test]
    fn detail_with_a_shorter_window_renders_and_keeps_the_floor() {
        // The detail layer has a different bin count from the base, so the
        // renderer has to take its stride from the layer, not from self.bins.
        let base_bins = 512;
        let detail_bins = 64;
        let mut w = WaterfallState::new();
        w.load_frames(test_frames(500, base_bins), 128);
        w.floor_db = -80.0;
        w.ceiling_db = 0.0;
        w.view_x_start = 0.40;
        w.view_x_end = 0.41;

        let request = w.plan_detail(600, base_bins).unwrap();
        let frames = (request.sample_count / request.hop as u64) as usize;
        w.set_detail(
            test_frames(frames, detail_bins),
            request.start_sample,
            request.hop,
            1,
            0.5,
        );

        assert_eq!(w.pick_time_source(600).bins, detail_bins);
        w.render(colormap::default_colormap().as_ref(), 600, 400);
        assert_eq!(w.pixels.len(), 600 * 400 * 4);
        assert_eq!(w.active_fft_size(), detail_bins);

        // A quarter as many bins would raise the noise floor 9 dB without the
        // resolution-bandwidth correction; the stored values must be referenced
        // back to the base bin width instead.
        let expected = -80.0 + 10.0 * (detail_bins as f32 / base_bins as f32).log10();
        let stored = w.detail.as_ref().unwrap().data[0];
        assert!(
            (stored - expected).abs() < 0.01,
            "detail floor {stored} not referenced to the base bin width ({expected})",
        );
    }

    #[test]
    fn a_band_layer_draws_at_the_frequency_it_belongs_to() {
        // A tone in the middle of a zoomed-in band must render in the middle of
        // the image: the renderer has to map rows through the layer's band, not
        // assume its bins cover the whole spectrum.
        let bins = 512;
        let detail_bins = 256;
        let decim = 16;
        let mut w = WaterfallState::new();
        w.load_frames(test_frames(4000, bins), 128);
        w.floor_db = -80.0;
        w.ceiling_db = 20.0;
        w.view_y_start = 0.40;
        w.view_y_end = 0.40 + 1.0 / 32.0;

        let (lo, hi) = w.visible_band();
        let center = (lo + hi) * 0.5;

        // Bright bin exactly at the band centre, which is the middle of the view.
        let bright = detail_bins / 2;
        let frames = Spectrogram::from_rows(
            (0..300)
                .map(|_| {
                    (0..detail_bins)
                        .map(|b| if b == bright { 0.0 } else { -80.0 })
                        .collect()
                })
                .collect(),
        );
        w.set_detail(frames, 0, 2000, decim, center);

        let (out_w, out_h) = (200, 400);
        w.render(colormap::default_colormap().as_ref(), out_w, out_h);

        let luma = |row: usize| {
            let p = (row * out_w + out_w / 2) * 4;
            w.pixels[p] as u32 + w.pixels[p + 1] as u32 + w.pixels[p + 2] as u32
        };
        let brightest = (0..out_h).max_by_key(|&r| luma(r)).unwrap();
        assert!(
            (brightest as i32 - out_h as i32 / 2).abs() <= 3,
            "tone at the band centre drew at row {brightest} of {out_h}",
        );
        assert_eq!(w.active_decim(), decim);
    }
}
