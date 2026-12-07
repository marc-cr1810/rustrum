//! Writing the numbers behind the picture out as CSV.
//!
//! The same resampling the image goes through, written as dB rather than as
//! colour: one row per row of the picture, one column per column, so what a
//! spreadsheet opens lines up cell for pixel with what was on screen.

use crate::ui::waterfall::WaterfallState;

/// What the grid is labelled with.
pub struct Axes {
    pub sample_rate: f64,
    pub center_freq: f64,
    /// A line naming the capture and the settings behind the numbers.
    pub caption: String,
}

pub fn write(wf: &mut WaterfallState, axes: &Axes, width: usize, height: usize) -> String {
    let grid = wf.snapshot_grid(width, height);
    if grid.len() != width * height {
        return String::new();
    }

    let max_freq = axes.center_freq + axes.sample_rate / 2.0;
    let vis_max_freq = max_freq - wf.view_y_start as f64 * axes.sample_rate;
    let vis_min_freq = max_freq - wf.view_y_end as f64 * axes.sample_rate;

    let total_time = wf.total_seconds(axes.sample_rate);
    let t0 = wf.view_x_start as f64 * total_time;
    let t1 = wf.view_x_end as f64 * total_time;

    // Roughly 9 characters a cell, plus the header and the frequency column.
    let mut out = String::with_capacity(width * height * 9 + width * 16);

    out.push_str("# Rustrum spectrogram export\n");
    if !axes.caption.trim().is_empty() {
        out.push_str("# ");
        out.push_str(axes.caption.trim());
        out.push('\n');
    }
    out.push_str(
        "# values are dBFS; rows run from the top of the view down, columns from its left\n",
    );
    out.push_str("# the first column is the frequency of the row in Hz; the header row is time in seconds\n");

    // ── Header: the time at the centre of each column ────────────────────
    out.push_str("frequency_hz");
    for col in 0..width {
        let t = t0 + (col as f64 + 0.5) / width as f64 * (t1 - t0);
        out.push(',');
        push_num(&mut out, t, 9);
    }
    out.push('\n');

    // ── One line per row, top of the view first ──────────────────────────
    for row in 0..height {
        let f = vis_max_freq - (row as f64 + 0.5) / height as f64 * (vis_max_freq - vis_min_freq);
        push_num(&mut out, f, 3);
        for &db in &grid[row * width..(row + 1) * width] {
            out.push(',');
            if db.is_finite() {
                push_num(&mut out, db as f64, 2);
            } else {
                // Not a number a spreadsheet can plot, and not a zero either.
                out.push_str("NaN");
            }
        }
        out.push('\n');
    }

    out
}

/// Fixed decimals with the trailing zeroes dropped, which is most of the file.
fn push_num(out: &mut String, v: f64, decimals: usize) {
    use std::fmt::Write as _;
    let start = out.len();
    write!(out, "{v:.decimals$}").ok();
    if out[start..].contains('.') {
        let trimmed = out[start..].trim_end_matches('0').trim_end_matches('.').len();
        out.truncate(start + trimmed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::spectrum::Spectrogram;

    fn waterfall(frames: usize, bins: usize) -> WaterfallState {
        let rows: Vec<Vec<f32>> = (0..frames)
            .map(|f| (0..bins).map(|b| -80.0 + (f + b) as f32).collect())
            .collect();
        let mut w = WaterfallState::new();
        w.load_frames(Spectrogram::from_rows(rows), 128);
        w
    }

    #[test]
    fn the_grid_is_the_size_that_was_asked_for_and_labelled_both_ways() {
        let mut w = waterfall(64, 32);
        let axes = Axes {
            sample_rate: 1000.0,
            center_freq: 0.0,
            caption: "test.cf32".to_string(),
        };
        let csv = write(&mut w, &axes, 8, 4);

        let lines: Vec<&str> = csv.lines().filter(|l| !l.starts_with('#')).collect();
        assert_eq!(lines.len(), 5, "a header row and four data rows");
        for line in &lines {
            assert_eq!(line.split(',').count(), 9, "a label column and eight values");
        }
        assert!(csv.contains("# test.cf32"));
        assert!(lines[0].starts_with("frequency_hz,"));

        // Row 0 is the top of the view, which is the highest frequency.
        let first: f64 = lines[1].split(',').next().unwrap().parse().unwrap();
        let last: f64 = lines[4].split(',').next().unwrap().parse().unwrap();
        assert!(first > last, "rows should run down from the top: {first} then {last}");
        assert!(first < 500.0 && last > -500.0, "labels outside the band: {first}..{last}");
    }

    #[test]
    fn the_values_are_the_ones_the_picture_was_drawn_from() {
        let mut w = waterfall(64, 32);
        let grid = w.snapshot_grid(8, 4);
        let axes = Axes { sample_rate: 1000.0, center_freq: 0.0, caption: String::new() };
        let csv = write(&mut w, &axes, 8, 4);

        let row1: Vec<&str> = csv
            .lines()
            .filter(|l| !l.starts_with('#'))
            .nth(1)
            .unwrap()
            .split(',')
            .collect();
        for (col, cell) in row1[1..].iter().enumerate() {
            let got: f32 = cell.parse().unwrap();
            assert!((got - grid[col]).abs() < 0.01, "cell {col}: {got} vs {}", grid[col]);
        }
    }

    #[test]
    fn numbers_lose_their_trailing_zeroes() {
        let mut s = String::new();
        push_num(&mut s, 1.5000, 3);
        push_num(&mut s, -2.0, 2);
        push_num(&mut s, 0.125, 3);
        assert_eq!(s, "1.5-20.125");
    }
}
