//! Finding signals in a spectrogram, in both time and frequency.
//!
//! A signal that keys on and off is not one thing at one frequency — it is a
//! run of bursts, each with a start, an end and a bandwidth. Averaging over
//! time to find "the signals" throws exactly that away, so this works on the
//! grid itself: threshold each cell against its own bin's noise floor, join the
//! cells that touch, and report the rectangles that come out. Bursts sharing a
//! band are then collected into a channel, which is where the numbers worth
//! reading live — how many bursts, how long, how far apart.
//!
//! Everything here is in grid coordinates (frame, bin). The display converts to
//! seconds and hertz, so the maths can be tested against grids with known
//! answers.

/// How hard to look.
#[derive(Clone, Copy, PartialEq)]
pub struct DetectSettings {
    /// How far above its bin's noise floor a cell must stand to count.
    pub threshold_db: f32,
    /// Frames of silence bridged before a burst is treated as having ended.
    /// A burst with a brief dip in it would otherwise be reported as several.
    pub bridge_frames: usize,
    /// Smallest detection kept, in cells. Noise crosses any threshold
    /// somewhere; it just never does so over an area.
    pub min_cells: usize,
    /// Shortest detection kept, in frames.
    ///
    /// This is what separates a signal from a step. Keying a transmitter puts
    /// a broadband click into the capture — bright across every bin for as
    /// long as a window straddles the edge, and no longer. Anything genuinely
    /// transmitting outlasts that, so a duration floor removes the clicks and
    /// their fragments without any guesswork about how wide a signal may be.
    pub min_frames: usize,
}

impl Default for DetectSettings {
    fn default() -> Self {
        Self {
            // Thermal noise is exponential in power, which is a long tail in
            // dB: about one cell in six clears 8 dB above the floor, and cells
            // that common cluster into blobs the size of a small burst. Twelve
            // takes that to roughly one in a hundred, where an area threshold
            // can finish the job.
            threshold_db: 12.0,
            bridge_frames: 3,
            min_cells: 40,
            // Four frames is a handful of windows at any overlap, and shorter
            // than the shortest packet worth calling a burst.
            min_frames: 4,
        }
    }
}

/// One rectangle of the grid that stood above the floor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Burst {
    /// Half-open frame range.
    pub frame0: usize,
    pub frame1: usize,
    /// Half-open bin range.
    pub bin0: usize,
    pub bin1: usize,
    /// Cells actually above the threshold, against the `frames × bins` the
    /// bounding box covers. A sweep fills a small fraction of its box; a
    /// channel fills nearly all of it.
    pub cells: usize,
    pub peak_db: f32,
}

impl Burst {
    pub fn frames(&self) -> usize {
        self.frame1 - self.frame0
    }

    pub fn bins(&self) -> usize {
        self.bin1 - self.bin0
    }

    /// Occupied cells over the area of the bounding box, in 0..=1. Well below
    /// 1 means the box is not the shape of the thing inside it.
    pub fn fill(&self) -> f32 {
        let area = self.frames() * self.bins();
        if area == 0 {
            0.0
        } else {
            self.cells as f32 / area as f32
        }
    }
}

/// Bursts that share a band: one emitter, keyed on and off.
#[derive(Clone, Debug)]
pub struct Channel {
    pub bin0: usize,
    pub bin1: usize,
    pub bursts: Vec<Burst>,
    pub peak_db: f32,
    /// Noise floor across the channel's bins, for the SNR figure.
    pub noise_db: f32,
    /// Total power in every cell of every burst, in dB.
    pub power_db: f32,
    /// Fraction of the analyzed span the bursts occupy.
    pub duty: f32,
    /// Median frames between burst starts, once there are enough bursts for
    /// the figure to mean anything.
    pub interval_frames: Option<f32>,
    /// On for essentially the whole capture. Carrier or leakage rather than
    /// traffic — worth reporting, but not as a burst pattern.
    pub continuous: bool,
    /// Covers essentially the whole span analyzed. Usually the broadband step
    /// a transmitter makes when it keys, rather than a signal of its own.
    pub spans_view: bool,
}

impl Channel {
    pub fn snr_db(&self) -> f32 {
        self.peak_db - self.noise_db
    }

    /// Mean burst length in frames.
    pub fn mean_burst_frames(&self) -> f32 {
        if self.bursts.is_empty() {
            return 0.0;
        }
        self.bursts.iter().map(|b| b.frames()).sum::<usize>() as f32 / self.bursts.len() as f32
    }

    /// The worst fill ratio among its bursts: low means the boxes are the
    /// wrong shape for what is in them, as with a sweep.
    pub fn min_fill(&self) -> f32 {
        self.bursts.iter().map(Burst::fill).fold(1.0, f32::min)
    }
}

/// What a pass over a spectrogram found.
#[derive(Default)]
pub struct Detected {
    pub channels: Vec<Channel>,
    /// Detections dropped for being shorter than the duration floor. Worth
    /// surfacing rather than hiding: a capture full of clicks is telling you
    /// something about the recording, and a burst you expected to see missing
    /// from the list is usually this.
    pub brief_detections: usize,
}

/// Bins sampled per column when estimating a noise floor. A floor does not
/// need every frame, and a long capture has plenty to spare.
const FLOOR_SAMPLES: usize = 512;

/// Percentile of a bin's values taken as its noise floor. Low enough that a
/// bin busy most of the time still reports the level it falls back to.
const FLOOR_PERCENTILE: f32 = 0.25;

/// Percentile across the spectrum taken as "what the noise floor looks like
/// around here". Below half, since signals only ever push bins upwards.
const BASELINE_PERCENTILE: f32 = 0.4;

/// How far above that a single bin's own floor is allowed to sit before it is
/// treated as a signal rather than as noise.
const FLOOR_CAP_DB: f32 = 3.0;

/// How different in width two runs may be and still be joined.
///
/// Keying a transmitter on and off puts a broadband step into the capture: a
/// bright vertical line spanning the whole spectrum for as long as a window
/// straddles the edge. Left alone it touches every signal it crosses and welds
/// them into one detection. A run vastly wider than the one it touches is a
/// different kind of thing, so it is left to stand as its own detection.
const WIDTH_RATIO: usize = 4;

/// Find the channels in a spectrogram.
///
/// `data` is frame-major dB values, `data[frame * bins + bin]`. Channels come
/// back strongest first.
pub fn detect(data: &[f32], frames: usize, bins: usize, settings: &DetectSettings) -> Detected {
    if frames == 0 || bins == 0 || data.len() < frames * bins {
        return Detected::default();
    }

    let floors = noise_floor_per_bin(data, frames, bins);
    let runs = hot_runs(data, frames, bins, &floors.detect, settings.threshold_db);
    let mut bursts = connect(&runs, data, bins);

    // Speckle first, and cheaply. Noise crosses the threshold in ones and twos
    // all over a capture, and everything below is quadratic in the number of
    // detections it is handed. The bar here is deliberately low — a burst
    // broken into pieces by a dip is still put back together below, and only
    // then measured against the real minimum.
    let speckle = (settings.min_cells / 4).max(2);
    bursts.retain(|b| b.cells >= speckle);

    // Grouping by band first is what keeps the bridging linear: a dip can only
    // ever be bridged within one band, so there is no reason to compare
    // detections that share no frequencies.
    let mut groups = group_by_band(bursts);
    let mut brief = 0;
    for group in &mut groups {
        bridge(group, settings.bridge_frames);
        group.retain(|b| {
            if b.frames() < settings.min_frames.max(1) {
                brief += 1;
                return false;
            }
            b.cells >= settings.min_cells
        });
    }
    groups.retain(|g| !g.is_empty());

    Detected {
        channels: channels_from(groups, &floors.noise, frames, bins),
        brief_detections: brief,
    }
}

/// The level each bin falls back to when nothing is transmitting.
///
/// Two estimates, and the lower wins.
///
/// Along time, a low percentile of each bin's own history. A bin carrying
/// bursts is quiet between them, so this is its noise however loud the bursts
/// are — and it tracks a tilted floor or a noisy corner of the band exactly,
/// bin by bin.
///
/// That alone would hide anything that never stops: a bin holding a permanent
/// carrier has no quiet moments, so its own history says the carrier *is* the
/// floor and it would never exceed itself. So the per-bin figure is capped a
/// few dB above the level most of the spectrum sits at, which is noise as long
/// as signals are the minority of bins. A carrier then stands above the cap
/// and gets found — reported as continuous rather than as traffic.
///
/// What this cannot see is a signal that both never stops and covers most of
/// the span. Nothing without an outside reference could: it would be the floor.
struct Floors {
    /// What a cell is compared against to count as hot.
    detect: Vec<f32>,
    /// What is reported as the noise under a signal. For a bin that is never
    /// quiet, the level of its own bursts is no estimate of the noise beneath
    /// them, so the spectrum's baseline stands in.
    noise: Vec<f32>,
}

fn noise_floor_per_bin(data: &[f32], frames: usize, bins: usize) -> Floors {
    let stride = (frames / FLOOR_SAMPLES).max(1);
    let mut column: Vec<f32> = Vec::with_capacity(frames.div_ceil(stride));
    let mut floor = vec![f32::NEG_INFINITY; bins];

    for (bin, out) in floor.iter_mut().enumerate() {
        column.clear();
        column.extend(
            (0..frames)
                .step_by(stride)
                .map(|f| data[f * bins + bin])
                .filter(|v| v.is_finite()),
        );
        if column.is_empty() {
            continue;
        }
        column.sort_unstable_by(f32::total_cmp);
        *out = column[((column.len() - 1) as f32 * FLOOR_PERCENTILE) as usize];
    }

    let mut across = floor.clone();
    let baseline = percentile(&mut across, BASELINE_PERCENTILE);
    Floors {
        detect: floor.iter().map(|v| v.min(baseline + FLOOR_CAP_DB)).collect(),
        noise: floor.iter().map(|v| v.min(baseline)).collect(),
    }
}

/// A horizontal run of above-threshold cells within one frame.
struct Run {
    frame: usize,
    bin0: usize,
    bin1: usize,
}

/// Every run of cells standing `threshold_db` above their bin's floor.
fn hot_runs(
    data: &[f32],
    frames: usize,
    bins: usize,
    floor: &[f32],
    threshold_db: f32,
) -> Vec<Run> {
    let mut runs = Vec::new();
    for frame in 0..frames {
        let row = &data[frame * bins..(frame + 1) * bins];
        let mut start = None;
        for bin in 0..bins {
            let hot = row[bin].is_finite() && row[bin] > floor[bin] + threshold_db;
            match (hot, start) {
                (true, None) => start = Some(bin),
                (false, Some(s)) => {
                    runs.push(Run { frame, bin0: s, bin1: bin });
                    start = None;
                }
                _ => {}
            }
        }
        if let Some(s) = start {
            runs.push(Run { frame, bin0: s, bin1: bins });
        }
    }
    runs
}

/// Join runs that touch into bursts.
///
/// Runs are compared only against the previous frame's, which is what makes
/// this cheap: the grid itself is never labelled, only the handful of runs in
/// each column. Touching includes the diagonal, so a signal drifting a bin per
/// frame stays one detection.
fn connect(runs: &[Run], data: &[f32], bins: usize) -> Vec<Burst> {
    let mut parent: Vec<usize> = (0..runs.len()).collect();

    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }

    // Runs arrive frame by frame, so the previous frame's are a contiguous
    // block just behind the current one.
    let mut prev_start = 0;
    let mut cur_start = 0;
    let mut cur_frame = runs.first().map_or(0, |r| r.frame);

    for (i, run) in runs.iter().enumerate() {
        if run.frame != cur_frame {
            // Only adjacent frames connect; a gap ends the previous block.
            prev_start = if run.frame == cur_frame + 1 { cur_start } else { i };
            cur_start = i;
            cur_frame = run.frame;
        }
        for (offset, prev) in runs[prev_start..cur_start].iter().enumerate() {
            if prev.frame + 1 != run.frame {
                continue;
            }
            // Overlap with a bin of slack either side, so diagonals join.
            let (wa, wb) = (run.bin1 - run.bin0, prev.bin1 - prev.bin0);
            let comparable = wa.max(wb) <= wa.min(wb).max(1) * WIDTH_RATIO;
            if comparable && prev.bin0 < run.bin1 + 1 && run.bin0 < prev.bin1 + 1 {
                let (a, b) = (root(&mut parent, i), root(&mut parent, prev_start + offset));
                if a != b {
                    parent[a] = b;
                }
            }
        }
    }

    // Gather each component's extent, occupancy and peak.
    let mut by_root: std::collections::HashMap<usize, Burst> = std::collections::HashMap::new();
    for (i, r) in runs.iter().enumerate() {
        let key = root(&mut parent, i);
        let peak = data[r.frame * bins + r.bin0..r.frame * bins + r.bin1]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);

        let entry = by_root.entry(key).or_insert(Burst {
            frame0: r.frame,
            frame1: r.frame + 1,
            bin0: r.bin0,
            bin1: r.bin1,
            cells: 0,
            peak_db: f32::NEG_INFINITY,
        });
        entry.frame0 = entry.frame0.min(r.frame);
        entry.frame1 = entry.frame1.max(r.frame + 1);
        entry.bin0 = entry.bin0.min(r.bin0);
        entry.bin1 = entry.bin1.max(r.bin1);
        entry.cells += r.bin1 - r.bin0;
        entry.peak_db = entry.peak_db.max(peak);
    }

    let mut bursts: Vec<Burst> = by_root.into_values().collect();
    bursts.sort_by_key(|b| (b.frame0, b.bin0));
    bursts
}

/// Merge detections separated by no more than `gap` frames.
///
/// The bursts must already share a band. A brief dip inside a transmission
/// would otherwise be reported as several bursts — and the dip is often the
/// analysis window straddling a symbol rather than the transmitter stopping.
fn bridge(bursts: &mut Vec<Burst>, gap: usize) {
    if bursts.len() < 2 {
        return;
    }
    bursts.sort_by_key(|b| (b.frame0, b.bin0));

    let mut merged: Vec<Burst> = Vec::with_capacity(bursts.len());
    for burst in bursts.drain(..) {
        match merged.last_mut() {
            Some(last) if burst.frame0 <= last.frame1 + gap => {
                last.frame1 = last.frame1.max(burst.frame1);
                last.bin0 = last.bin0.min(burst.bin0);
                last.bin1 = last.bin1.max(burst.bin1);
                last.cells += burst.cells;
                last.peak_db = last.peak_db.max(burst.peak_db);
            }
            _ => merged.push(burst),
        }
    }
    *bursts = merged;
}

/// Collect detections that share a band.
fn group_by_band(bursts: Vec<Burst>) -> Vec<Vec<Burst>> {
    let mut groups: Vec<Vec<Burst>> = Vec::new();
    for burst in bursts {
        match groups.iter_mut().find(|g| {
            let (lo, hi) = band_of(g);
            bands_overlap(lo, hi, burst.bin0, burst.bin1)
        }) {
            Some(group) => group.push(burst),
            None => groups.push(vec![burst]),
        }
    }
    groups
}

/// Whether two bin ranges are the same band.
///
/// Measured against the wider of the two, not the narrower: bursts of one
/// channel occupy nearly the same bins every time, so anything that only
/// overlaps a fraction of the wider is something else that happens to cross
/// it — a transient, or a broad signal a narrow one sits inside.
fn bands_overlap(a0: usize, a1: usize, b0: usize, b1: usize) -> bool {
    let lo = a0.max(b0);
    let hi = a1.min(b1);
    if hi <= lo {
        return false;
    }
    let overlap = hi - lo;
    let wider = (a1 - a0).max(b1 - b0).max(1);
    overlap * 2 >= wider
}

/// Turn each group of bursts into a channel, strongest first.
fn channels_from(
    groups: Vec<Vec<Burst>>,
    floor: &[f32],
    frames: usize,
    bins: usize,
) -> Vec<Channel> {
    let mut channels: Vec<Channel> = groups
        .into_iter()
        .map(|bursts| {
            let (bin0, bin1) = band_of(&bursts);
            let peak_db = bursts.iter().map(|b| b.peak_db).fold(f32::NEG_INFINITY, f32::max);
            let noise_db = median(&mut floor[bin0..bin1].to_vec());

            // Power adds across the cells that were actually above the floor;
            // the peak alone says nothing about how much of the band is in use.
            let power: f64 = bursts
                .iter()
                .map(|b| b.cells as f64 * 10.0_f64.powf(b.peak_db as f64 / 10.0))
                .sum();

            let on_frames: usize = bursts.iter().map(Burst::frames).sum();
            let duty = on_frames as f32 / frames.max(1) as f32;

            let mut starts: Vec<usize> = bursts.iter().map(|b| b.frame0).collect();
            starts.sort_unstable();
            let interval_frames = (starts.len() >= 3).then(|| {
                let mut gaps: Vec<f32> = starts.windows(2).map(|w| (w[1] - w[0]) as f32).collect();
                median(&mut gaps)
            });

            let continuous = duty > 0.95
                || (bursts.len() == 1 && bursts[0].frames() * 10 >= frames * 9);
            let spans_view = (bin1 - bin0) * 10 >= bins * 9;

            Channel {
                bin0,
                bin1,
                bursts,
                peak_db,
                noise_db,
                power_db: 10.0 * power.max(1e-30).log10() as f32,
                duty,
                interval_frames,
                continuous,
                spans_view,
            }
        })
        .collect();

    channels.sort_by(|a, b| b.power_db.total_cmp(&a.power_db));
    channels
}

fn band_of(bursts: &[Burst]) -> (usize, usize) {
    let lo = bursts.iter().map(|b| b.bin0).min().unwrap_or(0);
    let hi = bursts.iter().map(|b| b.bin1).max().unwrap_or(0);
    (lo, hi)
}

fn median(values: &mut [f32]) -> f32 {
    percentile(values, 0.5)
}

fn percentile(values: &mut [f32], p: f32) -> f32 {
    if values.is_empty() {
        return f32::NEG_INFINITY;
    }
    values.sort_unstable_by(f32::total_cmp);
    values[((values.len() - 1) as f32 * p.clamp(0.0, 1.0)) as usize]
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAMES: usize = 200;
    const BINS: usize = 128;
    const FLOOR: f32 = -90.0;

    struct Grid(Vec<f32>);

    impl Grid {
        fn new() -> Self {
            Grid(vec![FLOOR; FRAMES * BINS])
        }

        /// Paint a rectangle at `level`.
        fn burst(&mut self, frames: std::ops::Range<usize>, bins: std::ops::Range<usize>, level: f32) {
            for f in frames {
                for b in bins.clone() {
                    self.0[f * BINS + b] = level;
                }
            }
        }

        fn detect(&self, settings: &DetectSettings) -> Vec<Channel> {
            detect(&self.0, FRAMES, BINS, settings).channels
        }
    }

    #[test]
    fn a_keyed_channel_comes_back_as_bursts_with_a_rhythm() {
        let mut grid = Grid::new();
        for k in 0..5 {
            grid.burst(k * 40..k * 40 + 10, 40..60, -40.0);
        }

        let channels = grid.detect(&DetectSettings::default());
        assert_eq!(channels.len(), 1, "expected one channel, got {}", channels.len());

        let ch = &channels[0];
        assert_eq!(ch.bursts.len(), 5);
        assert_eq!((ch.bin0, ch.bin1), (40, 60));
        assert!((ch.mean_burst_frames() - 10.0).abs() < 0.01);
        assert_eq!(ch.interval_frames, Some(40.0));
        assert!((ch.duty - 0.25).abs() < 0.01, "duty {}", ch.duty);
        assert!((ch.snr_db() - 50.0).abs() < 0.5, "snr {}", ch.snr_db());
        assert!(!ch.continuous);
    }

    #[test]
    fn separate_bands_stay_separate() {
        let mut grid = Grid::new();
        grid.burst(10..30, 20..30, -30.0);
        grid.burst(10..30, 80..100, -50.0);

        let channels = grid.detect(&DetectSettings::default());
        assert_eq!(channels.len(), 2);
        // Strongest first: the wider, louder one leads.
        assert!(channels[0].peak_db > channels[1].peak_db);
        assert_eq!((channels[0].bin0, channels[0].bin1), (20, 30));
    }

    #[test]
    fn a_dip_inside_a_burst_does_not_split_it() {
        // Two frames of silence inside what is plainly one transmission.
        let mut grid = Grid::new();
        grid.burst(20..40, 50..70, -40.0);
        grid.burst(42..60, 50..70, -40.0);

        let bridged = grid.detect(&DetectSettings { bridge_frames: 3, ..Default::default() });
        assert_eq!(bridged[0].bursts.len(), 1, "gap of 2 was not bridged");
        assert_eq!((bridged[0].bursts[0].frame0, bridged[0].bursts[0].frame1), (20, 60));

        // With bridging off they are two bursts of the same channel, which is
        // the honest answer to a different question.
        let split = grid.detect(&DetectSettings { bridge_frames: 0, ..Default::default() });
        assert_eq!(split[0].bursts.len(), 2);
    }

    #[test]
    fn leakage_is_reported_as_continuous_not_as_traffic() {
        let mut grid = Grid::new();
        grid.burst(0..FRAMES, 64..65, -30.0);
        grid.burst(10..20, 20..40, -40.0);

        let channels = grid.detect(&DetectSettings { min_cells: 20, ..Default::default() });
        let dc = channels
            .iter()
            .find(|c| c.bin0 == 64)
            .expect("the always-on bin should still be detected");
        assert!(dc.continuous, "duty {} was not called continuous", dc.duty);

        // And it must not stop the real burst elsewhere from being found.
        assert!(channels.iter().any(|c| c.bin0 == 20 && !c.continuous));
    }

    #[test]
    fn a_carrier_that_never_stops_is_still_found() {
        // Its own history offers no quiet moment to measure a floor from, so
        // this only works if the estimate also looks across the spectrum.
        let mut grid = Grid::new();
        grid.burst(0..FRAMES, 30..34, -20.0);

        let channels = grid.detect(&DetectSettings::default());
        assert_eq!(channels.len(), 1, "the carrier was invisible to itself");
        assert!(channels[0].continuous);
        assert!((channels[0].snr_db() - 70.0).abs() < 1.0, "snr {}", channels[0].snr_db());
    }

    #[test]
    fn a_permanent_carrier_does_not_raise_the_bar_for_everything_else() {
        // A strong CW would drag a single global noise floor up by tens of dB
        // and hide the weak burst; per-bin floors leave it alone.
        let mut grid = Grid::new();
        grid.burst(0..FRAMES, 10..12, 0.0);
        grid.burst(50..70, 90..110, -75.0);

        let channels = grid.detect(&DetectSettings::default());
        assert!(
            channels.iter().any(|c| c.bin0 == 90),
            "the 15 dB burst was lost next to a 90 dB carrier",
        );
    }

    #[test]
    fn keying_transients_do_not_weld_channels_together() {
        // Two channels well apart, and the broadband step a transmitter makes
        // as it keys — a bright column crossing both. Without care the column
        // touches each of them and the three become one detection spanning the
        // whole spectrum, which is what a real capture full of bursts looks
        // like at every burst edge.
        let mut grid = Grid::new();
        for k in 0..4 {
            let start = 20 + k * 40;
            grid.burst(start..start + 20, 20..40, -40.0);
            grid.burst(start..start + 20, 80..100, -45.0);
            // The step lasts a few frames, since windows straddle the edge.
            grid.burst(start..start + 3, 0..BINS, -50.0);
        }

        let found = detect(&grid.0, FRAMES, BINS, &DetectSettings::default());
        assert_eq!(
            found.channels.len(),
            2,
            "expected two channels, got {}",
            found.channels.len(),
        );
        assert!(found.channels.iter().any(|c| (c.bin0, c.bin1) == (20, 40)));
        assert!(found.channels.iter().any(|c| (c.bin0, c.bin1) == (80, 100)));

        // The steps are not signals, but the reader should still be told the
        // capture is full of them.
        assert!(found.brief_detections > 0, "the steps were not dropped as brief");
    }

    #[test]
    fn a_wide_burst_is_not_mistaken_for_a_click() {
        // Zoomed onto a wide signal, its bursts fill the view — the same shape
        // a keying step makes in a single frame. Only their length tells them
        // apart, so nothing may key off width alone.
        let mut grid = Grid::new();
        for k in 0..3 {
            grid.burst(k * 60..k * 60 + 30, 4..124, -40.0);
        }

        let found = detect(&grid.0, FRAMES, BINS, &DetectSettings::default());
        assert_eq!(found.channels.len(), 1, "the wide bursts were thrown away");
        assert_eq!(found.channels[0].bursts.len(), 3);
    }

    #[test]
    fn noise_speckle_is_not_a_signal() {
        let mut grid = Grid::new();
        // A handful of hot cells, none of them an area.
        for (i, f) in (5..60).step_by(7).enumerate() {
            grid.burst(f..f + 1, (i * 9 + 3)..(i * 9 + 5), -40.0);
        }
        assert!(grid.detect(&DetectSettings::default()).is_empty());
    }

    #[test]
    fn a_sweep_is_one_detection_with_a_telling_fill_ratio() {
        // A chirp crossing the band: connected, since each frame's run touches
        // the next, but nothing like the rectangle its bounding box implies.
        let mut grid = Grid::new();
        for f in 20..120 {
            let bin = 10 + f - 20;
            grid.burst(f..f + 1, bin..bin + 2, -40.0);
        }

        let channels = grid.detect(&DetectSettings::default());
        assert_eq!(channels.len(), 1);
        assert_eq!(channels[0].bursts.len(), 1, "the sweep fragmented");
        assert!(
            channels[0].min_fill() < 0.1,
            "fill {} should give the sweep away",
            channels[0].min_fill(),
        );
    }

    #[test]
    fn a_capture_sized_grid_of_noise_stays_manageable() {
        // Noise crosses any threshold somewhere, so a real grid hands the
        // later stages tens of thousands of specks. Everything after the first
        // pass has to stay close to linear in that count, or opening a busy
        // capture wedges the display.
        let (frames, bins) = (1400, 2048);
        let mut data = vec![0.0_f32; frames * bins];
        let mut seed = 0x2545_F491_4F6C_DD1D_u64;
        for cell in &mut data {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            // Exponential in power, as thermal noise is, rather than uniform
            // in dB: the tail is what a detector actually has to survive.
            let u = ((seed >> 11) as f32 / (1_u64 << 53) as f32).max(1e-9);
            *cell = -90.0 + 10.0 * -u.ln().log10();
        }

        // Three channels of bursts on top of it.
        for k in 0..20 {
            let start = k * 70;
            for f in start..start + 30 {
                for b in 900..1300 {
                    data[f * bins + b] = -40.0;
                }
                for b in 1700..1800 {
                    data[f * bins + b] = -50.0;
                }
            }
        }

        let found = detect(&data, frames, bins, &DetectSettings::default());
        let real: Vec<&Channel> = found.channels.iter().filter(|c| !c.spans_view).collect();
        assert!(
            (1..=4).contains(&real.len()),
            "{} channels out of a grid holding two",
            real.len(),
        );
        assert!(real.iter().any(|c| c.bursts.len() >= 18));
    }

    #[test]
    fn an_empty_grid_detects_nothing() {
        assert!(detect(&[], 0, 0, &DetectSettings::default()).channels.is_empty());
        assert!(Grid::new().detect(&DetectSettings::default()).is_empty());
    }
}
