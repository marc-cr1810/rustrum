# Rustrum

An offline RF spectrum viewer for IQ captures — open a recording, see the whole
thing at once, and zoom in until the detail you need is actually resolved rather
than magnified.

Built on [egui]/wgpu with [rustfft]; no SDR hardware or network access involved.

## What it does

- **Spectrogram of the whole capture.** The file is analyzed once on a worker
  thread; the display keeps a time-axis mip pyramid so the overview averages
  rather than aliases.
- **Zoom that adds detail.** Magnify past what the first pass resolved and the
  visible slice is re-analyzed: a finer hop and shorter window along time, and a
  mix-and-decimate zoom-FFT along frequency, which shrinks the bin width by the
  decimation factor. Tones a few hundred hertz apart in a 2.4 MS/s capture
  separate cleanly.
- **PSD strip** beside the image, sharing its frequency axis: average, peak-hold
  and cursor traces over the visible time range.
- **Power-vs-time strip** below it, sharing the time axis: power in the visible
  band, with a min/max envelope so burst structure survives being zoomed out.
- **Signal detection.** On demand, the visible region is searched in both time
  and frequency: bursts are found as rectangles, grouped into channels, and
  listed with burst count, length, spacing and duty cycle. Clicking a row zooms
  to it. Threshold, gap bridging, minimum area and minimum duration are live
  knobs.
- **Markers and measurement.** Two markers with a delta readout — including
  1/Δt, which turns a pair of bursts into a repetition rate — and a dragged
  region reporting peak, 99% occupied bandwidth, −3 dB bandwidth, noise floor,
  SNR and integrated power.
- **SigMF sidecars** for sample rate, centre frequency and datatype, and format
  sniffing from the filename otherwise.

## Installing (Linux)

```bash
./install.sh
```

That builds the release binary and installs it, a desktop entry, an icon and
MIME globs for the unambiguous IQ extensions under `~/.local` — so Rustrum
appears in the applications menu and captures can be opened with it from a file
manager. Run it as root to install under `/usr/local` instead, or pass
`--prefix` for anywhere else:

```bash
./install.sh --prefix /opt/rustrum
```

Other options: `--no-build` installs the binary already in `target/release`,
`--destdir` stages the whole install under a directory and leaves the system's
desktop, MIME and icon databases untouched (for packagers), and `--uninstall`
removes everything a matching run installed.

The sources for the entry, icon and MIME globs live in [`packaging/`](packaging).
The desktop entry's `StartupWMClass` matches the app id set in
[`src/main.rs`](src/main.rs); keep the two in step or the window will not pair
with its launcher icon.

## Running

```bash
cargo run --release -- path/to/capture.cf32
```

The path is optional: `cargo run --release` opens empty, and files can be
dropped onto the window or opened from the toolbar. The file dialog lists every
extension the loader understands and opens in the directory the last capture
came from, which is remembered between runs.

Set the sample rate and centre frequency in the toolbar if the capture has no
`.sigmf-meta` beside it — they only affect the axis labels and the readouts, not
the analysis.

## Controls

| Input | Action |
| --- | --- |
| Scroll | Zoom (shift: time only, ctrl: frequency only) |
| Left-drag | Pan |
| Double-click | Reset zoom |
| Left-click | Place marker M1, snapping to the nearest peak |
| Shift-click | Place marker M2 |
| Alt-click | Place a marker exactly, without snapping |
| Right-drag | Select a region and measure it |
| Right-click | Clear the region |
| `Z` | Zoom to the selected region |
| `Esc` / `Delete` | Clear markers and selection |
| `G` | Grid |
| `P` | PSD strip |
| `T` | Power strip |
| `D` | Signals panel |
| `E` | Export the view |

## Exporting

`Export` in the toolbar, or `E`, writes out whatever is on screen in one of
three formats:

- **PNG** — the figure as an image. It is drawn again at the size you ask for
  rather than scaled up from the window, so exporting at twice the window
  resolves twice as much; `Match view`, `2x view` and `4x view` set the size
  from the display.
- **SVG** — the ticks, labels, traces and boxes as vectors, with only the
  spectrogram itself embedded as a raster, since that is pixels and nothing
  else. The labels stay text, so the figure scales to any page and can be
  relabelled in a drawing program.
- **CSV** — the dB values the picture was drawn from, on the same grid: one
  cell per pixel, the first column the frequency of the row and the header row
  the time of the column. Rows run from the top of the view down.

Four switches decide what goes around the image. *Axes, labels and colour
scale* off gives the spectrogram alone, edge to edge, with no frame — the
version to drop into a slide. *PSD and power strips* carries across whichever
of them the view has. *Grid lines* draws the axis grid over the image whether
or not it is on screen. *Detections, markers and the measured region* takes
the overlays with it. A caption naming the capture, its span, centre frequency,
FFT size and colormap can go under the figure, so a picture in a report still
says what it is a picture of.

The colours, dB range and contrast are the ones in use, and so is the zoom:
an export is the view, not the whole capture.

## Sample formats

`cu8` (rtl_sdr's offset-binary output), `sc8`, `sc16`, `sc32`, `fc32`, `fc64` —
all interleaved I/Q. The format is guessed from the file extension or from
tokens in the filename, and overridden by a SigMF `core:datatype` when one is
present. The toolbar has the final say.

## Finding signals

The detector works on the grid rather than on a time-average, because a keyed
signal is a run of bursts and averaging over time is exactly what throws that
away. Cells are compared against their own bin's noise floor — estimated from a
low percentile of that bin's history, capped a few dB above what most of the
spectrum sits at, so a permanent carrier is still found rather than becoming
its own floor. Cells that touch are joined into bursts, bursts in the same band
are collected into a channel, and each channel reports how often it keys.

Two things it deliberately does not do. It will not find a signal that both
never stops and fills most of the span, because there is nothing left to call
the noise. And it does not guess at shapes: a sweep comes back as one detection
whose bounding box it barely fills, and the panel says so rather than pretending
it is a channel.

Detection runs over the visible region only, on the same layer the image is
drawn from, and costs a few tens of milliseconds on a capture-sized grid — hence
being off until asked for.

## How the resolution model works

Time and frequency resolution trade against each other: a window of `N` samples
resolves `fs/N` in frequency and smears `N` samples in time, and no amount of
processing escapes that. What the viewer does is pick the trade to suit the
view.

The whole-file pass fixes one point on that curve. Zooming in along either axis
eventually magnifies it, at which point the display works out what would make
the view sharp — a slice of the file, a hop, a window length, and a decimation
factor for the band on screen — and asks the worker for it. The answer arrives
as a layer with its own time span, bin count and frequency extent, and the
renderer treats it exactly like the base data. Layers are levelled to a common
resolution bandwidth so the noise floor does not step when one takes over.

Two things bound how far the trade can be pushed. A window is never shortened
past the point where its bins would fill the rows on screen — beyond that the
image gains columns it cannot show and loses detail it could have — and zooming
stops once the view holds too few samples for even the shortest window to
describe, since past that there is no analysis left to ask for.

Both the memory a layer may occupy and the work behind it are bounded too; past
those limits the time axis is coarsened, since that is the axis a frequency zoom
cares least about. A decimated layer speaks only for the flat middle of the band
it extracted: panning to its edge hands back to the whole-file pass and asks for
the band now on screen, rather than showing the filter's skirt as if the signals
in it had faded.

## What a zoomed-out view is showing

A column of the image usually covers many analysis frames, and a row covers
many bins. Both are reduced by averaging the **power** they stand for, not the
dB values. The mean of the dB is the geometric mean of the power, which a brief
burst barely moves: one frame in sixteen at 25 dB over the floor lifts a dB
average by 1.6 dB and a power average by 13. Several pyramid levels deep —
which is where a whole capture on one screen reads from — that is the difference
between a burst you can see and one lost in the noise, and it is also what stops
two passes of the same emitter rendering at very different brightnesses
depending on how they happen to fall across the frames being collapsed.

The colour scale is anchored to the noise rather than to a low percentile. A
percentile has nothing under it to hold it in place: noise is Rayleigh, so its
own deep fades run 15–20 dB below its mean, and a capture taken wider than the
front end passes has dead bins at both edges of the span that are lower still.
Both drag the floor well under the level signals actually sit in, and the
picture then opens with its noise rendered a third of the way up the colour ramp
— a bright, busy background with only the top of the ramp left to tell signals
apart. The floor is instead set a little below the most common level in the
capture, which is its noise floor whatever else is in it, since a signal is by
definition the exception however loud it is. The auto button beside the dB
range in the status bar re-runs it.

## Layout

| Path | Contents |
| --- | --- |
| `src/dsp/` | FFT plans, windows, the decimating zoom-FFT front end, band measurement |
| `src/source/` | File reading, sample formats, SigMF metadata |
| `src/worker/` | The analysis thread and its commands |
| `src/ui/waterfall/` | Display state, layer storage, the detail planner, the renderer |
| `src/ui/` | Toolbar, strips, markers, theme |
| `src/export/` | The figure the view is laid out as, and the PNG, SVG and CSV writers |
| `packaging/` | Desktop entry, icon and MIME globs for `install.sh` |

## Tests

```bash
cargo test
```

The DSP has the tests worth having: a tone lands at the right bin and reads
0 dBFS; the decimator's passband is flat and its stopband rejects aliases by
more than 60 dB; the group delay cancels so zoomed frames stay put on the time
axis; and, end to end through real files and the real worker, a zoom-FFT
resolves two tones that the whole-file pass merges into one.

[egui]: https://github.com/emilk/egui
[rustfft]: https://github.com/ejmahler/RustFFT
