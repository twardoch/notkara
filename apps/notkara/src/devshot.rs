//! Development aid: save pictures of the window without screen-recording permission.
//!
//! `NOTKARA_SCREENSHOT="2:/tmp/a.png,5:/tmp/b.png:settings"` takes a screenshot 2 s after
//! start, then one at 5 s with the settings sheet open, then quits the normal way. Combine with
//! `NOTKARA_DEMO=1` (and `NOTKARA_LANG=pl`) to capture every state.

use eframe::egui;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// One planned screenshot.
#[derive(Debug, Clone, PartialEq)]
pub struct Shot {
    pub at: Duration,
    pub path: PathBuf,
    pub settings: bool,
}

/// Parse `secs:path[:settings]` items separated by commas.
pub fn parse(spec: &str) -> Vec<Shot> {
    spec.split(',')
        .filter_map(|item| {
            let mut parts = item.trim().splitn(2, ':');
            let at = parts.next()?.trim().parse::<f32>().ok()?;
            let rest = parts.next()?;
            let (path, settings) = match rest.strip_suffix(":settings") {
                Some(p) => (p, true),
                None => (rest, false),
            };
            Some(Shot { at: Duration::from_secs_f32(at.max(0.0)), path: PathBuf::from(path), settings })
        })
        .collect()
}

/// The screenshot plan of this run.
pub struct DevShots {
    shots: Vec<Shot>,
    start: Instant,
    /// Index of the next shot to request.
    next: usize,
    /// Shots saved (written by the callback thread).
    saved: Arc<AtomicUsize>,
}

impl DevShots {
    pub fn from_env() -> Option<DevShots> {
        let shots = parse(&std::env::var("NOTKARA_SCREENSHOT").ok()?);
        (!shots.is_empty()).then(|| DevShots { shots, start: Instant::now(), next: 0, saved: Arc::new(AtomicUsize::new(0)) })
    }

    /// Whether the settings sheet should be open now: as the oldest shot not saved yet wants.
    pub fn wants_settings(&self) -> Option<bool> {
        self.shots.get(self.saved.load(Ordering::SeqCst)).map(|s| s.settings)
    }

    /// Call every frame. Returns true when every shot is saved (time to quit).
    pub fn tick(&mut self, ctx: &egui::Context) -> bool {
        if let Some(shot) = self.shots.get(self.next)
            && self.start.elapsed() >= shot.at
        {
            let path = shot.path.clone();
            let saved = self.saved.clone();
            let repaint = ctx.clone();
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::ScreenshotCallback::new(move |image| {
                let [w, h] = image.size;
                let bytes: Vec<u8> = image.pixels.iter().flat_map(|c| c.to_array()).collect();
                match image::RgbaImage::from_raw(w as u32, h as u32, bytes).map(|img| img.save(&path)) {
                    Some(Ok(())) => log::info!("screenshot saved: {}", path.display()),
                    Some(Err(e)) => log::error!("screenshot {}: {e}", path.display()),
                    None => log::error!("screenshot {}: bad image size", path.display()),
                }
                saved.fetch_add(1, Ordering::SeqCst);
                repaint.request_repaint();
            })));
            self.next += 1;
        }
        ctx.request_repaint_after(Duration::from_millis(50));
        self.saved.load(Ordering::SeqCst) >= self.shots.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_plan() {
        let shots = parse("2:/tmp/a.png, 4.5:/tmp/b.png:settings,bad");
        assert_eq!(shots.len(), 2);
        assert_eq!(shots[0], Shot { at: Duration::from_secs(2), path: "/tmp/a.png".into(), settings: false });
        assert!(shots[1].settings);
        assert_eq!(shots[1].path, PathBuf::from("/tmp/b.png"));
    }
}
