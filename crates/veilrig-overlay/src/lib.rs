//! A native, click-through screen overlay (X11 today; Windows and macOS backends plug into
//! [`surface`]).
//!
//! The AI cursor ([`cursor`]) and the top bar ([`bar`]) are separate small windows so they can
//! animate cheaply; this window carries boxes, arrows, captions.
//!
//! One window covers the screen. It is shaped to exactly the pixels we draw (on X11 that works
//! without a compositing manager and never hides your desktop), and takes no input, so everything
//! clicks through. The Stop button lives in the top bar.

pub mod bar;
pub mod cursor;
pub mod font;
pub mod md;
pub mod render;
pub mod surface;

use render::{Scene, render as render_scene};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use surface::Surface;
use veilrig_core::overlay::{Overlay, OverlayId, OverlayItem};
use veilrig_core::{Error, Result};

/// How long a click highlight stays on screen.
const HIGHLIGHT_TTL: Duration = Duration::from_millis(700);

enum Cmd {
    Draw(OverlayId, OverlayItem),
    Remove(OverlayId),
    Clear,
    Stop,
}

type StopCallback = Box<dyn Fn() + Send + Sync>;
type ConfirmCallback = Box<dyn Fn(bool) + Send + Sync>;
type MuteCallback = Box<dyn Fn() + Send + Sync>;

pub struct NativeOverlay {
    cursor: cursor::AiCursor,
    bar: bar::TopBar,
    tx: Mutex<mpsc::Sender<Cmd>>,
    next_id: AtomicU64,
    on_stop: Arc<Mutex<Option<StopCallback>>>,
    on_confirm: Arc<Mutex<Option<ConfirmCallback>>>,
    on_mute: Arc<Mutex<Option<MuteCallback>>>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl NativeOverlay {
    /// Connect to `display` (or `$DISPLAY`) and start the overlay thread.
    pub fn start(display: Option<&str>) -> Result<Arc<Self>> {
        let (w, h) = surface::screen_size(display)?;
        let scene_surface = Surface::new(display, w, h, false)?;
        let (tx, rx) = mpsc::channel();
        let on_stop: Arc<Mutex<Option<StopCallback>>> = Arc::new(Mutex::new(None));
        let cursor = cursor::AiCursor::start(display)?;
        let on_confirm: Arc<Mutex<Option<ConfirmCallback>>> = Arc::new(Mutex::new(None));
        let on_mute: Arc<Mutex<Option<MuteCallback>>> = Arc::new(Mutex::new(None));
        let bar = bar::TopBar::start(
            display,
            on_stop.clone(),
            on_confirm.clone(),
            on_mute.clone(),
        )?;
        let cb = on_stop.clone();
        let handle = std::thread::Builder::new()
            .name("veilrig-overlay".into())
            .spawn(move || {
                if let Err(e) = run(scene_surface, rx, cb) {
                    tracing::error!("overlay stopped: {e}");
                }
            })
            .map_err(Error::platform)?;
        Ok(Arc::new(Self {
            cursor,
            bar,
            tx: Mutex::new(tx),
            next_id: AtomicU64::new(1),
            on_stop,
            on_confirm,
            on_mute,
            thread: Mutex::new(Some(handle)),
        }))
    }

    fn send(&self, c: Cmd) -> Result<()> {
        self.tx
            .lock()
            .unwrap()
            .send(c)
            .map_err(|_| Error::platform("overlay thread is not running"))
    }

    /// Called (on the overlay thread) when the user clicks the on-screen Stop button.
    pub fn on_stop(&self, f: impl Fn() + Send + Sync + 'static) {
        *self.on_stop.lock().unwrap() = Some(Box::new(f));
    }

    /// Called (on the overlay thread) when the user clicks Allow (`true`) or Deny (`false`) on a
    /// question shown with [`set_confirm`](Self::set_confirm).
    pub fn on_confirm(&self, f: impl Fn(bool) + Send + Sync + 'static) {
        *self.on_confirm.lock().unwrap() = Some(Box::new(f));
    }

    /// Called (on the overlay thread) when the user clicks "Stop listening" in the top bar.
    pub fn on_stop_listening(&self, f: impl Fn() + Send + Sync + 'static) {
        *self.on_mute.lock().unwrap() = Some(Box::new(f));
    }

    /// Ask a question in the top bar with Allow / Deny buttons; `None` takes it away.
    pub fn set_confirm(&self, question: Option<String>) {
        self.bar.set_prompt(question);
    }

    /// Show or hide the Stop button in the top bar (the only part of the overlay that takes clicks).
    pub fn set_stop_button(&self, visible: bool) -> Result<()> {
        self.bar.set_stop_visible(visible);
        Ok(())
    }

    /// Show the pulsing mic indicator in the top bar (voice mode).
    pub fn set_listening(&self, on: bool) {
        self.bar.set_listening(on);
    }

    /// Stop the overlay thread and remove the window.
    pub fn shutdown(&self) {
        let _ = self.send(Cmd::Stop);
        if let Some(h) = self.thread.lock().unwrap().take() {
            let _ = h.join();
        }
    }
}

impl Drop for NativeOverlay {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl Overlay for NativeOverlay {
    fn draw(&self, item: OverlayItem) -> Result<OverlayId> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        match item {
            OverlayItem::Cursor { at } => self.cursor.move_to(at),
            OverlayItem::Click { at } => self.cursor.click(at),
            OverlayItem::Focus { rect } => self.bar.place_on(Some(rect)),
            OverlayItem::Bar { text } | OverlayItem::Status { text } => self.bar.set_text(text),
            OverlayItem::Reply { text } => self.bar.set_reply(Some(text)),
            other => self.send(Cmd::Draw(id, other))?,
        }
        Ok(id)
    }
    fn remove(&self, id: OverlayId) -> Result<()> {
        self.send(Cmd::Remove(id))
    }
    fn protected_rects(&self) -> Vec<veilrig_core::geometry::Rect> {
        self.bar.protected_rects()
    }
    fn clear(&self) -> Result<()> {
        self.cursor.hide();
        self.bar.set_text("");
        self.bar.set_reply(None);
        self.send(Cmd::Clear)
    }
}

struct Live {
    id: OverlayId,
    item: OverlayItem,
    expires: Option<Instant>,
}

fn run(
    mut surf: Surface,
    rx: mpsc::Receiver<Cmd>,
    _on_stop: Arc<Mutex<Option<StopCallback>>>,
) -> Result<()> {
    let (w, h) = (surf.w, surf.h);
    let mut items: Vec<Live> = vec![];
    let mut dirty = true;

    loop {
        let timeout = if dirty {
            Duration::ZERO
        } else {
            Duration::from_millis(15)
        };
        match rx.recv_timeout(timeout) {
            Ok(first) => {
                let mut cmds = vec![first];
                // Coalesce bursts of commands before repainting.
                while let Ok(more) = rx.try_recv() {
                    cmds.push(more);
                }
                for cmd in cmds {
                    match cmd {
                        Cmd::Draw(id, item) => {
                            if matches!(item, OverlayItem::Status { .. }) {
                                items.retain(|l| !matches!(l.item, OverlayItem::Status { .. }));
                            }
                            let expires = matches!(item, OverlayItem::Highlight { .. })
                                .then(|| Instant::now() + HIGHLIGHT_TTL);
                            items.push(Live { id, item, expires });
                        }
                        Cmd::Remove(id) => items.retain(|l| l.id != id),
                        Cmd::Clear => items.clear(),
                        Cmd::Stop => {
                            let _ = surf.hide();
                            return Ok(());
                        }
                    }
                }
                dirty = true;
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }

        let now = Instant::now();
        let before = items.len();
        items.retain(|l| l.expires.is_none_or(|t| t > now));
        if items.len() != before {
            dirty = true;
        }

        if dirty {
            dirty = false;
            let visible: Vec<OverlayItem> = items.iter().map(|l| l.item.clone()).collect();
            let scene = Scene {
                items: &visible,
                stop_button: false, // the Stop button lives in the top bar now
            };
            let pm = render_scene(&scene, w, h)
                .ok_or_else(|| Error::platform("cannot allocate overlay buffer"))?;
            if render::is_empty(&pm) {
                surf.hide()?;
            } else {
                surf.present(&pm)?;
                surf.show()?;
            }
        }

        // Repaint on expose; this window takes no clicks.
        let _ = surf.events()?;
    }
    let _ = surf.hide();
    Ok(())
}

/// The old name of [`NativeOverlay`], kept so existing callers keep compiling.
pub type X11Overlay = NativeOverlay;
