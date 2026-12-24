//! The floating top bar: a mic indicator, what Veilrig is doing (or hearing), and Stop.

use crate::font;
use crate::md;
use crate::surface::{Surface, SurfaceEvent};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tiny_skia::{FillRule, Paint, PathBuilder, Pixmap, Stroke, Transform};
use veilrig_core::Result;
use veilrig_core::geometry::Rect;
use veilrig_core::overlay::Color;

pub const W: u32 = 720;
pub const H: u32 = 48;
/// The window is tall enough for the longest reply; the part below the pill is transparent
/// (outside the window shape), so a one-line bar still looks like a one-line bar.
pub const MAX_H: u32 = 200;
const LINE_H: f32 = 21.0;
const REPLY_SIZE: f32 = 15.0;
const REPLY_MAX_LINES: usize = 7;
pub const TOP_MARGIN: i32 = 12;

const FILL: Color = Color(24, 24, 32, 255);
const EDGE: Color = Color(66, 70, 78, 255);
const TEXT: Color = Color(231, 229, 223, 255);
const MUTED: Color = Color(141, 146, 152, 255);
const BONE: Color = Color(227, 223, 211, 255);
const STOP: Color = Color(224, 93, 79, 255);
const INK: Color = Color(26, 14, 12, 255);
const AMBER: Color = Color(210, 168, 92, 255);
const RAISED: Color = Color(52, 56, 62, 255);

/// Where the Stop button sits inside the bar window.
pub fn stop_rect() -> Rect {
    Rect::new(W as i32 - 98, 9, 84, 30)
}

/// The "Stop listening" button, shown while the microphone is on; it sits left of Stop (or at the
/// right end when there is no Stop button).
pub fn mic_rect(stop: bool) -> Rect {
    let right = if stop {
        W as i32 - 98 - 8
    } else {
        W as i32 - 14
    };
    Rect::new(right - 124, 9, 124, 30)
}

/// The Allow button, shown while a question is pending (where Stop normally is).
pub fn allow_rect() -> Rect {
    Rect::new(W as i32 - 98, 9, 84, 30)
}

/// The Deny button, left of Allow.
pub fn deny_rect() -> Rect {
    Rect::new(W as i32 - 98 - 92, 9, 84, 30)
}

/// Where the bar window sits on a screen of the given width.
pub fn position(screen_w: u32) -> (i32, i32) {
    position_on(Rect::new(0, 0, screen_w, 0))
}

/// Where the bar window sits when centred at the top of `monitor` (never off its left edge).
pub fn position_on(monitor: Rect) -> (i32, i32) {
    (
        monitor.x + ((monitor.width as i32 - W as i32) / 2).max(0),
        monitor.y + TOP_MARGIN,
    )
}

/// Window-relative rectangles moved to where the bar window sits on screen.
fn screen_rects(rects: &[Rect], origin: (i32, i32)) -> Vec<Rect> {
    rects
        .iter()
        .map(|r| Rect::new(r.x + origin.0, r.y + origin.1, r.width, r.height))
        .collect()
}

fn paint(c: Color) -> Paint<'static> {
    let mut p = Paint::default();
    p.set_color_rgba8(c.0, c.1, c.2, 255);
    p.anti_alias = true;
    p
}

fn rrect(x: f32, y: f32, w: f32, h: f32, r: f32) -> Option<tiny_skia::Path> {
    let k = 0.552_284_8 * r;
    let mut pb = PathBuilder::new();
    pb.move_to(x + r, y);
    pb.line_to(x + w - r, y);
    pb.cubic_to(x + w - r + k, y, x + w, y + r - k, x + w, y + r);
    pb.line_to(x + w, y + h - r);
    pb.cubic_to(x + w, y + h - r + k, x + w - r + k, y + h, x + w - r, y + h);
    pb.line_to(x + r, y + h);
    pb.cubic_to(x + r - k, y + h, x, y + h - r + k, x, y + h - r);
    pb.line_to(x, y + r);
    pb.cubic_to(x, y + r - k, x + r - k, y, x + r, y);
    pb.close();
    pb.finish()
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct BarState {
    pub text: String,
    pub listening: bool,
    pub stop: bool,
    /// A question waiting for Allow / Deny. It replaces the text and the Stop button.
    pub prompt: Option<String>,
    /// The AI's answer, as Markdown (bold, lists, ...). The bar grows to fit it.
    pub reply: Option<String>,
}

impl BarState {
    /// Is the "Stop listening" button showing? (A question or an answer takes the bar over.)
    pub fn mic_button(&self) -> bool {
        self.listening && self.prompt.is_none() && self.reply_lines().is_none()
    }

    pub fn visible(&self) -> bool {
        !self.text.is_empty() || self.listening || self.prompt.is_some() || self.reply.is_some()
    }

    /// The laid-out reply, when one is showing (a question takes priority).
    fn reply_lines(&self) -> Option<Vec<md::Line>> {
        let r = self.reply.as_ref().filter(|_| self.prompt.is_none())?;
        let l = md::layout(r, REPLY_SIZE, W as f32 - 26.0 - 50.0, REPLY_MAX_LINES);
        (!l.is_empty()).then_some(l)
    }

    /// Height of the pill: one line's worth, or as tall as the reply needs.
    pub fn height(&self) -> u32 {
        match self.reply_lines() {
            Some(l) => ((l.len() as f32 * LINE_H + 24.0).ceil() as u32).clamp(H, MAX_H),
            None => H,
        }
    }
}

/// How long a reply stays up: long enough to read, but it is only a glance.
fn reply_duration(text: &str) -> Duration {
    let ms = 4_000 + 55 * text.chars().count() as u64;
    Duration::from_millis(ms.clamp(6_000, 25_000))
}

fn button(pm: &mut Pixmap, r: Rect, fill: Color, label: &str, ink: Color) {
    if let Some(p) = rrect(r.x as f32, r.y as f32, r.width as f32, r.height as f32, 7.0) {
        pm.fill_path(
            &p,
            &paint(fill),
            FillRule::Winding,
            Transform::identity(),
            None,
        );
    }
    let tw = font::measure(label, 14.0);
    font::draw(
        pm,
        r.x as f32 + (r.width as f32 - tw) / 2.0,
        r.y as f32 + r.height as f32 / 2.0,
        14.0,
        label,
        ink,
    );
}

fn reply_h(lines: &Option<Vec<md::Line>>) -> f32 {
    lines.as_ref().map_or(0.0, |l| l.len() as f32 * LINE_H)
}

fn draw_reply(pm: &mut Pixmap, lines: &[md::Line], top: f32) {
    let space = font::measure(" ", REPLY_SIZE);
    for (i, l) in lines.iter().enumerate() {
        let cy = top + (i as f32 + 0.5) * LINE_H;
        if let Some((mx, m)) = &l.marker {
            font::draw(pm, 50.0 + mx, cy, REPLY_SIZE, m, MUTED);
        }
        let mut x = 50.0 + l.x;
        for (w, st) in &l.words {
            let color = if st.code {
                AMBER
            } else if st.bold {
                Color(255, 254, 250, 255)
            } else if st.italic {
                BONE
            } else {
                TEXT
            };
            font::draw_styled(pm, x, cy, REPLY_SIZE, w, color, st.bold);
            x += font::measure_styled(w, REPLY_SIZE, st.bold) + space;
        }
    }
}

/// `pulse` in 0..1 animates the mic ring while listening.
pub fn render(s: &BarState, pulse: f32) -> Pixmap {
    let mut pm = Pixmap::new(W, MAX_H).expect("pixmap");
    let reply = s.reply_lines();
    let (w, h) = (W as f32, s.height() as f32);
    if let Some(p) = rrect(0.5, 0.5, w - 1.0, h - 1.0, (h / 2.0).min(24.0) - 0.5) {
        pm.fill_path(
            &p,
            &paint(FILL),
            FillRule::Winding,
            Transform::identity(),
            None,
        );
        pm.stroke_path(
            &p,
            &paint(if s.prompt.is_some() { AMBER } else { EDGE }),
            &Stroke {
                width: if s.prompt.is_some() { 2.0 } else { 1.0 },
                ..Default::default()
            },
            Transform::identity(),
            None,
        );
    }
    // Indicator: pulsing red while listening, a steady bone dot while working.
    let (cx, cy) = (
        27.0,
        if reply.is_some() {
            (h - reply_h(&reply)) / 2.0 + LINE_H / 2.0
        } else {
            h / 2.0
        },
    );
    let mut pb = PathBuilder::new();
    if s.listening {
        pb.push_circle(cx, cy, 5.5);
        if let Some(p) = pb.finish() {
            pm.fill_path(
                &p,
                &paint(STOP),
                FillRule::Winding,
                Transform::identity(),
                None,
            );
        }
        let mut pb = PathBuilder::new();
        pb.push_circle(cx, cy, 8.0 + pulse * 5.0);
        if let Some(p) = pb.finish() {
            pm.stroke_path(
                &p,
                &paint(STOP),
                &Stroke {
                    width: (2.0 - pulse * 1.2).max(0.8),
                    ..Default::default()
                },
                Transform::identity(),
                None,
            );
        }
    } else {
        pb.push_circle(cx, cy, 4.0);
        if let Some(p) = pb.finish() {
            pm.fill_path(
                &p,
                &paint(BONE),
                FillRule::Winding,
                Transform::identity(),
                None,
            );
        }
    }
    if let Some(lines) = &reply {
        draw_reply(&mut pm, lines, (h - reply_h(&reply)) / 2.0);
        return pm;
    }
    let right = if s.prompt.is_some() {
        w - 204.0
    } else if s.stop {
        w - 112.0
    } else {
        w - 26.0
    };
    let right = if s.mic_button() {
        mic_rect(s.stop).x as f32 - 14.0
    } else {
        right
    };
    let max_w = right - 50.0;
    let (text, color) = if let Some(q) = &s.prompt {
        (q.clone(), TEXT)
    } else if s.text.is_empty() {
        ("Listening…".to_string(), MUTED)
    } else {
        (s.text.clone(), TEXT)
    };
    font::draw(
        &mut pm,
        50.0,
        h / 2.0,
        15.0,
        &font::fit(&text, 15.0, max_w),
        color,
    );
    if s.mic_button() {
        button(&mut pm, mic_rect(s.stop), RAISED, "Stop listening", TEXT);
    }
    if s.prompt.is_some() {
        button(&mut pm, deny_rect(), RAISED, "Deny", TEXT);
        button(&mut pm, allow_rect(), BONE, "Allow", INK);
    } else if s.stop {
        let r = stop_rect();
        if let Some(p) = rrect(r.x as f32, r.y as f32, r.width as f32, r.height as f32, 7.0) {
            pm.fill_path(
                &p,
                &paint(STOP),
                FillRule::Winding,
                Transform::identity(),
                None,
            );
        }
        let tw = font::measure("Stop", 14.0);
        font::draw(
            &mut pm,
            r.x as f32 + (r.width as f32 - tw) / 2.0,
            r.y as f32 + r.height as f32 / 2.0,
            14.0,
            "Stop",
            INK,
        );
    }
    pm
}

type StopCallback = Box<dyn Fn() + Send + Sync>;
/// Called with `true` for Allow and `false` for Deny.
type ConfirmCallback = Box<dyn Fn(bool) + Send + Sync>;
/// Called when the user clicks "Stop listening".
type MuteCallback = Box<dyn Fn() + Send + Sync>;

enum Cmd {
    Text(String),
    Listening(bool),
    Stop(bool),
    /// Ask this question with Allow / Deny buttons (`None` takes it away).
    Prompt(Option<String>),
    /// Show the AI's answer (Markdown) for a while; `None` takes it away.
    Reply(Option<String>),
    /// Put the bar on this monitor (`None` = follow the mouse pointer).
    Place(Option<Rect>),
    Quit,
}

pub struct TopBar {
    tx: Sender<Cmd>,
    /// Screen rectangles of the buttons showing right now (the agent must not click them).
    guard: Arc<Mutex<Vec<Rect>>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl TopBar {
    pub fn start(
        display: Option<&str>,
        on_stop: Arc<Mutex<Option<StopCallback>>>,
        on_confirm: Arc<Mutex<Option<ConfirmCallback>>>,
        on_mute: Arc<Mutex<Option<MuteCallback>>>,
    ) -> Result<Self> {
        let surf = Surface::new(display, W, MAX_H, true)?;
        let (tx, rx) = mpsc::channel();
        let guard: Arc<Mutex<Vec<Rect>>> = Arc::default();
        let run_guard = guard.clone();
        let thread = std::thread::Builder::new()
            .name("veilrig-top-bar".into())
            .spawn(move || {
                if let Err(e) = run(surf, rx, on_stop, on_confirm, on_mute, run_guard) {
                    tracing::error!("top bar stopped: {e}");
                }
            })
            .map_err(veilrig_core::Error::platform)?;
        Ok(Self {
            tx,
            guard,
            thread: Some(thread),
        })
    }

    /// Where the bar's buttons are on screen right now (empty while the bar is hidden).
    pub fn protected_rects(&self) -> Vec<Rect> {
        self.guard.lock().unwrap().clone()
    }

    pub fn set_text(&self, t: impl Into<String>) {
        let _ = self.tx.send(Cmd::Text(t.into()));
    }

    pub fn set_listening(&self, on: bool) {
        let _ = self.tx.send(Cmd::Listening(on));
    }

    /// Keep the bar on this monitor until it hides; `None` makes it follow the pointer again.
    pub fn place_on(&self, monitor: Option<Rect>) {
        let _ = self.tx.send(Cmd::Place(monitor));
    }

    pub fn set_stop_visible(&self, on: bool) {
        let _ = self.tx.send(Cmd::Stop(on));
    }

    /// Show the AI's answer, Markdown allowed. It goes away by itself, on a click, or when new
    /// status text arrives.
    pub fn set_reply(&self, text: Option<String>) {
        let _ = self.tx.send(Cmd::Reply(text));
    }

    /// Show (or clear) a question with Allow / Deny buttons.
    pub fn set_prompt(&self, q: Option<String>) {
        let _ = self.tx.send(Cmd::Prompt(q));
    }
}

impl Drop for TopBar {
    fn drop(&mut self) {
        let _ = self.tx.send(Cmd::Quit);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn run(
    mut surf: Surface,
    rx: mpsc::Receiver<Cmd>,
    on_stop: Arc<Mutex<Option<StopCallback>>>,
    on_confirm: Arc<Mutex<Option<ConfirmCallback>>>,
    on_mute: Arc<Mutex<Option<MuteCallback>>>,
    guard: Arc<Mutex<Vec<Rect>>>,
) -> Result<()> {
    let mut st = BarState::default();
    let mut placed: Option<Rect> = None;
    let mut last_pos = (i32::MIN, i32::MIN);
    let mut was_visible = false;
    let mut dirty = false;
    let mut reply_until: Option<Instant> = None;
    let started = Instant::now();
    let quit = AtomicBool::new(false);
    while !quit.load(Ordering::SeqCst) {
        let wait = if st.listening {
            Duration::from_millis(60)
        } else {
            Duration::from_millis(150)
        };
        match rx.recv_timeout(wait) {
            Ok(first) => {
                let mut cmds = vec![first];
                while let Ok(c) = rx.try_recv() {
                    cmds.push(c);
                }
                for c in cmds {
                    match c {
                        Cmd::Text(t) => {
                            // New status text means work resumed: the old answer is stale.
                            if !t.is_empty() {
                                st.reply = None;
                            }
                            st.text = t;
                        }
                        Cmd::Reply(r) => {
                            reply_until = r.as_deref().map(|t| Instant::now() + reply_duration(t));
                            st.reply = r.filter(|t| !t.trim().is_empty());
                            if st.reply.is_none() {
                                reply_until = None;
                            }
                        }
                        Cmd::Listening(l) => st.listening = l,
                        Cmd::Stop(s) => st.stop = s,
                        Cmd::Prompt(q) => st.prompt = q,
                        Cmd::Place(r) => placed = r,
                        Cmd::Quit => quit.store(true, Ordering::SeqCst),
                    }
                }
                dirty = true;
            }
            Err(RecvTimeoutError::Timeout) => {
                if reply_until.is_some_and(|t| Instant::now() >= t) {
                    reply_until = None;
                    st.reply = None;
                    dirty = true;
                }
                if st.listening && st.visible() {
                    dirty = true; // pulse animation
                }
            }
            Err(RecvTimeoutError::Disconnected) => break,
        }
        if dirty {
            dirty = false;
            if st.visible() {
                // Centre on the chosen monitor, or the one the pointer is on. Re-read on every
                // repaint so docking/undocking and moving between screens just work.
                let monitor = placed.unwrap_or_else(|| {
                    let mons = surf.monitors();
                    surf.pointer()
                        .and_then(|p| veilrig_core::monitors::monitor_at(&mons, p))
                        .or_else(|| veilrig_core::monitors::primary(&mons))
                        .and_then(|i| mons.iter().find(|m| m.index == i).map(|m| m.rect))
                        .unwrap_or(Rect::new(0, 0, surf.screen.0, surf.screen.1))
                });
                let pos = position_on(monitor);
                if pos != last_pos {
                    surf.move_to(pos.0, pos.1)?;
                    last_pos = pos;
                }
                let pulse = (started.elapsed().as_secs_f32() * 1.1) % 1.0;
                surf.present(&render(&st, pulse))?;
                let reply_rect = Rect::new(0, 0, W, st.height());
                let buttons = if st.prompt.is_some() {
                    vec![deny_rect(), allow_rect()]
                } else if st.reply_lines().is_some() {
                    vec![] // a click on the answer only dismisses it: harmless
                } else {
                    let mut r = vec![];
                    if st.stop {
                        r.push(stop_rect());
                    }
                    if st.mic_button() {
                        r.push(mic_rect(st.stop));
                    }
                    r
                };
                *guard.lock().unwrap() = screen_rects(&buttons, pos);
                if buttons.is_empty() && st.prompt.is_none() && st.reply_lines().is_some() {
                    surf.set_input(&[reply_rect])?; // a click anywhere on the answer dismisses it
                } else {
                    surf.set_input(&buttons)?;
                }
                surf.show()?;
                was_visible = true;
            } else {
                guard.lock().unwrap().clear();
                surf.hide()?;
                // Forget the monitor only after the bar has really been shown and is now going
                // away; a placement that arrives *before* the first text must survive.
                if was_visible {
                    placed = None;
                    last_pos = (i32::MIN, i32::MIN);
                }
                was_visible = false;
            }
        }
        for ev in surf.events()? {
            let SurfaceEvent::Press(p) = ev;
            {
                if st.prompt.is_none() && st.reply_lines().is_some() {
                    st.reply = None;
                    reply_until = None;
                    dirty = true;
                } else if st.prompt.is_some() {
                    let answer = if allow_rect().contains(p) {
                        Some(true)
                    } else if deny_rect().contains(p) {
                        Some(false)
                    } else {
                        None
                    };
                    if let (Some(a), Some(cb)) = (answer, on_confirm.lock().unwrap().as_ref()) {
                        cb(a);
                    }
                } else if st.stop && stop_rect().contains(p) {
                    if let Some(cb) = on_stop.lock().unwrap().as_ref() {
                        cb();
                    }
                } else if st.mic_button()
                    && mic_rect(st.stop).contains(p)
                    && let Some(cb) = on_mute.lock().unwrap().as_ref()
                {
                    cb();
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn px(pm: &Pixmap, x: u32, y: u32) -> [u8; 4] {
        let i = ((y * pm.width() + x) * 4) as usize;
        pm.data()[i..i + 4].try_into().unwrap()
    }

    #[test]
    fn button_rects_move_to_screen_coordinates() {
        let r = screen_rects(&[stop_rect()], (1000, 12));
        assert_eq!(r[0].x, 1000 + stop_rect().x);
        assert_eq!(r[0].y, 12 + stop_rect().y);
        assert_eq!(r[0].width, stop_rect().width);
    }

    #[test]
    fn pill_shape_and_stop_button() {
        let s = BarState {
            text: "Clicking at 10, 20".into(),
            listening: false,
            stop: true,
            prompt: None,
            reply: None,
        };
        let pm = render(&s, 0.0);
        assert_eq!(px(&pm, 0, 0)[3], 0, "corner is cut by the pill");
        assert_eq!(px(&pm, W / 2, H / 2)[3], 255, "body is filled");
        let r = stop_rect();
        assert_eq!(
            px(&pm, (r.x + 4) as u32, (r.y + 4) as u32)[..3],
            [224, 93, 79]
        );
        let no_stop = render(
            &BarState {
                stop: false,
                ..s.clone()
            },
            0.0,
        );
        assert_eq!(
            px(&no_stop, (r.x + 4) as u32, (r.y + 4) as u32)[..3],
            [24, 24, 32]
        );
    }

    #[test]
    fn a_question_shows_allow_and_deny_instead_of_stop() {
        let s = BarState {
            text: "working".into(),
            listening: false,
            stop: true,
            prompt: Some("Allow? this presses the button \"Send\"".into()),
            reply: None,
        };
        assert!(s.visible());
        let pm = render(&s, 0.0);
        let (a, d, st) = (allow_rect(), deny_rect(), stop_rect());
        // Allow is the bone-coloured button, Deny the grey one, and the red Stop is gone.
        assert_eq!(
            px(&pm, (a.x + 4) as u32, (a.y + 4) as u32)[..3],
            [227, 223, 211]
        );
        assert_eq!(
            px(&pm, (d.x + 4) as u32, (d.y + 4) as u32)[..3],
            [52, 56, 62]
        );
        assert_ne!(
            px(&pm, (st.x + 4) as u32, (st.y + 4) as u32)[..3],
            [224, 93, 79]
        );
        // The two buttons do not overlap each other or leave the bar.
        assert!(d.x + d.width as i32 <= a.x && a.x + a.width as i32 <= W as i32);
        // The edge turns amber so it is noticed.
        assert_eq!(px(&pm, W / 2, 0)[..3], [210, 168, 92]);
        // A question alone is enough to show the bar.
        assert!(
            BarState {
                prompt: Some("x".into()),
                ..Default::default()
            }
            .visible()
        );
    }

    #[test]
    fn listening_shows_a_stop_listening_button_that_never_covers_stop() {
        let s = BarState {
            listening: true,
            stop: true,
            ..Default::default()
        };
        assert!(s.mic_button());
        let (m, st) = (mic_rect(true), stop_rect());
        assert!(m.x + m.width as i32 <= st.x, "left of Stop, not on it");
        let pm = render(&s, 0.0);
        assert_eq!(
            px(&pm, (m.x + 4) as u32, (m.y + 4) as u32)[..3],
            [52, 56, 62]
        );
        // Alone, it takes the right end; a question or an answer hides it.
        let alone = mic_rect(false);
        assert!(alone.x + alone.width as i32 <= W as i32);
        assert!(
            !BarState {
                listening: false,
                ..s.clone()
            }
            .mic_button()
        );
        assert!(
            !BarState {
                prompt: Some("Allow?".into()),
                ..s.clone()
            }
            .mic_button()
        );
        assert!(
            !BarState {
                reply: Some("Done".into()),
                ..s
            }
            .mic_button()
        );
    }

    #[test]
    fn listening_dot_is_red_and_pulses() {
        let s = BarState {
            text: String::new(),
            listening: true,
            stop: false,
            prompt: None,
            reply: None,
        };
        let a = render(&s, 0.0);
        let b = render(&s, 0.9);
        assert_eq!(px(&a, 27, 24)[..3], [224, 93, 79]);
        assert_ne!(a.data(), b.data());
        assert!(s.visible());
        assert!(!BarState::default().visible());
    }

    #[test]
    fn a_reply_grows_the_pill_and_shows_bold_and_lists() {
        let s = BarState {
            reply: Some("Found **3 files**:\n- a.txt\n- b.txt\n- c.txt".into()),
            ..Default::default()
        };
        assert!(s.visible());
        assert_eq!(s.reply_lines().unwrap().len(), 4);
        assert!(s.height() > H && s.height() <= MAX_H);
        let pm = render(&s, 0.0);
        assert_eq!((pm.width(), pm.height()), (W, MAX_H));
        assert_eq!(px(&pm, W / 2, s.height() / 2)[3], 255, "body is filled");
        assert_eq!(
            px(&pm, W / 2, s.height() + 6)[3],
            0,
            "below the pill is outside the shape"
        );
        // A short answer stays a one-line bar, and a question takes priority over it.
        let one = BarState {
            reply: Some("Done.".into()),
            ..Default::default()
        };
        assert_eq!(one.height(), H);
        let q = BarState {
            prompt: Some("Allow?".into()),
            ..s
        };
        assert!(q.reply_lines().is_none());
    }

    #[test]
    fn reply_stays_up_longer_when_it_is_longer() {
        assert!(reply_duration("ok") >= Duration::from_secs(6));
        assert!(reply_duration(&"x".repeat(300)) > reply_duration("ok"));
        assert!(reply_duration(&"x".repeat(5000)) <= Duration::from_secs(25));
    }

    #[test]
    fn bar_centres_on_the_given_monitor() {
        // second monitor of a 3840-wide desktop
        assert_eq!(
            position_on(Rect::new(1920, 0, 1920, 1080)),
            (1920 + 600, TOP_MARGIN)
        );
        assert_eq!(position_on(Rect::new(0, 0, 1920, 1080)), (600, TOP_MARGIN));
        // a monitor narrower than the bar: pinned to its left edge, not the neighbour's
        assert_eq!(position_on(Rect::new(1000, 30, 500, 400)).0, 1000);
        assert_eq!(
            position_on(Rect::new(-1280, 0, 1280, 1024)),
            (-1280 + 280, TOP_MARGIN)
        );
    }

    #[test]
    fn centred_position() {
        assert_eq!(position(1920), (600, TOP_MARGIN));
        assert_eq!(position(300).0, 0);
    }
}
