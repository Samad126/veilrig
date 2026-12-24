//! Turns [`Action`]s into platform calls, applying safety policy, pacing and redaction.

use crate::a11y::{A11yNode, node_at, usable_nodes};
use crate::action::{Action, ActionOutcome, MouseButton, WindowOp};
use crate::config::{InputMode, SpeedProfile};
use crate::error::{Error, Result};
use crate::frame::Frame;
use crate::geometry::{Point, Rect};
use crate::overlay::{Overlay, OverlayItem, hits_protected};
use crate::platform::Platform;
use crate::safety::{SafetyPolicy, Verdict};
use serde_json::json;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Decides what to do when the policy asks for confirmation.
pub trait Confirmer: Send + Sync {
    fn confirm(&self, action: &Action, reason: &str) -> bool;

    /// Like [`confirm`](Confirmer::confirm), but a confirmer that waits for a person should give
    /// up (answer no) as soon as `stop` is set, so stopping a session never leaves it stuck on a
    /// question. The default ignores the flag.
    fn confirm_until(&self, action: &Action, reason: &str, _stop: &AtomicBool) -> bool {
        self.confirm(action, reason)
    }
}

/// Refuses everything that needs confirmation (safe default for headless use).
pub struct DenyUnconfirmed;
impl Confirmer for DenyUnconfirmed {
    fn confirm(&self, _a: &Action, _r: &str) -> bool {
        false
    }
}

/// Approves everything (explicit opt-out; used by `--yes`).
pub struct AutoConfirm;
impl Confirmer for AutoConfirm {
    fn confirm(&self, _a: &Action, _r: &str) -> bool {
        true
    }
}

pub struct Executor {
    platform: Arc<dyn Platform>,
    overlay: Arc<dyn Overlay>,
    policy: SafetyPolicy,
    confirmer: Arc<dyn Confirmer>,
    speed: SpeedProfile,
    mode: InputMode,
    mouse_speed: f32,
    restore_pointer: bool,
    background_click: bool,
    stop: Arc<AtomicBool>,
    click_times: Mutex<VecDeque<Instant>>,
    /// The controls last listed for the model; `press_control n` refers to this list.
    controls: Mutex<Vec<A11yNode>>,
}

/// Pause between the move events of a drag.
const DRAG_STEP_MS: u64 = 8;

/// Points a drag passes through, ending exactly on `to`: about one every 10 px, 6 to 80 steps.
fn drag_points(from: Point, to: Point) -> Vec<Point> {
    let dist = (((to.x - from.x) as f64).hypot((to.y - from.y) as f64)).max(0.0);
    let steps = ((dist / 10.0).ceil() as usize).clamp(6, 80);
    (1..=steps)
        .map(|i| {
            let t = i as f64 / steps as f64;
            Point::new(
                (from.x as f64 + (to.x - from.x) as f64 * t).round() as i32,
                (from.y as f64 + (to.y - from.y) as f64 * t).round() as i32,
            )
        })
        .collect()
}

impl Executor {
    pub fn new(
        platform: Arc<dyn Platform>,
        overlay: Arc<dyn Overlay>,
        policy: SafetyPolicy,
    ) -> Self {
        Self {
            platform,
            overlay,
            policy,
            confirmer: Arc::new(DenyUnconfirmed),
            speed: SpeedProfile::Default,
            mode: InputMode::Drive,
            mouse_speed: 1.0,
            restore_pointer: false,
            background_click: false,
            stop: Arc::new(AtomicBool::new(false)),
            click_times: Mutex::new(VecDeque::new()),
            controls: Mutex::new(vec![]),
        }
    }

    pub fn with_speed(mut self, speed: SpeedProfile, mouse_speed: f32) -> Self {
        self.speed = speed;
        self.mouse_speed = mouse_speed;
        self
    }

    /// Return the real pointer to where it was after clicks and scrolls.
    pub fn with_restore_pointer(mut self, on: bool) -> Self {
        self.restore_pointer = on;
        self
    }

    /// Try to click without touching the person's pointer (see `Platform::background_click`).
    pub fn with_background_click(mut self, on: bool) -> Self {
        self.background_click = on;
        self
    }

    /// The pointer position to go back to after an action (`None` when restoring is off).
    fn pointer_to_restore(&self) -> Option<Point> {
        if self.restore_pointer {
            self.platform.cursor_position().ok()
        } else {
            None
        }
    }

    fn restore(&self, p: Option<Point>) {
        if let Some(p) = p {
            let _ = self.platform.mouse_move(p);
        }
    }

    /// How much this executor may do (see [`InputMode`]).
    pub fn with_mode(mut self, mode: InputMode) -> Self {
        self.mode = mode;
        self
    }

    pub fn mode(&self) -> InputMode {
        self.mode
    }

    pub fn with_confirmer(mut self, c: Arc<dyn Confirmer>) -> Self {
        self.confirmer = c;
        self
    }

    pub fn with_stop_flag(mut self, stop: Arc<AtomicBool>) -> Self {
        self.stop = stop;
        self
    }

    pub fn platform(&self) -> &Arc<dyn Platform> {
        &self.platform
    }

    pub fn overlay(&self) -> &Arc<dyn Overlay> {
        &self.overlay
    }

    pub fn stop_flag(&self) -> Arc<AtomicBool> {
        self.stop.clone()
    }

    pub fn policy(&self) -> &SafetyPolicy {
        &self.policy
    }

    pub fn speed(&self) -> SpeedProfile {
        self.speed
    }

    fn check_stop(&self) -> Result<()> {
        if self.stop.load(Ordering::SeqCst) {
            Err(Error::Stopped)
        } else {
            Ok(())
        }
    }

    /// Sleep in small slices so a stop request is honoured quickly.
    fn sleep(&self, d: Duration) -> Result<()> {
        let end = Instant::now() + d;
        loop {
            self.check_stop()?;
            let now = Instant::now();
            if now >= end {
                return Ok(());
            }
            std::thread::sleep((end - now).min(Duration::from_millis(20)));
        }
    }

    /// Effective minimum interval between clicks.
    fn click_interval(&self) -> Duration {
        let cap = self
            .policy
            .config()
            .max_clicks_per_minute
            .map_or(self.speed.max_clicks_per_minute(), |c| {
                c.min(self.speed.max_clicks_per_minute())
            })
            .max(1);
        Duration::from_micros(60_000_000 / cap as u64)
    }

    fn pace_click(&self) -> Result<()> {
        let interval = self.click_interval();
        let wait = {
            let mut t = self.click_times.lock().unwrap();
            let now = Instant::now();
            while t.len() > 64 {
                t.pop_front();
            }
            let next_ok = t.back().map_or(now, |last| *last + interval);
            let at = next_ok.max(now);
            t.push_back(at);
            at - now
        };
        if wait > Duration::ZERO {
            self.sleep(wait)?;
        }
        Ok(())
    }

    /// Capture the screen with blackout regions and blocked windows redacted.
    pub fn capture(&self, region: Option<Rect>) -> Result<Frame> {
        let mut frame = self.platform.capture(region)?;
        let origin = region.map_or((0, 0), |r| (r.x.max(0), r.y.max(0)));
        let mut hidden: Vec<Rect> = self.policy.config().blackout_regions.clone();
        if !self.policy.config().blocked_window_titles.is_empty()
            && let Ok(wins) = self.platform.list_windows()
        {
            hidden.extend(
                wins.iter()
                    .filter(|w| self.policy.is_blocked_window(w))
                    .map(|w| w.rect),
            );
        }
        if !hidden.is_empty() {
            frame.redact(&hidden, origin);
        }
        Ok(frame)
    }

    /// Read the focused app's controls and remember them as the current numbered list.
    /// Nothing is read while a blocked window is active, and controls under blacked-out areas
    /// or blocked windows are left out. Returns an empty list if the platform has none.
    pub fn a11y_refresh(&self, limit: usize) -> Result<Vec<A11yNode>> {
        if !self.platform.a11y_available() {
            self.controls.lock().unwrap().clear();
            return Ok(vec![]);
        }
        if self.deny_if_blocked_window().is_err() {
            self.controls.lock().unwrap().clear();
            return Ok(vec![]);
        }
        let raw = self
            .platform
            .a11y_snapshot(limit.saturating_mul(2).max(limit))?;
        let mut hidden: Vec<Rect> = self.policy.config().blackout_regions.clone();
        if !self.policy.config().blocked_window_titles.is_empty()
            && let Ok(wins) = self.platform.list_windows()
        {
            hidden.extend(
                wins.iter()
                    .filter(|w| self.policy.is_blocked_window(w))
                    .map(|w| w.rect),
            );
        }
        let nodes = usable_nodes(raw, &hidden, limit);
        *self.controls.lock().unwrap() = nodes.clone();
        Ok(nodes)
    }

    /// The control with 1-based number `n` in the latest list.
    fn control(&self, n: usize) -> Result<A11yNode> {
        let list = self.controls.lock().unwrap();
        n.checked_sub(1)
            .and_then(|i| list.get(i))
            .cloned()
            .ok_or_else(|| {
                Error::InvalidAction(format!(
                    "there is no control #{n} in the latest list ({} controls); use the numbers from the newest list",
                    list.len()
                ))
            })
    }

    /// Extra check for actions that hit a control: by number, or by a click that lands on one.
    fn control_verdict(&self, action: &Action) -> Result<Verdict> {
        Ok(match action {
            Action::PressControl { n } => self.policy.check_control(&self.control(*n)?),
            Action::Click { x, y, .. } => {
                let list = self.controls.lock().unwrap();
                node_at(&list, Point::new(*x, *y))
                    .map_or(Verdict::Allow, |node| self.policy.check_control(node))
            }
            _ => Verdict::Allow,
        })
    }

    /// Point the AI cursor at `p` (best effort: overlay failures never affect the action).
    fn show_cursor(&self, p: Point) {
        let _ = self.overlay.draw(OverlayItem::Cursor { at: p });
    }

    /// Move with the button held, through many small steps whatever the speed profile says.
    /// Canvas and drawing apps only draw from a stream of move events; one jump leaves no mark.
    fn drag_path(&self, from: Point, to: Point) -> Result<()> {
        let pts = drag_points(from, to);
        for (i, p) in pts.iter().enumerate() {
            self.check_stop()?;
            self.platform.mouse_move(*p)?;
            if i + 1 < pts.len() {
                std::thread::sleep(Duration::from_millis(DRAG_STEP_MS));
            }
        }
        // Let the app see the last position before the button goes up.
        self.sleep(Duration::from_millis(30))
    }

    fn move_smooth(&self, to: Point) -> Result<()> {
        let ms = if self.mouse_speed <= 0.0 {
            0
        } else {
            (self.speed.mouse_travel_ms() as f32 / self.mouse_speed) as u64
        };
        if ms < 8 {
            return self.platform.mouse_move(to);
        }
        let from = self.platform.cursor_position().unwrap_or(to);
        let steps = (ms / 8).clamp(2, 60);
        for i in 1..=steps {
            self.check_stop()?;
            let t = i as f64 / steps as f64;
            let e = t * t * (3.0 - 2.0 * t); // smoothstep
            let x = from.x as f64 + (to.x - from.x) as f64 * e;
            let y = from.y as f64 + (to.y - from.y) as f64 * e;
            self.platform
                .mouse_move(Point::new(x.round() as i32, y.round() as i32))?;
            if i < steps {
                std::thread::sleep(Duration::from_millis(ms / steps));
            }
        }
        Ok(())
    }

    fn press_chord(&self, chord: &str) -> Result<()> {
        let chord = chord.trim();
        // A trailing '+' means the literal plus key ("ctrl++" or just "+").
        let (mod_part, key) = if chord == "+" {
            ("", "plus")
        } else if let Some(head) = chord.strip_suffix("++") {
            (head, "plus")
        } else if let Some((head, last)) = chord.rsplit_once('+') {
            (head, last.trim())
        } else {
            ("", chord)
        };
        if key.is_empty() {
            return Err(Error::InvalidAction("empty key".into()));
        }
        let mods: Vec<&str> = mod_part
            .split('+')
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .collect();
        let mut pressed = vec![];
        let res = (|| {
            for m in &mods {
                self.platform.key(m, true)?;
                pressed.push(*m);
            }
            self.platform.key(key, true)?;
            self.platform.key(key, false)
        })();
        for m in pressed.iter().rev() {
            let _ = self.platform.key(m, false);
        }
        res
    }

    /// The agent never clicks Veilrig's own Stop / Allow / Deny buttons: that would stop the
    /// run or answer a safety question on the user's behalf.
    fn deny_if_own_button(&self, action: &Action) -> Result<()> {
        let points = match action {
            Action::Click { x, y, .. } => vec![Point::new(*x, *y)],
            Action::Drag {
                from_x,
                from_y,
                to_x,
                to_y,
            } => vec![Point::new(*from_x, *from_y), Point::new(*to_x, *to_y)],
            _ => return Ok(()),
        };
        let rects = self.overlay.protected_rects();
        if points.iter().any(|p| hits_protected(&rects, *p, 6)) {
            return Err(Error::InvalidAction(
                "that spot is Veilrig's own control bar (Stop / Allow / Deny). Never click it; \
                 it is not part of the user's screen. Take a fresh screenshot and work on the app \
                 underneath instead"
                    .into(),
            ));
        }
        Ok(())
    }

    fn deny_if_blocked_window(&self) -> Result<()> {
        if self.policy.config().blocked_window_titles.is_empty() {
            return Ok(());
        }
        if let Ok(Some(w)) = self.platform.active_window()
            && self.policy.is_blocked_window(&w)
        {
            return Err(Error::Denied(format!(
                "active window '{}' is blocked",
                w.title
            )));
        }
        Ok(())
    }

    /// Guide and background modes refuse what they must not do. (Dry-run is handled separately:
    /// it checks everything, then stops short of the input.)
    fn mode_gate(&self, action: &Action) -> Result<()> {
        if !action.is_mutating() {
            return Ok(());
        }
        match self.mode {
            InputMode::Drive | InputMode::DryRun => Ok(()),
            InputMode::Guide => Err(Error::Denied(
                "guide mode: Veilrig explains and points, it never clicks, types or presses keys"
                    .into(),
            )),
            InputMode::Background => match action {
                Action::PressControl { .. } | Action::SetText { .. } | Action::OpenUrl { .. } => {
                    Ok(())
                }
                _ => Err(Error::Denied(
                    "background mode: only accessibility controls (press_control, set_text) may be used; pixel clicks and typed keys would move the pointer or type into whatever has focus"
                        .into(),
                )),
            },
        }
    }

    /// Show where the action would land and report it, without sending any input. Safety denials
    /// were already raised; a question that would have been asked is mentioned in the result.
    fn dry_run(&self, action: &Action, verdicts: &[Verdict]) -> Result<ActionOutcome> {
        let at = match action {
            Action::Click { x, y, .. }
            | Action::MouseMove { x, y }
            | Action::Scroll { x, y, .. } => Some(Point::new(*x, *y)),
            Action::Drag { from_x, from_y, .. } => Some(Point::new(*from_x, *from_y)),
            Action::PressControl { n } | Action::SetText { n, .. } => {
                Some(self.control(*n)?.center())
            }
            _ => None,
        };
        if let Some(p) = at {
            self.show_cursor(p);
            let _ = self.overlay.draw(OverlayItem::Highlight {
                at: p,
                color: crate::overlay::Color::ACCENT,
            });
        }
        let mut msg = format!("dry-run: would {}", action.describe());
        for v in verdicts {
            if let Verdict::Confirm(r) = v {
                msg.push_str(&format!(" (it would ask first: {r})"));
            }
        }
        Ok(ActionOutcome::msg(msg))
    }

    /// Execute one action. Safety denials and platform failures are returned as `Err`;
    /// a model-recoverable problem should be turned into an error outcome by the caller.
    pub fn execute(&self, action: &Action) -> Result<ActionOutcome> {
        self.check_stop()?;
        let mut verdicts = vec![self.policy.check(action)];
        verdicts.push(self.control_verdict(action)?);
        // A refusal beats a question; ask once per distinct reason.
        if let Some(Verdict::Deny(r)) = verdicts.iter().find(|v| matches!(v, Verdict::Deny(_))) {
            return Err(Error::Denied(r.clone()));
        }
        self.mode_gate(action)?;
        let dry_run = self.mode == InputMode::DryRun && action.is_mutating();
        if !dry_run {
            for v in &verdicts {
                if let Verdict::Confirm(r) = v
                    && !self.confirmer.confirm_until(action, r, &self.stop)
                {
                    return Err(Error::Denied(format!("not confirmed: {r}")));
                }
            }
        }
        if action.is_mutating() {
            self.deny_if_blocked_window()?;
        }
        self.deny_if_own_button(action)?;
        if dry_run {
            return self.dry_run(action, &verdicts);
        }
        if action.is_click() {
            self.pace_click()?;
        }

        match action {
            Action::MouseMove { x, y } => {
                self.show_cursor(Point::new(*x, *y));
                self.move_smooth(Point::new(*x, *y))?;
                Ok(ActionOutcome::ok())
            }
            Action::Click {
                x,
                y,
                button,
                count,
            } => {
                let at = Point::new(*x, *y);
                self.show_cursor(at);
                if self.background_click
                    && matches!(
                        self.platform.background_click(at, *button, *count),
                        Ok(true)
                    )
                {
                    let _ = self.overlay.draw(OverlayItem::Click { at });
                    return Ok(ActionOutcome::ok());
                }
                let back = self.pointer_to_restore();
                self.move_smooth(at)?;
                let res: Result<()> = (0..(*count).clamp(1, 3)).try_for_each(|i| {
                    if i > 0 {
                        self.sleep(Duration::from_millis(40))?;
                    }
                    self.platform.mouse_button(*button, true)?;
                    self.platform.mouse_button(*button, false)?;
                    let _ = self.overlay.draw(OverlayItem::Click { at });
                    Ok(())
                });
                self.restore(back);
                res?;
                Ok(ActionOutcome::ok())
            }
            Action::Drag {
                from_x,
                from_y,
                to_x,
                to_y,
            } => {
                self.show_cursor(Point::new(*from_x, *from_y));
                self.move_smooth(Point::new(*from_x, *from_y))?;
                self.platform.mouse_button(MouseButton::Left, true)?;
                let res = self.sleep(Duration::from_millis(50)).and_then(|_| {
                    self.show_cursor(Point::new(*to_x, *to_y));
                    self.drag_path(Point::new(*from_x, *from_y), Point::new(*to_x, *to_y))
                });
                self.platform.mouse_button(MouseButton::Left, false)?;
                res?;
                Ok(ActionOutcome::ok())
            }
            Action::Scroll { x, y, dx, dy } => {
                let back = self.pointer_to_restore();
                self.show_cursor(Point::new(*x, *y));
                self.move_smooth(Point::new(*x, *y))?;
                let res = self.platform.scroll(*dx, *dy);
                self.restore(back);
                res?;
                Ok(ActionOutcome::ok())
            }
            Action::Type { text } => {
                self.platform.type_text(text)?;
                Ok(ActionOutcome::ok())
            }
            Action::Key { keys } => {
                self.press_chord(keys)?;
                Ok(ActionOutcome::ok())
            }
            Action::Wait { ms } => {
                self.sleep(Duration::from_millis((*ms).min(10_000)))?;
                Ok(ActionOutcome::ok())
            }
            Action::Screenshot { region } => {
                let frame = self.capture(*region)?;
                let img = frame.to_jpeg(80)?;
                Ok(
                    ActionOutcome::msg(format!("{}x{} screenshot", frame.width, frame.height))
                        .with_image(img),
                )
            }
            Action::CursorPosition => {
                let p = self.platform.cursor_position()?;
                Ok(ActionOutcome::ok().with_data(json!({"x": p.x, "y": p.y})))
            }
            Action::ListMonitors => {
                let m = self.platform.monitors()?;
                Ok(ActionOutcome::ok().with_data(serde_json::to_value(m)?))
            }
            Action::FocusMonitor { index } => Ok(ActionOutcome::msg(format!(
                "monitor {index} selected (takes effect for screenshots in an agent session or MCP server)"
            ))),
            Action::ListWindows => {
                let w = self.platform.list_windows()?;
                Ok(ActionOutcome::ok().with_data(serde_json::to_value(w)?))
            }
            Action::FocusWindow { id } => {
                self.platform.focus_window(*id)?;
                Ok(ActionOutcome::ok())
            }
            Action::ClipboardGet => {
                let t = self.platform.clipboard_get()?;
                Ok(ActionOutcome::ok().with_data(json!({"text": t})))
            }
            Action::ClipboardSet { text } => {
                self.platform.clipboard_set(text)?;
                Ok(ActionOutcome::ok())
            }
            Action::OpenUrl { url } => {
                self.platform.open_url(url)?;
                Ok(ActionOutcome::ok())
            }
            Action::PressControl { n } => {
                let node = self.control(*n)?;
                self.show_cursor(node.center());
                self.platform.a11y_press(&node)?;
                let _ = self.overlay.draw(OverlayItem::Click { at: node.center() });
                Ok(ActionOutcome::msg(format!("pressed {}", node.label())))
            }
            Action::SetText { n, text } => {
                let node = self.control(*n)?;
                if !node.editable {
                    return Err(Error::InvalidAction(format!(
                        "control #{n} ({}) is not an editable field",
                        node.label()
                    )));
                }
                self.show_cursor(node.center());
                self.platform.a11y_set_text(&node, text)?;
                Ok(ActionOutcome::msg(format!(
                    "set the text of {}",
                    node.label()
                )))
            }
            Action::Point { x, y, label } => {
                let at = Point::new(*x, *y);
                self.show_cursor(at);
                let _ = self.overlay.draw(OverlayItem::Highlight {
                    at,
                    color: crate::overlay::Color::ACCENT,
                });
                if let Some(l) = label.as_deref().filter(|l| !l.trim().is_empty()) {
                    let _ = self.overlay.draw(OverlayItem::Text {
                        at: Point::new(x.saturating_add(18), y.saturating_add(18)),
                        text: l.chars().take(60).collect(),
                        color: crate::overlay::Color::ACCENT,
                    });
                }
                Ok(ActionOutcome::ok())
            }
            Action::Launch { name } => {
                self.platform.launch_app(name)?;
                Ok(ActionOutcome::ok())
            }
            Action::Workspace { to } => {
                let d = self.platform.desktops()?;
                let target = crate::desktop::resolve_workspace(to, d)?;
                self.platform.switch_desktop(target)?;
                Ok(ActionOutcome::msg(format!(
                    "now on workspace {} of {}",
                    target + 1,
                    d.count
                )))
            }
            Action::Window {
                op: WindowOp::Focus,
                title,
            } => {
                let query = title.as_deref().unwrap_or("");
                let windows = self.platform.list_windows()?;
                let w = crate::desktop::find_window(&windows, query).ok_or_else(|| {
                    Error::InvalidAction(format!("no open window matches \"{query}\""))
                })?;
                self.platform.focus_window(w.id)?;
                Ok(ActionOutcome::msg(format!(
                    "brought “{}” to the front",
                    w.title
                )))
            }
            Action::Window { op, .. } => {
                self.platform.window_op(*op)?;
                Ok(ActionOutcome::msg(action.describe()))
            }
            Action::Annotate { item } => {
                let id = self.overlay.draw(item.clone())?;
                Ok(ActionOutcome::ok().with_data(json!({"id": id})))
            }
            Action::ClearOverlay => {
                self.overlay.clear()?;
                Ok(ActionOutcome::ok())
            }
            Action::Done { summary } => Ok(ActionOutcome::msg(summary.clone())),
        }
    }

    /// Settle pause after an action, per speed profile.
    pub fn settle(&self) -> Result<()> {
        self.sleep(Duration::from_millis(self.speed.settle_ms()))
    }

    /// Wait for the screen to stop changing after an action: the speed profile's pause first,
    /// then small captures every ~60 ms until two in a row match, but never longer than
    /// `max_ms` in total. Returns `true` if the screen settled, `false` if it kept moving
    /// (video, animation) and the cap was hit. `max_ms == 0` is just [`Executor::settle`].
    pub fn settle_adaptive(&self, max_ms: u64) -> Result<bool> {
        const POLL: Duration = Duration::from_millis(60);
        const SAME: f32 = 0.002;
        let start = Instant::now();
        self.settle()?;
        if max_ms == 0 {
            return Ok(true);
        }
        let deadline = start + Duration::from_millis(max_ms);
        let thumb = |this: &Self| -> Option<Frame> {
            this.platform.capture(None).ok().map(|f| f.downscale(256))
        };
        let Some(mut prev) = thumb(self) else {
            return Ok(true); // can't look: the fixed pause has to do
        };
        // The fastest tier accepts one matching pair; others want two in a row.
        let need = if self.speed == SpeedProfile::Fastest {
            1
        } else {
            2
        };
        let mut calm = 0;
        while Instant::now() < deadline {
            self.sleep(POLL.min(deadline.saturating_duration_since(Instant::now())))?;
            let Some(cur) = thumb(self) else {
                return Ok(true);
            };
            if prev.diff_ratio(&cur) < SAME {
                calm += 1;
                if calm >= need {
                    return Ok(true);
                }
            } else {
                calm = 0;
            }
            prev = cur;
        }
        Ok(false)
    }
}

#[cfg(test)]
mod drag_tests {
    use super::*;

    #[test]
    fn drag_passes_through_many_points_and_ends_on_target() {
        let pts = drag_points(Point::new(100, 100), Point::new(400, 100));
        assert_eq!(pts.len(), 30);
        assert_eq!(*pts.last().unwrap(), Point::new(400, 100));
        assert!(pts.windows(2).all(|w| w[1].x > w[0].x));
    }

    #[test]
    fn tiny_and_huge_drags_are_bounded() {
        assert_eq!(drag_points(Point::new(5, 5), Point::new(5, 5)).len(), 6);
        assert_eq!(drag_points(Point::new(0, 0), Point::new(5000, 0)).len(), 80);
    }
}
