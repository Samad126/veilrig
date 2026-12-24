//! The Veilrig agent loop.
//!
//! A session streams a model response and **executes each tool call the moment it is
//! complete**, while the rest of the response is still arriving — the same
//! "act while thinking" behaviour Skydive is built around. It can be steered, paused,
//! or stopped at any point, including in the middle of a mouse movement.

mod coords;
mod history;
mod sampler;
mod session;

pub use coords::Scale;
pub use history::{StuckGuard, prune_images, push_user};
pub use sampler::{Sample, Sampler};
pub use session::{Session, SessionResult};

use futures::StreamExt;
use session::{Control, Shared};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::sync::mpsc;
use veilrig_core::action::{Action, ActionOutcome};
use veilrig_core::config::{Config, InputMode, SpeedProfile};
use veilrig_core::event::{Event, SessionState};
use veilrig_core::executor::{Confirmer, DenyUnconfirmed, Executor};
use veilrig_core::frame::{EncodedImage, Frame};
use veilrig_core::geometry::{Point, Rect};
use veilrig_core::grammar::{InstantMemory, parse_instant};
use veilrig_core::model::{
    ContentBlock, Message, ModelChunk, ModelProvider, ModelRequest, StopReason,
};
use veilrig_core::monitors::{self, MonitorChoice, MonitorInfo};
use veilrig_core::overlay::{NullOverlay, Overlay, OverlayItem};
use veilrig_core::platform::Platform;
use veilrig_core::safety::SafetyPolicy;
use veilrig_core::timing::{self, LatencyLog, LatencyRecord, Timings};
use veilrig_core::tools::{DEFAULT_SYSTEM_PROMPT, action_tools, parse_tool_call};
use veilrig_core::{Error, Result};

/// Cursor drift (pixels) between our actions that we treat as the human grabbing the mouse.
const TAKEOVER_PX: i32 = 40;
const MAX_CONSECUTIVE_FAILURES: u32 = 5;
/// Zoomed-in screenshots are enlarged to at least this many pixels on their longest side.
const CROP_MIN_SIDE: u32 = 640;

#[derive(Debug, Clone, Default)]
pub struct StartOptions {
    /// Emit a [`Event::Frame`] for every screenshot the agent looks at.
    pub emit_frames: bool,
    pub speed: Option<SpeedProfile>,
    pub mouse_speed: Option<f32>,
    pub background_click: Option<bool>,
    pub max_steps: Option<u32>,
    /// Never treat the task as an instant command. Used for requests that may still be
    /// incomplete, such as a partial transcript of someone who is still talking.
    pub no_instant: bool,
    /// Override `agent.mode` for this session.
    pub mode: Option<InputMode>,
}

#[derive(Clone)]
pub struct Agent {
    platform: Arc<dyn Platform>,
    overlay: Arc<dyn Overlay>,
    provider: Arc<dyn ModelProvider>,
    config: Config,
    confirmer: Arc<dyn Confirmer>,
    /// What "again" can repeat; shared by every session this agent starts.
    instant: Arc<std::sync::Mutex<InstantMemory>>,
    /// Keeps a recent frame ready while the user speaks (`agent.sampler`).
    sampler: Option<Sampler>,
}

impl Agent {
    pub fn new(
        platform: Arc<dyn Platform>,
        provider: Arc<dyn ModelProvider>,
        config: Config,
    ) -> Self {
        let sampler = config.agent.sampler.then(|| {
            let ex = Executor::new(
                platform.clone(),
                Arc::new(NullOverlay),
                SafetyPolicy::new(config.safety.clone()),
            );
            Sampler::new(Arc::new(ex), config.agent.fps, config.agent.max_image_side)
        });
        Self {
            platform,
            overlay: Arc::new(NullOverlay),
            provider,
            config,
            confirmer: Arc::new(DenyUnconfirmed),
            instant: Arc::new(std::sync::Mutex::new(InstantMemory::new())),
            sampler,
        }
    }

    /// The user is speaking (or about to ask for something): wake the screen sampler, if it is
    /// enabled, so a recent frame is ready. Cheap and safe to call often.
    pub fn note_activity(&self) {
        let Some(s) = &self.sampler else { return };
        // Watch the area a session started now would look at.
        if let Ok(mons) = self.platform.monitors()
            && !mons.is_empty()
        {
            let choice = self
                .config
                .agent
                .monitor
                .parse()
                .unwrap_or(MonitorChoice::Pointer);
            let pointer = self.platform.cursor_position().ok();
            let view = match monitors::resolve(choice, &mons, pointer) {
                Some(i) => mons.iter().find(|m| m.index == i).map(|m| m.rect),
                None => None,
            }
            .unwrap_or_else(|| monitors::bounding(&mons));
            s.set_view(view);
        }
        s.note_activity();
    }

    pub fn with_overlay(mut self, overlay: Arc<dyn Overlay>) -> Self {
        self.overlay = overlay;
        self
    }

    pub fn with_confirmer(mut self, c: Arc<dyn Confirmer>) -> Self {
        self.confirmer = c;
        self
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn platform(&self) -> &Arc<dyn Platform> {
        &self.platform
    }

    /// Start a session. Must be called inside a Tokio runtime.
    pub fn start(&self, task: impl Into<String>, opts: StartOptions) -> Session {
        let task = task.into();
        let stop = Arc::new(AtomicBool::new(false));
        let speed = opts.speed.unwrap_or(self.config.agent.speed);
        let mouse_speed = opts.mouse_speed.unwrap_or(self.config.agent.mouse_speed);
        let mode = opts.mode.unwrap_or(self.config.agent.mode);
        let executor = Executor::new(
            self.platform.clone(),
            self.overlay.clone(),
            SafetyPolicy::new(self.config.safety.clone()),
        )
        .with_speed(speed, mouse_speed)
        .with_mode(mode)
        .with_restore_pointer(self.config.agent.restore_pointer)
        .with_background_click(
            opts.background_click
                .unwrap_or(self.config.agent.background_click),
        )
        .with_confirmer(self.confirmer.clone())
        .with_stop_flag(stop.clone());

        let (session, ctrl_rx) = Session::new(task.clone(), stop);
        let runner = Runner {
            executor: Arc::new(executor),
            provider: self.provider.clone(),
            shared: session.shared.clone(),
            ctrl_rx,
            ctrl_closed: false,
            cfg: self.config.clone(),
            emit_frames: opts.emit_frames,
            max_steps: opts.max_steps.unwrap_or(self.config.agent.max_steps),
            scale: Scale::IDENTITY,
            choice: self.config.agent.monitor.parse().unwrap_or_else(|e| {
                tracing::warn!("{e}; using the monitor under the pointer");
                MonitorChoice::Pointer
            }),
            monitors: vec![],
            active: None,
            view: Rect::default(),
            shown_focus: None,
            last_frame: None,
            last_cursor: None,
            pending: vec![],
            paused: false,
            action_index: 0,
            instant: self.instant.clone(),
            allow_instant: !opts.no_instant,
            a11y_on: false,
            sampler: self.sampler.clone(),
            sample_ok: false,
            latency: self
                .config
                .agent
                .latency_log
                .then(|| match &self.config.agent.latency_log_dir {
                    Some(d) => {
                        LatencyLog::create_in(std::path::Path::new(d), &session.id().to_string())
                    }
                    None => LatencyLog::create(&session.id().to_string()),
                })
                .and_then(|r| match r {
                    Ok(l) => Some(l),
                    Err(e) => {
                        tracing::warn!("latency log disabled: {e}");
                        None
                    }
                }),
            session_id: session.id().to_string(),
            rows: vec![],
            turn: 0,
            last_observe_ms: None,
            transport_ms: None,
            stream_ready: None,
            task,
        };
        tokio::spawn(runner.run());
        session
    }
}

enum Outcome {
    Finished(String),
    Stopped(String),
}

enum Flow {
    Continue,
    Interrupt,
    Stop(String),
}

enum ToolEnd {
    Result(ContentBlock),
    Done(String, ContentBlock),
    Abort(String),
}

struct Runner {
    executor: Arc<Executor>,
    provider: Arc<dyn ModelProvider>,
    shared: Arc<Shared>,
    ctrl_rx: mpsc::UnboundedReceiver<Control>,
    ctrl_closed: bool,
    cfg: Config,
    emit_frames: bool,
    max_steps: u32,
    scale: Scale,
    choice: MonitorChoice,
    monitors: Vec<MonitorInfo>,
    /// Monitor being viewed; `None` = the whole desktop.
    active: Option<usize>,
    view: Rect,
    shown_focus: Option<Rect>,
    last_frame: Option<Frame>,
    last_cursor: Option<Point>,
    pending: Vec<String>,
    paused: bool,
    action_index: u64,
    instant: Arc<std::sync::Mutex<InstantMemory>>,
    allow_instant: bool,
    /// The platform can list controls and the config allows it.
    a11y_on: bool,
    /// A recent frame kept by the screen sampler, usable for the very first screenshot only
    /// (afterwards the agent's own actions make any older frame stale).
    sampler: Option<Sampler>,
    sample_ok: bool,
    /// Latency accounting (see `veilrig_core::timing`).
    latency: Option<LatencyLog>,
    session_id: String,
    rows: Vec<LatencyRecord>,
    turn: u32,
    last_observe_ms: Option<u64>,
    transport_ms: Option<u64>,
    stream_ready: Option<std::time::Instant>,
    task: String,
}

fn tool_result(id: &str, content: Vec<ContentBlock>, is_error: bool) -> ContentBlock {
    ContentBlock::ToolResult {
        tool_use_id: id.to_string(),
        content,
        is_error,
    }
}

impl Runner {
    async fn run(mut self) {
        self.shared.set_state(SessionState::Running);
        let res = self.run_inner().await;
        let (state, summary, error) = match res {
            Ok(Outcome::Finished(s)) => {
                self.shared.emit(Event::Finished { summary: s.clone() });
                (SessionState::Finished, Some(s), None)
            }
            Ok(Outcome::Stopped(r)) => {
                self.shared.emit(Event::Stopped { reason: r.clone() });
                (SessionState::Stopped, Some(r), None)
            }
            Err(Error::Stopped) => {
                self.shared.emit(Event::Stopped {
                    reason: "stopped".into(),
                });
                (SessionState::Stopped, Some("stopped".into()), None)
            }
            Err(e) => {
                self.shared.emit(Event::Error {
                    message: e.to_string(),
                });
                (SessionState::Failed, None, Some(e.to_string()))
            }
        };
        let _ = self.executor.overlay().clear();
        // The answer stays in the top bar for a few seconds, after the clear that removed the
        // "working" status. Only a finished task has one (not a stop or an error).
        if let (SessionState::Finished, Some(text)) = (state, &summary)
            && self.cfg.agent.show_overlay
            && !text.trim().is_empty()
        {
            let _ = self
                .executor
                .overlay()
                .draw(OverlayItem::Reply { text: text.clone() });
        }
        self.flush_rows(None, None);
        *self.shared.result.lock().unwrap() = Some(SessionResult {
            state,
            summary,
            error,
        });
        self.shared.set_state(state);
    }

    async fn blocking<T, F>(&self, f: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(&Executor) -> Result<T> + Send + 'static,
    {
        let ex = self.executor.clone();
        tokio::task::spawn_blocking(move || f(&ex))
            .await
            .map_err(|e| Error::Other(format!("worker failed: {e}")))?
    }

    fn status(&self, text: impl Into<String>) {
        if self.cfg.agent.show_overlay {
            let _ = self
                .executor
                .overlay()
                .draw(OverlayItem::Status { text: text.into() });
        }
    }

    fn apply_control(&mut self, c: Control) -> Flow {
        match c {
            Control::Message(m) => {
                self.shared.emit(Event::UserMessage { text: m.clone() });
                self.pending.push(m);
                Flow::Interrupt
            }
            Control::Stop(r) => Flow::Stop(r),
            Control::Pause => {
                self.paused = true;
                Flow::Continue
            }
            Control::Resume => {
                self.paused = false;
                Flow::Continue
            }
        }
    }

    /// Drain queued control messages without waiting.
    fn poll_control(&mut self) -> Flow {
        if self.executor.stop_flag().load(Ordering::SeqCst) {
            return Flow::Stop("stopped".into());
        }
        let mut flow = Flow::Continue;
        while let Ok(c) = self.ctrl_rx.try_recv() {
            match self.apply_control(c) {
                Flow::Stop(r) => return Flow::Stop(r),
                Flow::Interrupt => flow = Flow::Interrupt,
                Flow::Continue => {}
            }
        }
        flow
    }

    async fn wait_while_paused(&mut self) -> Option<String> {
        if !self.paused {
            return None;
        }
        self.shared.set_state(SessionState::Paused);
        while self.paused {
            match self.ctrl_rx.recv().await {
                Some(c) => {
                    if let Flow::Stop(r) = self.apply_control(c) {
                        return Some(r);
                    }
                }
                None => break,
            }
            if self.executor.stop_flag().load(Ordering::SeqCst) {
                return Some("stopped".into());
            }
        }
        self.shared.set_state(SessionState::Running);
        None
    }

    /// Capture, redact, downscale and encode the screen (or a region of it).
    async fn observe(&mut self, region: Option<Rect>) -> Result<(EncodedImage, bool, (u32, u32))> {
        let observe_started = std::time::Instant::now();
        let max_side = self.cfg.agent.max_image_side;
        let quality = self.cfg.agent.jpeg_quality;
        let grid = self.cfg.agent.grid.then_some(self.cfg.agent.grid_step);
        let emit_plain = self.emit_frames;
        if region.is_none() {
            self.update_view(false).await;
        }
        let region = region.or(Some(self.view).filter(|v| v.width > 0));
        let whole_view = region == Some(self.view);
        // The grid labels are screenshot coordinates, so they only make sense on whole-view
        // images (crops have their own origin). Change detection uses the plain frame.
        let with_grid = grid.filter(|_| whole_view);
        // Only the first screenshot may come from the sampler, and only if it is very fresh.
        let reuse = std::mem::take(&mut self.sample_ok) && whole_view;
        let sample = reuse
            .then(|| {
                self.sampler
                    .as_ref()
                    .and_then(|s| s.fresh(self.view, std::time::Duration::from_millis(300)))
            })
            .flatten();
        let (img, plain_img, shown, real) = self
            .blocking(move |ex| {
                let (shown, real) = match sample {
                    Some(s) => (s.shown, s.real),
                    None => {
                        let frame = ex.capture(region)?;
                        let real = (frame.width, frame.height);
                        let shown = frame.downscale(max_side);
                        // A zoomed crop is for reading detail: enlarge it so it is legible.
                        let shown = if whole_view {
                            shown
                        } else {
                            shown.upscale_to(CROP_MIN_SIDE, 6)
                        };
                        (shown, real)
                    }
                };
                let (img, plain_img) = match with_grid {
                    Some(step) => {
                        let mut g = shown.clone();
                        g.draw_grid(step);
                        let plain = if emit_plain {
                            Some(shown.to_jpeg(quality)?)
                        } else {
                            None
                        };
                        (g.to_jpeg(quality)?, plain)
                    }
                    None => (shown.to_jpeg(quality)?, None),
                };
                Ok((img, plain_img, shown, real))
            })
            .await?;
        let mut changed = true;
        if whole_view {
            self.scale = Scale::for_view(self.view, (shown.width, shown.height));
            changed = self
                .last_frame
                .as_ref()
                .is_none_or(|l| l.diff_ratio(&shown) > 0.002);
            self.last_frame = Some(shown);
        }
        if whole_view {
            self.last_observe_ms = Some(observe_started.elapsed().as_millis() as u64);
        }
        if self.emit_frames {
            self.shared.emit(Event::Frame {
                image: plain_img.unwrap_or_else(|| img.clone()),
                view: whole_view.then_some(self.view),
            });
        }
        Ok((img, changed, real))
    }

    /// Re-read the monitor layout (handles docking/undocking) and settle on the viewed area.
    /// `initial` resolves the configured choice (pointer/primary/N/all); later calls keep the
    /// current monitor unless it disappeared.
    async fn update_view(&mut self, initial: bool) {
        let Ok((mons, pointer)) = self
            .blocking(|ex| {
                let m = ex.platform().monitors()?;
                Ok((m, ex.platform().cursor_position().ok()))
            })
            .await
        else {
            return;
        };
        if mons.is_empty() {
            return;
        }
        if initial {
            self.active = monitors::resolve(self.choice, &mons, pointer);
        } else if let Some(i) = self.active
            && !mons.iter().any(|m| m.index == i)
        {
            self.active = monitors::primary(&mons);
        }
        self.view = match self.active {
            Some(i) => mons
                .iter()
                .find(|m| m.index == i)
                .map_or_else(|| monitors::bounding(&mons), |m| m.rect),
            None => monitors::bounding(&mons),
        };
        self.monitors = mons;
        if let Some(s) = &self.sampler {
            s.set_view(self.view);
        }
        // Keep the top bar on the monitor we are working on (the primary one when viewing all).
        let focus = self
            .active
            .or_else(|| monitors::primary(&self.monitors))
            .and_then(|i| self.monitors.iter().find(|m| m.index == i))
            .map(|m| m.rect);
        if let Some(rect) = focus
            && self.shown_focus != Some(rect)
        {
            self.shown_focus = Some(rect);
            let _ = self.executor.overlay().draw(OverlayItem::Focus { rect });
        }
    }

    /// Sentence telling the model about the monitor layout (empty for a single monitor).
    fn monitor_note(&self) -> String {
        if self.monitors.len() < 2 {
            return String::new();
        }
        let viewing = match self.active {
            Some(i) => format!("You are viewing monitor {}.", i + 1),
            None => "You are viewing all monitors at once as a single wide image.".to_string(),
        };
        format!(
            " Monitors: {}. {viewing} Use focus_monitor to look at a different one.",
            monitors::describe(&self.monitors)
        )
    }

    fn localize(&self, action: &Action, o: ActionOutcome) -> ActionOutcome {
        localize_outcome(action, o, &self.scale, &self.monitors, self.view)
    }

    /// Sleep for `ms` (max 10 s). `Ok(true)` if a user message cut it short, `Err(reason)` on stop.
    async fn interruptible_wait(&mut self, ms: u64) -> std::result::Result<bool, String> {
        let sleep = tokio::time::sleep(std::time::Duration::from_millis(ms.min(10_000)));
        tokio::pin!(sleep);
        let mut tick = tokio::time::interval(std::time::Duration::from_millis(40));
        loop {
            let closed = self.ctrl_closed;
            tokio::select! {
                biased;
                _ = &mut sleep => return Ok(false),
                c = self.ctrl_rx.recv(), if !closed => match c {
                    None => self.ctrl_closed = true,
                    Some(c) => match self.apply_control(c) {
                        Flow::Stop(r) => return Err(r),
                        Flow::Interrupt => return Ok(true),
                        Flow::Continue => {}
                    },
                },
                _ = tick.tick() => {
                    if self.executor.stop_flag().load(Ordering::SeqCst) {
                        return Err("stopped".into());
                    }
                }
            }
        }
    }

    async fn run_tool(&mut self, id: String, name: String, input: serde_json::Value) -> ToolEnd {
        let inference_ms = self.stream_ready.map(|t| t.elapsed().as_millis() as u64);
        let action = match parse_tool_call(&name, &input) {
            Ok(a) => a,
            Err(e) => {
                return ToolEnd::Result(tool_result(
                    &id,
                    vec![ContentBlock::text(e.to_string())],
                    true,
                ));
            }
        };
        if let Action::Done { summary } = &action {
            let block = tool_result(&id, vec![ContentBlock::text("done")], false);
            return ToolEnd::Done(summary.clone(), block);
        }
        let real_action = self.scale.to_real(&action);
        self.action_index += 1;
        let index = self.action_index;

        // The human grabbed the mouse since our last action? Back off.
        if real_action.is_mutating()
            && self.cfg.safety.abort_on_user_input
            && self.executor.mode() == InputMode::Drive
            && let (Some(last), Ok(now)) = (
                self.last_cursor,
                self.blocking(|ex| ex.platform().cursor_position()).await,
            )
            && ((now.x - last.x).abs() > TAKEOVER_PX || (now.y - last.y).abs() > TAKEOVER_PX)
        {
            return ToolEnd::Abort("user took over the mouse".into());
        }

        self.shared.emit(Event::ActionStarted {
            index,
            action: real_action.clone(),
        });
        self.status(describe(&real_action));

        let dispatch_started = std::time::Instant::now();
        let result = if let Action::Wait { ms } = &real_action {
            // Waiting is done here (not on a worker thread) so a steering message, a stop request
            // or a hardware kill switch can cut it short.
            match self.interruptible_wait(*ms).await {
                Ok(true) => Ok(ActionOutcome::msg(
                    "wait interrupted by a new user instruction",
                )),
                Ok(false) => Ok(ActionOutcome::ok()),
                Err(reason) => return ToolEnd::Abort(reason),
            }
        } else if let Action::FocusMonitor { index } = &action {
            self.update_view(false).await;
            match index
                .checked_sub(1)
                .filter(|i| self.monitors.iter().any(|m| m.index == *i))
            {
                None => Ok(ActionOutcome::err(format!(
                    "there is no monitor {index}. Monitors: {}",
                    monitors::describe(&self.monitors)
                ))),
                Some(i) => {
                    self.active = Some(i);
                    match self.observe(None).await {
                        Ok((img, _, _)) => {
                            let m = &self.monitors[i];
                            Ok(ActionOutcome::msg(format!(
                                "now viewing monitor {} ({} {}×{}); coordinates refer to this screenshot",
                                i + 1,
                                m.name,
                                m.rect.width,
                                m.rect.height
                            ))
                            .with_image(img))
                        }
                        Err(e) => Err(e),
                    }
                }
            }
        } else if matches!(action, Action::ListMonitors) {
            self.update_view(false).await;
            let viewing = self
                .active
                .map_or("all".to_string(), |i| (i + 1).to_string());
            Ok(ActionOutcome::msg(format!(
                "{}. Currently viewing: {viewing}",
                monitors::describe(&self.monitors)
            )))
        } else if let Action::Screenshot { region } = &action {
            // Whole-screen shots refresh the coordinate mapping; crops are read-only detail views.
            let region = region.map(|_| match &real_action {
                Action::Screenshot { region } => region.unwrap_or_default(),
                _ => Rect::default(),
            });
            match self.observe(region).await {
                Ok((img, _, real)) => {
                    let mut msg = format!("{}x{} screenshot", real.0, real.1);
                    // Only whole-view shots have the coordinates the list is written in.
                    if region.is_none()
                        && let Some(ContentBlock::Text { text }) = self.controls_note().await
                    {
                        msg.push('\n');
                        msg.push_str(&text);
                    }
                    Ok(ActionOutcome::msg(msg).with_image(img))
                }
                Err(e) => Err(e),
            }
        } else {
            let a = real_action.clone();
            self.blocking(move |ex| ex.execute(&a)).await
        };

        let timings = Timings {
            observe_ms: self.last_observe_ms,
            transport_ms: self.transport_ms,
            inference_ms,
            dispatch_ms: Some(dispatch_started.elapsed().as_millis() as u64),
            ..Default::default()
        };
        let result = result.map(|o| self.localize(&real_action, o));
        match result {
            Ok(outcome) => {
                if real_action.is_mutating()
                    && let Ok(p) = self.blocking(|ex| ex.platform().cursor_position()).await
                {
                    self.last_cursor = Some(p);
                }
                self.shared.emit(Event::ActionFinished {
                    index,
                    action: real_action.clone(),
                    outcome: outcome.clone(),
                    timings: Some(timings.clone()),
                });
                self.log_row(index, &real_action, timings);
                let mut content = vec![];
                match (&outcome.message, &outcome.data) {
                    (_, Some(d)) => content.push(ContentBlock::text(d.to_string())),
                    (Some(m), None) => content.push(ContentBlock::text(m.clone())),
                    (None, None) => content.push(ContentBlock::text("ok")),
                }
                if let Some(img) = outcome.image {
                    content.push(ContentBlock::Image { image: img });
                }
                ToolEnd::Result(tool_result(&id, content, !outcome.ok))
            }
            Err(Error::Stopped) => ToolEnd::Abort("stopped".into()),
            Err(e) => {
                let outcome = ActionOutcome::err(e.to_string());
                self.shared.emit(Event::ActionFinished {
                    index,
                    action: real_action.clone(),
                    outcome,
                    timings: Some(timings.clone()),
                });
                self.log_row(index, &real_action, timings);
                ToolEnd::Result(tool_result(
                    &id,
                    vec![ContentBlock::text(e.to_string())],
                    true,
                ))
            }
        }
    }

    /// Remember one finished action for the latency log (written at the end of its turn).
    fn log_row(&mut self, index: u64, action: &Action, timings: Timings) {
        if self.latency.is_some() {
            self.rows.push(LatencyRecord {
                session: self.session_id.clone(),
                ts_ms: timing::now_ms(),
                turn: self.turn,
                index,
                action: action.name().to_string(),
                timings,
            });
        }
    }

    /// Close the books on a turn: the batch-level clocks go on every action of the batch, then
    /// everything pending is written.
    fn flush_rows(&mut self, app_response_ms: Option<u64>, feedback_ms: Option<u64>) {
        let turn = self.turn;
        for r in self.rows.iter_mut().filter(|r| r.turn == turn) {
            r.timings.app_response_ms = r.timings.app_response_ms.or(app_response_ms);
            r.timings.feedback_ms = r.timings.feedback_ms.or(feedback_ms);
        }
        if let Some(log) = &self.latency {
            for r in self.rows.drain(..) {
                log.append(&r);
            }
        } else {
            self.rows.clear();
        }
    }

    /// The numbered controls of the focused app, as text for the model (after a screenshot was
    /// taken, so the coordinates match it). `None` if there is nothing to say.
    async fn controls_note(&mut self) -> Option<ContentBlock> {
        if !self.a11y_on {
            return None;
        }
        let limit = self.cfg.agent.a11y_max_controls;
        let nodes = match self.blocking(move |ex| ex.a11y_refresh(limit)).await {
            Ok(n) => n,
            Err(e) => {
                tracing::debug!("controls unavailable: {e}");
                return None;
            }
        };
        if nodes.is_empty() {
            return None;
        }
        let scale = self.scale;
        Some(ContentBlock::text(veilrig_core::a11y::describe_nodes(
            &nodes,
            |r| scale.rect_to_shown(r),
        )))
    }

    /// Handle the task without the model if it is an instant command ("scroll down", …).
    /// `None` means "not an instant command (or it could not start): ask the model".
    async fn try_instant(&mut self) -> Option<Result<Outcome>> {
        if !self.allow_instant || !self.cfg.agent.instant_commands {
            return None;
        }
        let pointer = self
            .blocking(|ex| ex.platform().cursor_position())
            .await
            .ok()?;
        let actions = {
            let mut mem = self.instant.lock().unwrap();
            parse_instant(&self.task, pointer, &mut mem, std::time::Instant::now())?
        };
        for (i, action) in actions.iter().enumerate() {
            self.action_index += 1;
            let index = self.action_index;
            self.shared.emit(Event::ActionStarted {
                index,
                action: action.clone(),
            });
            self.status(describe(action));
            let a = action.clone();
            let started = std::time::Instant::now();
            let res = self.blocking(move |ex| ex.execute(&a)).await;
            let timings = Timings {
                dispatch_ms: Some(started.elapsed().as_millis() as u64),
                ..Default::default()
            };
            self.log_row(index, action, timings.clone());
            match res {
                Ok(outcome) => self.shared.emit(Event::ActionFinished {
                    index,
                    action: action.clone(),
                    outcome,
                    timings: Some(timings),
                }),
                Err(Error::Stopped) => return Some(Ok(Outcome::Stopped("stopped".into()))),
                Err(e) => {
                    self.shared.emit(Event::ActionFinished {
                        index,
                        action: action.clone(),
                        outcome: ActionOutcome::err(e.to_string()),
                        timings: Some(timings),
                    });
                    self.flush_rows(None, None);
                    // A refusal is final. Anything else that failed before any effect (an app
                    // that is not installed, say) is passed on to the model.
                    return if i == 0 && !matches!(e, Error::Denied(_)) {
                        None
                    } else {
                        Some(Err(e))
                    };
                }
            }
        }
        self.flush_rows(None, None);
        if let Ok(p) = self.blocking(|ex| ex.platform().cursor_position()).await {
            self.last_cursor = Some(p);
        }
        Some(Ok(Outcome::Finished("done".into())))
    }

    async fn run_inner(&mut self) -> Result<Outcome> {
        if let Some(r) = self.try_instant().await {
            return r;
        }
        self.update_view(true).await;
        self.sample_ok = true;
        let (img, _, real) = self.observe(None).await?;
        self.sample_ok = false;
        let mut note = self.monitor_note();
        if self
            .sampler
            .as_ref()
            .is_some_and(|s| s.changed_within(std::time::Duration::from_secs(8)))
        {
            note.push_str(" The screen was changing while the user was speaking, so it may differ from what they were looking at when they asked.");
        }
        if self.cfg.agent.grid {
            note.push_str(&format!(
                " A faint grid is drawn on screenshots, a line every {} pixels, labelled with its coordinate (x across the top, y down the left); use it to place clicks precisely.",
                self.cfg.agent.grid_step
            ));
        }
        self.a11y_on = self.cfg.agent.a11y
            && self
                .blocking(|ex| Ok(ex.platform().a11y_available()))
                .await
                .unwrap_or(false);
        let mut first = vec![
            ContentBlock::text(self.task.clone()),
            ContentBlock::text(format!(
                "The view is {}x{} pixels; the screenshot is {}x{}. Coordinates refer to the screenshot.{note}",
                real.0, real.1, img.width, img.height
            )),
            ContentBlock::Image { image: img },
        ];
        first.extend(self.controls_note().await);
        let mut history: Vec<Message> = vec![Message {
            role: veilrig_core::model::Role::User,
            content: first,
        }];
        let mut system = self
            .cfg
            .agent
            .system_prompt
            .clone()
            .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.to_string());
        let mode = self.executor.mode();
        if mode == InputMode::Background && !self.a11y_on {
            return Err(Error::Unsupported(
                "background mode needs accessibility controls (AT-SPI), which are not available here; use drive, dry-run or guide mode".into(),
            ));
        }
        let mut tools = action_tools();
        match mode {
            InputMode::Drive => {}
            InputMode::DryRun => system.push_str(" This is a dry run: your actions are shown to the user but nothing is actually clicked or typed, and each result says what would have happened. Plan as usual and call done when the plan is complete."),
            InputMode::Guide => system.push_str(" You are in guide mode: you cannot click, type or press keys. Explain what to do and show the user where with the point tool (a ring and a short label); then call done with a short explanation."),
            InputMode::Background => system.push_str(" You are in background mode: you cannot click, move the pointer, scroll or type keys. Work only through the numbered controls with press_control and set_text."),
        }
        match mode {
            InputMode::Guide => tools.retain(|t| {
                !matches!(
                    t.name.as_str(),
                    "click"
                        | "mouse_move"
                        | "drag"
                        | "scroll"
                        | "type"
                        | "key"
                        | "clipboard_set"
                        | "open_url"
                        | "focus_window"
                        | "workspace"
                        | "window"
                        | "press_control"
                        | "set_text"
                )
            }),
            InputMode::Background => tools.retain(|t| {
                !matches!(
                    t.name.as_str(),
                    "click"
                        | "mouse_move"
                        | "drag"
                        | "scroll"
                        | "type"
                        | "key"
                        | "clipboard_set"
                        | "focus_window"
                        | "workspace"
                        | "window"
                        | "point"
                )
            }),
            _ => tools.retain(|t| t.name != "point"),
        }
        if self.a11y_on {
            system.push_str(" When you are given a numbered list of the app's controls, prefer press_control and set_text with the control's number over clicking pixels; the numbers are only valid for the most recent list. Pressing a control that sends, deletes, pays or submits will ask the user first.");
        } else {
            tools.retain(|t| !matches!(t.name.as_str(), "press_control" | "set_text"));
        }
        let mut failures = 0u32;
        let mut stuck = StuckGuard::default();

        for _turn in 0..self.max_steps {
            if let Some(r) = self.wait_while_paused().await {
                return Ok(Outcome::Stopped(r));
            }
            if let Flow::Stop(r) = self.poll_control() {
                return Ok(Outcome::Stopped(r));
            }
            if !self.pending.is_empty() {
                let texts = std::mem::take(&mut self.pending);
                push_user(
                    &mut history,
                    texts
                        .into_iter()
                        .map(|t| ContentBlock::text(format!("User update: {t}")))
                        .collect(),
                );
            }
            prune_images(&mut history, self.cfg.agent.keep_images.max(1));
            self.status("Thinking…");

            let req = ModelRequest {
                system: Some(system.clone()),
                messages: history.clone(),
                tools: tools.clone(),
                max_tokens: 2048,
                temperature: None,
            };
            let provider = self.provider.clone();
            self.turn += 1;
            self.transport_ms = None;
            self.stream_ready = None;
            let request_sent = std::time::Instant::now();

            // Connect (cancellable by Stop / steering).
            enum Connect {
                Stream(Result<veilrig_core::model::ChunkStream>),
                Ctrl(Option<Control>),
            }
            let connected = {
                let closed = self.ctrl_closed;
                tokio::select! {
                    biased;
                    c = self.ctrl_rx.recv(), if !closed => Connect::Ctrl(c),
                    s = provider.stream(req) => Connect::Stream(s),
                }
            };
            let mut stream = match connected {
                Connect::Stream(s) => {
                    let s = s?;
                    self.transport_ms = Some(request_sent.elapsed().as_millis() as u64);
                    self.stream_ready = Some(std::time::Instant::now());
                    s
                }
                Connect::Ctrl(None) => {
                    self.ctrl_closed = true;
                    continue;
                }
                Connect::Ctrl(Some(c)) => match self.apply_control(c) {
                    Flow::Stop(r) => return Ok(Outcome::Stopped(r)),
                    _ => continue, // steering text is added at the top of the next turn
                },
            };

            let mut text = String::new();
            let mut uses: Vec<ContentBlock> = vec![];
            let mut results: Vec<ContentBlock> = vec![];
            let mut interrupted = false;
            let mut finished: Option<String> = None;
            let mut fresh_screenshot = false;
            let mut stop_reason = None;
            let mut last_bar = std::time::Instant::now();

            loop {
                enum Ev {
                    Chunk(Option<Result<ModelChunk>>),
                    Ctrl(Option<Control>),
                }
                let ev = {
                    let closed = self.ctrl_closed;
                    tokio::select! {
                        biased;
                        c = self.ctrl_rx.recv(), if !closed => Ev::Ctrl(c),
                        ch = stream.next() => Ev::Chunk(ch),
                    }
                };
                match ev {
                    Ev::Ctrl(None) => self.ctrl_closed = true,
                    Ev::Ctrl(Some(c)) => match self.apply_control(c) {
                        Flow::Stop(r) => return Ok(Outcome::Stopped(r)),
                        Flow::Interrupt => {
                            interrupted = true;
                            break;
                        }
                        Flow::Continue => {}
                    },
                    Ev::Chunk(None) => break,
                    Ev::Chunk(Some(Err(e))) => return Err(e),
                    Ev::Chunk(Some(Ok(chunk))) => match chunk {
                        ModelChunk::TextDelta(t) => {
                            text.push_str(&t);
                            if last_bar.elapsed() > std::time::Duration::from_millis(250) {
                                last_bar = std::time::Instant::now();
                                self.status(tail(&text, 90));
                            }
                            self.shared.emit(Event::Thinking { text: t });
                        }
                        ModelChunk::Done { stop_reason: r, .. } => {
                            stop_reason = Some(r);
                            break;
                        }
                        ModelChunk::ToolCall { id, name, input } => {
                            uses.push(ContentBlock::ToolUse {
                                id: id.clone(),
                                name: name.clone(),
                                input: input.clone(),
                            });
                            let queued = !self.pending.is_empty();
                            match if queued {
                                Flow::Interrupt
                            } else {
                                self.poll_control()
                            } {
                                Flow::Stop(r) => return Ok(Outcome::Stopped(r)),
                                Flow::Interrupt => {
                                    results.push(tool_result(
                                        &id,
                                        vec![ContentBlock::text(
                                            "skipped: the user sent a new instruction",
                                        )],
                                        true,
                                    ));
                                    interrupted = true;
                                    break;
                                }
                                Flow::Continue => {}
                            }
                            if name == "screenshot" {
                                fresh_screenshot = true;
                            }
                            match self.run_tool(id, name, input).await {
                                ToolEnd::Result(b) => {
                                    results.push(b);
                                    if !self.pending.is_empty() {
                                        interrupted = true;
                                        break;
                                    }
                                }
                                ToolEnd::Done(summary, b) => {
                                    results.push(b);
                                    finished = Some(summary);
                                    break;
                                }
                                ToolEnd::Abort(r) => return Ok(Outcome::Stopped(r)),
                            }
                        }
                    },
                }
            }
            drop(stream);

            if let Some(summary) = finished {
                return Ok(Outcome::Finished(summary));
            }
            let mut content = vec![];
            if !text.trim().is_empty() {
                content.push(ContentBlock::text(text.clone()));
            }
            content.extend(uses.iter().cloned());
            let had_calls = !uses.is_empty();
            if !content.is_empty() {
                history.push(Message::assistant(content));
            }
            if !had_calls && !interrupted {
                let summary = text.trim();
                if stop_reason == Some(StopReason::MaxTokens) {
                    push_user(&mut history, vec![ContentBlock::text("Continue.")]);
                    continue;
                }
                return Ok(Outcome::Finished(if summary.is_empty() {
                    "done".into()
                } else {
                    summary.to_string()
                }));
            }

            // Every tool call needs a result; none may be left dangling.
            for u in &uses {
                if let ContentBlock::ToolUse { id, .. } = u {
                    let has = results.iter().any(|r| matches!(r, ContentBlock::ToolResult { tool_use_id, .. } if tool_use_id == id));
                    if !has {
                        results.push(tool_result(id, vec![ContentBlock::text("skipped")], true));
                    }
                }
            }
            if !results.is_empty()
                && results
                    .iter()
                    .all(|r| matches!(r, ContentBlock::ToolResult { is_error: true, .. }))
                && !interrupted
            {
                failures += 1;
                if failures >= MAX_CONSECUTIVE_FAILURES {
                    return Err(Error::Other(format!("{failures} consecutive failed turns")));
                }
            } else {
                failures = 0;
            }

            let mut user_blocks = results;
            if had_calls && !fresh_screenshot {
                let ex = self.executor.clone();
                let max = self.cfg.agent.settle_max_ms;
                let settle_started = std::time::Instant::now();
                let _ = tokio::task::spawn_blocking(move || ex.settle_adaptive(max)).await;
                let app_response_ms = settle_started.elapsed().as_millis() as u64;
                if self.executor.stop_flag().load(Ordering::SeqCst) {
                    return Ok(Outcome::Stopped("stopped".into()));
                }
                let feedback_started = std::time::Instant::now();
                let (img, changed, _) = self.observe(None).await?;
                let key = uses.iter().rev().find_map(|u| match u {
                    ContentBlock::ToolUse { name, input, .. }
                        if matches!(
                            name.as_str(),
                            "click" | "drag" | "key" | "type" | "scroll" | "press_control"
                        ) =>
                    {
                        Some(format!("{name} {input}"))
                    }
                    _ => None,
                });
                let nudge = stuck.record(key, changed);
                if changed {
                    user_blocks.push(ContentBlock::text(format!(
                        "Current screen ({}x{}):",
                        img.width, img.height
                    )));
                    user_blocks.push(ContentBlock::Image { image: img });
                    user_blocks.extend(self.controls_note().await);
                } else {
                    user_blocks.push(ContentBlock::text("(the screen has not changed)"));
                }
                if let Some(n) = nudge {
                    user_blocks.push(ContentBlock::text(n));
                }
                self.flush_rows(
                    Some(app_response_ms),
                    Some(feedback_started.elapsed().as_millis() as u64),
                );
            } else {
                self.flush_rows(None, None);
            }
            push_user(&mut history, user_blocks);
        }
        Ok(Outcome::Stopped(format!(
            "reached the step limit ({})",
            self.max_steps
        )))
    }
}

/// Short human description of an action for the top bar.
fn describe(a: &Action) -> String {
    match a {
        Action::Click { x, y, .. } => format!("Clicking at {x}, {y}"),
        Action::MouseMove { x, y } => format!("Moving to {x}, {y}"),
        Action::Drag { .. } => "Dragging".into(),
        Action::Scroll { dy, .. } => format!("Scrolling {}", if *dy < 0 { "up" } else { "down" }),
        Action::Type { text } => format!("Typing “{}”", tail(text, 40)),
        Action::Key { keys } => format!("Pressing {keys}"),
        Action::Wait { ms } => format!("Waiting {ms} ms"),
        Action::Screenshot { .. } => "Looking at the screen".into(),
        Action::OpenUrl { .. } => "Opening a link".into(),
        Action::Launch { name } => format!("Opening {}", tail(name, 40)),
        Action::Workspace { to } => match to.as_str() {
            "next" | "previous" => format!("Switching to the {to} workspace"),
            n => format!("Switching to workspace {n}"),
        },
        Action::Window { op, title } => match (op, title.as_deref()) {
            (veilrig_core::action::WindowOp::Focus, Some(t)) => {
                format!("Switching to {}", tail(t, 40))
            }
            _ => {
                let d = a.describe();
                let mut c = d.chars();
                c.next()
                    .map(|f| f.to_uppercase().collect::<String>() + c.as_str())
                    .unwrap_or(d)
            }
        },
        Action::Point { label: Some(l), .. } => format!("Pointing: {}", tail(l, 40)),
        Action::Point { .. } => "Pointing".into(),
        other => other.name().replace('_', " "),
    }
}

/// The last `n` characters of `s` on one line, with a leading ellipsis if cut.
fn tail(s: &str, n: usize) -> String {
    let one: String = s.chars().map(|c| if c == '\n' { ' ' } else { c }).collect();
    let one = one.trim();
    let count = one.chars().count();
    if count <= n {
        one.to_string()
    } else {
        format!("…{}", one.chars().skip(count - n).collect::<String>())
    }
}

/// Rewrite desktop-coordinate answers (window list, pointer position) into the coordinates of the
/// screenshot the model is looking at, and say which monitor things are on.
pub fn localize_outcome(
    action: &Action,
    mut o: ActionOutcome,
    scale: &Scale,
    monitors: &[MonitorInfo],
    view: Rect,
) -> ActionOutcome {
    let Some(data) = o.data.take() else { return o };
    let which = |r: Rect| monitors::monitor_at(monitors, r.center()).map(|i| i + 1);
    o.data = Some(match action {
        Action::ListWindows => {
            let wins: Vec<veilrig_core::platform::WindowInfo> =
                serde_json::from_value(data).unwrap_or_default();
            serde_json::Value::Array(
                wins.into_iter()
                    .map(|w| {
                        serde_json::json!({
                            "id": w.id, "title": w.title, "class": w.class, "active": w.active,
                            "rect": scale.rect_to_shown(w.rect),
                            "monitor": which(w.rect),
                            "on_viewed_monitor": view.intersect(&w.rect).is_some(),
                        })
                    })
                    .collect(),
            )
        }
        Action::CursorPosition => {
            let (x, y) = (
                data["x"].as_i64().unwrap_or(0) as i32,
                data["y"].as_i64().unwrap_or(0) as i32,
            );
            let p = scale.to_shown(Point::new(x, y));
            serde_json::json!({"x": p.x, "y": p.y, "monitor": monitors::monitor_at(monitors, Point::new(x, y)).map(|i| i + 1)})
        }
        _ => data,
    });
    o
}
