//! The agent must never click Veilrig's own Stop / Allow / Deny buttons.

use std::sync::Arc;
use veilrig_core::action::{Action, MouseButton};
use veilrig_core::config::SafetyConfig;
use veilrig_core::executor::Executor;
use veilrig_core::geometry::Rect;
use veilrig_core::mock::MockPlatform;
use veilrig_core::overlay::{Overlay, OverlayId, OverlayItem};
use veilrig_core::safety::SafetyPolicy;
use veilrig_core::{Error, Result};

struct BarOverlay;

impl Overlay for BarOverlay {
    fn draw(&self, _item: OverlayItem) -> Result<OverlayId> {
        Ok(0)
    }
    fn remove(&self, _id: OverlayId) -> Result<()> {
        Ok(())
    }
    fn clear(&self) -> Result<()> {
        Ok(())
    }
    fn protected_rects(&self) -> Vec<Rect> {
        vec![Rect::new(500, 20, 84, 30)] // a Stop button
    }
}

fn executor() -> Executor {
    Executor::new(
        Arc::new(MockPlatform::new(1000, 600)),
        Arc::new(BarOverlay),
        SafetyPolicy::new(SafetyConfig::default()),
    )
}

fn click(x: i32, y: i32) -> Action {
    Action::Click {
        x,
        y,
        button: MouseButton::Left,
        count: 1,
    }
}

#[test]
fn click_on_the_stop_button_is_refused() {
    let ex = executor();
    for (x, y) in [(540, 35), (497, 18)] {
        assert!(
            matches!(ex.execute(&click(x, y)), Err(Error::InvalidAction(_))),
            "{x},{y}"
        );
    }
}

#[test]
fn drag_ending_on_the_stop_button_is_refused() {
    let drag = Action::Drag {
        from_x: 100,
        from_y: 300,
        to_x: 540,
        to_y: 35,
    };
    assert!(matches!(
        executor().execute(&drag),
        Err(Error::InvalidAction(_))
    ));
}

#[test]
fn clicks_elsewhere_still_work() {
    assert!(executor().execute(&click(100, 300)).is_ok());
}
