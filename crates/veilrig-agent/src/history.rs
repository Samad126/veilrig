//! Conversation-history helpers.

use veilrig_core::model::{ContentBlock, Message, Role};

/// Keep only the newest `keep` images in the history; older ones become a text note.
/// Screenshots dominate token cost, and stale ones mislead the model anyway.
pub fn prune_images(history: &mut [Message], keep: usize) {
    fn walk(blocks: &mut [ContentBlock], seen: &mut usize, keep: usize) {
        for b in blocks.iter_mut().rev() {
            match b {
                ContentBlock::Image { .. } => {
                    *seen += 1;
                    if *seen > keep {
                        *b = ContentBlock::text("[older screenshot omitted]");
                    }
                }
                ContentBlock::ToolResult { content, .. } => walk(content, seen, keep),
                _ => {}
            }
        }
    }
    let mut seen = 0;
    for m in history.iter_mut().rev() {
        walk(&mut m.content, &mut seen, keep);
    }
}

/// Notices when the model repeats the same action and the screen does not change, which is a
/// loop it will not get out of by itself.
#[derive(Debug, Default)]
pub struct StuckGuard {
    last: Option<String>,
    repeats: u32,
}

impl StuckGuard {
    /// Record a turn: `key` identifies its last screen-changing action (`None` if it had none)
    /// and `changed` says whether the screen then looked different. Returns a nudge for the
    /// model once the same action has had no effect three times running.
    pub fn record(&mut self, key: Option<String>, changed: bool) -> Option<&'static str> {
        let Some(key) = key else {
            return None; // looking around is not a loop
        };
        if changed {
            self.last = None;
            self.repeats = 0;
            return None;
        }
        if self.last.as_deref() == Some(key.as_str()) {
            self.repeats += 1;
        } else {
            self.last = Some(key);
            self.repeats = 1;
        }
        match self.repeats {
            0..=2 => None,
            3 => Some(
                "You have repeated the same action three times and the screen did not change. It is not working: do not try it again. Zoom in with a screenshot region to see what is really there, then try a different tool, position or approach.",
            ),
            6 => Some(
                "Still no change on screen after repeating the same action. Change your approach completely, or call done and tell the user what is blocking you.",
            ),
            _ => None,
        }
    }
}

/// Append blocks to the last message if it is a user message, else start a new one.
/// (Providers reject or mis-handle two consecutive user turns.)
pub fn push_user(history: &mut Vec<Message>, blocks: Vec<ContentBlock>) {
    if blocks.is_empty() {
        return;
    }
    match history.last_mut() {
        Some(m) if m.role == Role::User => m.content.extend(blocks),
        _ => history.push(Message {
            role: Role::User,
            content: blocks,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use veilrig_core::EncodedImage;

    fn img(tag: &str) -> ContentBlock {
        ContentBlock::Image {
            image: EncodedImage {
                mime: "image/jpeg".into(),
                data: tag.into(),
                width: 1,
                height: 1,
            },
        }
    }

    #[test]
    fn keeps_newest_images_including_inside_tool_results() {
        let mut h = vec![
            Message {
                role: Role::User,
                content: vec![img("a")],
            },
            Message {
                role: Role::User,
                content: vec![
                    ContentBlock::ToolResult {
                        tool_use_id: "x".into(),
                        content: vec![img("b")],
                        is_error: false,
                    },
                    img("c"),
                ],
            },
            Message {
                role: Role::User,
                content: vec![img("d")],
            },
        ];
        prune_images(&mut h, 2);
        assert_eq!(
            h[0].content[0],
            ContentBlock::text("[older screenshot omitted]")
        );
        match &h[1].content[0] {
            ContentBlock::ToolResult { content, .. } => {
                assert_eq!(content[0], ContentBlock::text("[older screenshot omitted]"))
            }
            _ => panic!(),
        }
        assert!(matches!(h[1].content[1], ContentBlock::Image { .. }));
        assert!(matches!(h[2].content[0], ContentBlock::Image { .. }));
    }

    #[test]
    fn stuck_guard_nudges_after_three_identical_no_effect_actions() {
        let mut g = StuckGuard::default();
        let k = || Some("click {x:1}".to_string());
        assert!(g.record(k(), false).is_none());
        assert!(g.record(k(), false).is_none());
        assert!(g.record(k(), false).unwrap().contains("three times"));
        // The screen changing resets it, and so does a different action.
        assert!(g.record(k(), true).is_none());
        assert!(g.record(k(), false).is_none());
        assert!(g.record(Some("key x".into()), false).is_none());
        // Turns without an action (only looking) do not count.
        assert!(g.record(None, false).is_none());
    }

    #[test]
    fn push_user_merges() {
        let mut h = vec![Message::user_text("a")];
        push_user(&mut h, vec![ContentBlock::text("b")]);
        assert_eq!(h.len(), 1);
        assert_eq!(h[0].content.len(), 2);
        h.push(Message::assistant(vec![ContentBlock::text("x")]));
        push_user(&mut h, vec![ContentBlock::text("c")]);
        assert_eq!(h.len(), 3);
    }
}
