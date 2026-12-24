//! The tool schema every model provider is given, and the parser that turns a
//! tool call back into an [`Action`].

use crate::action::Action;
use crate::error::{Error, Result};
use crate::model::ToolSpec;
use serde_json::{Value, json};

fn spec(name: &str, description: &str, properties: Value, required: &[&str]) -> ToolSpec {
    ToolSpec {
        name: name.into(),
        description: description.into(),
        input_schema: json!({
            "type": "object",
            "properties": properties,
            "required": required,
        }),
    }
}

/// Tools exposed to the model. Coordinates are in the pixel space of the screenshot
/// the model was shown (the agent rescales them to the real screen).
pub fn action_tools() -> Vec<ToolSpec> {
    let xy = json!({
        "x": {"type": "integer", "description": "X pixel coordinate"},
        "y": {"type": "integer", "description": "Y pixel coordinate"},
    });
    vec![
        spec(
            "click",
            "Click at a screen position. Use count 2 for a double click.",
            json!({
                "x": xy["x"], "y": xy["y"],
                "button": {"type": "string", "enum": ["left", "right", "middle"]},
                "count": {"type": "integer", "minimum": 1, "maximum": 3},
            }),
            &["x", "y"],
        ),
        spec(
            "mouse_move",
            "Move the pointer without clicking.",
            xy.clone(),
            &["x", "y"],
        ),
        spec(
            "drag",
            "Press at the start point, move, and release at the end point.",
            json!({
                "from_x": {"type": "integer"}, "from_y": {"type": "integer"},
                "to_x": {"type": "integer"}, "to_y": {"type": "integer"},
            }),
            &["from_x", "from_y", "to_x", "to_y"],
        ),
        spec(
            "scroll",
            "Scroll at a position. Positive dy scrolls down, positive dx right (wheel notches).",
            json!({
                "x": xy["x"], "y": xy["y"],
                "dx": {"type": "integer"}, "dy": {"type": "integer"},
            }),
            &["x", "y"],
        ),
        spec(
            "type",
            "Type literal text into the focused element.",
            json!({"text": {"type": "string"}}),
            &["text"],
        ),
        spec(
            "key",
            "Press a key or chord such as Return, Escape, ctrl+c, alt+Tab.",
            json!({"keys": {"type": "string"}}),
            &["keys"],
        ),
        spec(
            "wait",
            "Wait for the UI to update (milliseconds, max 10000).",
            json!({"ms": {"type": "integer", "minimum": 0, "maximum": 10000}}),
            &["ms"],
        ),
        spec(
            "screenshot",
            "Take a fresh screenshot, optionally of a region (screenshot pixel coordinates).",
            json!({"region": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer"}, "y": {"type": "integer"},
                    "width": {"type": "integer"}, "height": {"type": "integer"},
                },
                "required": ["x", "y", "width", "height"],
            }}),
            &[],
        ),
        spec(
            "cursor_position",
            "Get the current pointer position.",
            json!({}),
            &[],
        ),
        spec(
            "list_monitors",
            "List the connected monitors (1-based numbers, size, position, which is primary).",
            json!({}),
            &[],
        ),
        spec(
            "focus_monitor",
            "Switch which monitor you are looking at and clicking on (1-based). You get a fresh screenshot of it. Coordinates always refer to the monitor you are currently viewing.",
            json!({"index": {"type": "integer", "minimum": 1}}),
            &["index"],
        ),
        spec(
            "list_windows",
            "List open windows with ids, titles and geometry.",
            json!({}),
            &[],
        ),
        spec(
            "focus_window",
            "Bring a window to the front by id.",
            json!({"id": {"type": "integer"}}),
            &["id"],
        ),
        spec("clipboard_get", "Read the clipboard text.", json!({}), &[]),
        spec(
            "clipboard_set",
            "Replace the clipboard text.",
            json!({"text": {"type": "string"}}),
            &["text"],
        ),
        spec(
            "open_url",
            "Open an http(s) URL in the default browser.",
            json!({"url": {"type": "string"}}),
            &["url"],
        ),
        spec(
            "press_control",
            "Press (activate) a control by its number from the latest controls list. Faster and more accurate than clicking its pixels; only the numbers of the most recent list are valid.",
            json!({"n": {"type": "integer", "minimum": 1}}),
            &["n"],
        ),
        spec(
            "set_text",
            "Replace the text of an [editable] control by its number from the latest controls list.",
            json!({"n": {"type": "integer", "minimum": 1}, "text": {"type": "string"}}),
            &["n", "text"],
        ),
        spec(
            "point",
            "Guide mode: show the user a place on screen with a ring and an optional short label. Does not click.",
            json!({
                "x": xy["x"], "y": xy["y"],
                "label": {"type": "string", "description": "Short text next to the ring"},
            }),
            &["x", "y"],
        ),
        spec(
            "workspace",
            "Switch workspace (virtual desktop): \"next\" or \"previous\" (both wrap around), or a number starting at 1. Use this instead of guessing a keyboard shortcut.",
            json!({"to": {"type": "string", "description": "next, previous, or a number such as 2"}}),
            &["to"],
        ),
        spec(
            "window",
            "Manage windows without clicking. op: focus (bring the window whose title or application name contains `title` to the front), minimize, maximize, restore, fullscreen, exit_fullscreen (these act on the active window), show_desktop, or close (closes the active window; the user is asked first).",
            json!({
                "op": {"type": "string", "enum": ["focus", "minimize", "maximize", "restore", "fullscreen", "exit_fullscreen", "show_desktop", "close"]},
                "title": {"type": "string", "description": "With focus: part of the window's title or application name"},
            }),
            &["op"],
        ),
        spec(
            "done",
            "Call when the user's task is complete (or impossible), with a short summary.",
            json!({"summary": {"type": "string"}}),
            &["summary"],
        ),
    ]
}

/// Parse a model tool call into an [`Action`].
pub fn parse_tool_call(name: &str, input: &Value) -> Result<Action> {
    let mut obj = match input {
        Value::Object(m) => m.clone(),
        Value::Null => serde_json::Map::new(),
        _ => {
            return Err(Error::InvalidAction(format!(
                "tool '{name}' input must be an object"
            )));
        }
    };
    obj.insert("type".into(), Value::String(name.to_string()));
    let action: Action = serde_json::from_value(Value::Object(obj))
        .map_err(|e| Error::InvalidAction(format!("bad arguments for '{name}': {e}")))?;
    // Models must not draw directly through the tool surface; keep it to the list above.
    if !action_tools().iter().any(|t| t.name == name) {
        return Err(Error::InvalidAction(format!("unknown tool '{name}'")));
    }
    Ok(action)
}

pub const DEFAULT_SYSTEM_PROMPT: &str = "You are Veilrig, an agent that operates the user's computer by looking at screenshots \
and calling tools. Work fast: prefer keyboard shortcuts and chain several tool calls per turn when the \
outcome is predictable. After actions that change the screen you will receive a fresh screenshot. \
Coordinates are pixels in the screenshot you were shown. To change workspace or manage a window (focus, minimize, maximize, fullscreen, close), use the workspace and window tools, not keyboard shortcuts. If there are several monitors, you see one at a time: use list_monitors / focus_monitor to look at another. The Veilrig control bar (a pill with a red Stop button) floats at the top of a screen: it is not part of the user's apps, never click it. For drawing in a canvas or paint app: zoom into the toolbar once to identify the tool, click the pencil or brush, zoom again to confirm it is selected, then make one short test stroke and check it before drawing more. Before the first stroke, find the canvas edges and write a short layout plan with coordinates (for example ground line, house body, roof apex, door, windows, sun in a corner), keep everything inside the canvas and make shapes large; draw the main object first, then check a screenshot after each part. Draw with drag; use several drags for shapes and fill them in stages. Controls are only available when a controls list was returned, so do not call press_control otherwise. Work like a careful person: look at the screenshot before acting, act on what is really there (not what you expect), and after an action check the next screenshot to confirm it worked before moving on. If something did not work, change your approach instead of repeating it. Before calling `done`, check the final screen really shows the requested result and say plainly in the summary what was done and anything that was not. Never enter passwords or secrets you were not \
given. If the user interrupts or redirects you, follow the newest instruction. Call `done` with a short \
summary when finished or if the task cannot be completed.";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_tool_parses_minimal_args() {
        let cases = [
            ("click", json!({"x":1,"y":2})),
            ("mouse_move", json!({"x":1,"y":2})),
            ("drag", json!({"from_x":1,"from_y":2,"to_x":3,"to_y":4})),
            ("scroll", json!({"x":1,"y":2,"dy":3})),
            ("type", json!({"text":"hi"})),
            ("key", json!({"keys":"Return"})),
            ("wait", json!({"ms":10})),
            ("screenshot", json!({})),
            ("cursor_position", json!({})),
            ("list_monitors", json!({})),
            ("focus_monitor", json!({"index":2})),
            ("list_monitors", json!({})),
            ("focus_monitor", json!({"index": 2})),
            ("list_windows", json!({})),
            ("focus_window", json!({"id":5})),
            ("clipboard_get", json!({})),
            ("clipboard_set", json!({"text":"x"})),
            ("open_url", json!({"url":"https://x.y"})),
            ("point", json!({"x":5,"y":6,"label":"here"})),
            ("press_control", json!({"n":3})),
            ("set_text", json!({"n":2,"text":"hi"})),
            ("workspace", json!({"to":"next"})),
            ("window", json!({"op":"minimize"})),
            ("done", json!({"summary":"ok"})),
        ];
        let names: Vec<_> = action_tools().into_iter().map(|t| t.name).collect();
        for (n, args) in cases {
            assert!(names.contains(&n.to_string()), "{n} missing from schema");
            let a = parse_tool_call(n, &args).unwrap_or_else(|e| panic!("{n}: {e}"));
            assert_eq!(a.name(), n);
        }
        assert_eq!(names.len(), 22);
    }

    #[test]
    fn rejects_unknown_and_bad() {
        assert!(parse_tool_call("annotate", &json!({})).is_err());
        assert!(parse_tool_call("click", &json!({"x":"a"})).is_err());
        assert!(parse_tool_call("nope", &json!({})).is_err());
        // Launching apps is for instant commands and direct control, not a model tool.
        assert!(parse_tool_call("launch", &json!({"name":"firefox"})).is_err());
        assert!(parse_tool_call("press_control", &json!({"n":-1})).is_err());
    }
}
