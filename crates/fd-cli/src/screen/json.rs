//! Entry-at-a-time screen manifest decoding.
use super::{usage_err, MANIFEST_SCHEMA, MAX_TASKS};
use crate::json_min::Parser;
pub(super) use crate::json_min::Value as Json;

pub(super) fn parse_json(text: &str) -> Result<Json, String> {
    Parser::screen(text).parse_document()
}

/// Parse the manifest, handing each entry of the task array to `task` as soon
/// as it is parsed, so only one entry tree exists beside the validated tasks.
/// Errors keep whole-document precedence: JSON syntax, root keys, task count,
/// then the first task `task` rejects.
pub(super) fn stream_tasks<T>(
    text: &str,
    label: &str,
    mut task: impl FnMut(usize, Json) -> Result<T, (u8, String)>,
) -> Result<Vec<T>, (u8, String)> {
    let mut parser = Parser::screen(text);
    let (mut tasks, mut count, mut task_error) = (Vec::new(), 0, None);
    let (mut has_tasks, mut root_error) = (false, None);
    let mut entry = |parser: &mut Parser, depth| {
        let value = parser.value(depth)?;
        count += 1;
        if count > MAX_TASKS {
            tasks = Vec::new();
        } else if task_error.is_none() {
            match task(count - 1, value) {
                Ok(valid) => tasks.push(valid),
                Err(error) => {
                    task_error = Some(error);
                    tasks = Vec::new();
                }
            }
        }
        Ok(())
    };
    let mut document = || -> Result<(), String> {
        if parser.eat(b'[') {
            has_tasks = true;
            parser.elements(|parser| entry(parser, 1))?;
        } else if parser.eat(b'{') {
            parser.fields(|parser, key| {
                if key == "tasks" && parser.eat(b'[') {
                    has_tasks = true;
                    return parser.elements(|parser| entry(parser, 2));
                }
                let error = match (key, parser.value(1)?) {
                    ("schema_version", Json::String(s)) if s == MANIFEST_SCHEMA => return Ok(()),
                    ("schema_version", _) => {
                        format!("{label}: schema_version must be \"{MANIFEST_SCHEMA}\"")
                    }
                    (other, _) => format!("{label}: unknown manifest key '{other}'"),
                };
                root_error.get_or_insert(error);
                Ok(())
            })?;
        } else {
            parser.value(0)?;
            root_error = Some(format!(
                "{label}: manifest must be an object with 'tasks' or an array of tasks"
            ));
        }
        parser.end()
    };
    document().map_err(|e| usage_err(format!("{label}: invalid JSON: {e}")))?;
    if let Some(error) = root_error {
        return Err(usage_err(error));
    }
    if !has_tasks {
        return Err(usage_err(format!("{label}: missing 'tasks' array")));
    }
    if count == 0 {
        return Err(usage_err(format!("{label}: manifest has no tasks")));
    }
    if count > MAX_TASKS {
        return Err(usage_err(format!("{label}: more than {MAX_TASKS} tasks")));
    }
    if let Some(error) = task_error {
        return Err(error);
    }
    tasks.shrink_to_fit();
    Ok(tasks)
}
