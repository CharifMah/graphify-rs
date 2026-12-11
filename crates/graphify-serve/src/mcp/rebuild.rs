//! Full graph rebuild driven from the MCP server.
//!
//! `refresh_graph` runs the indexed repository's own rebuild script (or the
//! current binary when the repository ships none), waits for it, then swaps
//! the graph and its search index in place. A lock keeps two rebuilds apart.

use std::fs::OpenOptions;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime};

use serde_json::{Value, json};

use super::GraphSession;
use super::GraphSource;
use super::freshness::{self, Freshness};
use super::handlers::{tool_result_error, tool_result_text};

const LOCK_FILE: &str = ".rebuild.lock";
const STALE_LOCK_AGE: Duration = Duration::from_secs(3_600);
const BUSY_MESSAGE: &str = "rebuild already running";
const LOG_TAIL_CHARS: usize = 400;

static REBUILD_RUNNING: AtomicBool = AtomicBool::new(false);

/// Holds the process-wide rebuild flag, released on drop.
struct RunningGuard;

impl RunningGuard {
    fn acquire() -> Option<Self> {
        REBUILD_RUNNING
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .ok()
            .map(|_| Self)
    }
}

impl Drop for RunningGuard {
    fn drop(&mut self) {
        REBUILD_RUNNING.store(false, Ordering::SeqCst);
    }
}

/// Cross-process rebuild lock, removed when the rebuild ends.
struct RebuildLock {
    path: PathBuf,
}

impl RebuildLock {
    /// Create the lock file, or report the rebuild already in flight.
    fn acquire(path: &Path) -> Result<Self, String> {
        for _ in 0..2 {
            match OpenOptions::new().write(true).create_new(true).open(path) {
                Ok(_) => {
                    return Ok(Self {
                        path: path.to_path_buf(),
                    });
                }
                Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                    if abandoned(path) {
                        let _ = std::fs::remove_file(path);
                        continue;
                    }
                    return Err(format!("{BUSY_MESSAGE} (lock: {})", path.display()));
                }
                Err(error) => {
                    return Err(format!(
                        "cannot create rebuild lock {}: {error}",
                        path.display()
                    ));
                }
            }
        }
        Err(BUSY_MESSAGE.to_string())
    }
}

impl Drop for RebuildLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// A lock left behind by a crashed rebuild must not block every later one.
fn abandoned(path: &Path) -> bool {
    path.metadata()
        .and_then(|meta| meta.modified())
        .is_ok_and(|modified| {
            SystemTime::now()
                .duration_since(modified)
                .is_ok_and(|age| age > STALE_LOCK_AGE)
        })
}

/// Lock lives beside the output directory, not inside it: the rebuild removes
/// its own output tree (`rm -rf graphify-out/rs`).
fn lock_path(graph_path: &Path) -> PathBuf {
    graph_path
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| graph_path.with_extension("rebuild.lock"), |out| out.join(LOCK_FILE))
}

fn tail(text: &str) -> String {
    let trimmed = text.trim();
    let chars: Vec<char> = trimmed.chars().collect();
    if chars.len() <= LOG_TAIL_CHARS {
        return trimmed.to_string();
    }
    chars[chars.len() - LOG_TAIL_CHARS..].iter().collect()
}

/// The rebuild command: the repository script when present, else this binary.
fn rebuild_command(root: &Path, graph_path: &Path) -> Result<Command, String> {
    if let Some(script) = freshness::rebuild_script(root) {
        let mut command = if is_executable(&script) {
            Command::new(&script)
        } else {
            let mut command = Command::new("bash");
            command.arg(&script);
            command
        };
        command.current_dir(root);
        return Ok(command);
    }

    let binary = std::env::current_exe()
        .map_err(|error| format!("cannot locate the running graphify-rs binary: {error}"))?;
    let output = graph_path
        .parent()
        .map_or_else(|| PathBuf::from("graphify-out/rs"), Path::to_path_buf);
    let mut command = Command::new(binary);
    command
        .current_dir(root)
        .arg("build")
        .arg("--path")
        .arg("crates")
        .arg("--code-only")
        .arg("--no-llm")
        .arg("--output")
        .arg(output)
        .arg("--format")
        .arg("json,report");
    Ok(command)
}

#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    path.metadata()
        .is_ok_and(|meta| meta.permissions().mode() & 0o111 != 0)
}

#[cfg(not(unix))]
fn is_executable(_path: &Path) -> bool {
    true
}

pub(crate) fn handle_refresh_graph(session: &mut GraphSession, args: &Value) -> Value {
    let full = args["full"].as_bool().unwrap_or(true);

    let Some(graph_path) = session.source.path().map(Path::to_path_buf) else {
        return tool_result_error(
            "refresh_graph needs a graph loaded from disk: this server serves an in-memory graph",
        );
    };
    let Some(root) = freshness::repository_root(&graph_path) else {
        return tool_result_error(&format!(
            "cannot find the indexed repository: no crates/ directory above {}",
            graph_path.display()
        ));
    };

    let Some(_running) = RunningGuard::acquire() else {
        return tool_result_error(BUSY_MESSAGE);
    };
    let lock = match RebuildLock::acquire(&lock_path(&graph_path)) {
        Ok(lock) => lock,
        Err(message) => return tool_result_error(&message),
    };

    let mut command = match rebuild_command(&root, &graph_path) {
        Ok(command) => command,
        Err(message) => return tool_result_error(&message),
    };

    let started = Instant::now();
    let finished = command.output();
    let duration_s = (started.elapsed().as_secs_f64() * 10.0).round() / 10.0;
    drop(lock);

    let output = match finished {
        Ok(output) => output,
        Err(error) => {
            return tool_result_error(&format!(
                "rebuild failed to start in {}: {error}",
                root.display()
            ));
        }
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return tool_result_error(&format!(
            "rebuild failed ({}): {}",
            output.status,
            tail(if stderr.trim().is_empty() {
                &stdout
            } else {
                &stderr
            })
        ));
    }

    let loaded_at = SystemTime::now();
    let observed_mtime = graph_path.metadata().and_then(|meta| meta.modified()).ok();
    let graph = match crate::load_graph(&graph_path) {
        Ok(graph) => graph,
        Err(error) => {
            return tool_result_error(&format!(
                "rebuild finished but reloading {} failed: {error}",
                graph_path.display()
            ));
        }
    };
    let index = crate::search::SearchIndex::build(&graph);
    let nodes = graph.node_count();
    let edges = graph.edge_count();

    session.graph = graph;
    session.index = index;
    session.source = GraphSource::from_file(&graph_path, loaded_at, observed_mtime);
    freshness::invalidate();

    let graph_freshness = Freshness::compute(&session.source);
    tool_result_text(
        &json!({
            "rebuilt": true,
            "full": full,
            "duration_s": duration_s,
            "nodes": nodes,
            "edges": edges,
            "graph_path": graph_path.display().to_string(),
            "graph": graph_freshness.to_json(),
        })
        .to_string(),
    )
}
