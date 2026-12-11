//! Graph freshness: how old the served graph is and whether the sources moved.
//!
//! The answer rides on every MCP response so a stale graph can never be
//! mistaken for the current code. Walking `crates/` is capped by a short
//! cache because the repository holds tens of thousands of files.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime};

use serde_json::{Value, json};

use super::GraphSource;

/// The newest source mtime is reused for this long before `crates/` is walked again.
const SCAN_CACHE_TTL: Duration = Duration::from_secs(10);

/// Directory under the repository root that holds the indexed sources.
const SOURCE_DIR: &str = "crates";

/// Build directories never hold source, and they dominate the file count.
const SKIPPED_DIR: &str = "target";

struct SourceScan {
    root: PathBuf,
    scanned_at: Instant,
    newest: Option<SystemTime>,
}

static SCAN_CACHE: Mutex<Option<SourceScan>> = Mutex::new(None);

/// Repository root of the indexed tree: the closest ancestor of `graph_path`
/// that holds a `crates/` directory.
pub(crate) fn repository_root(graph_path: &Path) -> Option<PathBuf> {
    let mut current = graph_path.parent();
    while let Some(dir) = current {
        if dir.join(SOURCE_DIR).is_dir() {
            return Some(dir.to_path_buf());
        }
        current = dir.parent();
    }
    None
}

/// Rebuild script shipped by the indexed repository, when it exists.
pub(crate) fn rebuild_script(root: &Path) -> Option<PathBuf> {
    let script = root.join("tools/graphe/rafraichir.sh");
    script.is_file().then_some(script)
}

/// Newest mtime under `<root>/crates`, cached for [`SCAN_CACHE_TTL`].
fn newest_source_mtime(root: &Path) -> Option<SystemTime> {
    {
        let cache = SCAN_CACHE.lock();
        if let Ok(cache) = cache
            && let Some(scan) = cache.as_ref()
        {
            if scan.root == root && scan.scanned_at.elapsed() < SCAN_CACHE_TTL {
                return scan.newest;
            }
        }
    }

    let newest = walk_newest_mtime(&root.join(SOURCE_DIR));

    if let Ok(mut cache) = SCAN_CACHE.lock() {
        *cache = Some(SourceScan {
            root: root.to_path_buf(),
            scanned_at: Instant::now(),
            newest,
        });
    }
    newest
}

fn walk_newest_mtime(root: &Path) -> Option<SystemTime> {
    let mut newest: Option<SystemTime> = None;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name == SKIPPED_DIR || name.starts_with('.') {
                continue;
            }
            if file_type.is_dir() {
                stack.push(entry.path());
                continue;
            }
            let Ok(modified) = entry.metadata().and_then(|meta| meta.modified()) else {
                continue;
            };
            if newest.is_none_or(|current| modified > current) {
                newest = Some(modified);
            }
        }
    }
    newest
}

/// Drop the cached scan, so a rebuild is judged on the files it just wrote.
pub(crate) fn invalidate() {
    if let Ok(mut cache) = SCAN_CACHE.lock() {
        *cache = None;
    }
}

/// Freshness of the served graph, as carried by every MCP response.
#[derive(Debug, Clone)]
pub(crate) struct Freshness {
    pub built_at: String,
    pub age_seconds: u64,
    pub stale: bool,
    pub stale_hint: String,
}

impl Freshness {
    pub(crate) fn compute(source: &GraphSource) -> Self {
        let built = source.built_at();
        let age_seconds = SystemTime::now()
            .duration_since(built)
            .map_or(0, |elapsed| elapsed.as_secs());
        let script = source
            .path()
            .and_then(repository_root)
            .map(|root| root.join("tools/graphe/rafraichir.sh").display().to_string())
            .unwrap_or_else(|| "tools/graphe/rafraichir.sh".to_string());

        let stale = match (source.path(), source.path().and_then(repository_root)) {
            (Some(path), Some(root)) => {
                let graph_mtime = path
                    .metadata()
                    .and_then(|meta| meta.modified())
                    .ok()
                    .or(source.observed_mtime());
                match (graph_mtime, newest_source_mtime(&root)) {
                    (Some(graph_mtime), Some(source_mtime)) => source_mtime > graph_mtime,
                    _ => false,
                }
            }
            _ => false,
        };

        let stale_hint = if stale {
            format!(
                "graph stale: rebuilt {} ago, sources changed since ({script})",
                format_age(age_seconds)
            )
        } else {
            format!("graph fresh: rebuilt {} ago", format_age(age_seconds))
        };

        Self {
            built_at: format_utc(built),
            age_seconds,
            stale,
            stale_hint,
        }
    }

    pub(crate) fn to_json(&self) -> Value {
        json!({
            "built_at": self.built_at,
            "age_seconds": self.age_seconds,
            "stale": self.stale,
            "stale_hint": self.stale_hint,
        })
    }
}

/// Compact age: `42 s`, `42 min`, `3 h`, `2 d`.
pub(crate) fn format_age(seconds: u64) -> String {
    match seconds {
        0..=59 => format!("{seconds} s"),
        60..=3_599 => format!("{} min", seconds / 60),
        3_600..=86_399 => format!("{} h", seconds / 3_600),
        _ => format!("{} d", seconds / 86_400),
    }
}

/// `YYYY-MM-DDThh:mm:ssZ`, shared with `graph_stats`.
pub(crate) fn format_utc(time: SystemTime) -> String {
    super::handlers::format_utc(time)
}
