//! MCP (Model Context Protocol) server implementation.
//!
//! Implements JSON-RPC 2.0 over stdio for AI coding assistant integration.
//! Protocol spec: <https://modelcontextprotocol.io/>

mod handlers;
mod tools;

use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use graphify_core::graph::KnowledgeGraph;
use serde_json::{Value, json};
use tracing::{debug, error, info};

use crate::ServeError;
use crate::search::SearchIndex;

const SERVER_NAME: &str = "graphify-rs";
const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");
const PROTOCOL_VERSION: &str = "2024-11-05";

fn jsonrpc_response(id: &Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    })
}

fn jsonrpc_error(id: &Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}

fn dispatch_tools_call(
    graph: &KnowledgeGraph,
    index: &SearchIndex,
    source: &GraphSource,
    request: &Value,
) -> Value {
    let id = &request["id"];
    let tool_name = request["params"]["name"].as_str().unwrap_or("");
    let args = &request["params"]["arguments"];

    debug!("tools/call: {tool_name}");

    let result = match tool_name {
        "query_graph" => handlers::handle_query_graph(graph, index, args),
        "get_node" => handlers::handle_get_node(graph, args),
        "get_neighbors" => handlers::handle_get_neighbors(graph, args),
        "get_community" => handlers::handle_get_community(graph, args),
        "god_nodes" => handlers::handle_god_nodes(graph, args),
        "graph_stats" => handlers::handle_graph_stats(graph, source),
        "tree" => handlers::handle_tree(graph, args),
        "shortest_path" => handlers::handle_shortest_path(graph, args),
        "find_all_paths" => handlers::handle_find_all_paths(graph, args),
        "weighted_path" => handlers::handle_weighted_path(graph, args),
        "community_bridges" => handlers::handle_community_bridges(graph, args),
        "graph_diff" => handlers::handle_graph_diff(graph, args),
        "pagerank" => handlers::handle_pagerank(graph, args),
        "detect_cycles" => handlers::handle_detect_cycles(graph, args),
        "smart_summary" => handlers::handle_smart_summary(graph, args),
        "find_similar" => handlers::handle_find_similar(graph, args),
        "explore" => handlers::handle_explore(graph, index, args),
        _ => handlers::tool_result_error(&format!("Unknown tool: {tool_name}")),
    };

    jsonrpc_response(id, result)
}

fn dispatch(
    graph: &KnowledgeGraph,
    index: &SearchIndex,
    source: &GraphSource,
    request: &Value,
) -> Option<Value> {
    let method = request["method"].as_str().unwrap_or("");
    let id = &request["id"];

    match method {
        "initialize" => {
            info!("MCP initialize");
            Some(jsonrpc_response(
                id,
                json!({
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {}
                    },
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": SERVER_VERSION
                    }
                }),
            ))
        }
        "notifications/initialized" => {
            debug!("Client initialized");
            None
        }
        "tools/list" => {
            debug!("tools/list");
            Some(jsonrpc_response(
                id,
                json!({
                    "tools": tools::tool_definitions()
                }),
            ))
        }
        "tools/call" => Some(dispatch_tools_call(graph, index, source, request)),
        "ping" => Some(jsonrpc_response(id, json!({}))),
        _ => {
            if id.is_null() {
                None // notification, ignore
            } else {
                Some(jsonrpc_error(
                    id,
                    -32601,
                    &format!("Method not found: {method}"),
                ))
            }
        }
    }
}

/// Return the file's last-modified time, or `None` if it can't be read.
fn file_mtime(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// Where the served graph came from, when it was read, and which file mtime
/// that read was based on. The three drive the freshness fields of
/// `graph_stats` and the hot reload.
pub(crate) struct GraphSource {
    path: Option<PathBuf>,
    loaded_at: SystemTime,
    observed_mtime: Option<SystemTime>,
}

impl GraphSource {
    /// Record a graph read from `path` that started at `loaded_at`, from a file
    /// stamped `observed_mtime` just before the read. Keeping that stamp (and
    /// not one taken after the read) is what lets a rebuild landing during the
    /// read trigger a reload on the next request instead of being mistaken for
    /// the file that was read.
    fn from_file(path: &Path, loaded_at: SystemTime, observed_mtime: Option<SystemTime>) -> Self {
        Self {
            path: Some(path.to_path_buf()),
            loaded_at,
            observed_mtime,
        }
    }

    /// Graph served without a file behind it, used by tests.
    #[cfg(test)]
    fn in_memory(loaded_at: SystemTime, observed_mtime: Option<SystemTime>) -> Self {
        Self {
            path: None,
            loaded_at,
            observed_mtime,
        }
    }

    fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    fn loaded_at(&self) -> SystemTime {
        self.loaded_at
    }

    fn observed_mtime(&self) -> Option<SystemTime> {
        self.observed_mtime
    }

    /// Stamp of the graph file as it is on disk right now.
    fn current_mtime(&self) -> Option<SystemTime> {
        self.path.as_deref().and_then(file_mtime)
    }

    /// The file changed after the graph was read: the answer is one build behind.
    fn is_stale(&self, current_mtime: Option<SystemTime>) -> bool {
        current_mtime.is_some_and(|modified| modified > self.loaded_at)
    }
}

/// Reload the graph and search index from `path` when its mtime has advanced
/// past the one recorded in `source`. On success, updates all three in place.
/// On failure (e.g. the file is mid-write from a concurrent `graphify build`),
/// logs the error and keeps serving the previously loaded graph; the reload is
/// retried on the next request since `source` is left unchanged.
fn reload_if_changed(
    path: &Path,
    graph: &mut KnowledgeGraph,
    index: &mut SearchIndex,
    source: &mut GraphSource,
) {
    let current = file_mtime(path);
    if current.is_none() || current == source.observed_mtime() {
        return;
    }

    let loaded_at = SystemTime::now();
    match crate::load_graph(path) {
        Ok(new_graph) => {
            let new_index = SearchIndex::build(&new_graph);
            let stats = crate::graph_stats(&new_graph);
            let null = Value::Null;
            info!(
                "reloaded graph: {} nodes, {} edges",
                stats.get("node_count").unwrap_or(&null),
                stats.get("edge_count").unwrap_or(&null),
            );
            *graph = new_graph;
            *index = new_index;
            *source = GraphSource::from_file(path, loaded_at, current);
        }
        Err(e) => {
            error!("failed to reload graph {}: {e}", path.display());
        }
    }
}

/// Start the MCP server, reading JSON-RPC requests from stdin and writing
/// responses to stdout. Logs go to stderr so they don't interfere with the
/// protocol.
pub fn run_mcp_server(graph_path: &Path) -> Result<(), ServeError> {
    let loaded_at = SystemTime::now();
    let observed_mtime = file_mtime(graph_path);
    let mut graph = crate::load_graph(graph_path)?;
    let mut search_index = SearchIndex::build(&graph);
    let mut source = GraphSource::from_file(graph_path, loaded_at, observed_mtime);
    let stats = crate::graph_stats(&graph);
    let null = Value::Null;
    info!(
        "MCP server started: {} nodes, {} edges",
        stats.get("node_count").unwrap_or(&null),
        stats.get("edge_count").unwrap_or(&null),
    );

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut stdout_lock = stdout.lock();

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(e) => {
                error!("stdin read error: {e}");
                break;
            }
        };

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let request: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                error!("JSON parse error: {e}");
                let err = jsonrpc_error(&Value::Null, -32700, &format!("Parse error: {e}"));
                if let Ok(json) = serde_json::to_string(&err) {
                    let _ = writeln!(stdout_lock, "{}", json);
                }
                let _ = stdout_lock.flush();
                continue;
            }
        };

        reload_if_changed(graph_path, &mut graph, &mut search_index, &mut source);

        if let Some(response) = dispatch(&graph, &search_index, &source, &request) {
            let out = match serde_json::to_string(&response) {
                Ok(s) => s,
                Err(e) => {
                    error!("response serialization failed: {e}");
                    continue;
                }
            };
            if let Err(e) = writeln!(stdout_lock, "{}", out) {
                error!("stdout write error: {e}");
                break;
            }
            let _ = stdout_lock.flush();
        }
    }

    info!("MCP server shutting down");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use graphify_core::confidence::Confidence;
    use graphify_core::model::{GraphEdge, GraphNode, NodeType};
    use std::collections::HashMap;
    use std::time::{Duration, UNIX_EPOCH};

    /// Same dispatch, served from an in-memory graph with no file behind it.
    fn dispatch(graph: &KnowledgeGraph, index: &SearchIndex, request: &Value) -> Option<Value> {
        super::dispatch(
            graph,
            index,
            &GraphSource::in_memory(SystemTime::now(), None),
            request,
        )
    }

    fn make_node(id: &str, label: &str, community: Option<usize>) -> GraphNode {
        GraphNode {
            id: id.into(),
            label: label.into(),
            source_file: "test.rs".into(),
            source_location: None,
            node_type: NodeType::Class,
            community,
            extra: HashMap::new(),
        }
    }

    fn make_edge(src: &str, tgt: &str) -> GraphEdge {
        GraphEdge {
            source: src.into(),
            target: tgt.into(),
            relation: "calls".into(),
            confidence: Confidence::Extracted,
            confidence_score: 1.0,
            source_file: "test.rs".into(),
            source_location: None,
            weight: 1.0,
            provenance: None,
            extra: HashMap::new(),
        }
    }

    fn test_graph() -> KnowledgeGraph {
        let mut g = KnowledgeGraph::new();
        g.add_node(make_node("auth", "AuthService", Some(0)))
            .unwrap();
        g.add_node(make_node("user", "UserManager", Some(0)))
            .unwrap();
        g.add_node(make_node("db", "Database", Some(1))).unwrap();
        g.add_node(make_node("cache", "CacheLayer", Some(1)))
            .unwrap();
        g.add_edge(make_edge("auth", "user")).unwrap();
        g.add_edge(make_edge("auth", "db")).unwrap();
        g.add_edge(make_edge("user", "db")).unwrap();
        g.add_edge(make_edge("user", "cache")).unwrap();
        g
    }

    fn test_index(g: &KnowledgeGraph) -> SearchIndex {
        SearchIndex::build(g)
    }

    #[test]
    fn test_initialize() {
        let g = test_graph();
        let idx = test_index(&g);
        let req = json!({"jsonrpc": "2.0", "method": "initialize", "id": 1});
        let resp = dispatch(&g, &idx, &req).unwrap();
        assert_eq!(resp["id"], 1);
        assert!(resp["result"]["protocolVersion"].is_string());
        assert!(resp["result"]["capabilities"]["tools"].is_object());
        assert_eq!(resp["result"]["serverInfo"]["name"], SERVER_NAME);
    }

    #[test]
    fn test_tools_list() {
        let g = test_graph();
        let idx = test_index(&g);
        let req = json!({"jsonrpc": "2.0", "method": "tools/list", "id": 2});
        let resp = dispatch(&g, &idx, &req).unwrap();
        let tools = resp["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 17);

        let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert!(names.contains(&"query_graph"));
        assert!(names.contains(&"get_node"));
        assert!(names.contains(&"get_neighbors"));
        assert!(names.contains(&"get_community"));
        assert!(names.contains(&"god_nodes"));
        assert!(names.contains(&"graph_stats"));
        assert!(names.contains(&"tree"));
        assert!(names.contains(&"shortest_path"));
    }

    #[test]
    fn test_query_graph() {
        let g = test_graph();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 3,
            "params": {"name": "query_graph", "arguments": {"question": "auth service"}}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("Knowledge Graph Context"));
        assert!(text.contains("AuthService"));
    }

    #[test]
    fn test_get_node() {
        let g = test_graph();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 4,
            "params": {"name": "get_node", "arguments": {"node_id": "auth"}}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("AuthService"));
        assert!(text.contains("\"degree\""));
    }

    #[test]
    fn test_get_node_not_found() {
        let g = test_graph();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 5,
            "params": {"name": "get_node", "arguments": {"node_id": "nonexistent"}}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        assert!(resp["result"]["isError"].as_bool().unwrap_or(false));
    }

    #[test]
    fn test_get_neighbors() {
        let g = test_graph();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 6,
            "params": {"name": "get_neighbors", "arguments": {"node_id": "auth", "depth": 1}}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("total_neighbors"));
    }

    #[test]
    fn test_get_community() {
        let g = test_graph();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 7,
            "params": {"name": "get_community", "arguments": {"community_id": 0}}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("AuthService") || text.contains("UserManager"));
    }

    #[test]
    fn test_god_nodes() {
        let g = test_graph();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 8,
            "params": {"name": "god_nodes", "arguments": {"top_n": 3}}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("god_nodes"));
    }

    #[test]
    fn test_graph_stats() {
        let g = test_graph();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 9,
            "params": {"name": "graph_stats", "arguments": {}}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("node_count"));
        assert!(text.contains("edge_count"));
    }

    #[test]
    fn test_shortest_path() {
        let g = test_graph();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 10,
            "params": {"name": "shortest_path", "arguments": {"source": "auth", "target": "cache"}}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("path_length"));
        // auth -> user -> cache = length 2
        let parsed: Value = serde_json::from_str(text).unwrap();
        assert_eq!(parsed["path_length"], 2);
    }

    #[test]
    fn test_shortest_path_no_path() {
        let mut g = KnowledgeGraph::new();
        g.add_node(make_node("a", "A", None)).unwrap();
        g.add_node(make_node("b", "B", None)).unwrap();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 11,
            "params": {"name": "shortest_path", "arguments": {"source": "a", "target": "b"}}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("No path found"));
    }

    #[test]
    fn test_shortest_path_same_node() {
        let g = test_graph();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 12,
            "params": {"name": "shortest_path", "arguments": {"source": "auth", "target": "auth"}}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let parsed: Value = serde_json::from_str(text).unwrap();
        assert_eq!(parsed["path_length"], 0);
    }

    #[test]
    fn test_unknown_tool() {
        let g = test_graph();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 13,
            "params": {"name": "nonexistent_tool", "arguments": {}}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        assert!(resp["result"]["isError"].as_bool().unwrap_or(false));
    }

    #[test]
    fn test_unknown_method() {
        let g = test_graph();
        let idx = test_index(&g);
        let req = json!({"jsonrpc": "2.0", "method": "unknown/method", "id": 14});
        let resp = dispatch(&g, &idx, &req).unwrap();
        assert!(resp["error"].is_object());
        assert_eq!(resp["error"]["code"], -32601);
    }

    #[test]
    fn test_notification_no_response() {
        let g = test_graph();
        let idx = test_index(&g);
        let req = json!({"jsonrpc": "2.0", "method": "notifications/initialized"});
        assert!(dispatch(&g, &idx, &req).is_none());
    }

    #[test]
    fn test_ping() {
        let g = test_graph();
        let idx = test_index(&g);
        let req = json!({"jsonrpc": "2.0", "method": "ping", "id": 15});
        let resp = dispatch(&g, &idx, &req).unwrap();
        assert_eq!(resp["id"], 15);
        assert!(resp["result"].is_object());
    }

    #[test]
    fn test_find_all_paths() {
        let g = test_graph();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 20,
            "params": {"name": "find_all_paths", "arguments": {
                "source": "auth", "target": "db", "max_length": 4
            }}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let parsed: serde_json::Value = serde_json::from_str(text).unwrap();
        assert!(
            parsed["paths_total"].as_u64().unwrap() >= 2,
            "should find multiple paths"
        );
    }

    #[test]
    fn test_find_all_paths_no_path() {
        let mut g = KnowledgeGraph::new();
        g.add_node(make_node("x", "X", None)).unwrap();
        g.add_node(make_node("y", "Y", None)).unwrap();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 21,
            "params": {"name": "find_all_paths", "arguments": {
                "source": "x", "target": "y"
            }}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let parsed: serde_json::Value = serde_json::from_str(text).unwrap();
        assert_eq!(parsed["paths_total"].as_u64().unwrap(), 0);
        assert_eq!(parsed["paths_shown"].as_u64().unwrap(), 0);
        assert_eq!(parsed["truncated"], false);
    }

    #[test]
    fn test_weighted_path() {
        let g = test_graph();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 22,
            "params": {"name": "weighted_path", "arguments": {
                "source": "auth", "target": "cache"
            }}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let parsed: serde_json::Value = serde_json::from_str(text).unwrap();
        assert!(parsed["path_length"].as_u64().unwrap() >= 1);
        assert!(parsed["total_cost"].as_f64().unwrap() > 0.0);
    }

    #[test]
    fn test_weighted_path_not_found() {
        let mut g = KnowledgeGraph::new();
        g.add_node(make_node("x", "X", None)).unwrap();
        g.add_node(make_node("y", "Y", None)).unwrap();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 23,
            "params": {"name": "weighted_path", "arguments": {
                "source": "x", "target": "y"
            }}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("No path found"));
    }

    #[test]
    fn test_community_bridges() {
        let g = test_graph();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 24,
            "params": {"name": "community_bridges", "arguments": {"top_n": 5}}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let parsed: serde_json::Value = serde_json::from_str(text).unwrap();
        assert!(parsed["bridges"].as_array().is_some());
    }

    #[test]
    fn test_graph_diff_missing_file() {
        let g = test_graph();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 25,
            "params": {"name": "graph_diff", "arguments": {
                "other_graph": "/nonexistent/graph.json"
            }}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("Failed to load graph"));
    }

    #[test]
    fn test_find_all_paths_missing_source() {
        let g = test_graph();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 26,
            "params": {"name": "find_all_paths", "arguments": {
                "source": "nonexistent", "target": "db"
            }}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("not found"));
    }

    #[test]
    fn test_weighted_path_with_min_confidence() {
        let g = test_graph();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 27,
            "params": {"name": "weighted_path", "arguments": {
                "source": "auth", "target": "db", "min_confidence": 0.5
            }}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let parsed: serde_json::Value = serde_json::from_str(text).unwrap();
        assert!(parsed["path_length"].as_u64().unwrap() >= 1);
    }

    fn suggest_graph() -> KnowledgeGraph {
        let mut g = KnowledgeGraph::new();
        for id in [
            "crates_a_src_mod_rs_cullingdebugviewmodels",
            "crates_b_src_mod_rs_cullingdebugviewmodels",
            "crates_c_src_mod_rs_cullingdebugviewmodels",
        ] {
            g.add_node(make_node(id, "CullingDebugViewModels", None))
                .unwrap();
        }
        g.add_node(make_node("crates_d_src_mod_rs_calls_b", "CallsB", None))
            .unwrap();
        g.add_node(make_node("crates_d_src_mod_rs_calls_c", "CallsC", None))
            .unwrap();
        g.add_edge(make_edge(
            "crates_d_src_mod_rs_calls_b",
            "crates_b_src_mod_rs_cullingdebugviewmodels",
        ))
        .unwrap();
        g.add_edge(make_edge(
            "crates_d_src_mod_rs_calls_c",
            "crates_b_src_mod_rs_cullingdebugviewmodels",
        ))
        .unwrap();
        g.add_edge(make_edge(
            "crates_b_src_mod_rs_cullingdebugviewmodels",
            "crates_a_src_mod_rs_cullingdebugviewmodels",
        ))
        .unwrap();
        g
    }

    #[test]
    fn test_get_node_suggests_full_ids_for_a_bare_name() {
        let g = suggest_graph();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 30,
            "params": {"name": "get_node", "arguments": {"node_id": "CullingDebugViewModels"}}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        assert!(resp["result"]["isError"].as_bool().unwrap_or(false));
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(
            text.starts_with("Node not found: CullingDebugViewModels. Did you mean: "),
            "unexpected message: {text}"
        );
        assert!(
            text.contains("crates_b_src_mod_rs_cullingdebugviewmodels (degree 3)"),
            "unexpected message: {text}"
        );
        assert!(
            text.contains("crates_a_src_mod_rs_cullingdebugviewmodels (degree 1)"),
            "unexpected message: {text}"
        );
        let first = text
            .find("crates_b_src_mod_rs_cullingdebugviewmodels")
            .unwrap();
        let second = text
            .find("crates_a_src_mod_rs_cullingdebugviewmodels")
            .unwrap();
        assert!(first < second, "highest degree comes first: {text}");
    }

    #[test]
    fn test_get_neighbors_suggests_full_ids_for_a_bare_name() {
        let g = suggest_graph();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 31,
            "params": {"name": "get_neighbors", "arguments": {"node_id": "cullingdebugviewmodels"}}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(
            text.starts_with(
                "Node not found: cullingdebugviewmodels. Did you mean: crates_b_src_mod_rs_cullingdebugviewmodels"
            ),
            "unexpected message: {text}"
        );
    }

    #[test]
    fn test_unknown_node_name_states_the_expected_id_shape() {
        let g = test_graph();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 32,
            "params": {"name": "get_node", "arguments": {"node_id": "CullingDebugViewModels"}}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert_eq!(
            text,
            "Node not found: CullingDebugViewModels. ids look like crates_<crate>_src_<module>_rs_<symbol>; use query_graph with a bare name to find one"
        );
    }

    #[test]
    fn test_node_suggestions_stop_at_five() {
        let mut g = KnowledgeGraph::new();
        g.add_node(make_node("crates_x_src_mod_rs_hub", "Hub", None))
            .unwrap();
        for branch in 0..7 {
            let id = format!("crates_a_src_m{branch}_rs_widget");
            g.add_node(make_node(&id, "Widget", None)).unwrap();
        }
        for branch in 0..3 {
            g.add_edge(make_edge(
                &format!("crates_a_src_m{branch}_rs_widget"),
                "crates_x_src_mod_rs_hub",
            ))
            .unwrap();
        }

        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 33,
            "params": {"name": "get_node", "arguments": {"node_id": "widget"}}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert_eq!(
            text.matches("(degree ").count(),
            5,
            "unexpected message: {text}"
        );
        assert!(text.contains("crates_a_src_m0_rs_widget (degree 1)"));
        assert!(!text.contains("crates_a_src_m6_rs_widget"));
    }

    fn fan_graph(branches: usize, label: &str) -> KnowledgeGraph {
        let mut g = KnowledgeGraph::new();
        g.add_node(make_node("src", "Src", None)).unwrap();
        g.add_node(make_node("dst", "Dst", None)).unwrap();
        for branch in 0..branches {
            let mid = format!("mid{branch}");
            g.add_node(make_node(&mid, label, None)).unwrap();
            g.add_edge(make_edge("src", &mid)).unwrap();
            g.add_edge(make_edge(&mid, "dst")).unwrap();
        }
        g
    }

    fn find_all_paths_text(g: &KnowledgeGraph, arguments: Value) -> String {
        let idx = test_index(g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 34,
            "params": {"name": "find_all_paths", "arguments": arguments}
        });
        let resp = dispatch(g, &idx, &req).unwrap();
        resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .to_string()
    }

    #[test]
    fn test_find_all_paths_reports_edges_not_nodes() {
        let g = test_graph();
        let text = find_all_paths_text(&g, json!({"source": "auth", "target": "db"}));
        let parsed: Value = serde_json::from_str(&text).unwrap();
        let paths = parsed["paths"].as_array().unwrap();
        assert_eq!(paths.len(), 2);
        for path in paths {
            assert!(path.get("length").is_none(), "length is now edges: {path}");
            let nodes = path["nodes"].as_array().unwrap().len();
            assert_eq!(path["edges"].as_u64().unwrap() as usize, nodes - 1);
        }
        assert_eq!(paths[0]["edges"], 1);
        assert_eq!(paths[1]["edges"], 2);
    }

    #[test]
    fn test_find_all_paths_bounds_max_length_in_edges() {
        let g = fan_graph(3, "Mid");
        let text = find_all_paths_text(
            &g,
            json!({"source": "src", "target": "dst", "max_length": 1}),
        );
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed["paths_total"], 0);
        assert_eq!(parsed["truncated"], false);
    }

    #[test]
    fn test_find_all_paths_keeps_every_path_within_defaults() {
        let g = fan_graph(3, "Mid");
        let text = find_all_paths_text(&g, json!({"source": "src", "target": "dst"}));
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed["paths_total"], 3);
        assert_eq!(parsed["paths_shown"], 3);
        assert_eq!(parsed["truncated"], false);
        assert!(parsed.get("note").is_none());
    }

    #[test]
    fn test_find_all_paths_truncates_to_max_paths() {
        let g = fan_graph(8, "Mid");
        let text = find_all_paths_text(
            &g,
            json!({"source": "src", "target": "dst", "max_paths": 3}),
        );
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed["paths_total"], 8);
        assert_eq!(parsed["paths_shown"], 3);
        assert_eq!(parsed["truncated"], true);
        assert_eq!(parsed["paths"].as_array().unwrap().len(), 3);
        assert!(
            parsed["note"]
                .as_str()
                .unwrap()
                .contains("3 of 8 paths returned")
        );
    }

    #[test]
    fn test_find_all_paths_truncates_to_budget_bytes() {
        let long_label = "x".repeat(400);
        let g = fan_graph(8, &long_label);
        let text = find_all_paths_text(
            &g,
            json!({"source": "src", "target": "dst", "budget_bytes": 1000}),
        );
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed["paths_total"], 8);
        assert_eq!(parsed["paths_shown"], 1);
        assert_eq!(parsed["truncated"], true);
        assert!(
            parsed["note"]
                .as_str()
                .unwrap()
                .contains("raise max_paths or budget_bytes")
        );
    }

    #[test]
    fn test_graph_stats_reports_freshness_fields() {
        let g = test_graph();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 35,
            "params": {"name": "graph_stats", "arguments": {}}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let parsed: Value = serde_json::from_str(text).unwrap();
        assert!(parsed["graph_path"].is_null());
        assert!(parsed["file_modified_at"].is_null());
        assert_eq!(parsed["stale"], false);
        let loaded_at = parsed["loaded_at"].as_str().unwrap();
        assert_eq!(loaded_at.len(), 20);
        assert!(loaded_at.ends_with('Z'));
        assert!(
            parsed["reload_hint"]
                .as_str()
                .unwrap()
                .contains("reloads the graph automatically")
        );
    }

    #[test]
    fn test_graph_stats_flags_a_file_newer_than_the_load() {
        let path =
            std::env::temp_dir().join(format!("graphify_stats_stale_{}.json", std::process::id()));
        std::fs::write(&path, "{}").unwrap();
        let source = GraphSource::from_file(&path, UNIX_EPOCH, Some(UNIX_EPOCH));
        let g = test_graph();

        let resp = handlers::handle_graph_stats(&g, &source);
        let text = resp["content"][0]["text"].as_str().unwrap();
        let parsed: Value = serde_json::from_str(text).unwrap();
        assert_eq!(parsed["stale"].as_bool(), Some(true));
        assert_eq!(parsed["graph_path"], path.display().to_string());
        assert_eq!(parsed["loaded_at"], "1970-01-01T00:00:00Z");
        assert!(parsed["file_modified_at"].as_str().unwrap().ends_with('Z'));
        assert!(
            parsed["reload_hint"]
                .as_str()
                .unwrap()
                .contains("changed on disk after load")
        );

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn test_format_utc_matches_known_instants() {
        assert_eq!(handlers::format_utc(UNIX_EPOCH), "1970-01-01T00:00:00Z");
        assert_eq!(
            handlers::format_utc(UNIX_EPOCH + Duration::from_secs(1_700_000_000)),
            "2023-11-14T22:13:20Z"
        );
        assert_eq!(
            handlers::format_utc(UNIX_EPOCH + Duration::from_secs(1_709_164_800)),
            "2024-02-29T00:00:00Z"
        );
    }
}
