//! MCP (Model Context Protocol) server implementation.
//!
//! Implements JSON-RPC 2.0 over stdio for AI coding assistant integration.
//! Protocol spec: <https://modelcontextprotocol.io/>

mod ecs;
mod freshness;
mod handlers;
mod rebuild;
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
        "systems_in_schedule" => ecs::handle_systems_in_schedule(graph, args),
        "systems_gated_by" => ecs::handle_systems_gated_by(graph, args),
        "set_members" => ecs::handle_set_members(graph, args),
        "conditions_in_schedule" => ecs::handle_conditions_in_schedule(graph, args),
        "schedule_summary" => ecs::handle_schedule_summary(graph, args),
        _ => handlers::tool_result_error(&format!("Unknown tool: {tool_name}")),
    };

    jsonrpc_response(id, result)
}

/// Graph, search index and provenance, kept together so `refresh_graph` can
/// swap all three under one borrow.
pub(crate) struct GraphSession {
    graph: KnowledgeGraph,
    index: SearchIndex,
    source: GraphSource,
}

impl GraphSession {
    fn new(graph: KnowledgeGraph, index: SearchIndex, source: GraphSource) -> Self {
        Self {
            graph,
            index,
            source,
        }
    }
}

/// Same dispatch, plus the two things that need a mutable session: the rebuild
/// itself, and the freshness block riding on every answer.
fn dispatch_session(session: &mut GraphSession, request: &Value) -> Option<Value> {
    let method = request["method"].as_str().unwrap_or("");
    let is_tool_call = method == "tools/call";

    if is_tool_call && request["params"]["name"] == "refresh_graph" {
        let result = rebuild::handle_refresh_graph(session, &request["params"]["arguments"]);
        return Some(attach_freshness(
            jsonrpc_response(&request["id"], result),
            &session.source,
            true,
        ));
    }

    let response = dispatch(
        &session.graph,
        &session.index,
        &session.source,
        request,
    )?;
    Some(attach_freshness(response, &session.source, is_tool_call))
}

/// Add `graph` to the response and, when the graph is behind its sources, put
/// the warning first in the tool answer.
///
/// The warning is a separate content block so JSON answers stay parseable.
fn attach_freshness(mut response: Value, source: &GraphSource, is_tool_call: bool) -> Value {
    let freshness = freshness::Freshness::compute(source);
    let Some(result) = response.get_mut("result") else {
        return response;
    };
    if !result.is_object() {
        return response;
    }
    result["graph"] = freshness.to_json();
    if freshness.stale
        && is_tool_call
        && let Some(content) = result.get_mut("content").and_then(Value::as_array_mut)
    {
        content.insert(0, json!({"type": "text", "text": freshness.stale_hint}));
    }
    response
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

    /// When the served graph was written: the file's mtime, or the load time
    /// for a graph with no file behind it.
    fn built_at(&self) -> SystemTime {
        self.current_mtime()
            .or(self.observed_mtime)
            .unwrap_or(self.loaded_at)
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
fn reload_if_changed(path: &Path, session: &mut GraphSession) {
    let current = file_mtime(path);
    if current.is_none() || current == session.source.observed_mtime() {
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
            session.graph = new_graph;
            session.index = new_index;
            session.source = GraphSource::from_file(path, loaded_at, current);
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
    let graph = crate::load_graph(graph_path)?;
    let search_index = SearchIndex::build(&graph);
    let mut session = GraphSession::new(
        graph,
        search_index,
        GraphSource::from_file(graph_path, loaded_at, observed_mtime),
    );
    let stats = crate::graph_stats(&session.graph);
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

        reload_if_changed(graph_path, &mut session);

        if let Some(response) = dispatch_session(&mut session, &request) {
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
            test_only: false,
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
            test_only: false,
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
        assert_eq!(tools.len(), 23);

        let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert!(names.contains(&"query_graph"));
        assert!(names.contains(&"get_node"));
        assert!(names.contains(&"get_neighbors"));
        assert!(names.contains(&"get_community"));
        assert!(names.contains(&"god_nodes"));
        assert!(names.contains(&"graph_stats"));
        assert!(names.contains(&"tree"));
        assert!(names.contains(&"shortest_path"));
        assert!(names.contains(&"systems_in_schedule"));
        assert!(names.contains(&"systems_gated_by"));
        assert!(names.contains(&"set_members"));
        assert!(names.contains(&"conditions_in_schedule"));
        assert!(names.contains(&"schedule_summary"));
        assert!(names.contains(&"refresh_graph"));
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
            text.starts_with("Node not found: CullingDebugViewModels. 3 nodes end with "),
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
                "Node not found: cullingdebugviewmodels. 3 nodes end with 'cullingdebugviewmodels'"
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
        assert!(
            text.starts_with("No node matches 'CullingDebugViewModels'"),
            "unexpected message: {text}"
        );
        assert!(
            text.contains("do not retry this call"),
            "the message must stop the retry loop: {text}"
        );
    }

    #[test]
    fn test_get_node_resolves_a_unique_bare_name() {
        let mut g = KnowledgeGraph::new();
        g.add_node(make_node("crates_a_src_mod_rs_uniquefoo", "UniqueFoo", None))
            .unwrap();
        g.add_node(make_node("crates_a_src_mod_rs_otherthing", "OtherThing", None))
            .unwrap();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 33,
            "params": {"name": "get_node", "arguments": {"node_id": "uniquefoo"}}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        assert_ne!(resp["result"]["isError"].as_bool(), Some(true));
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("crates_a_src_mod_rs_uniquefoo"), "{text}");
        assert!(text.contains("UniqueFoo"), "{text}");
    }

    #[test]
    fn test_get_node_names_the_nearest_symbols_on_a_typo() {
        let mut g = KnowledgeGraph::new();
        g.add_node(make_node("crates_a_src_mod_rs_uniquefoo", "UniqueFoo", None))
            .unwrap();
        let idx = test_index(&g);
        let req = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 34,
            "params": {"name": "get_node", "arguments": {"node_id": "UniqueFooX"}}
        });
        let resp = dispatch(&g, &idx, &req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.starts_with("No node matches 'UniqueFooX'"), "{text}");
        assert!(text.contains("Nearest names"), "{text}");
        assert!(text.contains("uniquefoo"), "{text}");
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

    fn ecs_node(id: &str, label: &str, node_type: NodeType) -> GraphNode {
        GraphNode {
            id: id.into(),
            label: label.into(),
            source_file: "ecs.rs".into(),
            source_location: None,
            node_type,
            community: None,
            extra: HashMap::new(),
            test_only: false,
        }
    }

    fn ecs_edge(source: &str, target: &str, relation: &str) -> GraphEdge {
        GraphEdge {
            source: source.into(),
            target: target.into(),
            relation: relation.into(),
            confidence: Confidence::Extracted,
            confidence_score: 1.0,
            source_file: "ecs.rs".into(),
            source_location: None,
            weight: 1.0,
            provenance: None,
            extra: HashMap::new(),
            test_only: false,
        }
    }

    const TERRAIN_CHUNKS: &str = "system:Terrain.rs:UpdateTerrainChunks";
    const TERRAIN_LODS: &str = "system:Terrain.rs:UpdateTerrainLods";
    const PLAYER_MOVE: &str = "system:Player.rs:UpdatePlayerMovement";
    const CAMERA_FOLLOW: &str = "system:Player.rs:UpdateCameraFollow";
    const NETWORK_TICK: &str = "system:Network.rs:UpdateNetworkTick";
    const PARTY_SET: &str = "set:SystemesDePartie::SurLaPlanete";

    fn ecs_graph() -> KnowledgeGraph {
        let mut g = KnowledgeGraph::new();
        for (id, label, node_type) in [
            ("schedule:Update", "Update", NodeType::Module),
            ("schedule:FixedUpdate", "FixedUpdate", NodeType::Module),
            (PARTY_SET, "SystemesDePartie::SurLaPlanete", NodeType::Namespace),
            ("set:Physics", "Physics", NodeType::Namespace),
            ("condition:HasBatches", "HasBatches", NodeType::Concept),
            ("condition:in_state(Playing)", "in_state(Playing)", NodeType::Concept),
            (TERRAIN_CHUNKS, "UpdateTerrainChunks", NodeType::Function),
            (TERRAIN_LODS, "UpdateTerrainLods", NodeType::Function),
            (PLAYER_MOVE, "UpdatePlayerMovement", NodeType::Function),
            (CAMERA_FOLLOW, "UpdateCameraFollow", NodeType::Function),
            (NETWORK_TICK, "UpdateNetworkTick", NodeType::Function),
        ] {
            g.add_node(ecs_node(id, label, node_type)).unwrap();
        }
        for (source, target, relation) in [
            (TERRAIN_CHUNKS, "schedule:Update", "registered_in"),
            (TERRAIN_LODS, "schedule:Update", "registered_in"),
            (PLAYER_MOVE, "schedule:Update", "registered_in"),
            (CAMERA_FOLLOW, "schedule:Update", "registered_in"),
            (NETWORK_TICK, "schedule:FixedUpdate", "registered_in"),
            (TERRAIN_CHUNKS, PARTY_SET, "in_set"),
            (TERRAIN_LODS, PARTY_SET, "in_set"),
            (PLAYER_MOVE, "set:Physics", "in_set"),
            (TERRAIN_CHUNKS, "condition:HasBatches", "gated_by"),
            (TERRAIN_LODS, "condition:HasBatches", "gated_by"),
            (PLAYER_MOVE, "condition:in_state(Playing)", "gated_by"),
            (NETWORK_TICK, "condition:HasBatches", "gated_by"),
            (PARTY_SET, "schedule:Update", "registered_in"),
            ("set:Physics", "schedule:Update", "registered_in"),
            (PARTY_SET, "condition:HasBatches", "set_gated_by"),
        ] {
            g.add_edge(ecs_edge(source, target, relation)).unwrap();
        }
        g
    }

    fn tool_result(g: &KnowledgeGraph, name: &str, arguments: Value) -> Value {
        let idx = test_index(g);
        let request = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 90,
            "params": {"name": name, "arguments": arguments}
        });
        dispatch(g, &idx, &request).unwrap()["result"].clone()
    }

    fn tool_text(g: &KnowledgeGraph, name: &str, arguments: Value) -> String {
        tool_result(g, name, arguments)["content"][0]["text"]
            .as_str()
            .unwrap()
            .to_string()
    }

    const TEST_PROBE: &str = "system:Probe.rs:Count";

    /// `ecs_graph()` plus one system registered only from a `#[cfg(test)]` module.
    fn ecs_graph_with_test_wiring() -> KnowledgeGraph {
        let mut g = ecs_graph();
        g.add_node(ecs_node(TEST_PROBE, "Count", NodeType::Function))
            .unwrap();
        for (source, target, relation) in [
            (TEST_PROBE, "schedule:Update", "registered_in"),
            (TEST_PROBE, PARTY_SET, "in_set"),
        ] {
            let mut edge = ecs_edge(source, target, relation);
            edge.test_only = true;
            g.add_edge(edge).unwrap();
        }
        g
    }

    #[test]
    fn test_systems_in_schedule_ignores_test_only_wiring_by_default() {
        let g = ecs_graph_with_test_wiring();

        let parsed: Value = serde_json::from_str(&tool_text(
            &g,
            "systems_in_schedule",
            json!({"schedule": "Update"}),
        ))
        .unwrap();
        assert_eq!(parsed["inclure_tests"], false);
        assert_eq!(parsed["total"], 4);
        assert!(
            parsed["systems"]
                .as_array()
                .unwrap()
                .iter()
                .all(|row| row["id"] != TEST_PROBE)
        );

        let with_tests: Value = serde_json::from_str(&tool_text(
            &g,
            "systems_in_schedule",
            json!({"schedule": "Update", "inclure_tests": true}),
        ))
        .unwrap();
        assert_eq!(with_tests["inclure_tests"], true);
        assert_eq!(with_tests["total"], 5);
        assert!(
            with_tests["systems"]
                .as_array()
                .unwrap()
                .iter()
                .any(|row| row["id"] == TEST_PROBE)
        );
    }

    #[test]
    fn test_schedule_summary_ignores_test_only_wiring_by_default() {
        let g = ecs_graph_with_test_wiring();

        let parsed: Value =
            serde_json::from_str(&tool_text(&g, "schedule_summary", json!({"schedule": "Update"})))
                .unwrap();
        assert_eq!(parsed["systems"], 4);

        let with_tests: Value = serde_json::from_str(&tool_text(
            &g,
            "schedule_summary",
            json!({"schedule": "Update", "inclure_tests": true}),
        ))
        .unwrap();
        assert_eq!(with_tests["systems"], 5);
    }

    #[test]
    fn test_set_members_ignores_test_only_wiring_by_default() {
        let g = ecs_graph_with_test_wiring();
        let parsed: Value = serde_json::from_str(&tool_text(
            &g,
            "set_members",
            json!({"set": "SystemesDePartie::SurLaPlanete"}),
        ))
        .unwrap();
        assert_eq!(parsed["total"], 2);

        let with_tests: Value = serde_json::from_str(&tool_text(
            &g,
            "set_members",
            json!({"set": "SystemesDePartie::SurLaPlanete", "inclure_tests": true}),
        ))
        .unwrap();
        assert_eq!(with_tests["total"], 3);
    }

    #[test]
    fn test_systems_in_schedule_lists_conditions_and_sets() {
        let g = ecs_graph();
        let text = tool_text(&g, "systems_in_schedule", json!({"schedule": "Update"}));
        let parsed: Value = serde_json::from_str(&text).unwrap();

        assert_eq!(parsed["schedule"]["id"], "schedule:Update");
        assert_eq!(parsed["total"], 4);
        assert_eq!(parsed["truncated"], false);

        let systems = parsed["systems"].as_array().unwrap();
        let chunks = systems
            .iter()
            .find(|row| row["id"] == TERRAIN_CHUNKS)
            .expect("UpdateTerrainChunks runs in Update");
        assert_eq!(chunks["label"], "UpdateTerrainChunks");
        assert_eq!(chunks["conditions"], json!(["HasBatches"]));
        assert_eq!(
            chunks["sets"],
            json!(["SystemesDePartie::SurLaPlanete"])
        );

        let camera = systems
            .iter()
            .find(|row| row["id"] == CAMERA_FOLLOW)
            .unwrap();
        assert_eq!(camera["conditions"], json!([]));
        assert_eq!(camera["sets"], json!([]));
    }

    #[test]
    fn test_systems_in_schedule_reports_the_total_when_truncated() {
        let g = ecs_graph();
        let text = tool_text(
            &g,
            "systems_in_schedule",
            json!({"schedule": "Update", "limit": 2}),
        );
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed["total"], 4);
        assert_eq!(parsed["returned"], 2);
        assert_eq!(parsed["truncated"], true);
        assert_eq!(parsed["systems"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn test_systems_in_schedule_rejects_an_unknown_schedule() {
        let g = ecs_graph();
        let result = tool_result(&g, "systems_in_schedule", json!({"schedule": "Nope"}));
        assert!(result["isError"].as_bool().unwrap_or(false));
        let text = result["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("Schedule not found: Nope"), "{text}");
        assert!(text.contains("known schedules: FixedUpdate, Update"), "{text}");
    }

    #[test]
    fn test_systems_gated_by_matches_the_label_case_insensitively() {
        let g = ecs_graph();
        let text = tool_text(&g, "systems_gated_by", json!({"condition": "hasbatches"}));
        let parsed: Value = serde_json::from_str(&text).unwrap();

        assert_eq!(parsed["total"], 4);
        assert_eq!(parsed["conditions_matched"], 1);
        assert_eq!(parsed["conditions"][0]["label"], "HasBatches");
        assert_eq!(parsed["conditions"][0]["targets"], 4);

        let gated = parsed["gated"].as_array().unwrap();
        let kinds: Vec<&str> = gated.iter().map(|row| row["kind"].as_str().unwrap()).collect();
        assert_eq!(kinds.iter().filter(|kind| **kind == "system").count(), 3);
        assert_eq!(kinds.iter().filter(|kind| **kind == "set").count(), 1);
        assert!(gated.iter().any(|row| row["id"] == PARTY_SET));
    }

    #[test]
    fn test_systems_gated_by_names_the_known_conditions_on_a_miss() {
        let g = ecs_graph();
        let text = tool_text(&g, "systems_gated_by", json!({"condition": "HasBatch"}));
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed["total"], 4, "substring match keeps the partial name");

        let miss = tool_text(&g, "systems_gated_by", json!({"condition": "Nope"}));
        let parsed: Value = serde_json::from_str(&miss).unwrap();
        assert_eq!(parsed["total"], 0);
        assert!(
            parsed["note"]
                .as_str()
                .unwrap()
                .contains("HasBatches, in_state(Playing)"),
            "{miss}"
        );
    }

    #[test]
    fn test_set_members_matches_a_suffix_of_the_set() {
        let g = ecs_graph();
        let text = tool_text(&g, "set_members", json!({"set": "SurLaPlanete"}));
        let parsed: Value = serde_json::from_str(&text).unwrap();

        assert_eq!(parsed["set"]["id"], PARTY_SET);
        assert_eq!(parsed["set"]["label"], "SystemesDePartie::SurLaPlanete");
        assert_eq!(parsed["total"], 2);
        assert_eq!(parsed["condition"]["label"], "HasBatches");
        assert_eq!(parsed["schedules"][0]["label"], "Update");
        assert_eq!(parsed["schedule_source"], "set");

        let members: Vec<&str> = parsed["systems"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["id"].as_str().unwrap())
            .collect();
        assert!(members.contains(&TERRAIN_CHUNKS));
        assert!(members.contains(&TERRAIN_LODS));
        assert!(!members.contains(&PLAYER_MOVE));
    }

    #[test]
    fn test_set_members_rejects_an_unknown_set() {
        let g = ecs_graph();
        let result = tool_result(&g, "set_members", json!({"set": "Ghost"}));
        assert!(result["isError"].as_bool().unwrap_or(false));
        let text = result["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("Set not found: Ghost"), "{text}");
    }

    #[test]
    fn test_conditions_in_schedule_ranks_by_gated_systems() {
        let g = ecs_graph();
        let text = tool_text(&g, "conditions_in_schedule", json!({"schedule": "Update"}));
        let parsed: Value = serde_json::from_str(&text).unwrap();

        assert_eq!(parsed["total_conditions"], 2);
        let conditions = parsed["conditions"].as_array().unwrap();
        assert_eq!(conditions[0]["label"], "HasBatches");
        assert_eq!(conditions[0]["gated_systems"], 2);
        assert_eq!(conditions[0]["gated_sets"], 1);
        assert_eq!(conditions[1]["label"], "in_state(Playing)");
        assert_eq!(conditions[1]["gated_systems"], 1);
    }

    #[test]
    fn test_conditions_in_schedule_ignores_other_schedules() {
        let g = ecs_graph();
        let text = tool_text(
            &g,
            "conditions_in_schedule",
            json!({"schedule": "FixedUpdate"}),
        );
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed["total_conditions"], 1);
        assert_eq!(parsed["conditions"][0]["label"], "HasBatches");
        assert_eq!(parsed["conditions"][0]["gated_systems"], 1);
    }

    #[test]
    fn test_schedule_summary_stays_compact() {
        let g = ecs_graph();
        let text = tool_text(&g, "schedule_summary", json!({"schedule": "Update"}));
        let parsed: Value = serde_json::from_str(&text).unwrap();

        assert_eq!(parsed["schedule"]["label"], "Update");
        assert_eq!(parsed["systems"], 4);
        assert_eq!(parsed["sets"], 2);
        assert_eq!(parsed["conditions"], 2);
        assert_eq!(parsed["top_conditions"][0]["condition"], "HasBatches");
        assert_eq!(parsed["top_sets"][0]["set"], "SystemesDePartie::SurLaPlanete");
        assert_eq!(parsed["top_sets"][0]["systems"], 2);
        assert!(text.len() < 1_500, "summary is {} chars: {text}", text.len());
    }

    #[test]
    fn test_ecs_tools_refuse_a_graph_without_ecs_edges() {
        let g = test_graph();
        for (tool, arguments) in [
            ("systems_in_schedule", json!({"schedule": "Update"})),
            ("systems_gated_by", json!({"condition": "HasBatches"})),
            ("set_members", json!({"set": "Physics"})),
            ("conditions_in_schedule", json!({"schedule": "Update"})),
            ("schedule_summary", json!({"schedule": "Update"})),
        ] {
            let result = tool_result(&g, tool, arguments);
            assert!(
                result["isError"].as_bool().unwrap_or(false),
                "{tool} must refuse a graph without ECS edges"
            );
            let text = result["content"][0]["text"].as_str().unwrap();
            assert_eq!(text, ecs::NO_ECS_EDGES, "{tool}");
            assert_eq!(text, "graph has no ECS edges: rebuild with tools/graphe/rafraichir.sh");
        }
    }

    struct TempRepo {
        root: PathBuf,
    }

    impl TempRepo {
        fn new(name: &str) -> Self {
            let root = std::env::temp_dir().join(format!(
                "graphify_ecs_{name}_{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(root.join("crates")).unwrap();
            std::fs::create_dir_all(root.join("graphify-out/rs")).unwrap();
            Self { root }
        }

        fn graph_path(&self) -> PathBuf {
            self.root.join("graphify-out/rs/graph.json")
        }

        fn write_graph(&self, g: &KnowledgeGraph) {
            std::fs::write(self.graph_path(), g.to_node_link_json().to_string()).unwrap();
        }
    }

    impl Drop for TempRepo {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    fn set_mtime(path: &Path, time: SystemTime) {
        let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
        file.set_modified(time).unwrap();
    }

    fn session_for(graph: KnowledgeGraph, path: &Path) -> GraphSession {
        let index = SearchIndex::build(&graph);
        let mtime = std::fs::metadata(path)
            .and_then(|meta| meta.modified())
            .ok();
        GraphSession::new(graph, index, GraphSource::from_file(path, SystemTime::now(), mtime))
    }

    fn call_tool(session: &mut GraphSession, name: &str, arguments: Value) -> Value {
        let request = json!({
            "jsonrpc": "2.0", "method": "tools/call", "id": 91,
            "params": {"name": name, "arguments": arguments}
        });
        dispatch_session(session, &request).unwrap()["result"].clone()
    }

    #[test]
    fn test_every_answer_carries_the_graph_freshness() {
        let repo = TempRepo::new("fresh");
        let source = repo.root.join("crates/Game.rs");
        std::fs::write(&source, "fn a() {}").unwrap();
        set_mtime(&source, SystemTime::now() - Duration::from_secs(600));
        repo.write_graph(&test_graph());
        super::freshness::invalidate();

        let mut session = session_for(test_graph(), &repo.graph_path());
        let result = call_tool(&mut session, "graph_stats", json!({}));

        let graph = &result["graph"];
        assert_eq!(graph["stale"], false);
        assert!(graph["age_seconds"].as_u64().unwrap() < 60);
        assert!(graph["built_at"].as_str().unwrap().ends_with('Z'));
        assert!(
            graph["stale_hint"].as_str().unwrap().contains("graph fresh"),
            "{graph}"
        );
        assert_eq!(
            result["content"].as_array().unwrap().len(),
            1,
            "a fresh graph adds no warning block"
        );
    }

    #[test]
    fn test_a_stale_graph_warns_before_the_answer() {
        let repo = TempRepo::new("stale");
        repo.write_graph(&test_graph());
        let graph_path = repo.graph_path();
        set_mtime(&graph_path, SystemTime::now() - Duration::from_secs(2_520));
        let source = repo.root.join("crates/Game.rs");
        std::fs::write(&source, "fn a() {}").unwrap();
        super::freshness::invalidate();

        let mut session = session_for(test_graph(), &graph_path);
        let result = call_tool(&mut session, "graph_stats", json!({}));

        assert_eq!(result["graph"]["stale"], true);
        assert!(result["graph"]["age_seconds"].as_u64().unwrap() >= 2_500);
        let blocks = result["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 2, "the warning is its own content block");
        let warning = blocks[0]["text"].as_str().unwrap();
        assert!(
            warning.starts_with("graph stale: rebuilt 42 min ago, sources changed since"),
            "{warning}"
        );
        assert!(warning.contains("tools/graphe/rafraichir.sh"), "{warning}");
        let answer: Value = serde_json::from_str(blocks[1]["text"].as_str().unwrap()).unwrap();
        assert!(answer["node_count"].is_number(), "the answer stays valid JSON");
    }

    #[test]
    fn test_refresh_graph_refuses_while_a_lock_exists() {
        let repo = TempRepo::new("lock");
        repo.write_graph(&test_graph());
        let lock = repo.root.join("graphify-out/.rebuild.lock");
        std::fs::write(&lock, b"other").unwrap();

        let mut session = session_for(test_graph(), &repo.graph_path());
        let result = call_tool(&mut session, "refresh_graph", json!({"full": true}));

        assert!(result["isError"].as_bool().unwrap_or(false));
        let text = result["content"][0]["text"].as_str().unwrap();
        assert!(text.starts_with("rebuild already running"), "{text}");
        assert!(lock.exists(), "a foreign lock is never removed");
    }

    #[test]
    fn test_refresh_graph_needs_a_graph_on_disk() {
        let mut session = GraphSession::new(
            test_graph(),
            SearchIndex::build(&test_graph()),
            GraphSource::in_memory(SystemTime::now(), None),
        );
        let result = call_tool(&mut session, "refresh_graph", json!({}));
        assert!(result["isError"].as_bool().unwrap_or(false));
        assert!(
            result["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("needs a graph loaded from disk")
        );
    }
}
