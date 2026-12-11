//! MCP tool handler implementations.

use std::collections::{BTreeMap, HashMap};
use std::time::{SystemTime, UNIX_EPOCH};

use graphify_core::graph::KnowledgeGraph;
use serde_json::{Value, json};

use super::GraphSource;
use crate::search::SearchIndex;
use crate::{bfs, graph_stats, pick_seeds, subgraph_to_text};

/// Measured size of one symbol entry in the explore answer, JSON included.
const SYMBOL_CHARS: usize = 240;

/// Full ids proposed when a lookup misses, highest degree first.
const SUGGESTION_LIMIT: usize = 5;

/// Default number of paths returned by `find_all_paths`.
const DEFAULT_MAX_PATHS: usize = 20;

/// Default serialized size allowed for the `find_all_paths` answer.
const DEFAULT_PATH_BUDGET_BYTES: usize = 8_000;

/// Serialized size of the explore answer, used to respect the token budget.
fn explore_size(task: &str, seeds: &[Value], files: &[Value], relations: &[Value]) -> usize {
    serde_json::to_string_pretty(&json!({
        "task": task,
        "seed_nodes": seeds,
        "files": files,
        "relationships_map": relations,
    }))
    .map(|text| text.len())
    .unwrap_or(usize::MAX)
}

pub(crate) fn tool_result_text(text: &str) -> Value {
    json!({
        "content": [{
            "type": "text",
            "text": text
        }]
    })
}

pub(crate) fn tool_result_json<T: serde::Serialize>(value: &T) -> Value {
    let text = serde_json::to_string_pretty(value)
        .unwrap_or_else(|e| format!("{{\"error\": \"serialization failed: {}\"}}", e));
    tool_result_text(&text)
}

pub(crate) fn tool_result_error(text: &str) -> Value {
    json!({
        "content": [{
            "type": "text",
            "text": text
        }],
        "isError": true
    })
}

pub(crate) fn handle_query_graph(
    graph: &KnowledgeGraph,
    index: &SearchIndex,
    args: &Value,
) -> Value {
    let question = args["question"].as_str().unwrap_or("");
    let budget = args["budget"].as_u64().unwrap_or(2000) as usize;

    if question.is_empty() {
        return tool_result_error("Missing required parameter: question");
    }

    let terms: Vec<String> = question
        .split_whitespace()
        .filter(|w| w.len() > 2)
        .map(|w| w.to_lowercase())
        .collect();

    if terms.is_empty() {
        return tool_result_text("No meaningful search terms found in the question.");
    }

    let scored = index.search(&terms);
    if scored.is_empty() {
        return tool_result_text("No matching nodes found for the given question.");
    }

    let start = pick_seeds(graph, &scored, 5);
    let (nodes, edges) = bfs(graph, &start, 2);

    let rank: HashMap<&str, f64> = scored
        .iter()
        .map(|(score, id)| (id.as_str(), *score))
        .collect();
    let shown: std::collections::HashSet<&str> = nodes
        .iter()
        .map(String::as_str)
        .filter(|id| !id.contains("_import_"))
        .collect();
    let mut ordered: Vec<String> = shown.iter().map(|id| (*id).to_string()).collect();
    ordered.sort_by(|a, b| {
        let ra = rank.get(a.as_str()).copied().unwrap_or(0.0);
        let rb = rank.get(b.as_str()).copied().unwrap_or(0.0);
        rb.partial_cmp(&ra).unwrap_or(std::cmp::Ordering::Equal)
    });
    let kept: Vec<(String, String)> = edges
        .iter()
        .filter(|(src, tgt)| shown.contains(src.as_str()) && shown.contains(tgt.as_str()))
        .cloned()
        .collect();
    let text = subgraph_to_text(graph, &ordered, &kept, budget);

    tool_result_text(&text)
}

/// Resolve a node id from a full id, a bare symbol name or a file stem.
///
/// Ids are `crates_<crate>_src_<module>_rs_<symbol>`, so a bare symbol name
/// never matches exactly. A name that designates exactly one node resolves to
/// it; an ambiguous name returns the candidate ids, ranked by degree; an
/// unknown name says so and lists the nearest names, because the graph is a
/// snapshot of the current sources and removed symbols leave no node at all.
pub(crate) fn resolve_node_id(graph: &KnowledgeGraph, node_id: &str) -> Result<String, Value> {
    if graph.get_node(node_id).is_some() {
        return Ok(node_id.to_string());
    }

    let lWanted = node_id.trim().trim_end_matches("()").trim();
    let lName = lWanted.to_lowercase();
    if lName.is_empty() {
        return Err(tool_result_error("Missing required parameter: node_id"));
    }

    if let Some(lExact) = graph
        .node_ids()
        .into_iter()
        .find(|id| id.eq_ignore_ascii_case(lWanted))
    {
        return Ok(lExact);
    }

    let lSymbolSuffix = format!("_{lName}");
    let lFileSuffix = format!("_{lName}_rs");
    let mut candidates: Vec<(usize, String)> = graph
        .node_ids()
        .into_iter()
        .filter(|id| {
            let lLower = id.to_lowercase();
            lLower.ends_with(&lSymbolSuffix) || lLower.ends_with(&lFileSuffix)
        })
        .map(|id| (graph.degree(&id), id))
        .collect();

    if candidates.len() == 1 {
        return Ok(candidates.remove(0).1);
    }

    if !candidates.is_empty() {
        candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        candidates.truncate(SUGGESTION_LIMIT);
        let suggestions = candidates
            .iter()
            .map(|(degree, id)| format!("{id} (degree {degree})"))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(tool_result_error(&format!(
            "Node not found: {node_id}. {n} nodes end with '{lName}'; call again with one full id: {suggestions}",
            n = candidates.len()
        )));
    }

    let lNearest = NearestNames(graph, &lName, SUGGESTION_LIMIT);
    let lHint = if lNearest.is_empty() {
        String::new()
    } else {
        format!(" Nearest names in the current sources: {}.", lNearest.join(", "))
    };
    Err(tool_result_error(&format!(
        "No node matches '{node_id}' ({lName}). The graph is a snapshot of the current sources, so a removed or renamed symbol has no node: do not retry this call.{lHint}"
    )))
}

fn Levenshtein(pA: &str, pB: &str) -> usize {
    let lA: Vec<char> = pA.chars().collect();
    let lB: Vec<char> = pB.chars().collect();
    let mut lRow: Vec<usize> = (0..=lB.len()).collect();
    for (i, c) in lA.iter().enumerate() {
        let mut lDiag = lRow[0];
        lRow[0] = i + 1;
        for (j, d) in lB.iter().enumerate() {
            let lAbove = lRow[j + 1];
            let lCost = if c == d { 0 } else { 1 };
            lRow[j + 1] = (lRow[j + 1] + 1).min(lRow[j] + 1).min(lDiag + lCost);
            lDiag = lAbove;
        }
    }
    lRow[lB.len()]
}

fn NearestNames(pGraph: &KnowledgeGraph, pName: &str, pLimit: usize) -> Vec<String> {
    let lLength = pName.chars().count();
    let mut lScored: Vec<(usize, String)> = pGraph
        .node_ids()
        .into_iter()
        .filter_map(|id| {
            let lSymbol = id.rsplit("_rs_").next().unwrap_or(&id);
            let lLower = lSymbol.to_lowercase();
            let lGap = lLower.chars().count().abs_diff(lLength);
            if lGap > 4 {
                return None;
            }
            let lScore = Levenshtein(pName, &lLower);
            (lScore <= lLength / 2 + 1).then_some((lScore, id))
        })
        .collect();
    lScored.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    lScored.dedup_by(|a, b| a.1 == b.1);
    lScored.truncate(pLimit);
    lScored
        .into_iter()
        .map(|(_, id)| id.rsplit("_rs_").next().unwrap_or(&id).to_string())
        .collect()
}

pub(crate) fn handle_get_node(graph: &KnowledgeGraph, args: &Value) -> Value {
    let node_id = args["node_id"].as_str().unwrap_or("");
    let limit = args["limit"].as_u64().unwrap_or(40) as usize;
    if node_id.is_empty() {
        return tool_result_error("Missing required parameter: node_id");
    }

    let node_id = match resolve_node_id(graph, node_id) {
        Ok(id) => id,
        Err(error) => return error,
    };

    match graph.get_node(&node_id) {
        Some(node) => {
            let neighbors = graph.neighbor_ids(&node_id);
            let total = neighbors.len();
            let shown: Vec<String> = neighbors.into_iter().take(limit).collect();
            let degree = graph.degree(&node_id);
            let result = json!({
                "id": node.id,
                "label": node.label,
                "node_type": node.node_type,
                "source_file": node.source_file,
                "source_location": node.source_location,
                "community": node.community,
                "degree": degree,
                "neighbor_total": total,
                "neighbors_truncated": total > shown.len(),
                "neighbors": shown,
            });
            tool_result_json(&result)
        }
        None => tool_result_error(&format!("Node not found: {node_id}")),
    }
}

pub(crate) fn handle_get_neighbors(graph: &KnowledgeGraph, args: &Value) -> Value {
    let node_id = args["node_id"].as_str().unwrap_or("");
    let depth = args["depth"].as_u64().unwrap_or(1) as usize;
    let limit = args["limit"].as_u64().unwrap_or(50) as usize;
    let offset = args["offset"].as_u64().unwrap_or(0) as usize;

    if node_id.is_empty() {
        return tool_result_error("Missing required parameter: node_id");
    }

    let node_id = match resolve_node_id(graph, node_id) {
        Ok(id) => id,
        Err(error) => return error,
    };

    let (nodes, edges) = bfs(graph, &[node_id.clone()], depth);

    let mut neighbor_info: Vec<Value> = Vec::new();
    for nid in &nodes {
        if nid == &node_id {
            continue; // skip the start node
        }
        if let Some(node) = graph.get_node(nid) {
            let edge_count = edges
                .iter()
                .filter(|(s, t)| (s == &node_id && t == nid) || (s == nid && t == &node_id))
                .count();

            neighbor_info.push(json!({
                "id": node.id,
                "label": node.label,
                "node_type": node.node_type,
                "source_file": node.source_file,
                "community": node.community,
                "edge_count": edge_count,
            }));
        }
    }

    let total = neighbor_info.len();
    let paginated: Vec<_> = neighbor_info.into_iter().skip(offset).take(limit).collect();

    let result = json!({
        "node_id": node_id,
        "depth": depth,
        "total_neighbors": total,
        "offset": offset,
        "limit": limit,
        "returned": paginated.len(),
        "neighbors": paginated,
    });

    tool_result_json(&result)
}

pub(crate) fn handle_get_community(graph: &KnowledgeGraph, args: &Value) -> Value {
    let community_id = match args["community_id"].as_u64() {
        Some(id) => id as usize,
        None => return tool_result_error("Missing required parameter: community_id"),
    };
    let limit = args["limit"].as_u64().unwrap_or(50) as usize;
    let offset = args["offset"].as_u64().unwrap_or(0) as usize;

    let mut members: Vec<Value> = Vec::new();
    for node_id in graph.node_ids() {
        if let Some(node) = graph.get_node(&node_id)
            && node.community == Some(community_id)
        {
            members.push(json!({
                "id": node.id,
                "label": node.label,
                "node_type": node.node_type,
                "source_file": node.source_file,
                "degree": graph.degree(&node_id),
            }));
        }
    }

    if members.is_empty() {
        return tool_result_error(&format!("Community not found or empty: {community_id}"));
    }

    members.sort_by(|a, b| {
        let da = a["degree"].as_u64().unwrap_or(0);
        let db = b["degree"].as_u64().unwrap_or(0);
        db.cmp(&da)
    });

    let total = members.len();
    let paginated: Vec<_> = members.into_iter().skip(offset).take(limit).collect();

    let result = json!({
        "community_id": community_id,
        "total_members": total,
        "offset": offset,
        "limit": limit,
        "returned": paginated.len(),
        "members": paginated,
    });

    tool_result_json(&result)
}

pub(crate) fn handle_god_nodes(graph: &KnowledgeGraph, args: &Value) -> Value {
    let top_n = args["top_n"].as_u64().unwrap_or(10) as usize;

    let gods = graphify_analyze::god_nodes(graph, top_n);

    let result: Vec<Value> = gods
        .iter()
        .enumerate()
        .map(|(i, g)| {
            json!({
                "rank": i + 1,
                "id": g.id,
                "label": g.label,
                "degree": g.degree,
                "community": g.community,
            })
        })
        .collect();

    let output = json!({
        "top_n": top_n,
        "god_nodes": result,
    });

    tool_result_json(&output)
}

pub(crate) fn handle_graph_stats(graph: &KnowledgeGraph, source: &GraphSource) -> Value {
    let mut stats: BTreeMap<String, Value> = graph_stats(graph).into_iter().collect();

    stats.insert(
        "graph_path".to_string(),
        source
            .path()
            .map_or(Value::Null, |path| Value::from(path.display().to_string())),
    );
    stats.insert(
        "loaded_at".to_string(),
        Value::from(format_utc(source.loaded_at())),
    );
    let current_mtime = source.current_mtime();
    stats.insert(
        "file_modified_at".to_string(),
        current_mtime.map_or(Value::Null, |modified| Value::from(format_utc(modified))),
    );

    let stale = source.is_stale(current_mtime);
    stats.insert("stale".to_string(), Value::Bool(stale));
    stats.insert("reload_hint".to_string(), Value::from(reload_hint(stale)));

    tool_result_json(&stats)
}

/// One line telling the caller whether the served graph follows the file.
fn reload_hint(stale: bool) -> &'static str {
    if stale {
        "the graph file changed on disk after load; the server reloads it automatically before the next request — this answer used the previous graph because that reload failed (the file may have been mid-write)"
    } else {
        "the server reloads the graph automatically when the file changes on disk"
    }
}

/// UTC timestamp of `time` as `YYYY-MM-DDThh:mm:ssZ`.
pub(crate) fn format_utc(time: SystemTime) -> String {
    let seconds = time
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs());
    let days = (seconds / 86_400) as i64;
    let rest = seconds % 86_400;
    let (year, month, day) = civil_from_days(days);
    let hour = rest / 3_600;
    let minute = rest % 3_600 / 60;
    let second = rest % 60;
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Civil date of a count of days since 1970-01-01 (Howard Hinnant's algorithm).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let shifted = days + 719_468;
    let era = if shifted >= 0 {
        shifted
    } else {
        shifted - 146_096
    } / 146_097;
    let day_of_era = shifted - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_index = (5 * day_of_year + 2) / 153;
    let day = (day_of_year - (153 * month_index + 2) / 5 + 1) as u32;
    let month_number = if month_index < 10 {
        month_index + 3
    } else {
        month_index - 9
    };
    let month = month_number as u32;
    let year = if month <= 2 { year + 1 } else { year };
    (year, month, day)
}

pub(crate) fn handle_tree(graph: &KnowledgeGraph, args: &Value) -> Value {
    let options = crate::tree::TreeOptions {
        root: args["root"].as_str().unwrap_or("").to_string(),
        max_depth: args["depth"].as_u64().unwrap_or(8) as usize,
        include_files: args["files"].as_bool().unwrap_or(true),
        budget: args["budget"].as_u64().unwrap_or(4000) as usize,
    };
    tool_result_text(&crate::tree::tree_text(graph, &options))
}

pub(crate) fn handle_shortest_path(graph: &KnowledgeGraph, args: &Value) -> Value {
    let source = args["source"].as_str().unwrap_or("");
    let target = args["target"].as_str().unwrap_or("");

    if source.is_empty() || target.is_empty() {
        return tool_result_error("Missing required parameters: source and target");
    }

    if graph.get_node(source).is_none() {
        return tool_result_error(&format!("Source node not found: {source}"));
    }
    if graph.get_node(target).is_none() {
        return tool_result_error(&format!("Target node not found: {target}"));
    }

    let Some(path) = graph.shortest_path(source, target) else {
        return tool_result_text(&format!(
            "No path found between '{source}' and '{target}'. They may be in disconnected components."
        ));
    };

    let path_nodes: Vec<Value> = path
        .iter()
        .map(|id| {
            let label = graph.get_node(id).map(|n| n.label.as_str()).unwrap_or(id);
            json!({"id": id, "label": label})
        })
        .collect();

    let result = json!({
        "source": source,
        "target": target,
        "path_length": path.len() - 1,
        "path": path_nodes,
    });

    tool_result_json(&result)
}

/// One path as returned by `find_all_paths`: its edge count and its nodes.
fn path_entry(graph: &KnowledgeGraph, path: &[String]) -> Value {
    let nodes: Vec<Value> = path
        .iter()
        .map(|id| {
            let label = graph.get_node(id).map(|n| n.label.as_str()).unwrap_or(id);
            json!({"id": id, "label": label})
        })
        .collect();
    json!({
        "edges": path.len().saturating_sub(1),
        "nodes": nodes,
    })
}

/// Keep paths until `max_paths` or `budget_bytes` of serialized JSON is
/// reached, always keeping the first one so an existing path is never hidden.
fn fit_paths(
    graph: &KnowledgeGraph,
    paths: &[Vec<String>],
    max_paths: usize,
    budget_bytes: usize,
) -> Vec<Value> {
    let mut kept: Vec<Value> = Vec::new();
    let mut used_bytes = 0usize;
    for path in paths {
        if kept.len() >= max_paths {
            break;
        }
        let entry = path_entry(graph, path);
        let entry_bytes =
            serde_json::to_string_pretty(&entry).map_or(usize::MAX, |text| text.len() + 1);
        if !kept.is_empty() && used_bytes.saturating_add(entry_bytes) > budget_bytes {
            break;
        }
        used_bytes = used_bytes.saturating_add(entry_bytes);
        kept.push(entry);
    }
    kept
}

pub(crate) fn handle_find_all_paths(graph: &KnowledgeGraph, args: &Value) -> Value {
    let source = args["source"].as_str().unwrap_or("");
    let target = args["target"].as_str().unwrap_or("");
    let max_length = args["max_length"].as_u64().unwrap_or(4) as usize;
    let max_paths = (args["max_paths"]
        .as_u64()
        .unwrap_or(DEFAULT_MAX_PATHS as u64) as usize)
        .max(1);
    let budget_bytes = args["budget_bytes"]
        .as_u64()
        .unwrap_or(DEFAULT_PATH_BUDGET_BYTES as u64) as usize;

    if source.is_empty() || target.is_empty() {
        return tool_result_error("Missing required parameters: source and target");
    }
    if graph.get_node(source).is_none() {
        return tool_result_error(&format!("Source node not found: {source}"));
    }
    if graph.get_node(target).is_none() {
        return tool_result_error(&format!("Target node not found: {target}"));
    }

    // `all_simple_paths` records a path before checking its length, so the last
    // hop can overshoot `max_length` by one edge; keep the tool answer in bounds.
    let paths: Vec<Vec<String>> = crate::all_simple_paths(graph, source, target, max_length)
        .into_iter()
        .filter(|path| path.len().saturating_sub(1) <= max_length)
        .collect();
    let paths_total = paths.len();
    let paths_json = fit_paths(graph, &paths, max_paths, budget_bytes);
    let paths_shown = paths_json.len();
    let truncated = paths_shown < paths_total;

    let mut result = json!({
        "source": source,
        "target": target,
        "max_length": max_length,
        "max_paths": max_paths,
        "budget_bytes": budget_bytes,
        "paths_total": paths_total,
        "paths_shown": paths_shown,
        "truncated": truncated,
        "paths": paths_json,
    });
    if truncated {
        result["note"] = json!(format!(
            "note: {paths_shown} of {paths_total} paths returned; raise max_paths or budget_bytes to see more (the search stops at 50 paths)."
        ));
    }

    tool_result_json(&result)
}

pub(crate) fn handle_weighted_path(graph: &KnowledgeGraph, args: &Value) -> Value {
    let source = args["source"].as_str().unwrap_or("");
    let target = args["target"].as_str().unwrap_or("");
    let min_confidence = args["min_confidence"].as_f64().unwrap_or(0.0);

    if source.is_empty() || target.is_empty() {
        return tool_result_error("Missing required parameters: source and target");
    }
    if graph.get_node(source).is_none() {
        return tool_result_error(&format!("Source node not found: {source}"));
    }
    if graph.get_node(target).is_none() {
        return tool_result_error(&format!("Target node not found: {target}"));
    }

    match crate::dijkstra_path(graph, source, target, min_confidence) {
        Some((path, total_cost, edge_details)) => {
            let path_nodes: Vec<Value> = path
                .iter()
                .map(|id| {
                    let label = graph.get_node(id).map(|n| n.label.as_str()).unwrap_or(id);
                    json!({"id": id, "label": label})
                })
                .collect();

            let edges: Vec<Value> = edge_details
                .iter()
                .map(|(from, to, cost, relation)| {
                    json!({
                        "from": from,
                        "to": to,
                        "cost": cost,
                        "relation": relation
                    })
                })
                .collect();

            let result = json!({
                "source": source,
                "target": target,
                "min_confidence": min_confidence,
                "total_cost": total_cost,
                "path_length": path.len() - 1,
                "path": path_nodes,
                "edges": edges,
            });
            tool_result_json(&result)
        }
        None => tool_result_text(&format!(
            "No path found between {source} and {target} with min_confidence {min_confidence}"
        )),
    }
}

pub(crate) fn handle_community_bridges(graph: &KnowledgeGraph, args: &Value) -> Value {
    let mut communities: HashMap<usize, Vec<String>> = HashMap::new();
    for node_id in graph.node_ids() {
        if let Some(node) = graph.get_node(&node_id)
            && let Some(cid) = node.community
        {
            communities.entry(cid).or_default().push(node_id);
        }
    }

    let top_n = args["top_n"].as_u64().unwrap_or(10) as usize;
    let bridges = graphify_analyze::community_bridges(graph, &communities, top_n);

    let result: Vec<Value> = bridges
        .iter()
        .map(|b| {
            json!({
                "id": b.id,
                "label": b.label,
                "total_edges": b.total_edges,
                "cross_community_edges": b.cross_community_edges,
                "bridge_ratio": format!("{:.2}", b.bridge_ratio),
                "communities_touched": b.communities_touched,
                "communities_listed": b.communities_touched.len(),
                "communities_touched_count": b.communities_touched_count,
            })
        })
        .collect();

    let output = json!({
        "top_n": top_n,
        "bridge_count": result.len(),
        "bridges": result,
    });

    tool_result_json(&output)
}

pub(crate) fn handle_graph_diff(graph: &KnowledgeGraph, args: &Value) -> Value {
    let other_path = args["other_graph"].as_str().unwrap_or("");
    if other_path.is_empty() {
        return tool_result_error("Missing required parameter: other_graph");
    }

    let path = std::path::Path::new(other_path);
    if let Err(e) = graphify_security::validate_graph_path(other_path) {
        return tool_result_error(&format!("Invalid path: {e}"));
    }

    let other_graph = match crate::load_graph(path) {
        Ok(g) => g,
        Err(e) => return tool_result_error(&format!("Failed to load graph: {e}")),
    };

    let diff = graphify_analyze::graph_diff(graph, &other_graph);
    tool_result_json(&diff)
}

pub(crate) fn handle_pagerank(graph: &KnowledgeGraph, args: &Value) -> Value {
    let top_n = args["top_n"].as_u64().unwrap_or(10) as usize;
    let results = graphify_analyze::pagerank(graph, top_n, 0.85, 20);
    tool_result_json(&results)
}

pub(crate) fn handle_detect_cycles(graph: &KnowledgeGraph, args: &Value) -> Value {
    let max_cycles = args["max_cycles"].as_u64().unwrap_or(10) as usize;
    let include_tests = args["include_tests"].as_bool().unwrap_or(false);
    let include_same_file = args["include_same_file"].as_bool().unwrap_or(false);

    let report =
        graphify_analyze::detect_cycles(graph, max_cycles, include_tests, include_same_file);

    if report.cycles.is_empty()
        && report.skipped_test_cycles == 0
        && report.skipped_same_file_cycles == 0
    {
        return tool_result_text("No dependency cycles detected.");
    }

    tool_result_json(&json!({
        "cycles_found": report.cycles_found,
        "cycles_returned": report.cycles.len(),
        "skipped_test_cycles": report.skipped_test_cycles,
        "skipped_same_file_cycles": report.skipped_same_file_cycles,
        "include_tests": include_tests,
        "include_same_file": include_same_file,
        "cycles": report.cycles,
    }))
}

pub(crate) fn handle_smart_summary(graph: &KnowledgeGraph, args: &Value) -> Value {
    let level_str = args["level"].as_str().unwrap_or("community");
    let budget = args["budget"].as_u64().unwrap_or(2000) as usize;

    let level = match level_str {
        "detailed" => crate::SummaryLevel::Detailed,
        "architecture" => crate::SummaryLevel::Architecture,
        _ => crate::SummaryLevel::Community,
    };

    let mut communities: HashMap<usize, Vec<String>> = HashMap::new();
    for node in graph.nodes() {
        let cid = node.community.unwrap_or(0);
        communities.entry(cid).or_default().push(node.id.clone());
    }

    let summary = crate::smart_summary(graph, &communities, level, budget);
    tool_result_text(&summary)
}

pub(crate) fn handle_find_similar(graph: &KnowledgeGraph, args: &Value) -> Value {
    let top_n = args["top_n"].as_u64().unwrap_or(10) as usize;
    let include_same_file = args["include_same_file"].as_bool().unwrap_or(false);
    let scan =
        graphify_analyze::similarity::find_similar_with(graph, top_n, include_same_file);

    if scan.pairs.is_empty() {
        return tool_result_text(&format!(
            "No structurally similar pair above {:.2}: {} nodes, {} comparable symbols, {} scanned, {} same-file pairs skipped (pass include_same_file: true to see them).",
            graphify_analyze::similarity::MIN_SIMILARITY,
            scan.nodes_total,
            scan.nodes_filtered,
            scan.candidates_scanned,
            scan.pairs_same_file_skipped
        ));
    }

    let pairs: Vec<Value> = scan
        .pairs
        .iter()
        .map(|p| {
            json!({
                "node_a": p.node_a,
                "node_b": p.node_b,
                "label_a": p.label_a,
                "label_b": p.label_b,
                "similarity": p.similarity,
                "shared_neighbours": p.shared_neighbours,
                "same_file": share_source_file(graph, &p.node_a, &p.node_b),
            })
        })
        .collect();

    tool_result_json(&json!({
        "nodes_total": scan.nodes_total,
        "nodes_comparable": scan.nodes_filtered,
        "candidates_scanned": scan.candidates_scanned,
        "pairs_above_threshold": scan.pairs_above_threshold,
        "pairs_same_file_skipped": scan.pairs_same_file_skipped,
        "include_same_file": include_same_file,
        "min_similarity": graphify_analyze::similarity::MIN_SIMILARITY,
        "min_candidate_degree": graphify_analyze::similarity::MIN_CANDIDATE_DEGREE,
        "min_shared_neighbours": graphify_analyze::similarity::MIN_SHARED_NEIGHBOURS,
        "pairs": pairs,
    }))
}

fn share_source_file(graph: &KnowledgeGraph, a: &str, b: &str) -> bool {
    match (graph.get_node(a), graph.get_node(b)) {
        (Some(a), Some(b)) => !a.source_file.is_empty() && a.source_file == b.source_file,
        _ => false,
    }
}

pub(crate) fn handle_explore(graph: &KnowledgeGraph, index: &SearchIndex, args: &Value) -> Value {
    let task = args["task"].as_str().unwrap_or("");
    let depth = args["depth"].as_u64().unwrap_or(2) as usize;
    let budget = args["budget"].as_u64().unwrap_or(4000) as usize;
    let max_files = args["max_files"].as_u64().unwrap_or(15) as usize;

    if task.is_empty() {
        return tool_result_error("Missing required parameter: task");
    }

    let terms: Vec<String> = task
        .split_whitespace()
        .filter(|w| w.len() > 2)
        .map(|w| w.to_lowercase())
        .collect();

    if terms.is_empty() {
        return tool_result_text("No meaningful search terms found in the task description.");
    }

    let scored = index.search(&terms);
    if scored.is_empty() {
        return tool_result_text("No matching nodes found for the given task.");
    }

    let seeds = pick_seeds(graph, &scored, 5);
    let (nodes, edges) = bfs(graph, &seeds, depth);

    let rank: HashMap<&str, f64> = scored
        .iter()
        .map(|(score, id)| (id.as_str(), *score))
        .collect();
    let mut ordered: Vec<&String> = nodes.iter().filter(|id| !id.contains("_import_")).collect();
    ordered.sort_by(|a, b| {
        let ra = rank.get(a.as_str()).copied().unwrap_or(0.0);
        let rb = rank.get(b.as_str()).copied().unwrap_or(0.0);
        rb.partial_cmp(&ra).unwrap_or(std::cmp::Ordering::Equal)
    });
    let total_symbols = ordered.len();

    let mut file_order: Vec<(String, Vec<Value>)> = Vec::new();
    let mut file_index: HashMap<String, usize> = HashMap::new();
    for node_id in ordered {
        if let Some(node) = graph.get_node(node_id) {
            let symbol = json!({
                "id": node.id,
                "label": node.label,
                "type": node.node_type,
                "location": node.source_location,
                "community": node.community,
            });
            match file_index.get(&node.source_file) {
                Some(&index) => file_order[index].1.push(symbol),
                None => {
                    file_index.insert(node.source_file.clone(), file_order.len());
                    file_order.push((node.source_file.clone(), vec![symbol]));
                }
            }
        }
    }

    let files_available = file_order.len();
    let files_shown = files_available.min(max_files);
    let char_budget = budget * 4;
    let symbols_per_file = (char_budget / files_shown.max(1) / SYMBOL_CHARS).clamp(2, 30);

    let seed_labels: Vec<Value> = seeds
        .iter()
        .filter_map(|id| {
            graph
                .get_node(id)
                .map(|n| json!({"id": id, "label": n.label}))
        })
        .collect();

    let mut files_output: Vec<Value> = Vec::new();
    for (file_path, symbols) in file_order.iter().take(files_shown) {
        let kept: Vec<Value> = symbols.iter().take(symbols_per_file).cloned().collect();
        files_output.push(json!({
            "file": file_path,
            "symbols": kept,
        }));
        if files_output.len() > 1
            && explore_size(task, &seed_labels, &files_output, &[]) > char_budget
        {
            files_output.pop();
            break;
        }
    }

    let mut relation_map: Vec<Value> = Vec::new();
    for (src, tgt) in &edges {
        let src_label = graph.get_node(src).map(|n| n.label.as_str()).unwrap_or(src);
        let tgt_label = graph.get_node(tgt).map(|n| n.label.as_str()).unwrap_or(tgt);
        relation_map.push(json!({
            "from": src_label,
            "from_id": src,
            "to": tgt_label,
            "to_id": tgt,
        }));
        if explore_size(task, &seed_labels, &files_output, &relation_map) > char_budget {
            relation_map.pop();
            break;
        }
    }

    tool_result_json(&json!({
        "task": task,
        "seed_nodes": seed_labels,
        "files_available": files_available,
        "files_explored": files_output.len(),
        "symbols_per_file": symbols_per_file,
        "total_symbols": total_symbols,
        "relationships": relation_map.len(),
        "files": files_output,
        "relationships_map": relation_map,
    }))
}
