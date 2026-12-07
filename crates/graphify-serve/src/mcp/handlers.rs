//! MCP tool handler implementations.

use std::collections::HashMap;

use graphify_core::graph::KnowledgeGraph;
use serde_json::{Value, json};

use crate::search::SearchIndex;
use crate::{bfs, graph_stats, pick_seeds, subgraph_to_text};

/// Measured size of one symbol entry in the explore answer, JSON included.
const SYMBOL_CHARS: usize = 240;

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

pub(crate) fn handle_get_node(graph: &KnowledgeGraph, args: &Value) -> Value {
    let node_id = args["node_id"].as_str().unwrap_or("");
    let limit = args["limit"].as_u64().unwrap_or(40) as usize;
    if node_id.is_empty() {
        return tool_result_error("Missing required parameter: node_id");
    }

    match graph.get_node(node_id) {
        Some(node) => {
            let neighbors = graph.neighbor_ids(node_id);
            let total = neighbors.len();
            let shown: Vec<String> = neighbors.into_iter().take(limit).collect();
            let degree = graph.degree(node_id);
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

    if graph.get_node(node_id).is_none() {
        return tool_result_error(&format!("Node not found: {node_id}"));
    }

    let (nodes, edges) = bfs(graph, &[node_id.to_string()], depth);

    let mut neighbor_info: Vec<Value> = Vec::new();
    for nid in &nodes {
        if nid == node_id {
            continue; // skip the start node
        }
        if let Some(node) = graph.get_node(nid) {
            let edge_count = edges
                .iter()
                .filter(|(s, t)| (s == node_id && t == nid) || (s == nid && t == node_id))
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

pub(crate) fn handle_graph_stats(graph: &KnowledgeGraph) -> Value {
    let stats = graph_stats(graph);
    tool_result_json(&stats)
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

pub(crate) fn handle_find_all_paths(graph: &KnowledgeGraph, args: &Value) -> Value {
    let source = args["source"].as_str().unwrap_or("");
    let target = args["target"].as_str().unwrap_or("");
    let max_length = args["max_length"].as_u64().unwrap_or(4) as usize;

    if source.is_empty() || target.is_empty() {
        return tool_result_error("Missing required parameters: source and target");
    }
    if graph.get_node(source).is_none() {
        return tool_result_error(&format!("Source node not found: {source}"));
    }
    if graph.get_node(target).is_none() {
        return tool_result_error(&format!("Target node not found: {target}"));
    }

    let paths = crate::all_simple_paths(graph, source, target, max_length);

    let paths_json: Vec<Value> = paths
        .iter()
        .map(|path| {
            let nodes: Vec<Value> = path
                .iter()
                .map(|id| {
                    let label = graph.get_node(id).map(|n| n.label.as_str()).unwrap_or(id);
                    json!({"id": id, "label": label})
                })
                .collect();
            json!({
                "length": path.len() - 1,
                "nodes": nodes
            })
        })
        .collect();

    let result = json!({
        "source": source,
        "target": target,
        "max_length": max_length,
        "path_count": paths_json.len(),
        "paths": paths_json,
    });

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
    let scan = graphify_analyze::similarity::find_similar(graph, top_n);

    if scan.pairs.is_empty() {
        return tool_result_text(&format!(
            "No structurally similar pair above {:.2}: {} nodes, {} comparable symbols, {} scanned.",
            graphify_analyze::similarity::MIN_SIMILARITY,
            scan.nodes_total,
            scan.nodes_filtered,
            scan.candidates_scanned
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
