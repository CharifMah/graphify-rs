//! Structural similarity between symbols.
//!
//! Two symbols are alike when they are wired to the same neighbours: the same
//! helpers called, the same types used, the same hubs reached. Random-walk
//! embeddings were tried first and collapsed on a hub-dominated graph — every
//! pair scored 0.998, which ranks nothing — so the scan compares neighbour sets
//! directly: exact, deterministic, and explainable pair by pair.

use std::cmp::Ordering;
use std::collections::HashSet;

use graphify_core::graph::KnowledgeGraph;
use graphify_core::model::{GraphNode, NodeType, SimilarPair};

/// Nodes with fewer edges carry no structure worth comparing.
pub const MIN_CANDIDATE_DEGREE: usize = 3;
/// Pairwise comparison over more candidates costs more than the answer is worth.
pub const MAX_CANDIDATES: usize = 1200;
/// Jaccard index a pair must reach before it is reported.
pub const MIN_SIMILARITY: f64 = 0.5;
/// Shared neighbours a pair must have: one shared hub proves nothing.
pub const MIN_SHARED_NEIGHBOURS: usize = 2;

/// Similar pairs with the funnel that produced them.
#[derive(Debug, Default)]
pub struct SimilarityScan {
    pub pairs: Vec<SimilarPair>,
    pub nodes_total: usize,
    pub nodes_filtered: usize,
    pub candidates_scanned: usize,
    pub pairs_above_threshold: usize,
    pub pairs_same_file_skipped: usize,
}

/// Scan the graph and return its most similar symbol pairs.
///
/// Pairs whose two symbols live in the same source file are left out by
/// default: two neighbouring functions of one module mostly repeat the imports
/// and helpers of that module, which says nothing about duplication across the
/// codebase. Use [`find_similar_with`] to keep them.
pub fn find_similar(graph: &KnowledgeGraph, top_n: usize) -> SimilarityScan {
    find_similar_with(graph, top_n, false)
}

/// Scan the graph and return its most similar symbol pairs.
///
/// `include_same_file` keeps pairs coming from the same source file; otherwise
/// they are dropped and counted in [`SimilarityScan::pairs_same_file_skipped`].
pub fn find_similar_with(
    graph: &KnowledgeGraph,
    top_n: usize,
    include_same_file: bool,
) -> SimilarityScan {
    let (candidates, nodes_filtered) = similarity_candidates(graph);
    let mut scan = SimilarityScan {
        nodes_total: graph.node_count(),
        nodes_filtered,
        candidates_scanned: candidates.len(),
        ..Default::default()
    };
    if candidates.len() < 2 {
        return scan;
    }

    let neighbour_sets: Vec<HashSet<&str>> = candidates
        .iter()
        .map(|id| symbol_neighbours(graph, id))
        .collect();

    let mut scored: Vec<(f64, usize, usize, usize)> = Vec::new();
    for i in 0..neighbour_sets.len() {
        for j in (i + 1)..neighbour_sets.len() {
            let shared = neighbour_sets[i].intersection(&neighbour_sets[j]).count();
            if shared < MIN_SHARED_NEIGHBOURS {
                continue;
            }
            let union = neighbour_sets[i].len() + neighbour_sets[j].len() - shared;
            if union == 0 {
                continue;
            }
            let jaccard = shared as f64 / union as f64;
            if jaccard >= MIN_SIMILARITY {
                scored.push((jaccard, shared, i, j));
            }
        }
    }

    scan.pairs_above_threshold = scored.len();
    if !include_same_file {
        let before = scored.len();
        scored.retain(|(_, _, i, j)| !share_source_file(graph, &candidates[*i], &candidates[*j]));
        scan.pairs_same_file_skipped = before - scored.len();
    }
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| candidates[a.2].cmp(&candidates[b.2]))
    });
    scored.truncate(top_n);
    scan.pairs = scored
        .into_iter()
        .filter_map(|(similarity, shared, i, j)| {
            Some(SimilarPair {
                node_a: candidates[i].clone(),
                node_b: candidates[j].clone(),
                similarity,
                shared_neighbours: shared,
                label_a: graph.get_node(&candidates[i]).map(|n| n.label.clone())?,
                label_b: graph.get_node(&candidates[j]).map(|n| n.label.clone())?,
            })
        })
        .collect();
    scan
}

/// True when both symbols live in the same non-empty source file.
fn share_source_file(graph: &KnowledgeGraph, a: &str, b: &str) -> bool {
    match (graph.get_node(a), graph.get_node(b)) {
        (Some(a), Some(b)) => !a.source_file.is_empty() && a.source_file == b.source_file,
        _ => false,
    }
}

/// Embedding candidates: comparable symbols, most connected first.
///
/// Returns the candidates (capped at [`MAX_CANDIDATES`]) and how many passed the
/// filters before the cap.
pub fn similarity_candidates(graph: &KnowledgeGraph) -> (Vec<String>, usize) {
    let mut candidates: Vec<(usize, String)> = graph
        .node_ids()
        .into_iter()
        .filter(|id| {
            graph.get_node(id).is_some_and(is_similarity_candidate)
                && graph.degree(id) >= MIN_CANDIDATE_DEGREE
        })
        .map(|id| (graph.degree(&id), id))
        .collect();

    let filtered = candidates.len();
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    candidates.truncate(MAX_CANDIDATES);
    (candidates.into_iter().map(|(_, id)| id).collect(), filtered)
}

fn is_similarity_candidate(node: &GraphNode) -> bool {
    !node.id.contains("_import_")
        && !crate::is_test_node(node)
        && matches!(
            node.node_type,
            NodeType::Function
                | NodeType::Method
                | NodeType::Struct
                | NodeType::Enum
                | NodeType::Trait
                | NodeType::Class
                | NodeType::Interface
        )
}

/// Neighbours that say something about the symbol: bookkeeping nodes (files,
/// modules, imports) link every symbol of a file and are dropped.
fn symbol_neighbours<'a>(graph: &'a KnowledgeGraph, node_id: &str) -> HashSet<&'a str> {
    graph
        .neighbor_ids(node_id)
        .into_iter()
        .filter_map(|neighbour| {
            graph
                .get_node(&neighbour)
                .filter(|node| {
                    !matches!(
                        node.node_type,
                        NodeType::File | NodeType::Module | NodeType::Package | NodeType::Namespace
                    )
                })
                .map(|node| node.id.as_str())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use graphify_core::confidence::Confidence;
    use graphify_core::model::{GraphEdge, GraphNode, NodeType};

    fn add_node(kg: &mut KnowledgeGraph, id: &str, node_type: NodeType, file: &str) {
        kg.add_node(GraphNode {
            id: id.to_string(),
            label: id.to_string(),
            source_file: file.into(),
            source_location: None,
            node_type,
            community: None,
            extra: Default::default(),
            test_only: false,
        })
        .unwrap();
    }

    fn add_edge(kg: &mut KnowledgeGraph, source: &str, target: &str) {
        kg.add_edge(GraphEdge {
            source: source.to_string(),
            target: target.to_string(),
            relation: "calls".into(),
            confidence: Confidence::Extracted,
            confidence_score: 1.0,
            source_file: "test.rs".into(),
            source_location: None,
            weight: 1.0,
            provenance: None,
            extra: Default::default(),
            test_only: false,
        })
        .unwrap();
    }

    fn build_graph() -> KnowledgeGraph {
        let mut kg = KnowledgeGraph::new();
        for id in ["a", "b", "c", "d", "e"] {
            add_node(&mut kg, id, NodeType::Function, &format!("src/{id}.rs"));
        }
        for target in ["c", "d", "e"] {
            add_edge(&mut kg, "a", target);
            add_edge(&mut kg, "b", target);
        }
        for (source, target) in [("c", "d"), ("d", "e"), ("e", "a")] {
            add_edge(&mut kg, source, target);
        }
        kg
    }

    #[test]
    fn similar_symbols_share_their_neighbours() {
        let kg = build_graph();
        let scan = find_similar(&kg, 5);
        let pair = scan
            .pairs
            .iter()
            .find(|p| p.label_a == "a" && p.label_b == "b")
            .expect("a and b call the same three helpers");
        assert!((pair.similarity - 1.0).abs() < 1e-9);
        assert_eq!(pair.shared_neighbours, 3);
    }

    #[test]
    fn one_shared_neighbour_is_not_enough() {
        let mut kg = KnowledgeGraph::new();
        for id in ["x", "y", "hub", "p", "q", "r", "s"] {
            add_node(&mut kg, id, NodeType::Function, "src/a.rs");
        }
        for target in ["hub", "p", "q"] {
            add_edge(&mut kg, "x", target);
        }
        for target in ["hub", "r", "s"] {
            add_edge(&mut kg, "y", target);
        }
        let scan = find_similar(&kg, 5);
        assert_eq!(scan.pairs_above_threshold, 0);
        assert!(scan.pairs.is_empty());
    }

    #[test]
    fn similarity_candidates_skip_imports_tests_and_isolated_nodes() {
        let mut kg = build_graph();
        add_node(&mut kg, "leaf", NodeType::Function, "src/a.rs");
        add_node(&mut kg, "file_import_bevy", NodeType::Module, "src/a.rs");
        add_node(
            &mut kg,
            "helper_de_test",
            NodeType::Function,
            "src/tests.rs",
        );
        add_edge(&mut kg, "a", "file_import_bevy");
        add_edge(&mut kg, "a", "helper_de_test");
        add_edge(&mut kg, "b", "helper_de_test");
        add_edge(&mut kg, "c", "helper_de_test");

        let (candidates, filtered) = similarity_candidates(&kg);
        assert_eq!(filtered, 5);
        assert!(!candidates.contains(&"leaf".to_string()));
        assert!(!candidates.contains(&"file_import_bevy".to_string()));
        assert!(!candidates.contains(&"helper_de_test".to_string()));
    }

    #[test]
    fn find_similar_reports_its_funnel() {
        let kg = build_graph();
        let scan = find_similar(&kg, 5);
        assert_eq!(scan.nodes_total, 5);
        assert_eq!(scan.nodes_filtered, 5);
        assert_eq!(scan.candidates_scanned, 5);
        assert!(scan.pairs_above_threshold >= scan.pairs.len());
    }

    #[test]
    fn same_file_pairs_are_skipped_by_default_and_counted() {
        let mut kg = build_graph();
        add_node(&mut kg, "twin_left", NodeType::Function, "src/twins.rs");
        add_node(&mut kg, "twin_right", NodeType::Function, "src/twins.rs");
        for target in ["c", "d", "e"] {
            add_edge(&mut kg, "twin_left", target);
            add_edge(&mut kg, "twin_right", target);
        }

        let scan = find_similar(&kg, 10);
        assert_eq!(scan.pairs_same_file_skipped, 1);
        assert!(
            !scan
                .pairs
                .iter()
                .any(|p| p.node_a == "twin_left" && p.node_b == "twin_right"),
            "a pair from one source file must be dropped by default, got {:?}",
            scan.pairs
        );

        let kept = find_similar_with(&kg, 10, true);
        assert_eq!(kept.pairs_same_file_skipped, 0);
        assert_eq!(kept.pairs_above_threshold, scan.pairs_above_threshold);
        assert!(
            kept.pairs
                .iter()
                .any(|p| p.node_a == "twin_left" && p.node_b == "twin_right"),
            "include_same_file keeps the pair, got {:?}",
            kept.pairs
        );
    }

    #[test]
    fn empty_graph_has_no_pair() {
        let kg = KnowledgeGraph::new();
        let scan = find_similar(&kg, 5);
        assert!(scan.pairs.is_empty());
        assert_eq!(scan.candidates_scanned, 0);
    }
}
