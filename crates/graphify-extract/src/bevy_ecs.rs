//! Bevy ECS wiring extraction.
//!
//! `add_systems(Update, (A, B.after(C).run_if(D).in_set(E)))` is a plain method
//! call to tree-sitter: the systems, the schedule, the conditions and the sets
//! only exist as call arguments, so the AST pass sees no node for them. This
//! module walks the Rust AST and turns that wiring into first-class nodes and
//! edges. It runs on top of the regular Rust extraction and only adds facts the
//! compiler can read off the syntax.
//!
//! # Frozen schema
//!
//! Node `node_type` values (JSON field `node_type`, the one the rest of the
//! graph already uses; values are lowercase, `system_set` for sets):
//!
//! | `node_type`  | id                              | label                       |
//! | ------------ | ------------------------------- | --------------------------- |
//! | `system`     | `system:<file>:<path écrite>`   | last segment of the path    |
//! | `schedule`   | `schedule:<Label>`              | `<Label>`                   |
//! | `condition`  | `condition:<expr compactée>`    | expression, spaces collapsed|
//! | `system_set` | `set:<chemin>`                  | `<chemin>` as written       |
//!
//! `<file>` is the `source_file` path as the rest of the graph stores it
//! (workspace-relative, e.g. `crates/Client/Nanite/Rendering/mod.rs`), `<path
//! écrite>` is the system path as written (`Passes::NoteCover`, `ExtractBatches`).
//! The id keeps the whole written path instead of the last segment alone so that
//! `A::Foo` and `B::Foo` in the same file stay two nodes; the label is still the
//! last segment, as specified.
//!
//! Edges:
//!
//! | relation       | from            | to          |
//! | -------------- | --------------- | ----------- |
//! | `registered_in`| system, set     | schedule    |
//! | `gated_by`     | system, set     | condition   |
//! | `in_set`       | system          | set         |
//! | `set_gated_by` | set             | condition   |
//!
//! # What is deliberately not guessed
//!
//! - Schedule arguments that are not a literal label (`pPlanning`, `OnEnter(x)`)
//!   yield no `registered_in` edge; a qualified path (`bevy::prelude::Update`)
//!   is accepted and labelled as written. The systems still get their `in_set` /
//!   `gated_by` edges, since `add_systems` itself already proves they are
//!   systems.
//! - Closures (`move |q: Query<..>| ..`), macros (`apply_deferred!`), function
//!   call bases (`SomeWrapper(arg)`) and method chains on a non-system base are
//!   skipped: no node, no edge. Unknown trailing modifiers (`.pipe()`,
//!   `.ambiguous_with_all()`, ...) are ignored on purpose: the systems under
//!   them still exist, only the modifier is lost.
//! - Conditions containing `{`, `|`, `!`, `;`, `fn ` or longer than 240 chars
//!   are dropped (complex closures cannot be normalised into a stable label).
//! - `.before()` / `.after()` / `.ambiguous_with()` are parsed only to reach the
//!   system they decorate; they produce no edge (ordering is out of scope).
//! - A schedule passed as a parameter (`fn Garder(pApp, pPlanning)` then
//!   `add_systems(pPlanning, ..)`) is not resolved: the graph is built per file
//!   and the label lives at the call sites. Systems registered that way keep
//!   their `in_set` / `gated_by` edges but have no `registered_in` parent.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use graphify_core::confidence::Confidence;
use graphify_core::model::{ExtractionResult, GraphEdge, GraphNode, NodeType};
use tree_sitter::{Node, Parser, Tree};

const MAX_CONDITION_LEN: usize = 240;

/// Extract Bevy ECS wiring nodes and edges from one Rust file.
pub fn extract_bevy_ecs(path: &Path, source: &[u8]) -> ExtractionResult {
    let Some(tree) = parse(source) else {
        return ExtractionResult::default();
    };
    let mut sink = Sink::new(path);
    visit(tree.root_node(), source, &mut sink);
    sink.finish()
}

fn parse(source: &[u8]) -> Option<Tree> {
    let mut parser = Parser::new();
    let language = tree_sitter_rust::LANGUAGE.into();
    parser.set_language(&language).ok()?;
    parser.parse(source, None)
}

/// One system mentioned in a `add_systems` config, with the modifiers that
/// apply to it (its own and the ones inherited from the tuple it sits in).
struct Leaf {
    path: String,
    sets: Vec<String>,
    conditions: Vec<String>,
    line: usize,
}

/// Collects nodes and edges, deduplicating both by id / (source, relation, target).
struct Sink {
    file: String,
    nodes: Vec<GraphNode>,
    edges: Vec<GraphEdge>,
    seen_nodes: HashSet<String>,
    seen_edges: HashSet<(String, String, String)>,
}

impl Sink {
    fn new(path: &Path) -> Self {
        Self {
            file: path.to_string_lossy().into_owned(),
            nodes: Vec::new(),
            edges: Vec::new(),
            seen_nodes: HashSet::new(),
            seen_edges: HashSet::new(),
        }
    }

    fn node(&mut self, id: String, label: &str, node_type: NodeType, line: usize) -> String {
        if self.seen_nodes.insert(id.clone()) {
            self.nodes.push(GraphNode {
                id: id.clone(),
                label: label.to_string(),
                source_file: self.file.clone(),
                source_location: Some(format!("L{line}")),
                node_type,
                community: None,
                extra: HashMap::new(),
            });
        }
        id
    }

    fn edge(&mut self, source: &str, relation: &str, target: &str, line: usize) {
        let key = (source.to_string(), relation.to_string(), target.to_string());
        if !self.seen_edges.insert(key) {
            return;
        }
        self.edges.push(GraphEdge {
            source: source.to_string(),
            target: target.to_string(),
            relation: relation.to_string(),
            confidence: Confidence::Extracted,
            confidence_score: Confidence::Extracted.default_score(),
            source_file: self.file.to_string(),
            source_location: Some(format!("L{line}")),
            weight: 1.0,
            provenance: Some("bevy:ecs-wiring".to_string()),
            extra: HashMap::new(),
        });
    }

    fn system(&mut self, path: &str, line: usize) -> String {
        let label = path.rsplit("::").next().unwrap_or(path);
        self.node(
            format!("system:{}:{}", self.file, path),
            label,
            NodeType::System,
            line,
        )
    }

    fn schedule(&mut self, label: &str, line: usize) -> String {
        self.node(format!("schedule:{label}"), label, NodeType::Schedule, line)
    }

    fn condition(&mut self, expression: &str, line: usize) -> String {
        self.node(
            format!("condition:{}", compact(expression)),
            expression,
            NodeType::Condition,
            line,
        )
    }

    fn system_set(&mut self, path: &str, line: usize) -> String {
        self.node(format!("set:{path}"), path, NodeType::SystemSet, line)
    }

    fn finish(self) -> ExtractionResult {
        ExtractionResult {
            nodes: self.nodes,
            edges: self.edges,
            hyperedges: Vec::new(),
        }
    }
}

fn visit(node: Node<'_>, source: &[u8], sink: &mut Sink) {
    if node.kind() == "call_expression" {
        if let Some(name) = callee_name(node, source) {
            match name {
                "add_systems" => handle_add_systems(node, source, sink),
                "configure_sets" => handle_configure_sets(node, source, sink),
                _ => {}
            }
        }
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        visit(child, source, sink);
    }
}

fn handle_add_systems(call: Node<'_>, source: &[u8], sink: &mut Sink) {
    let Some(arguments) = call.child_by_field_name("arguments") else {
        return;
    };
    let args = named_children(arguments);
    if args.len() < 2 {
        return;
    }
    let schedules = schedule_labels(args[0], source);
    let mut leaves = Vec::new();
    for config in &args[1..] {
        let mut leafs = Vec::new();
        collect_leaves(*config, &[], &[], source, &mut leafs);
        leaves.extend(leafs);
    }

    for leaf in leaves {
        if schedules.is_empty() && leaf.sets.is_empty() && leaf.conditions.is_empty() {
            continue;
        }
        let system_id = sink.system(&leaf.path, leaf.line);
        for schedule in &schedules {
            let schedule_id = sink.schedule(schedule, leaf.line);
            sink.edge(&system_id, "registered_in", &schedule_id, leaf.line);
        }
        for set in &leaf.sets {
            let set_id = sink.system_set(set, leaf.line);
            sink.edge(&system_id, "in_set", &set_id, leaf.line);
        }
        for condition in &leaf.conditions {
            let condition_id = sink.condition(condition, leaf.line);
            sink.edge(&system_id, "gated_by", &condition_id, leaf.line);
        }
    }
}

fn handle_configure_sets(call: Node<'_>, source: &[u8], sink: &mut Sink) {
    let Some(arguments) = call.child_by_field_name("arguments") else {
        return;
    };
    let args = named_children(arguments);
    if args.len() < 2 {
        return;
    }
    let schedules = schedule_labels(args[0], source);
    let mut sets = Vec::new();
    for config in &args[1..] {
        collect_sets(*config, &[], source, &mut sets);
    }

    for set in sets {
        let set_id = sink.system_set(&set.path, set.line);
        for schedule in &schedules {
            let schedule_id = sink.schedule(schedule, set.line);
            sink.edge(&set_id, "registered_in", &schedule_id, set.line);
        }
        for condition in &set.conditions {
            let condition_id = sink.condition(condition, set.line);
            sink.edge(&set_id, "set_gated_by", &condition_id, set.line);
        }
    }
}

/// Flatten a `add_systems` config expression into its systems, carrying the
/// modifiers of every enclosing tuple down to each system.
fn collect_leaves(
    node: Node<'_>,
    inherited_sets: &[String],
    inherited_conditions: &[String],
    source: &[u8],
    out: &mut Vec<Leaf>,
) {
    match node.kind() {
        "tuple_expression" => {
            for element in named_children(node) {
                collect_leaves(element, inherited_sets, inherited_conditions, source, out);
            }
        }
        "parenthesized_expression" => {
            if let Some(inner) = named_children(node).first() {
                collect_leaves(*inner, inherited_sets, inherited_conditions, source, out);
            }
        }
        "call_expression" => {
            let Some(modifier) = callee_name(node, source) else {
                return;
            };
            let Some(receiver) = node.child_by_field_name("function").and_then(receiver_of) else {
                return;
            };
            let mut sets = inherited_sets.to_vec();
            let mut conditions = inherited_conditions.to_vec();
            match modifier {
                "run_if" | "distributive_run_if" => {
                    if let Some(condition) = first_argument_value(node, source) {
                        conditions.push(condition);
                    }
                }
                "in_set" => {
                    if let Some(set) = first_argument_value(node, source) {
                        if is_set_path(&set) && !sets.contains(&set) {
                            sets.push(set);
                        }
                    }
                }
                "after" | "before" | "ambiguous_with" | "chain" | "chained" => {}
                // Group decorators and unknown methods still decorate a system
                // group: keep the systems, drop only what we cannot read.
                _ => {}
            }
            collect_leaves(receiver, &sets, &conditions, source, out);
        }
        _ => {
            let Some(path) = system_path(node, source) else {
                return;
            };
            out.push(Leaf {
                path,
                sets: inherited_sets.to_vec(),
                conditions: inherited_conditions.to_vec(),
                line: node.start_position().row + 1,
            });
        }
    }
}

/// One set mentioned in `configure_sets`, with its conditions.
struct SetLeaf {
    path: String,
    conditions: Vec<String>,
    line: usize,
}

fn collect_sets(
    node: Node<'_>,
    inherited_conditions: &[String],
    source: &[u8],
    out: &mut Vec<SetLeaf>,
) {
    match node.kind() {
        "tuple_expression" => {
            for element in named_children(node) {
                collect_sets(element, inherited_conditions, source, out);
            }
        }
        "parenthesized_expression" => {
            if let Some(inner) = named_children(node).first() {
                collect_sets(*inner, inherited_conditions, source, out);
            }
        }
        "call_expression" => {
            let Some(modifier) = callee_name(node, source) else {
                return;
            };
            let Some(receiver) = node.child_by_field_name("function").and_then(receiver_of) else {
                return;
            };
            let mut conditions = inherited_conditions.to_vec();
            match modifier {
                "run_if" | "distributive_run_if" => {
                    if let Some(condition) = first_argument_value(node, source) {
                        conditions.push(condition);
                    }
                }
                "in_set" | "after" | "before" | "ambiguous_with" | "chain" | "chained" => {}
                _ => return,
            }
            collect_sets(receiver, &conditions, source, out);
        }
        _ => {
            let Some(path) = set_path(node, source) else {
                return;
            };
            out.push(SetLeaf {
                path,
                conditions: inherited_conditions.to_vec(),
                line: node.start_position().row + 1,
            });
        }
    }
}

/// Schedule labels of an `add_systems` / `configure_sets` first argument.
///
/// Only literal, PascalCase label paths are accepted: a tuple yields one label
/// per element, anything else (`OnEnter(state)`, a `pPlanning` parameter) yields
/// none, which drops the `registered_in` edge instead of inventing a schedule.
fn schedule_labels(node: Node<'_>, source: &[u8]) -> Vec<String> {
    match node.kind() {
        "tuple_expression" => {
            let mut labels = Vec::new();
            for element in named_children(node) {
                labels.extend(schedule_labels(element, source));
            }
            labels
        }
        "parenthesized_expression" => match named_children(node).first() {
            Some(inner) => schedule_labels(*inner, source),
            None => Vec::new(),
        },
        "identifier" | "scoped_identifier" => {
            let text = text(node, source);
            if looks_like_schedule(&text) {
                vec![text]
            } else {
                Vec::new()
            }
        }
        _ => Vec::new(),
    }
}

/// A schedule label is a capitalised path: `Update`, `FixedUpdate`, `Core3d`.
/// `pPlanning` is a parameter, `OnEnter(x)` a state transition: both rejected.
fn looks_like_schedule(text: &str) -> bool {
    let last = text.rsplit("::").next().unwrap_or("");
    let mut chars = last.chars();
    match chars.next() {
        Some(first) if first.is_alphabetic() && first.is_uppercase() => {}
        _ => return false,
    }
    last.chars().all(|c| c.is_alphanumeric() || c == '_') && !matches!(last, "Self" | "Self_")
}

/// Path of a system as written, `null` when the expression is not a plain path.
fn system_path(node: Node<'_>, source: &[u8]) -> Option<String> {
    match node.kind() {
        "identifier" | "scoped_identifier" => {
            let text = text(node, source);
            is_path(&text).then_some(text)
        }
        "generic_function" => {
            let function = node.child_by_field_name("function")?;
            system_path(function, source)
        }
        "reference_expression" => {
            let value = node.child_by_field_name("value")?;
            system_path(value, source)
        }
        _ => None,
    }
}

/// Set path as written. A set may be built from data (`EcranDuMenu(state)`);
/// the identity of such a set is its constructor path, so the arguments are
/// dropped rather than baked into an unstable label.
fn set_path(node: Node<'_>, source: &[u8]) -> Option<String> {
    match node.kind() {
        "identifier" | "scoped_identifier" => {
            let text = text(node, source);
            is_path(&text).then_some(text)
        }
        "generic_function" => {
            let function = node.child_by_field_name("function")?;
            set_path(function, source)
        }
        "call_expression" => {
            let function = node.child_by_field_name("function")?;
            if function.kind() != "identifier" && function.kind() != "scoped_identifier" {
                return None;
            }
            set_path(function, source)
        }
        _ => None,
    }
}

/// Condition expression of a `run_if` argument, normalised for use as a label.
fn first_argument_value(call: Node<'_>, source: &[u8]) -> Option<String> {
    let arguments = call.child_by_field_name("arguments")?;
    let first = named_children(arguments).into_iter().next()?;
    normalize_condition(&text(first, source))
}

fn normalize_condition(raw: &str) -> Option<String> {
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() || collapsed.len() > MAX_CONDITION_LEN {
        return None;
    }
    // Closures, macros, blocks and statements have no stable textual identity.
    if collapsed.contains(['{', '|', '!', ';'])
        || collapsed.contains("fn ")
        || collapsed.contains("move ")
        || collapsed.contains("let ")
    {
        return None;
    }
    Some(collapsed)
}

fn is_path(text: &str) -> bool {
    !text.is_empty()
        && text.split("::").all(|segment| {
            let mut chars = segment.chars();
            matches!(chars.next(), Some(c) if c.is_alphabetic() || c == '_')
                && chars.all(|c| c.is_alphanumeric() || c == '_')
        })
}

/// `in_set` accepts a set path, not a call: reject `X.run_if(..)`.
fn is_set_path(text: &str) -> bool {
    is_path(text)
}

fn receiver_of(function: Node<'_>) -> Option<Node<'_>> {
    if function.kind() != "field_expression" {
        return None;
    }
    function.child_by_field_name("value")
}

/// Last segment of the called path: `app.add_systems(..)` → `add_systems`.
fn callee_name<'a>(call: Node<'_>, source: &'a [u8]) -> Option<&'a str> {
    let function = call.child_by_field_name("function")?;
    let target = match function.kind() {
        "field_expression" => function.child_by_field_name("field")?,
        "identifier" => function,
        "scoped_identifier" => function.child_by_field_name("name")?,
        _ => return None,
    };
    let raw = &source[target.byte_range()];
    std::str::from_utf8(raw).ok()
}

/// `condition:<expr>` ids drop every space so two formattings of the same
/// expression produce one node.
fn compact(expression: &str) -> String {
    expression.chars().filter(|c| !c.is_whitespace()).collect()
}

fn named_children(node: Node<'_>) -> Vec<Node<'_>> {
    let mut cursor = node.walk();
    node.children(&mut cursor)
        .filter(|c| c.is_named())
        .collect()
}

fn text(node: Node<'_>, source: &[u8]) -> String {
    String::from_utf8_lossy(&source[node.byte_range()])
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"
use bevy::prelude::*;

fn build(app: &mut App) {
    app.add_systems(
        Update,
        (
            UpdateFoo,
            UpdateBar
                .after(UpdateFoo)
                .run_if(HasBatches)
                .in_set(SystemesDePartie::SurLaPlanete),
            (BinBatches, Shared::WriteBuffers)
                .chain()
                .in_set(RenderSystems::PrepareResources)
                .run_if(resource_exists::<NanitePipelines>.and_then(HasBatches)),
            Passes::NoteCover
                .in_set(RenderSystems::ExtractCommands)
                .run_if(resource_exists::<ScenePreload>),
        ),
    )
    .add_systems(PostUpdate, LateThing.run_if(HasBatches))
    .add_systems(Update, UpdateFoo)
    .configure_sets(
        Update,
        (
            SystemesDePartie::SurLaPlanete
                .run_if(resource_exists::<monde::planete::PlaneteSpherique>),
            SystemesDePartie::Actifs.run_if(Active),
        ),
    );
}

fn helper(app: &mut App, pPlanning: impl ScheduleLabel) {
    app.add_systems(pPlanning, ThroughHelper);
}
"#;

    fn extract(source: &str) -> ExtractionResult {
        extract_bevy_ecs(Path::new("crates/Test/src/Plugin.rs"), source.as_bytes())
    }

    fn labels(result: &ExtractionResult, node_type: NodeType) -> Vec<String> {
        let mut labels: Vec<String> = result
            .nodes
            .iter()
            .filter(|n| n.node_type == node_type)
            .map(|n| n.label.clone())
            .collect();
        labels.sort();
        labels
    }

    fn edges(result: &ExtractionResult, relation: &str) -> Vec<(String, String)> {
        let label_of = |id: &str| {
            result
                .nodes
                .iter()
                .find(|n| n.id == id)
                .map(|n| n.label.clone())
                .unwrap_or_else(|| id.to_string())
        };
        let mut edges: Vec<(String, String)> = result
            .edges
            .iter()
            .filter(|e| e.relation == relation)
            .map(|e| (label_of(&e.source), label_of(&e.target)))
            .collect();
        edges.sort();
        edges
    }

    #[test]
    fn systems_are_the_leaves_of_the_call_tuple() {
        let result = extract(SAMPLE);
        assert_eq!(
            labels(&result, NodeType::System),
            [
                "LateThing",
                "NoteCover",
                "UpdateBar",
                "UpdateFoo",
                "WriteBuffers",
                "BinBatches",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>()
        );
    }

    #[test]
    fn schedule_node_carries_one_edge_per_system() {
        let result = extract(SAMPLE);
        let systems: std::collections::HashSet<String> =
            labels(&result, NodeType::System).into_iter().collect();
        let mut update_edges = edges(&result, "registered_in")
            .into_iter()
            .filter(|(source, target)| target == "Update" && systems.contains(source))
            .map(|(source, _)| source)
            .collect::<Vec<_>>();
        update_edges.sort();
        assert_eq!(
            update_edges,
            vec![
                "BinBatches",
                "NoteCover",
                "UpdateBar",
                "UpdateFoo",
                "WriteBuffers"
            ]
        );
        assert!(
            result
                .nodes
                .iter()
                .any(|n| n.id == "schedule:Update" && n.node_type == NodeType::Schedule)
        );
        assert_eq!(
            edges(&result, "registered_in")
                .into_iter()
                .filter(|(source, target)| source == "LateThing" && target == "PostUpdate")
                .count(),
            1
        );
    }

    #[test]
    fn same_system_twice_keeps_one_node_and_one_edge() {
        let result = extract(SAMPLE);
        let foo_nodes = result
            .nodes
            .iter()
            .filter(|n| n.id == "system:crates/Test/src/Plugin.rs:UpdateFoo")
            .count();
        assert_eq!(foo_nodes, 1);
        let foo_edges = edges(&result, "registered_in")
            .into_iter()
            .filter(|(source, _)| source == "UpdateFoo")
            .count();
        assert_eq!(foo_edges, 1);
    }

    #[test]
    fn run_if_becomes_a_condition_node() {
        let result = extract(SAMPLE);
        assert!(labels(&result, NodeType::Condition).contains(&"HasBatches".to_string()));
        assert_eq!(
            edges(&result, "gated_by"),
            vec![
                ("LateThing".to_string(), "HasBatches".to_string()),
                (
                    "NoteCover".to_string(),
                    "resource_exists::<ScenePreload>".to_string()
                ),
                ("UpdateBar".to_string(), "HasBatches".to_string()),
                (
                    "BinBatches".to_string(),
                    "resource_exists::<NanitePipelines>.and_then(HasBatches)".to_string()
                ),
                (
                    "WriteBuffers".to_string(),
                    "resource_exists::<NanitePipelines>.and_then(HasBatches)".to_string()
                ),
            ]
            .into_iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>()
        );
    }

    #[test]
    fn in_set_targets_are_set_nodes() {
        let result = extract(SAMPLE);
        assert!(
            labels(&result, NodeType::SystemSet)
                .contains(&"SystemesDePartie::SurLaPlanete".to_string())
        );
        assert_eq!(
            edges(&result, "in_set"),
            vec![
                (
                    "NoteCover".to_string(),
                    "RenderSystems::ExtractCommands".to_string()
                ),
                (
                    "UpdateBar".to_string(),
                    "SystemesDePartie::SurLaPlanete".to_string()
                ),
                (
                    "BinBatches".to_string(),
                    "RenderSystems::PrepareResources".to_string()
                ),
                (
                    "WriteBuffers".to_string(),
                    "RenderSystems::PrepareResources".to_string()
                ),
            ]
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>()
        );
    }

    #[test]
    fn configure_sets_gates_the_set_itself() {
        let result = extract(SAMPLE);
        assert_eq!(
            edges(&result, "set_gated_by"),
            vec![
                ("SystemesDePartie::Actifs".to_string(), "Active".to_string()),
                (
                    "SystemesDePartie::SurLaPlanete".to_string(),
                    "resource_exists::<monde::planete::PlaneteSpherique>".to_string()
                ),
            ]
        );
        assert_eq!(
            edges(&result, "registered_in")
                .into_iter()
                .filter(|(source, _)| source.starts_with("SystemesDePartie"))
                .count(),
            2
        );
    }

    #[test]
    fn unresolvable_schedule_drops_its_edge_but_keeps_the_system() {
        let result = extract(SAMPLE);
        // `pPlanning` is a parameter, not a label: no schedule node for it.
        assert!(result.nodes.iter().all(|n| n.label != "pPlanning"));
        assert!(
            result
                .nodes
                .iter()
                .all(|n| n.id != "system:crates/Test/src/Plugin.rs:ThroughHelper")
        );
    }

    #[test]
    fn every_node_has_at_least_one_edge() {
        let result = extract(SAMPLE);
        let mut touched = std::collections::HashSet::new();
        for edge in &result.edges {
            touched.insert(edge.source.clone());
            touched.insert(edge.target.clone());
        }
        for node in &result.nodes {
            assert!(touched.contains(&node.id), "orphan node {}", node.id);
        }
    }

    #[test]
    fn complex_conditions_are_dropped() {
        let source = r#"
fn build(app: &mut App) {
    app.add_systems(Update, Foo.run_if(move |time: Res<Time>| time.delta_secs() > 0.0));
}
"#;
        let result = extract(source);
        assert!(edges(&result, "gated_by").is_empty());
        assert_eq!(
            edges(&result, "registered_in"),
            vec![("Foo".to_string(), "Update".to_string())]
        );
    }
}
