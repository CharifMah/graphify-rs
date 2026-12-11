//! ECS wiring queries: schedules, systems, sets and run conditions.
//!
//! The Bevy extractor writes `system:`, `schedule:`, `condition:` and `set:`
//! nodes linked by `registered_in`, `gated_by`, `in_set` and `set_gated_by`.
//! Every handler builds one [`EcsIndex`] from the graph and answers from it.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use graphify_core::graph::KnowledgeGraph;
use serde_json::{Value, json};

use super::handlers::{tool_result_error, tool_result_text};

const SYSTEM_PREFIX: &str = "system:";
const SCHEDULE_PREFIX: &str = "schedule:";
const CONDITION_PREFIX: &str = "condition:";
const SET_PREFIX: &str = "set:";

const REL_REGISTERED_IN: &str = "registered_in";
const REL_GATED_BY: &str = "gated_by";
const REL_IN_SET: &str = "in_set";
const REL_SET_GATED_BY: &str = "set_gated_by";

pub(crate) const NO_ECS_EDGES: &str =
    "graph has no ECS edges: rebuild with tools/graphe/rafraichir.sh";

const DEFAULT_SYSTEM_LIMIT: u64 = 200;
const DEFAULT_CONDITION_LIMIT: u64 = 50;
const SUMMARY_TOP_N: usize = 10;
const SUGGESTION_LIMIT: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum EcsKind {
    System,
    Schedule,
    SystemSet,
    Condition,
}

impl EcsKind {
    fn name(self) -> &'static str {
        match self {
            EcsKind::System => "system",
            EcsKind::Schedule => "schedule",
            EcsKind::SystemSet => "set",
            EcsKind::Condition => "condition",
        }
    }
}

fn ecs_kind(id: &str) -> Option<EcsKind> {
    if id.starts_with(SYSTEM_PREFIX) {
        Some(EcsKind::System)
    } else if id.starts_with(SET_PREFIX) {
        Some(EcsKind::SystemSet)
    } else if id.starts_with(SCHEDULE_PREFIX) {
        Some(EcsKind::Schedule)
    } else if id.starts_with(CONDITION_PREFIX) {
        Some(EcsKind::Condition)
    } else {
        None
    }
}

/// Read an edge in the direction its relation means, whatever order the
/// undirected store hands back.
fn orient<'a>(
    a: &'a str,
    b: &'a str,
    from: &[EcsKind],
    to: EcsKind,
) -> Option<(&'a str, &'a str)> {
    let (ka, kb) = (ecs_kind(a)?, ecs_kind(b)?);
    if from.contains(&ka) && kb == to {
        Some((a, b))
    } else if from.contains(&kb) && ka == to {
        Some((b, a))
    } else {
        None
    }
}

fn tail(id: &str) -> &str {
    id.split_once(':').map_or(id, |(_, rest)| rest)
}

fn push(map: &mut HashMap<String, BTreeSet<String>>, key: &str, value: &str) {
    map.entry(key.to_string())
        .or_default()
        .insert(value.to_string());
}

/// Everything the ECS tools need, gathered in one pass over the edges.
struct EcsIndex<'a> {
    graph: &'a KnowledgeGraph,
    schedules: BTreeMap<String, String>,
    sets: BTreeMap<String, String>,
    conditions: BTreeMap<String, String>,
    systems_in_schedule: HashMap<String, BTreeSet<String>>,
    conditions_of_system: HashMap<String, BTreeSet<String>>,
    sets_of_system: HashMap<String, BTreeSet<String>>,
    conditions_of_set: HashMap<String, BTreeSet<String>>,
    schedules_of_set: HashMap<String, BTreeSet<String>>,
    gated_targets: HashMap<String, BTreeSet<String>>,
    ecs_edges: usize,
}

impl<'a> EcsIndex<'a> {
    fn build(graph: &'a KnowledgeGraph, include_tests: bool) -> Self {
        let mut index = Self {
            graph,
            schedules: BTreeMap::new(),
            sets: BTreeMap::new(),
            conditions: BTreeMap::new(),
            systems_in_schedule: HashMap::new(),
            conditions_of_system: HashMap::new(),
            sets_of_system: HashMap::new(),
            conditions_of_set: HashMap::new(),
            schedules_of_set: HashMap::new(),
            gated_targets: HashMap::new(),
            ecs_edges: 0,
        };

        for (src, tgt, edge) in graph.edges_with_endpoints() {
            let skipped = edge.test_only && !include_tests;
            match edge.relation.as_str() {
                REL_REGISTERED_IN => {
                    if let Some((from, to)) = orient(
                        src,
                        tgt,
                        &[EcsKind::System, EcsKind::SystemSet],
                        EcsKind::Schedule,
                    ) {
                        index.ecs_edges += 1;
                        if skipped {
                            continue;
                        }
                        if ecs_kind(from) == Some(EcsKind::System) {
                            push(&mut index.systems_in_schedule, to, from);
                        } else {
                            push(&mut index.schedules_of_set, from, to);
                        }
                    }
                }
                REL_GATED_BY => {
                    if let Some((from, to)) = orient(
                        src,
                        tgt,
                        &[EcsKind::System, EcsKind::SystemSet],
                        EcsKind::Condition,
                    ) {
                        index.ecs_edges += 1;
                        if skipped {
                            continue;
                        }
                        if ecs_kind(from) == Some(EcsKind::System) {
                            push(&mut index.conditions_of_system, from, to);
                        } else {
                            push(&mut index.conditions_of_set, from, to);
                        }
                        push(&mut index.gated_targets, to, from);
                    }
                }
                REL_IN_SET => {
                    if let Some((from, to)) = orient(src, tgt, &[EcsKind::System], EcsKind::SystemSet)
                    {
                        index.ecs_edges += 1;
                        if skipped {
                            continue;
                        }
                        push(&mut index.sets_of_system, from, to);
                    }
                }
                REL_SET_GATED_BY => {
                    if let Some((from, to)) =
                        orient(src, tgt, &[EcsKind::SystemSet], EcsKind::Condition)
                    {
                        index.ecs_edges += 1;
                        if skipped {
                            continue;
                        }
                        push(&mut index.conditions_of_set, from, to);
                        push(&mut index.gated_targets, to, from);
                    }
                }
                _ => {}
            }
        }

        if index.ecs_edges > 0 {
            for node in graph.nodes() {
                match ecs_kind(&node.id) {
                    Some(EcsKind::Schedule) => {
                        index.schedules.insert(node.id.clone(), node.label.clone());
                    }
                    Some(EcsKind::SystemSet) => {
                        index.sets.insert(node.id.clone(), node.label.clone());
                    }
                    Some(EcsKind::Condition) => {
                        index.conditions.insert(node.id.clone(), node.label.clone());
                    }
                    _ => {}
                }
            }
        }

        index
    }

    fn has_ecs_edges(&self) -> bool {
        self.ecs_edges > 0
    }

    /// Node label, or the id without its `kind:` prefix when the node is gone.
    fn label<'b>(&'b self, id: &'b str) -> &'b str {
        self.graph
            .get_node(id)
            .map_or_else(|| tail(id), |node| node.label.as_str())
    }

    fn labels_of(&self, ids: &BTreeSet<String>) -> Vec<String> {
        ids.iter().map(|id| self.label(id).to_string()).collect()
    }

    fn resolve_schedule(&self, query: &str) -> Result<String, Value> {
        let wanted = tail(query.trim()).to_lowercase();
        if wanted.is_empty() {
            return Err(tool_result_error("Missing required parameter: schedule"));
        }
        if let Some(id) = self.schedules.keys().find(|id| *id == query.trim()) {
            return Ok(id.clone());
        }
        if let Some((id, _)) = self
            .schedules
            .iter()
            .find(|(_, label)| label.as_str() == query.trim())
        {
            return Ok(id.clone());
        }
        if let Some((id, _)) = self
            .schedules
            .iter()
            .find(|(id, label)| id.to_lowercase() == wanted || label.to_lowercase() == wanted)
        {
            return Ok(id.clone());
        }
        if let Some((id, _)) = self.schedules.iter().find(|(id, label)| {
            id.to_lowercase().ends_with(&wanted) || label.to_lowercase().ends_with(&wanted)
        }) {
            return Ok(id.clone());
        }
        Err(tool_result_error(&format!(
            "Schedule not found: {query}. known schedules: {}",
            self.sample(self.schedules.values())
        )))
    }

    /// Sets whose id or label ends with the query, exact matches first.
    fn matching_sets(&self, query: &str) -> Vec<String> {
        let wanted = query.trim().to_lowercase();
        if wanted.is_empty() {
            return Vec::new();
        }
        let mut matched: Vec<String> = self
            .sets
            .iter()
            .filter(|(id, label)| {
                id.to_lowercase() == wanted
                    || label.to_lowercase() == wanted
                    || id.to_lowercase().ends_with(&wanted)
                    || label.to_lowercase().ends_with(&wanted)
            })
            .map(|(id, _)| id.clone())
            .collect();
        matched.sort();
        matched
    }

    fn resolve_set(&self, query: &str) -> Result<(String, Vec<String>), Value> {
        if query.trim().is_empty() {
            return Err(tool_result_error("Missing required parameter: set"));
        }
        let matched = self.matching_sets(query);
        let exact: Vec<String> = matched
            .iter()
            .filter(|id| {
                self.sets.get(*id).is_some_and(|label| {
                    *id == query.trim() || label == query.trim()
                })
            })
            .cloned()
            .collect();
        let pool = if exact.is_empty() { &matched } else { &exact };
        let Some(chosen) = pool
            .iter()
            .min_by_key(|id| (id.len(), (*id).clone()))
            .cloned()
        else {
            return Err(tool_result_error(&format!(
                "Set not found: {query}. known sets: {}",
                self.sample(self.sets.values())
            )));
        };
        let others: Vec<String> = matched.into_iter().filter(|id| *id != chosen).collect();
        Ok((chosen, others))
    }

    fn conditions_containing(&self, needle: &str) -> Vec<String> {
        let wanted = needle.trim().to_lowercase();
        self.conditions
            .iter()
            .filter(|(_, label)| label.to_lowercase().contains(&wanted))
            .map(|(id, _)| id.clone())
            .collect()
    }

    fn systems_of(&self, schedule_id: &str) -> &BTreeSet<String> {
        self.systems_in_schedule
            .get(schedule_id)
            .unwrap_or(&EMPTY_SET)
    }

    fn schedules_of_system(&self, system_id: &str) -> Vec<String> {
        self.systems_in_schedule
            .iter()
            .filter(|(_, systems)| systems.contains(system_id))
            .map(|(schedule, _)| schedule.clone())
            .collect()
    }

    /// Condition id and how many systems and sets it gates in that schedule.
    fn condition_counts(&self, schedule_id: &str) -> Vec<(String, usize, usize)> {
        let mut counts: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
        for system in self.systems_of(schedule_id) {
            if let Some(conditions) = self.conditions_of_system.get(system) {
                for condition in conditions {
                    counts.entry(condition.as_str()).or_default().0 += 1;
                }
            }
        }
        for (set, schedules) in &self.schedules_of_set {
            if !schedules.contains(schedule_id) {
                continue;
            }
            if let Some(conditions) = self.conditions_of_set.get(set) {
                for condition in conditions {
                    counts.entry(condition.as_str()).or_default().1 += 1;
                }
            }
        }
        let mut ranked: Vec<(String, usize, usize)> = counts
            .into_iter()
            .map(|(id, (systems, sets))| (id.to_string(), systems, sets))
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then(b.2.cmp(&a.2)).then(a.0.cmp(&b.0)));
        ranked
    }

    /// Member count of every set whose systems run in that schedule.
    fn set_counts(&self, schedule_id: &str) -> Vec<(String, usize)> {
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for system in self.systems_of(schedule_id) {
            if let Some(sets) = self.sets_of_system.get(system) {
                for set in sets {
                    *counts.entry(set.as_str()).or_insert(0) += 1;
                }
            }
        }
        let mut ranked: Vec<(String, usize)> = counts
            .into_iter()
            .map(|(id, systems)| (id.to_string(), systems))
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        ranked
    }

    fn sets_registered_in(&self, schedule_id: &str) -> Vec<String> {
        self.schedules_of_set
            .iter()
            .filter(|(_, schedules)| schedules.contains(schedule_id))
            .map(|(set, _)| set.clone())
            .collect()
    }

    fn sample<'b, I>(&self, labels: I) -> String
    where
        I: Iterator<Item = &'b String>,
    {
        let mut labels: Vec<&str> = labels.map(String::as_str).collect();
        labels.sort_unstable();
        let total = labels.len();
        labels.truncate(SUGGESTION_LIMIT);
        let shown = labels.join(", ");
        if total > SUGGESTION_LIMIT {
            format!("{shown} (+{} more)", total - SUGGESTION_LIMIT)
        } else if total == 0 {
            "none".to_string()
        } else {
            shown
        }
    }
}

static EMPTY_SET: BTreeSet<String> = BTreeSet::new();

fn tool_result_compact<T: serde::Serialize>(value: &T) -> Value {
    match serde_json::to_string(value) {
        Ok(text) => tool_result_text(&text),
        Err(e) => tool_result_error(&format!("serialization failed: {e}")),
    }
}

fn page(limit: usize, total: usize) -> (usize, bool) {
    (total.min(limit), total > limit)
}

pub(crate) fn handle_systems_in_schedule(graph: &KnowledgeGraph, args: &Value) -> Value {
    let query = args["schedule"].as_str().unwrap_or("");
    let limit = args["limit"].as_u64().unwrap_or(DEFAULT_SYSTEM_LIMIT) as usize;
    let include_tests = args["inclure_tests"].as_bool().unwrap_or(false);

    if query.trim().is_empty() {
        return tool_result_error("Missing required parameter: schedule");
    }

    let index = EcsIndex::build(graph, include_tests);
    if !index.has_ecs_edges() {
        return tool_result_error(NO_ECS_EDGES);
    }

    let schedule_id = match index.resolve_schedule(query) {
        Ok(id) => id,
        Err(error) => return error,
    };

    let systems = index.systems_of(&schedule_id);
    let total = systems.len();
    let (returned, truncated) = page(limit, total);
    let rows: Vec<Value> = systems
        .iter()
        .take(returned)
        .map(|system| {
            json!({
                "id": system,
                "label": index.label(system),
                "conditions": index
                    .conditions_of_system
                    .get(system)
                    .map_or_else(Vec::new, |ids| index.labels_of(ids)),
                "sets": index
                    .sets_of_system
                    .get(system)
                    .map_or_else(Vec::new, |ids| index.labels_of(ids)),
            })
        })
        .collect();

    let schedule_label = index.label(&schedule_id).to_string();
    tool_result_compact(&json!({
        "schedule": {"id": schedule_id, "label": schedule_label},
        "inclure_tests": include_tests,
        "limit": limit,
        "total": total,
        "returned": returned,
        "truncated": truncated,
        "systems": rows,
    }))
}

pub(crate) fn handle_systems_gated_by(graph: &KnowledgeGraph, args: &Value) -> Value {
    let query = args["condition"].as_str().unwrap_or("");
    let limit = args["limit"].as_u64().unwrap_or(DEFAULT_SYSTEM_LIMIT) as usize;
    let include_tests = args["inclure_tests"].as_bool().unwrap_or(false);

    if query.trim().is_empty() {
        return tool_result_error("Missing required parameter: condition");
    }

    let index = EcsIndex::build(graph, include_tests);
    if !index.has_ecs_edges() {
        return tool_result_error(NO_ECS_EDGES);
    }

    let matched = index.conditions_containing(query);
    if matched.is_empty() {
        return tool_result_compact(&json!({
            "condition": query,
            "limit": limit,
            "total": 0,
            "returned": 0,
            "truncated": false,
            "conditions": [],
            "gated": [],
            "note": format!(
                "no condition label contains '{query}'; {} known: {}",
                index.conditions.len(),
                index.sample(index.conditions.values())
            ),
        }));
    }

    let mut gated: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for condition in &matched {
        if let Some(targets) = index.gated_targets.get(condition) {
            for target in targets {
                gated.entry(target.as_str()).or_default().insert(condition.as_str());
            }
        }
    }

    let total = gated.len();
    let (returned, truncated) = page(limit, total);
    let rows: Vec<Value> = gated
        .iter()
        .take(returned)
        .map(|(target, conditions)| {
            json!({
                "id": target,
                "label": index.label(target),
                "kind": ecs_kind(target).map_or("unknown", EcsKind::name),
                "conditions": conditions
                    .iter()
                    .map(|condition| index.label(condition))
                    .collect::<Vec<_>>(),
            })
        })
        .collect();
    let conditions: Vec<Value> = matched
        .iter()
        .map(|id| {
            json!({
                "id": id,
                "label": index.label(id),
                "targets": index.gated_targets.get(id).map_or(0, BTreeSet::len),
            })
        })
        .collect();

    tool_result_compact(&json!({
        "condition": query,
        "limit": limit,
        "conditions_matched": conditions.len(),
        "total": total,
        "returned": returned,
        "truncated": truncated,
        "conditions": conditions,
        "gated": rows,
    }))
}

pub(crate) fn handle_set_members(graph: &KnowledgeGraph, args: &Value) -> Value {
    let query = args["set"].as_str().unwrap_or("");
    let limit = args["limit"].as_u64().unwrap_or(DEFAULT_SYSTEM_LIMIT) as usize;
    let include_tests = args["inclure_tests"].as_bool().unwrap_or(false);

    if query.trim().is_empty() {
        return tool_result_error("Missing required parameter: set");
    }

    let index = EcsIndex::build(graph, include_tests);
    if !index.has_ecs_edges() {
        return tool_result_error(NO_ECS_EDGES);
    }

    let (set_id, alternatives) = match index.resolve_set(query) {
        Ok(resolved) => resolved,
        Err(error) => return error,
    };

    let members: Vec<String> = index
        .sets_of_system
        .iter()
        .filter(|(_, sets)| sets.contains(&set_id))
        .map(|(system, _)| system.clone())
        .collect();
    let total = members.len();
    let (returned, truncated) = page(limit, total);
    let rows: Vec<Value> = members
        .iter()
        .take(returned)
        .map(|system| json!({"id": system, "label": index.label(system)}))
        .collect();

    let mut schedules: BTreeSet<String> = index
        .schedules_of_set
        .get(&set_id)
        .cloned()
        .unwrap_or_default();
    let schedule_source = if schedules.is_empty() {
        for system in &members {
            schedules.extend(index.schedules_of_system(system));
        }
        "members"
    } else {
        "set"
    };
    let schedules: Vec<Value> = schedules
        .iter()
        .map(|id| json!({"id": id, "label": index.label(id)}))
        .collect();

    let set_label = index.label(&set_id).to_string();
    let mut answer = json!({
        "set": {"id": set_id, "label": set_label},
        "condition": index
            .conditions_of_set
            .get(&set_id)
            .and_then(|conditions| conditions.iter().next())
            .map(|condition| json!({"id": condition, "label": index.label(condition)})),
        "limit": limit,
        "total": total,
        "returned": returned,
        "truncated": truncated,
        "schedules": schedules,
        "schedule_source": schedule_source,
        "systems": rows,
    });
    if !alternatives.is_empty() {
        answer["note"] = json!(format!(
            "{} other sets also end with '{query}': {}",
            alternatives.len(),
            alternatives
                .iter()
                .take(SUGGESTION_LIMIT)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }

    tool_result_compact(&answer)
}

pub(crate) fn handle_conditions_in_schedule(graph: &KnowledgeGraph, args: &Value) -> Value {
    let query = args["schedule"].as_str().unwrap_or("");
    let limit = args["limit"].as_u64().unwrap_or(DEFAULT_CONDITION_LIMIT) as usize;
    let include_tests = args["inclure_tests"].as_bool().unwrap_or(false);

    if query.trim().is_empty() {
        return tool_result_error("Missing required parameter: schedule");
    }

    let index = EcsIndex::build(graph, include_tests);
    if !index.has_ecs_edges() {
        return tool_result_error(NO_ECS_EDGES);
    }

    let schedule_id = match index.resolve_schedule(query) {
        Ok(id) => id,
        Err(error) => return error,
    };

    let ranked = index.condition_counts(&schedule_id);
    let total = ranked.len();
    let (returned, truncated) = page(limit, total);
    let rows: Vec<Value> = ranked
        .iter()
        .take(returned)
        .map(|(condition, systems, sets)| {
            json!({
                "id": condition,
                "label": index.label(condition),
                "gated_systems": systems,
                "gated_sets": sets,
            })
        })
        .collect();

    let schedule_label = index.label(&schedule_id).to_string();
    tool_result_compact(&json!({
        "schedule": {"id": schedule_id, "label": schedule_label},
        "limit": limit,
        "total_conditions": total,
        "returned": returned,
        "truncated": truncated,
        "conditions": rows,
    }))
}

pub(crate) fn handle_schedule_summary(graph: &KnowledgeGraph, args: &Value) -> Value {
    let query = args["schedule"].as_str().unwrap_or("");
    let include_tests = args["inclure_tests"].as_bool().unwrap_or(false);

    if query.trim().is_empty() {
        return tool_result_error("Missing required parameter: schedule");
    }

    let index = EcsIndex::build(graph, include_tests);
    if !index.has_ecs_edges() {
        return tool_result_error(NO_ECS_EDGES);
    }

    let schedule_id = match index.resolve_schedule(query) {
        Ok(id) => id,
        Err(error) => return error,
    };

    let conditions = index.condition_counts(&schedule_id);
    let sets = index.set_counts(&schedule_id);
    let top_conditions: Vec<Value> = conditions
        .iter()
        .take(SUMMARY_TOP_N)
        .map(|(condition, systems, gated_sets)| {
            json!({
                "condition": index.label(condition),
                "systems": systems,
                "sets": gated_sets,
            })
        })
        .collect();
    let top_sets: Vec<Value> = sets
        .iter()
        .take(SUMMARY_TOP_N)
        .map(|(set, systems)| json!({"set": index.label(set), "systems": systems}))
        .collect();

    let schedule_label = index.label(&schedule_id).to_string();
    tool_result_compact(&json!({
        "schedule": {"id": schedule_id, "label": schedule_label},
        "inclure_tests": include_tests,
        "systems": index.systems_of(&schedule_id).len(),
        "sets": index.sets_registered_in(&schedule_id).len(),
        "sets_with_members": sets.len(),
        "conditions": conditions.len(),
        "top_conditions": top_conditions,
        "top_sets": top_sets,
    }))
}
