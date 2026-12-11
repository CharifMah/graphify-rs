//! AST and semantic extraction engine for graphify.
//!
//! Implements a two-pass extraction pipeline ported from the Python `extract.py`:
//!
//! - **Pass 1** (deterministic): regex-based AST extraction of functions, classes,
//!   imports, and call relationships from source code.
//! - **Pass 2** (semantic): Claude API–based extraction of higher-level concepts
//!   from documents, papers, and images.

pub mod ast_extract;
pub mod bevy_ecs;
pub mod dedup;
pub mod lang_config;
pub mod parser;
pub mod semantic;
pub mod treesitter;

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use graphify_core::confidence::Confidence;
use graphify_core::model::{ExtractionResult, GraphEdge, GraphNode, NodeType};
use rayon::prelude::*;
use tracing::{debug, info, warn};

/// Maps file extensions to language identifiers used by the extraction engine.
pub const DISPATCH: &[(&str, &str)] = &[
    (".py", "python"),
    (".js", "javascript"),
    (".jsx", "javascript"),
    (".ts", "typescript"),
    (".tsx", "typescript"),
    (".vue", "javascript"),
    (".go", "go"),
    (".rs", "rust"),
    (".java", "java"),
    (".c", "c"),
    (".h", "c"),
    (".cpp", "cpp"),
    (".cc", "cpp"),
    (".cxx", "cpp"),
    (".hpp", "cpp"),
    (".rb", "ruby"),
    (".cs", "csharp"),
    (".kt", "kotlin"),
    (".kts", "kotlin"),
    (".scala", "scala"),
    (".php", "php"),
    (".swift", "swift"),
    (".lua", "lua"),
    (".toc", "lua"),
    (".zig", "zig"),
    (".ps1", "powershell"),
    (".ex", "elixir"),
    (".exs", "elixir"),
    (".m", "objc"),
    (".mm", "objc"),
    (".jl", "julia"),
    (".dart", "dart"),
];

/// Build a hashmap for fast extension lookup (cached).
fn dispatch_map() -> &'static HashMap<&'static str, &'static str> {
    static MAP: std::sync::LazyLock<HashMap<&str, &str>> =
        std::sync::LazyLock::new(|| DISPATCH.iter().copied().collect());
    &MAP
}

/// Return the language name for a file extension (e.g. `".py"` → `"python"`).
pub fn language_for_path(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?;
    dispatch_map().get(&*format!(".{ext}")).copied()
}

/// Recursively collect all supported source files under `target`.
pub fn collect_files(target: &Path) -> Vec<PathBuf> {
    let map = dispatch_map();
    let mut files = Vec::new();
    collect_files_inner(target, map, &mut files);
    files.sort();
    files
}

fn collect_files_inner(dir: &Path, map: &HashMap<&str, &str>, out: &mut Vec<PathBuf>) {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) => {
            warn!("cannot read directory {}: {e}", dir.display());
            return;
        }
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name.starts_with('.')
                || name == "node_modules"
                || name == "__pycache__"
                || name == "target"
                || name == "vendor"
                || name == "venv"
                || name == ".git"
            {
                continue;
            }
            collect_files_inner(&path, map, out);
        } else if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            let dotted = format!(".{ext}");
            if map.contains_key(dotted.as_str()) {
                out.push(path);
            }
        }
    }
}

/// Run Pass 1 extraction on a set of file paths.
///
/// Dispatches each file to the appropriate regex-based extractor, collects all
/// nodes and edges, deduplicates, and runs cross-file import resolution for Python.
///
/// Files are processed in parallel using rayon for improved throughput on
/// multi-core machines.
pub fn extract(paths: &[PathBuf]) -> ExtractionResult {
    let results: Vec<ExtractionResult> = paths
        .par_iter()
        .filter_map(|path| {
            let lang = if let Some(l) = language_for_path(path) {
                l
            } else {
                debug!("skipping unsupported file: {}", path.display());
                return None;
            };

            let source = match std::fs::read(path) {
                Ok(s) => s,
                Err(e) => {
                    warn!("cannot read {}: {e}", path.display());
                    return None;
                }
            };

            debug!("extracting {} ({})", path.display(), lang);

            // Vue SFCs: isolate the <script> block so tree-sitter sees clean JS/TS.
            let (source, lang) = if path.extension().and_then(|e| e.to_str()) == Some("vue") {
                let (cleaned, detected_lang) = vue_extract_script(&source);
                (cleaned, detected_lang)
            } else {
                (source, lang)
            };

            let mut result = if let Some(ts_result) = treesitter::try_extract(path, &source, lang) {
                debug!("used tree-sitter for {} ({})", path.display(), lang);
                ts_result
            } else {
                let source_str = String::from_utf8_lossy(&source);
                ast_extract::extract_file(path, source_str.as_ref(), lang)
            };
            dedup::dedup_file(&mut result);

            // Bevy wiring lives in call arguments, so tree-sitter sees none of
            // it: a second pass adds schedules, sets and run conditions.
            if lang == "rust" {
                let wiring = bevy_ecs::extract_bevy_ecs(path, &source);
                result.nodes.extend(wiring.nodes);
                result.edges.extend(wiring.edges);
            }

            Some(result)
        })
        .collect();

    let mut combined = ExtractionResult::default();
    for r in results {
        combined.nodes.extend(r.nodes);
        combined.edges.extend(r.edges);
        combined.hyperedges.extend(r.hyperedges);
    }

    resolve_python_imports(&mut combined);

    resolve_cross_file_links(&mut combined);

    info!(
        "extraction complete: {} nodes, {} edges",
        combined.nodes.len(),
        combined.edges.len()
    );

    combined
}

/// Resolve Python `import` / `from ... import` edges to actual module/function
/// nodes discovered across files.
///
/// Also handles `from x import *` by expanding to all entities in module x.
fn resolve_python_imports(result: &mut ExtractionResult) {
    let label_to_ids: HashMap<String, Vec<(String, String)>> = {
        let mut map: HashMap<String, Vec<(String, String)>> = HashMap::new();
        for n in &result.nodes {
            map.entry(n.label.clone())
                .or_default()
                .push((n.id.clone(), n.source_file.clone()));
        }
        map
    };

    let id_to_label: HashMap<&str, &str> = result
        .nodes
        .iter()
        .map(|n| (n.id.as_str(), n.label.as_str()))
        .collect();

    let mut stem_to_entity_ids: HashMap<String, Vec<String>> = HashMap::new();
    let defined_targets: HashSet<String> = result
        .edges
        .iter()
        .filter(|e| e.relation == "defines")
        .map(|e| e.target.clone())
        .collect();
    for node in &result.nodes {
        if !defined_targets.contains(&node.id) {
            continue;
        }
        let stem = std::path::Path::new(&node.source_file)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        stem_to_entity_ids
            .entry(stem)
            .or_default()
            .push(node.id.clone());
    }

    let mut star_expansions: Vec<GraphEdge> = Vec::new();

    for edge in &mut result.edges {
        if edge.relation == "imports" {
            let import_label = id_to_label.get(edge.target.as_str()).copied().unwrap_or("");

            if import_label.contains('*') {
                // `from module import *` — expand to all entities in module
                let module_name = import_label.trim_end_matches(".*").trim_end_matches(" *");
                if let Some(entity_ids) = stem_to_entity_ids.get(module_name) {
                    for target_id in entity_ids {
                        star_expansions.push(GraphEdge {
                            source: edge.source.clone(),
                            target: target_id.clone(),
                            relation: "uses".to_string(),
                            confidence: Confidence::Inferred,
                            confidence_score: 0.7,
                            source_file: edge.source_file.clone(),
                            source_location: None,
                            weight: 0.7,
                            provenance: Some("cross-file:python-star-import".to_string()),
                            extra: Default::default(),
                            test_only: false,
                        });
                    }
                }
            } else if let Some(candidates) = label_to_ids.get(&edge.target) {
                let resolved = candidates
                    .iter()
                    .find(|(_, sf)| sf == &edge.source_file)
                    .or_else(|| candidates.first())
                    .map(|(id, _)| id.clone());
                if let Some(resolved_id) = resolved {
                    edge.target = resolved_id;
                    edge.confidence = graphify_core::confidence::Confidence::Extracted;
                }
            }
        }
    }

    if !star_expansions.is_empty() {
        debug!(
            "python star import expansion: created {} uses edges",
            star_expansions.len()
        );
        result.edges.extend(star_expansions);
    }
}

/// Resolve cross-file imports for JS/TS, Go, and Rust.
///
/// For each `imports` edge, tries to match the imported module name to a file
/// stem and then creates `uses` edges from entities in the importing file to
/// entities defined in the target module. This turns file-level import edges
/// into entity-level relationship edges.
fn resolve_cross_file_imports(result: &mut ExtractionResult) {
    let mut id_to_label: HashMap<String, String> = HashMap::new();
    let mut stem_to_entities: HashMap<String, Vec<(String, String, NodeType)>> = HashMap::new();
    let mut go_pkg_to_entities: HashMap<String, Vec<(String, String, NodeType)>> = HashMap::new();
    let mut source_file_to_stem: HashMap<String, String> = HashMap::new();
    let mut file_id_to_source: HashMap<String, String> = HashMap::new();

    let defined_entity_ids: HashSet<String> = result
        .edges
        .iter()
        .filter(|e| e.relation == "defines")
        .map(|e| e.target.clone())
        .collect();

    let mut source_file_entities: HashMap<String, Vec<String>> = HashMap::new();
    for edge in &result.edges {
        if edge.relation == "defines" {
            source_file_entities
                .entry(edge.source_file.clone())
                .or_default()
                .push(edge.target.clone());
        }
    }

    for node in &result.nodes {
        id_to_label.insert(node.id.clone(), node.label.clone());

        if node.node_type == NodeType::File {
            let stem = Path::new(&node.source_file)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            source_file_to_stem.insert(node.source_file.clone(), stem);
            file_id_to_source.insert(node.id.clone(), node.source_file.clone());
            continue;
        }

        if !defined_entity_ids.contains(&node.id) {
            continue;
        }

        let path = Path::new(&node.source_file);
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();

        stem_to_entities.entry(stem).or_default().push((
            node.label.clone(),
            node.id.clone(),
            node.node_type.clone(),
        ));

        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        if ext == "go"
            && let Some(dir) = path
                .parent()
                .and_then(|d| d.file_name())
                .and_then(|d| d.to_str())
        {
            go_pkg_to_entities
                .entry(dir.to_string())
                .or_default()
                .push((node.label.clone(), node.id.clone(), node.node_type.clone()));
        }
    }

    let mut new_edges: Vec<GraphEdge> = Vec::new();
    let mut seen = HashSet::new();

    for edge in &result.edges {
        if edge.relation != "imports" {
            continue;
        }

        let source_file = &edge.source_file;
        let ext = Path::new(source_file)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("");

        let import_label = match id_to_label.get(&edge.target) {
            Some(label) => label.as_str(),
            None => continue,
        };

        if import_label.is_empty() {
            continue;
        }

        let target_entities = match ext {
            "js" | "jsx" | "ts" | "tsx" | "vue" => {
                resolve_jsts_import(import_label, &stem_to_entities)
            }
            "go" => resolve_go_import(import_label, &stem_to_entities, &go_pkg_to_entities),
            "rs" => resolve_rust_import(import_label, &stem_to_entities),
            "java" => resolve_dot_import(import_label, &stem_to_entities),
            "cs" => resolve_dot_import(import_label, &stem_to_entities),
            "c" | "h" | "cpp" | "cc" | "cxx" | "hpp" => {
                resolve_c_include(import_label, &stem_to_entities)
            }
            "kt" | "kts" => {
                let cleaned = import_label.strip_prefix("import ").unwrap_or(import_label);
                resolve_dot_import(cleaned.trim(), &stem_to_entities)
            }
            "php" => {
                let cleaned = import_label.strip_prefix("use ").unwrap_or(import_label);
                resolve_backslash_import(cleaned.trim(), &stem_to_entities)
            }
            "dart" => resolve_dart_import(import_label, &stem_to_entities),
            "scala" => {
                let cleaned = import_label.strip_prefix("import ").unwrap_or(import_label);
                resolve_dot_import(cleaned.trim(), &stem_to_entities)
            }
            "swift" => {
                let cleaned = import_label.strip_prefix("import ").unwrap_or(import_label);
                resolve_dot_import(cleaned.trim(), &stem_to_entities)
            }
            _ => continue,
        };

        if target_entities.is_empty() {
            continue;
        }

        // Only an import that names its symbols can be resolved precisely;
        // matching every local entity against every imported label links
        // unrelated methods that happen to share a name. Rust always names
        // its symbols (`use path::{A, B}`), so it keeps the precise path only;
        // languages whose imports name a package keep the label heuristic.
        let names_symbols = edge
            .extra
            .get("imported_symbols")
            .and_then(|value| value.as_array());
        let label_heuristic = ext != "rs";
        const MAX_PACKAGE_EDGES: usize = 50;

        let local_entities = match source_file_entities.get(source_file) {
            Some(ids) => ids,
            None => continue,
        };

        let target_by_label: HashMap<&str, &String> = target_entities
            .iter()
            .filter_map(|(label, id, _)| {
                if label.is_empty() {
                    None
                } else {
                    Some((label.as_str(), id))
                }
            })
            .collect();

        for local_id in local_entities {
            let local_label = match id_to_label.get(local_id) {
                Some(label) => label,
                None => continue,
            };

            if label_heuristic
                && let Some(&target_id) = target_by_label.get(local_label.as_str())
            {
                if local_id == target_id {
                    continue;
                }
                let key = (local_id.clone(), target_id.clone());
                if seen.contains(&key) {
                    continue;
                }
                seen.insert(key);
                new_edges.push(GraphEdge {
                    source: local_id.clone(),
                    target: target_id.clone(),
                    relation: "uses".to_string(),
                    confidence: Confidence::Inferred,
                    confidence_score: 0.8,
                    source_file: source_file.clone(),
                    source_location: None,
                    weight: 0.8,
                    provenance: Some("cross-file:import-resolve".to_string()),
                    extra: Default::default(),
                    test_only: false,
                });
                continue;
            }

            let Some(symbols) = names_symbols else {
                if label_heuristic {
                    for (_, target_id, _) in target_entities.iter().take(MAX_PACKAGE_EDGES) {
                        if local_id == target_id {
                            continue;
                        }
                        let key = (local_id.clone(), target_id.clone());
                        if !seen.insert(key) {
                            continue;
                        }
                        new_edges.push(GraphEdge {
                            source: local_id.clone(),
                            target: target_id.clone(),
                            relation: "uses".to_string(),
                            confidence: Confidence::Inferred,
                            confidence_score: 0.8,
                            source_file: source_file.clone(),
                            source_location: None,
                            weight: 0.8,
                            provenance: Some("cross-file:import-resolve:package".to_string()),
                            extra: HashMap::new(),
                            test_only: false,
                        });
                    }
                }
                continue;
            };
            if !label_heuristic {
                continue;
            }
            for sym in symbols {
                let sym_str = sym.as_str().unwrap_or("");
                for (lbl, target_id, _nt) in &target_entities {
                    if lbl == sym_str {
                        if local_id == target_id {
                            continue;
                        }
                        let key = (local_id.clone(), target_id.clone());
                        if seen.contains(&key) {
                            continue;
                        }
                        seen.insert(key);
                        new_edges.push(GraphEdge {
                            source: local_id.clone(),
                            target: target_id.clone(),
                            relation: "uses".to_string(),
                            confidence: Confidence::Inferred,
                            confidence_score: 0.85,
                            source_file: source_file.clone(),
                            source_location: None,
                            weight: 0.85,
                            provenance: Some("cross-file:import-resolve".to_string()),
                            extra: HashMap::new(),
                            test_only: false,
                        });
                    }
                }
            }
        }
    }

    if !new_edges.is_empty() {
        debug!(
            "cross-file import resolution: created {} inferred uses edges",
            new_edges.len()
        );
    }

    result.edges.extend(new_edges);
}

/// Resolve the cross-file relationships of a merged extraction result.
///
/// Call this once on the result of every file: the import, symbol and call
/// resolvers all need the whole workspace in front of them. Extracting file by
/// file and merging afterwards is fine as long as this runs on the merge.
pub fn resolve_cross_file_links(result: &mut ExtractionResult) {
    resolve_cross_file_imports(result);
    resolve_cross_file_symbols(result);
    resolve_cross_file_calls(result);
}

/// Resolve `imports` edges into entity-level `uses` edges by symbol name.
///
/// An import label names either a module path or the symbols it brings in. A
/// symbol the workspace defines exactly once is linked from the importing file,
/// which is what turns a pile of per-file graphs into one code graph. When the
/// name is defined several times, the imported module path decides.
fn resolve_cross_file_symbols(result: &mut ExtractionResult) {
    let mut by_label: HashMap<String, Vec<(String, String)>> = HashMap::new();
    let mut by_module: HashMap<String, Vec<(String, String, String)>> = HashMap::new();
    let mut id_to_label: HashMap<String, String> = HashMap::new();
    let mut id_to_file: HashMap<String, String> = HashMap::new();

    for node in &result.nodes {
        id_to_label.insert(node.id.clone(), node.label.clone());
        id_to_file.insert(node.id.clone(), node.source_file.clone());
        if !is_symbol(node) {
            continue;
        }
        let name = symbol_name(&node.label);
        if name.len() >= 3 {
            by_label
                .entry(name.clone())
                .or_default()
                .push((node.id.clone(), node.source_file.clone()));
        }
        for key in module_keys(&node.source_file) {
            by_module.entry(key).or_default().push((
                node.id.clone(),
                name.clone(),
                node.source_file.clone(),
            ));
        }
    }

    let mut new_edges: Vec<GraphEdge> = Vec::new();
    let mut seen: HashSet<(String, String)> = HashSet::new();

    for edge in &result.edges {
        if edge.relation != "imports" {
            continue;
        }
        let Some(import_label) = id_to_label.get(&edge.target) else {
            continue;
        };
        let importing_file = &edge.source_file;
        for target_id in resolve_import_symbols(import_label, &by_label, &by_module) {
            if id_to_file.get(&target_id) == Some(importing_file) {
                continue;
            }
            let key = (edge.source.clone(), target_id.clone());
            if !seen.insert(key) {
                continue;
            }
            new_edges.push(GraphEdge {
                source: edge.source.clone(),
                target: target_id,
                relation: "uses".to_string(),
                confidence: Confidence::Inferred,
                confidence_score: 0.75,
                source_file: importing_file.clone(),
                source_location: None,
                weight: 0.75,
                provenance: Some("cross-file:symbol-resolve".to_string()),
                extra: HashMap::new(),
                test_only: false,
            });
        }
    }

    if !new_edges.is_empty() {
        debug!(
            "cross-file symbol resolution: created {} inferred uses edges",
            new_edges.len()
        );
    }
    result.edges.extend(new_edges);
}

/// True for nodes a file can import: types, functions, constants.
fn is_symbol(node: &GraphNode) -> bool {
    matches!(
        node.node_type,
        NodeType::Function
            | NodeType::Method
            | NodeType::Struct
            | NodeType::Enum
            | NodeType::Trait
            | NodeType::Interface
            | NodeType::Class
            | NodeType::Constant
    )
}

/// Symbol name as written in an import list: label without its call parens.
fn symbol_name(label: &str) -> String {
    label
        .trim_end_matches("()")
        .trim_start_matches('.')
        .to_string()
}

/// Rust module paths a source file answers to, longest first.
fn module_keys(source_file: &str) -> Vec<String> {
    let parts: Vec<&str> = source_file.split('/').collect();
    let start = parts
        .iter()
        .rposition(|part| *part == "src")
        .map_or(0, |index| index + 1);
    let mut dirs: Vec<&str> = parts[start..parts.len().saturating_sub(1)].to_vec();
    let stem = parts
        .last()
        .map(|file| file.split('.').next().unwrap_or(""))
        .unwrap_or("");
    let is_root_file = matches!(stem, "mod" | "lib" | "main");

    let mut keys: Vec<String> = Vec::new();
    if !dirs.is_empty() {
        keys.push(dirs.join("::"));
    }
    if !is_root_file {
        let file_key = if dirs.is_empty() {
            stem.to_string()
        } else {
            format!("{}::{stem}", dirs.join("::"))
        };
        keys.push(file_key);
        dirs.push(stem);
    }
    for index in 1..dirs.len() {
        keys.push(dirs[index..].join("::"));
    }
    keys
}

/// Resolve one import label to the symbol ids it names.
fn resolve_import_symbols(
    import_label: &str,
    by_label: &HashMap<String, Vec<(String, String)>>,
    by_module: &HashMap<String, Vec<(String, String, String)>>,
) -> Vec<String> {
    let (module_segments, names) = split_import(import_label);
    let mut resolved: Vec<String> = Vec::new();

    for name in &names {
        let from_module = resolve_in_module(&module_segments, name, by_module);
        if !from_module.is_empty() {
            resolved.extend(from_module);
            continue;
        }
        if let Some(candidates) = by_label.get(name) {
            let same_file = candidates
                .iter()
                .all(|(_, file)| *file == candidates[0].1);
            if candidates.len() == 1 || same_file {
                resolved.extend(candidates.iter().map(|(id, _)| id.clone()));
            }
        }
    }
    resolved.truncate(8);
    resolved
}

/// Import path split into its module part and the names it brings in.
fn split_import(import_label: &str) -> (Vec<String>, Vec<String>) {
    let label = import_label
        .trim()
        .trim_start_matches("pub(crate) ")
        .trim_start_matches("pub ")
        .trim_start_matches("use ")
        .trim_start_matches("pub use ")
        .trim();
    let label = label.split(" as ").next().unwrap_or(label);

    let (base, names) = match label.find('{') {
        Some(index) => {
            let base = label[..index].trim_end_matches("::").trim_end_matches(':');
            let inner = label[index..]
                .trim_start_matches('{')
                .trim_end_matches('}')
                .trim_end_matches(';');
            let names = inner
                .split(',')
                .map(str::trim)
                .filter(|name| !name.is_empty() && *name != "self" && *name != "*")
                .map(|name| name.split(" as ").next().unwrap_or(name).trim().to_string())
                .collect();
            (base.to_string(), names)
        }
        None => {
            let cleaned = label.trim_end_matches(';').trim();
            let mut segments: Vec<&str> = cleaned.split("::").collect();
            let name = segments.pop().unwrap_or("").trim().to_string();
            (segments.join("::"), vec![name])
        }
    };

    let module: Vec<String> = base
        .split("::")
        .map(str::trim)
        .filter(|segment| !segment.is_empty())
        .filter(|segment| !matches!(*segment, "crate" | "self" | "super"))
        .map(str::to_string)
        .collect();
    let names = names
        .into_iter()
        .filter(|name| name.len() >= 3 && !is_common_name(name))
        .collect();
    (module, names)
}

/// Symbols defined by `name` in the module the import path points at.
fn resolve_in_module(
    module_segments: &[String],
    name: &str,
    by_module: &HashMap<String, Vec<(String, String, String)>>,
) -> Vec<String> {
    for start in 0..module_segments.len() {
        let key = module_segments[start..].join("::");
        if let Some(entities) = by_module.get(&key) {
            let found: Vec<String> = entities
                .iter()
                .filter(|(_, label, _)| label == name)
                .map(|(id, _, _)| id.clone())
                .collect();
            if !found.is_empty() {
                return found;
            }
        }
    }
    Vec::new()
}

/// Names every Rust file imports, where a match says nothing about intent.
fn is_common_name(name: &str) -> bool {
    const COMMON: &[&str] = &[
        "self", "super", "crate", "new", "default", "from", "into", "try_from", "try_into",
        "clone", "copy", "drop", "fmt", "hash", "eq", "cmp", "iter", "next", "len", "is_empty",
        "insert", "remove", "push", "pop", "get", "set", "String", "Vec", "Option", "Result",
        "Box", "Arc", "Rc", "Cell", "RefCell", "Mutex", "RwLock", "HashMap", "HashSet",
        "BTreeMap", "BTreeSet", "VecDeque", "Path", "PathBuf", "Duration", "Instant", "Error",
        "Iterator", "IntoIterator", "Clone", "Debug", "Display", "PartialEq", "Eq", "Hash",
        "Ord", "PartialOrd", "Send", "Sync", "Default", "Fn", "FnMut", "FnOnce", "Some", "None",
        "Ok", "Err", "True", "False", "Any", "TypeId", "Cow", "OsStr", "OsString",
    ];
    COMMON.contains(&name)
}

/// Derive cross-file "calls" edges from "uses" edges created by import resolution.
fn resolve_cross_file_calls(result: &mut ExtractionResult) {
    let callable_ids: HashSet<String> = result
        .nodes
        .iter()
        .filter(|n| matches!(n.node_type, NodeType::Function | NodeType::Method))
        .map(|n| n.id.clone())
        .collect();

    let existing_calls: HashSet<(String, String)> = result
        .edges
        .iter()
        .filter(|e| e.relation == "calls")
        .map(|e| (e.source.clone(), e.target.clone()))
        .collect();

    let uses_edges: Vec<(String, String, String)> = result
        .edges
        .iter()
        .filter(|e| e.relation == "uses" && callable_ids.contains(&e.source))
        .map(|e| (e.source.clone(), e.target.clone(), e.source_file.clone()))
        .collect();

    let mut new_edges: Vec<GraphEdge> = Vec::new();

    for (source, target, source_file) in uses_edges {
        let key = (source.clone(), target.clone());
        if existing_calls.contains(&key) {
            continue;
        }
        new_edges.push(GraphEdge {
            source,
            target,
            relation: "calls".to_string(),
            confidence: Confidence::Inferred,
            confidence_score: 0.5,
            source_file,
            source_location: None,
            weight: 0.5,
            provenance: Some("cross-file:call-resolve".to_string()),
            extra: HashMap::new(),
            test_only: false,
        });
    }

    if !new_edges.is_empty() {
        debug!(
            "cross-file call resolution: created {} inferred calls edges",
            new_edges.len()
        );
    }

    result.edges.extend(new_edges);
}

/// Resolve a JS/TS import label to target entities.
///
/// Import labels can be:
/// - `"module/ExportedName"` (named import from module)
/// - `"DefaultName"` (default import, label is the local binding name)
/// - `"./relative/path"` module path
///
/// Handles aliased imports (`X as Y`), barrel exports (index files),
/// and re-exports (`export { } from`).
fn resolve_jsts_import<'a>(
    import_label: &str,
    stem_to_entities: &'a HashMap<String, Vec<(String, String, NodeType)>>,
) -> Vec<&'a (String, String, NodeType)> {
    let label = import_label.split(" as ").next().unwrap_or(import_label);

    let parts: Vec<&str> = label.split('/').collect();

    if parts.len() >= 2 {
        let module_stem = parts[0].trim_start_matches('.');
        if let Some(entities) = stem_to_entities.get(module_stem) {
            return entities.iter().collect();
        }
    }

    if let Some(last) = parts.last() {
        let stem = last.trim_start_matches('.');
        if let Some(entities) = stem_to_entities.get(stem) {
            return entities.iter().collect();
        }
    }

    let simple = label.trim_start_matches("./").trim_start_matches("../");
    if let Some(entities) = stem_to_entities.get(simple) {
        return entities.iter().collect();
    }

    if let Some(entities) = stem_to_entities.get("index")
        && (label.contains('/') || label.starts_with('.'))
    {
        return entities.iter().collect();
    }

    Vec::new()
}

/// Resolve a Go import to target entities.
///
/// Go import labels are like `"fmt"`, `"net/http"`, or `"myproject/pkg/utils"`.
/// Handles dot imports (`import . "pkg"`), blank imports (`import _ "pkg"`),
/// and aliased imports (`import alias "pkg"`).
fn resolve_go_import<'a>(
    import_label: &str,
    stem_to_entities: &'a HashMap<String, Vec<(String, String, NodeType)>>,
    go_pkg_to_entities: &'a HashMap<String, Vec<(String, String, NodeType)>>,
) -> Vec<&'a (String, String, NodeType)> {
    let label = import_label
        .trim_start_matches(". ")
        .trim_start_matches("_ ");
    let label = if label.contains('"') {
        label.split('"').nth(1).unwrap_or(label)
    } else {
        label
    };

    let pkg_name = label.rsplit('/').next().unwrap_or(label);

    if let Some(entities) = go_pkg_to_entities.get(pkg_name) {
        return entities.iter().collect();
    }

    if let Some(entities) = stem_to_entities.get(pkg_name) {
        return entities.iter().collect();
    }

    Vec::new()
}

/// Resolve a Rust `use` import to target entities.
///
/// Handles `pub use` re-exports, glob imports (`use foo::*`),
/// and specific type imports (`use crate::model::Config`).
fn resolve_rust_import<'a>(
    import_label: &str,
    stem_to_entities: &'a HashMap<String, Vec<(String, String, NodeType)>>,
) -> Vec<&'a (String, String, NodeType)> {
    let label = import_label
        .strip_prefix("pub use ")
        .unwrap_or(import_label);
    let segments: Vec<&str> = label.split("::").collect();

    if segments.last() == Some(&"*") && segments.len() >= 2 {
        let module = segments[segments.len() - 2];
        if let Some(entities) = stem_to_entities.get(module) {
            return entities.iter().collect();
        }
    }

    if let Some(last) = segments.last()
        && *last != "*"
        && let Some(entities) = stem_to_entities.get(*last)
    {
        return entities.iter().collect();
    }

    if segments.len() >= 2 {
        let module = segments[segments.len() - 2];
        if let Some(entities) = stem_to_entities.get(module) {
            let last = segments.last().unwrap();
            let filtered: Vec<_> = entities.iter().filter(|(lbl, _, _)| lbl == last).collect();
            if !filtered.is_empty() {
                return filtered;
            }
            return entities.iter().collect();
        }
    }

    Vec::new()
}

/// Resolve a dot-separated import (Java, C#, Kotlin, Scala, Swift).
///
/// Import labels like `"java.util.List"` or `"System.Collections.Generic"`.
/// Handles aliased imports (`using X = Y`), static imports (`import static`).
fn resolve_dot_import<'a>(
    import_label: &str,
    stem_to_entities: &'a HashMap<String, Vec<(String, String, NodeType)>>,
) -> Vec<&'a (String, String, NodeType)> {
    let label = import_label.strip_prefix("static ").unwrap_or(import_label);
    let label = if let Some(idx) = label.find(" = ") {
        label[idx + 3..].trim()
    } else {
        label
    };

    let segments: Vec<&str> = label.split('.').collect();

    if let Some(last) = segments.last()
        && let Some(entities) = stem_to_entities.get(*last)
    {
        return entities.iter().collect();
    }

    if segments.len() >= 2 {
        let module = segments[segments.len() - 2];
        if let Some(entities) = stem_to_entities.get(module) {
            let last = segments.last().unwrap();
            let filtered: Vec<_> = entities.iter().filter(|(lbl, _, _)| lbl == last).collect();
            if !filtered.is_empty() {
                return filtered;
            }
            return entities.iter().collect();
        }
    }

    Vec::new()
}

/// Resolve a C/C++ `#include` to target entities.
///
/// Include labels are like `"stdio.h"` or `"myheader.h"`.
/// Strips the extension and matches the stem to file entities.
fn resolve_c_include<'a>(
    import_label: &str,
    stem_to_entities: &'a HashMap<String, Vec<(String, String, NodeType)>>,
) -> Vec<&'a (String, String, NodeType)> {
    let label = import_label
        .trim_start_matches('<')
        .trim_end_matches('>')
        .trim_start_matches('"')
        .trim_end_matches('"');

    let stem = std::path::Path::new(label)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(label);

    if let Some(entities) = stem_to_entities.get(stem) {
        return entities.iter().collect();
    }

    Vec::new()
}

/// Resolve a PHP backslash-separated import.
///
/// Labels like `"App\Models\User"` → try "User" as stem, then "Models".
fn resolve_backslash_import<'a>(
    import_label: &str,
    stem_to_entities: &'a HashMap<String, Vec<(String, String, NodeType)>>,
) -> Vec<&'a (String, String, NodeType)> {
    let segments: Vec<&str> = import_label.split('\\').collect();

    if let Some(last) = segments.last()
        && let Some(entities) = stem_to_entities.get(*last)
    {
        return entities.iter().collect();
    }

    if segments.len() >= 2 {
        let module = segments[segments.len() - 2];
        if let Some(entities) = stem_to_entities.get(module) {
            return entities.iter().collect();
        }
    }

    Vec::new()
}

/// Resolve a Dart import.
///
/// Labels like `"import 'package:foo/bar.dart'"` or `"import 'bar.dart'"`.
/// Extracts the file stem from the path.
fn resolve_dart_import<'a>(
    import_label: &str,
    stem_to_entities: &'a HashMap<String, Vec<(String, String, NodeType)>>,
) -> Vec<&'a (String, String, NodeType)> {
    let mut label = import_label;

    if let Some(stripped) = label.strip_prefix("import ") {
        label = stripped;
    } else if let Some(stripped) = label.strip_prefix("export ") {
        label = stripped;
    } else if let Some(stripped) = label.strip_prefix("part ") {
        label = stripped;
    }

    let path_and_alias = label;
    let path_part = if let Some(idx) = path_and_alias.find(" as ") {
        &path_and_alias[..idx]
    } else {
        path_and_alias
    };

    let path_deferred = path_part;
    let path_no_deferred = if let Some(idx) = path_deferred.find(" deferred") {
        &path_deferred[..idx]
    } else {
        path_deferred
    };

    let quoted = path_no_deferred.trim();
    let unquoted = quoted
        .trim_matches('\'') // Single quote character
        .trim_matches('"');

    let normalized = if unquoted.contains("../") {
        let last_segment = unquoted.rsplit('/').next().unwrap_or(unquoted);
        last_segment.strip_suffix(".dart").unwrap_or(last_segment)
    } else {
        let path_part = unquoted.strip_prefix("package:").unwrap_or(unquoted);

        let last_segment = path_part.rsplit('/').next().unwrap_or(path_part);

        last_segment.strip_suffix(".dart").unwrap_or(last_segment)
    };

    if let Some(entities) = stem_to_entities.get(normalized) {
        return entities.iter().collect();
    }

    Vec::new()
}

/// Extract the `<script>` block from a Vue SFC, blanking everything outside it.
///
/// Newlines are preserved throughout so line numbers in extracted nodes remain
/// accurate. Returns the cleaned source and the detected language
/// (`"typescript"` when the script tag carries `lang="ts"` or `lang='ts'`,
/// `"javascript"` otherwise). Falls back to the original source if no script
/// block is found.
fn vue_extract_script(source: &[u8]) -> (Vec<u8>, &'static str) {
    fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        haystack.windows(needle.len()).position(|w| w == needle)
    }

    let Some(tag_start) = find_bytes(source, b"<script") else {
        return (source.to_vec(), "javascript");
    };
    let Some(tag_end_rel) = find_bytes(&source[tag_start..], b">") else {
        return (source.to_vec(), "javascript");
    };
    let tag_end = tag_start + tag_end_rel;
    let tag_attrs = &source[tag_start..=tag_end];
    let lang = if find_bytes(tag_attrs, b"lang=\"ts\"").is_some()
        || find_bytes(tag_attrs, b"lang='ts'").is_some()
    {
        "typescript"
    } else {
        "javascript"
    };

    let content_start = tag_end + 1;
    let Some(close_rel) = find_bytes(&source[content_start..], b"</script>") else {
        return (source.to_vec(), lang);
    };
    let content_end = content_start + close_rel;

    let mut cleaned = source.to_vec();
    for b in &mut cleaned[..content_start] {
        if *b != b'\n' {
            *b = b' ';
        }
    }
    for b in &mut cleaned[content_end..] {
        if *b != b'\n' {
            *b = b' ';
        }
    }
    (cleaned, lang)
}

#[cfg(test)]
mod tests;
