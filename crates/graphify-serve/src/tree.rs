//! Textual arborescence of the indexed repository.
//!
//! Renders every directory and subdirectory carried by the graph's
//! `source_file` paths, with the symbol and file counts per level, sized to
//! fit one prompt.

use std::collections::BTreeMap;

use graphify_core::graph::KnowledgeGraph;

/// How much of the repository the arborescence shows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeOptions {
    /// Only paths under this prefix are rendered; empty renders everything.
    pub root: String,
    /// Deepest directory level rendered; deeper directories keep one aggregate line.
    pub max_depth: usize,
    /// Whether files and their symbol counts are listed.
    pub include_files: bool,
    /// Answer budget; four characters count for one token.
    pub budget: usize,
}

impl Default for TreeOptions {
    fn default() -> Self {
        Self {
            root: String::new(),
            max_depth: 8,
            include_files: true,
            budget: 4000,
        }
    }
}

#[derive(Debug, Default)]
struct Directory {
    symbols: usize,
    directories: BTreeMap<String, Directory>,
    files: BTreeMap<String, usize>,
}

impl Directory {
    fn insert(&mut self, parts: &[&str], symbols: usize) {
        match parts {
            [] => self.symbols += symbols,
            [last] => *self.files.entry((*last).to_string()).or_default() += symbols,
            [head, rest @ ..] => self
                .directories
                .entry((*head).to_string())
                .or_default()
                .insert(rest, symbols),
        }
    }

    fn total_symbols(&self) -> usize {
        self.symbols
            + self.files.values().sum::<usize>()
            + self
                .directories
                .values()
                .map(Directory::total_symbols)
                .sum::<usize>()
    }

    fn total_files(&self) -> usize {
        self.files.len()
            + self
                .directories
                .values()
                .map(Directory::total_files)
                .sum::<usize>()
    }
}

fn relative_path<'a>(path: &'a str, root: &str) -> Option<&'a str> {
    if root.is_empty() {
        return Some(path.strip_prefix('/').unwrap_or(path));
    }
    path.strip_prefix(root)?.strip_prefix('/')
}

fn counts(symbols: usize, files: usize) -> String {
    let symbol = if symbols <= 1 { "symbole" } else { "symboles" };
    let file = if files <= 1 { "fichier" } else { "fichiers" };
    format!("{symbols} {symbol}, {files} {file}")
}

fn render(
    directory: &Directory,
    level: usize,
    options: &TreeOptions,
    prefix: &str,
    output: &mut String,
    budget: usize,
) {
    let folders: Vec<(&String, &Directory)> = directory.directories.iter().collect();
    let files: Vec<(&String, &usize)> = if options.include_files {
        directory.files.iter().collect()
    } else {
        Vec::new()
    };
    let entries = folders.len() + files.len();
    let mut rank = 0usize;

    for (name, child) in folders {
        rank += 1;
        let last = rank == entries;
        let branch = if last { "└── " } else { "├── " };
        output.push_str(&format!(
            "{prefix}{branch}{name}/ ({})\n",
            counts(child.total_symbols(), child.total_files())
        ));
        if output.len() >= budget {
            output.push_str("... (budget atteint, arborescence tronquee)\n");
            return;
        }
        if level < options.max_depth {
            let next = format!("{prefix}{}", if last { "    " } else { "│   " });
            render(child, level + 1, options, &next, output, budget);
            if output.len() >= budget {
                return;
            }
        }
    }

    for (name, symbols) in files {
        rank += 1;
        let last = rank == entries;
        let branch = if last { "└── " } else { "├── " };
        let suffix = if *symbols <= 1 { "symbole" } else { "symboles" };
        output.push_str(&format!("{prefix}{branch}{name} ({symbols} {suffix})\n"));
        if output.len() >= budget {
            output.push_str("... (budget atteint, arborescence tronquee)\n");
            return;
        }
    }
}

/// Render the textual arborescence of the graph's indexed files.
///
/// Each directory carries its aggregate symbol and file counts, so a whole
/// crate layout reads in one prompt. `root` restricts the render to one
/// subtree, `max_depth` collapses the deep levels into aggregate lines and
/// `budget` stops the render with an explicit truncation notice.
pub fn tree_text(graph: &KnowledgeGraph, options: &TreeOptions) -> String {
    let root = options.root.trim_matches('/');
    let mut directory = Directory::default();
    for node in graph.nodes() {
        let path = node.source_file.replace('\\', "/");
        let Some(relative) = relative_path(&path, root) else {
            continue;
        };
        let parts: Vec<&str> = relative
            .split('/')
            .filter(|part| !part.is_empty())
            .collect();
        if parts.is_empty() {
            continue;
        }
        directory.insert(&parts, 1);
    }

    if directory.total_files() == 0 {
        return format!("Aucun fichier indexe sous « {root} ».\n");
    }

    let budget = options.budget.max(200) * 4;
    let label = if root.is_empty() { "." } else { root };
    let mut output = String::with_capacity(budget.min(256 * 1024));
    output.push_str(&format!(
        "{label}/ ({})\n",
        counts(directory.total_symbols(), directory.total_files())
    ));
    render(&directory, 1, options, "", &mut output, budget);
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use graphify_core::graph::KnowledgeGraph;
    use graphify_core::model::{GraphNode, NodeType};

    fn node(id: &str, source_file: &str) -> GraphNode {
        GraphNode {
            id: id.into(),
            label: id.into(),
            source_file: source_file.into(),
            source_location: None,
            node_type: NodeType::Function,
            community: None,
            extra: Default::default(),
            test_only: false,
        }
    }

    fn graph() -> KnowledgeGraph {
        let mut graph = KnowledgeGraph::new();
        for (id, file) in [
            ("a", "crates/genesia/src/App/mod.rs"),
            ("b", "crates/genesia/src/App/mod.rs"),
            ("c", "crates/genesia/src/main.rs"),
            ("d", "crates/jeu/genesia-rendu/src/lib.rs"),
            ("e", "docs/plans/nanite.md"),
        ] {
            graph.add_node(node(id, file)).unwrap();
        }
        graph
    }

    #[test]
    fn renders_every_directory_with_counts() {
        let text = tree_text(&graph(), &TreeOptions::default());
        assert!(
            text.starts_with("./ (5 symboles, 4 fichiers)"),
            "root header, got:\n{text}"
        );
        assert!(text.contains("crates/ (4 symboles, 3 fichiers)"), "{text}");
        assert!(text.contains("genesia/ (3 symboles, 2 fichiers)"), "{text}");
        assert!(text.contains("App/ (2 symboles, 1 fichier)"), "{text}");
        assert!(text.contains("mod.rs (2 symboles)"), "{text}");
        assert!(text.contains("main.rs (1 symbole)"), "{text}");
        assert!(text.contains("jeu/ (1 symbole, 1 fichier)"), "{text}");
        assert!(text.contains("docs/ (1 symbole, 1 fichier)"), "{text}");
    }

    #[test]
    fn root_option_restricts_the_render() {
        let options = TreeOptions {
            root: "crates/jeu/".into(),
            ..TreeOptions::default()
        };
        let text = tree_text(&graph(), &options);
        assert!(
            text.starts_with("crates/jeu/ (1 symbole, 1 fichier)"),
            "{text}"
        );
        assert!(text.contains("genesia-rendu/"), "{text}");
        assert!(!text.contains("genesia/src"), "{text}");
    }

    #[test]
    fn depth_limit_collapses_deep_levels() {
        let options = TreeOptions {
            max_depth: 1,
            ..TreeOptions::default()
        };
        let text = tree_text(&graph(), &options);
        assert!(text.contains("crates/ (4 symboles, 3 fichiers)"), "{text}");
        assert!(!text.contains("genesia/"), "{text}");
    }

    #[test]
    fn folders_only_hides_the_files() {
        let options = TreeOptions {
            include_files: false,
            ..TreeOptions::default()
        };
        let text = tree_text(&graph(), &options);
        assert!(!text.contains("mod.rs"), "{text}");
        assert!(text.contains("App/"), "{text}");
    }

    #[test]
    fn empty_root_reports_the_miss() {
        let options = TreeOptions {
            root: "nulle/part".into(),
            ..TreeOptions::default()
        };
        let text = tree_text(&graph(), &options);
        assert!(text.contains("Aucun fichier indexe"), "{text}");
    }

    #[test]
    fn a_tiny_budget_truncates_explicitly() {
        let options = TreeOptions {
            budget: 200,
            ..TreeOptions::default()
        };
        let mut graph = KnowledgeGraph::new();
        for index in 0..200 {
            let file = format!("crates/c{index:03}/src/module{index:03}.rs");
            graph.add_node(node(&format!("n{index}"), &file)).unwrap();
        }
        let text = tree_text(&graph, &options);
        assert!(text.contains("budget atteint"), "{text}");
        assert!(text.len() <= 200 * 4 + 200, "{} chars", text.len());
    }
}
