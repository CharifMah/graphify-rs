//! In-memory inverted index for fast node lookup.
//!
//! Provides [`SearchIndex`] which tokenizes node labels, ids, and source files
//! into an inverted index for sub-linear search across the knowledge graph.

use std::collections::HashMap;

use graphify_core::graph::KnowledgeGraph;
use graphify_core::model::{GraphNode, NodeType};

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

/// Split `input` on camelCase boundaries, `_`, `.`, `::`, `/`, `\`, `-`, and
/// whitespace. Returns all-lowercase, non-empty tokens.
///
/// # Examples (implicit, tested below)
/// * `"camelCase"` -> `["camel", "case"]`
/// * `"foo_bar.baz"` -> `["foo", "bar", "baz"]`
/// * `"std::collections::HashMap"` -> `["std", "collections", "hash", "map"]`
/// * `"src/main/mod.rs"` -> `["src", "main", "mod", "rs"]`
pub fn tokenize(input: &str) -> Vec<String> {
    // Phase 1: split on explicit delimiters.
    let raw: Vec<&str> = input
        .split(&['_', '.', ':', '/', '\\', '-'][..])
        .flat_map(|s| s.split_whitespace())
        .collect();

    // Phase 2: split each piece on camelCase boundaries.
    let mut tokens: Vec<String> = Vec::new();
    for piece in &raw {
        if piece.is_empty() {
            continue;
        }
        // Walk characters; start a new segment on lowercase→uppercase transition.
        let mut segment = String::new();
        for ch in piece.chars() {
            if ch.is_uppercase()
                && !segment.is_empty()
                && !segment.chars().last().unwrap().is_uppercase()
            {
                tokens.push(segment.to_lowercase());
                segment.clear();
            }
            segment.push(ch);
        }
        if !segment.is_empty() {
            tokens.push(segment.to_lowercase());
        }
    }
    tokens
}

// ---------------------------------------------------------------------------
// SearchIndex
// ---------------------------------------------------------------------------

/// In-memory inverted index mapping tokens to weighted `(node_id, weight)` pairs.
///
/// Built from a [`KnowledgeGraph`] via [`SearchIndex::build`]. Each node contributes
/// tokens from its **label**, **id**, and **source_file**, each with a different base
/// weight plus a degree-based boost, scaled by a node-type factor so that symbols
/// outrank imports and modules.
pub struct SearchIndex {
    /// token -> [(node_id, weight)]
    index: HashMap<String, Vec<(String, f64)>>,
    /// token -> number of distinct nodes carrying it
    doc_freq: HashMap<String, usize>,
    /// token -> stemmed token
    stems: HashMap<String, String>,
    /// node_id -> label segments and compact form, for the name bonuses
    names: HashMap<String, NameInfo>,
    node_count: usize,
}

/// A node label prepared for name matching: its camelCase/snake_case segments
/// and its alphanumeric compact form, so `CullMeshes()`, `cull_meshes` and
/// `cullmeshes` compare equal.
struct NameInfo {
    segments: Vec<String>,
    compact: String,
}

impl NameInfo {
    fn new(label: &str) -> Self {
        Self {
            segments: tokenize(label),
            compact: compact(label),
        }
    }

    /// The label *is* the term once case, separators and call parentheses drop.
    fn matches_exactly(&self, term: &str) -> bool {
        let term = compact(term);
        term.len() >= 3 && self.compact == term
    }

    /// The label carries the term as a camelCase or snake_case word, or as a
    /// compact run inside one of its words.
    fn contains_term(&self, term: &str) -> bool {
        if term.len() < 3 {
            return false;
        }
        if self.segments.iter().any(|segment| segment == term) {
            return true;
        }
        let term = compact(term);
        term.len() >= 4 && self.compact.contains(&term)
    }
}

/// Keep letters and digits only, lowercased.
fn compact(text: &str) -> String {
    text.chars()
        .filter(|ch| ch.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// A symbol named exactly like the query outranks everything that only shares
/// its words, including a hub with far more edges.
const EXACT_NAME_BONUS: f64 = 8.0;
/// A symbol carrying the query term inside its camelCase or snake_case name
/// outranks a node that merely mentions it in a sentence-like label.
const CONTAINED_NAME_BONUS: f64 = 3.0;

impl SearchIndex {
    /// Build the inverted index from a knowledge graph.
    ///
    /// Token weights:
    /// - Label token: `(2.0 + ln_1p(degree) * 0.1) * type_factor`
    /// - Id token:    `(1.0 + ln_1p(degree) * 0.1) * type_factor`
    /// - Source file token: `(0.5 + ln_1p(degree) * 0.1) * type_factor`
    ///
    /// Note: the same token from multiple fields (label + id) stacks additively,
    /// rewarding nodes whose token appears in multiple fields.
    pub fn build(graph: &KnowledgeGraph) -> Self {
        let mut index: HashMap<String, Vec<(String, f64)>> = HashMap::new();
        let mut names: HashMap<String, NameInfo> = HashMap::new();

        for node_id in graph.node_ids() {
            let Some(node) = graph.get_node(&node_id) else {
                continue;
            };
            let degree_boost = (graph.degree(&node_id) as f64).ln_1p() * 0.1;
            let factor = type_factor(node);

            let mut insert = |text: &str, base: f64| {
                for tok in tokenize(text) {
                    let weight = (base + degree_boost) * factor;
                    index
                        .entry(tok)
                        .or_default()
                        .push((node_id.clone(), weight));
                }
            };

            insert(&node.label, 2.0);
            insert(&node.id, 1.0);
            insert(&node.source_file, 0.5);
            names.insert(node_id.clone(), NameInfo::new(&node.label));
        }

        let mut doc_freq: HashMap<String, usize> = HashMap::with_capacity(index.len());
        for (token, entries) in &index {
            let mut ids: Vec<&str> = entries.iter().map(|(id, _)| id.as_str()).collect();
            ids.sort_unstable();
            ids.dedup();
            doc_freq.insert(token.clone(), ids.len());
        }
        let stems: HashMap<String, String> = index.keys().map(|t| (t.clone(), stem(t))).collect();

        SearchIndex {
            index,
            doc_freq,
            stems,
            names,
            node_count: graph.node_count(),
        }
    }

    /// Search for nodes matching the given terms.
    ///
    /// Terms are tokenized, stop words are dropped, and each token is matched
    /// against the vocabulary using exact, stem and prefix matching weighted by
    /// its inverse document frequency. Rare tokens decide the ranking, nodes
    /// matching several query tokens are boosted by coverage, a node named after
    /// the query is boosted hard, and results come back sorted by descending
    /// score.
    pub fn search(&self, terms: &[String]) -> Vec<(f64, String)> {
        let raw: Vec<String> = terms.iter().flat_map(|t| tokenize(t)).collect();
        if raw.is_empty() {
            return Vec::new();
        }

        let mut query: Vec<String> = Vec::new();
        for token in raw.iter().filter(|t| !is_stop_word(t)) {
            if !query.contains(token) {
                query.push(token.clone());
            }
        }
        if query.is_empty() {
            for token in raw {
                if !query.contains(&token) {
                    query.push(token);
                }
            }
        }

        let mut scores: HashMap<String, f64> = HashMap::new();
        let mut matched: HashMap<String, usize> = HashMap::new();

        for term in &query {
            let term_stem = stem(term);
            let mut best: HashMap<&str, f64> = HashMap::new();

            for (token, entries) in &self.index {
                let token_stem = self.stems.get(token).map_or("", String::as_str);
                let similarity = token_match(term, &term_stem, token, token_stem);
                if similarity == 0.0 {
                    continue;
                }
                let df = self.doc_freq.get(token).copied().unwrap_or(1) as f64;
                let idf = (1.0 + self.node_count as f64 / df).ln();
                for (node_id, weight) in entries {
                    let score = weight * similarity * idf;
                    best.entry(node_id.as_str())
                        .and_modify(|current: &mut f64| {
                            if score > *current {
                                *current = score;
                            }
                        })
                        .or_insert(score);
                }
            }

            for (node_id, score) in best {
                *scores.entry(node_id.to_string()).or_default() += score;
                *matched.entry(node_id.to_string()).or_default() += 1;
            }
        }

        let query_len = query.len() as f64;
        let joined = query.join(" ");
        let mut results: Vec<(f64, String)> = scores
            .into_iter()
            .map(|(node_id, score)| {
                let hits = matched.get(&node_id).copied().unwrap_or(1) as f64;
                let coverage = 0.4 + 0.6 * (hits / query_len).min(1.0);
                let bonus = self.name_bonus(&node_id, &query, &joined);
                (score * coverage * bonus, node_id)
            })
            .collect();
        results.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });
        results
    }

    /// Multiplier rewarding a node whose own name answers the query: the label
    /// equals the term, or the whole query once joined, or carries it as a
    /// camelCase/snake_case word.
    fn name_bonus(&self, node_id: &str, terms: &[String], joined: &str) -> f64 {
        let Some(name) = self.names.get(node_id) else {
            return 1.0;
        };
        if name.matches_exactly(joined) || terms.iter().any(|term| name.matches_exactly(term)) {
            return EXACT_NAME_BONUS;
        }
        if terms.iter().any(|term| name.contains_term(term)) {
            return CONTAINED_NAME_BONUS;
        }
        1.0
    }
}

/// Function words and generic development vocabulary that carry no signal.
const STOP_WORDS: &[&str] = &[
    "the",
    "a",
    "an",
    "and",
    "or",
    "but",
    "if",
    "then",
    "than",
    "that",
    "this",
    "these",
    "those",
    "with",
    "without",
    "from",
    "into",
    "onto",
    "for",
    "per",
    "via",
    "about",
    "over",
    "under",
    "between",
    "through",
    "during",
    "before",
    "after",
    "above",
    "below",
    "when",
    "where",
    "while",
    "what",
    "which",
    "who",
    "whom",
    "whose",
    "how",
    "why",
    "does",
    "did",
    "do",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "has",
    "have",
    "had",
    "can",
    "could",
    "should",
    "would",
    "will",
    "shall",
    "may",
    "might",
    "must",
    "not",
    "no",
    "yes",
    "any",
    "all",
    "some",
    "each",
    "every",
    "both",
    "few",
    "more",
    "most",
    "other",
    "same",
    "such",
    "only",
    "own",
    "just",
    "also",
    "there",
    "here",
    "its",
    "it",
    "they",
    "them",
    "their",
    "we",
    "our",
    "you",
    "your",
    "i",
    "me",
    "my",
    "he",
    "she",
    "his",
    "her",
    "code",
    "codes",
    "file",
    "files",
    "source",
    "sources",
    "work",
    "works",
    "working",
    "use",
    "uses",
    "used",
    "using",
    "call",
    "calls",
    "called",
    "calling",
    "thing",
    "things",
    "part",
    "parts",
    "way",
    "ways",
    "get",
    "gets",
    "make",
    "makes",
    "made",
    "function",
    "functions",
    "method",
    "methods",
    "module",
    "modules",
    "class",
    "classes",
    "type",
    "types",
    "struct",
    "structs",
    "enum",
    "trait",
    "traits",
    "impl",
    "implement",
    "implementation",
    "implemented",
    "defines",
    "defined",
    "define",
    "definition",
    "declared",
    "located",
    "find",
    "finds",
    "found",
    "show",
    "shows",
    "tell",
    "tells",
    "give",
    "gives",
    "look",
    "looks",
    "want",
    "wants",
    "need",
    "needs",
    "please",
    "le",
    "la",
    "les",
    "un",
    "une",
    "des",
    "du",
    "de",
    "au",
    "aux",
    "et",
    "ou",
    "où",
    "qui",
    "que",
    "quoi",
    "quel",
    "quelle",
    "quels",
    "quelles",
    "dans",
    "sur",
    "sous",
    "par",
    "pour",
    "avec",
    "sans",
    "vers",
    "chez",
    "entre",
    "est",
    "sont",
    "être",
    "été",
    "a",
    "as",
    "ont",
    "avoir",
    "comment",
    "pourquoi",
    "quand",
    "combien",
    "fait",
    "faire",
    "faites",
    "trouve",
    "trouver",
    "montre",
    "donne",
    "donner",
    "utilise",
    "utiliser",
    "appelle",
    "appeler",
    "appelé",
    "sert",
    "servir",
    "fonction",
    "fonctions",
    "méthode",
    "méthodes",
    "fichier",
    "fichiers",
    "module",
    "modules",
    "classe",
    "classes",
    "type",
    "types",
    "code",
    "codes",
    "ce",
    "cet",
    "cette",
    "ces",
    "son",
    "sa",
    "ses",
    "leur",
    "leurs",
    "il",
    "elle",
    "ils",
    "elles",
    "on",
    "nous",
    "vous",
    "je",
    "tu",
    "se",
    "s",
    "ne",
    "pas",
    "plus",
    "moins",
    "très",
    "tout",
    "tous",
    "toute",
    "toutes",
    "même",
];

fn is_stop_word(token: &str) -> bool {
    STOP_WORDS.contains(&token)
}

/// Light English suffix stripping, conservative enough to keep short tokens intact.
fn stem(token: &str) -> String {
    const SUFFIXES: &[&str] = &[
        "ations", "ation", "ements", "ement", "ities", "ity", "ings", "ing", "ions", "ion", "ies",
        "ed", "es", "s",
    ];
    for suffix in SUFFIXES {
        if let Some(base) = token.strip_suffix(suffix) {
            if base.len() >= 4 {
                return base.to_string();
            }
        }
    }
    token.to_string()
}

/// Similarity between a query token and a vocabulary token, `0.0` when unrelated.
fn token_match(term: &str, term_stem: &str, token: &str, token_stem: &str) -> f64 {
    if term == token {
        return 1.0;
    }
    let mut similarity: f64 = 0.0;
    if term_stem == token_stem {
        similarity = similarity.max(0.9);
    }
    if token.len() >= 3 && token.starts_with(term) {
        similarity = similarity.max(0.6);
    }
    if term.len() >= 3 && term.starts_with(token) {
        similarity = similarity.max(0.45);
    }
    if term_stem.len() >= 4 && token_stem.len() >= 4 {
        if token_stem.starts_with(term_stem) {
            similarity = similarity.max(0.55);
        } else if term_stem.starts_with(token_stem) {
            similarity = similarity.max(0.4);
        } else if shares_a_stem(term_stem, token_stem) {
            similarity = similarity.max(0.35);
        }
    }
    similarity
}

/// True when two stems share a long enough prefix to come from the same
/// English root: `resolut`/`resolve`, `visibil`/`visible`.
fn shares_a_stem(left: &str, right: &str) -> bool {
    let prefix = left
        .chars()
        .zip(right.chars())
        .take_while(|(a, b)| a == b)
        .count();
    let shortest = left.chars().count().min(right.chars().count());
    prefix >= 5 && prefix * 10 >= shortest * 6
}

/// Prefer symbols over structural nodes: imports, files and modules have no
/// name of their own and would otherwise drown the functions and types they
/// mention, because their labels are long token lists and their degree is high.
fn type_factor(node: &GraphNode) -> f64 {
    if node.id.contains("_import_") {
        return 0.05;
    }
    match node.node_type {
        NodeType::Function
        | NodeType::Method
        | NodeType::Struct
        | NodeType::Class
        | NodeType::Enum
        | NodeType::Trait
        | NodeType::Interface
        | NodeType::Constant => 1.0,
        NodeType::File => 0.15,
        NodeType::Module | NodeType::Namespace | NodeType::Package => 0.5,
        _ => 0.8,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use graphify_core::model::{GraphNode, NodeType};
    use std::collections::HashMap;

    // -- helpers --

    fn make_node(id: &str, label: &str, source_file: &str) -> GraphNode {
        GraphNode {
            id: id.into(),
            label: label.into(),
            source_file: source_file.into(),
            source_location: None,
            node_type: NodeType::Class,
            community: None,
            extra: HashMap::new(),
            test_only: false,
        }
    }

    fn make_typed_node(id: &str, label: &str, source_file: &str, node_type: NodeType) -> GraphNode {
        GraphNode {
            id: id.into(),
            label: label.into(),
            source_file: source_file.into(),
            source_location: None,
            node_type,
            community: None,
            extra: HashMap::new(),
            test_only: false,
        }
    }

    fn make_graph() -> KnowledgeGraph {
        let mut g = KnowledgeGraph::new();
        g.add_node(make_node(
            "auth_service",
            "AuthService",
            "src/auth/service.rs",
        ))
        .unwrap();
        g.add_node(make_node(
            "user_manager",
            "UserManager",
            "src/user/manager.rs",
        ))
        .unwrap();
        g.add_node(make_node("database_pool", "DatabasePool", "src/db/pool.rs"))
            .unwrap();
        g.add_node(make_node("cache_layer", "CacheLayer", "src/cache/layer.rs"))
            .unwrap();
        g
    }

    fn make_graph_with_edges() -> KnowledgeGraph {
        use graphify_core::confidence::Confidence;
        use graphify_core::model::GraphEdge;

        let mut g = KnowledgeGraph::new();
        g.add_node(make_node("auth", "AuthService", "src/auth.rs"))
            .unwrap();
        g.add_node(make_node("user", "UserManager", "src/user.rs"))
            .unwrap();
        g.add_node(make_node("db", "Database", "src/db.rs"))
            .unwrap();
        g.add_node(make_node("cache", "CacheLayer", "src/cache.rs"))
            .unwrap();

        let edge = GraphEdge {
            source: "auth".into(),
            target: "user".into(),
            relation: "calls".into(),
            confidence: Confidence::Extracted,
            confidence_score: 1.0,
            source_file: "test.rs".into(),
            source_location: None,
            weight: 1.0,
            provenance: None,
            extra: HashMap::new(),
            test_only: false,
        };
        g.add_edge(edge).unwrap();
        g
    }

    // -- tokenize tests --

    #[test]
    fn tokenize_camel_case() {
        let tokens = tokenize("camelCase");
        assert_eq!(tokens, vec!["camel", "case"]);
    }

    #[test]
    fn tokenize_underscore() {
        let tokens = tokenize("foo_bar_baz");
        assert_eq!(tokens, vec!["foo", "bar", "baz"]);
    }

    #[test]
    fn tokenize_dot_separator() {
        let tokens = tokenize("mod.rs");
        assert_eq!(tokens, vec!["mod", "rs"]);
    }

    #[test]
    fn tokenize_double_colon() {
        let tokens = tokenize("std::collections::HashMap");
        assert_eq!(tokens, vec!["std", "collections", "hash", "map"]);
    }

    #[test]
    fn tokenize_slash() {
        let tokens = tokenize("src/main/mod.rs");
        assert_eq!(tokens, vec!["src", "main", "mod", "rs"]);
    }

    #[test]
    fn tokenize_backslash() {
        let tokens = tokenize(r"src\main\mod.rs");
        assert_eq!(tokens, vec!["src", "main", "mod", "rs"]);
    }

    #[test]
    fn tokenize_hyphen() {
        let tokens = tokenize("my-component-name");
        assert_eq!(tokens, vec!["my", "component", "name"]);
    }

    #[test]
    fn tokenize_whitespace() {
        let tokens = tokenize("foo   bar\tbaz");
        assert_eq!(tokens, vec!["foo", "bar", "baz"]);
    }

    #[test]
    fn tokenize_mixed() {
        let tokens = tokenize("MyComponent_test.rs");
        assert_eq!(tokens, vec!["my", "component", "test", "rs"]);
    }

    #[test]
    fn tokenize_empty() {
        let tokens = tokenize("");
        assert!(tokens.is_empty());
    }

    #[test]
    fn tokenize_all_lowercase() {
        let tokens = tokenize("AuthService");
        assert!(tokens.iter().all(|t| t == &t.to_lowercase()));
    }

    #[test]
    fn tokenize_consecutive_uppercase() {
        // "HTTPServer" -> ["httpserver"] or ["https", "erver"] depending on impl
        // Our impl keeps consecutive uppercase together: "HTTPServer" -> "h", "t", "t", "p", "s", "erver"?
        // Actually let's check: H-T-T-P are uppercase but segment starts empty,
        // then we see 'S' uppercase, segment="HTTP" has last char 'P' which is uppercase,
        // so no split. Then 'e' is lowercase, no split. 'r','v','e','r' lowercase, no split.
        // Result: ["httpserver"]
        let tokens = tokenize("HTTPServer");
        assert_eq!(tokens, vec!["httpserver"]);
    }

    // -- SearchIndex::build tests --

    #[test]
    fn build_creates_index_entries() {
        let g = make_graph();
        let idx = SearchIndex::build(&g);

        // "auth" should appear from both label and id of auth_service
        assert!(idx.index.contains_key("auth"));
        let entries = &idx.index["auth"];
        // auth_service label "AuthService" -> "auth", "service"
        // auth_service id "auth_service" -> "auth", "service"
        assert!(entries.iter().any(|(id, _)| id == "auth_service"));
    }

    #[test]
    fn build_label_weight_higher_than_id() {
        let g = make_graph();
        let idx = SearchIndex::build(&g);

        // Find weight for "service" from auth_service (label token vs id token)
        let _label_weight = idx.index["service"]
            .iter()
            .filter(|(id, _)| id == "auth_service")
            .map(|(_, w)| *w)
            .fold(f64::NEG_INFINITY, f64::max);
        // There should be a label-derived entry (weight base 2.0) and id-derived (base 1.0)
        let weights: Vec<f64> = idx.index["service"]
            .iter()
            .filter(|(id, _)| id == "auth_service")
            .map(|(_, w)| *w)
            .collect();
        assert!(
            weights.len() >= 2,
            "should have label and id entries for 'service'"
        );
        assert!(
            weights.iter().any(|w| *w >= 2.0),
            "at least one weight >= 2.0 (label), got {:?}",
            weights
        );
    }

    #[test]
    fn build_source_file_tokens() {
        let g = make_graph();
        let idx = SearchIndex::build(&g);

        // "pool" from "src/db/pool.rs" source_file
        assert!(idx.index.contains_key("pool"));
    }

    // -- SearchIndex::search tests --

    #[test]
    fn search_exact_label_match() {
        let g = make_graph();
        let idx = SearchIndex::build(&g);
        let results = idx.search(&["auth".to_string()]);

        assert!(!results.is_empty());
        // auth_service should appear (label "AuthService" -> "auth")
        assert!(results.iter().any(|(_, id)| id == "auth_service"));
    }

    #[test]
    fn search_exact_id_match() {
        let g = make_graph();
        let idx = SearchIndex::build(&g);
        let results = idx.search(&["database".to_string()]);

        assert!(!results.is_empty());
        // "database" from id "database_pool"
        assert!(results.iter().any(|(_, id)| id == "database_pool"));
    }

    #[test]
    fn search_source_file_match() {
        let g = make_graph();
        let idx = SearchIndex::build(&g);
        let results = idx.search(&["cache".to_string()]);

        assert!(!results.is_empty());
        // "cache" from source_file "src/cache/layer.rs" and id "cache_layer"
        assert!(results.iter().any(|(_, id)| id == "cache_layer"));
    }

    #[test]
    fn search_no_match() {
        let g = make_graph();
        let idx = SearchIndex::build(&g);
        let results = idx.search(&["nonexistent_xyz".to_string()]);
        assert!(results.is_empty());
    }

    #[test]
    fn search_prefix_match() {
        let g = make_graph();
        let idx = SearchIndex::build(&g);

        // "auth" should prefix-match "auth" exactly and also match any token
        // starting with "auth" (none in this graph besides "auth" itself).
        // Let's test with "use" which should prefix-match "user".
        let results = idx.search(&["use".to_string()]);
        // "user_manager" label "UserManager" -> "user", "manager"
        // "use" is a prefix of "user"
        assert!(
            results.iter().any(|(_, id)| id == "user_manager"),
            "'use' should prefix-match 'user' from UserManager, got: {:?}",
            results
        );
    }

    #[test]
    fn search_prefix_lower_weight() {
        let g = make_graph();
        let idx = SearchIndex::build(&g);

        // Compare exact match score vs prefix match score.
        let exact = idx.search(&["user".to_string()]);
        let prefix = idx.search(&["use".to_string()]);

        let exact_score = exact
            .iter()
            .find(|(_, id)| id == "user_manager")
            .map(|(s, _)| *s)
            .unwrap_or(0.0);
        let prefix_score = prefix
            .iter()
            .find(|(_, id)| id == "user_manager")
            .map(|(s, _)| *s)
            .unwrap_or(0.0);

        assert!(
            exact_score > prefix_score,
            "exact match ({}) should score higher than prefix match ({})",
            exact_score,
            prefix_score
        );
    }

    #[test]
    fn search_multiple_terms_aggregate() {
        let g = make_graph();
        let idx = SearchIndex::build(&g);
        let results = idx.search(&["auth".to_string(), "service".to_string()]);

        assert!(!results.is_empty());
        // auth_service should get the highest score (both "auth" and "service" match)
        let top = &results[0];
        assert_eq!(top.1, "auth_service");
        // Score should be greater than searching for just "auth"
        let single = idx.search(&["auth".to_string()]);
        let single_score = single
            .iter()
            .find(|(_, id)| id == "auth_service")
            .map(|(s, _)| *s)
            .unwrap_or(0.0);
        assert!(
            top.0 > single_score,
            "two-term match ({}) should score higher than single-term ({})",
            top.0,
            single_score
        );
    }

    #[test]
    fn search_sorted_descending() {
        let g = make_graph();
        let idx = SearchIndex::build(&g);
        let results = idx.search(&["service".to_string()]);

        for w in results.windows(2) {
            assert!(
                w[0].0 >= w[1].0,
                "results should be sorted descending by score"
            );
        }
    }

    #[test]
    fn search_degree_boost() {
        let g_no_edges = make_graph(); // no edges
        let g_with_edges = make_graph_with_edges(); // auth has edges

        let idx_no = SearchIndex::build(&g_no_edges);
        let idx_with = SearchIndex::build(&g_with_edges);

        let results_no = idx_no.search(&["auth".to_string()]);
        let results_with = idx_with.search(&["auth".to_string()]);

        let score_no = results_no
            .iter()
            .find(|(_, id)| id == "auth")
            .map(|(s, _)| *s)
            .unwrap_or(0.0);
        let score_with = results_with
            .iter()
            .find(|(_, id)| id == "auth")
            .map(|(s, _)| *s)
            .unwrap_or(0.0);

        assert!(
            score_with > score_no,
            "node with edges ({}) should score higher than without ({})",
            score_with,
            score_no
        );
    }

    #[test]
    fn search_empty_terms() {
        let g = make_graph();
        let idx = SearchIndex::build(&g);
        let results = idx.search(&[]);
        assert!(results.is_empty());
    }

    #[test]
    fn search_case_insensitive_terms() {
        let g = make_graph();
        let idx = SearchIndex::build(&g);
        let lower = idx.search(&["auth".to_string()]);
        let upper = idx.search(&["AUTH".to_string()]);

        // Tokenize lowercases input, so results should be identical
        assert_eq!(lower.len(), upper.len());
    }

    #[test]
    fn search_id_token_lower_than_label() {
        let g = make_graph();
        let idx = SearchIndex::build(&g);

        // "pool" appears in id "database_pool" (weight 1.0+boost) and
        // source_file "src/db/pool.rs" (weight 0.5+boost).
        // Let's use a token that's ONLY in the id.
        // "database_pool" -> id tokens: "database", "pool"
        // source_file: "src/db/pool.rs" -> "src", "db", "pool", "rs"
        // label: "DatabasePool" -> "database", "pool"
        // So "pool" appears in all three. Let's find a pure id token.
        // Not easy in this graph, so let's check the weighted sum directly.
        let results = idx.search(&["rs".to_string()]);
        // "rs" only appears in source files (weight 0.5+boost)
        assert!(!results.is_empty(), "should find 'rs' in source files");
        let rs_score = results[0].0;
        // For comparison, search a label-only term
        let results_label = idx.search(&["manager".to_string()]);
        let label_score = results_label[0].0;
        assert!(
            label_score > rs_score,
            "label token ({}) should score higher than source_file-only token ({})",
            label_score,
            rs_score
        );
    }

    #[test]
    fn search_reversed_prefix_matches_the_symbol() {
        let mut g = KnowledgeGraph::new();
        g.add_node(make_typed_node(
            "passes_resolvedeferred",
            "ResolveDeferred()",
            "src/passes.rs",
            NodeType::Function,
        ))
        .unwrap();
        g.add_node(make_typed_node(
            "passes_renderer",
            "Renderer",
            "src/passes.rs",
            NodeType::Function,
        ))
        .unwrap();
        let idx = SearchIndex::build(&g);
        let results = idx.search(&["resolution".to_string()]);

        assert!(!results.is_empty());
        assert_eq!(results[0].1, "passes_resolvedeferred");
    }

    #[test]
    fn search_prefers_a_symbol_over_an_import() {
        let mut g = KnowledgeGraph::new();
        g.add_node(make_typed_node(
            "src_import_nanite_pages",
            "genesia::nanite::{Page, Pages, Resolve}",
            "src/a.rs",
            NodeType::Module,
        ))
        .unwrap();
        g.add_node(make_typed_node(
            "src_resolve_page",
            "ResolvePage()",
            "src/b.rs",
            NodeType::Function,
        ))
        .unwrap();
        let idx = SearchIndex::build(&g);
        let results = idx.search(&["resolve".to_string(), "page".to_string()]);

        assert!(!results.is_empty());
        assert_eq!(results[0].1, "src_resolve_page");
    }

    #[test]
    fn search_drops_stop_words() {
        let g = make_graph();
        let idx = SearchIndex::build(&g);
        let results = idx.search(&["where is the code".to_string()]);
        assert!(
            results.is_empty(),
            "a question made only of stop words matches nothing, got {results:?}"
        );
    }

    fn connect(graph: &mut KnowledgeGraph, source: &str, target: &str) {
        use graphify_core::confidence::Confidence;
        use graphify_core::model::GraphEdge;

        graph
            .add_edge(GraphEdge {
                source: source.into(),
                target: target.into(),
                relation: "calls".into(),
                confidence: Confidence::Extracted,
                confidence_score: 1.0,
                source_file: "test.rs".into(),
                source_location: None,
                weight: 1.0,
                provenance: None,
                extra: HashMap::new(),
                test_only: false,
            })
            .unwrap();
    }

    #[test]
    fn exact_label_outranks_a_highly_connected_import() {
        let mut g = KnowledgeGraph::new();
        g.add_node(make_typed_node(
            "crates_culling_readout_rs_cullingreadout",
            "CullingReadout",
            "crates/culling/readout.rs",
            NodeType::Struct,
        ))
        .unwrap();
        g.add_node(make_typed_node(
            "crates_culling_readout_rs_import_genesia_culling",
            "genesia::culling::{CullingReadout, CullingReadouts}",
            "crates/culling/readout.rs",
            NodeType::Module,
        ))
        .unwrap();
        for index in 0..40 {
            let id = format!("filler_{index}");
            let label = format!("Filler{index}");
            g.add_node(make_typed_node(
                &id,
                &label,
                "src/filler.rs",
                NodeType::Function,
            ))
            .unwrap();
            connect(
                &mut g,
                "crates_culling_readout_rs_import_genesia_culling",
                &id,
            );
        }

        let idx = SearchIndex::build(&g);
        let results = idx.search(&["culling".to_string(), "readout".to_string()]);

        assert_eq!(
            results[0].1, "crates_culling_readout_rs_cullingreadout",
            "an exact name must beat an import that matches every query word, got {results:?}"
        );
    }

    #[test]
    fn exact_label_outranks_a_more_connected_longer_label() {
        let mut g = KnowledgeGraph::new();
        g.add_node(make_typed_node(
            "cullingreadout",
            "CullingReadout",
            "crates/culling/readout.rs",
            NodeType::Struct,
        ))
        .unwrap();
        g.add_node(make_typed_node(
            "culling_readout_pipeline",
            "CullingReadoutPipeline",
            "crates/culling/pipeline.rs",
            NodeType::Struct,
        ))
        .unwrap();
        for index in 0..60 {
            let id = format!("filler_{index}");
            let label = format!("Filler{index}");
            g.add_node(make_typed_node(
                &id,
                &label,
                "src/filler.rs",
                NodeType::Function,
            ))
            .unwrap();
            connect(&mut g, "culling_readout_pipeline", &id);
        }

        let idx = SearchIndex::build(&g);
        let results = idx.search(&["culling".to_string(), "readout".to_string()]);

        assert_eq!(
            results[0].1, "cullingreadout",
            "the exact name must beat a more connected label that only contains it, got {results:?}"
        );
    }
}
