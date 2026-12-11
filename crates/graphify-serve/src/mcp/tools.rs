//! MCP tool definitions.

use serde_json::{Value, json};

pub(crate) fn tool_definitions() -> Value {
    json!([
        {
            "name": "query_graph",
            "description": "Search the knowledge graph with a natural language question. Returns relevant nodes and relationships as structured context.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "Natural language question to search for"
                    },
                    "budget": {
                        "type": "number",
                        "description": "Token budget for response (default: 2000)",
                        "default": 2000
                    }
                },
                "required": ["question"]
            }
        },
        {
            "name": "get_node",
            "description": "Get details of a specific node by its ID, including label, type, source file, community, and its neighbors (bounded by limit, with the total count). On an unknown ID, the error suggests the full IDs whose name ends with the given one.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "node_id": {
                        "type": "string",
                        "description": "The node ID to look up"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of neighbors to return (default: 40)",
                        "default": 40
                    }
                },
                "required": ["node_id"]
            }
        },
        {
            "name": "get_neighbors",
            "description": "Get all neighbors of a node up to a given depth. On an unknown ID, the error suggests the full IDs whose name ends with the given one.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "node_id": {
                        "type": "string",
                        "description": "The node ID to get neighbors for"
                    },
                    "depth": {
                        "type": "number",
                        "description": "Traversal depth (default: 1)",
                        "default": 1
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of results to return (default: 50)",
                        "default": 50
                    },
                    "offset": {
                        "type": "integer",
                        "description": "Number of results to skip (default: 0)",
                        "default": 0
                    }
                },
                "required": ["node_id"]
            }
        },
        {
            "name": "get_community",
            "description": "Get all nodes belonging to a specific community.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "community_id": {
                        "type": "number",
                        "description": "The community ID"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of results to return (default: 50)",
                        "default": 50
                    },
                    "offset": {
                        "type": "integer",
                        "description": "Number of results to skip (default: 0)",
                        "default": 0
                    }
                },
                "required": ["community_id"]
            }
        },
        {
            "name": "god_nodes",
            "description": "Get the most connected (highest degree) nodes in the graph.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "top_n": {
                        "type": "number",
                        "description": "Number of top nodes to return (default: 10)",
                        "default": 10
                    }
                }
            }
        },
        {
            "name": "graph_stats",
            "description": "Get overall graph statistics: node count, edge count, community count, degree stats, plus graph_path, loaded_at, file_modified_at and a stale flag whose reload_hint tells whether the answer follows the file on disk.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        },
        {
            "name": "tree",
            "description": "Render the textual arborescence of the indexed repository: every directory and subdirectory with its aggregate symbol and file counts, plus each file's symbol count, sized to fit one prompt. Use it to see the crate and module layout before exploring.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "root": {
                        "type": "string",
                        "description": "Subdirectory to render (e.g. 'crates/jeu'); default: the whole repository"
                    },
                    "depth": {
                        "type": "integer",
                        "description": "Maximum directory depth rendered (default: 8); deeper levels collapse into aggregate lines",
                        "default": 8
                    },
                    "files": {
                        "type": "boolean",
                        "description": "List the files with their symbol count (default: true)",
                        "default": true
                    },
                    "budget": {
                        "type": "number",
                        "description": "Token budget for the answer (default: 4000)",
                        "default": 4000
                    }
                }
            }
        },
        {
            "name": "shortest_path",
            "description": "Find the shortest path between two nodes in the knowledge graph.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "description": "Source node ID"
                    },
                    "target": {
                        "type": "string",
                        "description": "Target node ID"
                    }
                },
                "required": ["source", "target"]
            }
        },
        {
            "name": "find_all_paths",
            "description": "Find simple paths between two nodes, up to max_length edges. Returns at most max_paths paths and stops before budget_bytes of JSON; each path reports its node list and its edge count. The search itself stops at 50 paths.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "description": "Source node ID"
                    },
                    "target": {
                        "type": "string",
                        "description": "Target node ID"
                    },
                    "max_length": {
                        "type": "number",
                        "description": "Maximum path length in edges (default: 4)",
                        "default": 4
                    },
                    "max_paths": {
                        "type": "integer",
                        "description": "Maximum number of paths returned (default: 20); the search itself stops at 50 paths",
                        "default": 20
                    },
                    "budget_bytes": {
                        "type": "integer",
                        "description": "Approximate maximum serialized size of the returned paths, in bytes (default: 8000)",
                        "default": 8000
                    }
                },
                "required": ["source", "target"]
            }
        },
        {
            "name": "weighted_path",
            "description": "Find the shortest weighted path between two nodes using Dijkstra's algorithm. Higher edge weights mean shorter distance.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "description": "Source node ID"
                    },
                    "target": {
                        "type": "string",
                        "description": "Target node ID"
                    },
                    "min_confidence": {
                        "type": "number",
                        "description": "Minimum confidence score for edges to consider (default: 0.0)",
                        "default": 0.0
                    }
                },
                "required": ["source", "target"]
            }
        },
        {
            "name": "community_bridges",
            "description": "Find nodes that bridge multiple communities. These nodes connect different parts of the codebase. Each bridge lists at most 8 communities, most connected first, with its exact community count.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "top_n": {
                        "type": "number",
                        "description": "Number of top bridge nodes to return (default: 10)",
                        "default": 10
                    }
                }
            }
        },
        {
            "name": "graph_diff",
            "description": "Compare the current graph with another graph file. Shows added and removed nodes and edges.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "other_graph": {
                        "type": "string",
                        "description": "Path to the other graph.json file to compare against"
                    }
                },
                "required": ["other_graph"]
            }
        },
        {
            "name": "pagerank",
            "description": "Compute PageRank importance scores. Unlike degree-based ranking, PageRank identifies nodes that are important due to being connected to other important nodes.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "top_n": {
                        "type": "number",
                        "description": "Number of top nodes to return (default: 10)"
                    }
                }
            }
        },
        {
            "name": "detect_cycles",
            "description": "Detect dependency cycles in the graph using Tarjan's algorithm. Finds circular dependencies (A imports B imports C imports A) that indicate architectural debt. Cycles touching a test module and cycles confined to one file are counted but not returned unless asked for.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "max_cycles": {
                        "type": "number",
                        "description": "Maximum number of cycles to return (default: 10)"
                    },
                    "include_tests": {
                        "type": "boolean",
                        "description": "Also return cycles that touch a test module (default: false)"
                    },
                    "include_same_file": {
                        "type": "boolean",
                        "description": "Also return cycles whose nodes all live in one file (default: false)"
                    }
                }
            }
        },
        {
            "name": "smart_summary",
            "description": "Generate a multi-level graph summary. Level 'detailed' shows all nodes, 'community' shows one representative per community, 'architecture' groups by directory.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "level": {
                        "type": "string",
                        "description": "Summary level: detailed, community, or architecture (default: community)",
                        "enum": ["detailed", "community", "architecture"]
                    },
                    "budget": {
                        "type": "number",
                        "description": "Token budget for summary (default: 2000)"
                    }
                }
            }
        },
        {
            "name": "find_similar",
            "description": "Find structurally similar symbol pairs by neighbour overlap (Jaccard of what each symbol calls or uses). Files, imports, test helpers and nodes with fewer than 3 edges are excluded, at least 2 shared neighbours are required, and pairs whose two symbols live in the same source file are skipped by default (they mostly repeat their module's imports). The answer reports how many nodes survived the filters and how many same-file pairs were skipped. Use it to spot possible duplicate or redundant code.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "top_n": {
                        "type": "number",
                        "description": "Number of similar pairs to return (default: 10)"
                    },
                    "include_same_file": {
                        "type": "boolean",
                        "description": "Keep pairs whose two symbols live in the same source file (default: false)",
                        "default": false
                    }
                }
            }
        },
        {
            "name": "explore",
            "description": "Explore the codebase around a task or question. Combines search, graph traversal, and context building into one call — returns relevant source code grouped by file with a relationship map. Use this instead of multiple query_graph + get_neighbors calls.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "Natural language description of what you want to explore (e.g. 'how does authentication work', 'request routing flow')"
                    },
                    "depth": {
                        "type": "number",
                        "description": "Graph traversal depth from seed nodes (default: 2)",
                        "default": 2
                    },
                    "budget": {
                        "type": "number",
                        "description": "Token budget for response (default: 4000)",
                        "default": 4000
                    },
                    "max_files": {
                        "type": "number",
                        "description": "Maximum number of files to include (default: 15)",
                        "default": 15
                    }
                },
                "required": ["task"]
            }
        },
        {
            "name": "systems_in_schedule",
            "description": "List the systems registered in one Bevy schedule (Update, FixedUpdate, ...). Each entry carries the system id and label plus its run conditions (gated_by) and its sets (in_set), one line per system. Wiring written in test code (`#[cfg(test)]`, `tests/`) is excluded unless inclure_tests is true. The total is always reported, limit only truncates the answer.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "schedule": {
                        "type": "string",
                        "description": "Schedule label or id (e.g. 'Update' or 'schedule:Update')"
                    },
                    "inclure_tests": {
                        "type": "boolean",
                        "description": "Count registrations made inside test modules too (default: false)",
                        "default": false
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum systems returned (default: 200); the total is always reported",
                        "default": 200
                    }
                },
                "required": ["schedule"]
            }
        },
        {
            "name": "systems_gated_by",
            "description": "List the systems and sets gated by a run condition, matched case-insensitively as a substring of the condition label (e.g. 'HasBatches'). Answers which systems pay that condition and through which set. The total is always reported.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "condition": {
                        "type": "string",
                        "description": "Substring of the condition label (e.g. 'HasBatches')"
                    },
                    "inclure_tests": {
                        "type": "boolean",
                        "description": "Count registrations made inside test modules too (default: false)",
                        "default": false
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum systems and sets returned (default: 200); the total is always reported",
                        "default": 200
                    }
                },
                "required": ["condition"]
            }
        },
        {
            "name": "set_members",
            "description": "List the systems in one SystemSet, matched by suffix on the set id or label (e.g. 'SystemesDePartie::SurLaPlanete'), with the set's own condition (set_gated_by) and the schedules involved (registered_in).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "set": {
                        "type": "string",
                        "description": "Suffix of the set id or label (e.g. 'SystemesDePartie::SurLaPlanete')"
                    },
                    "inclure_tests": {
                        "type": "boolean",
                        "description": "Count registrations made inside test modules too (default: false)",
                        "default": false
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum member systems returned (default: 200); the total is always reported",
                        "default": 200
                    }
                },
                "required": ["set"]
            }
        },
        {
            "name": "conditions_in_schedule",
            "description": "Rank the run conditions present in one schedule by how many of its systems they gate, highest first, with the set count each one also gates. This is the list of conditions paid inside the schedule. Test-only wiring is excluded unless inclure_tests is true.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "schedule": {
                        "type": "string",
                        "description": "Schedule label or id (e.g. 'Update' or 'schedule:Update')"
                    },
                    "inclure_tests": {
                        "type": "boolean",
                        "description": "Count registrations made inside test modules too (default: false)",
                        "default": false
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum conditions returned (default: 50); the total is always reported",
                        "default": 50
                    }
                },
                "required": ["schedule"]
            }
        },
        {
            "name": "schedule_summary",
            "description": "Compact summary of one schedule: system count, set count, distinct condition count, the 10 most shared conditions and the 10 most populated sets. Test-only wiring is excluded unless inclure_tests is true. Fits in one screen.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "schedule": {
                        "type": "string",
                        "description": "Schedule label or id (e.g. 'Update' or 'schedule:Update')"
                    },
                    "inclure_tests": {
                        "type": "boolean",
                        "description": "Count registrations made inside test modules too (default: false)",
                        "default": false
                    }
                },
                "required": ["schedule"]
            }
        },
        {
            "name": "refresh_graph",
            "description": "Rebuild the served graph from the indexed repository's sources, wait for the rebuild, then reload the graph in memory. Runs tools/graphe/rafraichir.sh when the repository ships one, else this binary's build command. Refuses with 'rebuild already running' while another rebuild holds the lock.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "full": {
                        "type": "boolean",
                        "description": "Full rebuild, the only mode (default: true)",
                        "default": true
                    }
                }
            }
        }
    ])
}
