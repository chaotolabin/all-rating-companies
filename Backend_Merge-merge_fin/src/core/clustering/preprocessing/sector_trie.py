import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# Trie node structure: { '__end__': bool, 'children': { token: node, ... } }
def new_node() -> Dict:
    return {"__end__": False, "children": {}}


def _is_child_key(k: str) -> bool:
    """Return True if a key corresponds to a child node (not metadata fields)."""
    return k not in {"name", "embedding"}


def _dfs_trie_builder(root: Dict, path: List[str], node: Dict) -> None:
    """Depth-first traversal helper for building a trie from a names tree."""
    # Insert path itself as a valid endpoint
    if path:
        insert_path(root, path)
    for k, v in node.items():
        if _is_child_key(k) and isinstance(v, dict):
            _dfs_trie_builder(root, path + [k], v)


def insert_path(root: Dict, tokens: List[str]) -> None:
    node = root
    for tok in tokens:
        children = node["children"]
        if tok not in children:
            children[tok] = new_node()
        node = children[tok]
    node["__end__"] = True


def exists_exact(root: Dict, tokens: List[str], debug: bool = False) -> bool:
    node = root
    for tok in tokens:
        child = node["children"].get(tok)
        if not isinstance(child, dict):
            return False
        node = child
    return bool(node.get("__end__"))


def node_exists(root: Dict, tokens: List[str], debug: bool = False) -> bool:
    """Return True if the token path exists in the trie (regardless of end flag)."""
    node = root
    if debug:
        print('processing', tokens)
    for tok in tokens:
        child = node["children"].get(tok)
        if debug:
            print('child', child)
        if not isinstance(child, dict):
            return False
        node = child
    return True


def build_trie_from_names_tree(names_tree: Dict) -> Dict:
    root = new_node()

    for k, v in names_tree.items():
        if isinstance(v, dict):
            _dfs_trie_builder(root, [k], v)
    return root


def tokenize_letter_prefixed_compact(code: str) -> Optional[List[str]]:
    s = code.strip()
    if not s:
        return None
    i = 0
    while i < len(s) and s[i].isalpha():
        i += 1
    prefix = s[:i]
    digits = s[i:]
    if not prefix:
        return None
    if digits and not digits.isdigit():
        return None
    tokens: List[str] = [prefix]
    if digits:
        lengths: List[int] = []
        for L in (2, 3, 4, len(digits)):
            if L <= len(digits) and (not lengths or lengths[-1] != L):
                lengths.append(L)
        for L in lengths:
            tokens.append(digits[:L])
    return tokens


def find_by_sector_id(root: Dict, sector_id: str, debug: bool = False) -> List[str]:
    # 1) If contains dashes, treat as explicit tokens
    if "-" in sector_id:
        tokens = [t for t in sector_id.split("-") if t]
        return tokens if exists_exact(root, tokens, debug=False) else []
    # 2) If letter-prefixed compact, expand progressively
    if sector_id and sector_id[0].isalpha():
        tokens = tokenize_letter_prefixed_compact(sector_id)
        if not tokens:
            return []
        return tokens if exists_exact(root, tokens, debug=False) else []
    # 3) Pure numeric id: only accept exact token path if it exists anywhere
    if sector_id.isdigit():
        # We don't know higher-level tokens; try to walk all first-level letters and numbers
        # Instead, fail fast: numeric-only requires caller to provide full path context.
        return []
    return []


def _dfs_render_ascii(lines: List[str], node: Dict, prefix: str, depth: int) -> None:
    """Depth-first traversal helper for rendering an ASCII subtrie."""
    if depth < 0:
        return
    children = node.get("children", {})
    keys = sorted(children.keys())
    for idx, k in enumerate(keys):
        is_last = idx == len(keys) - 1
        connector = "└─" if is_last else "├─"
        lines.append(f"{prefix}{connector}{k}{' *' if children[k].get('__end__') else ''}")
        new_prefix = f"{prefix}{'  ' if is_last else '│ ' }"
        _dfs_render_ascii(lines, children[k], new_prefix, depth - 1)


def _dfs_collect_paths(results: List[List[str]], node: Dict, path: List[str]) -> None:
    """DFS helper for collecting all paths."""
    if node.get("__end__"):
        results.append(list(path))
    for tok, child in node.get("children", {}).items():
        if isinstance(child, dict):
            path.append(tok)
            _dfs_collect_paths(results, child, path)
            path.pop()


# Visualization utilities
def get_node(root: Dict, tokens: List[str]) -> Optional[Dict]:
    node = root
    for tok in tokens:
        node = node["children"].get(tok)
        if not isinstance(node, dict):
            return None
    return node


def render_subtrie_ascii(root: Dict, tokens: Optional[List[str]] = None, max_depth: int = 3) -> str:
    target = root if not tokens else get_node(root, tokens)
    if target is None:
        return "<not found>"

    lines: List[str] = []

    # Root label
    label = "root" if not tokens else "-".join(tokens)
    lines.append(label)
    _dfs_render_ascii(lines, target, "", max_depth)
    return "\n".join(lines)


def load_names_tree(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build_trie_from_file(names_json_path: Path) -> Dict:
    names_tree = load_names_tree(names_json_path)
    return build_trie_from_names_tree(names_tree)


def iter_all_paths(root: Dict) -> List[List[str]]:
    results: List[List[str]] = []
    _dfs_collect_paths(results, root, [])
    return results


# -------- Adjacency-list representation (efficient lookup) --------

def _path_key(tokens: List[str]) -> str:
    return "-".join(tokens)


def _add_child(children: Dict[str, List[str]], parent_key: str, child_tok: str) -> None:
    """Add child to parent in adjacency representation."""
    if parent_key not in children:
        children[parent_key] = []
    if child_tok not in children[parent_key]:
        children[parent_key].append(child_tok)


def _dfs_adjacency_builder(nodes: set[str], ends: set[str], children: Dict[str, List[str]], 
                          path: List[str], node: Dict) -> None:
    """DFS helper for building adjacency from names tree."""
    key = _path_key(path)
    if path:
        nodes.add(key)
        ends.add(key)
    # iterate children
    for k, v in node.items():
        if _is_child_key(k) and isinstance(v, dict):
            # register child under current key
            _add_child(children, key, k)
            # also register top-level parent for the first token
            if not path:
                _add_child(children, "", k)
            # going deeper means parent 'key' is not necessarily an end; retain original end flags from names_tree?
            # For adjacency we assume every traversable node is a valid endpoint (as built earlier in trie DFS)
            _dfs_adjacency_builder(nodes, ends, children, path + [k], v)


def build_adjacency_from_names_tree(names_tree: Dict) -> Dict:
    nodes: set[str] = set()
    ends: set[str] = set()
    children: Dict[str, List[str]] = {}

    for k, v in names_tree.items():
        if isinstance(v, dict):
            _add_child(children, "", k)
            nodes.add(k)
            ends.add(k)
            _dfs_adjacency_builder(nodes, ends, children, [k], v)

    return {"nodes": nodes, "ends": ends, "children": children}


def build_adjacency_from_file(names_json_path: Path) -> Dict:
    names_tree = load_names_tree(names_json_path)
    return build_adjacency_from_names_tree(names_tree)


def adj_node_exists(adj: Dict, tokens: List[str]) -> bool:
    key = _path_key(tokens)
    return key in adj.get("nodes", set())


def adj_exists_exact(adj: Dict, tokens: List[str]) -> bool:
    key = _path_key(tokens)
    return key in adj.get("ends", set())


def tokens_from_sector_id(sector_id: str) -> List[str]:
    if "-" in sector_id:
        tokens = [t for t in sector_id.split("-") if t]
        return tokens
    if sector_id and sector_id[0].isalpha():
        toks = tokenize_letter_prefixed_compact(sector_id)
        return toks or []
    # numeric only: caller is expected to supply prefix context separately
    return []


