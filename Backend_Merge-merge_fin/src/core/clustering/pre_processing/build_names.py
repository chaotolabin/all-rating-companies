import json
from . import io

INPUT_NAMES = io.input_name_txt()
INPUT_EMBEDDINGS = io.input_embedding_txt()
OUTPUT_NAMES = io.names_json_path()


def parse_line(line: str):
    if "-Tên ngành:" not in line:
        return None
    left, right = line.split("-Tên ngành:", 1)
    code_chain = left.strip()
    name = right.strip()
    if not code_chain:
        return None
    tokens = code_chain.split('-')
    return tokens, name


def insert_names(tree: dict, tokens: list[str], name: str) -> None:
    node = tree
    for index, token in enumerate(tokens):
        if token not in node:
            node[token] = {}
        if index == len(tokens) - 1:
            node[token]["name"] = name
        node = node[token]


def build_tree(lines: list[str]):
    names_tree: dict = {}
    token_paths: list[list[str]] = []
    for raw in lines:
        raw = raw.rstrip('\n')
        parsed = parse_line(raw)
        if not parsed:
            continue
        tokens, name = parsed
        insert_names(names_tree, tokens, name)
        token_paths.append(tokens)
    return names_tree, token_paths


def parse_embedding_line(text: str):
    s = text.strip()
    if not s:
        return None
    try:
        value = json.loads(s)
        if isinstance(value, list):
            return value
    except Exception:
        pass
    if "," in s:
        parts = [p.strip() for p in s.split(",") if p.strip()]
    else:
        parts = s.split()
    out = []
    for p in parts:
        try:
            out.append(float(p))
        except Exception:
            continue
    return out if out else None


def attach_embeddings(names_tree: dict, token_paths: list[list[str]]):
    if not INPUT_EMBEDDINGS.exists():
        return
    with INPUT_EMBEDDINGS.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= len(token_paths):
                break
            embedding = parse_embedding_line(line)
            if embedding is None:
                continue
            node = names_tree
            for token in token_paths[idx]:
                nxt = node.get(token)
                if not isinstance(nxt, dict):
                    nxt = {}
                    node[token] = nxt
                node = nxt
            node["embedding"] = embedding


def main() -> None:
    text_lines = io.read_text_lines(INPUT_NAMES)
    names_tree, token_paths = build_tree(text_lines)
    attach_embeddings(names_tree, token_paths)
    io.write_json(OUTPUT_NAMES, names_tree, indent=2)


if __name__ == "__main__":
    main()


