#!/usr/bin/env bash
# Launch one run on Kaggle:  kaggle/push.sh 08-prepare-scans-1
#
# Reads kaggle/<name>.json, takes the notebook it points to, fills in the values listed under
# "params", and sends it to Kaggle, which runs it from top to bottom.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; meta="$here/$1.json"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
python3 - "$meta" "$tmp" <<'PY'
import ast, json, os, sys
meta_path, tmp = sys.argv[1:]
m = json.load(open(meta_path))
src = os.path.normpath(os.path.join(os.path.dirname(meta_path), m["code_file"]))
params = m.pop("params", {})
nb = json.load(open(src))
for name, value in params.items():
    # Replace the whole `NAME = ...` line, even when the value runs over several lines.
    hits = 0
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        cell_src = "".join(c["source"])
        if cell_src.startswith("%%"):
            continue
        lines = cell_src.splitlines(keepends=True)
        for node in ast.parse(cell_src).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", None) == name:
                lines[node.lineno - 1:node.end_lineno] = [f"{name} = {value!r}\n"]
                hits += 1
                break
        c["source"] = lines
        ast.parse("".join(lines))                     # stop here if the result isn't valid Python
    if hits != 1:
        sys.exit(f"{name}: expected to find it once in {os.path.basename(src)}, found it {hits} times")
    print(f"{name} = {value!r}")
m["code_file"] = os.path.basename(src)
json.dump(nb, open(os.path.join(tmp, m["code_file"]), "w"), indent=1, ensure_ascii=False)
json.dump(m, open(os.path.join(tmp, "kernel-metadata.json"), "w"), indent=2)
PY
python3 -m kaggle kernels push -p "$tmp" "${@:2}"
