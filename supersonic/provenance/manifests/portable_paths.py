import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MAP = json.loads(
    (ROOT / "06_MANIFESTS/PORTABLE_PATH_MAP.json").read_text()
)

def resolve_path(path, relative_to=None):
    raw = str(path)
    candidates = []

    if raw in MAP["exact_paths"]:
        candidates.append(
            ROOT / MAP["exact_paths"][raw]
        )

    p = Path(raw)

    if p.is_absolute():
        for old, new in sorted(
            MAP["prefixes"].items(),
            key=lambda item: len(item[0]),
            reverse=True
        ):
            base = Path(old)
            if p.is_relative_to(base):
                candidates.append(
                    ROOT / new / p.relative_to(base)
                )
    else:
        if relative_to is not None:
            candidates.append(Path(relative_to) / p)
        candidates.append(ROOT / p)

    for candidate in candidates:
        target = candidate.resolve()
        if target.is_relative_to(ROOT) and target.exists():
            return target

    raise FileNotFoundError(
        "Unresolved publication path: " + raw
    )
