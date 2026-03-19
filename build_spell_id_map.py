"""
Build mapping from model class names to Noita spell IDs.

Usage:
    python build_spell_id_map.py

Outputs:
    data/spell_id_map.json
    data/spell_id_map_report.md
"""

from __future__ import annotations

import json
import re
from pathlib import Path

MANIFEST_PATH = Path("data/icon_manifest.json")
CLASS_NAMES_PATH = Path("models/class_names.json")
SPELL_MAPPING_PATH = Path("spell_mapping.md")
OUTPUT_MAP_PATH = Path("data/spell_id_map.json")
OUTPUT_REPORT_PATH = Path("data/spell_id_map_report.md")


def normalize_name(name: str) -> str:
    name = name.strip().lower()
    if name.endswith(" icon"):
        name = name[: -len(" icon")]
    name = name.replace("-", " ").replace("/", " ")
    name = re.sub(r"\(.*?\)", "", name)
    name = re.sub(r"[^a-z0-9\s]", " ", name)
    name = re.sub(r"\s+", " ", name).strip()
    name = name.replace(" ", "_")
    return name.upper()


def load_spell_ids() -> list[str]:
    ids: list[str] = []
    with open(SPELL_MAPPING_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("SPELL ID") or line.startswith("---"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if parts and parts[0] and " " not in parts[0]:
                ids.append(parts[0])
    return ids


def load_class_names() -> list[str]:
    if CLASS_NAMES_PATH.exists():
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    class_names = [info["spell_name_en"] for info in manifest.values()]
    return sorted(set(class_names))


def main() -> None:
    spell_ids = load_spell_ids()
    spell_id_set = set(spell_ids)
    spell_id_norm_map = {normalize_name(sid): sid for sid in spell_ids}

    class_names = load_class_names()
    mapped: dict[str, str | None] = {}
    matched = 0

    for name in class_names:
        normalized = normalize_name(name)
        spell_id = None
        if normalized in spell_id_set:
            spell_id = normalized
        elif normalized in spell_id_norm_map:
            spell_id = spell_id_norm_map[normalized]
        mapped[name] = spell_id
        if spell_id:
            matched += 1

    unmatched = [name for name, sid in mapped.items() if sid is None]

    OUTPUT_MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(mapped, f, ensure_ascii=False, indent=2)

    match_rate = matched / max(len(class_names), 1)
    report_lines = [
        "# 法术 ID 自动匹配报告",
        "",
        f"- 总类别数: {len(class_names)}",
        f"- 自动匹配数: {matched}",
        f"- 未匹配数: {len(unmatched)}",
        f"- 自动匹配率: {match_rate:.2%}",
        "",
        "## 未匹配的类别（需手动修正）",
    ]
    report_lines.extend([f"- {name}" for name in unmatched])

    with open(OUTPUT_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print("Done.")
    print(f"Matched {matched}/{len(class_names)} ({match_rate:.2%})")
    print(f"Mapping saved to: {OUTPUT_MAP_PATH}")
    print(f"Report saved to: {OUTPUT_REPORT_PATH}")


if __name__ == "__main__":
    main()
