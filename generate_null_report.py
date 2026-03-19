"""
Generate an HTML page to review unmapped spell IDs (null entries).

Usage:
    python generate_null_report.py

Outputs:
    data/spell_id_map_nulls.html
"""

from __future__ import annotations

import json
from pathlib import Path

MAP_PATH = Path("data/spell_id_map.json")
MANIFEST_PATH = Path("data/icon_manifest.json")
RAW_ICONS_DIR = Path("data/raw_icons")
OUTPUT_PATH = Path("data/spell_id_map_nulls.html")


def main() -> None:
    if not MAP_PATH.exists():
        raise FileNotFoundError(f"{MAP_PATH} not found. Run build_spell_id_map.py first.")

    with open(MAP_PATH, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    name_to_icon: dict[str, str] = {}
    for filename, info in manifest.items():
        name = info.get("spell_name_en")
        if name and name not in name_to_icon:
            icon_path = RAW_ICONS_DIR / filename
            if icon_path.exists():
                rel_path = icon_path.relative_to(OUTPUT_PATH.parent)
                name_to_icon[name] = rel_path.as_posix()

    null_items = [(name, sid) for name, sid in mapping.items() if sid is None]

    rows = []
    for idx, (name, _) in enumerate(null_items, start=1):
        icon_src = name_to_icon.get(name, "")
        icon_html = f"<img src='{icon_src}' alt='{name}' class='icon'>" if icon_src else ""
        rows.append(
            f"<tr>"
            f"<td>{idx}</td>"
            f"<td class='icon-cell'>{icon_html}</td>"
            f"<td class='name'>{name}</td>"
            f"<td><input type='text' placeholder='输入 SPELL ID'></td>"
            f"</tr>"
        )

    html = f"""<!doctype html>
<html lang=\"zh-CN\">
<head>
  <meta charset=\"utf-8\">
  <title>未匹配法术 ID 列表</title>
  <style>
    body {{ font-family: "Segoe UI", Arial, sans-serif; padding: 20px; background: #0f1117; color: #e6e6e6; }}
    h1 {{ margin-bottom: 8px; }}
    .tip {{ color: #9aa4b2; margin-bottom: 16px; }}
    table {{ border-collapse: collapse; width: 100%; background: #151a24; }}
    th, td {{ border: 1px solid #2b3240; padding: 8px; text-align: left; }}
    th {{ background: #1e2430; position: sticky; top: 0; }}
    input {{ width: 100%; padding: 6px; border-radius: 4px; border: 1px solid #3b4456; background: #0f1117; color: #e6e6e6; }}
    .name {{ font-weight: 600; white-space: nowrap; }}
    .icon-cell {{ width: 42px; text-align: center; }}
    .icon {{ width: 32px; height: 32px; image-rendering: pixelated; }}
  </style>
</head>
<body>
  <h1>未匹配的法术（null）</h1>
  <div class=\"tip\">共 {len(null_items)} 条。请对照 spell_mapping.md 手动填写 SPELL ID。</div>
  <table>
    <thead>
      <tr>
        <th>#</th>
        <th>图标</th>
        <th>模型输出名称</th>
        <th>填写 SPELL ID</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows)}
    </tbody>
  </table>
</body>
</html>"""

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"Generated: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
