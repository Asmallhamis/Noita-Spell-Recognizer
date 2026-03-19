"""
Gradio web interface for Noita spell icon recognition.

Usage:
    python app.py
    # Then open http://localhost:17860
"""

import json
from pathlib import Path

import gradio as gr
from PIL import Image, ImageDraw

from inference import SpellClassifier
from wand_cropper import extract_spell_icons_with_debug

RAW_ICONS_DIR = Path("data/raw_icons")
MANIFEST_PATH = Path("data/icon_manifest.json")


def find_wiki_icon(spell_name: str, manifest: dict) -> str | None:
    """Find the wiki icon file for a given spell name."""
    for filename, info in manifest.items():
        if info["spell_name_en"].lower() == spell_name.lower():
            icon_path = RAW_ICONS_DIR / filename
            if icon_path.exists():
                return str(icon_path)
    return None


def draw_debug_boxes(image: Image.Image, boxes: list[tuple[int, int, int, int]]) -> Image.Image:
    preview = image.convert("RGB").copy()
    draw = ImageDraw.Draw(preview)
    for i, (left, top, right, bottom) in enumerate(boxes, start=1):
        draw.rectangle((left, top, right, bottom), outline=(255, 80, 80), width=2)
        draw.text((left + 2, max(0, top - 14)), str(i), fill=(255, 220, 80))
    return preview


def create_app():
    """Build and return the Gradio app."""
    classifier = SpellClassifier()

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    def predict_single(image):
        if image is None:
            return "请上传一张图片", None

        pil_image = Image.fromarray(image) if not isinstance(image, Image.Image) else image
        results = classifier.classify(pil_image, top_k=5)

        lines = ["| 排名 | 法术名称 | 置信度 |", "|:---:|:---|:---:|"]
        for i, (name, conf) in enumerate(results):
            bar = "█" * int(conf * 20)
            lines.append(f"| {i+1} | **{name}** | {conf*100:.1f}% {bar} |")
        result_text = "\n".join(lines)

        top_name = results[0][0]
        icon_path = find_wiki_icon(top_name, manifest)
        return result_text, icon_path

    def predict_wand(image):
        if image is None:
            return "请上传一张法杖截图", [], None

        pil_image = Image.fromarray(image) if not isinstance(image, Image.Image) else image

        crops, debug = extract_spell_icons_with_debug(pil_image)
        if not crops:
            return "未能找到任何法术格子。请检查截图内容。", [], None

        batch_results = classifier.classify_batch(crops, top_k=3)

        md_lines = [f"### 成功提取 {len(crops)} 个候选法术格子", ""]
        md_lines.append("| 序号 | Top-1 | Top-2 | Top-3 |")
        md_lines.append("|:---:|:---|:---|:---|")

        gallery_images = []
        low_conf_count = 0
        for i, (crop, top_k_res) in enumerate(zip(crops, batch_results), start=1):
            best_name, best_conf = top_k_res[0]
            if best_conf < 0.55:
                low_conf_count += 1
            row = [f"**{name}** ({conf*100:.1f}%)" for name, conf in top_k_res]
            while len(row) < 3:
                row.append("-")
            md_lines.append(f"| {i} | {row[0]} | {row[1]} | {row[2]} |")
            gallery_images.append((crop, f"{i}. {best_name} ({best_conf*100:.1f}%)"))

        md_lines.append("")
        md_lines.append(f"- 检测到行数: {len(debug.row_bounds)}")
        md_lines.append(f"- 检测到列候选数: {len(debug.column_bounds)}")
        md_lines.append(f"- 低置信度格子数(<55%): {low_conf_count}")
        md_lines.append("- 如果有法术被完全跳过，请先看右侧红框调试图：若红框数量就少了，说明是切割问题；若红框齐全但识别错了，说明主要是模型问题。")

        debug_image = draw_debug_boxes(pil_image, debug.crop_boxes)
        return "\n".join(md_lines), gallery_images, debug_image

    with gr.Blocks(
        title="Noita 法术图标识别器",
        theme=gr.themes.Soft(primary_hue="purple", secondary_hue="blue"),
    ) as app:
        gr.Markdown(
            "# 🔮 Noita 法术图标识别器\n"
            "上传截图，CNN 将自动识别法术。\n"
            "这版额外提供了**切割调试红框图**，方便判断到底是分割漏了，还是模型认错了。"
        )

        with gr.Tabs():
            with gr.TabItem("单张法术识别"):
                with gr.Row():
                    with gr.Column(scale=1):
                        input_image_single = gr.Image(label="上传单个法术图标", type="pil", height=300)
                        predict_btn_single = gr.Button("🔍 识别单图", variant="primary", size="lg")

                    with gr.Column(scale=1):
                        result_md_single = gr.Markdown(label="识别结果")
                        matched_icon_single = gr.Image(label="匹配的 Wiki 图标", type="filepath", height=200)

            with gr.TabItem("整张法杖解析 (自动切割)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        input_image_wand = gr.Image(label="上传整段法杖 UI 截图", type="pil", height=220)
                        predict_btn_wand = gr.Button("✨ 一键解析法杖", variant="primary", size="lg")
                        result_md_wand = gr.Markdown(label="解析结果")

                    with gr.Column(scale=1):
                        result_gallery_wand = gr.Gallery(
                            label="切割出的法术",
                            show_label=True,
                            elem_id="gallery",
                            columns=[4],
                            rows=[2],
                            object_fit="contain",
                            height="auto",
                        )
                        debug_preview = gr.Image(label="切割调试图（红框）", type="pil", height=260)

        example_dir = RAW_ICONS_DIR
        if example_dir.exists():
            example_files = sorted(example_dir.glob("*.png"))[:12]
            if example_files:
                gr.Examples(
                    examples=[[str(f)] for f in example_files],
                    inputs=[input_image_single],
                    label="示例单图标（来自 Wiki）",
                )

        predict_btn_single.click(
            fn=predict_single,
            inputs=[input_image_single],
            outputs=[result_md_single, matched_icon_single],
        )
        predict_btn_wand.click(
            fn=predict_wand,
            inputs=[input_image_wand],
            outputs=[result_md_wand, result_gallery_wand, debug_preview],
        )

    return app


if __name__ == "__main__":
    app = create_app()
    app.launch(server_name="0.0.0.0", server_port=17860)
