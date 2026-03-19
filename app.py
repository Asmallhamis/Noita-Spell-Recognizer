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
SPELL_ID_MAP_PATH = Path("data/spell_id_map.json")
DEFAULT_EMPTY_THRESHOLD = 0.45

WAND2_TEMPLATE = (
    "{{Wand2\n"
    "| wandCard     = Yes\n"
    "| castDelay    = 0.17\n"
    "| rechargeTime = 0.33\n"
    "| manaMax      = 100000.00\n"
    "| manaCharge   = 100000.00\n"
    "| capacity     = {capacity}\n"
    "| spread       = 0\n"
    "| speed        = 1.00\n"
    "| spells       = {spells}\n"
    "}}"
)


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

    spell_id_map = {}
    if SPELL_ID_MAP_PATH.exists():
        with open(SPELL_ID_MAP_PATH, "r", encoding="utf-8") as f:
            spell_id_map = json.load(f)

    def predict_single(image, center_crop_ratio=1.0):
        if image is None:
            return "请上传一张图片", None

        pil_image = Image.fromarray(image) if not isinstance(image, Image.Image) else image
        results = classifier.classify(pil_image, top_k=5, center_crop_ratio=center_crop_ratio)

        lines = ["| 排名 | 法术名称 | 置信度 |", "|:---:|:---|:---:|"]
        for i, (name, conf) in enumerate(results):
            bar = "█" * int(conf * 20)
            lines.append(f"| {i+1} | **{name}** | {conf*100:.1f}% {bar} |")
        result_text = "\n".join(lines)

        top_name = results[0][0]
        icon_path = find_wiki_icon(top_name, manifest)
        return result_text, icon_path

    def predict_wand(image, layout_mode, expected_rows, crop_scale, center_crop_ratio, empty_threshold):
        if image is None:
            return "请上传一张法杖截图", [], None, ""

        pil_image = Image.fromarray(image) if not isinstance(image, Image.Image) else image

        crops, debug = extract_spell_icons_with_debug(pil_image, layout_mode=layout_mode, expected_rows=expected_rows, crop_scale=crop_scale)
        if not crops:
            return "未能找到任何法术格子。请检查截图内容。", [], None, ""

        batch_results = classifier.classify_batch(crops, top_k=3, center_crop_ratio=center_crop_ratio)

        md_lines = [f"### 成功提取 {len(crops)} 个候选法术格子", ""]
        md_lines.append("| 序号 | Top-1 | Top-2 | Top-3 |")
        md_lines.append("|:---:|:---|:---|:---|")

        gallery_images = []
        low_conf_count = 0
        empty_slots = 0
        spell_ids: list[str] = []
        unknown_names: list[str] = []
        for i, (crop, top_k_res) in enumerate(zip(crops, batch_results), start=1):
            best_name, best_conf = top_k_res[0]
            if best_conf < 0.55:
                low_conf_count += 1
            row = [f"**{name}** ({conf*100:.1f}%)" for name, conf in top_k_res]
            while len(row) < 3:
                row.append("-")
            md_lines.append(f"| {i} | {row[0]} | {row[1]} | {row[2]} |")
            gallery_images.append((crop, f"{i}. {best_name} ({best_conf*100:.1f}%)"))

            if best_conf < empty_threshold:
                spell_ids.append("")
                empty_slots += 1
            else:
                spell_id = spell_id_map.get(best_name)
                if not spell_id:
                    unknown_names.append(best_name)
                    spell_ids.append("")
                else:
                    spell_ids.append(spell_id)

        md_lines.append("")
        md_lines.append(f"- 检测到行数: {len(debug.row_bounds)}")
        md_lines.append(f"- 检测到列候选数: {len(debug.column_bounds)}")
        md_lines.append(f"- 低置信度格子数(<55%): {low_conf_count}")
        md_lines.append(f"- 低置信度判为空的格子数(<{empty_threshold:.2f}): {empty_slots}")
        if unknown_names:
            md_lines.append("- 未找到映射的法术: " + "、".join(sorted(set(unknown_names))))
        md_lines.append("- 如果有法术被完全跳过，请先看右侧红框调试图：若红框数量就少了，说明是切割问题；若红框齐全但识别错了，说明主要是模型问题。")

        debug_image = draw_debug_boxes(pil_image, debug.crop_boxes)
        spells_text = ",".join(spell_ids)
        wand_code = WAND2_TEMPLATE.format(capacity=len(spell_ids), spells=spells_text)
        return "\n".join(md_lines), gallery_images, debug_image, wand_code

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
            with gr.TabItem("整张法杖解析 (自动切割)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        input_image_wand = gr.Image(label="上传整段法杖 UI 截图", type="pil", height=220)
                        layout_mode = gr.Radio(
                            choices=[("自动检测 (Auto)", "auto"), ("原版10法术/行 (10 per row)", "10_per_row")],
                            value="auto",
                            label="排版模式",
                            info="如果截图中带有很多空法术且确定是原版10格一行的排版，请开启此模式。"
                        )
                        expected_rows = gr.Slider(
                            label="强制指定行数 (0为自动)",
                            minimum=0,
                            maximum=50,
                            value=0,
                            step=1,
                            info="默认根据截图比例猜测行数。若截图边缘留白过多导致按正方形推算不对，才需要手动填入确实的行数。"
                        )
                        crop_scale = gr.Slider(
                            label="切片缩放倍率 (推荐 1.1)",
                            minimum=0.5,
                            maximum=2.0,
                            value=1.1,
                            step=0.05,
                            info="控制切片红框的大小。如果包含边框太多，请调低此值。"
                        )
                        center_crop_ratio = gr.Slider(
                            label="中心过滤比例 (推荐 0.8)",
                            minimum=0.4,
                            maximum=1.0,
                            value=0.8,
                            step=0.05,
                            info="在发给模型前，进一步从红框中心裁剪。0.8表示只取中心80%区域，能完美过滤槽位边框。"
                        )
                        empty_threshold = gr.Slider(
                            label="低置信度判空阈值",
                            minimum=0.1,
                            maximum=0.9,
                            value=DEFAULT_EMPTY_THRESHOLD,
                            step=0.01,
                        )
                        predict_btn_wand = gr.Button("✨ 一键解析法杖", variant="primary", size="lg")
                        result_md_wand = gr.Markdown(label="解析结果")
                        wand_code_box = gr.Textbox(
                            label="可粘贴的 Wand2 代码",
                            lines=8,
                            elem_id="wand_code_box",
                        )
                        copy_wand_code = gr.Button("📋 复制代码")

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

            with gr.TabItem("单张法术识别"):
                with gr.Row():
                    with gr.Column(scale=1):
                        input_image_single = gr.Image(label="上传单个法术图标", type="pil", height=300)
                        center_crop_single = gr.Slider(
                            label="中心裁剪比例",
                            minimum=0.5,
                            maximum=1.0,
                            value=0.8,
                            step=0.05,
                            info="识别前只取图片中心区域，避开边框干扰。"
                        )
                        predict_btn_single = gr.Button("🔍 识别单图", variant="primary", size="lg")

                    with gr.Column(scale=1):
                        result_md_single = gr.Markdown(label="识别结果")
                        matched_icon_single = gr.Image(label="匹配的 Wiki 图标", type="filepath", height=200)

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
            inputs=[input_image_single, center_crop_single],
            outputs=[result_md_single, matched_icon_single],
        )
        predict_btn_wand.click(
            fn=predict_wand,
            inputs=[input_image_wand, layout_mode, expected_rows, crop_scale, center_crop_ratio, empty_threshold],
            outputs=[result_md_wand, result_gallery_wand, debug_preview, wand_code_box],
        )
        def _copy_hint(text):
            return text

        copy_wand_code.click(
            fn=_copy_hint,
            inputs=[wand_code_box],
            outputs=[wand_code_box],
        )

    return app


if __name__ == "__main__":
    app = create_app()
    app.launch(server_name="0.0.0.0", server_port=17860)
