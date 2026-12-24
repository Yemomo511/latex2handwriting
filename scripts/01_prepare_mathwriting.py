#!/usr/bin/env python3
"""
MathWriting 手写公式配对数据准备脚本。

业务背景：
    老师模型（FLUX.1-Kontext-dev）采用“印刷体参考图 -> 手写体目标图”的图像编辑范式。
    本脚本将 Google 开源 MathWriting 数据集中的真实手写笔画渲染为目标图，同时将对应的
    LaTeX 源码通过 matplotlib 渲染为标准印刷体参考图，并对双图执行紧裁切与统一画布居中对齐，
    直接输出符合 ostris/ai-toolkit 规范的训练目录与 OCR 评测清单。

使用示例：
    1. 本地冒烟测试（不下载外网数据集，内置示例验证渲染与目录对齐）：
       python scripts/01_prepare_mathwriting.py --dry-run-synthetic --output-dir ./data/demo_smoke

    2. Colab 正式拉取 MathWriting 构造 1600 训练 + 100 评测样本：
       python scripts/01_prepare_mathwriting.py --train-count 1600 --eval-count 100 --output-dir /content/drive/MyDrive/latex2handwriting/data/mathwriting_v1
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from tqdm import tqdm

# 在无图形界面的服务器/Colab 环境中强制使用 Agg 后端渲染公式，避免弹窗报错
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# 统一的默认编辑指令（FLUX.1-Kontext 对英文指令遵循最稳定，这里固定描述白底黑笔手写风格）
DEFAULT_EDIT_PROMPT = (
    "Rewrite the printed mathematical formula into natural neat handwritten black gel pen strokes "
    "on clean white paper, keeping every mathematical symbol, subscript, superscript, and fraction "
    "strictly accurate."
)


def setup_logger() -> logging.Logger:
    """初始化带统一标签与可视级别的中文日志器。"""
    logger = logging.getLogger("DataPrep")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger


def render_latex_to_image(
    latex: str,
    dpi: int = 240,
    font_size: int = 36,
) -> Image.Image | None:
    """
    将单条 LaTeX 公式渲染为白底黑字的印刷体图片。

    Args:
        latex: 原始 LaTeX 字符串（可带或不带首尾 $ 符号）。
        dpi: 渲染清晰度，240 以上可保证上下标锐利不发虚。
        font_size: 公式基础字号。

    Returns:
        成功返回 RGB 格式的 PIL.Image；遇到 matplotlib mathtext 不支持的复杂宏时返回 None。
    """
    cleaned = latex.strip()
    if not cleaned:
        return None
    if not (cleaned.startswith("$") and cleaned.endswith("$")):
        cleaned = f"${cleaned}$"

    fig = plt.figure(figsize=(8, 3), dpi=dpi)
    fig.patch.set_facecolor("white")
    try:
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            cleaned,
            fontsize=font_size,
            color="black",
            ha="center",
            va="center",
        )
        fig.canvas.draw()
        # 从 Agg 缓冲直接取出 RGBA 像素，避免磁盘临时文件 IO 开销
        rgba = np.asarray(fig.canvas.buffer_rgba())
        return Image.fromarray(rgba).convert("RGB")
    except Exception:
        # MathWriting 中少量冷门宏（如自定义环境）mathtext 无法直接解析，交由上层过滤统计
        return None
    finally:
        plt.close(fig)


def render_strokes_to_image(
    strokes: Sequence[Sequence[Sequence[float]]],
    stroke_width: int = 5,
    padding: int = 24,
    scale_target_height: int = 220,
) -> Image.Image | None:
    """
    将 MathWriting 的矢量笔画轨迹渲染为抗锯齿的白底黑笔手写图。

    Args:
        strokes: 笔画列表，每条笔画为若干 (x, y) 或 (x, y, t) 点组成的序列。
        stroke_width: 基准笔迹粗细（像素）。
        padding: 渲染画布边缘留白。
        scale_target_height: 归一化后的笔迹目标高度，保证不同采样设备分辨率下的粗细一致。

    Returns:
        成功返回 RGB 格式 PIL.Image；笔画为空或退化为单点时返回 None。
    """
    all_x: list[float] = []
    all_y: list[float] = []
    parsed_strokes: list[list[tuple[float, float]]] = []

    for stroke in strokes:
        pts: list[tuple[float, float]] = []
        for pt in stroke:
            if len(pt) < 2:
                continue
            x, y = float(pt[0]), float(pt[1])
            if math.isfinite(x) and math.isfinite(y):
                pts.append((x, y))
                all_x.append(x)
                all_y.append(y)
        if pts:
            parsed_strokes.append(pts)

    if not all_x or not all_y:
        return None

    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    raw_w = max(max_x - min_x, 1e-3)
    raw_h = max(max_y - min_y, 1e-3)

    # 先按 2 倍超采样绘制再下采样，模拟中性笔边缘抗锯齿质感
    supersample = 2
    scale = (scale_target_height / raw_h) * supersample
    # 防止极扁公式（如单条横线）宽度爆炸
    max_width_px = 1800 * supersample
    if raw_w * scale > max_width_px:
        scale = max_width_px / raw_w

    pad = padding * supersample
    canvas_w = int(math.ceil(raw_w * scale)) + pad * 2
    canvas_h = int(math.ceil(raw_h * scale)) + pad * 2

    img = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(img)
    line_w = max(2, stroke_width * supersample)
    ink_color = (20, 20, 24)  # 略带深炭黑而非纯 #000000，更接近真实中性笔墨水

    for pts in parsed_strokes:
        scaled_pts = [
            ((x - min_x) * scale + pad, (y - min_y) * scale + pad)
            for x, y in pts
        ]
        if len(scaled_pts) == 1:
            cx, cy = scaled_pts[0]
            r = line_w / 2.0
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=ink_color)
        else:
            draw.line(scaled_pts, fill=ink_color, width=line_w, joint="curve")
            # 在起笔与收笔补圆形笔帽，消除折线端点锯齿
            r = line_w / 2.0
            for cx, cy in (scaled_pts[0], scaled_pts[-1]):
                draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=ink_color)

    return img.resize(
        (max(1, canvas_w // supersample), max(1, canvas_h // supersample)),
        resample=Image.Resampling.LANCZOS,
    )


def tight_crop_and_center(
    img: Image.Image,
    canvas_width: int,
    canvas_height: int,
    margin_ratio: float = 0.12,
) -> Image.Image | None:
    """
    对白底黑字图像执行紧裁切，并保持原始宽高比居中贴合到统一画布。

    之所以做紧裁切再居中，是为了消除印刷图与真实手写图之间多余的平移和缩放错位，
    同时绝不强行拉伸变形，确保分式、积分和上下标比例自然。
    """
    gray = img.convert("L")
    # 将白底反相后获取非纯白区域的最小外接框
    inverted = ImageOps.invert(gray)
    # 过滤极轻微压缩噪点
    mask = inverted.point(lambda p: 255 if p > 12 else 0)
    bbox = mask.getbbox()
    if bbox is None:
        return None

    cropped = img.crop(bbox)
    cw, ch = cropped.size
    if cw < 4 or ch < 4:
        return None

    avail_w = int(canvas_width * (1.0 - margin_ratio * 2))
    avail_h = int(canvas_height * (1.0 - margin_ratio * 2))
    scale = min(avail_w / cw, avail_h / ch)
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))

    resized = cropped.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    offset_x = (canvas_width - new_w) // 2
    offset_y = (canvas_height - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return canvas


def extract_latex_and_strokes(sample: dict[str, Any]) -> tuple[str | None, Any]:
    """
    兼容不同 HuggingFace MathWriting 镜像的字段命名，提取 (latex, strokes/image)。
    优先采用 normalized_label，并自动跳过纯单符号（symbols）样本。
    """
    if sample.get("source") == "symbols":
        return None, None

    latex = (
        sample.get("normalized_label")
        or sample.get("normalized_latex")
        or sample.get("latex")
        or sample.get("label")
        or sample.get("text")
    )
    if not isinstance(latex, str):
        return None, None

    # 优先读取原生矢量笔画，若镜像直接存了 PIL Image 则交由上层分支处理
    strokes = sample.get("strokes") or sample.get("ink")
    if strokes is None and isinstance(sample.get("image"), Image.Image):
        return latex, sample["image"]
    return latex, strokes


def iter_synthetic_smoke_samples() -> Iterable[dict[str, Any]]:
    """
    生成少量内置模拟样本，用于在本地无网/未下载大数据集时快速验证整条渲染与落盘链路。
    """
    formulas = [
        r"\int_0^\infty e^{-x^2}\,dx = \frac{\sqrt{\pi}}{2}",
        r"\sum_{n=1}^{\infty} \frac{1}{n^2} = \frac{\pi^2}{6}",
        r"f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}",
        r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}",
        r"e^{i\pi} + 1 = 0",
        r"\nabla \cdot \mathbf{E} = \frac{\rho}{\varepsilon_0}",
    ]
    for idx, latex in enumerate(formulas):
        # 冒烟测试阶段生成几条简单波浪笔画占位，仅用于验证笔画渲染和目录结构
        strokes = [
            [(x * 8.0, 40.0 + 18.0 * math.sin(x * 0.45 + idx)) for x in range(40)],
            [(x * 8.0, 90.0 + 12.0 * math.cos(x * 0.35 + idx)) for x in range(35)],
        ]
        yield {"latex": latex, "strokes": strokes}


def iter_mathwriting_samples(dataset_name: str, split: str) -> Iterable[dict[str, Any]]:
    """以流式模式加载 HuggingFace 上的 MathWriting 数据集，避免一次性占满本地磁盘。"""
    from datasets import load_dataset

    dataset = load_dataset(dataset_name, split=split, streaming=True)
    for item in dataset:
        yield item


def save_pair(
    sample_id: str,
    source_img: Image.Image,
    target_img: Image.Image,
    prompt: str,
    source_dir: Path,
    target_dir: Path,
) -> None:
    """按 ai-toolkit 成对图像编辑目录规范写入图片与同名文本指令。"""
    source_img.save(source_dir / f"{sample_id}.png")
    target_img.save(target_dir / f"{sample_id}.png")
    (target_dir / f"{sample_id}.txt").write_text(prompt, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="拉取 MathWriting 并生成 FLUX.1-Kontext 训练所需的印刷/手写配对数据集"
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="andito/mathwriting-google",
        help="HuggingFace 数据集名称（默认 andito/mathwriting-google）",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="validation",
        help="训练集切分名（MathWriting 的 validation 含 1.5 万条纯真实人类手写完整公式，无单符号噪音）",
    )
    parser.add_argument(
        "--eval-split",
        type=str,
        default="test",
        help="评测集切分名（与训练集完全隔离，避免数据泄露）",
    )
    parser.add_argument("--train-count", type=int, default=1600, help="训练集配对数量")
    parser.add_argument("--eval-count", type=int, default=100, help="留存评测集配对数量")
    parser.add_argument("--canvas-width", type=int, default=1024, help="统一画布宽度")
    parser.add_argument("--canvas-height", type=int, default=512, help="统一画布高度")
    parser.add_argument("--min-latex-len", type=int, default=6, help="过滤过短单字符公式的最小长度")
    parser.add_argument("--max-latex-len", type=int, default=120, help="过滤过长公式的最大长度")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument(
        "--prompt",
        type=str,
        default=DEFAULT_EDIT_PROMPT,
        help="写入每条样本的编辑指令文本",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./data/mathwriting_v1"),
        help="输出根目录",
    )
    parser.add_argument(
        "--dry-run-synthetic",
        action="store_true",
        help="使用内置示例跑本地冒烟验证，不联网拉取 HuggingFace 数据集",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = setup_logger()
    random.seed(args.seed)

    train_source_dir = args.output_dir / "train" / "source"
    train_target_dir = args.output_dir / "train" / "target"
    eval_source_dir = args.output_dir / "eval" / "source"
    eval_target_dir = args.output_dir / "eval" / "target"
    for directory in (train_source_dir, train_target_dir, eval_source_dir, eval_target_dir):
        directory.mkdir(parents=True, exist_ok=True)

    target_total = 6 if args.dry_run_synthetic else (args.train_count + args.eval_count)
    train_quota = 4 if args.dry_run_synthetic else args.train_count

    logger.info(
        "🚀 开始准备配对数据 | 模式=%s | 目标样本数=%d (训练=%d, 评测=%d) | 画布=%dx%d",
        "本地冒烟" if args.dry_run_synthetic else args.dataset_name,
        target_total,
        train_quota,
        target_total - train_quota,
        args.canvas_width,
        args.canvas_height,
    )

    def process_split(
        stream: Iterable[dict[str, Any]],
        quota: int,
        start_idx: int,
        src_dir: Path,
        tgt_dir: Path,
        desc: str,
        collect_manifest: bool = False,
    ) -> tuple[int, int, int, list[dict[str, str]]]:
        """遍历单个数据集切分，渲染并落盘指定数量的配对样本。"""
        saved = 0
        skip_len = 0
        skip_render = 0
        records: list[dict[str, str]] = []
        pbar = tqdm(total=quota, desc=desc)
        for raw_sample in stream:
            if saved >= quota:
                break
            latex, handwriting_data = extract_latex_and_strokes(raw_sample)
            if not latex or handwriting_data is None:
                skip_render += 1
                continue
            if not (args.min_latex_len <= len(latex) <= args.max_latex_len):
                skip_len += 1
                continue
            printed_raw = render_latex_to_image(latex)
            if printed_raw is None:
                skip_render += 1
                continue
            if isinstance(handwriting_data, Image.Image):
                handwritten_raw = handwriting_data.convert("RGB")
            else:
                handwritten_raw = render_strokes_to_image(handwriting_data)
            if handwritten_raw is None:
                skip_render += 1
                continue
            source_aligned = tight_crop_and_center(printed_raw, args.canvas_width, args.canvas_height)
            target_aligned = tight_crop_and_center(handwritten_raw, args.canvas_width, args.canvas_height)
            if source_aligned is None or target_aligned is None:
                skip_render += 1
                continue

            saved += 1
            sample_id = f"mw_{start_idx + saved:05d}"
            save_pair(sample_id, source_aligned, target_aligned, args.prompt, src_dir, tgt_dir)
            if collect_manifest:
                records.append({"id": sample_id, "latex": latex})
            pbar.update(1)
        pbar.close()
        return saved, skip_len, skip_render, records

    if args.dry_run_synthetic:
        all_smoke = list(iter_synthetic_smoke_samples())
        tr_saved, tr_slen, tr_sren, _ = process_split(
            all_smoke[:4], 4, 0, train_source_dir, train_target_dir, "渲染训练(冒烟)"
        )
        ev_saved, ev_slen, ev_sren, eval_records = process_split(
            all_smoke[4:], 2, 4, eval_source_dir, eval_target_dir, "渲染评测(冒烟)", collect_manifest=True
        )
    else:
        tr_saved, tr_slen, tr_sren, _ = process_split(
            iter_mathwriting_samples(args.dataset_name, args.split),
            args.train_count,
            0,
            train_source_dir,
            train_target_dir,
            f"渲染训练集({args.split})",
        )
        ev_saved, ev_slen, ev_sren, eval_records = process_split(
            iter_mathwriting_samples(args.dataset_name, args.eval_split),
            args.eval_count,
            tr_saved,
            eval_source_dir,
            eval_target_dir,
            f"渲染评测集({args.eval_split})",
            collect_manifest=True,
        )

    saved_count = tr_saved + ev_saved
    skipped_len = tr_slen + ev_slen
    skipped_render = tr_sren + ev_sren

    # 将留存评测集的原始 LaTeX 落盘，后续用公式 OCR 自动评测时作为真值对照
    manifest_path = args.output_dir / "eval" / "eval_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for record in eval_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.info(
        "✅ 数据准备完成 | 成功=%d | 长度过滤=%d | 渲染跳过=%d | 输出目录=%s",
        saved_count,
        skipped_len,
        skipped_render,
        args.output_dir,
    )


if __name__ == "__main__":
    main()
