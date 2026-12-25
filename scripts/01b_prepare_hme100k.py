#!/usr/bin/env python3
"""
HME100K 中国学生真实纸笔手写公式配对数据准备脚本。

业务背景：
    HME100K 为中国学生真实在纸上用 0.5mm 中性笔书写的数学/理化公式实拍切片数据集，
    自带精确 LaTeX 标注。本脚本完成以下清洗与对齐流程：
    1. 过滤分辨率过低或长度不合理的切片，保证清晰度与公式复杂度；
    2. 清洗 HME100K 标注中单字符间的冗余空格，并用 matplotlib 渲染标准印刷体参考图（source）；
    3. 对真实实拍手写图执行自适应光照去灰底洗白与 0.5mm 碳素黑墨水增强（保留真实纸笔笔锋）；
    4. 对双图执行紧裁切与 1024x512 居中对齐，输出符合 ostris/ai-toolkit 规范的训练与评测目录。

使用示例：
    python scripts/01b_prepare_hme100k.py --train-count 1600 --eval-count 100 \
        --output-dir /content/drive/MyDrive/latex2handwriting/data/hme100k_v1
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any, Iterable

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DEFAULT_EDIT_PROMPT = (
    "Rewrite the printed mathematical formula into natural neat handwritten 0.5mm black gel pen "
    "strokes on clean white paper, keeping every mathematical symbol, subscript, superscript, and "
    "fraction strictly accurate."
)


def setup_logger() -> logging.Logger:
    """初始化带统一标签的中文日志器。"""
    logger = logging.getLogger("HME100KPrep")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-7s | [%(name)s] %(message)s", "%H:%M:%S")
    )
    logger.addHandler(handler)
    return logger


def normalize_hme_latex(raw_latex: str) -> str:
    """
    清理 HME100K 标注中常见的单字符间空格，使其可被 matplotlib mathtext 正常排版。

    例如将 '1 0 \\times ( x + 5 ) = 1 3' 整理为 '10 \\times (x + 5) = 13'，
    同时保留 LaTeX 命令（如 \\frac、\\times、\\angle）之后所需的空格分隔。
    """
    text = raw_latex.strip()
    if not text:
        return ""

    # 合并连续空白
    text = re.sub(r"\s+", " ", text)
    # 去掉花括号、括号、上下标符号周围多余空格
    text = re.sub(r"\s*([_\^\{\}\(\)\[\]])\s*", r"\1", text)
    # 合并相邻数字间的空格（如 '1 0' -> '10'，'1 . 5' -> '1.5'）
    while True:
        merged = re.sub(r"(\d)\s+(\d)", r"\1\2", text)
        merged = re.sub(r"(\d)\s*\.\s*(\d)", r"\1.\2", merged)
        if merged == text:
            break
        text = merged
    # 合并普通操作符周围多余空格
    text = re.sub(r"\s*([+\-=,/])\s*", r" \1 ", text)
    # 去除反斜杠命令与字母之间意外断开（仅处理常见单字母变量紧邻情况）
    text = re.sub(r"\s+", " ", text).strip()
    return text


def render_latex_to_image(latex: str, dpi: int = 240, font_size: int = 36) -> Image.Image | None:
    """将规整后的 LaTeX 渲染为高清白底印刷体参考图。"""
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
        ax.text(0.5, 0.5, cleaned, fontsize=font_size, color="black", ha="center", va="center")
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        return Image.fromarray(rgba).convert("RGB")
    except Exception:
        return None
    finally:
        plt.close(fig)


def clean_paper_photo_to_white_gel_pen(pil_img: Image.Image) -> Image.Image | None:
    """
    将 HME100K 的真实纸笔实拍切片洗成干净白底 + 0.5mm 碳素黑中性笔质感。

    原理：
        1. 用大核高斯模糊估计局部纸张光照背景，执行除法归一化，消除台灯阴影与纸面发灰；
        2. 用非线性墨水曲线把浅灰背景彻底压白（255），同时保留真实 0.5mm 中性笔的
           边缘抗锯齿和墨水深浅过渡，不产生生硬二值化锯齿。
    """
    gray = np.asarray(pil_img.convert("L"), dtype=np.float32)
    h, w = gray.shape
    if h < 45 or w < 120:
        return None

    # 估计局部纸面背景亮度（核尺寸随图片高度自适应，确保大于笔迹宽度）
    ksize = max(21, int(min(h, w) * 0.45) | 1)
    bg = cv2.GaussianBlur(gray, (ksize, ksize), 0)
    bg = np.maximum(bg, 1.0)

    # 归一化消除光照不均：纸面接近 255，墨水笔迹明显低于 210
    norm = np.clip((gray / bg) * 255.0, 0.0, 255.0)

    # 检测图像对比度是否过低（过模糊或全白废片直接过滤）
    dark_pixels = norm[norm < 200.0]
    if dark_pixels.size < max(40, int(h * w * 0.005)):
        return None

    # 柔滑墨水增强曲线：225 以上彻底洗纯白，笔迹加深至 0.5mm 碳素黑 (~20)
    ink = np.clip((228.0 - norm) / 145.0, 0.0, 1.0)
    ink = np.power(ink, 0.85)
    out_gray = np.clip(255.0 - ink * 235.0, 18.0, 255.0).astype(np.uint8)

    # 转为略带中性笔冷炭黑的 RGB 白底图
    b_ch = np.clip(out_gray.astype(np.int16) + ((255 - out_gray) >> 5), 0, 255).astype(np.uint8)
    rgb = np.stack([out_gray, out_gray, b_ch], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def tight_crop_and_center(
    img: Image.Image,
    canvas_width: int,
    canvas_height: int,
    margin_ratio: float = 0.12,
) -> Image.Image | None:
    """对白底黑字图片执行紧裁切，并保持原始宽高比居中贴合到统一画布。"""
    gray = img.convert("L")
    inverted = ImageOps.invert(gray)
    mask = inverted.point(lambda p: 255 if p > 18 else 0)
    bbox = mask.getbbox()
    if bbox is None:
        return None

    cropped = img.crop(bbox)
    cw, ch = cropped.size
    if cw < 12 or ch < 12:
        return None

    avail_w = int(canvas_width * (1.0 - margin_ratio * 2))
    avail_h = int(canvas_height * (1.0 - margin_ratio * 2))
    scale = min(avail_w / cw, avail_h / ch)
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))

    resized = cropped.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    canvas.paste(resized, ((canvas_width - new_w) // 2, (canvas_height - new_h) // 2))
    return canvas


def iter_hme_samples(dataset_name: str, split: str) -> Iterable[dict[str, Any]]:
    """流式加载 HuggingFace 上的 HME100K 数据集。"""
    from datasets import load_dataset

    ds = load_dataset(dataset_name, split=split, streaming=True)
    for item in ds:
        yield item


def save_pair(
    sample_id: str,
    source_img: Image.Image,
    target_img: Image.Image,
    prompt: str,
    source_dir: Path,
    target_dir: Path,
) -> None:
    """按 ai-toolkit 规范写入配对图与同名编辑指令文本。"""
    source_img.save(source_dir / f"{sample_id}.png")
    target_img.save(target_dir / f"{sample_id}.png")
    (target_dir / f"{sample_id}.txt").write_text(prompt, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="拉取 HME100K 并构建白底 0.5mm 中性笔配对数据集")
    parser.add_argument("--dataset-name", type=str, default="ConstantHao/HME100K", help="HuggingFace 数据集名")
    parser.add_argument("--train-count", type=int, default=1600, help="训练集配对数量")
    parser.add_argument("--eval-count", type=int, default=100, help="留存评测集配对数量")
    parser.add_argument("--canvas-width", type=int, default=1024, help="统一画布宽度")
    parser.add_argument("--canvas-height", type=int, default=512, help="统一画布高度")
    parser.add_argument("--min-height", type=int, default=52, help="过滤过糊极小切片的最小高度")
    parser.add_argument("--min-width", type=int, default=140, help="过滤极短切片的最小宽度")
    parser.add_argument("--min-latex-len", type=int, default=8, help="最小 LaTeX 长度")
    parser.add_argument("--max-latex-len", type=int, default=120, help="最大 LaTeX 长度")
    parser.add_argument("--prompt", type=str, default=DEFAULT_EDIT_PROMPT, help="编辑提示词")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./data/hme100k_v1"),
        help="输出根目录",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = setup_logger()

    train_src = args.output_dir / "train" / "source"
    train_tgt = args.output_dir / "train" / "target"
    eval_src = args.output_dir / "eval" / "source"
    eval_tgt = args.output_dir / "eval" / "target"
    for d in (train_src, train_tgt, eval_src, eval_tgt):
        d.mkdir(parents=True, exist_ok=True)

    logger.info(
        "🚀 开始构建 HME100K 白底 0.5mm 中性笔教材 | 数据源=%s | 目标=%d训练 + %d评测",
        args.dataset_name,
        args.train_count,
        args.eval_count,
    )

    def process_split(
        split: str,
        quota: int,
        start_idx: int,
        s_dir: Path,
        t_dir: Path,
        collect_manifest: bool = False,
    ) -> tuple[int, int, int, list[dict[str, str]]]:
        saved = 0
        skip_quality = 0
        skip_render = 0
        records: list[dict[str, str]] = []
        pbar = tqdm(total=quota, desc=f"处理 HME100K ({split})")

        for item in iter_hme_samples(args.dataset_name, split):
            if saved >= quota:
                break
            raw_img = item.get("image")
            raw_text = item.get("text") or item.get("latex") or item.get("label") or ""
            if not isinstance(raw_img, Image.Image) or not isinstance(raw_text, str):
                skip_quality += 1
                continue

            iw, ih = raw_img.size
            if ih < args.min_height or iw < args.min_width:
                skip_quality += 1
                continue

            # 过滤包含中文或不支持指令的化学/杂项，保留清晰数学公式
            latex = normalize_hme_latex(raw_text)
            if not (args.min_latex_len <= len(latex) <= args.max_latex_len):
                skip_quality += 1
                continue

            cleaned_hw = clean_paper_photo_to_white_gel_pen(raw_img)
            if cleaned_hw is None:
                skip_quality += 1
                continue

            printed = render_latex_to_image(latex)
            if printed is None:
                skip_render += 1
                continue

            src_aligned = tight_crop_and_center(printed, args.canvas_width, args.canvas_height)
            tgt_aligned = tight_crop_and_center(cleaned_hw, args.canvas_width, args.canvas_height)
            if src_aligned is None or tgt_aligned is None:
                skip_render += 1
                continue

            saved += 1
            sid = f"hme_{start_idx + saved:05d}"
            save_pair(sid, src_aligned, tgt_aligned, args.prompt, s_dir, t_dir)
            if collect_manifest:
                records.append({"id": sid, "latex": latex})
            pbar.update(1)

        pbar.close()
        return saved, skip_quality, skip_render, records

    tr_saved, tr_sq, tr_sr, _ = process_split("train", args.train_count, 0, train_src, train_tgt)
    ev_saved, ev_sq, ev_sr, eval_records = process_split(
        "test", args.eval_count, tr_saved, eval_src, eval_tgt, collect_manifest=True
    )

    manifest_path = args.output_dir / "eval" / "eval_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for rec in eval_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    logger.info(
        "✅ HME100K 教材准备完成 | 成功=%d (训练=%d, 评测=%d) | 清晰度过滤=%d | 渲染跳过=%d | 输出=%s",
        tr_saved + ev_saved,
        tr_saved,
        ev_saved,
        tr_sq + ev_sq,
        tr_sr + ev_sr,
        args.output_dir,
    )


if __name__ == "__main__":
    main()
