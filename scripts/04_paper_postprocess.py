#!/usr/bin/env python3
"""
手写公式纸张质感与拍照光影后处理脚本。

业务背景：
    模型本身只专注学习“白底印刷图 -> 白底逼真手写笔迹”，将纸张类型（横线作业本、
    方格纸、A4 白纸）、墨水颜色（碳素黑、蓝黑中性笔）和轻微手机拍照光影解耦到本脚本，
    既能降低小模型的训练难度，又能让用户自由切换作业纸风格。
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("PaperFX")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-7s | [%(name)s] %(message)s", "%H:%M:%S")
    )
    logger.addHandler(handler)
    return logger


def create_paper_background(
    width: int,
    height: int,
    paper_type: str = "lined",
    seed: int = 42,
) -> np.ndarray:
    """生成带轻微自然纤维纹理的纸张底图（BGR uint8）。"""
    rng = np.random.default_rng(seed)
    # 模拟略偏暖的真实纸张底色，避免刺眼的纯白
    base_color = np.array([240, 246, 250], dtype=np.float32)  # BGR
    paper = np.ones((height, width, 3), dtype=np.float32) * base_color

    # 叠加细微高斯纸纹噪点
    grain = rng.normal(0.0, 2.2, size=(height, width, 1)).astype(np.float32)
    paper = np.clip(paper + grain, 0, 255)

    if paper_type == "lined":
        line_spacing = max(48, height // 8)
        line_color = (225, 205, 185)  # 淡蓝灰色横线（BGR）
        for y in range(line_spacing, height, line_spacing):
            cv2.line(paper, (0, y), (width, y), line_color, thickness=1, lineType=cv2.LINE_AA)
    elif paper_type == "grid":
        grid_size = max(36, height // 12)
        grid_color = (228, 222, 212)
        for y in range(grid_size, height, grid_size):
            cv2.line(paper, (0, y), (width, y), grid_color, thickness=1, lineType=cv2.LINE_AA)
        for x in range(grid_size, width, grid_size):
            cv2.line(paper, (x, 0), (x, height), grid_color, thickness=1, lineType=cv2.LINE_AA)

    return paper.astype(np.uint8)


def composite_handwriting_on_paper(
    handwriting_img: Image.Image,
    paper_type: str = "lined",
    ink_style: str = "black",
    add_lighting: bool = True,
    seed: int = 42,
) -> Image.Image:
    """
    将白底手写公式以正片叠底风格自然融合到作业纸上，并可选叠加轻微台灯光影。
    """
    rgb = np.asarray(handwriting_img.convert("RGB"))
    height, width = rgb.shape[:2]

    # 提取笔迹浓度掩码：越黑的地方墨水越浓（0=空白纸面，1=最深笔迹）
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ink_alpha = np.clip((245.0 - gray) / 215.0, 0.0, 1.0)
    # 抑制背景残留的极浅灰雾，保持纸面干净
    ink_alpha[ink_alpha < 0.06] = 0.0

    # 选择墨水色温（BGR）
    ink_palette = {
        "black": np.array([34, 30, 28], dtype=np.float32),
        "blue_black": np.array([115, 58, 26], dtype=np.float32),
        "blue": np.array([175, 85, 32], dtype=np.float32),
        "pencil": np.array([105, 102, 98], dtype=np.float32),
    }
    ink_bgr = ink_palette.get(ink_style, ink_palette["black"])

    paper = create_paper_background(width, height, paper_type=paper_type, seed=seed).astype(np.float32)
    alpha_3c = ink_alpha[:, :, None]
    composited = paper * (1.0 - alpha_3c) + ink_bgr * alpha_3c

    if add_lighting:
        # 模拟左上角台灯自然照射造成的柔和明暗渐变
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        cx, cy = width * 0.25, height * 0.2
        dist = np.sqrt(((xx - cx) / width) ** 2 + ((yy - cy) / height) ** 2)
        vignette = np.clip(1.04 - 0.16 * dist, 0.84, 1.04)[:, :, None]
        composited = np.clip(composited * vignette, 0, 255)

    out_rgb = cv2.cvtColor(composited.astype(np.uint8), cv2.COLOR_BGR2RGB)
    return Image.fromarray(out_rgb)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="将白底手写公式图合成为带作业纸与光影的实拍风格图")
    parser.add_argument("--input", type=Path, required=True, help="输入的白底手写公式图片路径")
    parser.add_argument("--output", type=Path, required=True, help="输出图片路径")
    parser.add_argument(
        "--paper",
        choices=["plain", "lined", "grid"],
        default="lined",
        help="纸张类型：plain(白纸) / lined(横线本) / grid(方格本)",
    )
    parser.add_argument(
        "--ink",
        choices=["black", "blue_black", "blue", "pencil"],
        default="blue_black",
        help="墨水风格：black / blue_black / blue / pencil",
    )
    parser.add_argument("--no-lighting", action="store_true", help="关闭台灯光影渐变")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = setup_logger()
    img = Image.open(args.input)
    result = composite_handwriting_on_paper(
        img,
        paper_type=args.paper,
        ink_style=args.ink,
        add_lighting=not args.no_lighting,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)
    logger.info("✨ 已生成纸张实拍风手写图 | 纸张=%s | 墨水=%s | 输出=%s", args.paper, args.ink, args.output)


if __name__ == "__main__":
    main()
