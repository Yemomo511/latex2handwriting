# LaTeX2Handwriting：LaTeX 公式转逼真手写图（蒸馏端侧小模型）

面向大学生与科研/学习场景的轻量化手写公式生成项目。采用**“大卡训大师 → 自动质检造字帖 → 蒸馏 1B 极速学徒”**的两阶段后训练闭环，实现既具备照片级手写质感、又能部署在普通笔记本电脑上秒级出图的能力。

## 一、整体技术路线

1. **阶段 1：种子数据准备（`scripts/01_prepare_mathwriting.py`）**
   - 拉取 Google 开源 `MathWriting` 手写数学公式数据集，筛选包含分式、积分、求和、根号、上下标等结构的规整样本（1500~2000 对训练 + 100 对测试）。
   - 将真实矢量笔画渲染为高清白底手写图（`target`），对应 LaTeX 渲染为标准印刷图（`source`），统一紧裁切并居中贴合至标准画布。
2. **阶段 2：G4 微调“大师”模型（`configs/teacher_kontext_lora.yaml`）**
   - 底座：`FLUX.1-Kontext-dev`（12B 原生图像编辑 DiT），通过 `ostris/ai-toolkit` 在 Colab G4 上训练 LoRA。
   - 目标：让老师模型在严格保留每一个数学符号与上下标结构的前提下，输出风格统一、自然流畅的手写笔迹。
3. **阶段 3：批量合成“标准字帖” + OCR 自动质检（规划中）**
   - 用老师 LoRA 批量生成 5000~8000 张高对齐度手写公式图。
   - 用公式识别模型（如 `UniMERNet`）自动还原 LaTeX，过滤掉任何漏负号、丢上下标的样本，留下 100% 准确的黄金字帖。
4. **阶段 4：蒸馏 1B 极速“学徒”模型（规划中）**
   - 使用 `SD-Turbo`（`Pix2Pix-Turbo` 单步图像翻译架构）在黄金字帖上训练，压缩至 1~2GB、1 步出图（普通笔记本 < 1 秒）。
5. **阶段 5：纸张与拍照光影后处理（`scripts/04_paper_postprocess.py`）**
   - 将白底手写公式叠加至横线作业本、方格纸或 A4 白纸，支持碳素黑/蓝黑墨水色温、自然纸纹与轻微台灯光影。

## 二、目录结构

```text
latex2handwriting/
├── README.md                           # 项目说明与 Colab 训练指南
├── requirements.txt                    # 数据处理与后处理依赖
├── configs/
│   └── teacher_kontext_lora.yaml       # ai-toolkit 训练 FLUX.1-Kontext LoRA 配置
├── notebooks/
│   └── 01_train_teacher_colab.ipynb    # Colab G4 一键运行：挂载 Drive + 造数据 + 训老师
└── scripts/
    ├── 01_prepare_mathwriting.py       # MathWriting 筛选与印刷/手写配对图渲染脚本
    └── 04_paper_postprocess.py         # 作业纸底图、墨水色温与光影后处理脚本
```

## 三、如何连接 Colab G4 开始训练

### 前置准备（约 2 分钟）
1. 注册/登录 [HuggingFace](https://huggingface.co/)，生成一个 Read 权限的 Access Token（`hf_xxx`）。
2. 访问 [black-forest-labs/FLUX.1-Kontext-dev](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) 页面，点击同意模型使用协议（否则 Colab 无法拉取权重）。

### 推荐方式：Colab 网页 + 挂载 Google Drive（最稳防断连）
1. 将本项目上传到你的 GitHub 仓库（或直接把整个 `latex2handwriting` 文件夹上传到 Google Drive 的 `MyDrive/latex2handwriting`）。
2. 打开 [Google Colab](https://colab.research.google.com/)，上传并打开 `notebooks/01_train_teacher_colab.ipynb`。
3. 顶部菜单选择 **代码执行程序 → 更改运行时类型 → 选择 G4 GPU**。
4. 按顺序运行 Notebook 单元格：
   - 所有生成的数据集与每 250 步保存的 LoRA Checkpoint 都会直接写入 Google Drive，即使 Colab 断连重启也能无缝续训。

### 备选方式：SSH 隧道远程终端直连
如果你更习惯在本地终端或 IDE 直接操作远端 G4，可在 Colab 新建单元格安装并启动 `cloudflared` / `colab-ssh` 隧道，之后在本地通过 SSH 直连远端命令行执行 `scripts/` 与 `ai-toolkit` 命令。
