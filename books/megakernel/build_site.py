#!/usr/bin/env python3
"""Build the offline reader data from the two Megakernel chapters."""
from __future__ import annotations

import json
import pathlib
import re
from datetime import datetime

ROOT = pathlib.Path(__file__).resolve().parent
TEXTBOOK = ROOT / "textbook"
DOCS_DATA = ROOT.parents[1] / "public" / "books" / "megakernel" / "data"

DEEPGEMM = "https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf"
INC = "deep_gemm/include/deep_gemm/"
KERNEL = INC + "impls/sm100_fp8_fp4_mega_moe_inference.cuh"
SCHEDULER = INC + "scheduler/mega_moe/inference.cuh"
LAYOUT = INC + "layout/mega_moe_inference.cuh"
MEMORY = INC + "ptx/ld_st.cuh"
SOURCES = {
    "SymmetricBuffer": ("deep_gemm/mega_moe/symmetric_buffer.py", 14, 45),
    "TaskInfo": (SCHEDULER, 100, 141),
    "L2KBlockDependency": (SCHEDULER, 151, 178),
    "red_add_rel_sys": (MEMORY, 401, 407),
    "tcgen05": (INC + "ptx/tcgen05.cuh", 40, 83),
    "MegaMoEInferenceSymmetricBuffer": ("deep_gemm/mega_moe/inference.py", 13, 58),
    "bf16_mega_gate": ("csrc/apis/mega_gate.hpp", 62, 82),
    "fetch_expert_recv_count": (SCHEDULER, 303, 334),
    "create_task": (SCHEDULER, 336, 369),
    "get_num_l1_warmup_waves": (SCHEDULER, 20, 47),
    "source_token_topk_idx": (LAYOUT, 96, 100),
    "TokenSrcMetadata": (LAYOUT, 52, 62),
    "get_umma_aligned_valid_m": (SCHEDULER, 134, 137),
    "get_block_config_for_mega_moe_inference": ("csrc/jit_kernels/heuristics/mega_moe_inference.hpp", 92, 128),
    "l1_full_count": (LAYOUT, 89, 93),
    "l2_full_mask": (LAYOUT, 89, 93),
    "combine_ready_count": (LAYOUT, 80, 82),
    "red_xor_rel": (MEMORY, 373, 375),
    "ld_acq_gpu": (MEMORY, 425, 429),
    "fence_async_global": (MEMORY, 108, 110),
    "nvlink_barrier": (INC + "comm/barrier.cuh", 54, 94),
    "_transpose_sf_for_utccp": ("deep_gemm/mega_moe/utils.py", 4, 16),
    "bench_kineto": ("deep_gemm/testing/bench.py", 86, 157),
    "Weight Prefetch": (KERNEL, 849, 900),
    "setmaxnreg": (KERNEL, 338, 356),
}

PART_DEFS = [
    ("core", "核心正文", [
        "00_主线导读_从零演化出Megakernel.md",
        "01_DeepGEMM_MegaMoE实战拆解.md",
    ]),
]

SYMBOL_SPECS = [
    ("SymmetricBuffer", "专家并行", "管理同一进程组的对称缓冲与对端基址"),
    ("TaskInfo", "任务调度", "记录专家、阶段、行块、列簇与有效行数"),
    ("L2KBlockDependency", "数据依赖", "按归约块检查第一层输出的就绪位"),
    ("red_add_rel_sys", "内存序", "以系统域释放语义累加对端通知"),
    ("tcgen05", "矩阵计算", "Blackwell 张量计算指令族，支持双线程块协作"),
    ("MegaMoEInferenceSymmetricBuffer", "专家并行", "提供输入、尺度和路由张量视图"),
    ("bf16_mega_gate", "专家并行", "上游路由选择，产生专家编号和权重"),
    ("fetch_expert_recv_count", "任务调度", "汇总到达计数，按专家计算行块数"),
    ("create_task", "任务调度", "从池中块号查找专家和有效行数"),
    ("get_num_l1_warmup_waves", "任务调度", "计算交错发射前需要预热的波数"),
    ("source_token_topk_idx", "数据依赖", "保存编码后的来源词元和选择槽"),
    ("TokenSrcMetadata", "专家并行", "随输入行保存来源卡、词元号和选择槽，供 L2 写回"),
    ("get_umma_aligned_valid_m", "矩阵计算", "将有效行数向上对齐到 16 的倍数，确定矩阵指令形状"),
    ("get_block_config_for_mega_moe_inference", "任务调度", "按预期路由行数选择行块容量和归约块宽度"),
    ("l1_full_count", "数据依赖", "按物理槽累计完成的行数，含填充"),
    ("l2_full_mask", "数据依赖", "按列块翻转就绪位，代际交替"),
    ("combine_ready_count", "数据依赖", "等待所选专家所在卡完成回写"),
    ("red_xor_rel", "内存序", "以释放语义翻转就绪位"),
    ("ld_acq_gpu", "内存序", "在设备域以获取语义读取位图"),
    ("fence_async_global", "内存序", "衔接全局内存访问与异步搬运"),
    ("nvlink_barrier", "专家并行", "通过系统域信号完成跨卡会合"),
    ("_transpose_sf_for_utccp", "矩阵计算", "重排权重的块尺度以便送入张量内存"),
    ("bench_kineto", "性能分析", "按内核名称筛选融合调用并计时"),
    ("Split-K", "任务调度", "拆分归约维度以增加并行任务"),
    ("Backfilling", "任务调度", "把已就绪的任务填入尾波空位"),
    ("Weight Prefetch", "矩阵计算", "在激活到达前预取权重"),
    ("griddepcontrol", "任务调度", "控制程序化依赖启动的内核交接"),
    ("setmaxnreg", "矩阵计算", "动态调整线程束组的寄存器配额"),
]

HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$", re.MULTILINE)


def extract_title(md: str, fallback: str) -> str:
    for line in md.splitlines():
        s = line.strip()
        if s.startswith("# "):
            return s[2:].strip()
    return fallback.replace(".md", "")


def short_label(filename: str) -> str:
    if filename == "00_主线导读_从零演化出Megakernel.md":
        return "00 · 主线导读：从零演化出 Megakernel"
    if filename == "01_DeepGEMM_MegaMoE实战拆解.md":
        return "01 · DeepGEMM MegaMoE 实战拆解"
    return pathlib.Path(filename).stem


def build() -> None:
    chapters = []
    parts_out = []
    chapter_texts: dict[str, str] = {}

    for part_id, part_title, files in PART_DEFS:
        ch_ids = []
        for fname in files:
            p = TEXTBOOK / fname
            if not p.exists():
                raise FileNotFoundError(f"Missing chapter file: {p}")
            md = p.read_text(encoding="utf-8")
            cid = fname.replace(".md", "")
            lines = len(md.splitlines())
            kb = round(len(md.encode("utf-8")) / 1024, 1)
            headings = []
            for m in HEADING_RE.finditer(md):
                lvl = len(m.group(1))
                if lvl in (2, 3):
                    headings.append({"level": lvl, "text": m.group(2).strip()})
            chapters.append({
                "id": cid,
                "filename": fname,
                "partId": part_id,
                "partTitle": part_title,
                "label": short_label(fname),
                "title": extract_title(md, fname),
                "lines": lines,
                "kb": kb,
                "headings": headings,
                "markdown": md,
            })
            chapter_texts[cid] = md
            ch_ids.append(cid)
        parts_out.append({"id": part_id, "title": part_title, "chapters": ch_ids})

    symbol_catalog = []
    for sym, cat, desc in SYMBOL_SPECS:
        matched_chapters = [
            cid for cid, txt in chapter_texts.items()
            if sym.lower() in txt.lower()
        ]
        if not matched_chapters:
            continue
        symbol_catalog.append({
            "symbol": sym,
            "category": cat,
            "desc": desc,
            "chapters": matched_chapters,
            "source": SOURCES.get(sym),
        })

    data = {
        "deepGemm": DEEPGEMM,
        "title": "Megakernel · 从三算子推演到 DeepGEMM MegaMoE",
        "builtAt": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "parts": parts_out,
        "chapters": chapters,
        "symbolCatalog": symbol_catalog,
        "gpus": [
            {"id": "h20", "name": "H20 SXM5 96G", "arch": "sm_90a", "sms": 78, "bf16": 148, "fp8": 296, "int4": 296, "bw": 4.00, "regs": 65536, "smemKb": 228},
            {"id": "h100", "name": "H100 SXM5 80G", "arch": "sm_90a", "sms": 132, "bf16": 989, "fp8": 1979, "int4": 1979, "bw": 3.35, "regs": 65536, "smemKb": 228},
            {"id": "h200", "name": "H200 SXM 141G", "arch": "sm_90a", "sms": 132, "bf16": 989, "fp8": 1979, "int4": 1979, "bw": 4.80, "regs": 65536, "smemKb": 228},
            {"id": "b200", "name": "B200 SXM 192G", "arch": "sm_100a", "sms": 148, "bf16": 2250, "fp8": 4500, "int4": 9000, "bw": 8.00, "regs": 65536, "smemKb": 228},
            {"id": "a100", "name": "A100 SXM4 80G", "arch": "sm_80", "sms": 108, "bf16": 312, "fp8": 312, "int4": 624, "bw": 2.04, "regs": 65536, "smemKb": 164},
        ],
    }

    DOCS_DATA.mkdir(parents=True, exist_ok=True)
    out_file = DOCS_DATA / "book_data.js"
    payload = "window.MEGAKERNEL_BOOK_DATA = " + json.dumps(data, ensure_ascii=False) + ";\n"
    out_file.write_text(payload, encoding="utf-8")

    total_lines = sum(c["lines"] for c in chapters)
    print(f"Built {out_file} ({out_file.stat().st_size / 1024:.1f} KB)")
    print(f"Chapters: {len(chapters)} | Total lines: {total_lines} | Symbols: {len(symbol_catalog)}")
    for c in chapters:
        print(f"  - {c['label']}: {c['lines']} lines, {c['kb']} KB")


if __name__ == "__main__":
    build()
