/* Counts for the two fixed EP8 examples. No timing model is used for scheduling. */
const MegaMoEModel = (() => {
  "use strict";
  const ranks = 8, topk = 6, smCount = 148, capacity = smCount / 2;
  const align = (n, m) => Math.ceil(n / m) * m;
  const sizes = [16, 32, 64, 128, 192, 240];

  // DeepGEMM PR #316, mean over ranks. Each tuple: tokens/rank, µs, speedup vs legacy.
  const models = {
    pro: {
      name: "V4-Pro", experts: 384, hidden: 7168, intermediate: 3072,
      data: [[1, 108.1, 1.61], [512, 369.6, 1.54], [8192, 2818.5, 1.50], [32768, 10655.2, 1.54]],
    },
    flash: {
      name: "V4-Flash", experts: 256, hidden: 4096, intermediate: 2048,
      data: [[1, 56.5, 1.96], [512, 146.5, 1.73], [8192, 1283.1, 1.56], [32768, 4855.5, 1.62]],
    },
  };

  // csrc/jit_kernels/heuristics/mega_moe_inference.hpp:92–127.
  function blockHeight(mean, local) {
    if (mean <= 10) return 16;
    if (mean <= 24) return 32;
    const target = mean + Math.sqrt(mean);
    let blocks = Math.ceil(target / 240);
    if (blocks === 1 && target > 192 && local < 14) blocks = 2;
    return sizes.find(h => h >= 64 && blocks * h >= target);
  }

  function expertRows(n, height) {
    const count = Math.ceil(n / height);
    if (!count) return [];
    const stride = align(Math.ceil(n / count), 16);
    return Array.from({ length: count }, (_, j) => Math.min(stride, n - j * stride));
  }

  // scheduler/mega_moe/inference.cuh:20–87,325–333. One global wave = 74 CTA pairs.
  function warmupFloor(blocks, a, b) {
    const first = Math.ceil(Math.ceil(capacity / b) * a / capacity);
    const backlog = (blocks - 1) * Math.max(0, a - b);
    return Math.max(first, Math.ceil((a + backlog) / capacity) + 1);
  }

  // Both FP8 shapes use single-token pulls. Python aligns the requested 8192 to 9600.
  function ringCapacity(local, height, a, b) {
    const maxTokens = align(8192, 1920);
    const maxLiveTokens = Math.max(...sizes.map(m => {
      const blocks = Math.ceil(maxTokens * ranks * topk / m) + local;
      const issued = Math.min(blocks * a, warmupFloor(blocks, a, b) * capacity);
      const live = Math.ceil(issued / a);
      const growth = Math.ceil(blocks * Math.max(b - a, 0) / b);
      const margin = Math.ceil(capacity / Math.min(a, b));
      return m * Math.min(blocks, live + growth + margin);
    }));
    return align(maxLiveTokens, 1920) / height;
  }

  function schedule(blocks, a, b, ring) {
    const l1 = blocks * a, l2 = blocks * b;
    const waves1 = Math.ceil(l1 / capacity), waves2 = Math.ceil(l2 / capacity);
    const floor = blocks ? warmupFloor(blocks, a, b) : 0;
    let warmup = Math.min(waves1, floor);
    if (waves1 > 1 && waves1 <= floor + 2 && blocks <= ring) {
      warmup = Math.max(warmup, Math.min(3, waves1 - 1));
    }
    return { blocks, l1, l2, waves1, waves2, floor, warmup };
  }

  // Fixed 4 dispatch warps, 8 epilogue warps, FP8 activations, FP4 weights.
  function memory(model, height) {
    const store = height <= 16 ? 8 : height <= 64 ? 16 : height <= 192 ? 32 : 40;
    const pull = model.hidden === 7168 ? 3584 : 4096;
    const dispatch = align(model.experts * 4, 1024) + align(4 * pull, 1024);
    const output = align(2 * store * 128 * 2, 1024);
    const fixed = dispatch + output + store * 8 * 4 + 28 * 8 + 2 * 32 + 4;
    const stage = (height / 2 + 128) * 128 + (align(height, 128) + 128) * 4 + 16;
    return { fixed, stage, stages: Math.floor((232448 - fixed) / stage) };
  }

  // A synthetic histogram. Assign complete Top-6 groups so no token needs a duplicate expert.
  function simulate(key, tokens, mode, percent, shared) {
    const model = models[key];
    const local = model.experts / ranks;
    const mean = tokens * topk / local;
    const height = blockHeight(mean, local);
    const a = 2 * model.intermediate / 256, b = model.hidden / 256;
    const ring = ringCapacity(local, height, a, b);
    const moved = mode === "even" ? 0 : Math.round(tokens * percent / 100);
    const cards = Array.from({ length: ranks }, (_, rank) => {
      // Spread regular groups cyclically across the local experts. Divert the rest
      // either to six experts on the same rank or to all experts on rank zero.
      const regular = (tokens - moved + (mode === "rank" && rank === 0 ? ranks * moved : 0)) * topk;
      const rows = Array.from({ length: local }, (_, e) =>
        Math.floor(regular / local) + Number(e < regular % local) +
        (mode === "expert" && e < topk ? moved : 0));
      const n = rows.reduce((sum, count) => sum + count, 0);
      const blocks = rows.reduce((sum, count) => sum + Math.ceil(count / height), 0);
      return { rank, rows, n, ...schedule(blocks, a, b, ring) };
    });
    const sharedBlocks = shared ? Math.ceil(tokens / height) : 0;
    return { model, tokens, moved, mean, local, height, a, b, cards, ring, ...memory(model, height),
      sharedL1: sharedBlocks * a, sharedL2: sharedBlocks * b };
  }

  return { models, ranks, topk, smCount, capacity, simulate, expertRows, blockHeight };
})();
