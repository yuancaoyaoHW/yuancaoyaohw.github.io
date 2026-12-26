# 从常驻内核到 DeepGEMM MegaMoE

[在线阅读](https://yuancaoyaohw.github.io/books/megakernel/) · [第 00 章](textbook/00_主线导读_从零演化出Megakernel.md) · [第 01 章](textbook/01_DeepGEMM_MegaMoE实战拆解.md)

第 00 章用 H20 的三算子案例推导常驻调度。第 01 章按 [DeepGEMM 的指定提交](https://github.com/deepseek-ai/DeepGEMM/tree/09e7d8e7edfb12b84042526bff814844b2c1dbbf) 讲解 SM100 的专家并行实现。示例中的路由和实收行数用于教学。

- [完整执行时间线](https://yuancaoyaohw.github.io/books/megakernel/#ch:01_DeepGEMM_MegaMoE实战拆解@sec-6) 支持分步查看、模拟等待和调整对端通知时间。
- [EP8 性能分析](https://yuancaoyaohw.github.io/books/megakernel/#ch:01_DeepGEMM_MegaMoE实战拆解@sec-7) 对照 [上游 PR #316](https://github.com/deepseek-ai/DeepGEMM/pull/316) 的四档批量。耗时与加速比来自上游，节省比例按加速比折算。
- [SM100 调度实验室](https://yuancaoyaohw.github.io/books/megakernel/#lab:sm100) 按 148 个 SM、每簇 2 个 CTA 模拟行块和任务数，不预测微秒耗时。

## 更新正文

修改 `textbook/` 中的 Markdown 后，在仓库根目录运行以下命令。

```sh
python3 books/megakernel/build_site.py
node --test books/megakernel/test-book.cjs
npm run build
```

将生成的 `public/books/megakernel/data/book_data.js` 与正文一起提交。阅读器、图示和实验室位于 `public/books/megakernel/`。首页和书架使用 `src/content/books/megakernel.json`。调整二、三级标题顺序后，检查两章中的 `@sec-N` 链接。
