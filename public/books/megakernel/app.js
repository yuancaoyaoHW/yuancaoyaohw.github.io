/* GPU Persistent Kernel & Megakernel Interactive Reader Portal (100% offline, zero CORS) */
(function () {
  "use strict";

  const DATA = window.MEGAKERNEL_BOOK_DATA;
  if (!DATA) {
    document.body.innerHTML = "<p style='padding:2rem;color:#f85149'>Missing docs/data/book_data.js. Run python3 scripts/build_site.py first.</p>";
    return;
  }

  const BASE_TITLE = DATA.title;
  const STORAGE_THEME = "mkbook_theme";
  const STORAGE_READ = "mkbook_read_chapters";
  const LAB_TITLES = {
    roofline: "Lab 1 · Roofline & Crossover 模拟器",
    smbudget: "Lab 2 · SM 预算 & Wave 尾波计算器",
    symbols: "Lab 3 · PTX 内存序 & 源码符号速查",
    sm100: "Lab 4 · SM100 MegaMoE 调度实验室",
  };
  const LANG_ALIAS = {
    cuda: "cpp",
    cu: "cpp",
    cuh: "cpp",
    ptx: "cpp",
    sh: "bash",
    zsh: "bash",
    py: "python",
  };

  const chapterMap = new Map(DATA.chapters.map((c) => [c.id, c]));
  const filenameToId = new Map(DATA.chapters.map((c) => [c.filename, c.id]));

  let readSet = new Set(JSON.parse(localStorage.getItem(STORAGE_READ) || "[]"));
  let activeView = { type: "chapter", id: DATA.chapters[0]?.id };
  let lbState = { scale: 1, tx: 0, ty: 0, dragging: false, sx: 0, sy: 0, svgText: "" };
  let toastTimer = null;
  let scrollRafPending = false;

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function escapeHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function showToast(msg) {
    const el = $("#copy-toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), 1800);
  }

  function isMobileViewport() {
    return window.innerWidth <= 820;
  }

  function closeMobileSidebar() {
    $("#workspace")?.classList.remove("sidebar-open");
    $("#sidebar-backdrop")?.classList.add("hidden");
  }

  function toggleSidebar() {
    const ws = $("#workspace");
    if (!ws) return;
    if (isMobileViewport()) {
      const opening = ws.classList.toggle("sidebar-open");
      $("#sidebar-backdrop")?.classList.toggle("hidden", !opening);
    } else {
      ws.classList.toggle("sidebar-collapsed");
    }
  }

  function setChapterRead(cid, isRead) {
    if (isRead) readSet.add(cid);
    else readSet.delete(cid);
    localStorage.setItem(STORAGE_READ, JSON.stringify(Array.from(readSet)));
    updateProgress();
    const esc = CSS.escape ? CSS.escape(cid) : cid;
    const chk = document.querySelector(`.nav-ch-item[data-cid="${esc}"] .read-chk`);
    if (chk) chk.checked = isRead;
    const btn = $("#btn-mark-read");
    if (btn && activeView.type === "chapter" && activeView.id === cid) {
      btn.classList.toggle("is-read", isRead);
      btn.textContent = isRead ? "已读 ✓" : "标记本章已读";
    }
  }

  function updateScrollState() {
    const pane = $("#main-pane");
    if (!pane) return;
    const maxScroll = Math.max(0, pane.scrollHeight - pane.clientHeight);
    const pct = maxScroll > 0 ? Math.min(100, Math.max(0, (pane.scrollTop / maxScroll) * 100)) : 0;
    const bar = $("#scroll-progress");
    if (bar) bar.style.width = `${pct.toFixed(1)}%`;
    const backBtn = $("#btn-back-top");
    if (backBtn) backBtn.classList.toggle("hidden", pane.scrollTop <= 400);

    if (activeView.type !== "chapter") return;
    const headings = Array.from(document.querySelectorAll("#markdown-body h2, #markdown-body h3"));
    if (!headings.length) return;
    const paneTop = pane.getBoundingClientRect().top;
    let activeId = headings[0].id;
    for (const h of headings) {
      if (h.getBoundingClientRect().top - paneTop <= 120) {
        activeId = h.id;
      } else {
        break;
      }
    }
    $$("#toc-list .toc-link").forEach((link) => {
      link.classList.toggle("active", link.dataset.target === activeId);
    });
  }

  // ---------- Theme ----------
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem(STORAGE_THEME, theme);
    const hljsLink = $("#hljs-theme");
    if (hljsLink) {
      hljsLink.href = theme === "light" ? "./vendor/hljs/styles/github.min.css" : "./vendor/hljs/styles/github-dark.min.css";
    }
    if (window.mermaid) {
      mermaid.initialize({
        startOnLoad: false,
        theme: theme === "light" ? "default" : "dark",
        securityLevel: "loose",
        flowchart: { htmlLabels: true, curve: "basis" },
        sequence: { useMaxWidth: true },
        themeVariables: theme === "light" ? {} : {
          primaryColor: "#1f2b3d",
          primaryTextColor: "#e6edf3",
          primaryBorderColor: "#58a6ff",
          lineColor: "#7d8fa8",
          secondaryColor: "#182230",
          tertiaryColor: "#131922",
        },
      });
    }
  }

  // ---------- Markdown + Safe Math Protection ----------
  function protectMathAndRenderMarkdown(md) {
    const mathBlocks = [];
    const codePlaceholders = [];

    let work = md.replace(/```([\w+\-]*)\n([\s\S]*?)```/g, (full, lang, body) => {
      const idx = codePlaceholders.length;
      codePlaceholders.push({ lang: (lang || "").trim(), body });
      return `\n\n@@CODEBLOCK_${idx}@@\n\n`;
    });

    const inlineCodes = [];
    work = work.replace(/`([^`\n]+)`/g, (full) => {
      const idx = inlineCodes.length;
      inlineCodes.push(full);
      return `@@INLINECODE_${idx}@@`;
    });

    work = work.replace(/\$\$([\s\S]*?)\$\$/g, (full, tex) => {
      const idx = mathBlocks.length;
      mathBlocks.push({ display: true, tex: tex.trim() });
      return `@@MATH_${idx}@@`;
    });

    work = work.replace(/(^|[^\\])\$([^\$\n]+?)\$/g, (full, pre, tex) => {
      if (/^\s|\s$/.test(tex)) return full;
      const idx = mathBlocks.length;
      mathBlocks.push({ display: false, tex });
      return `${pre}@@MATH_${idx}@@`;
    });

    work = work.replace(/@@INLINECODE_(\d+)@@/g, (_, i) => inlineCodes[Number(i)]);
    work = work.replace(/@@CODEBLOCK_(\d+)@@/g, (_, i) => {
      const { lang, body } = codePlaceholders[Number(i)];
      return "```" + lang + "\n" + body + (body.endsWith("\n") ? "" : "\n") + "```";
    });

    const renderer = new marked.Renderer();
    let mermaidCounter = 0;
    const mermaidSources = [];

    renderer.code = function (codeArg, infostring) {
      let text = "";
      let lang = "";
      if (typeof codeArg === "object" && codeArg !== null) {
        text = codeArg.text || "";
        lang = (codeArg.lang || "").trim().toLowerCase();
      } else {
        text = String(codeArg || "");
        lang = (infostring || "").trim().toLowerCase();
      }
      if (lang === "figure") {
        const lines = text.trim().split("\n");
        const figKey = (lines[0] || "").trim();
        const fallbackCap = lines.slice(1).join(" ").trim();
        const figHtml = renderEvoFigure(figKey, fallbackCap);
        if (figHtml) return figHtml;
      }
      if (lang === "mermaid") {
        const mid = `mmd-${mermaidCounter++}`;
        mermaidSources.push({ id: mid, src: text });
        return `<div class="mermaid-card" data-mid="${mid}">
          <div class="mermaid-toolbar">
            <span>Mermaid 架构图 #${mermaidCounter}（点击放大 / 拖拽缩放 / 导出 SVG）</span>
            <button class="code-btn" data-open-lb="${mid}">⤢ 全屏查看</button>
          </div>
          <div class="mermaid-container" id="${mid}" data-open-lb="${mid}"></div>
        </div>`;
      }
      const isAsciiBox = /[┌└│├┼═]/.test(text) || /\+-{3,}\+/.test(text);
      const lineCount = text.split("\n").length;
      const isLong = lineCount > 55 && !isAsciiBox;
      const hlLang = LANG_ALIAS[lang] || lang;
      let highlighted = escapeHtml(text);
      if (window.hljs && hlLang && hljs.getLanguage(hlLang)) {
        try {
          highlighted = hljs.highlight(text, { language: hlLang }).value;
        } catch (_) {}
      }
      const cls = `code-card${isAsciiBox ? " ascii-box" : ""}${isLong ? " collapsed" : ""}`;
      const langBadge = lang || (isAsciiBox ? "timeline" : "text");
      const rawEncoded = encodeURIComponent(text);
      return `<div class="${cls}">
        <div class="code-toolbar">
          <span>${escapeHtml(langBadge)} · ${lineCount} 行</span>
          <div class="code-actions">
            ${isLong ? `<button class="code-btn" data-toggle-fold="1">展开全部</button>` : ""}
            <button class="code-btn" data-copy="${rawEncoded}">复制</button>
          </div>
        </div>
        <div class="code-body"><pre><code class="language-${escapeHtml(hlLang || "text")}">${highlighted}</code></pre></div>
      </div>`;
    };

    const html = marked.parse(work, { renderer, gfm: true, breaks: false });
    const finalHtml = html.replace(/@@MATH_(\d+)@@/g, (_, i) => {
      const { display, tex } = mathBlocks[Number(i)];
      if (!window.katex) return escapeHtml(display ? `$$${tex}$$` : `$${tex}$`);
      try {
        return katex.renderToString(tex, { displayMode: display, throwOnError: true, strict: false });
      } catch (err) {
        return `<span class="katex-err" style="color:var(--danger);font-family:var(--font-mono)">[KaTeX ERR: ${escapeHtml(tex)}]</span>`;
      }
    });

    return { html: finalHtml, mermaidSources };
  }

  // ---------- Chapter figures ----------
  const EVO_CASE = {
    sms: 78, ctasPerSm: 1, hidden: 4096, intermediate: 16384,
    outputTile: 128, splitK: 4, poolHeight: 156,
  };

  // Equal-duration waves. The last wave is full when capacity divides nt.
  function waveBudget(nt, waveCap, useBf = false, readyTasks = 0) {
    const waves = Math.ceil(nt / waveCap);
    const tailActive = ((nt - 1) % waveCap) + 1;
    const tailIdle = waveCap - tailActive;
    const filled = useBf ? Math.min(tailIdle, readyTasks) : 0;
    const remainingIdle = tailIdle - filled;
    const tailWithBf = (tailActive + filled) / waveCap * 100;
    const avgWithBf = (nt + filled) / (waves * waveCap) * 100;
    return { waves, tailActive, tailIdle, filled, remainingIdle, tailWithBf, avgWithBf };
  }

  const { sms, ctasPerSm, hidden, intermediate, outputTile, splitK, poolHeight } = EVO_CASE;
  const capacity = sms * ctasPerSm;
  const linear1Tiles = Math.ceil(intermediate / outputTile);
  const linear2Tiles = Math.ceil(hidden / outputTile);
  const tilesPerGroup = linear1Tiles / splitK;
  const groupProgress = Array.from({ length: splitK }, (_, i) =>
    Math.min(tilesPerGroup, Math.max(0, capacity - i * tilesPerGroup)));
  const readyPartials = groupProgress.filter(n => n === tilesPerGroup).length * linear2Tiles;
  const resourceHeight = n => poolHeight * n / capacity;

  function svgText(x, y, label, style = "txt") {
    return `<text x="${x}" y="${y}" class="svg-${style}">${escapeHtml(label)}</text>`;
  }

  function svgBox(x, y, w, h, style, radius = 5) {
    return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${radius}" class="svg-${style}"/>`;
  }

  function drawResourceScale(y) {
    const mid = y + poolHeight / 2;
    return `<path class="svg-pool-axis" d="M70 ${y}h-7v${poolHeight}h7"/>
      ${svgText(34, mid - 16, "全卡", "note")}
      ${svgText(34, mid + 5, sms, "count")}
      ${svgText(34, mid + 25, "个 SM", "note")}`;
  }

  function drawResourceColumn(x, y, w, active, workLines, restLines = [], backfill = false) {
    const h = resourceHeight(active);
    const rest = poolHeight - h;
    const lines = (labels, mid, style) => labels.map((line, i) =>
      svgText(x + w / 2, mid + 5 + (i - (labels.length - 1) / 2) * 21, line, style)).join("");
    return svgBox(x, y, w, h, "work", 0) + lines(workLines, y + h / 2, "blue") +
      (rest ? svgBox(x, y + h, w, rest, backfill ? "backfill" : "idle", 0) +
        lines(restLines, y + h + rest / 2, backfill ? "purple" : "danger") : "");
  }

  function drawNorm(y, persistent) {
    const h = resourceHeight(1);
    return `${svgBox(80, y + h, 112, poolHeight - h, "idle", 0)}
      ${svgBox(80, y, 112, h, "norm", 0)}
      <path class="svg-callout" d="M89 ${y}v-16h10"/>
      ${svgText(136, y - 35, "均方根归一化")}
      ${svgText(144, y - 12, "1 个 SM 执行", "note")}
      ${svgText(136, y + 73, `${sms - 1} 个${persistent ? "线程块" : " SM"}`, "danger")}
      ${svgText(136, y + 94, persistent ? "等待同步" : "暂无计算任务", "danger")}`;
  }

  function drawKernelGap(x, y) {
    return svgBox(x - 9, y, 18, poolHeight, "gap", 0) +
      svgText(x, y + poolHeight + 21, "切换内核", "note");
  }

  function drawBarrier(x, y, label) {
    return `<path class="svg-barrier" d="M${x} ${y - 4}v${poolHeight + 10}"/>` +
      svgText(x, y + poolHeight + 23, label, "danger");
  }

  // Worked examples use the SM100 test shapes. The Top-K choices and row counts are illustrative.
  const moeCase = {
    token: 7, experts: [5, 49, 53, 101, 146, 167], perRank: 48,
    hidden: 7168, intermediate: 3072, blockM: 128, blockN: 128, clusterSize: 2,
  };

  function initRouteDemo(host) {
    const { token, experts, perRank } = moeCase;
    const rank = e => Math.floor(e / perRank);
    const ranks = new Set(experts.map(rank));
    host.innerHTML = `
      <div class="moe-heading"><strong>卡 0 · 词元 ${token}</strong><span>点选一个槽，跟踪这条路由</span></div>
      <div class="moe-choices moe-slots" role="group" aria-label="选择要跟踪的路由">
        ${experts.map((expert, i) => `<button type="button" data-slot="${i}">
          <span>槽 ${i} · 卡 ${rank(expert)}</span><strong>专家 ${expert}</strong>
        </button>`).join("")}
      </div>
      <div class="moe-path" aria-live="polite"></div>
      <div class="moe-merge">
        <label><input type="checkbox">卡 1 已完成写回</label>
        <span role="status"></span>
      </div>`;
    const buttons = host.querySelectorAll("[data-slot]");
    const select = slot => {
      const expert = experts[slot];
      const dest = rank(expert);
      const encoded = token * experts.length + slot + 1;
      buttons.forEach((b, i) => b.setAttribute("aria-pressed", String(i === slot)));
      host.querySelector(".moe-path").innerHTML = `
        <div><span>卡 0 发布来源索引</span><strong>${token} × ${experts.length} + ${slot} + 1 = ${encoded}</strong></div>
        <div><span>${dest ? "跨卡拉取" : "本卡读取"} · 执行 FFN</span><strong>卡 ${dest} · 本地专家 ${expert % perRank}</strong></div>
        <div><span>${dest ? "跨卡写回" : "本卡写入"} · 卡 0</span><strong>词元 ${token} · 槽 ${slot}</strong></div>`;
    };
    buttons.forEach((b, i) => b.addEventListener("click", () => select(i)));
    const check = host.querySelector("input");
    const updateCombine = () => {
      const status = host.querySelector('[role="status"]');
      status.classList.toggle("is-ready", check.checked);
      status.textContent = check.checked
        ? `所选的 ${ranks.size} 张卡都已就绪，卡 0 可将 ${experts.length} 个槽合为一行。`
        : "其他卡都已就绪，槽 1 和槽 2 还在等卡 1 的同一条通知。";
    };
    check.addEventListener("change", updateCombine);
    select(2);
    updateCombine();
  }

  function initBlockDemo(host) {
    const { blockM, blockN, clusterSize, intermediate, hidden } = moeCase;
    const total = 2 * blockM;
    const columns = clusterSize * blockN;
    host.innerHTML = `
      <div class="moe-heading"><label for="moe-rows">专家 53 实收行数</label>
        <div class="moe-choices moe-presets" role="group" aria-label="专家 53 实收行数预设">
          ${[0, 128, 129, 193].map(n => `<button type="button" data-rows="${n}">${n} 行</button>`).join("")}
        </div>
      </div>
      <input id="moe-rows" type="range" min="0" max="${total}" step="1" value="193">
      <div class="moe-blocks"></div>
      <div class="moe-legend">每条满格 ${blockM} 行　<span>有效行</span>　<span>补至 16 的倍数</span></div>
      <div class="moe-totals" role="status"></div>`;
    const slider = host.querySelector("input");
    const presets = host.querySelectorAll("button");
    const draw = () => {
      const n = Number(slider.value);
      presets.forEach(b => b.setAttribute("aria-pressed", String(Number(b.dataset.rows) === n)));
      const rows = [n, total - n].map(count => MegaMoEModel.expertRows(count, blockM));
      const count = rows[0].length + rows[1].length;
      const l1 = count * 2 * intermediate / columns;
      const l2 = count * hidden / columns;
      host.querySelector(".moe-blocks").innerHTML = rows.map((blocks, i) => `
        <div class="moe-expert">
          <strong>专家 ${i ? 49 : 53}<span>${i ? total - n : n} 行</span></strong>
          ${blocks.length ? blocks.map(valid => {
            const aligned = Math.ceil(valid / 16) * 16;
            return `<div class="moe-block">
              <span>有效 ${valid} · 对齐 ${aligned}</span>
              <div aria-hidden="true"><i style="width:${100 * valid / blockM}%"></i><i style="width:${100 * (aligned - valid) / blockM}%"></i></div>
            </div>`;
          }).join("") : "<span>空专家，跳过</span>"}
        </div>`).join("");
      host.querySelector(".moe-totals").innerHTML = `
        <span>${count} 个行块</span><span>L1　${l1} 个任务</span>
        <span>L2　${l2} 个任务</span><strong>合计 ${l1 + l2} 个簇任务</strong>`;
    };
    presets.forEach(b => b.addEventListener("click", () => {
      slider.value = b.dataset.rows;
      draw();
    }));
    slider.addEventListener("input", draw);
    draw();
  }

  function initMaskDemo(host) {
    // Show the first four L1 blocks in generation 0, in load order (bit 0 first).
    const ready = [true, false, true, true];
    host.innerHTML = `
      <div class="moe-heading"><strong>第 0 代 · 位图的前 4 位</strong><span>点选列块，切换写出状态</span></div>
      <div class="moe-choices moe-bits" role="group" aria-label="设置已完成的 L1 列块">
        ${ready.map((_, i) => `<button type="button"><span>位 ${i}</span><strong></strong></button>`).join("")}
      </div>
      <div class="moe-k-read" role="status"></div>`;
    const bits = host.querySelectorAll("button");
    const draw = () => {
      bits.forEach((b, i) => {
        b.setAttribute("aria-pressed", String(ready[i]));
        b.querySelector("strong").textContent = ready[i] ? "已写出" : "未写出";
      });
      // Warp 4 walks K in order, even when a later bit is ready.
      const missing = ready.indexOf(false);
      const prefix = missing === -1 ? ready.length : missing;
      host.querySelector(".moe-k-read").innerHTML = [64, 128].map(k => {
        const done = Math.floor(prefix / (k / 64));
        const segments = ready.length * 64 / k;
        return `<div><strong>${k === 64 ? "BF16" : "FP8"} · 每段 ${k} 列</strong>
          <span>可顺序读 ${done} / ${segments} 段${missing === -1 ? "，图中各段已齐" : `，等位 ${missing}`}</span></div>`;
      }).join("");
    };
    bits.forEach((b, i) => b.addEventListener("click", () => {
      ready[i] = !ready[i];
      draw();
    }));
    draw();
  }

  const moeDemos = {
    "evo-v5": initRouteDemo,
    "mega-moe-resident-tasks": initBlockDemo,
    "mega-moe-mask": initMaskDemo,
    "mega-moe-timeline": MegaMoEView.timeline,
    "mega-moe-overlap": MegaMoEView.overlap,
    "mega-moe-performance": MegaMoEView.performance,
  };

  function renderEvoFigure(key, fallbackCap) {
    const defaultCaptions = {
      "evo-v5": "图 v5｜跟踪词元 7 的六条路由。",
      "mega-moe-layer-flow": "图 1.1｜一条专家路由的往返过程。",
      "mega-moe-resident-tasks": "图 1.2｜按专家实收行数生成常驻任务。",
      "mega-moe-warp-pipeline": "图 1.3｜十六个线程束如何交接。",
      "mega-moe-readiness": "图 1.4｜四次数据交接的放行条件。",
      "mega-moe-mask": "图 1.4b｜对照两种精度的分段加载条件。",
      "mega-moe-precision": "图 1.5｜两种精度的往返有效载荷。",
      "crit-roofline": "图 判据 1｜H20 BF16 Roofline 斜坡与算力平顶。",
      "crit-fragment": "图 判据 2｜短算子固定间隙与长上下文的时间占比对比。",
      "crit-comm": "图 判据 3｜张量并行（TP）中的 AllReduce 与 NVSHMEM 按块传输。",
      "crit-sla": "图 判据 4｜单请求 TPOT 与系统总吞吐的权衡曲线。",
    };
    if (Object.hasOwn(moeDemos, key)) {
      return `<figure class="evo-fig moe-demo">
        <div data-moe-demo="${key}"></div>
        <figcaption class="evo-fig-cap">${escapeHtml(fallbackCap || defaultCaptions[key] || "MegaMoE")}</figcaption>
      </figure>`;
    }
    const wrap = (height, description, content, compact = []) => `<figure class="evo-fig${compact.length ? " moe-responsive" : ""}">
      <div class="evo-fig-scroll" tabindex="0">
        <svg viewBox="0 0 760 ${height}" role="img" aria-label="${escapeHtml(description)}">
          <defs>${["neutral", "green", "amber"].map(tone => `
            <marker id="${key}-${tone}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
              <path class="svg-${tone}" d="M0 1L9 5L0 9Z"/>
            </marker>`).join("")}</defs>
          ${content}
        </svg>
      </div>
      ${compact.length ? `<dl class="moe-compact">${compact.map(([label, detail]) =>
        `<div><dt>${escapeHtml(label)}</dt><dd>${escapeHtml(detail)}</dd></div>`).join("")}</dl>` : ""}
      <figcaption class="evo-fig-cap">${escapeHtml(fallbackCap || defaultCaptions[key] || `图 ${key.replace(/^evo-/, "")}｜${description}`)}</figcaption>
    </figure>`;
    const arrow = (d, tone = "neutral", dashed = false) =>
      `<path class="svg-arrow svg-${tone}${dashed ? " svg-dashed" : ""}" d="${d}" marker-end="url(#${key}-${tone})"/>`;
    const { tailActive, tailIdle } = waveBudget(linear1Tiles, capacity);

    if (key === "evo-v0" || key === "evo-v1") {
      const fused = key === "evo-v1";
      const y = fused ? 88 : 66;
      const idle2 = capacity - linear2Tiles;
      const description = fused
        ? `常驻内核两次同步，第一层尾波有 ${tailIdle} 个线程块等待，第二层无任务的线程块可退出。`
        : `三个内核依次执行，归一化只用一个线程块，第一层尾波空 ${tailIdle} 个槽位，第二层空 ${idle2} 个。`;
      return wrap(y + poolHeight + 68, description, `
        ${fused ? svgBox(72, 34, 678, poolHeight + 89, "group") +
          svgText(411, 23, `同一个常驻内核 · ${capacity} 个线程块`, "count") : ""}
        ${drawResourceScale(y)}
        ${drawNorm(y, fused)}
        ${svgText(381, y - 28, `第一层线性变换 · ${linear1Tiles} 块`)}
        ${svgText(653, y - 28, "第二层线性变换")}
        ${fused ? drawBarrier(209, y, "等待归一化完成") : drawKernelGap(209, y)}
        ${drawResourceColumn(226, y, 150, capacity, ["第 1 波", `${sms} 个 SM 全部工作`])}
        ${drawResourceColumn(382, y, 154, tailActive, ["第 2 波", `剩余 ${tailActive} 个任务`],
          fused ? [`${tailIdle} 个线程块已完成`, "等待其他线程块"] : [`${tailIdle} 个 SM 空闲`])}
        ${fused ? drawBarrier(553, y, "等待第一层全部完成") : drawKernelGap(553, y)}
        ${drawResourceColumn(570, y, 166, linear2Tiles, [`${linear2Tiles} 个输出块`, `${linear2Tiles} 个 SM 工作`],
          fused ? [`${idle2} 个线程块无任务`, "可直接退出"] : [`${idle2} 个 SM 空闲`])}
        ${svgText(380, y + poolHeight + 53, "执行顺序 →　高度表示 SM 数量，宽度仅示意执行阶段", "note")}`);
    }

    if (key === "evo-v2") {
      const rows = groupProgress.map((n, i) => {
        const y = 51 + 50 * i;
        const ready = n === tilesPerGroup;
        const link = x => arrow(`M${x} ${y + 21}h31`, ready ? "green" : "neutral", !ready);
        const first = i * tilesPerGroup;
        return `${svgBox(20, y, 206, 42, "work")}
          ${svgText(123, y + 26, `第 ${i + 1} 组 · 块 ${first}～${first + tilesPerGroup - 1}`, "blue")}
          ${link(231)}
          ${svgBox(268, y, 180, 42, ready ? "ready" : "card")}
          ${svgText(358, y + 26, `${n}/${tilesPerGroup}　${ready ? "已完成" : "未完成"}`, ready ? "green" : "note")}
          ${link(453)}
          ${svgBox(490, y, 250, 42, ready ? "backfill" : "card")}
          ${svgText(615, y + 26, ready ? `放行 ${linear2Tiles} 个局部任务` : `还需 ${tilesPerGroup - n} 块输入`, ready ? "purple" : "note")}`;
      }).join("");
      return wrap(320, `第一波结束时只有前两组完整，放行 ${readyPartials} 个局部任务。每个输出块需合并四份部分和。`, `
        ${svgText(123, 31, "第一层输出通道组")}
        ${svgText(358, 31, "第一波结束时的进度")}
        ${svgText(615, 31, "第二层局部任务")}
        ${rows}
        ${svgText(380, 274, `按数据依赖放行 · 当前已有 ${readyPartials} 个局部任务就绪`, "green")}
        ${svgText(380, 300, "最终归约 · 每个输出块合并四份部分和，残差只加一次", "note")}`);
    }

    if (key === "evo-v3") {
      const { filled, tailWithBf } = waveBudget(linear1Tiles, capacity, true, readyPartials);
      const remaining = linear2Tiles * splitK - filled;
      const work = [`${tailActive} 个第一层任务`];
      return wrap(290, `第一层尾波不变，用 ${filled} 个第二层局部任务回填空位，仍余 ${remaining} 个局部任务及归约。`, `
        ${drawResourceScale(52)}
        ${svgText(158, 32, "第一层 · 第 1 波")}
        ${drawResourceColumn(80, 52, 156, capacity, [`${sms} 个 SM 全部工作`])}
        ${svgText(348, 32, "尾波 · 回填前")}
        ${svgText(646, 32, "尾波 · 回填后")}
        ${drawResourceColumn(254, 52, 188, tailActive, work, [`${tailIdle} 个空位`])}
        ${svgText(497, 158, "领取就绪任务", "note")}
        ${arrow("M454 180H540")}
        ${drawResourceColumn(552, 52, 188, tailActive, work, [`${filled} 个第二层局部任务`], true)}
        ${svgText(380, 240, `当前尾波槽位占用率　${(tailActive / capacity * 100).toFixed(1)}% → ${tailWithBf}%（理想示例）`, "count")}
        ${svgText(380, 268, `从 ${readyPartials} 个就绪任务中领取 ${filled} 个，${tailActive} + ${filled} = ${capacity}　·　仍余 ${remaining} 个局部任务及归约`, "note")}`);
    }

    if (key === "evo-v4") {
      return wrap(244, "单个 CTA（Thread Block）内提前搬运第二层权重，输入与首批权重都就绪后才能开始计算。", `
        ${svgText(380, 27, "单个 CTA（Thread Block）内部分工　·　执行顺序 →", "count")}
        ${svgText(72, 70, "控制与搬运")}
        ${svgText(72, 92, "40 regs/thr", "note")}
        ${svgText(72, 167, "计算")}
        ${svgText(72, 189, "232 regs/thr", "note")}
        ${svgBox(140, 47, 132, 58, "card")}
        ${svgText(206, 81, "搬入第一层权重")}
        ${svgBox(279, 47, 211, 58, "prefetch")}
        ${svgText(385, 81, "预取第二层首批权重", "amber")}
        ${svgBox(497, 47, 243, 58, "card")}
        ${svgText(618, 81, "继续搬入后续权重")}
        ${svgBox(182, 144, 201, 58, "work")}
        ${svgText(282, 178, "计算第一层", "blue")}
        ${svgBox(390, 144, 200, 58, "ready")}
        ${svgText(490, 178, "输入就绪 + 首批权重已搬完", "green")}
        ${arrow("M590 174H618", "green")}
        ${arrow("M490 106V124H680V142", "amber", true)}
        ${svgBox(621, 144, 119, 58, "backfill")}
        ${svgText(680, 178, "开始第二层计算", "purple")}
        ${svgText(380, 229, "左侧为每线程寄存器配额　·　数据就绪后，仍需等计算资源可用", "note")}`);
    }

    const stage = (x, y, width, label, detail, style = "card") =>
      svgBox(x, y, width, 68, style) +
      svgText(x + width / 2, y + 27, label) +
      svgText(x + width / 2, y + 50, detail, "note");

    if (key === "mega-moe-layer-flow") {
      return wrap(298, "来源卡发布路由，专家卡拉取输入，经过两次线性变换后按原槽写回来源卡。", `
        ${svgText(130, 31, "卡 0 · 词元来源", "count")}
        ${svgText(568, 31, "卡 1 · 本地专家 5", "count")}
        ${stage(22, 52, 216, "词元 7 · 选择槽 2", "选中专家 53", "work")}
        ${arrow("M243 86H390")}
        ${svgText(316, 72, "写入索引 45", "note")}
        ${stage(395, 52, 345, "拉取输入和路由权重", "L1　7168 → 3072 + 3072", "ready")}
        ${arrow("M568 125V186", "green")}
        ${svgText(548, 161, "SwiGLU × 路由权重", "green svg-right")}
        ${stage(395, 191, 345, "下投影恢复原宽度", "L2　3072 → 7168", "ready")}
        ${arrow("M390 225H243")}
        ${svgText(316, 211, "写回槽 2", "note")}
        ${stage(22, 191, 216, "汇齐所选专家的结果", "归并为词元 7 的输出", "work")}`, [
        ["卡 0 → 卡 1", "词元 7 的槽 2 选中专家 53，发布索引 45"],
        ["卡 1 · L1", "本地专家 5 拉取输入，7168 列变为两支各 3072 列"],
        ["卡 1 · L2", "SwiGLU 加权后，下投影将 3072 列恢复为 7168 列"],
        ["卡 1 → 卡 0", "写回槽 2，卡 0 汇齐各路结果并求和"],
      ]);
    }

    if (key === "mega-moe-warp-pipeline") {
      return wrap(306, "调度束发布任务，派发束准备输入。激活束和权重束分别加载，主块发起乘加，两组尾处理束接走结果。", `
        ${stage(20, 22, 184, "线程束 7 · 调度", "主块向两块发布任务")}
        ${stage(20, 200, 184, "线程束 0 至 3", "派发、拉取与清理", "ready")}
        ${arrow("M209 56H268")}
        ${arrow("M228 56V189H268")}
        ${arrow("M209 234H248V210H268", "green")}
        ${stage(273, 22, 186, "线程束 5 · 权重", "按任务提前加载", "work")}
        ${stage(273, 166, 186, "线程束 4 · 激活", "等输入就绪再加载", "work")}
        ${arrow("M464 56H528")}
        ${arrow("M464 200H496V79H528")}
        ${stage(533, 22, 207, "线程束 6 · 乘加", "主块发起双块协作", "backfill")}
        ${arrow("M636 95V160")}
        ${svgText(617, 133, "累加结果", "note svg-right")}
        ${stage(533, 166, 207, "线程束 8 至 15", "两组尾处理与归并", "ready")}
        ${svgText(506, 280, "每份任务都要等激活和权重两路到齐", "note")}`, [
        ["Warp 7", "主 CTA 向两个 CTA 发布同一份任务"],
        ["Warp 5", "按任务提前加载权重"],
        ["Warp 0–3 → 4", "派发束准备输入，激活束等齐后再加载"],
        ["Warp 6", "两路都到齐后，主 CTA 发起双块乘加"],
        ["Warp 8–15", "两组线程束接走累加结果，做尾处理与归并"],
      ]);
    }

    if (key === "mega-moe-readiness") {
      const steps = [
        ["来源卡发布索引", "计数与来源槽都已到达", "专家卡拉取词元"],
        ["派发束写入激活", "本代行数已齐", "第一层加载输入"],
        ["第一层写出一块", "所需列块的位已翻转", "第二层读取下一段"],
        ["专家卡完成写回", "所选各卡的计数归零", "来源卡归并各路结果"],
      ];
      const rows = steps.map(([producer, condition, consumer], i) => {
        const y = 50 + i * 61;
        return svgBox(20, y, 190, 45, "work") + svgText(115, y + 28, producer, "blue") +
          arrow(`M215 ${y + 22}h36`) +
          svgBox(256, y, 248, 45, "card") + svgText(380, y + 28, condition) +
          arrow(`M509 ${y + 22}h36`, "green") +
          svgBox(550, y, 190, 45, "ready") + svgText(645, y + 28, consumer, "green");
      }).join("");
      return wrap(300, "从来源槽、输入计数、分段位图到写回通知，每一次交接都有自己的放行条件。", `
        ${svgText(115, 30, "谁先写入", "count")}
        ${svgText(380, 30, "等到什么条件", "count")}
        ${svgText(645, 30, "谁能继续", "count")}
        ${rows}`, steps.map(([producer, condition, consumer]) => [producer, `${condition} → ${consumer}`]));
    }

    if (key === "mega-moe-precision") {
      return wrap(268, "低精度把去程激活减半并另带少量尺度，两条路径的回程向量都是十六位。", `
        ${svgText(294, 32, "去程 · 拉取激活", "count")}
        ${svgText(610, 32, "回程 · 写回结果", "count")}
        ${svgText(84, 88, "BF16 输入")}
        ${svgText(84, 173, "FP8 输入")}
        ${svgBox(166, 56, 256, 54, "work", 0)}
        ${svgText(294, 88, "每个元素十六位", "blue")}
        ${svgBox(166, 141, 128, 54, "work", 0)}
        ${svgText(230, 173, "每个元素八位", "blue")}
        ${svgBox(294, 141, 4, 54, "prefetch", 0)}
        <path class="svg-callout" d="M296 199v20h25"/>
        ${svgText(332, 224, "每 32 个元素另带一个字节的尺度", "amber svg-left")}
        ${[56, 141].map(y => svgBox(482, y, 256, 54, "ready", 0) +
          svgText(610, y + 32, "每个元素十六位", "green")).join("")}`, [
        ["BF16 去程", "14336 B 激活"],
        ["FP8 去程", "7168 B 激活 + 224 B 尺度"],
        ["两种回程", "14336 B 结果，均为 BF16"],
      ]);
    }

    if (key === "crit-roofline") {
      // Linear up to the knee, compressed beyond it. Both axes use the same BF16 model as §1.
      const x = b => b <= 37 ? 64 + 11 * b : b === 64 ? 590 : 706;
      const y = power => 302 - 1.5 * power;
      const ticks = [1, 4, 8, 16, 32, 37, 64, 128].map(b => `
        <path class="svg-axis" d="M${x(b)} 302v6"/>
        ${svgText(x(b), 327, b === 1 ? "B=1" : b === 128 ? "128+" : b, b === 37 ? "amber" : "note")}
        <circle cx="${x(b)}" cy="${y(Math.min(4 * b, 148))}" r="${[8, 37, 64].includes(b) ? 5 : 3.5}"
          class="svg-${b === 37 ? "amber" : b < 37 ? "green" : "danger"}"/>`).join("");
      return wrap(372, "H20 的带宽斜坡在 37 FLOP/B 处接上算力平顶。批量为 8 时上限仅 32 TFLOPS，批量为 64 时为 148 TFLOPS。", `
        ${svgText(30, 29, "有效算力（TFLOPS）", "count svg-left")}
        ${svgText(730, 29, "NVIDIA H20 · BF16 稠密计算", "note svg-right")}
        ${svgBox(64, 80, 407, 222, "zone svg-green", 0)}
        ${svgBox(471, 80, 249, 222, "zone svg-danger", 0)}
        ${[0, 32, 64, 128, 148].map(v => `
          <path class="svg-axis" d="M58 ${y(v)}h6"/>
          ${svgText(49, y(v) + 5, v, "note svg-right")}`).join("")}
        <path class="svg-axis" d="M64 58V302H728"/>
        <path class="svg-guide svg-amber" d="M471 64V302"/>
        <path class="svg-curve" d="M64 302L471 80H720"/>
        ${ticks}
        ${svgText(471, 55, "拐点 37 FLOP/B", "amber")}
        ${svgText(194, 113, "适合区 · Decode B=1～8", "green")}
        ${svgText(194, 137, "深度访存受限", "note")}
        ${svgText(163, 192, "带宽斜坡 · 4.0 TB/s", "blue")}
        <path class="svg-callout" d="M162 254h20"/>
        ${svgText(191, 259, "32 TFLOPS", "green svg-left")}
        ${svgText(595, 110, "算力平顶 · 148 TFLOPS", "blue")}
        ${svgText(595, 187, "不适合区 · Prefill / 大批量", "danger")}
        ${svgText(595, 211, "算力受限", "note")}
        ${svgText(392, 355, "批量 B ≈ 算术强度（FLOP/B）　·　仅计权重读取，拐点右侧压缩显示", "note")}`);
    }

    if (key === "crit-fragment") {
      const start = 35, width = 690, gap = 5;
      const durations = [12, 10, 15, 12];
      const shortTotal = durations.reduce((sum, us) => sum + us + gap, 0);
      const shortScale = width / shortTotal;
      let cursor = start;
      const shortRow = durations.map(us => {
        const workX = cursor;
        const gapX = workX + us * shortScale;
        const mid = gapX + gap * shortScale / 2;
        cursor = gapX + gap * shortScale;
        return `${svgBox(workX, 82, us * shortScale, 44, "work", 0)}
          ${svgText((workX + gapX) / 2, 109, `${us} μs`, "blue")}
          ${svgBox(gapX, 82, gap * shortScale, 44, "wait", 0)}
          <path class="svg-callout" d="M${mid} 69V81"/>
          ${svgText(mid, 62, "5 μs", "danger")}`;
      }).join("");
      const longTotal = 800 + gap + 120;
      const longScale = width / longTotal;
      const gapX = start + 800 * longScale;
      const restX = gapX + gap * longScale;
      return wrap(330, "相同的 5 μs 间隙，在四个短算子中累计占 29%，在长上下文示例中只占 0.54%。两行分别按总时间缩放。", `
        ${svgText(start, 30, "短算子 · 小模型、稀疏 MoE 或量化推理", "count svg-left")}
        ${svgText(725, 30, `共 ${shortTotal} μs　·　时间 →`, "note svg-right")}
        ${shortRow}
        ${svgText(380, 154, "示例中 20 / 69 μs 是间隙，约占 29%", "danger")}
        ${svgText(start, 199, "超长上下文 · S ≥ 32K", "count svg-left")}
        ${svgText(725, 199, `共 ${longTotal} μs　·　时间 →`, "note svg-right")}
        ${svgBox(start, 218, 800 * longScale, 44, "work", 0)}
        ${svgText((start + gapX) / 2, 245, "长上下文 Attention ≈ 800 μs（85%+）", "blue")}
        ${svgBox(gapX, 218, gap * longScale, 44, "wait", 0)}
        ${svgBox(restX, 218, 120 * longScale, 44, "card", 0)}
        <path class="svg-callout" d="M${(gapX + restX) / 2} 217V194H572M680 263V282H636"/>
        ${svgText(562, 199, "切换 / 尾波间隙 5 μs", "danger svg-right")}
        ${svgText(626, 287, "其余算子 ≈ 120 μs", "note svg-right")}
        ${svgText(start, 287, "示例中间隙占 0.54%，仅消除切换的收益有限", "green svg-left")}
        ${svgText(380, 316, "微秒值为示意尺度　·　每行全宽表示该行总耗时", "note")}`);
    }

    if (key === "crit-comm") {
      const start = 76, step = 88;
      const finish = start + 4 * step;
      const tiles = [0, 1, 2, 3].map(i => {
        const x = start + i * step;
        const send = x + step;
        return `${svgBox(x, 178, step - 4, 42, "work", 3)}
          ${svgText(x + 42, 204, `块 ${i}`, "blue")}
          ${arrow(`M${send - 15} 222L${send + 15} 248`, "green")}
          ${svgBox(send, 251, step - 4, 42, "ready", 3)}
          ${svgText(send + 42, 277, `发块 ${i}`, "green")}`;
      }).join("");
      return wrap(348, "张量并行教学示例中，传统路径在 Linear2 结束后才进行 AllReduce。按块发送可让前三块的通信与后续计算同时进行。", `
        ${svgText(24, 30, "传统分立（串行墙）", "count svg-left")}
        ${svgText(736, 30, "多卡张量并行 · 单层时间 →", "note svg-right")}
        ${svgBox(start, 49, finish - start - 4, 58, "work", 3)}
        ${svgText(250, 83, "Linear2 全部算完", "blue")}
        ${arrow("M428 78H448")}
        ${svgBox(452, 49, 132, 58, "wait", 3)}
        ${svgText(518, 72, "全卡停等", "danger")}
        ${svgText(518, 94, "NCCL AllReduce", "danger")}
        ${arrow("M588 78H608")}
        ${svgBox(612, 49, 124, 58, "card", 3)}
        ${svgText(674, 72, "下一层")}
        ${svgText(674, 94, "RMSNorm / QKV", "note")}
        ${svgText(24, 155, "Megakernel + NVSHMEM（边算边发）", "count svg-left")}
        ${svgText(40, 204, "计算", "note")}
        ${svgText(40, 277, "通信", "note")}
        ${tiles}
        ${svgBox(finish, 178, 156, 42, "backfill", 3)}
        ${svgText(finish + 78, 204, "下一层 · 就绪任务", "purple")}
        <path class="svg-callout" d="M164 300v7H424v-7"/>
        ${svgText(294, 331, "通信隐藏在后续块计算内", "green")}
        ${svgText(532, 277, "最后一块仍需完成归约", "note svg-left")}`);
    }

    if (key === "crit-sla") {
      return wrap(376, "低并发时，Megakernel 在同一吞吐下有更低的单请求延迟。高并发时两条曲线交叉，常规引擎在同一延迟下吞吐更高。", `
        ${svgText(30, 28, "单请求 TPOT 延迟（ms，越低越流畅）", "count svg-left")}
        <path class="svg-curve svg-dashed" d="M64 60h42"/>
        ${svgText(117, 65, "常规引擎（CUDA Graph + 分立算子）", "blue svg-left")}
        <path class="svg-curve svg-mega" d="M463 60h42"/>
        ${svgText(516, 65, "Megakernel", "green svg-left")}
        ${svgBox(65, 199, 250, 126, "zone svg-green", 0)}
        ${arrow("M65 325V87")}
        ${arrow("M65 325H732")}
        <path class="svg-guide svg-limit" d="M65 199H724"/>
        ${svgText(80, 187, "交互 SLA 延迟红线", "danger svg-left")}
        <path class="svg-curve svg-dashed" d="M86 241C262 236 390 217 515 155S651 98 712 87"/>
        <path class="svg-curve svg-mega" d="M86 303C277 296 418 260 515 155C544 124 562 104 576 87"/>
        ${arrow("M133 247V295", "green")}
        ${svgText(150, 276, "压低单请求 TPOT", "green svg-left")}
        <circle cx="515" cy="155" r="5" class="svg-amber"/>
        <path class="svg-callout" d="M510 150L478 118H451"/>
        ${svgText(439, 123, "高并发交叉退化", "amber svg-right")}
        ${svgText(709, 174, "吞吐优先选常规引擎", "blue svg-right")}
        ${svgText(394, 356, "系统总吞吐（Tokens/s，低并发 → 高并发）", "note")}`);
    }

    return null;
  }

  async function drawMermaid(el) {
    const src = el.dataset.source;
    try {
      const { svg } = await mermaid.render(`svg-${el.id}-${Date.now()}`, src);
      el.innerHTML = svg;
      el.dataset.svg = svg;
    } catch (err) {
      el.innerHTML = `<div class="mermaid-error">Mermaid 渲染失败:\n${escapeHtml(String(err))}\n\n${escapeHtml(src)}</div>`;
    }
  }

  async function enhanceRenderedChapter(container, mermaidSources, chapter) {
    container.querySelectorAll("[data-moe-demo]").forEach(host => moeDemos[host.dataset.moeDemo](host));
    container.querySelectorAll("table").forEach((tbl) => {
      if (tbl.parentElement?.classList.contains("table-scroll")) return;
      const wrap = document.createElement("div");
      wrap.className = "table-scroll";
      tbl.parentNode.insertBefore(wrap, tbl);
      wrap.appendChild(tbl);
    });

    const tocList = $("#toc-list");
    tocList.innerHTML = "";
    const headings = Array.from(container.querySelectorAll("h2, h3"));
    headings.forEach((h, idx) => {
      const id = `sec-${idx}`;
      h.id = id;
      const lvl = Number(h.tagName.slice(1));
      const a = document.createElement("div");
      a.className = `toc-link lvl-${lvl}`;
      a.textContent = h.textContent.trim();
      a.dataset.target = id;
      a.addEventListener("click", () => h.scrollIntoView({ behavior: "smooth", block: "start" }));
      tocList.appendChild(a);

      const anchor = document.createElement("button");
      anchor.type = "button";
      anchor.className = "heading-anchor";
      anchor.title = "复制本节链接";
      anchor.textContent = "#";
      anchor.addEventListener("click", (e) => {
        e.stopPropagation();
        const newHash = `ch:${encodeURIComponent(chapter.id)}@${id}`;
        location.hash = newHash;
        if (navigator.clipboard?.writeText) {
          navigator.clipboard.writeText(`${location.origin}${location.pathname}#${newHash}`).then(
            () => showToast("已复制本节链接 ✓"),
            () => showToast("已定位至本节锚点")
          );
        } else {
          showToast("已定位至本节锚点");
        }
      });
      h.appendChild(anchor);
    });

    container.querySelectorAll("a[href]").forEach((a) => {
      const href = a.getAttribute("href");
      if (!href) return;
      if (href.startsWith("http://") || href.startsWith("https://")) {
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.classList.add("ext-link");
      } else if (href.endsWith(".md") || href.includes(".md#")) {
        const filePart = href.split("#")[0].replace(/^\.\//, "").replace(/^textbook\//, "");
        const targetId = filenameToId.get(decodeURIComponent(filePart)) || filenameToId.get(filePart);
        if (targetId) {
          a.addEventListener("click", (e) => {
            e.preventDefault();
            navigateToChapter(targetId);
          });
        }
      }
    });

    container.querySelectorAll("[data-copy]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const txt = decodeURIComponent(btn.dataset.copy);
        navigator.clipboard?.writeText(txt).catch(() => {});
        const old = btn.textContent;
        btn.textContent = "已复制 ✓";
        setTimeout(() => (btn.textContent = old), 1200);
      });
    });
    container.querySelectorAll("[data-toggle-fold]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const card = btn.closest(".code-card");
        const collapsed = card.classList.toggle("collapsed");
        btn.textContent = collapsed ? "展开全部" : "收起代码";
      });
    });

    if (window.mermaid && mermaidSources.length > 0) {
      for (const item of mermaidSources) {
        const el = document.getElementById(item.id);
        if (!el) continue;
        el.dataset.source = item.src;
        await drawMermaid(el);
      }
      container.querySelectorAll("[data-open-lb]").forEach((trigger) => {
        trigger.addEventListener("click", () => {
          const el = document.getElementById(trigger.dataset.openLb);
          if (el && el.dataset.svg) {
            openLightbox(el.dataset.svg, `${chapter.label} · 架构图`);
          }
        });
      });
    }

  }

  // ---------- Sidebar & Navigation ----------
  function renderSidebar() {
    const tree = $("#nav-tree");
    tree.innerHTML = "";
    DATA.parts.forEach((part) => {
      const wrap = document.createElement("div");
      wrap.className = "nav-part";
      const header = document.createElement("div");
      header.className = "nav-part-title";
      header.innerHTML = `<span>${escapeHtml(part.title)}</span><span>▾</span>`;
      const list = document.createElement("div");
      list.className = "nav-ch-list";
      header.addEventListener("click", () => list.classList.toggle("hidden"));
      part.chapters.forEach((cid) => {
        const ch = chapterMap.get(cid);
        if (!ch) return;
        const item = document.createElement("div");
        item.className = "nav-ch-item" + (activeView.type === "chapter" && activeView.id === cid ? " active" : "");
        item.dataset.cid = cid;
        const chk = document.createElement("input");
        chk.type = "checkbox";
        chk.className = "read-chk";
        chk.checked = readSet.has(cid);
        chk.title = "标记已读";
        chk.addEventListener("click", (e) => {
          e.stopPropagation();
          setChapterRead(cid, chk.checked);
        });
        const lbl = document.createElement("span");
        lbl.className = "ch-lbl";
        lbl.textContent = ch.label;
        lbl.title = ch.title;
        const ln = document.createElement("span");
        ln.className = "ch-lines";
        ln.textContent = `${ch.lines}L`;
        item.append(chk, lbl, ln);
        item.addEventListener("click", () => navigateToChapter(cid));
        list.appendChild(item);
      });
      wrap.append(header, list);
      tree.appendChild(wrap);
    });
    updateProgress();
  }

  function updateProgress() {
    const publishedRead = Array.from(readSet).filter(cid => chapterMap.has(cid)).length;
    $("#reading-progress").textContent = `${publishedRead} / ${chapterMap.size}`;
  }

  function updateActiveNav() {
    $$(".nav-ch-item").forEach((el) => {
      el.classList.toggle("active", activeView.type === "chapter" && el.dataset.cid === activeView.id);
    });
    $$(".nav-lab-btn").forEach((el) => {
      el.classList.toggle("active", activeView.type === "lab" && el.dataset.lab === activeView.id);
    });
  }

  // A symbol may be in a collapsed source note. Reveal its containing passage.
  function revealMatch(body, term, sectionId) {
    let section = null;
    const needle = term.toLowerCase();
    for (const el of body.querySelectorAll("h1,h2,h3,h4,p,li,td,pre,summary,figcaption")) {
      if (el.matches("h2,h3")) section = el.id;
      if (sectionId && section !== sectionId) continue;
      if (!el.textContent.toLowerCase().includes(needle)) continue;
      const details = el.closest("details");
      if (details) details.open = true;
      const match = Array.from(el.querySelectorAll("code")).find(code =>
        code.textContent.toLowerCase().includes(needle)) || el;
      match.classList.add("search-match");
      match.scrollIntoView({ block: "center", behavior: "instant" });
      setTimeout(() => match.classList.remove("search-match"), 3500);
      return true;
    }
    return false;
  }

  async function navigateToChapter(cid, pushHash = true, sectionId = null, searchTerm = "") {
    const ch = chapterMap.get(cid);
    if (!ch) return;
    activeView = { type: "chapter", id: cid };
    document.title = `${ch.label} · ${BASE_TITLE}`;
    closeMobileSidebar();
    if (pushHash) {
      const nextHash = `ch:${encodeURIComponent(cid)}${sectionId ? `@${sectionId}` : ""}`;
      // Rendering here already handles the navigation. Avoid a second render via hashchange.
      if (location.hash.slice(1) !== nextHash) history.pushState(null, "", "#" + nextHash);
    }
    updateActiveNav();
    $("#lab-view").classList.add("hidden");
    $("#chapter-view").classList.remove("hidden");
    $("#right-rail").style.visibility = "visible";

    const isRead = readSet.has(cid);
    $("#chapter-meta").innerHTML = `
      <span class="meta-part">${escapeHtml(ch.partTitle)}</span>
      <span class="meta-pill">${ch.lines} 行 · ${ch.kb} KB</span>
      <span class="meta-actions">
        <button type="button" id="btn-mark-read" class="mark-read-btn${isRead ? " is-read" : ""}">${isRead ? "已读 ✓" : "标记本章已读"}</button>
      </span>
    `;
    $("#btn-mark-read")?.addEventListener("click", () => setChapterRead(cid, !readSet.has(cid)));

    const { html, mermaidSources } = protectMathAndRenderMarkdown(ch.markdown);
    const body = $("#markdown-body");
    body.innerHTML = html;
    $("#main-pane").scrollTo({top: 0, behavior: "instant"});

    const idx = DATA.chapters.findIndex((c) => c.id === cid);
    const prev = idx > 0 ? DATA.chapters[idx - 1] : null;
    const next = idx < DATA.chapters.length - 1 ? DATA.chapters[idx + 1] : null;
    $("#chapter-pager").innerHTML = `
      ${prev ? `<button class="pager-btn" data-go="${escapeHtml(prev.id)}"><div class="pager-dir">← 上一章</div><div class="pager-name">${escapeHtml(prev.label)}</div></button>` : `<div style="flex:1"></div>`}
      ${next ? `<button class="pager-btn next" data-go="${escapeHtml(next.id)}"><div class="pager-dir">下一章 →</div><div class="pager-name">${escapeHtml(next.label)}</div></button>` : `<div style="flex:1"></div>`}
    `;
    $$("#chapter-pager [data-go]").forEach((btn) => btn.addEventListener("click", () => navigateToChapter(btn.dataset.go)));

    await enhanceRenderedChapter(body, mermaidSources, ch);

    if (activeView.type !== "chapter" || activeView.id !== cid) return;
    const found = searchTerm && revealMatch(body, searchTerm, sectionId);
    if (sectionId && !found) {
      const targetEl = document.getElementById(sectionId);
      if (targetEl) targetEl.scrollIntoView({ behavior: "instant", block: "start" });
    }
    updateScrollState();
  }

  // ---------- Lightbox ----------
  function openLightbox(svgText, title) {
    lbState = { scale: 1, tx: 0, ty: 0, dragging: false, sx: 0, sy: 0, svgText };
    $("#lightbox-title").textContent = title;
    const stage = $("#lightbox-stage");
    stage.innerHTML = svgText;
    const svg = stage.querySelector("svg");
    if (svg) {
      svg.style.maxWidth = "none";
      svg.style.maxHeight = "none";
    }
    updateLbTransform();
    $("#lightbox-modal").classList.remove("hidden");
  }
  function updateLbTransform() {
    $("#lightbox-stage").style.transform = `translate(${lbState.tx}px, ${lbState.ty}px) scale(${lbState.scale})`;
  }
  function wireLightbox() {
    const canvas = $("#lightbox-canvas");
    $("#lb-close").addEventListener("click", () => $("#lightbox-modal").classList.add("hidden"));
    $("#lightbox-backdrop").addEventListener("click", () => $("#lightbox-modal").classList.add("hidden"));
    $("#lb-zoom-in").addEventListener("click", () => { lbState.scale = Math.min(6, lbState.scale * 1.25); updateLbTransform(); });
    $("#lb-zoom-out").addEventListener("click", () => { lbState.scale = Math.max(0.2, lbState.scale / 1.25); updateLbTransform(); });
    $("#lb-reset").addEventListener("click", () => { lbState.scale = 1; lbState.tx = 0; lbState.ty = 0; updateLbTransform(); });
    $("#lb-export").addEventListener("click", () => {
      const blob = new Blob([lbState.svgText], { type: "image/svg+xml;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url; a.download = "megakernel-diagram.svg"; a.click();
      URL.revokeObjectURL(url);
    });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.12 : 0.89;
      lbState.scale = Math.max(0.2, Math.min(6, lbState.scale * factor));
      updateLbTransform();
    }, { passive: false });
    canvas.addEventListener("mousedown", (e) => { lbState.dragging = true; lbState.sx = e.clientX - lbState.tx; lbState.sy = e.clientY - lbState.ty; });
    window.addEventListener("mousemove", (e) => {
      if (!lbState.dragging) return;
      lbState.tx = e.clientX - lbState.sx;
      lbState.ty = e.clientY - lbState.sy;
      updateLbTransform();
    });
    window.addEventListener("mouseup", () => { lbState.dragging = false; });
  }

  // ---------- Search Modal ----------
  function openSearch() {
    $("#search-modal").classList.remove("hidden");
    const inp = $("#search-input");
    inp.focus();
    inp.select();
    runSearch(inp.value);
  }
  function closeSearch() { $("#search-modal").classList.add("hidden"); }

  function sectionAt(md, pos) {
    const count = md.slice(0, pos).match(/^#{2,3}\s/gm)?.length || 0;
    return count ? `sec-${count - 1}` : null;
  }

  function openSymbol(cid, symbol) {
    const md = chapterMap.get(cid).markdown;
    const pos = md.toLowerCase().indexOf(symbol.toLowerCase());
    navigateToChapter(cid, true, sectionAt(md, pos), symbol);
  }

  function runSearch(query) {
    const q = query.trim().toLowerCase();
    const res = $("#search-results");
    if (!q) {
      $("#search-stats").textContent = `全书索引：${DATA.chapters.length} 章 · ${DATA.symbolCatalog.length} 个核心 PTX / 源码符号`;
      res.innerHTML = `<div class="search-hit" data-lab-go="symbols"><div class="search-hit-title">⌘ 打开「PTX 内存序 &amp; 源码符号速查」</div><div class="search-hit-sub">浏览全部 ${DATA.symbolCatalog.length} 个符号，或搜索 MegaMoE、tcgen05、L2KBlockDependency</div></div>`;
      res.querySelector("[data-lab-go]")?.addEventListener("click", () => { closeSearch(); openLab("symbols"); });
      return;
    }
    const hits = [];
    DATA.symbolCatalog.forEach((s) => {
      if (s.symbol.toLowerCase().includes(q) || s.desc.toLowerCase().includes(q) || s.category.toLowerCase().includes(q)) {
        hits.push({ kind: "sym", title: s.symbol, sub: `${s.category} · 出现于 ${s.chapters.length} 章`, snip: s.desc, ch: s.chapters[0] });
      }
    });
    DATA.chapters.forEach((ch) => {
      // Ignore internal link destinations, figure IDs and disclosure markup in snippets.
      const text = ch.markdown.replace(/\[([^\]\n]+)\]\([^)]+\)/g, "$1")
        .replace(/<\/?(?:details|summary)\b[^>]*>|```figure\n[^\n]+\n/g, "");
      const mdLower = text.toLowerCase();
      let pos = 0;
      let count = 0;
      while ((pos = mdLower.indexOf(q, pos)) !== -1 && count < 3) {
        const start = Math.max(0, pos - 40);
        const end = Math.min(text.length, pos + q.length + 70);
        const snip = text.slice(start, end).replace(/\s+/g, " ");
        hits.push({ kind: "ch", title: ch.label, sub: ch.partTitle, snip, ch: ch.id, section: sectionAt(text, pos) });
        pos += q.length + 60;
        count++;
      }
    });
    $("#search-stats").textContent = `匹配 ${hits.length} 条结果`;
    res.innerHTML = hits.slice(0, 40).map((h) => `
      <div class="search-hit" data-ch="${escapeHtml(h.ch || "")}">
        <div class="search-hit-title">${h.kind === "sym" ? "⌘ " : "📄 "}${escapeHtml(h.title)}</div>
        <div class="search-hit-sub">${escapeHtml(h.sub)}</div>
        <div class="search-hit-snip">${escapeHtml(h.snip)}</div>
      </div>
    `).join("") || `<div style="padding:18px;color:var(--text-muted);text-align:center">未找到匹配项，可尝试 MegaMoE 或 tcgen05</div>`;
    res.querySelectorAll(".search-hit[data-ch]").forEach((el, index) => {
      el.addEventListener("click", () => {
        if (el.dataset.ch) {
          closeSearch();
          const hit = hits[index];
          if (hit.kind === "sym") openSymbol(hit.ch, hit.title);
          else navigateToChapter(hit.ch, true, hit.section, q);
        }
      });
    });
  }

  // ---------- Labs ----------
  function openLab(labId, pushHash = true) {
    activeView = { type: "lab", id: labId };
    document.title = `${LAB_TITLES[labId] || "实验室"} · ${BASE_TITLE}`;
    closeMobileSidebar();
    if (pushHash && location.hash !== `#lab:${labId}`) history.pushState(null, "", `#lab:${labId}`);
    updateActiveNav();
    $("#chapter-view").classList.add("hidden");
    $("#lab-view").classList.remove("hidden");
    $("#right-rail").style.visibility = "hidden";
    $("#main-pane").scrollTop = 0;

    const host = $("#lab-view");
    if (labId === "roofline") renderLabRoofline(host);
    else if (labId === "smbudget") renderLabSmBudget(host);
    else if (labId === "symbols") renderLabSymbols(host);
    else if (labId === "sm100") MegaMoEView.lab(host);
    updateScrollState();
  }

  // Lab 1: Roofline & Crossover Simulator
  function renderLabRoofline(host) {
    host.innerHTML = `
      <div class="lab-card">
        <h2>Lab 1 · Decode Roofline &amp; Crossover 模拟器</h2>
        <p>单卡 Decode 教学估算。每步每条请求生成 1 个词元，假设权重全批只读一次，KV 按 8 个头、每头 128 维估算。不含跨卡传输、专家权重并集或排队时间。<a href="#lab:sm100">专家分配请看 Lab 4</a>。</p>
      </div>
      <div class="lab-grid-2">
        <div class="lab-card">
          <h3>输入参数</h3>
          <div class="ctrl-row"><label><span>GPU 型号</span></label>
            <select id="rl-gpu">${DATA.gpus.map((g) => `<option value="${g.id}">${escapeHtml(g.name)} (${g.arch}, ${g.bw} TB/s)</option>`).join("")}</select>
          </div>
          <div class="ctrl-row"><label><span>精度（权重 &amp; KV）</span></label>
            <select id="rl-prec">
              <option value="bf16" selected>BF16 (2 Bytes)</option>
              <option value="fp8">FP8 (1 Byte)</option>
              <option value="int4">INT4 权重 / 1 B KV（计算按 FP8 估算）</option>
            </select>
          </div>
          <div class="ctrl-row"><label><span>激活参数量 (B)</span><b id="rl-params-v">3.3 B</b></label>
            <input id="rl-params" type="range" min="1" max="32" step="0.1" value="3.3" />
          </div>
          <div class="ctrl-row"><label><span>Batch Size (B)</span><b id="rl-bs-v">1</b></label>
            <input id="rl-bs" type="range" min="1" max="64" step="1" value="1" />
          </div>
          <div class="ctrl-row"><label><span>上下文长度 S_ctx</span><b id="rl-ctx-v">2048</b></label>
            <input id="rl-ctx" type="range" min="256" max="32768" step="256" value="2048" />
          </div>
          <div class="ctrl-row"><label><span>层数 L</span><b id="rl-layers-v">32</b></label>
            <input id="rl-layers" type="range" min="8" max="80" step="4" value="32" />
          </div>
          <div class="ctrl-row"><label><span>每层 Kernel 数</span><b id="rl-kpl-v">10</b></label>
            <input id="rl-kpl" type="range" min="4" max="20" step="1" value="10" />
          </div>
          <div class="ctrl-row"><label for="rl-cost"><span>融合额外成本（相对 SOL）</span><b id="rl-cost-v"></b></label>
            <input id="rl-cost" type="range" min="0" max="60" step="1" value="10">
          </div>
          <details><summary>查看时间模型和假设</summary>
            <p>取访存和计算理想时间的较大值为 SOL。KV 读写量只计历史 K、V 的读取，注意力计算也按 8 个查询头估算。量化只计载荷，忽略尺度和转换成本。</p>
            <p>每条路线的时间 = SOL × 系数 + 固定间隙。Eager 取 1.18 和每核 8 μs，Graph 取 1.15 和每核 2 μs，PDL 取 1.12 和每核 0.35 μs，融合取 1 加滑块比例和每层 1.2 μs。</p>
            <p>这些系数用于灵敏度分析。实际选型需采集同一输入的运行时间，不能把估计的交点当作硬件阈值。</p>
          </details>
        </div>
        <div class="lab-card">
          <h3>硬件屋顶线 &amp; 估算结果</h3>
          <div id="rl-kpis" class="lab-grid-4" style="grid-template-columns:repeat(2,minmax(0,1fr));margin-bottom:14px"></div>
          <div id="rl-bars"></div>
          <div id="rl-advice" class="lab-callout"></div>
        </div>
      </div>
    `;

    const calc = () => {
      const gpu = DATA.gpus.find((g) => g.id === $("#rl-gpu").value) || DATA.gpus[0];
      const pdl = Number(gpu.arch.match(/\d+/)[0]) >= 90;
      const precSelect = $("#rl-prec");
      for (const item of precSelect.options) item.disabled = gpu.id === "a100" && item.value !== "bf16";
      if (precSelect.selectedOptions[0].disabled) precSelect.value = "bf16";
      const prec = $("#rl-prec").value;
      const bwWeight = prec === "bf16" ? 2 : prec === "fp8" ? 1 : 0.5;
      const bwKv = prec === "bf16" ? 2 : 1;
      const peakTflops = prec === "bf16" ? gpu.bf16 : gpu.fp8;
      const paramsB = Number($("#rl-params").value);
      const bs = Number($("#rl-bs").value);
      const ctx = Number($("#rl-ctx").value);
      const layers = Number($("#rl-layers").value);
      const kpl = Number($("#rl-kpl").value);

      $("#rl-params-v").textContent = `${paramsB.toFixed(1)} B`;
      $("#rl-bs-v").textContent = String(bs);
      $("#rl-ctx-v").textContent = String(ctx);
      $("#rl-layers-v").textContent = String(layers);
      $("#rl-kpl-v").textContent = String(kpl);

      // Assume GQA n_kv=8, d_head=128 for KV footprint estimate
      const weightBytes = paramsB * 1e9 * bwWeight;
      const kvBytes = 2 * layers * bs * ctx * 8 * 128 * bwKv;
      const totalBytes = weightBytes + kvBytes;
      const flops = 2 * paramsB * 1e9 * bs + 4 * layers * bs * ctx * 8 * 128;
      const ai = flops / totalBytes;
      const ridge = (peakTflops * 1e12) / (gpu.bw * 1e12);
      const tMemMs = (totalBytes / (gpu.bw * 1e12)) * 1000;
      const tCompMs = (flops / (peakTflops * 1e12)) * 1000;
      const tSolMs = Math.max(tMemMs, tCompMs);
      const totalKernels = layers * kpl;

      // Illustrative overheads. Do not infer a measured crossover from batch size.
      const tEager = tSolMs * 1.18 + totalKernels * 0.008;
      const tGraph = tSolMs * 1.15 + totalKernels * 0.0020;
      const cost = Number($("#rl-cost").value);
      $("#rl-cost-v").textContent = cost + "%";
      const tPdl = pdl ? tSolMs * 1.12 + totalKernels * 0.00035 : null;
      const tMk = tSolMs * (1 + cost / 100) + layers * 0.0012;
      const rate = (ms, n = 1) => (1000 * n / ms).toFixed(0);

      const bound = ai >= ridge ? "Compute-bound" : ai >= ridge * 0.5 ? "过渡区" : "Memory-bound";
      $("#rl-kpis").innerHTML = `
        <div class="kpi-card"><div class="kpi-label">算术强度 AI</div><div class="kpi-value">${ai.toFixed(1)}</div><div class="kpi-sub">FLOP / Byte</div></div>
        <div class="kpi-card"><div class="kpi-label">硬件拐点 Ridge</div><div class="kpi-value">${ridge.toFixed(0)}</div><div class="kpi-sub">FLOP / Byte</div></div>
        <div class="kpi-card"><div class="kpi-label">单步 SOL 下限</div><div class="kpi-value">${tSolMs.toFixed(2)} ms</div><div class="kpi-sub">单请求 ${rate(tSolMs)} tok/s<br>整批 ${rate(tSolMs, bs)} tok/s</div></div>
        <div class="kpi-card"><div class="kpi-label">瓶颈状态</div><div class="kpi-value" style="font-size:17px">${bound}</div><div class="kpi-sub">${ai < ridge ? "访存主导" : "算力主导"}</div></div>
      `;

      const rows = [
        { name: "Eager 逐算子", val: tEager, color: "#8b9ab0" },
        { name: "CUDA Graph", val: tGraph, color: "#d29922" },
        { name: "Graph + PDL", val: tPdl, color: "#58a6ff" },
        { name: "Megakernel", val: tMk, color: "#3fb950" },
      ];
      const available = rows.filter(r => r.val !== null);
      const maxT = Math.max(...available.map(r=>r.val));
      const best = available.reduce((a,b)=>a.val<=b.val ? a : b);
      $("#rl-bars").innerHTML = `<div class="rl-head"><span>教学估算</span><span>单步 ms</span><span>单请求</span><span>整批</span></div>` +
        rows.map(r => r.val === null ? `<div class="rl-disabled">Graph + PDL · 当前设备不可用</div>` :
          `<div class="rl-row"><b>${r.name}</b><span>${r.val.toFixed(2)}</span><span>${rate(r.val)}</span><span>${rate(r.val,bs)}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${r.val/maxT*100}%;background:${r.color}"></div></div></div>`).join("") +
          `<small>速度单位为 tok/s。整批 = 未取整的单请求速度 × ${bs}。</small>`;
      const threshold = ((Math.min(tEager,tGraph,tPdl ?? Infinity) - layers * 0.0012) / tSolMs - 1) * 100;
      $("#rl-advice").innerHTML = `<b>当前假设下耗时最短的是 ${best.name}</b>。融合额外成本低于约 ${threshold.toFixed(1)}% 时，Megakernel 在此模型中占优。调整滑块观察排名如何变化。
        <p>${pdl ? "PDL 还需内核显式配合。" : "A100 为 SM80。这里仅比较 BF16，排除 PDL 重叠路径。"}
        <a href="https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html" target="_blank" rel="noopener noreferrer">PDL 重叠要求算力版本 ≥ 9.0 ↗</a></p>`;
    };

    host.querySelectorAll("select, input").forEach((el) => el.addEventListener("input", calc));
    calc();
  }

  // Lab 2: SM Resource Budget & Wave Quantization Calculator
  function renderLabSmBudget(host) {
    const presets = {
      h20_l1: { label: "第 00 章 · H20 第一层（128 块）", gpu: "h20", sms: 78, c: 1, pw: 4, cw: 8, pr: 40, cr: 232, stg: 4, tb: 48, nt: 128 },
      h20_l2: { label: "第 00 章 · H20 第二层（32 块）", gpu: "h20", sms: 78, c: 1, pw: 4, cw: 8, pr: 40, cr: 232, stg: 4, tb: 48, nt: 32 },
      h20_90: { label: "H20 · 极端尾波示例（90 块）", gpu: "h20", sms: 78, c: 1, pw: 4, cw: 8, pr: 40, cr: 232, stg: 4, tb: 48, nt: 90 },
      cohere: { label: "Cohere 12-Warp (H100)", gpu: "h100", sms: 132, c: 1, pw: 4, cw: 8, pr: 40, cr: 232, stg: 4, tb: 48, nt: 144 },
      light2wg: { label: "2-WG 轻载 (H100)", gpu: "h100", sms: 132, c: 2, pw: 4, cw: 4, pr: 40, cr: 112, stg: 3, tb: 32, nt: 280 },
      ampere: { label: "Ampere 常规 (A100)", gpu: "a100", sms: 108, c: 1, pw: 4, cw: 4, pr: 40, cr: 128, stg: 3, tb: 44, nt: 120 },
    };

    host.innerHTML = `
      <div class="lab-card">
        <h2>Lab 2 · SM 预算 &amp; Wave 尾波计算器</h2>
        <p>按线程、寄存器与共享内存预算检查配置。H20 预设采用 12 个线程束的教学配额，复算第 00 章三算子的尾波。要按双 CTA 簇、16 个线程束和共享专家复算 MegaMoE，请进入 <a href="#lab:sm100">Lab 4 · SM100 调度</a>。</p>
        <div class="preset-bar">
          <span style="font-size:12px;color:var(--text-dim);margin-right:4px">快捷预设：</span>
          ${Object.entries(presets).map(([k, p]) => `<button type="button" class="filter-pill" data-preset="${k}">${escapeHtml(p.label)}</button>`).join("")}
        </div>
      </div>
      <div class="lab-grid-2">
        <div class="lab-card">
          <h3>硬件 &amp; Register / SMEM 配额</h3>
          <div class="ctrl-row"><label><span>目标 GPU 架构</span></label>
            <select id="sb-gpu">${DATA.gpus.map((g) => `<option value="${g.id}">${escapeHtml(g.name)} (${g.arch}, ${g.sms} SM, ${g.smemKb} KB)</option>`).join("")}</select>
          </div>
          <div class="ctrl-row"><label><span>SM 数量 S</span><b id="sb-sms-v">132</b></label>
            <input id="sb-sms" type="range" min="32" max="148" step="2" value="132" />
          </div>
          <div class="ctrl-row"><label><span>单 SM 并发 CTA 数 c</span><b id="sb-c-v">1 CTA/SM</b></label>
            <input id="sb-c" type="range" min="1" max="2" step="1" value="1" />
          </div>
          <div class="ctrl-row"><label><span>Control/Producer Warps (WG × 4)</span><b id="sb-pw-v">4 warps (128 thr)</b></label>
            <input id="sb-pw" type="range" min="4" max="8" step="4" value="4" />
          </div>
          <div class="ctrl-row"><label><span>Consumer Warps (WG × 4)</span><b id="sb-cw-v">8 warps (256 thr)</b></label>
            <input id="sb-cw" type="range" min="4" max="12" step="4" value="8" />
          </div>
          <div class="ctrl-row"><label><span id="sb-pr-lbl">Producer setmaxnreg.dec</span><b id="sb-pr-v">40 regs/thr</b></label>
            <input id="sb-pr" type="range" min="24" max="80" step="8" value="40" />
          </div>
          <div class="ctrl-row"><label><span id="sb-cr-lbl">Consumer setmaxnreg.inc</span><b id="sb-cr-v">232 regs/thr</b></label>
            <input id="sb-cr" type="range" min="96" max="248" step="8" value="232" />
          </div>
          <div class="ctrl-row"><label><span>Pipeline Stages</span><b id="sb-stg-v">4</b></label>
            <input id="sb-stg" type="range" min="2" max="6" step="1" value="4" />
          </div>
          <div class="ctrl-row"><label><span>单 Stage Tile 字节 (KB)</span><b id="sb-tb-v">48 KB</b></label>
            <input id="sb-tb" type="range" min="16" max="80" step="4" value="48" />
          </div>
          <div class="ctrl-row"><label><span>算子总任务 Tile 数 N</span><b id="sb-nt-v">144</b></label>
            <input id="sb-nt" type="range" min="16" max="400" step="2" value="144" />
          </div>
          <div class="ctrl-row">
            <label for="sb-ready"><span>可回填就绪任务数</span><b id="sb-ready-v">64</b></label>
            <input id="sb-ready" type="range" min="0" max="400" step="1" value="64" />
          </div>
          <label class="ev-toggle" style="margin-top:6px;cursor:pointer">
            <input id="sb-bf" type="checkbox" />
            <span>开启 SM Backfilling 回填模拟（用空闲槽位承接下游/并行任务）</span>
          </label>
        </div>
        <div class="lab-card">
          <h3>硬件校验 &amp; 尾波可视化</h3>
          <div id="sb-res"></div>
        </div>
      </div>
    `;

    const calc = () => {
      const gpu = DATA.gpus.find((g) => g.id === $("#sb-gpu").value) || DATA.gpus[0];
      const supportsSetMaxNReg = gpu.arch !== "sm_80";
      const sms = Number($("#sb-sms").value);
      const c = Number($("#sb-c").value);
      const pw = Number($("#sb-pw").value);
      const cw = Number($("#sb-cw").value);
      const pr = Number($("#sb-pr").value);
      const cr = Number($("#sb-cr").value);
      const stg = Number($("#sb-stg").value);
      const tb = Number($("#sb-tb").value);
      const nt = Number($("#sb-nt").value);
      const readyTasks = Number($("#sb-ready").value);
      $("#sb-ready-v").textContent = String(readyTasks);
      const useBf = $("#sb-bf").checked;

      const totalWarps = pw + cw;
      const totalThreads = totalWarps * 32;
      const threadsOk = totalThreads <= 1024;

      $("#sb-sms-v").textContent = String(sms);
      $("#sb-c-v").textContent = `${c} CTA/SM`;
      $("#sb-pw-v").textContent = `${pw} warps (${pw * 32} thr)`;
      $("#sb-cw-v").textContent = `${cw} warps (${cw * 32} thr)`;
      $("#sb-pr-lbl").textContent = supportsSetMaxNReg ? "Producer setmaxnreg.dec" : "Producer 目标 regs（无 setmaxnreg）";
      $("#sb-cr-lbl").textContent = supportsSetMaxNReg ? "Consumer setmaxnreg.inc" : "Consumer 目标 regs（按统一上限计）";
      $("#sb-pr-v").textContent = `${pr} regs/thr`;
      $("#sb-cr-v").textContent = `${cr} regs/thr`;
      $("#sb-stg-v").textContent = String(stg);
      $("#sb-tb-v").textContent = `${tb} KB`;
      $("#sb-nt-v").textContent = String(nt);

      const maxRegCap = gpu.regs;
      const maxSmemCap = gpu.smemKb;
      const effPr = supportsSetMaxNReg ? pr : Math.max(pr, cr);
      const effCr = supportsSetMaxNReg ? cr : Math.max(pr, cr);
      const pRegs = pw * 32 * effPr * c;
      const cRegs = cw * 32 * effCr * c;
      const totalRegs = pRegs + cRegs;
      const regPctP = Math.min(100, (pRegs / maxRegCap) * 100);
      const regPctC = Math.min(100 - regPctP, (cRegs / maxRegCap) * 100);
      const regOk = totalRegs <= maxRegCap;

      const metaKb = 16;
      const smemPerCta = stg * tb + metaKb;
      const totalSmemKb = smemPerCta * c;
      const smemOk = totalSmemKb <= maxSmemCap;

      const allOk = threadsOk && regOk && smemOk;
      const waveCap = sms * c;
      const { waves, tailActive, tailIdle, filled, remainingIdle, tailWithBf, avgWithBf } =
        waveBudget(nt, waveCap, useBf, readyTasks);
      const cells = [];
      for (let i = 0; allOk && i < waveCap; i++) {
        const [cls, state] = i < tailActive ? ["tail-busy", "当前算子任务"]
          : i < tailActive + filled ? ["backfill", "已回填就绪任务"] : ["tail-idle", "暂时空闲"];
        cells.push(`<div class="wave-sm ${cls}" title="本波第 ${i + 1} 个逻辑槽位 · ${state}"></div>`);
      }

      const archNote = !supportsSetMaxNReg
        ? `<div class="lab-callout" style="margin-top:10px;border-left-color:#d29922;background:rgba(210,153,34,0.12)"><b>Ampere (${gpu.arch}) 架构提示</b>：不支持 Hopper 动态 <code>setmaxnreg</code>，所有线程按 <code>max(${pr}, ${cr}) = ${effCr}</code> regs/thr 统一分配。</div>`
        : gpu.arch === "sm_100a"
        ? `<div class="lab-callout" style="margin-top:10px"><b>Blackwell (${gpu.arch}) 架构提示</b>：除 ${maxRegCap.toLocaleString()} 通用寄存器外，还拥有额外 <b>256 KB TMEM</b> 存放 <code>tcgen05</code> 累加器，实际寄存器余量更充裕。</div>`
        : "";

      $("#sb-res").innerHTML = `
        <div style="font-size:13px;margin-bottom:6px">
          <b>单 CTA 线程数</b>：${totalThreads} / 1,024（${totalWarps} warps × ${c} CTA/SM = ${totalThreads * c} thr/SM）
          <span class="${threadsOk ? "status-ok" : "status-err"}">${threadsOk ? "✓ 合法" : "✗ 超过 1,024 线程/CTA 上限！"}</span>
        </div>

        <div style="font-size:13px;margin-top:12px;margin-bottom:4px">
          <b>Register 堆总量</b>：${totalRegs.toLocaleString()} / ${maxRegCap.toLocaleString()}（${((totalRegs / maxRegCap) * 100).toFixed(1)}%）
          <span class="${regOk ? "status-ok" : "status-err"}">${regOk ? "✓ 可塞入单 SM" : `✗ 超限 +${(totalRegs - maxRegCap).toLocaleString()}！将失败或 Spill`}</span>
        </div>
        <div class="budget-meter">
          <div class="budget-seg ${regOk ? "" : "over"}" style="width:${regPctP.toFixed(1)}%;background:#58a6ff">${regPctP >= 14 ? pRegs.toLocaleString() : ""}</div>
          <div class="budget-seg ${regOk ? "" : "over"}" style="width:${regPctC.toFixed(1)}%;background:#3fb950">${regPctC >= 14 ? cRegs.toLocaleString() : ""}</div>
        </div>
        <div style="font-size:11.5px;color:var(--text-dim);margin-bottom:14px">蓝：Control/Producer ${pRegs.toLocaleString()} (${pw * 32}×${effPr}×${c}) · 绿：Consumer ${cRegs.toLocaleString()} (${cw * 32}×${effCr}×${c})</div>

        <div style="font-size:13px;margin-bottom:4px">
          <b>Dynamic SMEM</b>：${totalSmemKb} KB / ${maxSmemCap} KB（每 CTA ${stg}×${tb}+${metaKb} = ${smemPerCta} KB × ${c}）
          <span class="${smemOk ? "status-ok" : "status-err"}">${smemOk ? "✓ 安全" : `✗ 超过 ${gpu.name} 上限 +${totalSmemKb - maxSmemCap} KB`}</span>
        </div>
        <div class="budget-meter">
          <div class="budget-seg ${smemOk ? "" : "over"}" style="width:${Math.min(100, (totalSmemKb / maxSmemCap) * 100).toFixed(1)}%;background:#bc8cff">${((totalSmemKb / maxSmemCap) * 100) >= 22 ? `${totalSmemKb} / ${maxSmemCap} KB` : ""}</div>
        </div>

        ${!allOk ? `<p class="status-err" role="alert">资源超限，当前配置不可实现。请降低并发线程块数或资源配额后再查看尾波。</p>` : `
        <div class="lab-grid-4 sb-wave-kpis">
          <div class="kpi-card"><div class="kpi-label">执行波数</div><div class="kpi-value">${waves}</div><div class="kpi-sub">每波 ${waveCap} 个槽位</div></div>
          <div class="kpi-card"><div class="kpi-label">${useBf ? "回填后" : ""}尾波槽位占用率</div><div class="kpi-value">${tailWithBf.toFixed(2)}%</div><div class="kpi-sub">${tailActive + filled} / ${waveCap} 个槽位</div></div>
          <div class="kpi-card"><div class="kpi-label">平均槽位占用率</div><div class="kpi-value">${avgWithBf.toFixed(2)}%</div><div class="kpi-sub">${nt + filled} / ${waves * waveCap} 个槽位</div></div>
        </div>
        <p>尾波原有 ${tailIdle} 个空位，${useBf ? `就绪 ${readyTasks} 个任务，` : ""}回填 ${filled} 个，仍空闲 ${remainingIdle} 个。</p>
        <div class="wave-legend">
          <span><i class="legend-dot" style="background:#58a6ff"></i>当前算子 (${tailActive})</span>
          <span><i class="legend-dot" style="background:#bc8cff"></i>回填 (${filled})</span>
          <span><i class="legend-dot" style="background:rgba(248,81,73,0.28);border:1px dashed rgba(248,81,73,0.7)"></i>空闲 (${remainingIdle})</span>
        </div>
        <div class="wave-strip">${cells.join("")}</div>
        <p class="lab-callout">每格代表本波的一个逻辑槽位，具体执行的 SM 可随调度变化。假设波次等时且回填任务覆盖整个空闲窗口，平均值只统计当前算子的 ${waves} 波，包含提前派发的任务。带宽和 SOL 需另行测量。</p>`}
        ${archNote}
      `;
    };

    const applyPreset = (key) => {
      const p = presets[key];
      if (!p) return;
      $("#sb-gpu").value = p.gpu;
      $("#sb-sms").value = p.sms;
      $("#sb-c").value = p.c;
      $("#sb-pw").value = p.pw;
      $("#sb-cw").value = p.cw;
      $("#sb-pr").value = p.pr;
      $("#sb-cr").value = p.cr;
      $("#sb-stg").value = p.stg;
      $("#sb-tb").value = p.tb;
      $("#sb-nt").value = p.nt;
      $("#sb-bf").checked = false;
      $("#sb-ready").value = readyPartials;
      host.querySelectorAll("[data-preset]").forEach((b) => b.classList.toggle("active", b.dataset.preset === key));
      calc();
    };

    $("#sb-gpu").addEventListener("change", (e) => {
      const g = DATA.gpus.find((x) => x.id === e.target.value);
      if (g) $("#sb-sms").value = g.sms;
      host.querySelectorAll("[data-preset]").forEach((b) => b.classList.remove("active"));
      calc();
    });
    host.querySelectorAll("input").forEach((el) => el.addEventListener("input", () => {
      host.querySelectorAll("[data-preset]").forEach((b) => b.classList.remove("active"));
      calc();
    }));
    host.querySelectorAll("[data-preset]").forEach((btn) => btn.addEventListener("click", () => applyPreset(btn.dataset.preset)));
    applyPreset("h20_l1");
  }

  // Lab 3: PTX & Source Symbol Explorer
  function renderLabSymbols(host) {
    function sourceLink(s) {
      if (s.symbol === "griddepcontrol") return '<a class="mk-source" href="https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html" target="_blank" rel="noopener noreferrer">NVIDIA · PDL 文档 ↗</a>';
      if (!s.source) return "";
      const [path, from, to] = s.source;
      return `<a class="mk-source" href="${DATA.deepGemm}/${path}#L${from}-L${to}" target="_blank" rel="noopener noreferrer">${escapeHtml(path)} · L${from}–${to} ↗</a>`;
    }
    const cats = ["全部", ...Array.from(new Set(DATA.symbolCatalog.map((s) => s.category)))];
    let curCat = "全部";
    let curQ = "";

    host.innerHTML = `
      <div class="lab-card">
        <h2>Lab 3 · PTX 内存序 &amp; 源码符号速查</h2>
        <p>点击章号查看正文，点击行号打开 DeepGEMM <code>09e7d8e</code>。离线时可按路径与行号查找。Weight Prefetch 和 setmaxnreg 指向实现示例，通用概念保留章内讲解。</p>
        <input id="sym-search" class="ctrl-input" style="width:100%;max-width:420px;margin:10px 0 12px" placeholder="筛选 TaskInfo、tcgen05、L2KBlockDependency…" />
        <div class="chip-bar" id="sym-cats">${cats.map((c) => `<button class="filter-pill${c === "全部" ? " active" : ""}" data-cat="${escapeHtml(c)}">${escapeHtml(c)}</button>`).join("")}</div>
        <div id="sym-table-wrap" class="table-scroll"></div>
      </div>
    `;

    const draw = () => {
      const q = curQ.trim().toLowerCase();
      const rows = DATA.symbolCatalog.filter((s) => {
        if (curCat !== "全部" && s.category !== curCat) return false;
        if (!q) return true;
        return s.symbol.toLowerCase().includes(q) || s.desc.toLowerCase().includes(q) || s.category.toLowerCase().includes(q);
      });
      $("#sym-table-wrap").innerHTML = `
        <table class="sym-table">
          <thead><tr><th>符号 / 术语</th><th>分类</th><th>技术说明与源码</th><th>章节</th></tr></thead>
          <tbody>
            ${rows.map((s) => `
              <tr>
                <td><code>${escapeHtml(s.symbol)}</code></td>
                <td><span class="sym-chip">${escapeHtml(s.category)}</span></td>
                <td>${escapeHtml(s.desc)}${sourceLink(s)}</td>
                <td>${s.chapters.map((cid) => `<button class="sym-go-btn" data-go-ch="${escapeHtml(cid)}">${escapeHtml((chapterMap.get(cid)?.label || cid).split("·")[0].trim())}</button>`).join(" ")}</td>
              </tr>
            `).join("") || `<tr><td colspan="4" style="color:var(--text-muted);text-align:center;padding:18px">无匹配条目</td></tr>`}
          </tbody>
        </table>
      `;
      host.querySelectorAll("[data-go-ch]").forEach((b) => {
        b.addEventListener("click", () => openSymbol(b.dataset.goCh, b.closest("tr").querySelector("code").textContent));
      });
    };

    host.querySelector("#sym-search").addEventListener("input", (e) => { curQ = e.target.value; draw(); });
    host.querySelectorAll("#sym-cats .filter-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        curCat = btn.dataset.cat;
        host.querySelectorAll("#sym-cats .filter-pill").forEach((x) => x.classList.toggle("active", x === btn));
        draw();
      });
    });
    draw();
  }

  // ---------- Hash Routing & Init ----------
  function routeFromHash() {
    const raw = location.hash.slice(1);
    if (raw.startsWith("lab:")) {
      const lab = raw.slice(4);
      if (LAB_TITLES[lab]) {
        openLab(lab, false);
        return;
      }
    } else if (raw.startsWith("ch:")) {
      const rest = raw.slice(3);
      const [cidEnc, secId] = rest.split("@");
      const cid = decodeURIComponent(cidEnc || "");
      if (chapterMap.has(cid)) {
        navigateToChapter(cid, false, secId || null);
        return;
      }
    }
    navigateToChapter(DATA.chapters[0].id, false);
  }

  function init() {
    applyTheme(localStorage.getItem(STORAGE_THEME) || "dark");
    renderSidebar();
    wireLightbox();

    $("#btn-sidebar-toggle").addEventListener("click", toggleSidebar);
    $("#sidebar-backdrop").addEventListener("click", closeMobileSidebar);
    $("#brand-home").addEventListener("click", () => navigateToChapter(DATA.chapters[0].id));
    $("#btn-theme-toggle").addEventListener("click", async () => {
      const cur = document.documentElement.getAttribute("data-theme") || "dark";
      applyTheme(cur === "dark" ? "light" : "dark");
      // All other visuals inherit their theme. Keep the reader's input and scroll position.
      for (const el of $$(".mermaid-container[data-source]")) await drawMermaid(el);
    });
    $("#btn-search-open").addEventListener("click", openSearch);
    $("#btn-search-close").addEventListener("click", closeSearch);
    $("#search-backdrop").addEventListener("click", closeSearch);
    $("#search-input").addEventListener("input", (e) => runSearch(e.target.value));
    $("#btn-back-top").addEventListener("click", () => $("#main-pane").scrollTo({ top: 0, behavior: "smooth" }));
    $$(".nav-lab-btn").forEach((btn) => btn.addEventListener("click", () => openLab(btn.dataset.lab)));

    $("#main-pane").addEventListener("scroll", () => {
      if (scrollRafPending) return;
      scrollRafPending = true;
      requestAnimationFrame(() => {
        scrollRafPending = false;
        updateScrollState();
      });
    }, { passive: true });

    window.addEventListener("keydown", (e) => {
      const inInput = ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName);
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        openSearch();
      } else if (e.key === "/" && !inInput) {
        e.preventDefault();
        openSearch();
      } else if (e.key === "[" && !inInput) {
        toggleSidebar();
      } else if (e.key === "Escape") {
        closeSearch();
        $("#lightbox-modal").classList.add("hidden");
      }
    });
    window.addEventListener("hashchange", routeFromHash);

    routeFromHash();
  }

  init();
})();
