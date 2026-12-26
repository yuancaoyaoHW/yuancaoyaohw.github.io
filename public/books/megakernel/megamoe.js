/* Interactive reading figures and the SM100 lab. Runs from file:// as well as Pages. */
const MegaMoEView = (() => {
  "use strict";
  const { models, ranks, topk, capacity, simulate } = MegaMoEModel;
  const repo = window.MEGAKERNEL_BOOK_DATA.deepGemm;
  const kernel = "deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh";
  const scheduler = "deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh";
  const chapter = "#ch:01_DeepGEMM_MegaMoE实战拆解@sec-";
  const num = n => n.toLocaleString("en-US", {maximumFractionDigits: 2});
  const link = (path, range, label) => {
    const [start, end] = range.split("-");
    return `<a target="_blank" rel="noopener noreferrer" href="${repo}/${path}#L${start}-L${end}" title="${path}">${label} · L${range} ↗</a>`;
  };
  const option = (key, text) => `<option value="${key}">${text}</option>`;

  // Columns are dependency checkpoints, not ticks on a clock. Each lane is one role.
  const events = [
    {
      name: "准备", title: "先选好专家，调用才开始",
      action: "卡 0 把词元 7 的 FP8 输入、尺度和 6 对专家号与路由权重放入对称缓冲。槽 2 选中专家 53，权重矩阵早已放在卡 1。",
      overlap: "各卡各启动一个融合内核。Top-K、权重重排和输入准备在本图的内核边界之外。",
      ref: ["tests/test_mega_moe_inference.py", "247-279", "调用入口"],
    },
    {
      name: "发布", title: "来源卡发索引，专家卡先做本地工作",
      action: "卡 0 统计每位专家的行数，向卡 1 发布计数和来源索引 45。FP8 路径中两者可能独立到达。卡 1 从索引还原词元 7 和槽 2。",
      overlap: "共享专家的输入就在本卡。Warp 7 可先发共享 L1，派发束同时交换路由。此时还不能根据计数读激活。",
      ref: [kernel, "388-415", "发布计数与索引"],
    },
    {
      name: "拉取", title: "知道要算哪几行，权重就能先搬",
      action: "卡 1 收齐各来源计数后按专家分块。派发束看到非零来源索引，才从卡 0 拉激活、尺度和路由权重，并保留返回地址。",
      overlap: "调度束向簇内两个 CTA 发布任务。Warp 5 可以加载指定专家的权重，Warp 4 仍在等当前输入块。",
      ref: [kernel, "614-688", "定位来源行"],
    },
    {
      name: "L1", title: "整块输入就绪，计算第一层",
      action: "这里假设词元 7 落在专家 53 的第二个行块，首次使用物理槽。81 行有效输入连同填充共贡献 128。Warp 4 取得就绪信号，等两路加载完成后由 Warp 6 发起乘加。",
      overlap: "L1 尾处理做 SwiGLU、乘路由权重并量化为 FP8。每写完 64 列就翻转一位。派发束还可以为其他行块取数。",
      ref: [kernel, "802-818", "激活加载等待"],
    },
    {
      name: "L2", title: "先读已经写完的 K 段",
      action: "预热后，调度器确认该行块的 L1 列簇都已被领取，再发布 L2。首段 K 需要位 0 和位 1 都就绪。它们各代表 64 列，凑齐 128 列才允许加载。",
      overlap: "同一 L2 任务依次累加 24 个 K 段。前段乘加可与其他簇的后段 L1 写出交错。最后一段完成前还拿不到完整输出。",
      ref: [scheduler, "151-178", "逐段依赖"],
    },
    {
      name: "回写", title: "分片写回原槽，等待其他任务收尾",
      action: "卡 1 按来源元数据把各列的 BF16 结果直接写回卡 0 的词元 7、槽 2。专家 49 回到槽 1。两路都已在 L1 加权。",
      overlap: "本例共享 L2 有 112 个簇任务，超过一波 74 个，安排在路由任务之后。槽 2 写完时，本卡其他 L2 任务可能还没结束。",
      ref: [kernel, "1393-1417", "按槽回写"],
    },
    {
      name: "通知", title: "写入卡完成全部 L2，才发通知",
      action: "卡 1 尾处理线程完成卡内网格同步，再向每张来源卡的计数加一。卡 0 对应的减一与加一配对，卡 1 的计数归零后，槽 1、2 一起通过这项检查。",
      overlap: "卡 0 也要先完成自己的尾处理同步。词元 7 的归并检查卡 0、1、2、3 的信号，其他词元可能等不同的卡。",
      ref: [kernel, "1469-1515", "同步与通知"],
    },
    {
      name: "归并", title: "还原词元 7 的一行输出",
      action: "来源卡先取共享专家贡献，再按有效槽顺序读回各路向量，用 FP32 累加。输出写到 y[7]，测试默认写 BF16。可选的 RMSNorm 在求和后执行。",
      overlap: "派发束与尾处理束会合后可并行清理工作区。清理路径还有跨卡屏障。某一行就绪并不意味着所有线程块已经退出。",
      ref: [kernel, "1517-1618", "归并与输出"],
    },
  ];

  const lanes = [
    ["卡 0 · 来源", "blue",  ["选专家", "发索引", "供读取", "", "", "收分片", "查计数", "写 y"]],
    ["派发束", "blue",     ["", "计行数", "拉输入", "取下块", "取后续", "", "会合", "清理"]],
    ["调度束", "violet",   ["", "共享 L1", "发 L1", "预热", "交错发", "共享 L2", "", ""]],
    ["路由 L1", "green",   ["", "", "预取 W", "乘加", "写后段", "", "", ""]],
    ["路由 L2", "green",   ["", "", "", "", "读首段", "写槽 2", "同步", ""]],
    ["卡间协作", "amber",   ["", "传计数", "传激活", "", "", "传结果", "发通知", "清理屏障"]],
  ];
  const stalls = {
    3: { label: "输入少一行", row: 3, cell: "等输入", title: "计数只有 127，激活束停在 L1 入口",
      action: "假设最后一个有效位置的 48 个计数单位已到，另一个普通位置还没到。79 + 48 = 127，离本代目标 128 还差 1。",
      overlap: "可以先取权重、处理别的已就绪块。即使补齐权重，也不能替缺失的输入发信号。", ref: [kernel, "575-582", "派发束发布计数"] },
    4: { label: "位 1 迟到", row: 4, cell: "等位 1", title: "L2 已领到任务，第一段仍不能加载",
      action: "位 0、2、3 已就绪，位 1 还缺。当前 FP8 路径要等相邻两位，不能越过第一段去算第二段。",
      overlap: "Warp 5 仍可预取权重，直到流水槽用尽。这时应查 L1 对应列的尾处理和写出。", ref: [kernel, "1293-1307", "L1 发布位图"] },
    6: { label: "卡 1 拖尾", row: 5, cell: "等卡 1", title: "槽 2 已写回，整行仍在等卡 1",
      action: "假设卡 1 还在写另一个词元。尾处理尚未全部通过网格同步，无法向卡 0 发完成通知。槽 1、2 共用的计数仍未归零。",
      overlap: "卡 0 上不依赖卡 1 的其他词元可由空闲归并组推进。先看卡 1 的实收行块与最后一次写入，再查链路。", ref: [kernel, "1469-1480", "卡级完成条件"] },
  };

  function timeline(host) {
    host.innerHTML = `
      <div class="mk-top"><strong>词元 7 · 槽 2　卡 0 → 卡 1 → 卡 0</strong><span>逻辑顺序 · 非时间比例</span></div>
      <div class="mk-sequence" role="group" aria-label="选择执行阶段">
        <span class="mk-lead">执行阶段 →</span>
        ${events.map((e,i)=>`<button type="button" data-step="${i}"><small>0${i+1}</small>${e.name}</button>`).join("")}
      </div>
      <div class="mk-lanes" aria-label="跨卡调用的泳道图"></div>
      <div class="mk-incident"><span>模拟等待</span>${Object.entries(stalls).map(([i,s])=>`<button type="button" data-stall="${i}">${s.label}</button>`).join("")}</div>
      <div class="mk-story" aria-live="polite"></div>
      <div class="mk-actions"><button type="button" data-prev>← 上一步</button><span></span><button type="button" data-next></button></div>`;
    let step = 0, blocked = false;
    const prev = host.querySelector("[data-prev]"), next = host.querySelector("[data-next]");
    function draw() {
      const event = blocked ? stalls[step] : events[step];
      host.querySelectorAll("[data-step]").forEach(b => b.setAttribute("aria-pressed", Number(b.dataset.step) === step));
      host.querySelectorAll("[data-stall]").forEach(b => b.setAttribute("aria-pressed", blocked && Number(b.dataset.stall) === step));
      host.querySelector(".mk-lanes").innerHTML = lanes.map(([name, tone, cells], row) => {
        const items = cells.map((text, index) => {
          const active = step === index, wait = active && event.row === row;
          const label = wait ? event.cell : blocked && active && step === 6 && row === 1 ? "等会合" : text;
          return `<span class="${label ? tone : ""}${active ? " current" : ""}${wait ? " blocked" : ""}${blocked && index > step ? " pending" : ""}">${label}</span>`;
        });
        return `<div class="mk-lane"><b>${name}</b>${items.join("")}</div>`;
      }).join("");
      host.querySelector(".mk-story").innerHTML = `<strong>${event.title}</strong>
        <p>${event.action}</p><p>${event.overlap}</p>${link(...event.ref)}`;
      host.querySelector(".mk-actions span").textContent = `${step + 1} / ${events.length}`;
      prev.disabled = step === 0;
      next.textContent = blocked ? "解除等待" : step === events.length - 1 ? "回到起点" : "下一步 →";
    }
    host.addEventListener("click", e => {
      const b = e.target.closest("button");
      if (!b) return;
      if (b.hasAttribute("data-stall")) {
        blocked = !blocked || step !== Number(b.dataset.stall);
        step = Number(b.dataset.stall);
      } else {
        if (b === prev) step = Math.max(0, step - 1);
        else if (b === next) step = blocked ? step : (step + 1) % events.length;
        else step = Number(b.dataset.step);
        blocked = false;
      }
      draw();
    });
    draw();
  }

  // Isolate one overlap window. Keep the remote notification absolute, not relative
  // to local completion, to show when the critical path switches to another rank.
  function overlap(host) {
    host.innerHTML = `
      <div class="mk-top"><strong>同一份工作 · 只改变拉取与 L1 的重叠</strong><span>教学刻度，非 μs</span></div>
      <label class="mk-peer">另一张卡的通知到达时刻 <output for="moe-peer"></output>（竖虚线）
        <input id="moe-peer" type="range" min="8" max="14" step="1" value="8"></label>
      <div class="mk-chart" aria-live="polite"></div>
      <div class="mk-key"><span>拉取</span><span>L1</span><span>本卡收尾</span><span>等通知</span><span>归并</span></div>`;
    const slider = host.querySelector("input");
    const segment = (start,len,type,label) => len > 0 ?
      `<span class="mk-unit ${type}" style="grid-column:${start+1} / span ${len}">${label}</span>` : "";
    function draw() {
      const peer = Number(slider.value);
      host.style.setProperty("--mk-peer", (peer * 100 / 15) + "%");
      host.querySelector("output").textContent = `t = ${peer}`;
      const end = finish => Math.max(peer, finish) + 1;
      const saved = end(12) - end(10);
      const group = (name, start) => {
        const finish = start + 8;
        return `<div class="mk-top"><strong>${name}</strong><span>本卡 t = ${finish} 就绪　·　整行 t = ${end(finish)} 完成</span></div>
          <div class="mk-track">${segment(0,2,"pull","A")}${segment(2,2,"pull","B")}</div>
          <div class="mk-track">${segment(start,3,"first","A")}${segment(start+3,3,"first","B")}${segment(start+6,2,"tail","尾")}
          ${segment(finish,peer-finish,"wait","等")}${segment(end(finish)-1,1,"merge","合")}</div>`;
      };
      host.querySelector(".mk-chart").innerHTML = `
        <div class="mk-axis">${[0,3,6,9,12,15].map(n=>`<span>${n}</span>`).join("")}</div>
        ${group("分立",4)}${group("交错",2)}
        <p class="mk-note"><b>本卡提前 2 格，整行提前 ${saved} 格。</b> ${[
          "两条路径都要等对端。只优化本卡，整行无法更早完成。",
          "交错路径提前完成本卡工作，却要等对端 1 格，只剩 1 格收益。",
          "对端不晚于交错路径的本卡工作就绪，节省的 2 格全部保留。"
        ][saved]}</p>`;
    }
    slider.addEventListener("input", draw);
    draw();
  }

  function performance(host) {
    const sizes = models.pro.data.map(row => row[0]);
    host.innerHTML = `
      <div class="mk-top"><strong>EP8 · 8 卡平均值</strong><a href="https://github.com/deepseek-ai/DeepGEMM/pull/316" target="_blank" rel="noopener noreferrer">DeepGEMM #316 ↗</a></div>
      <div class="mk-choices" role="group" aria-label="每卡输入词元数">
        ${sizes.map((n,i)=>`<button type="button" data-batch="${i}">${num(n)}</button>`).join("")}
      </div>
      <div class="mk-bench" aria-live="polite"></div>`;
    const choices = host.querySelectorAll("[data-batch]");
    function draw(index) {
      choices.forEach((b,i)=>b.setAttribute("aria-pressed", i === index));
      const t = sizes[index];
      host.querySelector(".mk-bench").innerHTML = `
        <div class="mk-tokens">每卡 ${num(t)} 个词元 × 8 卡 = 全组 ${num(t * ranks)} 个词元</div>
        <div class="mk-top"><strong>相同工作量下的相对耗时</strong><span>各模型的 legacy 设为 100%</span></div>
        ${[models.flash, models.pro].map(m => {
          const [, time, speedup] = m.data[index];
          const pct = 100 / speedup;
          return `<div class="mk-model">
            <div class="mk-top"><strong>${m.name}</strong><span>${time.toFixed(1)} μs　<b>${speedup.toFixed(2)}×</b></span></div>
            <div class="mk-bar" aria-hidden="true"><i style="width:${pct}%"></i></div>
            <div class="mk-top"><span>相对耗时 ${pct.toFixed(1)}%</span><span>折算节省 ${(100-pct).toFixed(1)}%</span></div>
          </div>`;
        }).join("")}
        <p class="mk-note">${[
          "每卡只有 1 个词元。全组 48 条路由，任务容易分散。固定开销占比需要从实际时间线上核对。",
          "两种模型的输入词元数相同。均匀路由时 Flash 平均每专家 96 行，Pro 为 64 行，矩阵宽度和权重规模也不同。",
          "相对 512，每卡词元数变为 16 倍，Flash 的融合耗时约为 8.76 倍，Pro 约为 7.63 倍。每个词元分摊的时间下降。",
          "从 8192 增至 32768，两种模型的加速比均有回升。只凭批量大小不能推断融合收益会单调下降。",
        ][index]}</p>`;
    }
    choices.forEach((b,i) => b.addEventListener("click", () => draw(i)));
    draw(1);
  }

  function lab(host) {
    host.innerHTML = `<div class="mk-lab">
      <div class="lab-card">
        <h2>Lab 4 · SM100 上的 MegaMoE 调度</h2>
        <p>8 卡，Top‑6，FP8 × FP4。假设每卡 ${MegaMoEModel.smCount} 个 SM，1 CTA / SM，两个 CTA 组成一个簇。固定每卡输入后切换路由分布，比较各卡任务量。分配为教学构造，调度参数按源码计算。</p>
        <div class="mk-inputs">
          <label>模型形状<select id="ep-model">${Object.entries(models).map(([k,m])=>option(k,m.name)).join("")}</select></label>
          <label>每卡输入词元<select id="ep-tokens">${[1,2,16,64,128,256,512,1024,1536,2048,8192].map(n=>option(n,num(n))).join("")}</select></label>
          <label>路由分布<select id="ep-mode"><option value="even">均匀分配</option><option value="expert">集中给每卡 6 个专家</option><option value="rank">集中给卡 0</option></select></label>
        </div>
        <div class="mk-controls">
          <label>集中比例 <output for="ep-skew"></output><input type="range" id="ep-skew" min="0" max="100" step="5" value="50"></label>
          <label><input id="ep-shared" type="checkbox" checked> 启用 1 个共享专家</label>
        </div>
        <div class="mk-explain"></div>
        <div class="mk-incident"><span>试一试</span>
          <button type="button" data-example="short">2 行 · 预热修正</button>
          <button type="button" data-example="early">16 行 · 共享 L2 前置</button>
          <button type="button" data-example="rank">512 行 · 卡间倾斜</button>
          <button type="button" data-example="expert">512 行 · 专家集中</button>
          <button type="button" data-example="even">恢复默认</button>
        </div>
      </div>
      <div class="lab-card">
        <div class="mk-top"><h3>各卡收到的路由</h3><span>选一张卡查看调度</span></div>
        <div class="mk-ranks" role="group" aria-label="查看某张卡的专家负载"></div>
        <p class="mk-total"></p>
      </div>
      <div class="lab-card">
        <div class="mk-schedule" aria-live="polite"></div>
        <details><summary>核对分块、预热公式和资源用量</summary><div class="mk-budget"></div></details>
        <p>回到 <a href="${chapter}6">完整执行时间线</a>　·　<a href="${chapter}7">EP8 性能分析</a></p>
      </div></div>`;
    const $ = s => host.querySelector(s);
    const model = $("#ep-model"), tokens = $("#ep-tokens"), mode = $("#ep-mode"), skew = $("#ep-skew"), shared = $("#ep-shared");
    let rank = 0;
    $(".mk-ranks").innerHTML = Array.from({length:ranks},(_,i)=>`<button type="button" data-rank="${i}"></button>`).join("");
    const rankButtons = host.querySelectorAll("[data-rank]");
    const metric = (title, value, hint) => `<div><small>${title}</small><strong>${value}</strong><span>${hint}</span></div>`;
    function draw() {
      const t = Number(tokens.value);
      const state = simulate(model.value, t, mode.value, Number(skew.value), shared.checked);
      const { cards, mean, moved, local, height, a, b, sharedL1, sharedL2, stages, stage, fixed, ring } = state;
      const card = cards[rank];
      const peak = Math.max(...cards.map(c => c.n));
      const all = t * ranks * topk;
      const base = simulate(model.value, t, "even", 0, shared.checked).cards[rank];
      const early = sharedL2 > 0 && sharedL2 <= capacity;
      skew.disabled = mode.value === "even";
      $("output").textContent = skew.disabled ? "0%" : skew.value + "%";
      $(".mk-explain").textContent = mode.value === "even"
        ? "每卡的实收目标为输入行数的 6 倍，余数按专家编号从小到大分配。"
        : mode.value === "rank"
        ? `其余每张卡把 ${num(moved)} 组 Top‑6 改派给卡 0。卡内按专家均分。${num(moved * 7 * topk)} 条路由改变了目的卡。`
        : `每卡把 ${num(moved)} 组 Top‑6 集中给本卡前 6 位专家，其余组均分。卡间总量不变。`;
      rankButtons.forEach((button,i) => {
        const c = cards[i];
        button.setAttribute("aria-pressed", i === rank);
        button.innerHTML = `<span>卡 ${i}</span><span class="mk-bar"><i style="width:${100*c.n/peak}%"></i></span>
          <strong>${num(c.n)} 行</strong><span>${num(c.blocks)} 块</span>`;
      });
      $(".mk-total").innerHTML = `全组 ${num(t*ranks)} 个词元，<b>${num(all)} 条路由</b>。每卡平均 ${num(all/ranks)} 行，最忙卡是均值的 <b>${(peak/(all/ranks)).toFixed(2)} 倍</b>。共享专家另计。`;

      const hot = Math.max(...card.rows);
      const occupied = card.rows.filter(n=>n>0).length;
      const diff = card.blocks - base.blocks;
      const distribution = new Map();
      card.rows.forEach(n=>distribution.set(n,(distribution.get(n)||0)+1));
      const detail = [...distribution].sort(([x],[y])=>y-x).map(([n,k])=>`${k} 位 × ${num(n)} 行`).join("，");
      const sharedText = !shared.checked ? "已关闭共享专家，仅发路由任务。" :
        `共享 L1 先发 ${num(sharedL1)} 个任务。共享 L2 有 ${Math.ceil(t/height)} × ${b} = ${num(sharedL2)} 个任务，${early ? "一波能装下，在等路由计数前发放。" : "超过一波，在路由任务发完后再发放。"}`;
      $(".mk-schedule").innerHTML = `
        <div class="mk-top"><h3>卡 ${rank} · 按簇发任务</h3><span>每波 ${capacity} 个簇　·　每簇 256 列</span></div>
        <div class="mk-metrics">
          ${metric("每块容量", height + " 行", `预期每专家 ${num(mean)} 行`)}
          ${metric("路由行块", num(card.blocks), `均匀时 ${num(base.blocks)} 块`)}
          ${metric("L1 任务", num(card.l1), `单独排 ${card.waves1} 波`)}
          ${metric("L2 任务", num(card.l2), `单独排 ${card.waves2} 波`)}
        </div>
        <p>${local} 位专家中 ${occupied} 位收到输入。${detail}。${hot ? `最忙专家占 ${Math.ceil(hot/height)} 块。` : "跳过路由计算，仍须参加同步。"}与均匀分配相比，路由计算${diff ? (diff>0?"增加 ":"减少 ")+num(Math.abs(diff)*(a+b))+" 个簇任务" : "任务数相同"}。任务长短仍取决于有效行数。</p>
        <div class="mk-order">${[
          sharedL1 && "共享 L1", early && "共享 L2", "等路由计数",
          card.warmup && `L1 预热 ${card.warmup} 波`,
          card.blocks && (card.waves1 > card.warmup ? "L2 / L1 交错" : "路由 L2"),
          sharedL2 && !early && "共享 L2", "回写同步", "归并",
        ].filter(Boolean).map(label=>`<span>${label}</span>`).join("")}</div>
        <p>${sharedText}</p>
        ${card.warmup > card.floor ? `<p>本卡 L1 只有 ${card.waves1} 波，行块都放得进环形池。短尾修正把预热从 ${card.floor} 波调成 ${card.warmup} 波，剩 1 波可与 L2 交错。</p>` : ""}
        <p class="mk-note">上面按发放顺序排列。两层波数分别向上取整，实际执行可重叠，不能直接相加估算耗时。卡间完成时间还受通信和流水线制约。</p>`;
      $(".mk-budget").innerHTML = `
        <p>形状 H = ${state.model.hidden}，I = ${state.model.intermediate}。每个行块有 2I / 256 = ${a} 个 L1 任务、H / 256 = ${b} 个 L2 任务。每位专家的实收行数各自除以 ${height} 向上取整，再求和。</p>
        <p>首波 L2 最多跨 ⌈${capacity} / ${b}⌉ = ${Math.ceil(capacity/b)} 个行块。预热还要覆盖交错发放期间的 L1 积压。${card.blocks ? `两项取大得到 ${card.floor} 波，按实际 L1 波数截断并调整短尾后发 ${card.warmup} 波。` : "此卡没有路由行块，跳过预热。"}申请每卡 8192 行，按 1920 对齐至 9600。当前环形池共 ${num(ring)} 个物理块。</p>
        <p>每 CTA 512 线程，按 128 × 48 + 128 × 40 + 256 × 208 分配 64512 个寄存器。共享内存扣除固定区 ${num(fixed)} B，每级 ${num(stage)} B，可放 ⌊(232448 − ${fixed}) / ${stage}⌋ = <b>${stages} 级</b>。</p>
        <p>${link(scheduler, "20-87", "预热与环容量")}　${link(scheduler, "325-333", "短尾修正")}　${link("csrc/jit_kernels/heuristics/mega_moe_inference.hpp", "130-195", "共享内存")}</p>`;
    }

    function preset(key) {
      model.value = "pro";
      tokens.value = key === "short" ? "2" : key === "early" ? "16" : "512";
      mode.value = ["rank","expert"].includes(key) ? key : "even";
      skew.value = "50";
      shared.checked = true;
      rank = 0;
      draw();
    }
    host.querySelectorAll("[data-example]").forEach(b=>b.addEventListener("click",()=>preset(b.dataset.example)));
    rankButtons.forEach((button,i)=>button.addEventListener("click",()=>{rank=i;draw();}));
    host.querySelectorAll("input,select").forEach(el=>el.addEventListener("input", draw));
    preset("even");
  }

  return { timeline, overlap, performance, lab };
})();
