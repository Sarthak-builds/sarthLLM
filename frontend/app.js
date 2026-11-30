/* SarthLLM dashboard: renders the run artifacts, charts, and the optional playground. */
(() => {
  "use strict";

  const DATA = window.PROJECT_DATA || {};
  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

  const fmtInt = (value) => value == null ? "—" : Math.round(value).toLocaleString("en-US");
  const fmtNum = (value, digits = 2) => value == null ? "—" : Number(value).toFixed(digits);
  const fmtPct = (value, digits = 1) => value == null ? "—" : `${(Number(value) * 100).toFixed(digits)}%`;
  const shortNum = (value) => {
    if (value == null) return "—";
    const n = Number(value);
    if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
    if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
    if (n >= 1e3) return `${(n / 1e3).toFixed(1)}k`;
    return n.toLocaleString("en-US");
  };

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  }

  function renderStatus() {
    const grid = $("#status-grid");
    if (!grid) return;
    grid.innerHTML = "";
    (DATA.project?.status || []).forEach((item) => {
      const card = el("div", `status-card ${item.state === "next" ? "next" : ""}`);
      const top = el("div", "status-top");
      top.append(el("strong", null, item.stage), el("span", "status-pill", item.state === "next" ? "next" : "done"));
      card.append(top, el("p", null, item.detail));
      grid.append(card);
    });
  }

  function renderArchitecture() {
    const model = DATA.model || {};
    const tokenRow = $("#token-row");
    if (tokenRow) {
      ["The", "cat", "sat", "on", "the", "mat"].forEach((word, index) => {
        tokenRow.append(el("span", null, `t${index}`));
      });
      tokenRow.title = "Token ids → embeddings";
    }
    const table = $("#param-table");
    if (table) {
      table.innerHTML = `<thead><tr><th>Part</th><th>Parameters</th></tr></thead>`;
      const body = el("tbody");
      (model.parameter_table || []).forEach((row) => {
        const tr = el("tr");
        tr.append(el("td", null, row.part), el("td", null, fmtInt(row.value)));
        body.append(tr);
      });
      const total = el("tr");
      total.innerHTML = `<td><strong>Total (tied)</strong></td><td><strong>${fmtInt(model.parameter_total)}</strong></td>`;
      body.append(total);
      table.append(body);
    }

    const donut = $("#param-donut");
    const legend = $("#param-legend");
    if (donut && model.parameters) {
      const p = model.parameters;
      const parts = [
        { label: "Transformer blocks", value: p.all_blocks, color: "#818cf8" },
        { label: "Token embedding", value: p.token_embedding, color: "#5eead4" },
        { label: "Position + norms", value: p.position_embedding + p.final_norm, color: "#f0abfc" },
      ];
      const total = parts.reduce((sum, part) => sum + part.value, 0);
      let cursor = 0;
      const stops = parts.map((part) => {
        const start = cursor;
        cursor += (part.value / total) * 100;
        return `${part.color} ${start.toFixed(2)}% ${cursor.toFixed(2)}%`;
      });
      donut.style.background = `conic-gradient(${stops.join(",")})`;
      donut.innerHTML = `<div class="donut-center"><div><strong>${shortNum(total)}</strong><span>params</span></div></div>`;
      if (legend) {
        legend.innerHTML = "";
        parts.forEach((part) => {
          const row = el("span");
          const dot = el("i", "dot");
          dot.style.background = part.color;
          row.append(dot, el("span", null, `${part.label} · ${(part.value / total * 100).toFixed(1)}%`));
          legend.append(row);
        });
      }
    }
  }

  function renderData() {
    const data = DATA.data || {};
    const stats = $("#data-stats");
    if (stats) {
      const values = [
        { num: "4.01 GB", lbl: "raw parquet downloaded" },
        { num: shortNum(data.total_tokens_built), lbl: "tokens built" },
        { num: shortNum(data.tokens_used), lbl: "tokens used for training" },
        { num: fmtInt(data.windows), lbl: "non-overlapping windows" },
        { num: fmtInt(data.docs_consumed), lbl: "documents consumed" },
        { num: `${data.shards?.length || 10} × 100M`, lbl: "uint16 shards" },
      ];
      stats.innerHTML = "";
      values.forEach((item) => {
        const card = el("div", "stat-card");
        card.append(el("span", "num", item.num), el("span", "lbl", item.lbl));
        stats.append(card);
      });
    }

    const pipeline = $("#data-pipeline");
    if (pipeline) {
      pipeline.innerHTML = "";
      (data.flow || []).forEach((step, index) => {
        const wrap = el("div", "pipe-step");
        wrap.append(el("span", "pipe-num", String(index + 1).padStart(2, "0")), el("p", null, step));
        pipeline.append(wrap);
      });
    }

    const totalWindows = data.windows || 1;
    const trainRatio = ((data.train_windows || 0) / totalWindows) * 100;
    const trainBar = $("#split-train");
    const testBar = $("#split-test");
    if (trainBar) trainBar.style.width = `${trainRatio}%`;
    if (testBar) testBar.style.width = `${Math.max(100 - trainRatio, 0.8)}%`;
    const trainLabel = $("#split-train-label");
    const testLabel = $("#split-test-label");
    if (trainLabel) trainLabel.textContent = `train · ${fmtInt(data.train_windows)} windows (${trainRatio.toFixed(1)}%)`;
    if (testLabel) testLabel.textContent = `test · ${fmtInt(data.test_windows)} windows (${(100 - trainRatio).toFixed(1)}%)`;

    const strip = $("#shard-strip");
    if (strip) {
      strip.innerHTML = "";
      const shards = data.shards || [];
      const used = Math.ceil((data.tokens_used || 0) / (data.config?.shard_tokens || 1e8));
      shards.forEach((shard, index) => {
        const chip = el("div", `shard ${index < used ? "used" : ""}`);
        chip.append(el("div", null, shard.file?.replace(".bin", "")), el("div", null, shortNum(shard.tokens)));
        strip.append(chip);
      });
    }
  }

  function renderTraining() {
    const training = DATA.training || {};
    const summary = training.summary || {};
    const table = $("#train-table");
    if (table) {
      const rows = [
        ["Optimizer", "AdamW · β (0.9, 0.95)"],
        ["Peak LR / floor", `${summary.schedule?.includes("cosine") ? "6.0e-4 → 6.0e-5" : "6.0e-4"}`],
        ["Weight decay", "0.1 · matrices only"],
        ["Micro-batch", `${training.config?.micro_batch_size} sequences`],
        ["Tokens / step", fmtInt(summary.tokens_per_step)],
        ["Gradient accumulation", `${summary.grad_accumulation} micro-batches`],
        ["Precision", "fp16 autocast + GradScaler"],
        ["Gradient clip", "1.0"],
        ["Evaluation", "every 250 steps · 20 batches"],
        ["Checkpointing", "newest two · atomic · Hub sync"],
        ["Seed", String(training.config?.seed ?? "—")],
      ];
      table.innerHTML = `<thead><tr><th>Setting</th><th>Value</th></tr></thead>`;
      const body = el("tbody");
      rows.forEach(([key, value]) => {
        const tr = el("tr");
        tr.append(el("td", null, key), el("td", null, value));
        body.append(tr);
      });
      table.append(body);
    }

    const trainPoints = (training.metrics || []).map((r) => ({ x: r.step, y: r.train_loss }));
    const evalPoints = (training.eval_points || []).map((r) => ({ x: r.step, y: r.test_loss }));
    if (trainPoints.length) {
      lineChart($("#loss-chart"), [
        { name: "train", color: "#5eead4", points: trainPoints, area: true },
        { name: "test", color: "#f0abfc", points: evalPoints, dots: true },
      ], { yLabel: "cross-entropy", minY: 3.5, maxY: 10.5 });
    }
    const lrPoints = (training.metrics || []).filter((_, i) => i % 2 === 0)
      .map((r) => ({ x: r.step, y: r.lr * 1e4 }));
    if (lrPoints.length) {
      lineChart($("#lr-chart"), [{ name: "lr", color: "#818cf8", points: lrPoints, area: true }],
        { yLabel: "LR × 1e-4", small: true });
    }
    const speedPoints = (training.metrics || []).map((r) => ({ x: r.step, y: r.tokens_per_sec }));
    if (speedPoints.length) {
      lineChart($("#speed-chart"), [{ name: "speed", color: "#5eead4", points: speedPoints, area: true }],
        { yLabel: "tokens/s", small: true });
    }
  }

  function renderResults() {
    const base = DATA.evaluation?.base || {};
    const summary = DATA.training?.summary || {};
    const cards = $("#result-cards");
    if (cards) {
      const items = [
        { value: fmtNum(summary.train_loss, 3), label: "final train loss", sub: "last logged step", highlight: false },
        { value: fmtNum(summary.test_loss, 3), label: "final test loss", sub: "in-run eval · 20 batches", highlight: true },
        { value: fmtNum(summary.perplexity, 1), label: "perplexity", sub: "exp(test loss)", highlight: false },
        { value: fmtNum(base.test_loss, 3), label: "held-out loss", sub: `${fmtInt(base.test_windows)} windows · full split definitions`, highlight: true },
        { value: fmtPct(base.hellaswag_acc_norm, 1), label: "HellaSwag acc_norm", sub: `${fmtInt(base.hellaswag_examples)} examples · ±${fmtNum(base.hellaswag_stderr * 100, 1)} pt`, highlight: false },
        { value: `${fmtInt(summary.tokens_seen)}`, label: "tokens seen", sub: `${summary.steps} optimizer steps`, highlight: false },
      ];
      cards.innerHTML = "";
      items.forEach((item) => {
        const card = el("div", `result-card ${item.highlight ? "highlight" : ""}`);
        card.append(el("span", "v", item.value), el("span", "l", item.label), el("span", "sub", item.sub));
        cards.append(card);
      });
    }

    const table = $("#eval-table");
    if (table) {
      const rows = [
        ["Held-out test loss", fmtNum(base.test_loss, 3), "next-token cross-entropy"],
        ["Perplexity", fmtNum(base.perplexity, 1), "exp(loss)"],
        ["HellaSwag acc", fmtPct(base.hellaswag_acc, 1), "raw sum of log-probs"],
        ["HellaSwag acc_norm", `${fmtPct(base.hellaswag_acc_norm, 1)} ± ${fmtNum(base.hellaswag_stderr * 100, 1)}`, "length-normalised"],
        ["Random baseline", "25.0%", "four-way choice"],
        ["Test windows", fmtInt(base.test_windows), "of 4,882 held-out windows"],
      ];
      table.innerHTML = `<thead><tr><th>Metric</th><th>Value</th><th>Definition</th></tr></thead>`;
      const body = el("tbody");
      rows.forEach(([metric, value, def]) => {
        const tr = el("tr");
        tr.append(el("td", null, metric), el("td", null, value), el("td", null, def));
        body.append(tr);
      });
      table.append(body);
    }
    const caveat = $("#eval-caveat");
    if (caveat) caveat.textContent = DATA.evaluation?.caveat || "";

    const samples = $("#samples");
    if (samples) {
      samples.innerHTML = "";
      (DATA.samples?.samples || []).forEach((sample) => {
        const card = el("article", "sample");
        const head = el("h4", null, sample.prompt);
        const greedy = el("div");
        greedy.append(el("span", "lbl", "greedy"));
        const greedyOut = el("p", "out", sample.greedy);
        const sampled = el("div");
        sampled.append(el("span", "lbl", "sampled · T 0.8 · top-k 50"));
        const sampledOut = el("p", "out", sample.sampled);
        card.append(head, greedy, greedyOut, sampled, sampledOut);
        card.addEventListener("click", () => card.classList.toggle("open"));
        samples.append(card);
      });
    }
    if (!DATA.samples?.samples?.length) {
      samples.innerHTML = `<p class="muted">Run <code>scripts/sample.py --output artifacts/eval/samples.json</code> to fill this section.</p>`;
    }
  }

  function renderSft() {
    const sft = DATA.sft || {};
    const table = $("#sft-table");
    if (table) {
      table.innerHTML = `<thead><tr><th>Task</th><th>Input noise</th><th>Target</th></tr></thead>`;
      const body = el("tbody");
      (sft.tasks || []).forEach((row) => {
        const tr = el("tr");
        tr.append(el("td", null, row.task), el("td", null, row.input), el("td", null, row.target));
        body.append(tr);
      });
      table.append(body);
    }
    const status = $("#sft-status");
    if (status) status.textContent = sft.status || "";
    const chips = $("#sft-metrics");
    if (chips) {
      const meta = sft.meta || {};
      const smoke = sft.smoke || {};
      const runs = sft.runs || [];
      const last = runs.at(-1) || {};
      const values = [
        ["train examples", fmtInt(meta.counts?.train)],
        ["val examples", fmtInt(meta.counts?.val)],
        ["test examples", fmtInt(meta.counts?.test)],
        ["smoke steps", fmtInt(last.step)],
        ["smoke val loss", fmtNum(last.val_loss, 4)],
        ["full SFT run", "GPU needed"],
      ];
      chips.innerHTML = "";
      values.forEach(([label, value]) => {
        const chip = el("span", "chip");
        chip.innerHTML = `${label} <strong>${value}</strong>`;
        chips.append(chip);
      });
      if (smoke.n) {
        const note = el("span", "chip", "smoke metrics intentionally not used as results");
        chips.append(note);
      }
    }
  }

  function renderPlaygroundChips() {
    const chips = $("#prompt-chips");
    if (!chips) return;
    const prompts = (DATA.samples?.samples || []).map((s) => s.prompt).slice(0, 5);
    const fallback = ["The capital of France is", "Photosynthesis is the process by which", "In 1969, the first humans"];
    (prompts.length ? prompts : fallback).forEach((prompt) => {
      const button = el("button", null, prompt);
      button.type = "button";
      button.addEventListener("click", () => {
        $("#play-prompt").value = prompt;
      });
      chips.append(button);
    });
  }

  function renderLinks() {
    const links = DATA.project?.links || {};
    const github = $("#footer-github");
    const hf = $("#footer-hf");
    if (github && links.github) github.href = links.github;
    if (hf && links.hf_runs) hf.href = links.hf_runs;
    const summary = $("#hero-summary");
    if (summary && DATA.project?.summary) summary.textContent = DATA.project.summary;
    const navStatus = $("#nav-status");
    if (navStatus) navStatus.textContent = "run-001 · " + (DATA.training?.summary?.steps || "—") + " steps";
  }

  /* Minimal dependency-free line chart with hover. */
  function lineChart(container, series, options = {}) {
    if (!container) return;
    const draw = () => {
      const width = Math.max(container.clientWidth, 260);
      const height = Math.max(container.clientHeight, options.small ? 120 : 220);
      const pad = { top: 14, right: 14, bottom: 24, left: 38 };
      const innerW = width - pad.left - pad.right;
      const innerH = height - pad.top - pad.bottom;
      const all = series.flatMap((s) => s.points);
      if (!all.length) return;
      const xs = all.map((p) => p.x);
      const ys = all.map((p) => p.y);
      let minX = Math.min(...xs);
      let maxX = Math.max(...xs);
      let minY = options.minY ?? Math.min(...ys);
      let maxY = options.maxY ?? Math.max(...ys);
      if (minY === maxY) { minY -= 1; maxY += 1; }
      const padY = (maxY - minY) * 0.06;
      minY -= padY; maxY += padY;
      const sx = (x) => pad.left + ((x - minX) / (maxX - minX || 1)) * innerW;
      const sy = (y) => pad.top + innerH - ((y - minY) / (maxY - minY || 1)) * innerH;

      const svgNS = "http://www.w3.org/2000/svg";
      const svg = document.createElementNS(svgNS, "svg");
      svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
      svg.setAttribute("preserveAspectRatio", "none");

      for (let i = 0; i <= 4; i++) {
        const y = pad.top + (innerH / 4) * i;
        const line = document.createElementNS(svgNS, "line");
        line.setAttribute("x1", pad.left); line.setAttribute("x2", width - pad.right);
        line.setAttribute("y1", y); line.setAttribute("y2", y);
        line.setAttribute("class", "grid-line");
        svg.append(line);
        const label = document.createElementNS(svgNS, "text");
        label.setAttribute("x", pad.left - 6); label.setAttribute("y", y + 3);
        label.setAttribute("text-anchor", "end"); label.setAttribute("class", "axis-label");
        label.textContent = (maxY - (i / 4) * (maxY - minY)).toFixed(options.small ? 1 : 1);
        svg.append(label);
      }
      const xTicks = 5;
      for (let i = 0; i < xTicks; i++) {
        const value = minX + ((maxX - minX) / (xTicks - 1)) * i;
        const label = document.createElementNS(svgNS, "text");
        label.setAttribute("x", sx(value)); label.setAttribute("y", height - 6);
        label.setAttribute("text-anchor", "middle"); label.setAttribute("class", "axis-label");
        label.textContent = Math.round(value).toLocaleString("en-US");
        svg.append(label);
      }

      series.forEach((s) => {
        if (!s.points.length) return;
        if (s.area) {
          const area = document.createElementNS(svgNS, "path");
          const d = s.points.map((p, i) => `${i ? "L" : "M"}${sx(p.x)},${sy(p.y)}`).join(" ");
          area.setAttribute("d", `${d} L${sx(s.points.at(-1).x)},${sy(minY)} L${sx(s.points[0].x)},${sy(minY)} Z`);
          area.setAttribute("fill", s.color);
          area.setAttribute("class", "area");
          svg.append(area);
        }
        const path = document.createElementNS(svgNS, "path");
        path.setAttribute("d", s.points.map((p, i) => `${i ? "L" : "M"}${sx(p.x)},${sy(p.y)}`).join(" "));
        path.setAttribute("stroke", s.color);
        path.setAttribute("class", "series");
        svg.append(path);
        if (s.dots) {
          s.points.forEach((p) => {
            const dot = document.createElementNS(svgNS, "circle");
            dot.setAttribute("cx", sx(p.x)); dot.setAttribute("cy", sy(p.y)); dot.setAttribute("r", 3.2);
            dot.setAttribute("fill", s.color); dot.setAttribute("class", "dot");
            svg.append(dot);
          });
        }
      });

      const hoverLine = document.createElementNS(svgNS, "line");
      hoverLine.setAttribute("class", "grid-line");
      hoverLine.setAttribute("stroke", "rgba(94,234,212,.5)");
      hoverLine.setAttribute("y1", pad.top); hoverLine.setAttribute("y2", pad.top + innerH);
      hoverLine.style.opacity = "0";
      svg.append(hoverLine);
      const overlay = document.createElementNS(svgNS, "rect");
      overlay.setAttribute("x", pad.left); overlay.setAttribute("y", pad.top);
      overlay.setAttribute("width", innerW); overlay.setAttribute("height", innerH);
      overlay.setAttribute("fill", "transparent");
      svg.append(overlay);

      const tip = el("div", "chart-tip");
      container.innerHTML = "";
      container.append(svg, tip);
      overlay.addEventListener("mousemove", (event) => {
        const rect = svg.getBoundingClientRect();
        const x = ((event.clientX - rect.left) / rect.width) * width;
        const relative = Math.max(0, Math.min(1, (x - pad.left) / innerW));
        const targetX = minX + relative * (maxX - minX);
        let nearest = null;
        series.forEach((s) => {
          if (!s.points.length) return;
          const point = s.points.reduce((best, p) =>
            Math.abs(p.x - targetX) < Math.abs(best.x - targetX) ? p : best, s.points[0]);
          if (!nearest || Math.abs(point.x - targetX) < Math.abs(nearest.point.x - targetX)) {
            nearest = { point, series: s };
          }
        });
        if (!nearest) return;
        hoverLine.style.opacity = "1";
        hoverLine.setAttribute("x1", sx(nearest.point.x));
        hoverLine.setAttribute("x2", sx(nearest.point.x));
        tip.style.opacity = "1";
        tip.style.left = `${(sx(nearest.point.x) / width) * rect.width}px`;
        tip.style.top = `${(sy(nearest.point.y) / height) * rect.height + 8}px`;
        tip.textContent = `step ${fmtInt(nearest.point.x)} · ${nearest.series.name} ${fmtNum(nearest.point.y, 3)}`;
      });
      overlay.addEventListener("mouseleave", () => {
        hoverLine.style.opacity = "0";
        tip.style.opacity = "0";
      });
    };
    draw();
    if ("ResizeObserver" in window) {
      let timer;
      const observer = new ResizeObserver(() => {
        clearTimeout(timer);
        timer = setTimeout(draw, 120);
      });
      observer.observe(container);
    }
  }

  function setupCopyButtons() {
    $$(".copy").forEach((button) => {
      button.addEventListener("click", async () => {
        const text = button.dataset.copy || "";
        try {
          await navigator.clipboard.writeText(text);
          button.textContent = "copied";
          setTimeout(() => { button.textContent = "copy"; }, 1400);
        } catch {
          button.textContent = "select";
        }
      });
    });
  }

  function setupNav() {
    const links = $$(".nav-links a");
    const sections = links.map((link) => document.getElementById(link.getAttribute("href").slice(1))).filter(Boolean);
    if (!sections.length || !("IntersectionObserver" in window)) return;
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        links.forEach((link) => link.classList.toggle("active", link.getAttribute("href") === `#${entry.target.id}`));
      });
    }, { rootMargin: "-30% 0px -60% 0px" });
    sections.forEach((section) => observer.observe(section));
  }

  function syncHero() {
    const summary = DATA.training?.summary || {};
    const base = DATA.evaluation?.base || {};
    const values = [
      { value: base.test_loss ?? summary.test_loss, decimals: 3, suffix: "" },
      { value: base.perplexity ?? summary.perplexity, decimals: 1, suffix: "" },
      { value: (base.hellaswag_acc_norm ?? 0.312) * 100, decimals: 1, suffix: "%" },
      { value: summary.steps, decimals: 0, suffix: "" },
    ];
    $$(".hero-metric .metric-value").forEach((node, index) => {
      const item = values[index];
      if (!item || item.value == null) return;
      node.dataset.count = String(item.value);
      node.dataset.decimals = String(item.decimals);
      node.dataset.suffix = item.suffix;
    });
  }

  function animateCounters() {
    const nodes = $$("[data-count]");
    nodes.forEach((node) => {
      const target = Number(node.dataset.count);
      const decimals = Number(node.dataset.decimals || 0);
      const suffix = node.dataset.suffix || "";
      const start = performance.now();
      const duration = 900;
      const step = (now) => {
        const progress = Math.min(1, (now - start) / duration);
        const eased = 1 - Math.pow(1 - progress, 3);
        node.textContent = (target * eased).toFixed(decimals) + suffix;
        if (progress < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    });
  }

  function setupPlayground() {
    const form = $("#play-form");
    if (!form) return;
    const status = $("#play-status");
    const output = $("#play-output");
    const submit = $("#play-submit");
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const prompt = $("#play-prompt").value.trim();
      if (!prompt) return;
      const body = {
        prompt,
        max_new_tokens: Math.max(1, Math.min(64, Number($("#play-tokens").value) || 20)),
        temperature: Math.max(0, Math.min(1.5, Number($("#play-temp").value) || 0)),
        top_k: Math.max(1, Math.min(200, Number($("#play-topk").value) || 50)),
      };
      submit.disabled = true;
      status.className = "play-status";
      status.textContent = "loading checkpoint…";
      output.innerHTML = `<span class="muted">Running the 124M model on CPU. This can take a few seconds per token.</span>`;
      const started = performance.now();
      try {
        const response = await fetch("/api/generate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        if (!response.ok) throw new Error((await response.text()) || `HTTP ${response.status}`);
        const result = await response.json();
        const prefix = el("span", "prompt", result.prompt || prompt);
        const completion = el("span", "completion", result.completion || result.text || "");
        output.replaceChildren(prefix, completion);
        const elapsed = ((performance.now() - started) / 1000).toFixed(1);
        status.className = "play-status ok";
        status.textContent = `done · ${elapsed}s · ${result.device || "cpu"}`;
        $("#play-foot").textContent = `checkpoint · step ${result.step || "—"} · ${result.device || "cpu"} · ${result.tokens_per_sec ? Math.round(result.tokens_per_sec) + " tok/s" : ""}`;
      } catch (error) {
        status.className = "play-status error";
        status.textContent = "server not reachable";
        output.innerHTML = `<span class="muted">Start the local server with <code>uv run python scripts/serve_frontend.py</code>, then reload. The saved samples in the Results section still work without it.</span>`;
        console.warn("playground:", error);
      } finally {
        submit.disabled = false;
      }
    });
  }

  function init() {
    if (!DATA || !DATA.project) {
      console.warn("No project data: run scripts/build_site_data.py");
      return;
    }
    renderStatus();
    renderArchitecture();
    renderData();
    renderTraining();
    renderResults();
    renderSft();
    renderPlaygroundChips();
    renderLinks();
    setupCopyButtons();
    setupNav();
    setupPlayground();
    syncHero();
    animateCounters();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
