(() => {
  "use strict";

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const finePointer = matchMedia("(hover: hover) and (pointer: fine)").matches;
  const money = (value) => `₹${Math.round(value).toLocaleString("en-US")}`;

  // Real refraction (SVG displacement in backdrop-filter) is Chromium-only.
  const isChromium = navigator.userAgentData?.brands?.some((b) => /Chromium/i.test(b.brand));
  if (isChromium && !reduceMotion) document.documentElement.classList.add("refract");

  /* =======================================================================
     Scroll-driven effects (single rAF loop)
     ======================================================================= */
  const capsule = $(".capsule");
  const progress = $(".scroll-progress");
  const hero = $("[data-hero]");
  const heroCopy = $(".hero-copy-col");
  const featuresBg = $(".features-bg");
  const footer = $(".footer");
  const footerMark = $(".footer-mark");
  let lastY = scrollY;
  let ticking = false;
  let revealInView = () => {};

  function onScroll() {
    const y = scrollY;
    const vh = innerHeight;
    const max = document.documentElement.scrollHeight - vh;
    progress?.style.setProperty("--progress", max > 0 ? (y / max).toFixed(4) : 0);

    if (capsule) {
      capsule.classList.toggle("is-scrolled", y > 60);
      if (y > lastY + 6 && y > 500) capsule.classList.add("is-hidden");
      else if (y < lastY - 6 || y < 500) capsule.classList.remove("is-hidden");
    }

    if (!reduceMotion) {
      if (hero && heroCopy && y < hero.offsetHeight) {
        heroCopy.style.translate = `0 ${(y * 0.12).toFixed(1)}px`;
        heroCopy.style.opacity = clamp(1 - (y / hero.offsetHeight) * 1.4, 0, 1).toFixed(3);
      }
      if (featuresBg) {
        const rect = featuresBg.parentElement.getBoundingClientRect();
        if (rect.bottom > 0 && rect.top < vh) {
          featuresBg.style.translate = `0 ${((rect.top + rect.height / 2 - vh / 2) * -0.12).toFixed(1)}px`;
        }
      }
    }

    if (footer && footerMark) {
      const rect = footer.getBoundingClientRect();
      footerMark.style.setProperty("--fill", `${(clamp((vh - rect.top) / rect.height, 0, 1) * 100).toFixed(1)}%`);
    }

    revealInView();
    lastY = y;
    ticking = false;
  }

  addEventListener("scroll", () => {
    if (!ticking) {
      ticking = true;
      requestAnimationFrame(onScroll);
    }
  }, { passive: true });
  addEventListener("resize", () => requestAnimationFrame(onScroll));

  $$('a[href^="#"]').forEach((link) => link.addEventListener("click", () => {
    setTimeout(() => capsule?.classList.remove("is-hidden"), 900);
  }));

  // Active nav item
  const navLinks = $$(".capsule-nav a");
  if ("IntersectionObserver" in window) {
    const navObserver = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          navLinks.forEach((a) => a.classList.toggle("is-active", a.hash === `#${entry.target.id}`));
        }
      });
    }, { rootMargin: "-45% 0px -50% 0px" });
    navLinks.forEach((a) => {
      const target = document.getElementById(a.hash.slice(1));
      if (target) navObserver.observe(target);
    });
  }

  /* =======================================================================
     Pointer effects: glass highlight, tilt, magnetic buttons, aurora
     ======================================================================= */
  if (finePointer) {
    let lastEvent = null;
    let queued = false;
    document.addEventListener("pointermove", (event) => {
      lastEvent = event;
      if (queued) return;
      queued = true;
      requestAnimationFrame(() => {
        queued = false;
        const e = lastEvent;
        const glass = e.target.closest?.(".glass");
        if (glass) {
          const r = glass.getBoundingClientRect();
          glass.style.setProperty("--mx", `${(((e.clientX - r.left) / r.width) * 100).toFixed(1)}%`);
          glass.style.setProperty("--my", `${(((e.clientY - r.top) / r.height) * 100).toFixed(1)}%`);
        }
      });
    }, { passive: true });
  }

  if (finePointer && !reduceMotion) {
    $$("[data-tilt]").forEach((el) => {
      const max = parseFloat(el.dataset.tiltMax || "9");
      const glare = el.querySelector(".passport-glare") || el;
      el.addEventListener("pointermove", (e) => {
        const r = el.getBoundingClientRect();
        const px = (e.clientX - r.left) / r.width;
        const py = (e.clientY - r.top) / r.height;
        el.style.transition = "transform .15s ease-out";
        el.style.transform = `perspective(1000px) rotateX(${((0.5 - py) * max).toFixed(2)}deg) rotateY(${((px - 0.5) * max).toFixed(2)}deg)`;
        glare.style.setProperty("--gx", `${(px * 100).toFixed(1)}%`);
        glare.style.setProperty("--gy", `${(py * 100).toFixed(1)}%`);
      });
      el.addEventListener("pointerleave", () => {
        el.style.transition = "transform .9s cubic-bezier(.22,1,.36,1)";
        el.style.transform = "";
      });
    });

    $$("[data-magnetic]").forEach((el) => {
      el.addEventListener("pointermove", (e) => {
        const r = el.getBoundingClientRect();
        el.style.translate = `${((e.clientX - (r.left + r.width / 2)) * 0.22).toFixed(1)}px ${((e.clientY - (r.top + r.height / 2)) * 0.3).toFixed(1)}px`;
      });
      el.addEventListener("pointerleave", () => { el.style.translate = ""; });
    });

    // Aurora blobs drift toward the pointer.
    [[$(".hero"), $$(".hero-aurora i")], [$(".atelier"), $$(".aurora i")]].forEach(([area, blobs]) => {
      area?.addEventListener("pointermove", (e) => {
        const r = area.getBoundingClientRect();
        const px = (e.clientX - r.left) / r.width - 0.5;
        const py = (e.clientY - r.top) / r.height - 0.5;
        blobs.forEach((b, i) => {
          b.style.setProperty("--ax", `${(px * (i + 1) * 30).toFixed(1)}px`);
          b.style.setProperty("--ay", `${(py * (i + 1) * 30).toFixed(1)}px`);
        });
      });
    });

    const empty = $(".stage-empty");
    const orbit = $("[data-orbit]");
    if (empty && orbit) {
      empty.addEventListener("pointermove", (e) => {
        const r = empty.getBoundingClientRect();
        const px = (e.clientX - r.left) / r.width - 0.5;
        const py = (e.clientY - r.top) / r.height - 0.5;
        orbit.style.transform = `perspective(600px) rotateX(${(-py * 30).toFixed(1)}deg) rotateY(${(px * 30).toFixed(1)}deg)`;
      });
      empty.addEventListener("pointerleave", () => { orbit.style.transform = ""; });
    }
  }

  /* =======================================================================
     Scroll reveals
     ======================================================================= */
  const revealGroups = [
    ".how .section-head > *", ".step", ".standard-head", ".grade-card",
    ".atelier .section-head > *", ".notice", ".upload-panel, .stage",
    ".inventory .section-head > *", ".kpi", ".filters", ".piece:not(.is-new)", ".collection-empty",
    ".features .section-head > *", ".feature",
    ".faq .section-head > *", ".faq-item", ".cta-card",
  ];
  const pending = new Set();
  let revealObserver;

  function reveal(el) {
    if (!pending.delete(el)) return;
    revealObserver?.unobserve(el);
    el.classList.add("is-visible");
    const delay = parseFloat(getComputedStyle(el).transitionDelay) || 0;
    setTimeout(() => {
      el.removeAttribute("data-reveal");
      el.style.removeProperty("--reveal-i");
    }, 1700 + delay * 1000);
  }

  if (!reduceMotion && "IntersectionObserver" in window) {
    revealInView = () => {
      const limit = innerHeight * 0.92;
      pending.forEach((el) => {
        const r = el.getBoundingClientRect();
        if (r.top < limit && r.bottom > 0) reveal(el);
      });
    };
    revealObserver = new IntersectionObserver((entries) => {
      entries.forEach((entry) => { if (entry.isIntersecting) reveal(entry.target); });
    }, { rootMargin: "0px 0px -8% 0px", threshold: 0.06 });

    revealGroups.forEach((selector) => {
      const counters = new Map();
      $$(selector).forEach((el) => {
        if (el.dataset.reveal) return;
        const i = counters.get(el.parentElement) ?? 0;
        counters.set(el.parentElement, i + 1);
        el.dataset.reveal = "up";
        el.style.setProperty("--reveal-i", Math.min(i, 6));
        pending.add(el);
        revealObserver.observe(el);
      });
    });
    addEventListener("load", revealInView);
    addEventListener("hashchange", () => requestAnimationFrame(revealInView));
  }
  onScroll();

  /* =======================================================================
     Hero example: the price gently re-counts so the card feels alive
     ======================================================================= */
  const demoPrice = $("[data-demo-price]");
  if (demoPrice && !reduceMotion) {
    const run = () => countTo(demoPrice, 2700, { prefix: "₹", duration: 1800 });
    setTimeout(run, 1900);
    setInterval(run, 9000);
  }

  /* =======================================================================
     Pricing inputs: brand switch + live price range before inspection
     ======================================================================= */
  const pricing = window.REWEAR_PRICING || null;
  const tierSwitch = $(".tier-switch");
  const priceInput = $("#base-price");
  const estimate = $("[data-estimate]");
  const estimateRange = $("[data-estimate-range]");
  const tierHint = $("[data-tier-hint]");

  function selectedTier() {
    return $$("input", tierSwitch).find((r) => r.checked)?.value || "mid-range";
  }

  function updateEstimate() {
    if (!pricing || !estimate || !priceInput) return;
    const base = parseFloat(priceInput.value);
    const brand = pricing.brand_factors[selectedTier()];
    if (tierHint && brand !== undefined) tierHint.textContent = `Brand factor × ${Number(brand).toFixed(2)}`;
    if (!Number.isFinite(base) || base <= 0 || brand === undefined) {
      estimate.hidden = true;
      return;
    }
    const factors = Object.values(pricing.condition_factors).map(Number);
    const text = `${money(base * Math.min(...factors) * brand)} – ${money(base * Math.max(...factors) * brand)}`;
    if (estimateRange.textContent !== text) {
      estimateRange.textContent = text;
      estimateRange.classList.remove("tick");
      void estimateRange.offsetWidth;
      estimateRange.classList.add("tick");
    }
    estimate.hidden = false;
  }

  if (tierSwitch) {
    const radios = $$("input", tierSwitch);
    const sync = () => {
      tierSwitch.style.setProperty("--tier", Math.max(0, radios.findIndex((r) => r.checked)));
      updateEstimate();
    };
    radios.forEach((r) => r.addEventListener("change", sync));
    sync();
  }
  priceInput?.addEventListener("input", () => {
    updateEstimate();
    if (parseFloat(priceInput.value) > 0 && formError?.textContent.includes("original price")) showFormError("");
  });

  /* =======================================================================
     Uploads: preview, drag & drop and an instant photo check
     ======================================================================= */
  const ACCEPTED = ["image/jpeg", "image/png", "image/webp"];
  const UPLOAD_LIMIT = 4 * 1024 * 1024;    // the host rejects bigger requests (Vercel: 4.5 MB)
  const SHRINK_ABOVE = 1.2 * 1024 * 1024;
  const MAX_SIDE = 1600;

  // Phone photos are often 5-12 MB. Shrink them on the device before upload,
  // so the request stays under the host's limit and sends quickly on mobile data.
  function loadImage(file) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => { URL.revokeObjectURL(url); resolve(img); };
      img.onerror = () => { URL.revokeObjectURL(url); reject(new Error("unreadable")); };
      img.src = url;
    });
  }

  async function shrinkPhoto(file) {
    const needsConvert = file.type && !ACCEPTED.includes(file.type);
    if (!needsConvert && file.size <= SHRINK_ABOVE) return file;
    const img = await loadImage(file);
    const scale = Math.min(1, MAX_SIDE / Math.max(img.naturalWidth, img.naturalHeight));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(img.naturalWidth * scale);
    canvas.height = Math.round(img.naturalHeight * scale);
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    let quality = 0.86;
    let blob = await new Promise((r) => canvas.toBlob(r, "image/jpeg", quality));
    while (blob && blob.size > UPLOAD_LIMIT / 2 && quality > 0.5) {
      quality -= 0.12;
      blob = await new Promise((r) => canvas.toBlob(r, "image/jpeg", quality));
    }
    if (!blob) throw new Error("encode failed");
    const name = (file.name || "photo").replace(/\.[^.]+$/, "") + ".jpg";
    return new File([blob], name, { type: "image/jpeg", lastModified: Date.now() });
  }

  async function prepareUpload(side, input, preview) {
    const original = input.files[0];
    if (!original) return;
    let file = original;
    try {
      file = await shrinkPhoto(original);
    } catch {
      file = original;   // could not decode here; the size check decides
    }
    if (file !== original) {
      try {
        const transfer = new DataTransfer();
        transfer.items.add(file);
        input.files = transfer.files;
      } catch {
        /* very old browser: keep the original */
      }
    }
    setPreview(side, input, preview, original);
  }
  const formError = $("[data-form-error]");
  function showFormError(message) {
    if (!formError) return;
    formError.textContent = message;
    formError.hidden = !message;
  }
  const previewUrls = {};
  const readingBox = $("#photo-reading");
  const readingList = $("[data-reading-list]");

  const NAMED = [
    ["Ivory", [240, 234, 220]], ["White", [250, 250, 250]], ["Stone", [190, 182, 168]], ["Sand", [214, 192, 160]],
    ["Camel", [193, 154, 107]], ["Cognac", [154, 89, 48]], ["Chocolate", [80, 50, 35]], ["Charcoal", [55, 55, 58]],
    ["Black", [15, 15, 17]], ["Grey", [128, 128, 130]], ["Navy", [30, 42, 80]], ["Cobalt", [40, 80, 170]],
    ["Sky", [140, 180, 220]], ["Denim", [80, 110, 150]], ["Teal", [30, 120, 120]], ["Forest", [35, 70, 50]],
    ["Olive", [110, 110, 60]], ["Sage", [150, 165, 140]], ["Mustard", [210, 170, 60]], ["Rust", [175, 80, 45]],
    ["Burgundy", [110, 25, 40]], ["Red", [190, 35, 40]], ["Rose", [210, 150, 150]], ["Blush", [235, 200, 195]],
    ["Lilac", [180, 160, 200]], ["Plum", [90, 45, 85]], ["Copper", [184, 115, 70]], ["Green", [60, 140, 70]],
  ];
  const nameColour = ([r, g, b]) => NAMED.reduce((best, [name, [nr, ng, nb]]) => {
    const d = (r - nr) ** 2 + (g - ng) ** 2 + (b - nb) ** 2;
    return d < best.d ? { name, d } : best;
  }, { name: "", d: Infinity }).name;
  const toHex = (rgb) => `#${rgb.map((v) => Math.round(v).toString(16).padStart(2, "0")).join("")}`;

  async function loadBitmap(file) {
    if ("createImageBitmap" in window) {
      try { return await createImageBitmap(file); } catch { /* fall back below */ }
    }
    return new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = reject;
      image.src = URL.createObjectURL(file);
    });
  }

  async function analysePhoto(file) {
    const bitmap = await loadBitmap(file);
    const { width, height } = bitmap;
    const scale = Math.min(1, 280 / Math.max(width, height));
    const w = Math.max(1, Math.round(width * scale));
    const h = Math.max(1, Math.round(height * scale));
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(bitmap, 0, 0, w, h);
    const { data } = ctx.getImageData(0, 0, w, h);

    const lum = new Float32Array(w * h);
    const buckets = new Map();
    let sum = 0;
    for (let i = 0, p = 0; i < data.length; i += 4, p += 1) {
      const r = data[i], g = data[i + 1], b = data[i + 2];
      const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      lum[p] = l;
      sum += l;
      const key = ((r >> 4) << 8) | ((g >> 4) << 4) | (b >> 4);
      const bucket = buckets.get(key) || { n: 0, r: 0, g: 0, b: 0 };
      bucket.n += 1; bucket.r += r; bucket.g += g; bucket.b += b;
      buckets.set(key, bucket);
    }
    const mean = sum / lum.length;
    let variance = 0;
    for (let p = 0; p < lum.length; p += 1) variance += (lum[p] - mean) ** 2;
    const contrast = Math.sqrt(variance / lum.length);

    // Variance of the Laplacian: a standard, rough focus measure.
    let lapSum = 0, lapSq = 0, count = 0;
    for (let yy = 1; yy < h - 1; yy += 1) {
      for (let xx = 1; xx < w - 1; xx += 1) {
        const p = yy * w + xx;
        const v = 4 * lum[p] - lum[p - 1] - lum[p + 1] - lum[p - w] - lum[p + w];
        lapSum += v; lapSq += v * v; count += 1;
      }
    }
    const sharpness = count ? lapSq / count - (lapSum / count) ** 2 : 0;

    const palette = [];
    [...buckets.values()].sort((a, b) => b.n - a.n).some((bucket) => {
      const rgb = [bucket.r / bucket.n, bucket.g / bucket.n, bucket.b / bucket.n];
      if (palette.every((c) => Math.hypot(c.rgb[0] - rgb[0], c.rgb[1] - rgb[1], c.rgb[2] - rgb[2]) > 42)) {
        palette.push({ rgb, share: bucket.n / lum.length });
      }
      return palette.length >= 5;
    });

    bitmap.close?.();
    return { width, height, size: file.size, mean, contrast, sharpness, palette };
  }

  function metricRow(label, detail, pct, verdict, tone) {
    const row = document.createElement("div");
    row.className = `metric${tone ? ` is-${tone}` : ""}`;
    row.innerHTML = '<span></span><span class="metric-bar"><i></i></span><b></b>';
    row.children[0].textContent = label;
    row.querySelector("i").style.setProperty("--v", `${clamp(pct, 3, 100).toFixed(0)}%`);
    row.children[2].textContent = verdict;
    row.title = detail;
    return row;
  }

  async function showReading(side, file) {
    if (!readingBox || !readingList) return;
    const label = side === "front" ? "Front photo" : "Back photo";
    let card = $(`[data-reading="${side}"]`, readingList);
    if (!card) {
      card = document.createElement("article");
      card.className = "reading";
      card.dataset.reading = side;
      if (side === "front") readingList.prepend(card); else readingList.append(card);
    }
    readingBox.hidden = false;
    card.innerHTML = '<span class="reading-thumb"></span><div><p class="reading-title"><span></span><span></span></p><p class="calm">Checking the photo…</p></div>';
    card.querySelector(".reading-thumb").style.backgroundImage = `url("${previewUrls[side]}")`;
    card.querySelector(".reading-title span").textContent = label;

    let r;
    try { r = await analysePhoto(file); } catch {
      card.querySelector(".calm").textContent = "This photo could not be checked in the browser, but it can still be assessed.";
      return;
    }
    const mp = (r.width * r.height) / 1e6;
    const body = card.children[1];
    body.innerHTML = "";

    const title = document.createElement("p");
    title.className = "reading-title";
    title.innerHTML = "<span></span><span></span>";
    title.children[0].textContent = label;
    title.children[1].textContent = `${r.width}×${r.height} · ${(r.size / 1048576).toFixed(1)} MB`;

    const palette = document.createElement("div");
    palette.className = "palette";
    const paletteLabel = document.createElement("p");
    paletteLabel.className = "palette-label";
    const describe = (c) => `${nameColour(c.rgb)} · ${toHex(c.rgb)} · ${Math.round(c.share * 100)}% of frame`;
    r.palette.forEach((c, i) => {
      const sw = document.createElement("button");
      sw.type = "button";
      sw.style.setProperty("--c", toHex(c.rgb));
      sw.style.animationDelay = `${0.1 + i * 0.07}s`;
      sw.setAttribute("aria-label", describe(c));
      const show = () => { paletteLabel.textContent = describe(c); };
      sw.addEventListener("pointerenter", show);
      sw.addEventListener("focus", show);
      sw.addEventListener("click", show);
      palette.append(sw);
    });
    paletteLabel.textContent = r.palette[0] ? `Main tone: ${describe(r.palette[0])}` : "";

    const sharp = r.sharpness > 260 ? ["Crisp", ""] : r.sharpness > 90 ? ["Good", ""] : ["Soft", "warn"];
    const light = r.mean < 60 ? ["Dim", "warn"] : r.mean > 215 ? ["Very bright", "warn"] : ["Balanced", ""];
    const res = mp >= 2 ? ["High", ""] : mp >= 0.6 ? ["Fair", "warn"] : ["Low", "bad"];
    const contrast = r.contrast < 28 ? ["Flat", "warn"] : ["Clear", ""];
    const metrics = document.createElement("div");
    metrics.className = "metrics";
    metrics.append(
      metricRow("Detail", `Focus measure ${r.sharpness.toFixed(0)}`, (r.sharpness / 400) * 100, ...sharp),
      metricRow("Light", `Mean brightness ${r.mean.toFixed(0)}/255`, (r.mean / 255) * 100, ...light),
      metricRow("Contrast", `Contrast ${r.contrast.toFixed(0)}`, (r.contrast / 70) * 100, ...contrast),
      metricRow("Resolution", `${mp.toFixed(1)} megapixels`, (mp / 4) * 100, ...res),
    );

    const tips = [];
    if (sharp[1]) tips.push("hold the camera steady");
    if (light[0] === "Dim") tips.push("add more daylight");
    if (light[0] === "Very bright") tips.push("avoid harsh light");
    if (res[1]) tips.push("use a larger photo");
    const verdict = document.createElement("p");
    verdict.className = "calm";
    verdict.style.marginTop = "10px";
    verdict.textContent = tips.length
      ? `Usable. For a more reliable inspection: ${tips.join(", ")}.`
      : "Good to go. Add the original price and inspect.";

    body.append(title, palette, paletteLabel, metrics, verdict);
  }

  function setPreview(side, input, preview, original) {
    const file = input.files[0];
    if (!file) return;
    const drop = input.closest(".drop");
    const problem = file.type && !ACCEPTED.includes(file.type)
      ? `${file.name} is not a JPG, PNG or WEBP photo.`
      : file.size > UPLOAD_LIMIT ? `${file.name} is ${(file.size / 1048576).toFixed(1)} MB, too large to send. Try a smaller photo.` : "";
    if (problem) {
      drop.classList.remove("is-invalid");
      void drop.offsetWidth;
      drop.classList.add("is-invalid");
      input.value = "";
      showFormError(problem);
      return;
    }
    drop.classList.remove("is-invalid", "is-missing");
    showFormError("");
    if (previewUrls[side]) URL.revokeObjectURL(previewUrls[side]);
    previewUrls[side] = URL.createObjectURL(file);

    const image = document.createElement("img");
    image.alt = `${side} photo preview`;
    image.src = previewUrls[side];
    const chip = document.createElement("span");
    chip.className = "drop-chip";
    chip.innerHTML = "<b>✓</b><em></em>";
    chip.querySelector("em").textContent = file.name;
    const change = document.createElement("span");
    change.className = "drop-change";
    change.textContent = "CHANGE";
    preview.classList.add("has-image");
    preview.replaceChildren(image, chip, change);
    showReading(side, original || file);
  }

  for (const side of ["front", "back"]) {
    const input = $(`#${side}-file`);
    const preview = $(`#${side}-preview`);
    if (!input || !preview) continue;
    const drop = input.closest(".drop");
    input.addEventListener("change", () => prepareUpload(side, input, preview));
    ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("is-dragover"); }));
    ["dragleave", "dragend", "drop"].forEach((t) => drop.addEventListener(t, (e) => {
      if (t === "dragleave" && drop.contains(e.relatedTarget)) return;
      drop.classList.remove("is-dragover");
    }));
    drop.addEventListener("drop", (e) => {
      e.preventDefault();
      const file = e.dataTransfer?.files?.[0];
      if (!file) return;
      const transfer = new DataTransfer();
      transfer.items.add(file);
      input.files = transfer.files;
      input.dispatchEvent(new Event("change", { bubbles: true }));
    });
  }

  /* =======================================================================
     Submit: loading state and the analysis overlay
     ======================================================================= */
  const form = $("#assessment-form");
  const submit = $("#submit-button");
  const submitLabel = submit?.querySelector("span:first-child");
  const submitText = submitLabel?.textContent;
  const STEPS = ["Identifying the garment", "Grading visible condition", "Looking closely for defects", "Calculating the resale price", "Drafting your listing"];
  let stepTimer;

  // Validate in one place so the seller gets one clear message, photos first.
  if (form) form.noValidate = true;
  form?.addEventListener("submit", (event) => {
    const files = ["front", "back"].map((side) => $(`#${side}-file`)?.files?.[0]).filter(Boolean);
    const basePrice = parseFloat(priceInput?.value);
    if (files.length && !(basePrice > 0)) {
      event.preventDefault();
      showFormError("Add the original price, so the formula has something to start from.");
      priceInput?.focus();
      return;
    }
    if (files.reduce((sum, f) => sum + f.size, 0) > UPLOAD_LIMIT) {
      event.preventDefault();
      showFormError("Together the photos are too large to send. Use only the front photo, or smaller photos.");
      return;
    }
    if (!files.length) {
      event.preventDefault();
      showFormError("Add at least a front photo to inspect.");
      $$(".drop").forEach((drop) => {
        drop.classList.remove("is-missing");
        void drop.offsetWidth;
        drop.classList.add("is-missing");
      });
      $(".upload-panel")?.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: innerWidth < 820 ? "start" : "center" });
      return;
    }
    if (!submit) return;
    submit.disabled = true;
    submit.classList.add("is-loading");
    submitLabel.textContent = "Inspecting your piece…";
    $(".submit-icon", submit).innerHTML = '<i class="spinner"></i>';

    const stage = $("[data-stage]");
    if (stage && !$(".analysis", stage)) {
      const overlay = document.createElement("div");
      overlay.className = "analysis glass glass--light";
      overlay.setAttribute("role", "status");
      overlay.innerHTML = '<div class="analysis-scan"></div><p class="kicker">INSPECTING</p><h3>Pricing your garment</h3><p class="analysis-step"></p><div class="analysis-dots"><i></i><i></i><i></i></div>';
      const photo = previewUrls.front || previewUrls.back;
      if (photo) $(".analysis-scan", overlay).style.backgroundImage = `url("${photo}")`;
      const step = $(".analysis-step", overlay);
      let i = 0;
      step.textContent = STEPS[0];
      stepTimer = setInterval(() => {
        i = (i + 1) % STEPS.length;
        step.classList.remove("swap");
        void step.offsetWidth;
        step.textContent = STEPS[i];
        step.classList.add("swap");
      }, 2300);
      stage.append(overlay);
      if (innerWidth < 1100) stage.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "center" });
    }
  });

  addEventListener("pageshow", (e) => {
    if (!e.persisted || !submit) return;
    submit.disabled = false;
    submit.classList.remove("is-loading");
    submitLabel.textContent = submitText;
    $(".submit-icon", submit).textContent = "→";
    clearInterval(stepTimer);
    $$(".analysis").forEach((el) => el.remove());
  });

  /* =======================================================================
     Result: flip, tabs, copy listing
     ======================================================================= */
  const flip = $("[data-flip]");
  const flipToggle = $("[data-flip-toggle]");
  if (flip && flipToggle) {
    const label = $("[data-flip-label]", flipToggle);
    flipToggle.addEventListener("click", () => {
      label.textContent = flip.classList.toggle("is-flipped") ? "See the front" : "See the back";
    });
  }

  $$("[data-tabs]").forEach((tabs) => {
    const buttons = $$('[role="tab"]', tabs);
    const ink = $(".tab-ink", tabs);
    const current = () => buttons.find((b) => b.getAttribute("aria-selected") === "true") || buttons[0];
    const moveInk = (btn) => {
      ink?.style.setProperty("--x", `${btn.offsetLeft}px`);
      ink?.style.setProperty("--w", `${btn.offsetWidth}px`);
    };
    const select = (btn) => {
      buttons.forEach((b) => {
        const on = b === btn;
        b.setAttribute("aria-selected", String(on));
        b.tabIndex = on ? 0 : -1;
        const panel = document.getElementById(b.getAttribute("aria-controls"));
        panel.hidden = !on;
        panel.classList.toggle("is-active", on);
      });
      moveInk(btn);
    };
    buttons.forEach((btn, i) => {
      btn.addEventListener("click", () => select(btn));
      btn.addEventListener("keydown", (e) => {
        const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
        if (!step) return;
        const next = buttons[(i + step + buttons.length) % buttons.length];
        select(next);
        next.focus();
      });
    });
    requestAnimationFrame(() => moveInk(current()));
    addEventListener("resize", () => moveInk(current()));
    document.fonts?.ready.then(() => moveInk(current()));
  });

  const copyButton = $("[data-copy]");
  const copyStatus = $("[data-copy-status]");
  copyButton?.addEventListener("click", async () => {
    const [title, description] = $$("[data-copy-source]").map((el) => el.value.trim());
    const text = `${title}\n\n${description}`;
    let ok = false;
    try {
      await navigator.clipboard.writeText(text);
      ok = true;
    } catch {
      const scratch = document.createElement("textarea");
      scratch.value = text;
      scratch.style.cssText = "position:fixed;opacity:0";
      document.body.append(scratch);
      scratch.select();
      ok = document.execCommand?.("copy") ?? false;
      scratch.remove();
    }
    copyStatus.textContent = ok ? "Copied ✓" : "Select the text and copy it manually";
    copyStatus.classList.remove("show");
    void copyStatus.offsetWidth;
    copyStatus.classList.add("show");
  });

  /* =======================================================================
     Inventory filters
     ======================================================================= */
  const filters = $("[data-filters]");
  if (filters) {
    const pieces = $$(".piece");
    const emptyNote = $("[data-filters-empty]");
    $$("[data-filter]", filters).forEach((btn) => btn.addEventListener("click", () => {
      const grade = btn.dataset.filter;
      $$("[data-filter]", filters).forEach((b) => {
        b.classList.toggle("is-on", b === btn);
        b.setAttribute("aria-pressed", String(b === btn));
      });
      let shown = 0;
      pieces.forEach((piece) => {
        const show = grade === "all"
          || (grade === "pending" ? piece.dataset.status === "pending" : piece.dataset.grade === grade);
        piece.classList.toggle("is-filtered", !show);
        piece.classList.remove("is-shown");
        if (show) {
          shown += 1;
          void piece.offsetWidth;
          piece.classList.add("is-shown");
        }
      });
      if (emptyNote) emptyNote.hidden = shown > 0;
    }));
  }

  /* =======================================================================
     Seller check: live formula price for the chosen grade
     ======================================================================= */
  const check = $("[data-check]");
  if (check && pricing) {
    const priceField = $("[data-check-price]", check);
    const base = parseFloat(check.dataset.base);
    const brand = pricing.brand_factors[check.dataset.tier];
    const sync = () => {
      const grade = $('input[name="grade"]:checked', check)?.value;
      const factor = pricing.condition_factors[grade];
      if (priceField && Number.isFinite(base) && factor !== undefined && brand !== undefined) {
        priceField.placeholder = Math.round(base * factor * brand).toString();
      }
    };
    $$('input[name="grade"]', check).forEach((radio) => radio.addEventListener("change", sync));
    sync();
  }

  // Destructive actions ask first.
  $$("form[data-confirm]").forEach((f) => f.addEventListener("submit", (event) => {
    if (!confirm(f.dataset.confirm)) event.preventDefault();
  }));

  // Links that open a specific result tab.
  $$("[data-open-tab]").forEach((link) => link.addEventListener("click", () => {
    document.getElementById(link.dataset.openTab)?.click();
  }));

  /* =======================================================================
     Count-ups, lightbox, toast
     ======================================================================= */
  const format = (value, decimals) => value.toLocaleString("en-US", { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
  function countTo(el, target, { prefix = "", suffix = "", decimals = 0, duration = 1600, delay = 0 } = {}) {
    const start = performance.now() + delay;
    const tick = (now) => {
      const t = clamp((now - start) / duration, 0, 1);
      el.textContent = `${prefix}${format(target * (1 - (1 - t) ** 4), decimals)}${suffix}`;
      if (t < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }
  if (!reduceMotion && "IntersectionObserver" in window) {
    const countObserver = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        countObserver.unobserve(entry.target);
        const el = entry.target;
        const target = parseFloat(el.dataset.count);
        if (Number.isFinite(target)) {
          countTo(el, target, {
            prefix: el.dataset.prefix || "",
            suffix: el.dataset.suffix || "",
            decimals: parseInt(el.dataset.decimals || "0", 10),
            delay: 400,
          });
        }
      });
    }, { threshold: 0.5 });
    $$("[data-count]").forEach((el) => countObserver.observe(el));
  }

  function openLightbox(img) {
    const box = document.createElement("div");
    box.className = "lightbox";
    box.setAttribute("role", "dialog");
    box.setAttribute("aria-modal", "true");
    box.setAttribute("aria-label", img.alt);
    const large = document.createElement("img");
    large.src = img.src;
    large.alt = img.alt;
    const close = document.createElement("button");
    close.type = "button";
    close.setAttribute("aria-label", "Close");
    close.textContent = "✕";
    box.append(large, close);
    document.body.append(box);
    document.body.style.overflow = "hidden";
    requestAnimationFrame(() => box.classList.add("is-open"));
    close.focus();
    const onKey = (e) => { if (e.key === "Escape") dismiss(); };
    function dismiss() {
      box.classList.remove("is-open");
      document.removeEventListener("keydown", onKey);
      document.body.style.overflow = "";
      setTimeout(() => box.remove(), 450);
      img.focus?.();
    }
    box.addEventListener("click", dismiss);
    document.addEventListener("keydown", onKey);
  }
  $$("[data-zoom]").forEach((img) => {
    img.tabIndex = 0;
    img.addEventListener("click", () => openLightbox(img));
    img.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openLightbox(img); }
    });
  });

  const toast = $("[data-toast]");
  if (toast) {
    const hide = () => toast.classList.add("is-gone");
    setTimeout(hide, 9000);
    $("a", toast)?.addEventListener("click", hide);
    $("[data-toast-close]", toast)?.addEventListener("click", hide);
  }

  $("[data-restart]")?.addEventListener("click", () => {
    setTimeout(() => $("#front-preview")?.animate(
      [{ boxShadow: "0 0 0 0 rgba(194,163,107,.7)" }, { boxShadow: "0 0 0 14px rgba(194,163,107,0)" }],
      { duration: 1200, iterations: 2 },
    ), 700);
  });

  // After a failed submission, return to the form.
  if (document.body.dataset.focus === "assessment" && !location.hash) {
    $("#assessment")?.scrollIntoView({ behavior: "auto", block: "start" });
  }
})();
