"use strict";

const BUSY_MESSAGE = "The answer service is busy. Your question is still in the box, press Ask to retry.";
const REFUSAL_MESSAGE = "The Y25 regulations do not cover this. Try asking about attendance, grading, registration or examinations.";

const form = document.getElementById("ask-form");
const input = document.getElementById("question-input");
const askButton = document.getElementById("ask-button");
const examplesSection = document.getElementById("examples-section");
const statusMessage = document.getElementById("status-message");
const answerSection = document.getElementById("answer-section");
const askedQuestionEl = document.getElementById("asked-question");
const conflictBlock = document.getElementById("conflict-block");
const conflictText = document.getElementById("conflict-text");
const answerBody = document.getElementById("answer-body");
const sourcesBar = document.getElementById("sources-bar");
const sourceButtonsEl = document.getElementById("source-buttons");
const traceSection = document.getElementById("trace-section");
const traceBody = document.getElementById("trace-body");
const sourceEmpty = document.getElementById("source-empty");
const contentsList = document.getElementById("contents-list");
const sourceViewer = document.getElementById("source-viewer");
const backToContentsButton = document.getElementById("back-to-contents");
const sourceHeading = document.getElementById("source-heading");
const sourceMeta = document.getElementById("source-meta");
const pageSwitcher = document.getElementById("page-switcher");
const sourcePassage = document.getElementById("source-passage");
const passageBox = document.querySelector(".passage-box");
const sourcePageImage = document.getElementById("source-page-image");
const highlightLayer = document.getElementById("highlight-layer");
const sourcePageCaption = document.getElementById("source-page-caption");

let currentSources = [];
let activeSourceIndex = -1;

function formatPageNumbers(pages, singular, plural) {
  if (!pages || pages.length === 0) {
    return "";
  }
  if (pages.length === 1) {
    return `${singular} ${pages[0]}`;
  }
  const sorted = [...pages].sort((a, b) => a - b);
  const contiguous = sorted.every((val, idx) => idx === 0 || val === sorted[idx - 1] + 1);
  if (contiguous) {
    return `${plural} ${sorted[0]}-${sorted[sorted.length - 1]}`;
  }
  return `${plural} ${sorted.join(", ")}`;
}

function formatSourceButtonLabel(source, index) {
  const printed = formatPageNumbers(source.printed_pages, "p.", "pp.");
  const base = printed ? `${source.section}, ${printed}` : source.section;
  return typeof index === "number" ? `${index + 1}. ${base}` : base;
}

function formatSourceFullCitation(source) {
  const printed = formatPageNumbers(source.printed_pages, "p.", "pp.");
  const pdf = formatPageNumbers(source.pdf_pages, "PDF page", "PDF pages");
  if (printed && pdf) {
    return `${printed} (${pdf})`;
  }
  return printed || pdf;
}

function setStatus(message, isError) {
  if (!message) {
    statusMessage.hidden = true;
    statusMessage.textContent = "";
    statusMessage.classList.remove("is-error");
    return;
  }
  statusMessage.hidden = false;
  statusMessage.textContent = message;
  statusMessage.classList.toggle("is-error", Boolean(isError));
}

function clearSourcePanel() {
  sourceViewer.hidden = true;
  sourceEmpty.hidden = false;
  sourceHeading.textContent = "";
  sourceMeta.textContent = "";
  sourcePassage.textContent = "";
  if (passageBox) {
    passageBox.open = false;
  }
  highlightLayer.replaceChildren();
  sourcePageImage.removeAttribute("src");
  sourcePageImage.alt = "";
  sourcePageCaption.textContent = "";
  pageSwitcher.replaceChildren();
  pageSwitcher.hidden = true;
}

function isTableSeparatorLine(line) {
  const trimmed = line.trim();
  if (!trimmed.includes("|") || !trimmed.includes("-")) {
    return false;
  }
  return /^\|?[\s:\-|]+\|?$/.test(trimmed);
}

function splitTableRow(line) {
  let trimmed = line.trim();
  if (trimmed.startsWith("|")) {
    trimmed = trimmed.slice(1);
  }
  if (trimmed.endsWith("|")) {
    trimmed = trimmed.slice(0, -1);
  }
  return trimmed.split("|").map((cell) => cell.trim());
}

function renderSafeMarkdown(container, text) {
  container.replaceChildren();
  const lines = String(text || "").split(/\r?\n/);
  let i = 0;

  while (i < lines.length) {
    const line = lines[i].trim();
    if (!line) {
      i += 1;
      continue;
    }

    // Render Markdown table only when a header row is followed by a separator row.
    if (line.includes("|") && i + 1 < lines.length && isTableSeparatorLine(lines[i + 1])) {
      const headers = splitTableRow(line);
      i += 2;
      const bodyRows = [];
      while (i < lines.length && lines[i].trim().includes("|")) {
        bodyRows.push(splitTableRow(lines[i]));
        i += 1;
      }
      const wrapper = document.createElement("div");
      wrapper.className = "table-scroll";
      const table = document.createElement("table");
      const thead = document.createElement("thead");
      const headRow = document.createElement("tr");
      headers.forEach((cell) => {
        const th = document.createElement("th");
        th.textContent = cell;
        headRow.appendChild(th);
      });
      thead.appendChild(headRow);
      table.appendChild(thead);

      const tbody = document.createElement("tbody");
      bodyRows.forEach((row) => {
        const tr = document.createElement("tr");
        headers.forEach((_, colIdx) => {
          const td = document.createElement("td");
          td.textContent = row[colIdx] || "";
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
      });
      table.appendChild(tbody);
      wrapper.appendChild(table);
      container.appendChild(wrapper);
      continue;
    }

    if (/^[-*•]\s+/.test(line)) {
      const ul = document.createElement("ul");
      while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
        const li = document.createElement("li");
        li.textContent = lines[i].trim().replace(/^[-*•]\s+/, "");
        ul.appendChild(li);
        i += 1;
      }
      container.appendChild(ul);
      continue;
    }

    const paraLines = [line];
    i += 1;
    while (
      i < lines.length &&
      lines[i].trim() !== "" &&
      !/^[-*•]\s+/.test(lines[i].trim()) &&
      !(lines[i].trim().includes("|") && i + 1 < lines.length && isTableSeparatorLine(lines[i + 1]))
    ) {
      paraLines.push(lines[i].trim());
      i += 1;
    }
    const p = document.createElement("p");
    p.textContent = paraLines.join(" ");
    container.appendChild(p);
  }
}

function renderHighlights(source, pdfPage) {
  highlightLayer.replaceChildren();
  const pageEntry = (source.highlights || []).find((h) => h.pdf_page === pdfPage);
  if (!pageEntry || !Array.isArray(pageEntry.rects) || pageEntry.rects.length === 0) {
    return null;
  }
  let firstEl = null;
  pageEntry.rects.forEach((rect) => {
    const el = document.createElement("div");
    el.className = rect.kind === "table" ? "hl-rect hl-table" : "hl-rect";
    el.style.left = `${rect.x}%`;
    el.style.top = `${rect.y}%`;
    el.style.width = `${rect.w}%`;
    el.style.height = `${rect.h}%`;
    highlightLayer.appendChild(el);
    if (!firstEl) {
      firstEl = el;
    }
  });
  return firstEl;
}

function showPdfPage(source, pdfPageIndex, shouldScrollToHighlight) {
  const pdfPage = source.pdf_pages[pdfPageIndex];
  const printedPage = source.printed_pages[pdfPageIndex] ?? pdfPage + 1;
  sourcePageCaption.textContent = `Regulations p. ${printedPage} (PDF page ${pdfPage})`;
  sourcePageImage.alt = `${source.section}, printed page ${printedPage} (PDF page ${pdfPage})`;

  const firstHighlight = renderHighlights(source, pdfPage);

  const scrollTarget = () => {
    if (shouldScrollToHighlight && firstHighlight) {
      firstHighlight.scrollIntoView({ behavior: "auto", block: "center" });
    }
  };

  if (sourcePageImage.getAttribute("src") === `/api/page/${pdfPage}` && sourcePageImage.complete) {
    requestAnimationFrame(scrollTarget);
  } else {
    sourcePageImage.onload = () => {
      requestAnimationFrame(scrollTarget);
    };
    sourcePageImage.src = `/api/page/${pdfPage}`;
  }

  Array.from(pageSwitcher.querySelectorAll("button")).forEach((btn, idx) => {
    btn.setAttribute("aria-pressed", idx === pdfPageIndex ? "true" : "false");
  });
}

function openSource(index, scrollIntoViewOnPhone) {
  const source = currentSources[index];
  if (!source) {
    return;
  }
  activeSourceIndex = index;

  Array.from(sourceButtonsEl.querySelectorAll("button")).forEach((btn, idx) => {
    btn.setAttribute("aria-pressed", idx === index ? "true" : "false");
  });

  sourceEmpty.hidden = true;
  sourceViewer.hidden = false;
  sourceHeading.textContent = source.section;
  sourceMeta.textContent = formatSourceFullCitation(source);
  sourcePassage.textContent = source.passage || "";
  if (passageBox) {
    passageBox.hidden = !source.passage;
    passageBox.open = false;
  }

  pageSwitcher.replaceChildren();
  if (source.pdf_pages.length > 1) {
    source.pdf_pages.forEach((pdfPage, idx) => {
      const printedPage = source.printed_pages[idx] ?? pdfPage + 1;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "page-switch-btn";
      btn.textContent = `p. ${printedPage} (PDF ${pdfPage})`;
      btn.addEventListener("click", () => showPdfPage(source, idx, true));
      pageSwitcher.appendChild(btn);
    });
    pageSwitcher.hidden = false;
  } else {
    pageSwitcher.hidden = true;
  }

  if (source.pdf_pages.length > 0) {
    const bestIdx = source.best_pdf_page
      ? Math.max(0, source.pdf_pages.indexOf(source.best_pdf_page))
      : 0;
    showPdfPage(source, bestIdx, true);
  }

  if (scrollIntoViewOnPhone && window.matchMedia("(max-width: 820px)").matches) {
    sourceViewer.scrollIntoView({ behavior: "auto", block: "start" });
  }
}

function formatUniquePages(sources) {
  const pages = [...new Set(sources.flatMap((s) => s.printed_pages || []))].sort((a, b) => a - b);
  return formatPageNumbers(pages, "p.", "pp.");
}

function renderStructuredAnswer(container, data, sources) {
  container.replaceChildren();
  const summaryText = (data.summary || "").trim();
  const points = Array.isArray(data.points) ? data.points : [];

  if (summaryText) {
    const summaryWrap = document.createElement("div");
    summaryWrap.className = "answer-summary";
    renderSafeMarkdown(summaryWrap, summaryText);
    container.appendChild(summaryWrap);
  }

  if (points.length > 0) {
    const list = document.createElement("ul");
    list.className = "answer-points";
    points.forEach((pt) => {
      const li = document.createElement("li");
      const textSpan = document.createElement("span");
      textSpan.textContent = pt.text || "";
      li.appendChild(textSpan);

      const indices = Array.isArray(pt.source_indices) ? pt.source_indices : [];
      if (indices.length > 0) {
        const markers = document.createElement("span");
        markers.className = "citation-markers";
        indices.forEach((oneBased) => {
          const idx = Number(oneBased) - 1;
          const src = sources[idx];
          if (!src) {
            return;
          }
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "marker-button";
          btn.textContent = `[${oneBased}]`;
          btn.setAttribute("aria-label", `Open source ${oneBased}: ${formatSourceButtonLabel(src)}`);
          btn.addEventListener("click", () => openSource(idx, true));
          markers.appendChild(btn);
        });
        if (markers.childElementCount > 0) {
          li.appendChild(markers);
        }
      }
      list.appendChild(li);
    });
    container.appendChild(list);
  }

  if (!summaryText && points.length === 0) {
    renderSafeMarkdown(container, data.answer || "");
  }
}

function renderTrace(trace) {
  traceBody.replaceChildren();
  const entries = Array.isArray(trace) ? trace : [];
  if (entries.length === 0) {
    traceSection.hidden = true;
    traceSection.open = false;
    return;
  }
  entries.forEach((entry) => {
    const tr = document.createElement("tr");
    if (entry.used) {
      tr.className = "trace-row-used";
    }

    const tdPassage = document.createElement("td");
    const pageLabel = formatPageNumbers(entry.printed_pages, "p.", "pp.");
    const baseLabel = pageLabel ? `${entry.section}, ${pageLabel}` : entry.section;
    tdPassage.textContent = entry.is_neighbor ? `${baseLabel} (neighbour)` : baseLabel;

    const tdVec = document.createElement("td");
    tdVec.textContent = entry.vector_rank != null ? String(entry.vector_rank) : "-";

    const tdKw = document.createElement("td");
    tdKw.textContent = entry.bm25_rank != null ? String(entry.bm25_rank) : "-";

    const tdUsed = document.createElement("td");
    tdUsed.textContent = entry.used ? "Yes" : "No";

    tr.appendChild(tdPassage);
    tr.appendChild(tdVec);
    tr.appendChild(tdKw);
    tr.appendChild(tdUsed);
    traceBody.appendChild(tr);
  });
  traceSection.open = false;
  traceSection.hidden = false;
}

function renderAnswer(question, data) {
  examplesSection.hidden = true;
  answerSection.hidden = false;
  askedQuestionEl.textContent = `Question: ${question}`;

  const isAnswerable = Boolean(data.answerable) && Array.isArray(data.sources) && data.sources.length > 0;

  if (!isAnswerable) {
    conflictBlock.hidden = true;
    conflictText.textContent = "";
    renderSafeMarkdown(answerBody, data.answer || REFUSAL_MESSAGE);
    currentSources = [];
    activeSourceIndex = -1;
    sourceButtonsEl.replaceChildren();
    sourcesBar.hidden = true;
    renderTrace(data.trace);
    clearSourcePanel();
    return;
  }

  if (data.conflict_note && data.conflict_note.trim()) {
    const pagesLabel = formatUniquePages(data.sources);
    conflictBlock.hidden = false;
    conflictText.textContent = pagesLabel
      ? `${data.conflict_note.trim()} (See ${pagesLabel}.)`
      : data.conflict_note.trim();
  } else {
    conflictBlock.hidden = true;
    conflictText.textContent = "";
  }

  currentSources = data.sources;
  renderStructuredAnswer(answerBody, data, currentSources);

  sourceButtonsEl.replaceChildren();
  currentSources.forEach((source, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "source-button";
    btn.textContent = formatSourceButtonLabel(source, idx);
    btn.setAttribute("aria-pressed", "false");
    btn.addEventListener("click", () => openSource(idx, true));
    sourceButtonsEl.appendChild(btn);
  });
  sourcesBar.hidden = false;
  renderTrace(data.trace);
  openSource(0, false);
}

async function submitQuestion(rawQuestion) {
  const question = rawQuestion.trim();
  if (!question) {
    setStatus("Enter a question between 1 and 500 characters.", true);
    input.focus();
    return;
  }
  if (question.length > 500) {
    setStatus("Please keep your question within 500 characters.", true);
    input.focus();
    return;
  }

  askButton.disabled = true;
  setStatus("Checking the regulations...", false);

  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const data = await response.json();
    setStatus("", false);
    renderAnswer(question, data);
  } catch {
    setStatus(BUSY_MESSAGE, true);
  } finally {
    askButton.disabled = false;
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  submitQuestion(input.value);
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    submitQuestion(input.value);
  }
});

function openContentsSection(entry) {
  Array.from(sourceButtonsEl.querySelectorAll("button")).forEach((btn) => {
    btn.setAttribute("aria-pressed", "false");
  });

  const synthetic = {
    section: entry.section,
    printed_pages: entry.printed_pages || [],
    pdf_pages: entry.pdf_pages || [],
    passage: "",
    highlights: [],
  };

  sourceEmpty.hidden = true;
  sourceViewer.hidden = false;
  sourceHeading.textContent = synthetic.section;
  sourceMeta.textContent = formatSourceFullCitation(synthetic);
  sourcePassage.textContent = "";
  if (passageBox) {
    passageBox.hidden = true;
    passageBox.open = false;
  }

  pageSwitcher.replaceChildren();
  if (synthetic.pdf_pages.length > 1) {
    synthetic.pdf_pages.forEach((pdfPage, idx) => {
      const printedPage = synthetic.printed_pages[idx] ?? pdfPage + 1;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "page-switch-btn";
      btn.textContent = `p. ${printedPage} (PDF ${pdfPage})`;
      btn.addEventListener("click", () => showPdfPage(synthetic, idx, false));
      pageSwitcher.appendChild(btn);
    });
    pageSwitcher.hidden = false;
  } else {
    pageSwitcher.hidden = true;
  }

  if (synthetic.pdf_pages.length > 0) {
    showPdfPage(synthetic, 0, false);
  }

  if (window.matchMedia("(max-width: 820px)").matches) {
    sourceViewer.scrollIntoView({ behavior: "auto", block: "start" });
  }
}

async function loadContents() {
  try {
    const response = await fetch("/api/contents");
    if (!response.ok) {
      return;
    }
    const data = await response.json();
    const sections = Array.isArray(data.sections) ? data.sections : [];
    contentsList.replaceChildren();
    sections.forEach((entry) => {
      const li = document.createElement("li");
      li.className = "contents-item";
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "contents-button";

      const title = document.createElement("span");
      title.textContent = entry.section;
      const page = document.createElement("span");
      page.className = "contents-page";
      page.textContent = formatPageNumbers(entry.printed_pages, "p.", "pp.");

      btn.appendChild(title);
      btn.appendChild(page);
      btn.addEventListener("click", () => openContentsSection(entry));
      li.appendChild(btn);
      contentsList.appendChild(li);
    });
  } catch {
    contentsList.replaceChildren();
  }
}

backToContentsButton.addEventListener("click", () => {
  clearSourcePanel();
});

document.querySelectorAll(".example-button").forEach((button) => {
  button.addEventListener("click", () => {
    const question = button.dataset.question || "";
    input.value = question;
    submitQuestion(question);
  });
});

loadContents();
