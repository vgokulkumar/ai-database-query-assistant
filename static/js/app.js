(() => {
  const queryForm = document.getElementById("query-form");
  const questionInput = document.getElementById("question-input");
  const runQueryBtn = document.getElementById("run-query-btn");
  const clearInputBtn = document.getElementById("clear-input-btn");

  const schemaContainer = document.getElementById("schema-container");
  const refreshSchemaBtn = document.getElementById("refresh-schema-btn");
  const dbSelect = document.getElementById("db-select");
  const dbFileInput = document.getElementById("db-file-input");
  const uploadDbBtn = document.getElementById("upload-db-btn");
  const dbPathInput = document.getElementById("db-path-input");
  const loadDbBtn = document.getElementById("load-db-btn");
  const dbSwitchError = document.getElementById("db-switch-error");
  const activeDbBadge = document.getElementById("active-db-badge");

  const statusBanner = document.getElementById("status-banner");
  const statusTitle = document.getElementById("status-title");
  const statusMessage = document.getElementById("status-message");
  const confirmActions = document.getElementById("confirm-actions");
  const confirmWriteBtn = document.getElementById("confirm-write-btn");
  const cancelWriteBtn = document.getElementById("cancel-write-btn");

  const sqlOutput = document.getElementById("sql-output");
  const sqlParamsRow = document.getElementById("sql-params-row");
  const sqlParamsValue = document.getElementById("sql-params-value");
  const intentMeta = document.getElementById("intent-meta");
  const intentBadge = document.getElementById("intent-badge");
  const intentSource = document.getElementById("intent-source");

  const resultsContainer = document.getElementById("results-container");
  const resultsMeta = document.getElementById("results-meta");
  const rowCountBadge = document.getElementById("row-count-badge");
  const execTimeBadge = document.getElementById("exec-time-badge");

  const historyList = document.getElementById("history-list");
  const clearHistoryBtn = document.getElementById("clear-history-btn");
  const statTotal = document.getElementById("stat-total");
  const statSuccess = document.getElementById("stat-success");
  const statFailed = document.getElementById("stat-failed");

  const sampleQueriesContainer = document.getElementById("sample-queries");
  let pendingQuestion = null;

  function renderSampleQuestions(questions) {
    if (!sampleQueriesContainer) return;
    sampleQueriesContainer.innerHTML = "";
    if (!Array.isArray(questions) || questions.length === 0) {
      sampleQueriesContainer.innerHTML = '<span class="muted small">No sample questions available for an empty database.</span>';
      return;
    }
    questions.forEach((item) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip";
      btn.textContent = item.label;
      btn.addEventListener("click", () => {
        questionInput.value = item.query;
        runQuery(item.query, false);
      });
      sampleQueriesContainer.appendChild(btn);
    });
  }

  function setStatus(type, title, message, showConfirm = false) {
    statusBanner.className = `status-banner status-${type}`;
    statusTitle.textContent = title;
    statusMessage.textContent = message;
    if (showConfirm) {
      confirmActions.classList.remove("hidden");
    } else {
      confirmActions.classList.add("hidden");
    }
    statusBanner.classList.remove("hidden");
  }

  function renderSchema(schemaData) {
    const dbName = (schemaData.db_path || "sample.db").split(/[\\/]/).pop();
    activeDbBadge.textContent = dbName;

    if (Array.isArray(schemaData.sample_questions)) {
      renderSampleQuestions(schemaData.sample_questions);
    }

    if (dbSelect && Array.isArray(schemaData.available_databases)) {
      dbSelect.innerHTML = "";
      schemaData.available_databases.forEach((db) => {
        const opt = document.createElement("option");
        opt.value = db.path;
        opt.textContent = db.name;
        if (db.name === dbName) {
          opt.selected = true;
        }
        dbSelect.appendChild(opt);
      });
    }

    if (schemaData.is_empty || !schemaData.tables || schemaData.tables.length === 0) {
      schemaContainer.innerHTML = '<p class="muted">This database has no tables yet.</p>';
      return;
    }

    schemaContainer.innerHTML = "";
    schemaData.tables.forEach((table) => {
      const card = document.createElement("div");
      card.className = "schema-table";

      const header = document.createElement("div");
      header.className = "schema-table-header";
      header.innerHTML = `<span>${escapeHtml(table.name)}</span><span class="muted small">${table.row_count} rows</span>`;
      card.appendChild(header);

      const ul = document.createElement("ul");
      ul.className = "schema-columns";
      table.columns.forEach((col) => {
        const li = document.createElement("li");
        const pkTag = col.primary_key ? " PK" : "";
        li.innerHTML = `<span>${escapeHtml(col.name)}${pkTag}</span><span class="col-type">${escapeHtml(col.type)}</span>`;
        ul.appendChild(li);
      });
      card.appendChild(ul);
      schemaContainer.appendChild(card);
    });
  }

  function renderHistory(entries, stats) {
    if (stats) {
      statTotal.textContent = stats.total_queries ?? 0;
      statSuccess.textContent = stats.successful_queries ?? 0;
      statFailed.textContent = stats.failed_queries ?? 0;
    }

    if (!entries || entries.length === 0) {
      historyList.innerHTML = '<li class="muted">No queries executed yet.</li>';
      return;
    }

    historyList.innerHTML = "";
    entries.forEach((entry) => {
      const li = document.createElement("li");
      li.className = "history-item";
      li.title = "Click to load this question";
      li.innerHTML = `
        <div class="history-q">${escapeHtml(entry.question)}</div>
        <div class="history-meta">
          <span>${escapeHtml(entry.intent)} &bull; ${escapeHtml(entry.status)}</span>
          <span>${escapeHtml(entry.timestamp.replace(" UTC", ""))}</span>
        </div>
      `;
      li.addEventListener("click", () => {
        questionInput.value = entry.question;
        questionInput.focus();
      });
      historyList.appendChild(li);
    });
  }

  function renderGeneratedSql(generatedSql, intentInfo) {
    if (generatedSql && generatedSql.sql) {
      sqlOutput.textContent = generatedSql.sql;
      if (generatedSql.params && generatedSql.params.length > 0) {
        sqlParamsValue.textContent = JSON.stringify(generatedSql.params);
        sqlParamsRow.classList.remove("hidden");
      } else {
        sqlParamsRow.classList.add("hidden");
      }
    } else {
      sqlOutput.textContent = "No SQL generated.";
      sqlParamsRow.classList.add("hidden");
    }

    if (intentInfo && intentInfo.intent) {
      intentBadge.textContent = intentInfo.intent;
      const confPct = Math.round((intentInfo.ml_confidence || 0) * 100);
      intentSource.textContent = `Source: ${intentInfo.source} (ML: ${intentInfo.ml_intent} ${confPct}%)`;
      intentMeta.classList.remove("hidden");
    } else {
      intentMeta.classList.add("hidden");
    }
  }

  function renderResults(result) {
    if (!result || !result.success) {
      resultsMeta.classList.add("hidden");
      resultsContainer.innerHTML = '<p class="muted">No results to display.</p>';
      return;
    }

    resultsMeta.classList.remove("hidden");
    const countLabel = result.affected_rows > 0
      ? `${result.affected_rows} affected`
      : `${result.row_count} ${result.row_count === 1 ? "row" : "rows"}`;
    rowCountBadge.textContent = countLabel;
    execTimeBadge.textContent = `${result.execution_time_ms} ms`;

    if (!result.rows || result.rows.length === 0) {
      resultsContainer.innerHTML = `<p class="muted">${escapeHtml(result.nl_response || "No rows returned.")}</p>`;
      return;
    }

    const table = document.createElement("table");
    table.className = "results-table";

    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    result.columns.forEach((col) => {
      const th = document.createElement("th");
      th.textContent = col;
      headRow.appendChild(th);
    });
    thead.appendChild(headRow);
    table.appendChild(thead);

    const tbody = document.createElement("tbody");
    result.rows.forEach((row) => {
      const tr = document.createElement("tr");
      result.columns.forEach((col) => {
        const td = document.createElement("td");
        const val = row[col];
        td.textContent = val === null || val === undefined ? "NULL" : String(val);
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);

    resultsContainer.innerHTML = "";
    resultsContainer.appendChild(table);
  }

  async function fetchSchema() {
    try {
      const res = await fetch("/api/schema");
      const data = await res.json();
      if (res.ok) {
        renderSchema(data);
      } else {
        schemaContainer.innerHTML = `<p class="inline-error">${escapeHtml(data.error || "Failed to load schema.")}</p>`;
      }
    } catch {
      schemaContainer.innerHTML = '<p class="inline-error">Unable to reach backend server.</p>';
    }
  }

  async function fetchHistory() {
    try {
      const res = await fetch("/api/history");
      const data = await res.json();
      if (res.ok) {
        renderHistory(data.history, data.stats);
      }
    } catch {
      // Ignore transient history load errors
    }
  }

  async function runQuery(question, confirmed = false) {
    const trimmed = question.trim();
    if (!trimmed) {
      setStatus("error", "Missing Question", "Please enter a question in plain English.");
      return;
    }

    runQueryBtn.disabled = true;
    setStatus("info", "Processing...", "Analyzing your question and validating SQL...");

    try {
      const res = await fetch("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: trimmed, confirmed }),
      });
      const data = await res.json();

      renderGeneratedSql(data.generated_sql, data.intent);

      if (data.history) {
        renderHistory(data.history, data.stats);
      }
      if (data.schema) {
        renderSchema(data.schema);
      }

      if (data.status === "confirmation_required") {
        pendingQuestion = trimmed;
        setStatus("confirm", "Confirmation Required", data.nl_response, true);
        renderResults(null);
      } else if (data.status === "clarification") {
        pendingQuestion = null;
        setStatus("clarification", "Clarification Needed", data.nl_response);
        renderResults(null);
      } else if (data.status === "error" || !res.ok) {
        pendingQuestion = null;
        setStatus("error", "Query Rejected", data.error || data.nl_response || "Could not execute query.");
        renderResults(null);
      } else if (data.status === "empty") {
        pendingQuestion = null;
        setStatus("empty", "No Matching Records", data.nl_response);
        renderResults(data.result);
      } else {
        pendingQuestion = null;
        setStatus("success", "Query Executed", data.nl_response);
        renderResults(data.result);
      }
    } catch {
      setStatus("error", "Connection Error", "Could not communicate with the Flask server.");
    } finally {
      runQueryBtn.disabled = false;
    }
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  // Event Listeners
  queryForm.addEventListener("submit", (e) => {
    e.preventDefault();
    runQuery(questionInput.value, false);
  });

  questionInput.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      runQuery(questionInput.value, false);
    }
  });

  clearInputBtn.addEventListener("click", () => {
    questionInput.value = "";
    questionInput.focus();
  });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const q = chip.getAttribute("data-query") || "";
      questionInput.value = q;
      runQuery(q, false);
    });
  });

  confirmWriteBtn.addEventListener("click", () => {
    if (pendingQuestion) {
      runQuery(pendingQuestion, true);
    }
  });

  cancelWriteBtn.addEventListener("click", () => {
    pendingQuestion = null;
    setStatus("info", "Cancelled", "Database modification was cancelled. No changes were made.");
  });

  refreshSchemaBtn.addEventListener("click", fetchSchema);

  async function switchDatabase(dbPath) {
    dbSwitchError.classList.add("hidden");
    try {
      const res = await fetch("/api/database", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(dbPath ? { db_path: dbPath } : { reset: true }),
      });
      const data = await res.json();
      if (!res.ok) {
        dbSwitchError.textContent = data.error || "Failed to connect database.";
        dbSwitchError.classList.remove("hidden");
        return;
      }
      renderSchema(data);
      const dbName = (data.db_path || "database").split(/[\\/]/).pop();
      setStatus("info", "Database Connected", `${dbName} connected`);
    } catch {
      dbSwitchError.textContent = "Failed to connect to server.";
      dbSwitchError.classList.remove("hidden");
    }
  }

  if (dbSelect) {
    dbSelect.addEventListener("change", () => {
      if (dbSelect.value) {
        dbPathInput.value = dbSelect.value;
        switchDatabase(dbSelect.value);
      }
    });
  }

  loadDbBtn.addEventListener("click", () => {
    switchDatabase(dbPathInput.value.trim());
  });

  if (uploadDbBtn && dbFileInput) {
    uploadDbBtn.addEventListener("click", async () => {
      dbSwitchError.classList.add("hidden");
      const file = dbFileInput.files && dbFileInput.files[0];
      if (!file) {
        dbSwitchError.textContent = "Please choose a .db file first.";
        dbSwitchError.classList.remove("hidden");
        return;
      }
      if (!file.name.toLowerCase().endsWith(".db")) {
        dbSwitchError.textContent = "invalid file type give .db file";
        dbSwitchError.classList.remove("hidden");
        dbFileInput.value = "";
        return;
      }

      const formData = new FormData();
      formData.append("file", file);
      try {
        const res = await fetch("/api/database/upload", {
          method: "POST",
          body: formData,
        });
        const data = await res.json();
        if (!res.ok) {
          dbSwitchError.textContent = data.error || "Failed to upload database.";
          dbSwitchError.classList.remove("hidden");
          return;
        }
        renderSchema(data);
        setStatus("info", "Database Connected", `${file.name} connected`);
      } catch {
        dbSwitchError.textContent = "Failed to upload file to server.";
        dbSwitchError.classList.remove("hidden");
      }
    });
  }

  clearHistoryBtn.addEventListener("click", async () => {
    try {
      const res = await fetch("/api/history", { method: "DELETE" });
      const data = await res.json();
      if (res.ok) {
        renderHistory(data.history, data.stats);
      }
    } catch {
      // Ignore
    }
  });

  // Initial load
  fetchSchema();
  fetchHistory();
})();
