// ─── State ────────────────────────────────────────────────
const state = { chunks: [], pages: [], ingested: false, querying: false };
const API = '';

// ─── Helpers ──────────────────────────────────────────────
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);
const show = (el) => el.classList.add('active');
const hide = (el) => el.classList.remove('active');

function setStatus(msg, type = 'info') {
  const el = $('#status');
  el.className = 'status-bar ' + type;
  el.innerHTML = (type === 'loading' ? '<span class="spinner"></span>' : '') + msg;
  el.style.display = 'flex';
}

function clearStatus() {
  $('#status').style.display = 'none';
}

function escapeHtml(t) {
  const d = document.createElement('div');
  d.textContent = t;
  return d.innerHTML;
}

// ─── Tabs ─────────────────────────────────────────────────
function initTabs() {
  $$('.tab').forEach(tab => {
    tab.addEventListener('click', () => {
      const group = tab.closest('.card').querySelectorAll('.tab');
      const contents = tab.closest('.card').querySelectorAll('.tab-content');
      group.forEach(t => t.classList.remove('active'));
      contents.forEach(c => c.classList.remove('active'));
      tab.classList.add('active');
      const target = tab.dataset.tab;
      const el = document.getElementById(target);
      if (el) el.classList.add('active');
    });
  });
}

// ─── Load PDFs ────────────────────────────────────────────
async function loadPDFs() {
  try {
    const res = await fetch(API + '/api/pdfs');
    const data = await res.json();
    const el = $('#pdf-list');
    if (!data.pdfs || data.pdfs.length === 0) {
      el.innerHTML = '<div class="empty-state"><div class="icon">📄</div><p>No PDFs found. Add PDFs to the <code>data/</code> or <code>input/</code> folder.</p></div>';
      return;
    }
    el.innerHTML = data.pdfs.map(p =>
      `<div style="display:flex;justify-content:space-between;padding:8px 12px;background:var(--surface2);border-radius:var(--radius-sm);border:1px solid var(--border);margin-bottom:6px">
        <span>📄 ${escapeHtml(p.name)}</span>
        <span style="color:var(--text3);font-size:12px">${(p.size / 1024).toFixed(1)} KB</span>
      </div>`
    ).join('');
  } catch (e) {
    console.error(e);
  }
}

// ─── Ingest ───────────────────────────────────────────────
async function ingestPDFs() {
  const btn = $('#btn-ingest');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Ingesting...';
  setStatus('Ingesting PDFs — loading embedding model & chunking...', 'loading');

  try {
    const chunkSize = parseInt($('#chunk-size').value) || 500;
    const overlap = parseInt($('#overlap').value) || 50;

    const res = await fetch(API + '/api/ingest', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ chunk_size: chunkSize, overlap: overlap })
    });

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Ingest failed');
    }

    const data = await res.json();
    state.chunks = data.chunks || [];
    state.pages = data.pages || [];
    state.ingested = true;

    renderPages(state.pages);
    renderChunks(state.chunks);
    setStatus(`✅ Ingested ${data.total_pdfs} PDF(s) → ${data.total_chunks} chunks (size: ${chunkSize}, overlap: ${overlap})`, 'success');
    loadDBInfo();
  } catch (e) {
    setStatus('❌ ' + e.message, 'error');
  } finally {
    btn.disabled = false;
    btn.innerHTML = '⚡ Ingest PDFs';
  }
}

// ─── Render Pages ─────────────────────────────────────────
function renderPages(pages) {
  const el = $('#pages-content');
  if (!pages.length) {
    el.innerHTML = '<div class="empty-state"><div class="icon">📃</div><p>No pages extracted yet.</p></div>';
    return;
  }
  el.innerHTML = pages.map(p =>
    `<div class="page-item">
      <h3>📃 Page ${p.page_number}</h3>
      <pre>${escapeHtml(p.text.substring(0, 800))}${p.text.length > 800 ? '\n...(truncated)' : ''}</pre>
    </div>`
  ).join('');
}

// ─── Render Chunks ────────────────────────────────────────
function renderChunks(chunks) {
  const el = $('#chunks-content');
  if (!chunks.length) {
    el.innerHTML = '<div class="empty-state"><div class="icon">🧩</div><p>No chunks created yet.</p></div>';
    return;
  }
  el.innerHTML = chunks.map((c, i) =>
    `<div class="chunk-item" id="chunk-${c.id || i}">
      <span class="chunk-badge">#${i + 1}</span>
      <div class="chunk-meta">
        <span>Source: ${escapeHtml(c.source || 'N/A')}</span>
        <span>${c.char_count || c.text.length} chars</span>
      </div>
      <div class="chunk-text">${escapeHtml(c.text.substring(0, 300))}${c.text.length > 300 ? '...' : ''}</div>
    </div>`
  ).join('');
}

// ─── Query ────────────────────────────────────────────────
async function queryRAG() {
  const question = $('#query-input').value.trim();
  const apiKey = $('#api-key').value.trim();
  const model = $('#model-select').value;
  const topK = parseInt($('#top-k').value) || 5;

  if (!question) { setStatus('Please enter a question.', 'error'); return; }
  if (!apiKey) { setStatus('Please enter your Groq API key.', 'error'); return; }

  const btn = $('#btn-query');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Thinking...';
  setStatus('Querying RAG pipeline...', 'loading');
  activatePipelineNodes();

  try {
    const res = await fetch(API + '/api/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, api_key: apiKey, model, top_k: topK })
    });

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Query failed');
    }

    const data = await res.json();
    renderAnswer(data);
    renderRetrievedChunks(data.retrieved_chunks);
    renderPipelineTimings(data.pipeline);
    highlightRetrievedChunks(data.retrieved_chunks);
    setStatus(`✅ Answer generated in ${data.pipeline.total_time_ms}ms`, 'success');
  } catch (e) {
    setStatus('❌ ' + e.message, 'error');
  } finally {
    btn.disabled = false;
    btn.innerHTML = '🔍 Ask';
  }
}

// ─── Render Answer ────────────────────────────────────────
function renderAnswer(data) {
  const el = $('#answer-content');
  el.innerHTML = `
    <div class="answer-box">
      <p>${escapeHtml(data.answer).replace(/\n/g, '<br>')}</p>
    </div>`;
}

// ─── Render Retrieved Chunks ──────────────────────────────
function renderRetrievedChunks(chunks) {
  const el = $('#retrieved-chunks');
  el.innerHTML = '<h3 style="font-size:13px;color:var(--text2);margin-bottom:10px">📎 Retrieved Chunks (ranked by relevance)</h3>';
  el.innerHTML += '<div class="retrieved-list">' + chunks.map((c, i) => {
    const score = c.relevance_score;
    const cls = score > 0.7 ? 'high' : score > 0.4 ? 'med' : 'low';
    return `<div class="retrieved-item">
      <span class="score ${cls}">${(score * 100).toFixed(1)}%</span>
      <div class="chunk-meta"><span>${escapeHtml(c.id)}</span><span>Distance: ${c.distance.toFixed(4)}</span></div>
      <div class="chunk-text">${escapeHtml(c.text.substring(0, 250))}${c.text.length > 250 ? '...' : ''}</div>
    </div>`;
  }).join('') + '</div>';
}

// ─── Pipeline Diagram ─────────────────────────────────────
function activatePipelineNodes() {
  $$('.pipeline-node').forEach((n, i) => {
    setTimeout(() => n.classList.add('active'), i * 400);
    setTimeout(() => n.classList.remove('active'), i * 400 + 800);
  });
}

function renderPipelineTimings(p) {
  $('#time-embed').textContent = p.embedding_time_ms + 'ms';
  $('#time-retrieve').textContent = p.retrieval_time_ms + 'ms';
  $('#time-llm').textContent = p.llm_time_ms + 'ms';
  $('#time-total').textContent = p.total_time_ms + 'ms';
}

// ─── Highlight Retrieved ──────────────────────────────────
function highlightRetrievedChunks(retrieved) {
  $$('.chunk-item').forEach(el => el.classList.remove('highlighted'));
  retrieved.forEach(r => {
    const el = document.getElementById('chunk-' + r.id);
    if (el) {
      el.classList.add('highlighted');
      el.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  });
}

// ─── DB Info ──────────────────────────────────────────────
async function loadDBInfo() {
  try {
    const res = await fetch(API + '/api/db-info');
    const data = await res.json();
    const el = $('#db-info');
    if (data.error) {
      el.innerHTML = `<div class="empty-state"><p>${data.error}</p></div>`;
      return;
    }
    let html = '<div class="db-stats">';
    html += `<div class="stat-card"><div class="value">${data.collections.length}</div><div class="label">Collections</div></div>`;
    data.collections.forEach(c => {
      html += `<div class="stat-card"><div class="value">${c.count}</div><div class="label">${escapeHtml(c.name)}</div></div>`;
    });
    html += `<div class="stat-card"><div class="value" style="font-size:14px;word-break:break-all">${escapeHtml(data.path)}</div><div class="label">DB Path</div></div>`;
    html += '</div>';

    // Load full chunk data for DB view
    const chunkRes = await fetch(API + '/api/chunks');
    const chunkData = await chunkRes.json();
    if (chunkData.chunks && chunkData.chunks.length > 0) {
      html += `<div style="margin-top:12px;font-size:12px;color:var(--text3);margin-bottom:8px">${chunkData.total} documents in database</div>`;
      html += '<div class="chunks-container">';
      chunkData.chunks.forEach((c, i) => {
        const dims = c.embedding_dim ? `${c.embedding_dim}d` : 'N/A';
        const preview = c.embedding_preview ? c.embedding_preview.map(v => v.toFixed(4)).join(', ') + '...' : '';
        html += `<div class="chunk-item">
          <span class="chunk-badge">${dims}</span>
          <div class="chunk-meta"><span>${escapeHtml(c.id)}</span><span>${c.metadata?.chunk_size || 0} chars</span></div>
          <div class="chunk-text">${escapeHtml((c.text || '').substring(0, 200))}${(c.text || '').length > 200 ? '...' : ''}</div>
          ${preview ? `<div style="margin-top:8px;font-size:10px;color:var(--text3);font-family:JetBrains Mono,monospace">Embedding: [${preview}]</div>` : ''}
        </div>`;
      });
      html += '</div>';
    }
    el.innerHTML = html;
  } catch (e) {
    console.error(e);
  }
}

// ─── Enter Key ────────────────────────────────────────────
function handleQueryKey(e) {
  if (e.key === 'Enter') queryRAG();
}

// ─── Init ─────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  initTabs();
  loadPDFs();
  loadDBInfo();
});
