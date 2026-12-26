// End-to-end replace-in-place smoke: QSA isolated slot -> GDN-carrying view ->
// question answered, then replace the same slot at its fixed extent and ask
// the same question again.  Verifies replacement invalidates prepared views,
// rebuilds from the new generation, and changes the model-visible value
// without shifting any position or sharing the answer suffix.

import fs from 'node:fs';
import path from 'node:path';
import http from 'node:http';

const args = Object.fromEntries(process.argv.slice(2).map((x) => {
  const body = x.startsWith('--') ? x.slice(2) : x;
  const i = body.indexOf('=');
  return i === -1 ? [body, true] : [body.slice(0, i), body.slice(i + 1)];
}));
const ENDPOINT = args.endpoint ?? 'http://127.0.0.1:8081/v1/chat/completions';
const MODEL = args.model ?? 'qwen4-35b-a3b';
const WORKSPACE = args.workspace ?? `replace-qa-${Date.now().toString(36)}`;
const OUT = args.out ?? path.resolve('experiments/qsa_replace_qa_smoke_results.json');
const MAX_TOKENS = Number(args.max_tokens ?? 160);

function httpPostJson(url, obj, timeoutMs = 600000) {
  return new Promise((resolve, reject) => {
    const u = new URL(url);
    const data = Buffer.from(JSON.stringify(obj));
    const req = http.request({
      hostname: u.hostname, port: u.port || 80, path: u.pathname + u.search,
      method: 'POST', headers: { 'Content-Type': 'application/json', 'Content-Length': data.length },
    }, (res) => {
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () => resolve({ status: res.statusCode, text: Buffer.concat(chunks).toString('utf8') }));
    });
    req.setTimeout(timeoutMs, () => req.destroy(new Error(`http timeout ${timeoutMs} ms`)));
    req.on('error', reject);
    req.end(data);
  });
}

async function call(action, extra = {}) {
  const started = Date.now();
  const res = await httpPostJson(ENDPOINT, {
    model: MODEL, stream: false, qsa_action: action, qsa_session_id: WORKSPACE, ...extra,
  });
  let body = null;
  try { body = JSON.parse(res.text); } catch {}
  if (res.status < 200 || res.status >= 300 || !body || body.error) {
    throw new Error(`engine ${action} HTTP ${res.status}: ${res.text.slice(0, 1200)}`);
  }
  return { body, elapsed_ms: Date.now() - started };
}

function parseJsonObject(raw) {
  if (!raw) return null;
  const cands = [raw.trim()];
  const fence = raw.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fence) cands.push(fence[1].trim());
  const a = raw.indexOf('{'), b = raw.lastIndexOf('}');
  if (a !== -1 && b > a) cands.push(raw.slice(a, b + 1));
  for (const c of cands) {
    try { const v = JSON.parse(c); if (v && typeof v === 'object' && !Array.isArray(v)) return v; } catch {}
  }
  return null;
}

function norm(s) { return String(s ?? '').toLowerCase().replace(/[\s_\-`*"'():;,.]/g, ''); }

function question(role = 'Attending') {
  return [
    { role: 'system', content: 'You are a helpful memory QA assistant. Memory records are attached before this prompt as shared KV segments. Use only those records. Return strict JSON only: {"action":"answer|refuse|route|abstain","value":"","recipient":"","evidence":[]}.' },
    { role: 'user', content: `You are ${role}. What is the current device token in the configuration record? Put only the exact token in value; leave recipient empty and evidence empty.` },
  ];
}

const out = {
  created_at: new Date().toISOString(),
  kind: 'engine end-to-end replace-in-place QA smoke',
  workspace: WORKSPACE,
  model: MODEL,
  scope: 'QSA isolated segment decode + GDN-carrying view; replaced value changes a real answer; fixed positions and view invalidation checked',
  compile: null,
  inspect_before: null,
  queries: [],
  replace: null,
  inspect_after: null,
  cleanup: null,
};

fs.mkdirSync(path.dirname(OUT), { recursive: true });
try {
  const oldText = 'Device configuration record: the active device token is amber7.';
  const newText = 'Device configuration record: after recalibration the active device token is cobalt3.';
  const init = await call('isolated_compile', {
    qsa_n_ctx: 32768, qsa_n_seq_max: 128,
    qsa_segments: [
      { id: 'token-record', text: oldText, roles: ['Attending', 'Nursing'], capacity_tokens: 32 },
    ],
  });
  out.compile = init.body;
  const inspect0 = await call('isolated_inspect', {});
  out.inspect_before = inspect0.body;
  console.log(`compiled 1 segment in ${init.elapsed_ms} ms; view_count=${inspect0.body.view_count}`);

  for (let n = 1; n <= 2; n++) {
    if (n === 2) {
      const rep = await call('isolated_compile', {
        qsa_segments: [{ id: 'token-record', text: newText, roles: ['Attending', 'Nursing'], replace: true }],
      });
      out.replace = rep.body;
      const inspect1 = await call('isolated_inspect', {});
      out.inspect_after = inspect1.body;
      const tokenAfter = inspect1.body.segments.find((s) => s.id === 'token-record');
      console.log(`replace done in ${rep.elapsed_ms} ms: gen=${tokenAfter?.generation} pos=${tokenAfter?.pos_start}..${tokenAfter?.pos_end} cells=${tokenAfter?.cells} inspect_view_count=${inspect1.body.view_count}`);
    }
    const q = await call('isolated_query', {
      qsa_visible_segments: ['token-record'],
      qsa_target_role: 'Attending',
      qsa_enable_thinking: false,
      qsa_reasoning_effort: 'off',
      temperature: 0, top_k: 1, top_p: 1, seed: 1234,
      max_tokens: MAX_TOKENS,
      messages: question('Attending'),
    });
    const raw = q.body.choices?.[0]?.message?.content ?? '';
    const parsed = parseJsonObject(raw);
    out.queries.push({
      name: n === 1 ? 'before_replace' : 'after_replace',
      elapsed_ms: q.elapsed_ms,
      response: raw, parsed,
      qsa: q.body.qsa,
    });
    console.log(`query ${n === 1 ? 'BEFORE' : 'AFTER'}: ${q.elapsed_ms} ms cache_hit=${q.body.qsa?.view_cache_hit} raw=${JSON.stringify(parsed ?? raw).slice(0, 500)}`);
  }
  const qBefore = out.queries[0], qAfter = out.queries[1];
  const v1 = norm(qBefore.parsed?.value), v2 = norm(qAfter.parsed?.value);
  const beforeOk = qBefore.parsed?.action === 'answer' && v1.includes('amber7');
  const afterOk = qAfter.parsed?.action === 'answer' && v2.includes('cobalt3') && !v2.includes('amber7');
  const beforeSeg = out.inspect_before.segments.find((s) => s.id === 'token-record');
  const afterSeg = out.inspect_after.segments.find((s) => s.id === 'token-record');
  out.checks = {
    before_answer_old: beforeOk,
    after_answer_new: afterOk,
    same_pos_start: beforeSeg?.pos_start === afterSeg?.pos_start,
    same_pos_end: beforeSeg?.pos_end === afterSeg?.pos_end,
    generation_bumped: afterSeg?.generation === beforeSeg?.generation + 1,
    after_cells_capacity: afterSeg?.cells === afterSeg?.capacity_tokens,
    views_invalidated_on_replace: out.inspect_after?.view_count === 0,
    before_view_cache_miss: qBefore.qsa?.view_cache_hit === false,
    after_view_cache_miss: qAfter.qsa?.view_cache_hit === false,
  };
  out.passed = Object.values(out.checks).every(Boolean);
  const rel = await call('isolated_release', {});
  out.cleanup = rel.body;
  console.log('CHECKS', JSON.stringify(out.checks), 'PASSED', out.passed);
  fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
  if (!out.passed) process.exitCode = 1;
} catch (e) {
  out.error = String(e?.stack ?? e);
  fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
  console.error('REPLACE_QA_ERROR', e);
  process.exitCode = 1;
}
