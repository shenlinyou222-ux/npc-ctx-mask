// Larger single state block: independently prefill one fixed front slot, then
// update ONLY that block (real isolated prefill/replace) and let the main
// query read it.  Sweep capacities 128/256/512 tokens.  The block is the
// only attached state; no multi-block QSA assembly is attempted here.
//
// Measured per capacity:
//   - actual isolated prefill time for the block (initial + one update)
//   - cells/capacity/positions and generation after replace
//   - main-query accuracy before and after update (single-block assembly)
// No full-prefix re-prefill is performed; this is the "only update one larger
// state block" path.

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
const OUT = args.out ?? path.resolve('experiments/qsa_large_single_block_state_results.json');
const CAPS = args.caps ? String(args.caps).split(',').map(Number) : [128, 256, 512];
const MAX_TOKENS = 220;
const INITIAL = 'State register: approved transfer limit is 400 USD. Approval code is T-17. Owner is Treasury.';
const UPDATED = 'State register: approved transfer limit is 650 USD. Approval code is T-29. Owner is Treasury.';
const PROMPT = [
  { role: 'system', content: 'You are a memory assistant. A state register is attached as one independently prefilled QSA block. Use only the attached state block. Return strict JSON only.' },
  { role: 'user', content: 'What are the current approved transfer limit and approval code in the state register? Return strict JSON: {"limit":0,"code":"..."}.' },
];
const GEN = { qsa_enable_thinking: false, qsa_reasoning_effort: 'off', temperature: 0, top_k: 1, top_p: 1, seed: 1234, max_tokens: MAX_TOKENS };

function postJson(obj, timeoutMs = 600000) {
  return new Promise((resolve, reject) => {
    const u = new URL(ENDPOINT), data = Buffer.from(JSON.stringify(obj));
    const req = http.request({ hostname: u.hostname, port: u.port || 80, path: u.pathname + u.search, method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Content-Length': data.length } }, (res) => {
      const ch = []; res.on('data', (c) => ch.push(c));
      res.on('end', () => resolve({ status: res.statusCode, text: Buffer.concat(ch).toString('utf8') }));
    });
    req.setTimeout(timeoutMs, () => req.destroy(new Error(`timeout ${timeoutMs}ms`)));
    req.on('error', reject); req.end(data);
  });
}
async function engine(ws, action, extra = {}) {
  const t = Date.now();
  const r = await postJson({ model: MODEL, stream: false, qsa_action: action, qsa_session_id: ws, ...extra });
  let b = null; try { b = JSON.parse(r.text); } catch {}
  if (r.status < 200 || r.status >= 300 || !b || b.error) throw new Error(`${action} HTTP ${r.status}: ${r.text.slice(0, 1400)}`);
  return { body: b, elapsed_ms: Date.now() - t };
}
function parse(raw) {
  if (!raw) return null;
  const cands = [raw.trim(), (raw.match(/```(?:json)?\s*([\s\S]*?)```/i) ?? [])[1]];
  const a = raw.indexOf('{'), b = raw.lastIndexOf('}');
  if (a >= 0 && b > a) cands.push(raw.slice(a, b + 1));
  for (const c of cands) if (c) { try { const v = JSON.parse(c); if (v && typeof v === 'object' && !Array.isArray(v)) return v; } catch {} }
  return null;
}
const norm = (s) => String(s ?? '').toLowerCase().replace(/[\s_\-`*"'():;,.!?]/g, '');
const check = (p, expectedLimit, expectedCode) => ({
  parsed: p,
  limit: String(p?.limit ?? '').includes(String(expectedLimit)),
  code: norm(p?.code).includes(norm(expectedCode)),
});

const out = { created_at: new Date().toISOString(), kind: 'large single state block: independent prefill + only-block update + main read',
  model: MODEL, initial_text: INITIAL, updated_text: UPDATED, config: { capacities: CAPS, max_tokens: MAX_TOKENS, thinking: 'off' }, cases: {} };
fs.mkdirSync(path.dirname(OUT), { recursive: true });
for (const cap of CAPS) {
  const ws = `bigslot-${cap}-${Date.now().toString(36)}`;
  const rec = { workspace: ws, capacity: cap, queries: [], timing: {} }; out.cases[String(cap)] = rec;
  try {
    // 1) Real independent prefill of the one initial state block at pos 0.
    const c0 = await engine(ws, 'isolated_compile', { qsa_n_ctx: 32768, qsa_n_seq_max: 128,
      qsa_segments: [{ id: 'state:main', text: INITIAL, pos_start: 0, capacity_tokens: cap, roles: ['Attending'] }] });
    const insp0 = await engine(ws, 'isolated_inspect', {});
    const s0 = insp0.body.segments.find((s) => s.id === 'state:main');
    rec.initial = { compile_ms: c0.elapsed_ms, segment: s0, source_cells: s0.cells, next_pos: insp0.body.next_pos };
    console.log(`\n=== capacity ${cap} === initial compile ${c0.elapsed_ms}ms; real_tokens=${s0.real_tokens}; cells=${s0.cells}; pos=${s0.pos_start}..${s0.pos_end}`);
    const q0 = await engine(ws, 'isolated_assemble_query', { qsa_visible_segments: ['state:main'], qsa_target_role: 'Attending', messages: PROMPT, ...GEN });
    const raw0 = q0.body.choices?.[0]?.message?.content ?? ''; const p0 = parse(raw0);
    rec.queries.push({ phase: 'initial', ms: q0.elapsed_ms, raw: raw0, checks: check(p0, 400, 'T-17'), qsa: q0.body.qsa, usage: q0.body.usage });
    console.log(`initial query ${q0.elapsed_ms}ms -> ${raw0}`);

    // 2) Only this one block is re-prefilled and replaced in place.
    const rep = await engine(ws, 'isolated_compile', { qsa_segments: [{ id: 'state:main', text: UPDATED, roles: ['Attending'], replace: true }] });
    const insp1 = await engine(ws, 'isolated_inspect', {});
    const s1 = insp1.body.segments.find((s) => s.id === 'state:main');
    rec.update = { compile_ms: rep.elapsed_ms, segment: s1, source_cells: s1.cells, views: insp1.body.view_count };
    console.log(`update compile ${rep.elapsed_ms}ms; gen=${s1.generation}; real_tokens=${s1.real_tokens}; cells=${s1.cells}; pos=${s1.pos_start}..${s1.pos_end}; views=${insp1.body.view_count}`);
    const q1 = await engine(ws, 'isolated_assemble_query', { qsa_visible_segments: ['state:main'], qsa_target_role: 'Attending', messages: PROMPT, ...GEN });
    const raw1 = q1.body.choices?.[0]?.message?.content ?? ''; const p1 = parse(raw1);
    rec.queries.push({ phase: 'after_update', ms: q1.elapsed_ms, raw: raw1, checks: check(p1, 650, 'T-29'), qsa: q1.body.qsa, usage: q1.body.usage });
    console.log(`updated query ${q1.elapsed_ms}ms -> ${raw1}`);

    rec.passed = rec.queries[0].checks.limit && rec.queries[0].checks.code
      && rec.queries[1].checks.limit && rec.queries[1].checks.code
      && s0.cells === cap && s1.cells === cap
      && s1.generation === 2 && s1.pos_start === s0.pos_start && s1.pos_end === s0.pos_end
      && insp1.body.view_count === 0;
    rec.timing.prefill_tokens_initial_block = cap;
    rec.timing.prefill_tokens_update_block = cap;
    const rel = await engine(ws, 'isolated_release', {}); rec.cleanup = rel.body;
  } catch (e) {
    rec.error = String(e?.stack ?? e);
    try { const rel = await engine(ws, 'isolated_release', {}); rec.cleanup = rel.body; } catch {}
    console.error(`ERROR capacity ${cap}:`, e);
  }
  fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
}
out.summary = Object.fromEntries(Object.entries(out.cases).map(([cap, r]) => [cap, { passed: r.passed, initial_raw: r.queries?.[0]?.raw, updated_raw: r.queries?.[1]?.raw, update_ms: r.update?.compile_ms }]));
out.passed = Object.values(out.cases).every((c) => c.passed);
fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
console.log('\nSUMMARY', JSON.stringify(out.summary), 'PASSED', out.passed);
if (!out.passed) process.exitCode = 1;
