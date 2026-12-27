// End-to-end loop test for:
//   fixed long prefix P (compiled once)
//   + one large front state block S (128 tokens, independently prefilled)
//   + only S is re-prefilled/replaced on each turn
//   + main query clones persistent base; prompt/answer/thinking are ephemeral
//
// Baseline: same state updates, but each main query uses isolated_query with
// qsa_joint_prefill=true over prefix+state, i.e. re-prefills the whole P+S.
// Thinking is off in both paths to isolate caching/prefill cost; rollout
// answer suffix is never written back to the persistent base.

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
const OUT = args.out ?? path.resolve('experiments/qsa_persistent_state_loop_results.json');
const STATE_CAP = Number(args.state_cap ?? 128);
const PREFIX_CAP = Number(args.prefix_cap ?? 768);
const TURNS = Number(args.turns ?? 4);
const MAX_TOKENS = 220;

let filler = 'Fixed policy reference HARBOR-9. ';
for (let i = 1; i <= 40; i++) {
  filler += `Operational log entry ${String(i).padStart(2, '0')}: routine maintenance check completed on schedule. `;
}
const PREFIX_TEXT = filler.trim();
const STATES = [
  { limit: 400, code: 'T-17' },
  { limit: 650, code: 'T-29' },
  { limit: 720, code: 'T-41' },
  { limit: 810, code: 'T-53' },
  { limit: 900, code: 'T-67' },
  { limit: 980, code: 'T-71' },
].slice(0, TURNS);
const stateText = (s) => `State register: approved transfer limit is ${s.limit} USD. Approval code is ${s.code}. Owner is Treasury.`;
const MESSAGES = [
  { role: 'system', content: 'You are a memory assistant. A fixed shared prefix and one small front state register are attached. Use both. Return strict JSON only.' },
  { role: 'user', content: 'Return strict JSON: {"limit":0,"code":"...","policy_ref":"..."} with the current approved transfer limit, approval code, and fixed policy reference from the attached records.' },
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
  if (r.status < 200 || r.status >= 300 || !b || b.error) throw new Error(`${action} HTTP ${r.status}: ${r.text.slice(0, 1500)}`);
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
function check(raw, expected) {
  const p = parse(raw);
  return { parsed: p, limit: String(p?.limit ?? '').includes(String(expected.limit)), code: norm(p?.code).includes(norm(expected.code)), policy_ref: norm(p?.policy_ref).includes('harbor9') };
}

const out = {
  created_at: new Date().toISOString(),
  kind: 'persistent base: fixed prefix + one front state block; only state block prefill/replace',
  model: MODEL,
  config: { state_capacity: STATE_CAP, prefix_capacity: PREFIX_CAP, turns: TURNS, max_tokens: MAX_TOKENS, thinking: 'off' },
  prefix_text_chars: PREFIX_TEXT.length, states: STATES, paths: {},
};
fs.mkdirSync(path.dirname(OUT), { recursive: true });

async function runPersistent() {
  const ws = `persistent-main-${Date.now().toString(36)}`;
  const rec = out.paths.persistent = { workspace: ws, turns: [], state_updates: [] };
  const c0 = await engine(ws, 'isolated_compile', { qsa_n_ctx: 32768, qsa_n_seq_max: 128, qsa_metadata_only: false,
    qsa_segments: [
      { id: 'state:main', text: stateText(STATES[0]), pos_start: 0, capacity_tokens: STATE_CAP, roles: ['Attending'] },
      { id: 'prefix:fixed', text: PREFIX_TEXT, pos_start: STATE_CAP, capacity_tokens: PREFIX_CAP, roles: ['Attending'] },
    ] });
  const insp0 = await engine(ws, 'isolated_inspect', {});
  rec.initial_compile_ms = c0.elapsed_ms;
  rec.initial_segments = insp0.body.segments.map((s) => ({ id: s.id, pos_start: s.pos_start, pos_end: s.pos_end, capacity: s.capacity_tokens, real_tokens: s.real_tokens, cells: s.cells, generation: s.generation }));
  console.log('persistent initial compile', c0.elapsed_ms, 'ms', JSON.stringify(rec.initial_segments));
  for (let i = 0; i < TURNS; i++) {
    if (i > 0) {
      const u = await engine(ws, 'isolated_compile', { qsa_segments: [{ id: 'state:main', text: stateText(STATES[i]), roles: ['Attending'], replace: true }] });
      const ui = await engine(ws, 'isolated_inspect', {});
      const ss = ui.body.segments.find((s) => s.id === 'state:main');
      rec.state_updates.push({ turn: i, update_ms: u.elapsed_ms, generation: ss.generation, pos_start: ss.pos_start, pos_end: ss.pos_end, cells: ss.cells, views: ui.body.view_count });
      console.log(`persistent turn ${i} state prefill/replace`, u.elapsed_ms, 'ms gen', ss.generation, 'pos', ss.pos_start, ss.pos_end);
    }
    const q = await engine(ws, 'persistent_state_query', { qsa_prefix_id: 'prefix:fixed', qsa_state_id: 'state:main', qsa_target_role: 'Attending', messages: MESSAGES, ...GEN });
    const raw = q.body.choices?.[0]?.message?.content ?? '';
    const ch = check(raw, STATES[i]);
    rec.turns.push({ turn: i, elapsed_ms: q.elapsed_ms, raw, checks: ch, qsa: q.body.qsa, usage: q.body.usage });
    console.log(`persistent turn ${i} query`, q.elapsed_ms, 'ms raw=', raw.slice(0, 250), 'checks=', JSON.stringify(ch));
  }
  rec.passed = rec.turns.every((t, i) => t.checks.limit && t.checks.code && t.checks.policy_ref)
    && rec.turns.slice(1).every((t) => t.qsa?.prefix_reused === true && t.qsa?.state_reinstalled === true)
    && rec.state_updates.every((u) => u.generation === u.turn + 1 && u.cells === STATE_CAP && u.pos_start === 0 && u.pos_end === STATE_CAP);
  try { rec.cleanup = (await engine(ws, 'isolated_release', {})).body; } catch {}
}

async function runBaseline() {
  const ws = `full-recompute-${Date.now().toString(36)}`;
  const rec = out.paths.full_recompute_baseline = { workspace: ws, turns: [], state_updates: [] };
  // State must be actually prefilled for replace; prefix can be metadata-only,
  // because the baseline re-decodes prefix+state jointly for every query.
  const c0 = await engine(ws, 'isolated_compile', { qsa_n_ctx: 32768, qsa_n_seq_max: 128, qsa_metadata_only: false,
    qsa_segments: [{ id: 'state:main', text: stateText(STATES[0]), pos_start: 0, capacity_tokens: STATE_CAP, roles: ['Attending'] }] });
  const c1 = await engine(ws, 'isolated_compile', { qsa_metadata_only: true,
    qsa_segments: [{ id: 'prefix:fixed', text: PREFIX_TEXT, pos_start: STATE_CAP, capacity_tokens: PREFIX_CAP, roles: ['Attending'] }] });
  rec.initial_compile_ms = c0.elapsed_ms + c1.elapsed_ms;
  console.log('baseline initial compile', rec.initial_compile_ms, 'ms');
  for (let i = 0; i < TURNS; i++) {
    if (i > 0) {
      const u = await engine(ws, 'isolated_compile', { qsa_segments: [{ id: 'state:main', text: stateText(STATES[i]), roles: ['Attending'], replace: true }] });
      rec.state_updates.push({ turn: i, update_ms: u.elapsed_ms });
      console.log(`baseline turn ${i} state replace`, u.elapsed_ms, 'ms');
    }
    const q = await engine(ws, 'isolated_query', { qsa_visible_segments: ['prefix:fixed', 'state:main'], qsa_target_role: 'Attending', qsa_joint_prefill: true, messages: MESSAGES, ...GEN });
    const raw = q.body.choices?.[0]?.message?.content ?? '';
    const ch = check(raw, STATES[i]);
    rec.turns.push({ turn: i, elapsed_ms: q.elapsed_ms, raw, checks: ch, qsa: q.body.qsa, usage: q.body.usage });
    console.log(`baseline turn ${i} FULL joint query`, q.elapsed_ms, 'ms raw=', raw.slice(0, 250), 'checks=', JSON.stringify(ch));
  }
  rec.passed = rec.turns.every((t) => t.checks.limit && t.checks.code && t.checks.policy_ref);
  try { rec.cleanup = (await engine(ws, 'isolated_release', {})).body; } catch {}
}

try {
  await runPersistent();
  fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
  await runBaseline();
  const p = out.paths.persistent, b = out.paths.full_recompute_baseline;
  const sum = (arr) => arr.reduce((x, y) => x + (y.elapsed_ms ?? 0), 0);
  // For fair steady-state comparison: initial prefix compile is one-time for persistent;
  // state replace is common to both; query includes full prefix+state prefill for baseline.
  out.summary = {
    persistent_passed: p.passed, baseline_passed: b.passed,
    persistent_initial_compile_ms: p.initial_compile_ms,
    baseline_initial_compile_ms: b.initial_compile_ms,
    persistent_query_ms: p.turns.map((t) => t.elapsed_ms),
    baseline_query_ms: b.turns.map((t) => t.elapsed_ms),
    persistent_state_update_ms: p.state_updates.map((u) => u.update_ms),
    baseline_state_update_ms: b.state_updates.map((u) => u.update_ms),
    persistent_query_total_ms: sum(p.turns), baseline_query_total_ms: sum(b.turns),
    query_speedup_total: sum(b.turns) / Math.max(1, sum(p.turns)),
    persistent_prefix_reused_turns: p.turns.filter((t) => t.qsa?.prefix_reused).length,
    persistent_initial_state_prefill_tokens: STATE_CAP,
    baseline_prefill_view_cells_per_turn: b.turns.map((t) => t.qsa?.view_cells),
    persistent_state_update_only_each_turn: true,
    note: 'Both paths update state segment with the same actual replace prefill (128 tokens). Baseline main query jointly re-prefills prefix+state (view_cells≈896) every turn; persistent path keeps prefix cells and state-replaces only 128 cells.',
  };
  fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
  console.log('SUMMARY', JSON.stringify(out.summary));
} catch (e) {
  out.error = String(e?.stack ?? e);
  fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
  console.error('PERSISTENT_LOOP_ERROR', e);
  process.exitCode = 1;
}
