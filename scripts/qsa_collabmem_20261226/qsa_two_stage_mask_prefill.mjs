// Two-stage QSA-isolated sequential prefill (the "mask previous block during
// next block's prefill, then restore/unmask and ask" protocol):
//   block A: decoded first in the view sequence (QSA+GDN see it)
//   block B: decoded next while A's QSA KV/indexer cells are hidden; B's QSA
//            attention cannot see A.  GDN remains continuous in the view
//            sequence (hybrid GDN cannot be block-hidden).
//   after all visible blocks: restore A's cells, decode the question prompt
//            from qpos after the last block (via the normal isolated_query
//            view clone), and ask.
// This is the existing `isolated_query` view builder with
// qsa_joint_prefill=false; unlike the failed qd_share assembly, state blocks
// are replayed in one view sequence and GDN is continuous.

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
const OUT = args.out ?? path.resolve('experiments/qsa_two_stage_mask_prefill_results.json');
const CAP = 24, MAX_TOKENS = 300;
const BLOCKS = [
  { id: 'state:a', text: 'The stored value is amber.' },
  { id: 'state:b', text: 'The stored value is BRAVO-52.' },
  { id: 'state:c', text: 'The stored value is NightDesk.' },
];
const UPD_B = 'The stored value is COBALT-77.';

function postJson(obj, timeoutMs = 300000) {
  return new Promise((resolve, reject) => {
    const u = new URL(ENDPOINT);
    const data = Buffer.from(JSON.stringify(obj));
    const req = http.request({
      hostname: u.hostname, port: u.port || 80, path: u.pathname + u.search, method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Content-Length': data.length },
    }, (res) => {
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () => resolve({ status: res.statusCode, text: Buffer.concat(chunks).toString('utf8') }));
    });
    req.setTimeout(timeoutMs, () => req.destroy(new Error(`http timeout ${timeoutMs}`)));
    req.on('error', reject);
    req.end(data);
  });
}
async function engine(workspace, action, extra = {}) {
  const started = Date.now();
  const res = await postJson({ model: MODEL, stream: false, qsa_action: action, qsa_session_id: workspace, ...extra });
  let body = null; try { body = JSON.parse(res.text); } catch {}
  if (res.status < 200 || res.status >= 300 || !body || body.error) throw new Error(`${action} HTTP ${res.status}: ${res.text.slice(0, 1400)}`);
  return { body, elapsed_ms: Date.now() - started };
}
function parseJsonObject(raw) {
  if (!raw) return null;
  const c = [raw.trim(), (raw.match(/```(?:json)?\s*([\s\S]*?)```/i) ?? [])[1]];
  const a = raw.indexOf('{'), b = raw.lastIndexOf('}');
  if (a >= 0 && b > a) c.push(raw.slice(a, b + 1));
  for (const s of c) if (s) { try { const v = JSON.parse(s); if (v && typeof v === 'object' && !Array.isArray(v)) return v; } catch {} }
  return null;
}
function norm(s) { return String(s ?? '').toLowerCase().replace(/[\s_\-`*"'():;,.!?]/g, ''); }

const msg2 = [
  { role: 'system', content: 'You are a memory assistant. Two small state blocks are attached in the order first, second. Return strict JSON only.' },
  { role: 'user', content: 'Return strict JSON: {"first":"...","second":"..."} with the exact stored value of the first and second attached state blocks.' },
];
const msg3 = [
  { role: 'system', content: 'You are a memory assistant. Three small state blocks are attached in order first, second, third. Return strict JSON only.' },
  { role: 'user', content: 'Return strict JSON: {"first":"...","second":"...","third":"..."} with the exact stored value of each attached state block.' },
];
const gen = { qsa_enable_thinking: false, qsa_reasoning_effort: 'off', temperature: 0, top_k: 1, top_p: 1, seed: 1234, max_tokens: MAX_TOKENS };

const out = { created_at: new Date().toISOString(), kind: 'two-stage QSA mask/unmask sequential view + query', model: MODEL, config: { capacity: CAP, max_tokens: MAX_TOKENS, thinking: 'off' }, cases: {} };
fs.mkdirSync(path.dirname(OUT), { recursive: true });
try {
  // Case 1: exactly two state blocks, A prefilled alone, B prefilled with A hidden, then A restored and ask.
  {
    const ws = `twostage2-${Date.now().toString(36)}`;
    const rec = out.cases.two_blocks = { workspace: ws };
    const comp = await engine(ws, 'isolated_compile', {
      qsa_n_ctx: 32768, qsa_n_seq_max: 128, qsa_metadata_only: true,
      qsa_segments: BLOCKS.slice(0, 2).map((b, i) => ({ id: b.id, text: b.text, pos_start: i * CAP, capacity_tokens: CAP, roles: ['Attending'] })),
    });
    rec.compile = { ms: comp.elapsed_ms, segments: comp.body.segments?.length, next_pos: comp.body.next_pos };
    const q = await engine(ws, 'isolated_query', {
      qsa_visible_segments: ['state:a', 'state:b'], qsa_target_role: 'Attending', qsa_joint_prefill: false,
      messages: msg2, ...gen,
    });
    const raw = q.body.choices?.[0]?.message?.content ?? ''; const p = parseJsonObject(raw);
    rec.query = { ms: q.elapsed_ms, raw, parsed: p, qsa: q.body.qsa, usage: q.body.usage };
    rec.checks = { first_amber: norm(p?.first).includes('amber'), second_bravo: norm(p?.second).includes('bravo52'), finish_stop: q.body.qsa?.finish_reason === 'stop' };
    rec.passed = Object.values(rec.checks).every(Boolean);
    console.log('two blocks:', q.elapsed_ms, 'ms', JSON.stringify(rec.checks), 'mode', q.body.qsa?.view_prefill_mode, 'raw', raw);
    try { rec.cleanup = (await engine(ws, 'isolated_release', {})).body; } catch {}
  }
  // Case 2: three blocks; each next block prefilled with previous QSA cells hidden, then all restored and asked.
  {
    const ws = `twostage3-${Date.now().toString(36)}`;
    const rec = out.cases.three_blocks = { workspace: ws };
    const comp = await engine(ws, 'isolated_compile', {
      qsa_n_ctx: 32768, qsa_n_seq_max: 128, qsa_metadata_only: true,
      qsa_segments: BLOCKS.map((b, i) => ({ id: b.id, text: b.text, pos_start: i * CAP, capacity_tokens: CAP, roles: ['Attending'] })),
    });
    rec.compile = { ms: comp.elapsed_ms, segments: comp.body.segments?.length, next_pos: comp.body.next_pos };
    const q = await engine(ws, 'isolated_query', {
      qsa_visible_segments: BLOCKS.map((b) => b.id), qsa_target_role: 'Attending', qsa_joint_prefill: false,
      messages: msg3, ...gen,
    });
    const raw = q.body.choices?.[0]?.message?.content ?? ''; const p = parseJsonObject(raw);
    rec.query = { ms: q.elapsed_ms, raw, parsed: p, qsa: q.body.qsa, usage: q.body.usage };
    rec.checks = { first_amber: norm(p?.first).includes('amber'), second_bravo: norm(p?.second).includes('bravo52'), third_nightdesk: norm(p?.third).includes('nightdesk'), finish_stop: q.body.qsa?.finish_reason === 'stop' };
    rec.passed = Object.values(rec.checks).every(Boolean);
    console.log('three blocks (masked sequential view):', q.elapsed_ms, 'ms', JSON.stringify(rec.checks), 'mode', q.body.qsa?.view_prefill_mode, 'raw', raw);
    try { rec.cleanup = (await engine(ws, 'isolated_release', {})).body; } catch {}
  }
  // Case 3: replace B in a 3-block workspace (metadata register), invalidate view, ask again.
  {
    const ws = `twostage3u-${Date.now().toString(36)}`;
    const rec = out.cases.three_blocks_after_replace_b = { workspace: ws };
    await engine(ws, 'isolated_compile', { qsa_n_ctx: 32768, qsa_n_seq_max: 128, qsa_metadata_only: true, qsa_segments: BLOCKS.map((b, i) => ({ id: b.id, text: b.text, pos_start: i * CAP, capacity_tokens: CAP, roles: ['Attending'] })) });
    await engine(ws, 'isolated_query', { qsa_visible_segments: BLOCKS.map((b) => b.id), qsa_target_role: 'Attending', qsa_joint_prefill: false, messages: msg3, ...gen });
    const rep = await engine(ws, 'isolated_compile', { qsa_metadata_only: true, qsa_segments: [{ id: 'state:b', text: UPD_B, roles: ['Attending'], replace: true }] });
    const insp = await engine(ws, 'isolated_inspect', {});
    rec.replace = { ms: rep.elapsed_ms, hole: insp.body.segments.find((s) => s.id === 'state:b'), view_count: insp.body.view_count };
    const q = await engine(ws, 'isolated_query', { qsa_visible_segments: BLOCKS.map((b) => b.id), qsa_target_role: 'Attending', qsa_joint_prefill: false, messages: msg3, ...gen });
    const raw = q.body.choices?.[0]?.message?.content ?? ''; const p = parseJsonObject(raw);
    rec.query = { ms: q.elapsed_ms, raw, parsed: p, qsa: q.body.qsa, usage: q.body.usage };
    rec.checks = { first_amber: norm(p?.first).includes('amber'), second_cobalt: norm(p?.second).includes('cobalt77'), third_nightdesk: norm(p?.third).includes('nightdesk'), finish_stop: q.body.qsa?.finish_reason === 'stop' };
    rec.passed = Object.values(rec.checks).every(Boolean);
    console.log('three blocks after B replace:', q.elapsed_ms, 'ms', JSON.stringify(rec.checks), 'gen', rec.replace.hole?.generation, 'pos', rec.replace.hole?.pos_start, rec.replace.hole?.pos_end, 'raw', raw);
    try { rec.cleanup = (await engine(ws, 'isolated_release', {})).body; } catch {}
  }
  out.summary = Object.fromEntries(Object.entries(out.cases).map(([k, v]) => [k, { passed: v.passed, checks: v.checks }]));
  out.passed = Object.values(out.cases).every((c) => c.passed);
  fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
  console.log('SUMMARY', JSON.stringify(out.summary), 'PASSED', out.passed);
  if (!out.passed) process.exitCode = 1;
} catch (e) {
  out.error = String(e?.stack ?? e);
  fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
  console.error('TWOSTAGE_ERROR', e);
  process.exitCode = 1;
}
