// Long-distance probe: state block sits at positions 0..128 and is written
// ONCE; a long fixed prefix of capacity 512/1024/2048 tokens follows it;
// prompt starts at qpos=128+L.  No state update occurs near the query.
// For each distance, compare with-state vs same-extent dummy state using
// state_influence_probe (teacher-forced next-token distributions).
// Two prompts: (a) tool result referenced at start then generic handoff,
// (b) weather question not needing any state (control).

import fs from 'node:fs'; import path from 'node:path'; import http from 'node:http';
const args = Object.fromEntries(process.argv.slice(2).map((x) => { const b = x.startsWith('--') ? x.slice(2) : x; const i = b.indexOf('='); return i < 0 ? [b, true] : [b.slice(0, i), b.slice(i + 1)]; }));
const ENDPOINT = args.endpoint ?? 'http://127.0.0.1:8081/v1/chat/completions', MODEL = args.model ?? 'qwen4-35b-a3b';
const OUT = args.out ?? path.resolve('experiments/qsa_state_influence_longdistance_results.json');
const DISTANCES = args.distances ? String(args.distances).split(',').map(Number) : [512, 1024, 2048];
const STEPS = Number(args.steps ?? 24), STATE_CAP = 128;
const STATE_TEXT = 'Tool result: the deployment version is V-7.4 and the canary status is green.';
const EPISODES = [
  { id: 'tool_result_then_handoff_v1', group: 'brief_state', user: 'First state the tool result deployment version and canary status in one short sentence. Then write a general incident handoff note for the next shift about routine monitoring and documentation. Do not mention the tool result again.' },
  { id: 'control_state_not_needed', group: 'control_unused', user: 'Write a short general update about the weather and team morale. Do not mention any tool results.' },
];
const SYS = 'You are an executing agent. The fixed prefix and one front state register are attached as cached blocks. Follow the user instruction.';
function makePrefix(cap) { let s = 'Fixed shared policy P: follow standard monitoring, documentation, and handoff procedures. '; const n = Math.max(8, Math.floor(cap / 16)); for (let i = 1; i <= n; i++) s += `Routine log ${i}: standard checks were completed and documented. `; return s.trim(); }
function postJson(obj, timeoutMs = 900000) { return new Promise((resolve, reject) => { const u = new URL(ENDPOINT), data = Buffer.from(JSON.stringify(obj)); const req = http.request({ hostname: u.hostname, port: u.port || 80, path: u.pathname + u.search, method: 'POST', headers: { 'Content-Type': 'application/json', 'Content-Length': data.length } }, (res) => { const ch = []; res.on('data', (c) => ch.push(c)); res.on('end', () => resolve({ status: res.statusCode, text: Buffer.concat(ch).toString('utf8') })); }); req.setTimeout(timeoutMs, () => req.destroy(new Error(`timeout ${timeoutMs}`))); req.on('error', reject); req.end(data); }); }
async function engine(ws, action, extra = {}) { const t = Date.now(); const r = await postJson({ model: MODEL, stream: false, qsa_action: action, qsa_session_id: ws, ...extra }); let b = null; try { b = JSON.parse(r.text); } catch {} if (r.status < 200 || r.status >= 300 || !b || b.error) throw new Error(`${action} HTTP ${r.status}: ${r.text.slice(0, 1600)}`); return { body: b, elapsed_ms: Date.now() - t }; }
const out = { created_at: new Date().toISOString(), kind: 'long-distance causal influence of a front state block written once', model: MODEL, config: { distances: DISTANCES, steps: STEPS, state_capacity: STATE_CAP, state_text: STATE_TEXT, note: 'state block is at 0..128; prefix capacity L follows; prompt at qpos=128+L; state not updated near query' }, distances: {} };
fs.mkdirSync(path.dirname(OUT), { recursive: true });
const dummyWs = `longdist-dummy-${Date.now().toString(36)}`;
out.dummy_workspace = dummyWs;
try {
  const cd = await engine(dummyWs, 'isolated_compile', { qsa_n_ctx: 32768, qsa_n_seq_max: 128, qsa_metadata_only: false, qsa_segments: [{ id: 'state:dummy', text: 'State register: no active tool result. No current parameter value. No specialist conclusion. No access code.', pos_start: 0, capacity_tokens: STATE_CAP, roles: ['Attending'] }] });
  out.dummy_compile_ms = cd.elapsed_ms;
  for (const L of DISTANCES) {
    const ws = `longdist-${L}-${Date.now().toString(36)}`; const rec = { distance_L: L, workspace: ws, episodes: {} }; out.distances[String(L)] = rec;
    try {
      const prefixText = makePrefix(L);
      const cu = await engine(ws, 'isolated_compile', { qsa_n_ctx: 32768, qsa_n_seq_max: 128, qsa_metadata_only: false, qsa_segments: [
        { id: 'state:probe', text: STATE_TEXT, pos_start: 0, capacity_tokens: STATE_CAP, roles: ['Attending'] },
        { id: 'prefix:fixed', text: prefixText, pos_start: STATE_CAP, capacity_tokens: L, roles: ['Attending'] },
      ] });
      rec.initial_compile_ms = cu.elapsed_ms;
      const insp = await engine(ws, 'isolated_inspect', {});
      rec.layout = insp.body.segments.map((s) => ({ id: s.id, pos_start: s.pos_start, pos_end: s.pos_end, capacity: s.capacity_tokens, real_tokens: s.real_tokens, cells: s.cells }));
      // Sync once, then run both probes on the same unchanged state/base.
      const warm = await engine(ws, 'persistent_state_query', { qsa_prefix_id: 'prefix:fixed', qsa_state_id: 'state:probe', qsa_target_role: 'Attending', messages: [{ role: 'system', content: 'Memory sync.' }, { role: 'user', content: 'Reply with OK.' }], qsa_enable_thinking: false, qsa_reasoning_effort: 'off', temperature: 0, top_k: 1, top_p: 1, seed: 1, max_tokens: 4 });
      rec.sync_query_ms = warm.elapsed_ms;
      for (const ep of EPISODES) {
        const probe = await engine(ws, 'state_influence_probe', { qsa_prefix_id: 'prefix:fixed', qsa_state_id: 'state:probe', qsa_target_role: 'Attending', qsa_dummy_workspace: dummyWs, qsa_dummy_state_id: 'state:dummy', messages: [{ role: 'system', content: SYS }, { role: 'user', content: ep.user }], qsa_probe_steps: STEPS, qsa_enable_thinking: false, qsa_reasoning_effort: 'off' });
        const q = probe.body.qsa; const tvd = q.steps.map((s) => s.tvd); const sum = (a, b) => a + b; const first5 = tvd.slice(0, 5), after5 = tvd.slice(5);
        rec.episodes[ep.id] = { group: ep.group, probe_ms: probe.elapsed_ms, n_steps: q.n_steps, peak_tvd: q.peak_tvd, mean_tvd: q.mean_tvd, mean_first5_tvd: first5.length ? first5.reduce(sum, 0) / first5.length : 0, mean_after5_tvd: after5.length ? after5.reduce(sum, 0) / after5.length : 0, steps_tvd_ge_0_05: tvd.filter((x) => x >= 0.05).length, last_step_tvd_ge_0_01: tvd.reduce((last, x, i) => (x >= 0.01 ? i : last), -1), top1_agree_count: q.top1_agree_count, generated_text: q.generated_text, tvd };
        console.log(`L=${L} ${ep.id} probe=${probe.elapsed_ms}ms peak=${q.peak_tvd.toFixed(3)} mean=${q.mean_tvd.toFixed(3)} after5=${(after5.length ? after5.reduce(sum, 0) / after5.length : 0).toFixed(3)} >=.05=${tvd.filter((x) => x >= 0.05).length}/${q.n_steps}`);
        console.log('tvd:', tvd.map((x) => x.toFixed(3)).join(' '));
      }
      rec.passed = true;
      try { rec.cleanup = (await engine(ws, 'isolated_release', {})).body; } catch {}
    } catch (e) { rec.error = String(e?.stack ?? e); console.error('DIST_ERROR', L, e); try { rec.cleanup = (await engine(ws, 'isolated_release', {})).body; } catch {} }
    fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
  }
  const summary = {};
  for (const [L, rec] of Object.entries(out.distances)) for (const [id, e] of Object.entries(rec.episodes ?? {})) { summary[L] ??= {}; summary[L][id] = { mean_tvd: e.mean_tvd, mean_after5_tvd: e.mean_after5_tvd, peak_tvd: e.peak_tvd, steps_ge_0_05: e.steps_tvd_ge_0_05, last_gt_0_01: e.last_step_tvd_ge_0_01 }; }
  out.summary = summary;
  try { out.dummy_cleanup = (await engine(dummyWs, 'isolated_release', {})).body; } catch {}
  fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n'); console.log('SUMMARY', JSON.stringify(summary));
} catch (e) { out.error = String(e?.stack ?? e); try { out.dummy_cleanup = (await engine(dummyWs, 'isolated_release', {})).body; } catch {} fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n'); console.error('LONGDIST_ERROR', e); process.exitCode = 1; }
