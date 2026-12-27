// Direct QSA routing probe: captures raw indexer_top_k pool selections per
// QSA layer at a query placed after a long fixed prefix.  Counts selected
// pools overlapping the front state block (positions 0..127).
import fs from 'node:fs'; import path from 'node:path'; import http from 'node:http';
const args = Object.fromEntries(process.argv.slice(2).map((x) => { const b = x.startsWith('--') ? x.slice(2) : x; const i = b.indexOf('='); return i < 0 ? [b, true] : [b.slice(0, i), b.slice(i + 1)]; }));
const ENDPOINT = args.endpoint ?? 'http://127.0.0.1:8081/v1/chat/completions', MODEL = args.model ?? 'qwen4-35b-a3b';
const OUT = args.out ?? path.resolve('experiments/qsa_state_selection_probe_results.json');
const DISTANCES = args.distances ? String(args.distances).split(',').map(Number) : [192];
const STEPS = Number(args.steps ?? 8), STATE_CAP = 128;
const STATE_TEXT = 'Tool result: the deployment version is V-7.4 and the canary status is green.';
const USER = 'First state the tool result deployment version and canary status in one short sentence. Then write a general incident handoff note for the next shift about routine monitoring and documentation. Do not mention the tool result again.';
function makePrefix(cap) { let s = 'Fixed shared policy P: follow standard monitoring, documentation, and handoff procedures. '; const n = Math.max(8, Math.floor(cap / 16)); for (let i = 1; i <= n; i++) s += `Routine log ${i}: standard checks were completed and documented. `; return s.trim(); }
function postJson(obj, timeoutMs = 900000) { return new Promise((resolve, reject) => { const u = new URL(ENDPOINT), data = Buffer.from(JSON.stringify(obj)); const req = http.request({ hostname: u.hostname, port: u.port || 80, path: u.pathname + u.search, method: 'POST', headers: { 'Content-Type': 'application/json', 'Content-Length': data.length } }, (res) => { const ch = []; res.on('data', (c) => ch.push(c)); res.on('end', () => resolve({ status: res.statusCode, text: Buffer.concat(ch).toString('utf8') })); }); req.setTimeout(timeoutMs, () => req.destroy(new Error(`timeout ${timeoutMs}`))); req.on('error', reject); req.end(data); }); }
async function engine(ws, action, extra = {}) { const t = Date.now(); const r = await postJson({ model: MODEL, stream: false, qsa_action: action, qsa_session_id: ws, ...extra }); let b = null; try { b = JSON.parse(r.text); } catch {} if (r.status < 200 || r.status >= 300 || !b || b.error) throw new Error(`${action} HTTP ${r.status}: ${r.text.slice(0, 1600)}`); return { body: b, elapsed_ms: Date.now() - t }; }
const out = { created_at: new Date().toISOString(), kind: 'raw QSA indexer_top_k routing', model: MODEL, config: { distances: DISTANCES, steps: STEPS, state_capacity: STATE_CAP }, distances: {} };
fs.mkdirSync(path.dirname(OUT), { recursive: true });
try {
  for (const L of DISTANCES) {
    const ws = `selection-${L}-${Date.now().toString(36)}`; const rec = { distance_L: L, workspace: ws }; out.distances[String(L)] = rec;
    try {
      const cu = await engine(ws, 'isolated_compile', { qsa_n_ctx: 32768, qsa_n_seq_max: 128, qsa_metadata_only: false, qsa_segments: [
        { id: 'state:probe', text: STATE_TEXT, pos_start: 0, capacity_tokens: STATE_CAP, roles: ['Attending'] },
        { id: 'prefix:fixed', text: makePrefix(L), pos_start: STATE_CAP, capacity_tokens: L, roles: ['Attending'] },
      ] });
      rec.initial_compile_ms = cu.elapsed_ms;
      const insp = await engine(ws, 'isolated_inspect', {}); rec.layout = insp.body.segments.map((s) => ({ id: s.id, pos_start: s.pos_start, pos_end: s.pos_end, capacity: s.capacity_tokens, real_tokens: s.real_tokens, cells: s.cells }));
      const warm = await engine(ws, 'persistent_state_query', { qsa_prefix_id: 'prefix:fixed', qsa_state_id: 'state:probe', qsa_target_role: 'Attending', messages: [{ role: 'system', content: 'Memory sync.' }, { role: 'user', content: 'Reply with OK.' }], qsa_enable_thinking: false, qsa_reasoning_effort: 'off', temperature: 0, top_k: 1, top_p: 1, seed: 1, max_tokens: 4 });
      rec.sync_query_ms = warm.elapsed_ms;
      const sel = await engine(ws, 'state_selection_probe', { qsa_prefix_id: 'prefix:fixed', qsa_state_id: 'state:probe', qsa_target_role: 'Attending', messages: [{ role: 'user', content: USER }], qsa_probe_steps: STEPS });
      rec.probe_ms = sel.elapsed_ms; rec.qsa = sel.body.qsa;
      const q = sel.body.qsa;
      console.log(`L=${L} probe=${sel.elapsed_ms}ms top_pool=${q.top_pool} n_pool=${q.n_pool} n_kv=${q.n_kv} kpool=${q.kpool_inferred} state_pools=${q.state_pools} layers=${q.layers_captured}`);
      for (const st of q.steps) console.log(`  step=${st.step} pos=${st.position} topPool=${st.top_pool} nPool=${st.n_pool} nKV=${st.n_kv} kpool=${st.kpool_inferred} statePools=${st.state_pools} layers=${st.layers_captured} layersWithState=${st.layers_with_state_selected} meanTopkFrac=${st.mean_fraction_topk_blocks_from_state?.toFixed(4)} meanStatePoolsFrac=${st.mean_fraction_state_pools_selected?.toFixed(4)} perLayerSample=${JSON.stringify(st.per_layer?.slice(0,4))}`);
      console.log('text:', q.generated_text?.slice(0, 300));
      rec.passed = true;
      try { rec.cleanup = (await engine(ws, 'isolated_release', {})).body; } catch {}
    } catch (e) { rec.error = String(e?.stack ?? e); console.error('SEL_ERROR', L, e); try { rec.cleanup = (await engine(ws, 'isolated_release', {})).body; } catch {} }
    fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
  }
} catch (e) { out.error = String(e?.stack ?? e); fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n'); console.error('SELECTION_TOP_ERROR', e); process.exitCode = 1; }
