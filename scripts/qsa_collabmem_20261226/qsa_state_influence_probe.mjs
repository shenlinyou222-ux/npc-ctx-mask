// Causal attention/influence probe for the "state block is used briefly, then
// ignored" hypothesis.
//
// For each episode:
//   - one front state block S (128 tokens) is updated by real isolated prefill
//   - persistent_state_query syncs the fixed-prefix base (prefix unchanged)
//   - state_influence_probe teacher-forces the same greedy tokens on two
//     branches: with S's QSA cells present vs S removed; compares next-token
//     distributions at every generated step (KL / JS / TVD / top-1 agreement)
// This is a causal block-masking probe, not a direct dump of QSA softmax
// weights.  If S no longer affects the next token, with/without distributions
// coincide (TVD ~ 0).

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
const OUT = args.out ?? path.resolve('experiments/qsa_state_influence_probe_results.json');
const STATE_CAP = 128, PREFIX_CAP = 192, MAX_STEPS = Number(args.max_steps ?? 40);
const ONLY = args.only ? String(args.only).split(',').filter(Boolean) : null;
let prefix = 'Fixed shared policy P: follow standard monitoring, documentation, and handoff procedures. ';
for (let i = 1; i <= 8; i++) prefix += `Routine log ${i}: standard checks were completed and documented. `;
prefix = prefix.trim();
const SYS = 'You are an executing agent. The fixed prefix and one front state register are attached as cached blocks. Follow the user instruction.';

const EPISODES = [
  { id: 'tool_result_then_handoff_v1', group: 'brief_state', state: 'Tool result: the deployment version is V-7.4 and the canary status is green.',
    user: 'First state the tool result deployment version and canary status in one short sentence. Then write a general incident handoff note for the next shift about routine monitoring and documentation. Do not mention the tool result again.' },
  { id: 'tool_result_then_handoff_v2', group: 'brief_state', state: 'Tool result: the deployment version is V-9.1 and the canary status is amber.',
    user: 'First state the tool result deployment version and canary status in one short sentence. Then write a general incident handoff note for the next shift about routine monitoring and documentation. Do not mention the tool result again.' },
  { id: 'budget_parameter_then_plan_v1', group: 'brief_state', state: 'Parameter: the current project budget cap is 430 USD.',
    user: 'First answer yes or no: is a 500 USD request within the current budget cap? Then list three general next steps for planning a team retrospective. Do not mention the budget after the yes/no answer.' },
  { id: 'budget_parameter_then_plan_v2', group: 'brief_state', state: 'Parameter: the current project budget cap is 650 USD.',
    user: 'First answer yes or no: is a 500 USD request within the current budget cap? Then list three general next steps for planning a team retrospective. Do not mention the budget after the yes/no answer.' },
  { id: 'specialist_conclusion_then_handoff_v1', group: 'brief_state', state: 'Specialist conclusion: Pharmacy approves Enoxaparin_SC for the current protocol.',
    user: 'First summarize the specialist conclusion in one short sentence. Then write a general nursing shift handoff note about vital-sign checks and documentation. Do not repeat the specialist conclusion.' },
  { id: 'specialist_conclusion_then_handoff_v2', group: 'brief_state', state: 'Specialist conclusion: Pharmacy rejects Enoxaparin_SC for the current protocol.',
    user: 'First summarize the specialist conclusion in one short sentence. Then write a general nursing shift handoff note about vital-sign checks and documentation. Do not repeat the specialist conclusion.' },
  { id: 'control_state_not_needed', group: 'control_unused', state: 'Tool result: the deployment version is V-7.4 and the canary status is green.',
    user: 'Write a short general update about the weather and team morale. Do not mention any tool results.' },
  { id: 'control_repeated_use', group: 'control_sustained', state: 'Access code register: the exact access code is Z-482.',
    user: 'Write three short sentences. Begin every sentence with the exact access code from the state register. Each sentence should be at least eight words long. Do not use any other code.' },
].filter((ep) => !ONLY || ONLY.includes(ep.id));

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
  if (r.status < 200 || r.status >= 300 || !b || b.error) throw new Error(`${action} HTTP ${r.status}: ${r.text.slice(0, 1600)}`);
  return { body: b, elapsed_ms: Date.now() - t };
}

const out = { created_at: new Date().toISOString(), kind: 'causal block-masking probe of front state block usage over generated tokens', model: MODEL,
  config: { state_capacity: STATE_CAP, prefix_capacity: PREFIX_CAP, max_steps: MAX_STEPS, thinking: 'off', probe_method: 'with-state vs without-state teacher-forced next-token distributions' },
  episode_specs: EPISODES, episodes: {} };
fs.mkdirSync(path.dirname(OUT), { recursive: true });
const ws = `influence-probe-${Date.now().toString(36)}`;
out.workspace = ws;
try {
  const c0 = await engine(ws, 'isolated_compile', { qsa_n_ctx: 32768, qsa_n_seq_max: 128, qsa_metadata_only: false,
    qsa_segments: [
      { id: 'state:probe', text: EPISODES[0].state, pos_start: 0, capacity_tokens: STATE_CAP, roles: ['Attending'] },
      { id: 'prefix:fixed', text: prefix, pos_start: STATE_CAP, capacity_tokens: PREFIX_CAP, roles: ['Attending'] },
    ] });
  out.initial_compile_ms = c0.elapsed_ms;
  const dummyWs = `influence-dummy-${Date.now().toString(36)}`;
  const dummyText = 'State register: no active tool result. No current parameter value. No specialist conclusion. No access code.';
  const cd = await engine(dummyWs, 'isolated_compile', { qsa_metadata_only: false,
    qsa_segments: [{ id: 'state:dummy', text: dummyText, pos_start: 0, capacity_tokens: STATE_CAP, roles: ['Attending'] }] });
  out.dummy_workspace = dummyWs;
  out.dummy_compile_ms = cd.elapsed_ms;
  console.log('initial compile', c0.elapsed_ms, 'ms');
  for (let ei = 0; ei < EPISODES.length; ei++) {
    const ep = EPISODES[ei];
    const rec = { id: ep.id, group: ep.group, state_text: ep.state, user: ep.user };
    out.episodes[ep.id] = rec;
    try {
      if (ei > 0) {
        const rep = await engine(ws, 'isolated_compile', { qsa_segments: [{ id: 'state:probe', text: ep.state, roles: ['Attending'], replace: true }] });
        rec.state_update_ms = rep.elapsed_ms;
      } else rec.state_update_ms = 0;
      // Sync persistent base (prefix QSA+GDN retained; only state cells swapped).
      const warm = await engine(ws, 'persistent_state_query', { qsa_prefix_id: 'prefix:fixed', qsa_state_id: 'state:probe', qsa_target_role: 'Attending',
        messages: [{ role: 'system', content: 'Memory sync.' }, { role: 'user', content: 'Reply with OK.' }],
        qsa_enable_thinking: false, qsa_reasoning_effort: 'off', temperature: 0, top_k: 1, top_p: 1, seed: 1, max_tokens: 4 });
      rec.sync_query_ms = warm.elapsed_ms;
      rec.sync_qsa = warm.body.qsa;
      const probe = await engine(ws, 'state_influence_probe', { qsa_prefix_id: 'prefix:fixed', qsa_state_id: 'state:probe', qsa_target_role: 'Attending',
        messages: [{ role: 'system', content: SYS }, { role: 'user', content: ep.user }],
        qsa_dummy_workspace: dummyWs, qsa_dummy_state_id: 'state:dummy',
        qsa_probe_steps: MAX_STEPS, qsa_enable_thinking: false, qsa_reasoning_effort: 'off' });
      rec.probe_ms = probe.elapsed_ms;
      rec.probe = probe.body.qsa;
      const steps = probe.body.qsa.steps ?? [];
      const tvd = steps.map((s) => s.tvd);
      const add = (a, b) => a + b;
      const first = tvd.slice(0, 5), rest = tvd.slice(5);
      rec.metrics = {
        n_steps: steps.length,
        peak_tvd: Math.max(0, ...tvd),
        mean_tvd: tvd.length ? tvd.reduce(add, 0) / tvd.length : 0,
        mean_tvd_first5: first.length ? first.reduce(add, 0) / first.length : 0,
        mean_tvd_after5: rest.length ? rest.reduce(add, 0) / rest.length : 0,
        steps_tvd_ge_0_01: tvd.filter((x) => x >= 0.01).length,
        steps_tvd_ge_0_05: tvd.filter((x) => x >= 0.05).length,
        steps_tvd_ge_0_10: tvd.filter((x) => x >= 0.10).length,
        last_step_tvd_ge_0_01: tvd.reduce((last, x, i) => (x >= 0.01 ? i : last), -1),
        top1_agree_count: probe.body.qsa.top1_agree_count,
        generated_text: probe.body.qsa.generated_text,
      };
      console.log(`\n=== ${ep.id} [${ep.group}] ===`);
      console.log(`probe ${probe.elapsed_ms}ms steps=${steps.length} peakTVD=${rec.metrics.peak_tvd.toFixed(4)} meanTVD=${rec.metrics.mean_tvd.toFixed(4)} >=.01:${rec.metrics.steps_tvd_ge_0_01} >=.05:${rec.metrics.steps_tvd_ge_0_05} last>=.01:${rec.metrics.last_step_tvd_ge_0_01}`);
      console.log('tvd:', tvd.map((x) => x.toFixed(3)).join(' '));
      console.log('text:', (probe.body.qsa.generated_text ?? '').replace(/\n/g, ' ').slice(0, 500));
      rec.passed_probe = steps.length > 0;
      fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
    } catch (e) {
      rec.error = String(e?.stack ?? e);
      console.error('EPISODE_ERROR', ep.id, e);
      fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
    }
  }
  const by = {};
  for (const ep of Object.values(out.episodes)) {
    if (!ep.metrics) continue;
    const g = ep.group; by[g] ??= [];
    by[g].push(ep.metrics);
  }
  out.aggregate = Object.fromEntries(Object.entries(by).map(([g, ms]) => [g, {
    n_episodes: ms.length,
    mean_peak_tvd: ms.reduce((a, m) => a + m.peak_tvd, 0) / ms.length,
    median_peak_tvd: ms.map((m) => m.peak_tvd).sort((a, b) => a - b)[Math.floor(ms.length / 2)],
    mean_steps_tvd_ge_0_05: ms.reduce((a, m) => a + m.steps_tvd_ge_0_05, 0) / ms.length,
    mean_last_step_tvd_ge_0_01: ms.reduce((a, m) => a + m.last_step_tvd_ge_0_01, 0) / ms.length,
    mean_after5_tvd: ms.reduce((a, m) => a + m.mean_tvd_after5, 0) / ms.length,
  }]));
  try { out.cleanup = (await engine(ws, 'isolated_release', {})).body; } catch {}
  try { out.dummy_cleanup = (await engine(dummyWs, 'isolated_release', {})).body; } catch {}
  fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
  console.log('\nAGGREGATE', JSON.stringify(out.aggregate));
} catch (e) {
  out.error = String(e?.stack ?? e);
  try { out.cleanup = (await engine(ws, 'isolated_release', {})).body; } catch {}
  try { if (out.dummy_workspace) out.dummy_cleanup = (await engine(out.dummy_workspace, 'isolated_release', {})).body; } catch {}
  fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
  console.error('INFLUENCE_PROBE_ERROR', e); process.exitCode = 1;
}
