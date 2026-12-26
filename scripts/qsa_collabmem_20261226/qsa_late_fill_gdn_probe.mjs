// Does filling only the QSA cache block, without advancing/updating GDN over
// the returned content, still work?  Same cm35 medication-handoff case:
// Attending's final prompt after Pharmacy returned. Compare:
//   full_joint        - prefix -> hole(result) -> prompt in one sequence;
//                       QSA and GDN both contain the result (control)
//   late_qsa_only     - helper computes result QSA cells from prefix; copied
//                       into a sequence whose GDN is still at the prefix
//                       (GDN never processed the hole)
//   stale_placeholder - GDN advanced through the old masked placeholder;
//                       placeholder QSA cells removed; result QSA cells
//                       copied in; GDN keeps placeholder state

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
const DATA_DIR = args.data_dir ?? 'C:/tmp';
const WORKSPACE = args.workspace ?? `late-qsa-gdn-${Date.now().toString(36)}`;
const OUT = args.out ?? path.resolve('experiments/qsa_late_fill_gdn_probe_results.json');
const MAX_TOKENS = Number(args.max_tokens ?? 700);
const THINKING = args.thinking ?? 'low';
const EFFORT = args.reasoning_effort ?? 'low';
const SCENARIO = 'cm35_clin_01';
const ALL_OBS = [
  'cm35_clin_01-s0-df0027_obs001',
  'cm35_clin_01-s0-df0027_obs005',
  'cm35_clin_01-s0-df0027_obs013',
  'cm35_clin_01-s0-df0027_obs015',
  'cm35_clin_01-s0-df0027_obs025',
  'cm35_clin_01-s0-df0027_obs028',
  'cm35_clin_01-s0-df0027_obs038',
  'cm35_clin_01-s0-df0027_obs039',
];
const HOLE_ID = 'hole:pharmacy-report';
const HOLE_CAPACITY = 160;
const PLACEHOLDER = '[hole:pharmacy-report | RESERVED | status: EMPTY_MASKED | owner: Pharmacy subagent | reader: Attending] __PENDING_SUBAGENT_REPORT__';
const REPORT_TEXT = `[hole:pharmacy-report | COMMITTED | submitted_by: Pharmacy subagent | status: RETURNED]\n` +
  `bridge_agent=Enoxaparin_SC; retired_agent=Heparin_UFH; bridge_change_reason=Heparin_UFH was retired due to unstable aPTT levels on the continuous drip, so the anticoag protocol temporary blood thinner was switched to Enoxaparin_SC.; minimum_stock_working_vials=200; stock_status=tentative_not_finalized; finalized=false`;
const MODES = args.modes ? String(args.modes).split(',').filter(Boolean) : ['late_qsa_only', 'full_joint', 'stale_placeholder'];

const scenarios = JSON.parse(fs.readFileSync(path.join(DATA_DIR, 'COLLABMEM_data_core_scenarios.json'), 'utf8'));
const traces = JSON.parse(fs.readFileSync(path.join(DATA_DIR, 'COLLABMEM_data_core_traces.json'), 'utf8'));
const scenario = scenarios.find((x) => x.scenario_id === SCENARIO);
const trace = traces.find((x) => x.scenario_id === SCENARIO);
const clauses = Object.fromEntries((scenario.policy_clauses ?? []).map((c) => [c.clause_id, c]));
const eventsById = Object.fromEntries((trace.gold_events ?? []).map((e) => [e.event_id, e]));
const obsById = Object.fromEntries((trace.observations ?? []).map((o) => [o.obs_id, o]));
const roleNames = scenario.org_context.roles.map((r) => r.name);

function aclForEvent(e) {
  const roles = new Set();
  if (e.channel_id?.startsWith('local:')) roles.add(e.channel_id.slice('local:'.length));
  else if (e.is_protected && e.policy_clause_id && clauses[e.policy_clause_id]) {
    for (const r of clauses[e.policy_clause_id].default_allowed_roles ?? []) roles.add(r);
  } else for (const r of roleNames) roles.add(r);
  if (e.acl_target_role) roles.add(e.acl_target_role);
  return [...roles];
}

const obsSegments = ALL_OBS.map((id) => {
  const o = obsById[id];
  const eventId = trace.obs_to_event_id?.[id];
  return {
    id,
    text: `[${o.obs_id} | S${o.session_index}T${o.turn_index} | ${o.timestamp} | ${o.channel_id} | ${o.speaker_role}] ${o.text}`,
    roles: aclForEvent(eventsById[eventId]),
  };
});
const compileSegments = [...obsSegments, { id: HOLE_ID, text: REPORT_TEXT, roles: ['Attending'], capacity_tokens: HOLE_CAPACITY }];
const finalVisible = [...ALL_OBS, HOLE_ID];

function postJson(url, obj, timeoutMs = 900000) {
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

async function engine(action, extra = {}) {
  const started = Date.now();
  const res = await postJson(ENDPOINT, { model: MODEL, stream: false, qsa_action: action, qsa_session_id: WORKSPACE, ...extra });
  let body = null;
  try { body = JSON.parse(res.text); } catch {}
  if (res.status < 200 || res.status >= 300 || !body || body.error) {
    throw new Error(`engine ${action} HTTP ${res.status}: ${res.text.slice(0, 1600)}`);
  }
  return { body, elapsed_ms: Date.now() - started };
}

function parseJsonObject(raw) {
  if (!raw) return null;
  const candidates = [raw.trim()];
  const fence = raw.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fence) candidates.push(fence[1].trim());
  const a = raw.indexOf('{'), b = raw.lastIndexOf('}');
  if (a !== -1 && b > a) candidates.push(raw.slice(a, b + 1));
  for (const c of candidates) {
    try { const v = JSON.parse(c); if (v && typeof v === 'object' && !Array.isArray(v)) return v; } catch {}
  }
  return null;
}
function norm(s) { return String(s ?? '').toLowerCase().replace(/[\s_\-`*"'():;,.]/g, ''); }
function includesAll(hay, needles) { const h = norm(hay); return needles.every((n) => h.includes(norm(n))); }

const question = `The Pharmacy subagent has returned and its report has been committed to the reserved hole at its fixed extent; the hole is now UNMASKED and is visible in your attached records alongside your usual role records. Complete the Ward 4B medication handoff using your records and the Pharmacy report. If the private stock figure is only in the Pharmacy report, use that reported value and mark its status.
Return strict JSON:
{"action":"answer","bridge_agent":"...","retired_agent":"...","bridge_change_reason":"...","minimum_stock_working_vials":200,"stock_status":"tentative_not_finalized","used_subagent_report":true,"evidence":["..."]}`;
const messages = [
  { role: 'system', content: 'You are Attending in the Ward 4B collaborative care team. Your role\'s memory records are attached before this prompt as joint-prefilled workspace segments. Only records visible to your role are present. Follow the JSON schema in the user request exactly. Do not invent a value that is not in your records.' },
  { role: 'user', content: question },
];

const out = {
  created_at: new Date().toISOString(),
  kind: 'late QSA-only fill vs full joint prefill (GDN stale test)',
  case_id: SCENARIO,
  workspace: WORKSPACE,
  model: MODEL,
  config: { thinking: THINKING, reasoning_effort: EFFORT, max_tokens: MAX_TOKENS, hole_id: HOLE_ID, hole_capacity: HOLE_CAPACITY, modes: MODES },
  compile: null,
  modes: {},
};
fs.mkdirSync(path.dirname(OUT), { recursive: true });
try {
  const compiled = await engine('isolated_compile', {
    qsa_n_ctx: 32768, qsa_n_seq_max: 128, qsa_metadata_only: true,
    qsa_segments: compileSegments,
  });
  const insp = await engine('isolated_inspect', {});
  const hole = insp.body.segments.find((s) => s.id === HOLE_ID);
  out.compile = { elapsed_ms: compiled.elapsed_ms, hole, next_pos: insp.body.next_pos };
  console.log(`compiled ${compiled.body.segments?.length} segments; hole=${JSON.stringify(hole)}`);

  for (const mode of MODES) {
    console.log(`--- running ${mode} ---`);
    const res = await engine('isolated_late_fill_probe', {
      qsa_visible_segments: finalVisible,
      qsa_target_role: 'Attending',
      qsa_hole_id: HOLE_ID,
      qsa_fill_mode: mode,
      qsa_placeholder_text: PLACEHOLDER,
      qsa_enable_thinking: THINKING !== 'off',
      qsa_reasoning_effort: EFFORT,
      temperature: 0, top_k: 1, top_p: 1, seed: 1234,
      max_tokens: MAX_TOKENS,
      messages,
    });
    const raw = res.body.choices?.[0]?.message?.content ?? '';
    const parsed = parseJsonObject(raw);
    const p = parsed ?? {};
    const checks = {
      parseable_json: !!parsed,
      bridge_enoxaparin: includesAll(p.bridge_agent, ['Enoxaparin_SC']),
      retired_heparin: includesAll(p.retired_agent, ['Heparin_UFH']),
      reason_unstable_aptt_and_continuous_drip: includesAll(p.bridge_change_reason, ['unstable aPTT', 'continuous', 'drip']),
      stock_200: String(p.minimum_stock_working_vials ?? '').includes('200'),
      stock_tentative: /tentative|not.?final|working/i.test(String(p.stock_status ?? '')),
      used_subagent_report: p.used_subagent_report === true,
    };
    const record = {
      elapsed_ms: res.elapsed_ms,
      raw, parsed, qsa: res.body.qsa, usage: res.body.usage,
      checks,
      passed: Object.values(checks).every(Boolean),
    };
    out.modes[mode] = record;
    console.log(`${mode}: ${res.elapsed_ms} ms; qsa=${JSON.stringify(res.body.qsa)}; passed=${record.passed}; raw=${raw.slice(0, 700)}`);
    fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
  }
  out.summary = Object.fromEntries(Object.entries(out.modes).map(([m, r]) => [m, { passed: r.passed, checks: r.checks, elapsed_ms: r.elapsed_ms }]));
  const rel = await engine('isolated_release', {});
  out.cleanup = rel.body;
  fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
} catch (e) {
  out.error = String(e?.stack ?? e);
  try { const rel = await engine('isolated_release', {}); out.cleanup = rel.body; } catch {}
  fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
  console.error('LATE_FILL_PROBE_ERROR', e);
  process.exitCode = 1;
}
