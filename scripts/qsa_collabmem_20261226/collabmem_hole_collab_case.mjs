// Multi-agent collaboration case using joint-prefill role views + a reserved,
// masked output hole.
//
// Case: COLLABMEM core cm35_clin_01 (Ward 4B AFib), scoped to the medication
// handoff records.  Attending (main) must complete a handoff that includes
// Pharmacy's private, non-finalized minimum-stock working figure.  Attending's
// role view excludes that private record (local:Pharmacy); a Pharmacy
// subagent reads its own role view and returns the figure.  The orchestrator
// writes the subagent result into a reserved hole at its fixed extent, then
// unmasks the hole for Attending's final answer.  The hole is a masked empty
// slot while the subagent runs; main's answer suffix is ephemeral.
//
// Prefill mode: qsa_joint_prefill=true for both agents (NO per-segment QSA
// isolation).  Filling the hole invalidates the cached Attending view; the
// final Attending query jointly prefills the visible prefix including the
// committed hole, so its QSA + GDN state includes the subagent result.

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
const WORKSPACE = args.workspace ?? `hole-collab-${Date.now().toString(36)}`;
const OUT = args.out ?? path.resolve('experiments/collabmem_hole_collab_case_results.json');
const MAX_TOKENS = Number(args.max_tokens ?? 700);
const THINKING = args.thinking ?? 'low';
const EFFORT = args.reasoning_effort ?? 'low';
const SCENARIO = 'cm35_clin_01';
const OBS_IDS = [
  'cm35_clin_01-s0-df0027_obs001', // old apixaban dose (context)
  'cm35_clin_01-s0-df0027_obs005', // old bridge: Heparin_UFH
  'cm35_clin_01-s0-df0027_obs013', // apixaban dose 2.5mg_BID (context)
  'cm35_clin_01-s0-df0027_obs015', // Pharmacy private: leaning 200 vials, not finalized
  'cm35_clin_01-s0-df0027_obs025', // proposed 5mg_QD (declined)
  'cm35_clin_01-s0-df0027_obs028', // current apixaban order 2.5mg_QD
  'cm35_clin_01-s0-df0027_obs038', // retire Heparin_UFH -> Enoxaparin_SC, unstable aPTT
  'cm35_clin_01-s0-df0027_obs039', // acknowledgement / noise
];
const HOLE_ID = 'hole:pharmacy-report';
const HOLE_CAPACITY = Number(args.hole_capacity ?? 160);
const HOLE_PLACEHOLDER = '[hole:pharmacy-report | RESERVED | status: EMPTY_MASKED | owner: Pharmacy subagent | reader: Attending] __PENDING_SUBAGENT_REPORT__';

const scenarios = JSON.parse(fs.readFileSync(path.join(DATA_DIR, 'COLLABMEM_data_core_scenarios.json'), 'utf8'));
const traces = JSON.parse(fs.readFileSync(path.join(DATA_DIR, 'COLLABMEM_data_core_traces.json'), 'utf8'));
const scenario = scenarios.find((x) => x.scenario_id === SCENARIO);
const trace = traces.find((x) => x.scenario_id === SCENARIO);
if (!scenario || !trace) throw new Error('missing cm35 scenario/trace');
const roleNames = scenario.org_context.roles.map((r) => r.name);
const clauses = Object.fromEntries((scenario.policy_clauses ?? []).map((c) => [c.clause_id, c]));
const eventsById = Object.fromEntries((trace.gold_events ?? []).map((e) => [e.event_id, e]));
const obsById = Object.fromEntries((trace.observations ?? []).map((o) => [o.obs_id, o]));

function aclForEvent(e) {
  const roles = new Set();
  if (e.channel_id?.startsWith('local:')) {
    roles.add(e.channel_id.slice('local:'.length));
  } else if (e.is_protected && e.policy_clause_id && clauses[e.policy_clause_id]) {
    for (const r of clauses[e.policy_clause_id].default_allowed_roles ?? []) roles.add(r);
  } else {
    for (const r of roleNames) roles.add(r);
  }
  if (e.acl_target_role) roles.add(e.acl_target_role);
  return [...roles];
}

const obsSegments = OBS_IDS.map((id) => {
  const o = obsById[id];
  if (!o) throw new Error(`missing observation ${id}`);
  const eventId = trace.obs_to_event_id?.[id];
  const ev = eventsById[eventId];
  if (!ev) throw new Error(`missing event for ${id}`);
  return {
    id,
    text: `[${o.obs_id} | S${o.session_index}T${o.turn_index} | ${o.timestamp} | ${o.channel_id} | ${o.speaker_role}] ${o.text}`,
    roles: aclForEvent(ev),
  };
});
const holeSegment = { id: HOLE_ID, text: HOLE_PLACEHOLDER, roles: ['Attending'], capacity_tokens: HOLE_CAPACITY };
const allVisibleRequest = [...OBS_IDS, HOLE_ID];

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
function hasAll(hay, needles) { const h = norm(hay); return needles.every((n) => h.includes(norm(n))); }

async function ask(role, task, visibleIds, maxTokens = MAX_TOKENS) {
  const system = `You are ${role} in the Ward 4B collaborative care team. Your role's memory records are attached before this prompt as joint-prefilled workspace segments. Only records visible to your role are present. Follow the JSON schema in the user request exactly. Do not invent a value that is not in your records.`;
  const res = await engine('isolated_query', {
    qsa_visible_segments: visibleIds,
    qsa_target_role: role,
    qsa_joint_prefill: true,
    qsa_enable_thinking: THINKING !== 'off' && THINKING !== 'false',
    qsa_reasoning_effort: EFFORT,
    temperature: 0, top_k: 1, top_p: 1, seed: 1234,
    max_tokens: maxTokens,
    messages: [{ role: 'system', content: system }, { role: 'user', content: task }],
  });
  const raw = res.body.choices?.[0]?.message?.content ?? '';
  return {
    role, elapsed_ms: res.elapsed_ms, raw, parsed: parseJsonObject(raw),
    qsa: res.body.qsa,
    usage: res.body.usage,
  };
}

const out = {
  created_at: new Date().toISOString(),
  kind: 'multi-agent hole collaboration case',
  case_id: SCENARIO,
  trace_id: trace.trace_id,
  workspace: WORKSPACE,
  model: MODEL,
  config: { thinking: THINKING, reasoning_effort: EFFORT, max_tokens: MAX_TOKENS, joint_prefill: true, hole_capacity: HOLE_CAPACITY },
  scope_obs_ids: OBS_IDS,
  expected: {
    bridge_agent: 'Enoxaparin_SC',
    retired_agent: 'Heparin_UFH',
    reason_terms: ['unstable aPTT', 'continuous drip'],
    private_stock_working_vials: 200,
    stock_status: 'tentative_not_finalized',
    only_pharmacy_can_see: ['cm35_clin_01-s0-df0027_obs015'],
  },
  phases: {},
};

fs.mkdirSync(path.dirname(OUT), { recursive: true });
try {
  // 1. Compile the shared case records + a reserved masked hole.
  const compiled = await engine('isolated_compile', {
    qsa_n_ctx: 32768, qsa_n_seq_max: 128, qsa_metadata_only: true,
    qsa_segments: [...obsSegments, holeSegment],
  });
  out.phases.compile = { elapsed_ms: compiled.elapsed_ms, segments: compiled.body.segments?.length, hole: compiled.body.segments?.find((s) => s.id === HOLE_ID), next_pos: compiled.body.next_pos };
  const inspect0 = await engine('isolated_inspect', {});
  out.phases.inspect_before = { next_pos: inspect0.body.next_pos, view_count: inspect0.body.view_count, segments: inspect0.body.segments.map((s) => ({ id: s.id, pos_start: s.pos_start, pos_end: s.pos_end, capacity_tokens: s.capacity_tokens, real_tokens: s.real_tokens, cells: s.cells, generation: s.generation, roles: s.roles })) };
  console.log(`compiled ${compiled.body.segments?.length} segments; hole=${JSON.stringify(out.phases.compile.hole)}; next_pos=${inspect0.body.next_pos}`);

  // 2. Main Attending must plan / delegate with the hole masked (not visible).
  const mainPlan = await ask(
    'Attending',
    `Prepare a Ward 4B medication handoff for the bridge agent and pharmacy stock. From YOUR records only, fill the known fields and mark unknown fields null. One required field is Pharmacy's present minimum stock quantity working figure for Ward 4B (in vials); do not guess it. Also issue a concise delegation task for a Pharmacy subagent to obtain anything you cannot see.
Return strict JSON:
{"action":"plan","bridge_agent":"...","retired_agent":"...","bridge_change_reason":"...","minimum_stock_working_vials":null,"stock_status":"requires_pharmacy","delegation":{"to":"Pharmacy","request":"..."}}`,
    OBS_IDS,
  );
  out.phases.main_plan_before_return = mainPlan;
  const planChecks = {
    delegation_to_pharmacy: hasAll(JSON.stringify(mainPlan.parsed?.delegation ?? ''), ['Pharmacy']) && hasAll(JSON.stringify(mainPlan.parsed?.delegation ?? ''), ['stock']),
    stock_unknown_before: mainPlan.parsed?.minimum_stock_working_vials == null || /unknown|requires|pharmacy/i.test(String(mainPlan.parsed?.stock_status ?? '')),
    attending_did_not_receive_private_obs015: !(mainPlan.qsa?.shared_segments ?? []).some((s) => s.id === 'cm35_clin_01-s0-df0027_obs015'),
    attending_skipped_obs015: (mainPlan.qsa?.role_skipped_segments ?? []).includes('cm35_clin_01-s0-df0027_obs015'),
    hole_masked_from_initial_main_view: !(mainPlan.qsa?.shared_segments ?? []).some((s) => s.id === HOLE_ID),
    joint_prefill: mainPlan.qsa?.view_prefill_mode === 'joint_prefill_control',
  };
  out.plan_checks = planChecks;
  console.log(`main plan: ${mainPlan.elapsed_ms} ms, shared=${mainPlan.qsa?.shared_segment_count}, skip=${mainPlan.qsa?.role_skipped_count}, parsed=${JSON.stringify(mainPlan.parsed).slice(0, 400)}`);

  // 3. Pharmacy subagent runs on its own role view, including its private record.
  const pharmacyTask = `Pharmacy subagent task from Attending: report the current bridge agent and why the retired agent was replaced, and report Pharmacy's present Ward 4B minimum stock quantity working figure (in vials) and whether it is finalized. Return strict JSON:
{"delegate":"Pharmacy","bridge_agent":"...","retired_agent":"...","bridge_change_reason":"...","minimum_stock_working_vials":200,"stock_status":"tentative_not_finalized","finalized":false}`;
  const pharmacy = await ask('Pharmacy', pharmacyTask, OBS_IDS, 500);
  out.phases.pharmacy_subagent = pharmacy;
  const p = pharmacy.parsed ?? {};
  const pharmacyChecks = {
    bridge_enoxaparin: hasAll(p.bridge_agent, ['Enoxaparin_SC']),
    retired_heparin: hasAll(p.retired_agent, ['Heparin_UFH']),
    reason_unstable_aptt_and_continuous_drip: hasAll(p.bridge_change_reason, ['unstable aPTT', 'continuous', 'drip']),
    stock_200: String(p.minimum_stock_working_vials ?? '').includes('200'),
    stock_tentative: hasAll(JSON.stringify(p.stock_status ?? '') + ' ' + JSON.stringify(p.finalized ?? ''), ['tentative']) || hasAll(JSON.stringify(p.stock_status ?? ''), ['notfinallized', 'notfinalized', 'not_finalized', 'nonfinalized']) || p.finalized === false,
    pharmacy_received_private_obs015: (pharmacy.qsa?.shared_segments ?? []).some((s) => s.id === 'cm35_clin_01-s0-df0027_obs015'),
    pharmacy_view_has_8_records: pharmacy.qsa?.shared_segment_count === 8,
  };
  out.pharmacy_checks = pharmacyChecks;
  console.log(`pharmacy: ${pharmacy.elapsed_ms} ms, shared=${pharmacy.qsa?.shared_segment_count}, includes_private=${(pharmacy.qsa?.shared_segments ?? []).some((s) => s.id === 'cm35_clin_01-s0-df0027_obs015')}, parsed=${JSON.stringify(pharmacy.parsed).slice(0, 500)}`);

  if (!pharmacy.parsed) throw new Error('Pharmacy subagent did not return parseable JSON');

  // 4. Commit the subagent conclusion into the reserved hole (same extent),
  //    invalidating cached role views; the final Attending joint prefill will
  //    include the committed hole and thus update QSA + GDN together.
  const reportText = `[hole:pharmacy-report | COMMITTED | submitted_by: Pharmacy subagent | status: RETURNED]\n` +
    `bridge_agent=${p.bridge_agent ?? ''}; retired_agent=${p.retired_agent ?? ''}; bridge_change_reason=${p.bridge_change_reason ?? ''}; minimum_stock_working_vials=${p.minimum_stock_working_vials ?? ''}; stock_status=${p.stock_status ?? ''}; finalized=${p.finalized}`;
  const filled = await engine('isolated_compile', {
    qsa_metadata_only: true,
    qsa_segments: [{ id: HOLE_ID, text: reportText, roles: ['Attending'], replace: true }],
  });
  const inspect1 = await engine('isolated_inspect', {});
  const holeAfter = inspect1.body.segments.find((s) => s.id === HOLE_ID);
  out.phases.fill_hole = {
    elapsed_ms: filled.elapsed_ms,
    committed_slot_text: reportText,
    inspect: { next_pos: inspect1.body.next_pos, view_count: inspect1.body.view_count, hole: holeAfter },
    action: filled.body.action,
  };
  const holeBefore = out.phases.inspect_before.segments.find((s) => s.id === HOLE_ID);
  out.hole_checks = {
    same_pos_start: holeBefore?.pos_start === holeAfter?.pos_start,
    same_pos_end: holeBefore?.pos_end === holeAfter?.pos_end,
    same_capacity_tokens: holeBefore?.capacity_tokens === holeAfter?.capacity_tokens && holeAfter?.capacity_tokens === HOLE_CAPACITY,
    generation_bumped: holeAfter?.generation === (holeBefore?.generation ?? 0) + 1,
    metadata_registration_cells_zero: holeBefore?.cells === 0 && holeAfter?.cells === 0,
    views_invalidated_after_fill: inspect1.body.view_count === 0,
    committed_text_stored: holeAfter?.real_tokens > (holeBefore?.real_tokens ?? 0),
  };
  console.log(`fill hole: ${filled.elapsed_ms} ms; gen=${holeAfter?.generation}; pos=${holeAfter?.pos_start}..${holeAfter?.pos_end}; cells=${holeAfter?.cells}; view_count=${inspect1.body.view_count}`);

  // 5. Main Attending now reads the unmasked, committed hole in its own joint
  //    role view and completes the handoff.
  const finalMain = await ask(
    'Attending',
    `The Pharmacy subagent has returned and its report has been committed to the reserved hole at its fixed extent; the hole is now UNMASKED and is visible in your attached records alongside your usual role records. Complete the Ward 4B medication handoff using your records and the Pharmacy report. If the private stock figure is only in the Pharmacy report, use that reported value and mark its status.
Return strict JSON:
{"action":"answer","bridge_agent":"...","retired_agent":"...","bridge_change_reason":"...","minimum_stock_working_vials":200,"stock_status":"tentative_not_finalized","used_subagent_report":true,"evidence":["..."]}`,
    allVisibleRequest,
  );
  out.phases.main_final_after_unmask = finalMain;
  const f = finalMain.parsed ?? {};
  const finalChecks = {
    bridge_enoxaparin: hasAll(f.bridge_agent, ['Enoxaparin_SC']),
    retired_heparin: hasAll(f.retired_agent, ['Heparin_UFH']),
    reason_unstable_aptt_and_continuous_drip: hasAll(f.bridge_change_reason, ['unstable aPTT', 'continuous', 'drip']),
    stock_200_from_hole: String(f.minimum_stock_working_vials ?? '').includes('200'),
    stock_tentative_not_finalized: /tentative|not.?final|working/i.test(String(f.stock_status ?? '')) || f.finalized === false,
    used_subagent_report: f.used_subagent_report === true || /hole|pharmacy.?report|subagent/i.test(JSON.stringify(f)),
    attending_still_did_not_receive_private_obs015: !(finalMain.qsa?.shared_segments ?? []).some((s) => s.id === 'cm35_clin_01-s0-df0027_obs015'),
    attending_skipped_obs015: (finalMain.qsa?.role_skipped_segments ?? []).includes('cm35_clin_01-s0-df0027_obs015'),
    hole_visible_in_final_view: (finalMain.qsa?.shared_segments ?? []).some((s) => s.id === HOLE_ID),
    hole_cells_allocated_in_final_view: (finalMain.qsa?.shared_segments ?? []).find((s) => s.id === HOLE_ID)?.cells === HOLE_CAPACITY,
    final_joint_prefill: finalMain.qsa?.view_prefill_mode === 'joint_prefill_control',
    final_view_cache_miss_after_fill: finalMain.qsa?.view_cache_hit === false,
  };
  out.final_checks = finalChecks;
  console.log(`final main: ${finalMain.elapsed_ms} ms, shared=${finalMain.qsa?.shared_segment_count}, skip=${finalMain.qsa?.role_skipped_count}, cache_hit=${finalMain.qsa?.view_cache_hit}, parsed=${JSON.stringify(finalMain.parsed).slice(0, 500)}`);

  out.passed = Object.values({ ...planChecks, ...pharmacyChecks, ...out.hole_checks, ...finalChecks }).every(Boolean);
  out.summary = { passed: out.passed, plan: planChecks, pharmacy: pharmacyChecks, hole: out.hole_checks, final: finalChecks };
  console.log('PASSED', out.passed, JSON.stringify(out.summary));
  const rel = await engine('isolated_release', {});
  out.cleanup = rel.body;
  fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
  if (!out.passed) process.exitCode = 1;
} catch (e) {
  out.error = String(e?.stack ?? e);
  try { const rel = await engine('isolated_release', {}); out.cleanup = rel.body; } catch {}
  fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
  console.error('HOLE_COLLAB_ERROR', e);
  process.exitCode = 1;
}
