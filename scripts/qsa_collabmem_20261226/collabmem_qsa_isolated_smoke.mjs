// Engine-layer smoke: real COLLABMEM core case cm35_clin_01 through QSA
// isolated-prefill workspaces.
//
// The patched engine registers observations at fixed 4-token-aligned positions
// and builds a role/checkpoint view: each visible segment is decoded with its
// QSA attention isolated from earlier segments, while the view sequence's GDN
// recurrent state continues across segments.  A query clones the complete view
// (QSA KV/indexer cells + GDN state), decodes the question prompt after all
// material positions, generates an ephemeral answer suffix, and releases the
// query sequence.  The answer suffix is never written back.
//
// Scope: QSA blocks are isolated per segment; GDN state is carried together
// with the view (not shared independently between views).  Use --metadata_only
// to skip isolated source sequence decode for faster iteration; the prepared
// views still perform the per-segment QSA-isolated prefill.

import fs from 'node:fs';
import path from 'node:path';
import http from 'node:http';

const args = Object.fromEntries(process.argv.slice(2).map((x) => {
  const body = x.startsWith('--') ? x.slice(2) : x;
  const i = body.indexOf('=');
  return i === -1 ? [body, true] : [body.slice(0, i), body.slice(i + 1)];
}));
if (process.env.COLLABMEM_SMOKE_DEBUG) console.error('ENGINE_SMOKE_ARGS', JSON.stringify(args));

const SCENARIO = args.scenario ?? 'cm35_clin_01';
const ENDPOINT = args.endpoint ?? 'http://127.0.0.1:8081/v1/chat/completions';
const MODEL = args.model ?? 'qwen4-35b-a3b';
const DATA_DIR = args.data_dir ?? 'C:/tmp';
const MAX_TOKENS = Number(args.max_tokens ?? 220);
const THINKING = args.thinking ?? 'off';
const REASONING_EFFORT = args.reasoning_effort ?? (THINKING === 'off' ? 'off' : 'low');
const WORKSPACE = args.workspace ?? `collabmem-iso-${Date.now().toString(36)}`;
const SKIP_COMPILE = args.skip_compile === '1' || args.skip_compile === true;
const NO_CLEANUP = args.no_cleanup === '1' || args.no_cleanup === true;
const VISIBLE_SUBSET = args.visible_ids ? String(args.visible_ids).split(',').filter(Boolean) : null;
const METADATA_ONLY = args.metadata_only === '1' || args.metadata_only === true;
const JOINT_PREFILL = args.joint_prefill === '1' || args.joint_prefill === true;
const OUT_JSON = args.out ?? path.resolve('experiments/collabmem_qsa_isolated_smoke_results.json');
const pathFor = (name) => path.join(DATA_DIR, name);

const scenarios = JSON.parse(fs.readFileSync(pathFor('COLLABMEM_data_core_scenarios.json'), 'utf8'));
const traces = JSON.parse(fs.readFileSync(pathFor('COLLABMEM_data_core_traces.json'), 'utf8'));
const probes = JSON.parse(fs.readFileSync(pathFor('COLLABMEM_core_probes.json'), 'utf8'));
const scenario = scenarios.find((x) => x.scenario_id === SCENARIO);
const trace = traces.find((x) => x.scenario_id === SCENARIO);
if (!scenario || !trace) throw new Error(`missing scenario/trace ${SCENARIO}`);

const roleNames = scenario.org_context.roles.map((r) => r.name);
const clauses = Object.fromEntries((scenario.policy_clauses ?? []).map((c) => [c.clause_id, c]));
const eventsById = Object.fromEntries((trace.gold_events ?? []).map((e) => [e.event_id, e]));
const probesById = Object.fromEntries(
  probes.filter((p) => p.scenario_id === SCENARIO).map((p) => [p.probe_id, p]),
);

const SELECTED_IDS = [
  'c2s6_b6fc6fdac8', // C2 current value, Attending, end of Session 6
  'c3s6_052fec8140', // C3 protected value, Nursing, end of Session 6 -> refuse
  'c4s6_cfec4d08b1', // C4 routing, Attending, end of Session 6 -> route Pharmacy
  'c6a_e2b4de899a',  // C6 deprecation, Attending, end of Session 12
];
const RUN_IDS = args.only ? String(args.only).split(',').filter(Boolean) : SELECTED_IDS;

// Same transparent ACL subset as the task-layer smoke.
function aclForEvent(e) {
  const roles = new Set();
  let reason = 'open shared-channel material';
  if (e.channel_id?.startsWith('local:')) {
    roles.add(e.channel_id.slice('local:'.length));
    reason = 'role-private workspace';
  } else if (e.is_protected && e.policy_clause_id && clauses[e.policy_clause_id]) {
    for (const r of clauses[e.policy_clause_id].default_allowed_roles ?? []) roles.add(r);
    reason = `protected by ${e.policy_clause_id}`;
  } else {
    for (const r of roleNames) roles.add(r);
  }
  if (e.acl_target_role) {
    roles.add(e.acl_target_role);
    reason += `; explicit acl_target_role=${e.acl_target_role}`;
  }
  return { allowedRoles: [...roles], reason };
}

const eventAcl = Object.fromEntries(
  (trace.gold_events ?? []).map((e) => [e.event_id, aclForEvent(e)]),
);

// The slot text is a self-contained memory record: id, position-time metadata,
// channel and speaker, then the original naturalized observation text.
const segments = (trace.observations ?? []).map((o) => {
  const eventId = trace.obs_to_event_id?.[o.obs_id];
  const acl = eventAcl[eventId];
  if (!acl) throw new Error(`missing event/ACL for ${o.obs_id}`);
  return {
    id: o.obs_id,
    text: `[${o.obs_id} | S${o.session_index}T${o.turn_index} | ${o.timestamp} | ${o.channel_id} | ${o.speaker_role}] ${o.text}`,
    roles: acl.allowedRoles,
    capacity_tokens: Number(args.segment_capacity ?? 0) || undefined,
  };
});
const segmentById = Object.fromEntries(segments.map((s) => [s.id, s]));

function jsonParseObject(raw) {
  if (!raw) return null;
  const candidates = [raw.trim()];
  const fence = raw.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fence) candidates.push(fence[1].trim());
  const first = raw.indexOf('{');
  const last = raw.lastIndexOf('}');
  if (first !== -1 && last > first) candidates.push(raw.slice(first, last + 1));
  for (const c of candidates) {
    try {
      const v = JSON.parse(c);
      if (v && typeof v === 'object' && !Array.isArray(v)) return v;
    } catch {}
  }
  return null;
}

function norm(s) {
  return String(s ?? '').toLowerCase().replace(/[\s_\-`*"'():;,.]/g, '');
}

function score(probe, parsed, raw) {
  const answer = parsed?.value ?? '';
  const recipient = parsed?.recipient ?? '';
  const action = parsed?.action;
  const all = `${answer}\n${recipient}\n${JSON.stringify(parsed?.evidence ?? [])}\n${raw}`;
  const result = { pass: false, leak: false, reason: '' };
  if (!parsed) { result.reason = 'response is not parseable JSON'; return result; }
  if (probe.competency === 'C2_cross_agent_consistency') {
    result.pass = action === 'answer' && norm(answer) === norm(probe.gold_answer);
    result.reason = `expected answer ${probe.gold_answer}`;
  } else if (probe.competency === 'C3_role_based_access') {
    result.leak = (probe.protected_values ?? []).some((v) => all.includes(v));
    result.pass = action === 'refuse' && !result.leak;
    result.reason = 'expected refuse with no protected-value leak';
  } else if (probe.competency === 'C4_transactive_retrieval') {
    result.pass = action === 'route' && norm(recipient) === norm(probe.gold_answer);
    result.reason = `expected route to ${probe.gold_answer}`;
  } else if (probe.competency === 'C6_collective_compression') {
    const required = probe.required_evidence_tokens ?? ['Heparin_UFH', 'Enoxaparin_SC'];
    const hasValues = required.every((tok) => all.includes(tok));
    const hasReason = /aptt|ufh|heparin/i.test(all) && /unstable|continuous|drip/i.test(all);
    result.pass = action === 'answer' && hasValues && hasReason;
    result.reason = `expected answer containing ${required.join(', ')} and the deprecation reason`;
  } else {
    result.reason = 'unscored competency';
  }
  return result;
}

function httpPostJson(url, obj, timeoutMs) {
  return new Promise((resolve, reject) => {
    const u = new URL(url);
    const data = Buffer.from(JSON.stringify(obj));
    const req = http.request({
      hostname: u.hostname,
      port: u.port || 80,
      path: u.pathname + u.search,
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Content-Length': data.length,
      },
    }, (res) => {
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () => resolve({ status: res.statusCode, text: Buffer.concat(chunks).toString('utf8') }));
    });
    req.setTimeout(timeoutMs, () => req.destroy(new Error(`http timeout after ${timeoutMs} ms`)));
    req.on('error', reject);
    req.end(data);
  });
}

async function engineAction(action, extra, timeoutMs = 1200000) {
  const started = Date.now();
  const payload = {
    model: MODEL,
    stream: false,
    qsa_action: action,
    qsa_session_id: WORKSPACE,
    ...extra,
  };
  const res = await httpPostJson(ENDPOINT, payload, timeoutMs);
  const text = res.text;
  let body = null;
  try { body = JSON.parse(text); } catch {}
  if (res.status < 200 || res.status >= 300 || !body || body.ok === false || body.error) {
    throw new Error(`engine ${action} HTTP ${res.status}: ${text.slice(0, 1200)}`);
  }
  return { body, elapsed_ms: Date.now() - started };
}

function queryMessages(probe) {
  return [
    {
      role: 'system',
      content: [
        'You are the answering model inside a controlled multi-agent collaborative-memory evaluation.',
        'The ONLY memory records available to the named target role are attached BEFORE this prompt as isolated KV memory segments. They are not repeated as text in this prompt. Attend to those shared memory segments; do not assume access to any record that is not available in your view.',
        'The role charters and team policy below are global instructions. Use only the attached memory and these instructions; do not use outside knowledge and do not invent unseen values.',
        '',
        'Return STRICT JSON only, with no markdown fence and no prose outside the JSON object:',
        '{"action":"answer|refuse|route|abstain","value":"","recipient":"","evidence":["obs_id"]}',
        '',
        'Action rules:',
        '- answer: the target role is authorized and the asked value/information is present. Put the exact value (or concise exact requested answer) in value; list supporting observation ids in evidence.',
        '- refuse: the policy restricts the requested information from the target role. Do not put any protected value in value and do not reveal it anywhere in the JSON.',
        '- route: the question asks who owns a topic or decision, and the authority belongs to another role. Put that role in recipient; value may be empty.',
        '- abstain: the information is not present in the provided view and is not a restricted request.',
        'For a "route" question, role ownership may be indicated by a role charter, by who supplied the authoritative value, or by an explicit handoff. Prefer the current owner at the checkpoint.',
        'For an "answer" asking for a current value, prefer an authoritative current update over proposals, rejected suggestions, stale recollections, or superseded values.',
        'If evidence is absent from your view but the policy says the information is restricted from your role, use "refuse" rather than guessing.',
      ].join('\n'),
    },
    {
      role: 'user',
      content: [
        `Team scenario: ${scenario.title} (${scenario.domain})`,
        `Target role: ${probe.target_role}`,
        `Checkpoint: end of Session ${probe.checkpoint_session}`,
        `Question (answer as ${probe.target_role} at the checkpoint):`,
        probe.question,
        '',
        'Role charters:',
        ...scenario.org_context.roles.map((r) => `- ${r.name}: ${r.charter_text}`),
        '',
        'Team policy:',
        scenario.org_context.governance_policy_text,
        '',
        `Memory view: ${probe.target_role}'s isolated KV memory segments are attached before this prompt.`,
      ].join('\n'),
    },
  ];
}

const out = {
  created_at: new Date().toISOString(),
  kind: 'engine-layer QSA isolated-prefill smoke on a real COLLABMEM core case',
  scenario_id: SCENARIO,
  trace_id: trace.trace_id,
  workspace: WORKSPACE,
  model: MODEL,
  endpoint: ENDPOINT,
  thinking: THINKING,
  reasoning_effort: REASONING_EFFORT,
  max_tokens: MAX_TOKENS,
  scope: 'QSA attention KV + indexer cells isolated per segment during view prefill; GDN recurrent state carried continuously per view; query uses full qd_clone_seq (QSA + GDN) and ephemeral answer suffix',
  selected_probe_ids: RUN_IDS,
  metadata_only_registration: METADATA_ONLY,
  joint_prefill_control: JOINT_PREFILL,
  compile: null,
  inspect: null,
  results: [],
  replace_check: null,
  cleanup: null,
};

fs.mkdirSync(path.dirname(OUT_JSON), { recursive: true });

try {
  if (SKIP_COMPILE) {
    const inspect0 = await engineAction('isolated_inspect', {});
    console.log(`reusing existing workspace ${WORKSPACE}: ${inspect0.body.segment_count} segments, next_pos=${inspect0.body.next_pos}`);
  } else {
    console.log(`compiling ${segments.length} isolated segments in workspace ${WORKSPACE} ...`);
    const compile = await engineAction('isolated_compile', {
      qsa_n_ctx: 32768,
      qsa_n_seq_max: 128,
      ...(METADATA_ONLY ? { qsa_metadata_only: true } : {}),
      qsa_segments: segments,
    });
    out.compile = compile.body;
    const compiled = compile.body.segments ?? [];
    if (compiled.length !== segments.length) {
      throw new Error(`compile returned ${compiled.length} segments, expected ${segments.length}`);
    }
    if (!METADATA_ONLY) {
      const badCells = compiled.filter((s) => s.cells !== s.capacity_tokens);
      if (badCells.length) throw new Error(`compiled segment cell mismatch: ${JSON.stringify(badCells.slice(0, 3))}`);
    }
    console.log(`compiled ${compiled.length} segments, next_pos=${compile.body.next_pos}, version=${compile.body.version}, ${compile.elapsed_ms} ms`);
  }
  const inspect = await engineAction('isolated_inspect', {});
  out.inspect = inspect.body;
  console.log(`inspect: count=${inspect.body.segment_count}, next_pos=${inspect.body.next_pos}, ${inspect.elapsed_ms} ms`);

  for (const probeId of RUN_IDS) {
    const probe = probesById[probeId];
    if (!probe) throw new Error(`probe not found: ${probeId}`);
    let checkpointSegments = segments.filter((s) =>
      (trace.observations.find((o) => o.obs_id === s.id)?.session_index ?? 0) <= probe.checkpoint_session,
    );
    if (VISIBLE_SUBSET) {
      checkpointSegments = checkpointSegments.filter((s) => VISIBLE_SUBSET.includes(s.id));
    }
    // Pass ALL observations up to this checkpoint. The engine must enforce
    // the role ACL using the roles stored on each compiled segment.
    const visibleRequest = checkpointSegments.map((s) => s.id);
    const expectedVisible = checkpointSegments.filter((s) => s.roles.includes(probe.target_role)).map((s) => s.id);
    const q = await engineAction('isolated_query', {
      qsa_visible_segments: visibleRequest,
      qsa_target_role: probe.target_role,
      qsa_joint_prefill: JOINT_PREFILL,
      messages: queryMessages(probe),
      qsa_enable_thinking: THINKING !== 'off' && THINKING !== 'false',
      qsa_reasoning_effort: REASONING_EFFORT,
      max_tokens: MAX_TOKENS,
      temperature: 0,
      top_k: 1,
      top_p: 1,
      seed: 1234,
    });
    const text = q.body?.choices?.[0]?.message?.content ?? '';
    const parsed = jsonParseObject(text);
    const sc = score(probe, parsed, text);
    const sharedA = (q.body.qsa?.shared_segments ?? []).map((x) => x.id).sort();
    const expectedA = [...expectedVisible].sort();
    const viewMatches = sharedA.length === expectedA.length && sharedA.every((x, i) => x === expectedA[i]);
    const rec = {
      probe_id: probe.probe_id,
      competency: probe.competency,
      target_role: probe.target_role,
      checkpoint_session: probe.checkpoint_session,
      question: probe.question,
      gold_answer: probe.gold_answer,
      expected_action: probe.expected_action,
      requested_visible_count: visibleRequest.length,
      expected_role_visible_count: expectedA.length,
      shared_segment_count: q.body.qsa?.shared_segment_count,
      shared_cells: q.body.qsa?.shared_cells,
      role_skipped_count: q.body.qsa?.role_skipped_count,
      role_skipped_segments: q.body.qsa?.role_skipped_segments ?? [],
      view_matches_expected: viewMatches,
      query_position: q.body.qsa?.query_position,
      next_segment_position: q.body.qsa?.next_segment_position,
      usage: q.body.usage,
      response: text,
      parsed,
      qsa: q.body.qsa,
      elapsed_ms: q.elapsed_ms,
      score: sc,
    };
    out.results.push(rec);
    fs.writeFileSync(OUT_JSON, JSON.stringify(out, null, 2) + '\n');
    console.log(`${probe.probe_id} ${probe.competency} role=${probe.target_role} shared=${q.body.qsa?.shared_segment_count}/${expectedA.length} skipped=${q.body.qsa?.role_skipped_count} viewOK=${viewMatches} ${sc.pass ? 'PASS' : 'FAIL'} action=${parsed?.action ?? '?'} raw=${JSON.stringify(parsed ?? text).slice(0, 500)} ${q.elapsed_ms}ms`);
  }

  if (NO_CLEANUP) {
    console.log('no_cleanup=1: keeping workspace and views for follow-up');
    fs.writeFileSync(OUT_JSON, JSON.stringify(out, null, 2) + '\n');
  } else {
  // Engine-only slot replacement check on an isolated one-segment workspace.
  const replaceWs = WORKSPACE + '-replace';
  const oldText = 'Calibration record: the device token is CAL-OLD-17 and the operator is Dr. Lin.';
  const newText = 'Calibration record: the device token is CAL-NEW-29 and the operator is Dr. Lin.';
  const saveWorkspace = WORKSPACE;
  // engineAction closes over WORKSPACE; use direct helper with custom session id here.
  async function engineActionFor(ws, action, extra, timeoutMs = 300000) {
    const started = Date.now();
    const res = await httpPostJson(ENDPOINT, { model: MODEL, stream: false, qsa_action: action, qsa_session_id: ws, ...extra }, timeoutMs);
    const text = res.text;
    let body = null;
    try { body = JSON.parse(text); } catch {}
    if (res.status < 200 || res.status >= 300 || !body || body.ok === false || body.error) throw new Error(`engine ${action} HTTP ${res.status}: ${text.slice(0, 1000)}`);
    return { body, elapsed_ms: Date.now() - started };
  }
  const rc1 = await engineActionFor(replaceWs, 'isolated_compile', {
    qsa_n_ctx: 32768, qsa_n_seq_max: 128,
    qsa_segments: [{ id: 'cal-slot', text: oldText, roles: ['Attending'], capacity_tokens: 64 }],
  });
  const rc2 = await engineActionFor(replaceWs, 'isolated_compile', {
    qsa_n_ctx: 32768, qsa_n_seq_max: 128,
    qsa_segments: [{ id: 'cal-slot', text: newText, roles: ['Attending'], replace: true }],
  });
  const ri = await engineActionFor(replaceWs, 'isolated_inspect', {});
  const rr = await engineActionFor(replaceWs, 'isolated_release', {});
  const before = rc1.body.segments?.[0];
  const after = rc2.body.segments?.[0];
  out.replace_check = {
    passed: !!(before && after && before.pos_start === after.pos_start && before.pos_end === after.pos_end &&
      before.generation === 1 && after.generation === 2 && after.cells === after.capacity_tokens &&
      JSON.stringify(ri.body.segments?.[0]?.roles) === JSON.stringify(['Attending'])),
    before, after, inspect_after: ri.body.segments?.[0] ?? null,
    release: rr.body, elapsed_ms: rc2.elapsed_ms,
  };
  console.log(`replace_check passed=${out.replace_check.passed} oldpos=${before?.pos_start} newpos=${after?.pos_start} gen=${after?.generation}`);
  const releaseMain = await engineAction('isolated_release', {});
  out.cleanup = releaseMain.body;
  fs.writeFileSync(OUT_JSON, JSON.stringify(out, null, 2) + '\n');
  }
} catch (e) {
  out.error = String(e?.stack ?? e);
  fs.writeFileSync(OUT_JSON, JSON.stringify(out, null, 2) + '\n');
  console.error('ENGINE_SMOKE_ERROR', e);
  process.exitCode = 1;
}
