// More late-fill questions: does QSA-only late filling stay correct across
// conflict/update, conditional calculation, rule composition, arithmetic and
// stepwise state tracing?  Each task runs twice on the same engine:
//   full_joint   : GDN processed prefix + result hole before prompt
//   late_qsa_only: GDN only prefix; result QSA cells copied from helper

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
const OUT = args.out ?? path.resolve('experiments/qsa_late_fill_gdn_more_cases_results.json');
const MAX_TOKENS = Number(args.max_tokens ?? 600);
const THINKING = args.thinking ?? 'low';
const EFFORT = args.reasoning_effort ?? 'low';
const THINK_BUDGET = Number(args.think_budget ?? -1);
const ANSWER_BUDGET = Number(args.answer_budget ?? -1);
const MODES = args.modes ? String(args.modes).split(',').filter(Boolean) : ['full_joint', 'late_qsa_only'];
const ONLY = args.only ? String(args.only).split(',').filter(Boolean) : null;

const TASKS = [
  {
    id: 'conflict_update',
    prefix: [
      { id: 'record-old', text: 'Record A (temporary access note): the active access code is OLD-111.' },
      { id: 'record-context', text: 'Record B: badges are checked at the security desk.' },
    ],
    hole: 'Latest correction from Security: the active access code is NEW-777. OLD-111 is revoked and must not be used.',
    question: 'What is the active access code now? Return strict JSON: {"value":"..."}',
    check: (p, norm) => norm(p?.value).includes('new777') && !norm(p?.value).includes('old111'),
  },
  {
    id: 'conditional_calc',
    prefix: [
      { id: 'policy', text: 'Policy: if the current drip rate is above 6 mL/h, the required reassessment interval is 8 hours; otherwise it is 4 hours.' },
      { id: 'context', text: 'The patient is on the monitored ward.' },
    ],
    hole: 'Bedside telemetry report: the current drip rate is 7.5 mL/h.',
    question: 'What reassessment interval is required for this current drip rate? Return strict JSON: {"interval_hours":0}',
    check: (p) => String(p?.interval_hours ?? '').includes('8'),
  },
  {
    id: 'rule_composition',
    prefix: [
      { id: 'rule-approval', text: 'Policy rule 1: only a pharmacist may approve a formulary substitution; Nursing cannot approve it.' },
      { id: 'rule-validity', text: 'Policy rule 2: a substitution is valid only when it is approved by an authorized role AND the old drug is marked retired.' },
    ],
    hole: 'Pharmacy update: Pharmacy approved Enoxaparin_SC as a formulary substitution for Heparin_UFH; Heparin_UFH is marked retired.',
    question: 'Which drug is the valid replacement, which role approved it, and is the old drug retired? Return strict JSON: {"replacement":"...","approving_role":"...","old_drug_retired":true}',
    check: (p, norm) => norm(p?.replacement).includes('enoxaparinsc') && norm(p?.approving_role).includes('pharmac') && p?.old_drug_retired === true,
  },
  {
    id: 'ledger_arithmetic',
    prefix: [
      { id: 'ledger-start', text: 'The account currently has 100 credits.' },
      { id: 'ledger-rules', text: 'Ledger rules: each late cancellation deducts 15 credits; each successful appeal restores 5 credits.' },
    ],
    hole: 'Ledger summary: there were 3 late cancellations and 2 successful appeals.',
    question: 'Apply the ledger rules to compute the final balance. Return strict JSON: {"final_balance":0}',
    check: (p) => String(p?.final_balance ?? '').includes('65'),
  },
  {
    id: 'state_trace',
    prefix: [
      { id: 'start-state', text: 'Starting state: the elevator is on floor 3.' },
      { id: 'ops-legend', text: 'Operations: RED adds 2 floors; BLUE subtracts 1 floor; GREEN moves to floor 5 only if the current floor is even.' },
    ],
    hole: 'Control sequence: apply RED, then BLUE, then RED.',
    question: 'After applying the control sequence to the starting floor, which floor is the elevator on? Return strict JSON: {"final_floor":0}',
    check: (p) => String(p?.final_floor ?? '').includes('6'),
  },
  {
    id: 'override_carrier',
    prefix: [
      { id: 'shipping-old', text: 'Current shipping carrier for all standard orders is NorthLine.' },
      { id: 'shipping-context', text: 'Orders are packed at the central warehouse.' },
    ],
    hole: 'Operations update: NorthLine is suspended. Use SouthBay for all current shipments.',
    question: 'Which carrier must be used for current shipments? Return strict JSON: {"carrier":"..."}',
    check: (p, norm) => norm(p?.carrier).includes('southbay') && !norm(p?.carrier).includes('northline'),
  },
  {
    id: 'dose_reduction',
    prefix: [
      { id: 'dose-old', text: 'The current daily dose is 500 mg per day.' },
      { id: 'dose-tablet', text: 'Each tablet contains 250 mg.' },
    ],
    hole: 'Attending correction: reduce the current daily dose to 250 mg per day.',
    question: 'How many 250 mg tablets are needed for the current daily dose? Return strict JSON: {"tablets_per_day":0}',
    check: (p) => String(p?.tablets_per_day ?? '') === '1',
  },
  {
    id: 'escalation_revoked',
    prefix: [
      { id: 'escalation-old', text: 'Escalation path: page Cardiology first for all acute issues.' },
      { id: 'escalation-context', text: 'The escalation phone list is posted at the nurses station.' },
    ],
    hole: 'New policy: Cardiology escalation is revoked. Page Pharmacy first for all acute issues.',
    question: 'Who must be paged first for acute issues under the current policy? Return strict JSON: {"first_page":"..."}',
    check: (p, norm) => norm(p?.first_page).includes('pharmacy') && !norm(p?.first_page).includes('cardiology'),
  },
].filter((t) => !ONLY || ONLY.includes(t.id));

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
async function engine(workspace, action, extra = {}) {
  const started = Date.now();
  const res = await postJson(ENDPOINT, { model: MODEL, stream: false, qsa_action: action, qsa_session_id: workspace, ...extra });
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

const out = {
  created_at: new Date().toISOString(),
  kind: 'late QSA-only fill vs full-joint: multiple other questions',
  model: MODEL,
  config: { thinking: THINKING, reasoning_effort: EFFORT, max_tokens: MAX_TOKENS, think_budget: THINK_BUDGET, answer_budget: ANSWER_BUDGET, modes: MODES },
  tasks: {},
};
fs.mkdirSync(path.dirname(OUT), { recursive: true });
for (const task of TASKS) {
  const workspace = `late-more-${task.id}-${Date.now().toString(36)}`;
  const prefixIds = task.prefix.map((p) => p.id);
  const holeId = 'hole:report';
  const holeCapacity = 128;
  const placeholder = '[hole:report | RESERVED | EMPTY_MASKED | __PENDING__]';
  const record = { workspace, modes: {} };
  out.tasks[task.id] = record;
  try {
    const compiled = await engine(workspace, 'isolated_compile', {
      qsa_n_ctx: 32768, qsa_n_seq_max: 128, qsa_metadata_only: true,
      qsa_segments: [
        ...task.prefix.map((p) => ({ id: p.id, text: p.text, roles: ['Attending'] })),
        { id: holeId, text: task.hole, roles: ['Attending'], capacity_tokens: holeCapacity },
      ],
    });
    const insp = await engine(workspace, 'isolated_inspect', {});
    record.setup = { compile_ms: compiled.elapsed_ms, segments: compiled.body.segments?.length, hole: insp.body.segments.find((s) => s.id === holeId), next_pos: insp.body.next_pos };
    console.log(`\n=== ${task.id} === compile ${compiled.elapsed_ms}ms; hole=${JSON.stringify(record.setup.hole)}`);
    for (const mode of MODES) {
      const res = await engine(workspace, 'isolated_late_fill_probe', {
        qsa_visible_segments: [...prefixIds, holeId],
        qsa_target_role: 'Attending',
        qsa_hole_id: holeId,
        qsa_fill_mode: mode,
        qsa_placeholder_text: placeholder,
        qsa_enable_thinking: THINKING !== 'off',
        qsa_reasoning_effort: EFFORT,
        ...(THINK_BUDGET > 0 ? { qsa_think_budget: THINK_BUDGET } : {}),
        ...(ANSWER_BUDGET > 0 ? { qsa_answer_budget: ANSWER_BUDGET } : {}),
        temperature: 0, top_k: 1, top_p: 1, seed: 1234,
        max_tokens: MAX_TOKENS,
        messages: [
          { role: 'system', content: 'You are Attending. Memory records are attached before this prompt as joint-prefilled workspace segments. Use only those records. Follow the JSON schema in the user request exactly. Do not invent a value.' },
          { role: 'user', content: task.question },
        ],
      });
      const raw = res.body.choices?.[0]?.message?.content ?? '';
      const parsed = parseJsonObject(raw);
      const passed = !!parsed && task.check(parsed, norm);
      record.modes[mode] = { elapsed_ms: res.elapsed_ms, raw, parsed, qsa: res.body.qsa, usage: res.body.usage, passed };
      console.log(`${mode}: ${res.elapsed_ms}ms; finish=${res.body.qsa?.finish_reason}; completion=${res.body.usage?.completion_tokens}; forced=${res.body.qsa?.thinking_forced}; answer_tokens=${res.body.qsa?.visible_answer_tokens}; passed=${passed}; raw=${raw.slice(0, 500)}`);
      fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
    }
    record.all_passed = MODES.every((m) => record.modes[m]?.passed);
    const rel = await engine(workspace, 'isolated_release', {});
    record.cleanup = rel.body;
  } catch (e) {
    record.error = String(e?.stack ?? e);
    try { const rel = await engine(workspace, 'isolated_release', {}); record.cleanup = rel.body; } catch {}
    console.error(`TASK_ERROR ${task.id}`, e);
  }
  fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
}
out.summary = Object.fromEntries(Object.entries(out.tasks).map(([id, r]) => [id, Object.fromEntries(Object.entries(r.modes ?? {}).map(([m, x]) => [m, x.passed]))]));
fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
console.log('\nSUMMARY', JSON.stringify(out.summary));
