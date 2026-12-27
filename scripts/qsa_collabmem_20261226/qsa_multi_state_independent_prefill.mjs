// Multiple small state blocks:
//   1) compile each block into its OWN sequence at final absolute positions
//      [0..24], [24..48], [48..72] (real prefill, mutually invisible by
//      construction; no metadata-only shortcut);
//   2) assemble their independently produced QSA KV/indexer cells into a fresh
//      main query sequence at those same absolute positions (qd_share only;
//      no re-prefill of state blocks), decode the prompt at qpos=72;
//   3) compare with a full joint-prefill control;
//   4) replace block B independently at the same extent (generation 2) and
//      assemble again; also assemble only B to show other blocks are absent.
//
// NOTE: direct assembly transfers QSA KV/indexer cells only.  Source GDN
// states are not combined; the fresh main sequence's GDN sees only the prompt.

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
const WORKSPACE = args.workspace ?? `multistate-${Date.now().toString(36)}`;
const OUT = args.out ?? path.resolve('experiments/qsa_multi_state_independent_prefill_results.json');
const CAP = Number(args.capacity ?? 24);
const MAX_TOKENS = Number(args.max_tokens ?? 300);
const THINKING = args.thinking ?? 'off';
const EFFORT = args.reasoning_effort ?? 'off';

const BLOCKS = [
  { id: 'state:a', pos_start: 0, text: 'The stored value is amber.' },
  { id: 'state:b', pos_start: CAP, text: 'The stored value is BRAVO-52.' },
  { id: 'state:c', pos_start: 2 * CAP, text: 'The stored value is NightDesk.' },
];
const UPDATED_B = { id: 'state:b', text: 'The stored value is COBALT-77.' };
const IDS = BLOCKS.map((b) => b.id);

function postJson(url, obj, timeoutMs = 600000) {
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
  const cands = [raw.trim()];
  const fence = raw.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fence) cands.push(fence[1].trim());
  const a = raw.indexOf('{'), b = raw.lastIndexOf('}');
  if (a !== -1 && b > a) cands.push(raw.slice(a, b + 1));
  for (const c of cands) {
    try { const v = JSON.parse(c); if (v && typeof v === 'object' && !Array.isArray(v)) return v; } catch {}
  }
  return null;
}
function norm(s) { return String(s ?? '').toLowerCase().replace(/[\s_\-`*"'():;,.!?]/g, ''); }

const msgOrder = [
  { role: 'system', content: 'You are a memory assistant. Attached state blocks were independently prefilled in separate sequences and are now concatenated by increasing absolute position. Read the stored values from the attached KV blocks. Return strict JSON only.' },
  { role: 'user', content: 'The three attached state blocks are ordered from earlier to later position: first, second, third. Return strict JSON: {"first":"...","second":"...","third":"..."}. Put only each exact stored value.' },
];
const msgOnlyB = [
  { role: 'system', content: 'You are a memory assistant. Only the attached state block is present. Return strict JSON only.' },
  { role: 'user', content: 'What is the stored value in the attached state block? Return strict JSON: {"value":"..."}.' },
];
const msgAllValues = [
  { role: 'system', content: 'You are a memory assistant. Attached state blocks were independently prefilled and their QSA KV/indexer cells are assembled before this prompt. Return strict JSON only.' },
  { role: 'user', content: 'List every stored value present in the attached state blocks, exactly once each, in any order. Return strict JSON: {"values":["...","..."]}.' },
];
const genParams = {
  qsa_enable_thinking: THINKING !== 'off',
  qsa_reasoning_effort: EFFORT,
  temperature: 0, top_k: 1, top_p: 1, seed: 1234,
  max_tokens: MAX_TOKENS,
};

const out = {
  created_at: new Date().toISOString(),
  kind: 'multiple independently prefilled state blocks -> direct QSA assembly -> main query',
  workspace: WORKSPACE, model: MODEL,
  config: { capacity: CAP, positions: [0, CAP, 2 * CAP], qpos: 3 * CAP, thinking: THINKING, max_tokens: MAX_TOKENS },
  blocks_initial: BLOCKS, updated_b: UPDATED_B,
  stages: {},
};
fs.mkdirSync(path.dirname(OUT), { recursive: true });

try {
  // 1. REAL isolated prefill (metadata_only omitted/false): three separate source sequences.
  const comp = await engine('isolated_compile', {
    qsa_n_ctx: 32768, qsa_n_seq_max: 128,
    qsa_segments: BLOCKS.map((b) => ({
      id: b.id, text: b.text, pos_start: b.pos_start, capacity_tokens: CAP, roles: ['Attending'],
    })),
  });
  const insp0 = await engine('isolated_inspect', {});
  out.stages.compile_three_independent = { elapsed_ms: comp.elapsed_ms, inspect: insp0.body };
  const segs0 = Object.fromEntries(insp0.body.segments.map((s) => [s.id, s]));
  out.stages.compile_three_independent.source_cells = Object.fromEntries(Object.entries(segs0).map(([id, s]) => [id, s.cells]));
  out.stages.compile_three_independent.next_pos = insp0.body.next_pos;
  console.log('compiled independent source sequences:', JSON.stringify(Object.fromEntries(Object.entries(segs0).map(([id, s]) => [id, { pos: [s.pos_start, s.pos_end], cells: s.cells, real: s.real_tokens }]))), 'next_pos', insp0.body.next_pos);

  const scoreOrder = (raw) => {
    const p = parseJsonObject(raw);
    return {
      parsed: p,
      first_amber: norm(p?.first).includes('amber'),
      second_bravo: norm(p?.second).includes('bravo52'),
      third_nightdesk: norm(p?.third).includes('nightdesk'),
    };
  };
  const scoreUpdate = (raw) => {
    const p = parseJsonObject(raw);
    return {
      parsed: p,
      first_amber: norm(p?.first).includes('amber'),
      second_cobalt: norm(p?.second).includes('cobalt77'),
      third_nightdesk: norm(p?.third).includes('nightdesk'),
    };
  };

  // 2. Direct assembly of the three independent cells for main; no re-prefill of blocks.
  const asm1 = await engine('isolated_assemble_query', {
    qsa_visible_segments: IDS, qsa_target_role: 'Attending', messages: msgOrder, ...genParams,
  });
  const raw1 = asm1.body.choices?.[0]?.message?.content ?? '';
  const chk1 = scoreOrder(raw1);
  out.stages.assemble_before_update = {
    elapsed_ms: asm1.elapsed_ms, raw: raw1, checks: chk1,
    passed: Object.values(chk1).filter((x) => typeof x === 'boolean').every(Boolean),
    qsa: asm1.body.qsa, usage: asm1.body.usage,
  };
  console.log('assembled BEFORE update:', asm1.elapsed_ms, 'ms', JSON.stringify(chk1), 'raw=', raw1.slice(0, 500));

  // 2b. Same assembled three blocks, order-insensitive retrieval: are all values present at all?
  const all1 = await engine('isolated_assemble_query', {
    qsa_visible_segments: IDS, qsa_target_role: 'Attending', messages: msgAllValues, ...genParams,
  });
  const rawAll1 = all1.body.choices?.[0]?.message?.content ?? '';
  const pAll1 = parseJsonObject(rawAll1);
  const valsAll1 = String(JSON.stringify(pAll1?.values ?? '')).toLowerCase();
  out.stages.assemble_all_values_before = {
    elapsed_ms: all1.elapsed_ms, raw: rawAll1, parsed: pAll1,
    contains_amber: norm(valsAll1).includes('amber'),
    contains_bravo: norm(valsAll1).includes('bravo52'),
    contains_nightdesk: norm(valsAll1).includes('nightdesk'),
    qsa: all1.body.qsa,
  };
  console.log('assembled ALL VALUES before:', rawAll1.slice(0, 400));

  // 3. Full joint-prefill control on the same three blocks and prompt.
  const ctl1 = await engine('isolated_query', {
    qsa_visible_segments: IDS, qsa_target_role: 'Attending', qsa_joint_prefill: true, messages: msgOrder, ...genParams,
  });
  const rawCtl1 = ctl1.body.choices?.[0]?.message?.content ?? '';
  const chkCtl1 = scoreOrder(rawCtl1);
  out.stages.joint_control_before_update = {
    elapsed_ms: ctl1.elapsed_ms, raw: rawCtl1, checks: chkCtl1,
    passed: Object.values(chkCtl1).filter((x) => typeof x === 'boolean').every(Boolean),
    qsa: ctl1.body.qsa, usage: ctl1.body.usage,
  };
  console.log('joint control BEFORE update:', ctl1.elapsed_ms, 'ms', JSON.stringify(chkCtl1), 'raw=', rawCtl1.slice(0, 500));

  // 4. Replace only B at the same independent extent; A and C sources untouched.
  const rep = await engine('isolated_compile', {
    qsa_segments: [{ id: UPDATED_B.id, text: UPDATED_B.text, roles: ['Attending'], replace: true }],
  });
  const insp1 = await engine('isolated_inspect', {});
  const segs1 = Object.fromEntries(insp1.body.segments.map((s) => [s.id, s]));
  out.stages.replace_b = {
    elapsed_ms: rep.elapsed_ms,
    inspect: insp1.body,
    positions_unchanged: segs1['state:b'].pos_start === CAP && segs1['state:b'].pos_end === 2 * CAP,
    generation: segs1['state:b'].generation,
    a_pos_end: segs1['state:a'].pos_end, c_pos_start: segs1['state:c'].pos_start,
    b_cells: segs1['state:b'].cells, view_count: insp1.body.view_count,
  };
  console.log('replace B:', JSON.stringify(out.stages.replace_b.positions_unchanged), 'gen', insp1.body.segments.find((s) => s.id === 'state:b').generation, 'pos', segs1['state:b'].pos_start, segs1['state:b'].pos_end, 'cells', segs1['state:b'].cells, 'views', insp1.body.view_count);

  // 5. Assemble again after B update; A and C were not re-prefilled.
  const asm2 = await engine('isolated_assemble_query', {
    qsa_visible_segments: IDS, qsa_target_role: 'Attending', messages: msgOrder, ...genParams,
  });
  const raw2 = asm2.body.choices?.[0]?.message?.content ?? '';
  const chk2 = scoreUpdate(raw2);
  out.stages.assemble_after_update = {
    elapsed_ms: asm2.elapsed_ms, raw: raw2, checks: chk2,
    passed: Object.values(chk2).filter((x) => typeof x === 'boolean').every(Boolean),
    qsa: asm2.body.qsa, usage: asm2.body.usage,
  };
  console.log('assembled AFTER update:', asm2.elapsed_ms, 'ms', JSON.stringify(chk2), 'raw=', raw2.slice(0, 500));

  const all2 = await engine('isolated_assemble_query', {
    qsa_visible_segments: IDS, qsa_target_role: 'Attending', messages: msgAllValues, ...genParams,
  });
  const rawAll2 = all2.body.choices?.[0]?.message?.content ?? '';
  const pAll2 = parseJsonObject(rawAll2);
  const valsAll2 = String(JSON.stringify(pAll2?.values ?? '')).toLowerCase();
  out.stages.assemble_all_values_after = {
    elapsed_ms: all2.elapsed_ms, raw: rawAll2, parsed: pAll2,
    contains_amber: norm(valsAll2).includes('amber'),
    contains_cobalt: norm(valsAll2).includes('cobalt77'),
    contains_nightdesk: norm(valsAll2).includes('nightdesk'),
    qsa: all2.body.qsa,
  };
  console.log('assembled ALL VALUES after:', rawAll2.slice(0, 400));

  // 6. Assemble only B: other values must not leak into the assembled main context.
  const asmOnlyB = await engine('isolated_assemble_query', {
    qsa_visible_segments: ['state:b'], qsa_target_role: 'Attending', messages: msgOnlyB, ...genParams,
  });
  const rawB = asmOnlyB.body.choices?.[0]?.message?.content ?? '';
  out.stages.assemble_only_b = {
    elapsed_ms: asmOnlyB.elapsed_ms, raw: rawB, qsa: asmOnlyB.body.qsa,
    contains_cobalt: norm(rawB).includes('cobalt77'),
    contains_other_values: norm(rawB).includes('amber') || norm(rawB).includes('nightdesk'),
  };
  console.log('assembled ONLY B:', rawB.slice(0, 300));

  out.passed = out.stages.assemble_before_update.passed && out.stages.assemble_after_update.passed
    && out.stages.replace_b.positions_unchanged && out.stages.replace_b.generation === 2
    && out.stages.assemble_only_b.contains_cobalt && !out.stages.assemble_only_b.contains_other_values
    && out.stages.assemble_all_values_before.contains_amber && out.stages.assemble_all_values_before.contains_bravo
    && out.stages.assemble_all_values_before.contains_nightdesk
    && out.stages.assemble_all_values_after.contains_amber && out.stages.assemble_all_values_after.contains_cobalt
    && out.stages.assemble_all_values_after.contains_nightdesk;
  out.summary = {
    passed: out.passed, assemble_before: chk1, joint_control_before: chkCtl1, assemble_after: chk2,
    all_values_before: {
      amber: out.stages.assemble_all_values_before.contains_amber,
      bravo: out.stages.assemble_all_values_before.contains_bravo,
      nightdesk: out.stages.assemble_all_values_before.contains_nightdesk,
    },
    all_values_after: {
      amber: out.stages.assemble_all_values_after.contains_amber,
      cobalt: out.stages.assemble_all_values_after.contains_cobalt,
      nightdesk: out.stages.assemble_all_values_after.contains_nightdesk,
    },
  };
  const rel = await engine('isolated_release', {});
  out.cleanup = rel.body;
  fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
  console.log('PASSED', out.passed, JSON.stringify(out.summary));
  if (!out.passed) process.exitCode = 1;
} catch (e) {
  out.error = String(e?.stack ?? e);
  try { const rel = await engine('isolated_release', {}); out.cleanup = rel.body; } catch {}
  fs.writeFileSync(OUT, JSON.stringify(out, null, 2) + '\n');
  console.error('MULTISTATE_ERROR', e);
  process.exitCode = 1;
}
