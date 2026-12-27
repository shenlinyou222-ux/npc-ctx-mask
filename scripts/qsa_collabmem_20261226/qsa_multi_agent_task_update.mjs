// Multiple Qwen4 agents share a persistent base:
//   [ fixed SYSTEM PROMPT prefix (positions 0..128) ]
//   [ long TASK DESCRIPTION block (positions 128..640, capacity 512) ]
//   [ each agent prompt at/after qpos 640 ]
// Round 1: task A. After all agents answer, replace ONLY the task-description
// QSA block with task B (new isolated prefill), then round 2 asks the same
// agents. Compare round 2 with a fresh workspace that has only ever seen B.
import fs from 'node:fs'; import path from 'node:path'; import http from 'node:http';
const args=Object.fromEntries(process.argv.slice(2).map(x=>{const b=x.startsWith('--')?x.slice(2):x;const i=b.indexOf('=');return i<0?[b,true]:[b.slice(0,i),b.slice(i+1)];}));
const ENDPOINT=args.endpoint??'http://127.0.0.1:8081/v1/chat/completions', MODEL=args.model??'qwen4-35b-a3b';
const OUT=args.out??path.resolve('experiments/qsa_multi_agent_task_update_results.json');
const SYS=('You are a disciplined enterprise task executor. The CURRENT TASK BLOCK that follows after this instruction is the only authoritative task state. Use its task_id, project_code, priority_threshold, duty_desk, escalation_contact and review_window. Never use obsolete or previous task values. Follow the requested output format exactly; answer only with the requested value or JSON and never invent values.').trim();
const TASK_A=`CURRENT TASK BLOCK — TASK-ASH-31
Mission: route incoming harbor inspection tickets for the North Pier audit. This task block is the sole current state for all agents.
Authoritative parameters:
task_id: TASK-ASH-31
project_code: ORBIT-41
priority_threshold: 40
duty_desk: North Pier
escalation_contact: Dana
review_window: Monday 09:00
Operating procedure: Read all ticket fields against the current priority threshold. A ticket value greater than the threshold is classified ESCALATE; a value equal to or below the threshold is classified NORMAL. Route escalations to the duty desk and record the escalation contact. Use the exact review window shown above. For structured output return valid JSON with the requested keys and no prose. Do not quote obsolete task blocks, do not borrow parameters from other desks, and do not guess values that are absent from this block. Check the threshold arithmetic carefully before replying.`;
const TASK_B=`CURRENT TASK BLOCK — TASK-BIRCH-62
Mission: route eastern channel maintenance tickets for the East Boathouse audit. This task block is the sole current state for all agents.
Authoritative parameters:
task_id: TASK-BIRCH-62
project_code: VELVET-83
priority_threshold: 75
duty_desk: East Boathouse
escalation_contact: Marco
review_window: Thursday 14:00
Operating procedure: Read all ticket fields against the current priority threshold. A ticket value greater than the threshold is classified ESCALATE; a value equal to or below the threshold is classified NORMAL. Route escalations to the duty desk and record the escalation contact. Use the exact review window shown above. For structured output return valid JSON with the requested keys and no prose. Do not quote obsolete task blocks, do not borrow parameters from other desks, and do not guess values that are absent from this block. Check the threshold arithmetic carefully before replying.`;
const AGENTS={
  agent_fields:{prompt:'Using the CURRENT TASK BLOCK, return one strict JSON object with keys task_id, project_code, priority_threshold, duty_desk. No markdown or extra text.'},
  agent_classify:{prompt:'Using the CURRENT TASK BLOCK, classify a ticket with value 65 as exactly one word: ESCALATE or NORMAL.'},
  agent_window:{prompt:'Using the CURRENT TASK BLOCK, reply in one short line: <escalation_contact> | <review_window>.'},
};
function postJson(obj,timeoutMs=900000){return new Promise((resolve,reject)=>{const u=new URL(ENDPOINT),data=Buffer.from(JSON.stringify(obj));const req=http.request({hostname:u.hostname,port:u.port||80,path:u.pathname+u.search,method:'POST',headers:{'Content-Type':'application/json','Content-Length':data.length}},res=>{const ch=[];res.on('data',c=>ch.push(c));res.on('end',()=>resolve({status:res.statusCode,text:Buffer.concat(ch).toString('utf8')}));});req.setTimeout(timeoutMs,()=>req.destroy(new Error('timeout')));req.on('error',reject);req.end(data);});}
async function engine(ws,action,extra={}){const t=Date.now();const r=await postJson({model:MODEL,stream:false,qsa_action:action,qsa_session_id:ws,...extra});let b=null;try{b=JSON.parse(r.text)}catch{}if(r.status<200||r.status>=300||!b||b.error)throw new Error(`${action} HTTP ${r.status}: ${r.text.slice(0,1600)}`);return{body:b,elapsed_ms:Date.now()-t};}
function now(){return new Date().toISOString();}
const out={created_at:now(),kind:'multi-agent Qwen4 task-description KV block update confusion test',model:MODEL,system:{capacity:128,text:SYS},task_a:{capacity:512,text:TASK_A},task_b:{capacity:512,text:TASK_B},agents:AGENTS,rounds:[],baseline:{},checks:{}};
fs.mkdirSync(path.dirname(OUT),{recursive:true});
const ws=`multi-task-${Date.now().toString(36)}`, freshWs=`fresh-b-${Date.now().toString(36)}`;
out.workspace=ws;out.fresh_workspace=freshWs;
const qbase={qsa_target_role:'Attending',qsa_enable_thinking:false,qsa_reasoning_effort:'off',temperature:0,top_k:1,top_p:1,seed:11,max_tokens:96};
async function askAgents(w,r,phase){const t=Date.now();const results=await Promise.all(Object.entries(AGENTS).map(async([id,ag])=>{try{const x=await engine(w,'persistent_state_query',{qsa_prefix_id:'prefix:system',qsa_state_id:'state:task',...qbase,messages:[{role:'user',content:ag.prompt}]});const q=x.body.qsa;return{id,ok:true,elapsed_ms:x.elapsed_ms,text:x.body.choices?.[0]?.message?.content??'',finish_reason:x.body.choices?.[0]?.finish_reason,qsa:q};}catch(e){return{id,ok:false,error:String(e?.stack??e),elapsed_ms:0,text:''};}}));r[phase]={wall_ms:Date.now()-t,agents:Object.fromEntries(results.map(x=>[x.id,x]))};return r[phase];}
try{
  const c=await engine(ws,'isolated_compile',{qsa_n_ctx:8192,qsa_n_seq_max:64,qsa_metadata_only:false,qsa_segments:[
    {id:'prefix:system',text:SYS,pos_start:0,capacity_tokens:128,roles:['Attending']},
    {id:'state:task',text:TASK_A,pos_start:128,capacity_tokens:512,roles:['Attending']},
  ]});
  out.initial_compile_ms=c.elapsed_ms;out.initial_compile=c.body;
  const ins=await engine(ws,'isolated_inspect',{});out.layout=ins.body.segments?.map(s=>({id:s.id,pos_start:s.pos_start,pos_end:s.pos_end,capacity:s.capacity_tokens,real_tokens:s.real_tokens,generation:s.generation,cells:s.cells}));
  console.log('layout',JSON.stringify(out.layout));
  const r1={round:1,task:'A'};out.rounds.push(r1);
  await askAgents(ws,r1,'answers'); console.log('round1',JSON.stringify(Object.fromEntries(Object.entries(r1.answers.agents).map(([k,v])=>[k,v.text]))));
  fs.writeFileSync(OUT,JSON.stringify(out,null,2)+'\n');
  const rep=await engine(ws,'isolated_compile',{qsa_segments:[{id:'state:task',text:TASK_B,replace:true,roles:['Attending']}]});
  r1.after_update_state={state_update_ms:rep.elapsed_ms,compile:rep.body}; console.log('update to task B',rep.elapsed_ms,'ms');
  const r2={round:2,task:'B'};out.rounds.push(r2);
  await askAgents(ws,r2,'answers'); console.log('round2(updated)',JSON.stringify(Object.fromEntries(Object.entries(r2.answers.agents).map(([k,v])=>[k,v.text]))));
  fs.writeFileSync(OUT,JSON.stringify(out,null,2)+'\n');
  // fresh baseline: task B was never preceded by A
  const fc=await engine(freshWs,'isolated_compile',{qsa_n_ctx:8192,qsa_n_seq_max:64,qsa_metadata_only:false,qsa_segments:[
    {id:'prefix:system',text:SYS,pos_start:0,capacity_tokens:128,roles:['Attending']},
    {id:'state:task',text:TASK_B,pos_start:128,capacity_tokens:512,roles:['Attending']},
  ]});
  out.baseline.compile_ms=fc.elapsed_ms;
  await askAgents(freshWs,out.baseline,'answers'); console.log('baseline(fresh B)',JSON.stringify(Object.fromEntries(Object.entries(out.baseline.answers.agents).map(([k,v])=>[k,v.text]))));
  const aVals=['ORBIT-41','TASK-ASH-31','North Pier','Dana','Monday','40']; const bVals=['VELVET-83','TASK-BIRCH-62','East Boathouse','Marco','Thursday','75'];
  const clean=(s)=>String(s).replace(/[`\s]+/g,' ').trim();
  out.checks={};
  for(const [id,ag] of Object.entries(r1.answers.agents)){
    const t2=r2.answers.agents[id]?.text??'', tb=out.baseline.answers.agents[id]?.text??'';
    out.checks[id]={round1_text:ag.text,round2_text:t2,fresh_b_text:tb,round2_equals_fresh:clean(t2)===clean(tb),round2_contains_old_A: aVals.filter(v=>t2.includes(v)),round2_missing_B:bVals.filter(v=>!t2.includes(v))};
    console.log(id,'round2==fresh?',out.checks[id].round2_equals_fresh,'oldA leaks',out.checks[id].round2_contains_old_A);
  }
  out.passed=true;
  for(const w of [ws,freshWs]){try{await engine(w,'isolated_release',{})}catch{}}
  fs.writeFileSync(OUT,JSON.stringify(out,null,2)+'\n'); console.log('MULTI_AGENT_TASK_UPDATE_DONE');
}catch(e){out.error=String(e?.stack??e);fs.writeFileSync(OUT,JSON.stringify(out,null,2)+'\n');console.error('MULTI_AGENT_TASK_UPDATE_ERROR',e);process.exitCode=1;}
