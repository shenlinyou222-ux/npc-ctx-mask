// Re-run multi-agent task-update test with a LONG fixed system prefix and a
// SMALL mutable task block after it:
//   [ system/shared handbook prefix 0..2048  (real LongBench v2 text + fixed instruction) ]
//   [ mutable task description block 2048..2176 (capacity 128, compact task state) ]
//   [ 3 agents' prompts at qpos 2176 ]
// Compare (a) correctness after Task A -> Task B block only replace, and
// (b) cost against a baseline that rebuilds system+task from scratch each round.
import fs from 'node:fs'; import path from 'node:path'; import http from 'node:http';
const args=Object.fromEntries(process.argv.slice(2).map(x=>{const b=x.startsWith('--')?x.slice(2):x;const i=b.indexOf('=');return i<0?[b,true]:[b.slice(0,i),b.slice(i+1)];}));
const ENDPOINT=args.endpoint??'http://127.0.0.1:8081/v1/chat/completions', MODEL=args.model??'qwen4-35b-a3b';
const OUT=args.out??path.resolve('experiments/qsa_multi_agent_task_update_efficient_results.json');
const P_CAP=2048, B_CAP=128, NCTX=8192;
const item=JSON.parse(fs.readFileSync(path.resolve('experiments/data/longbench_v2_agent_history_item6_160k.json'),'utf8'));
const HANDBOOK=item.context_prefix_12000.slice(0,4800);
const SYSTEM=('Shared long-term operating handbook (fixed, shared by every agent; unrelated background reference):\n\n'+HANDBOOK+'\n\nEND OF HANDBOOK.\nEXECUTION RULES: The TASK BLOCK after this handbook is the only current task state. Use its task_id, project_code, priority_threshold, duty_desk, escalation_contact and review_window. Never use obsolete task values. Follow the user output format exactly.').trim();
const TASK_A='CURRENT TASK BLOCK — TASK-ASH-31\ntask_id: TASK-ASH-31\nproject_code: ORBIT-41\npriority_threshold: 40\nduty_desk: North Pier\nescalation_contact: Dana\nreview_window: Monday 09:00\nUse only this current task state. A ticket value above priority_threshold is ESCALATE; otherwise NORMAL. Never use previous task values. Answer only the requested format.';
const TASK_B='CURRENT TASK BLOCK — TASK-BIRCH-62\ntask_id: TASK-BIRCH-62\nproject_code: VELVET-83\npriority_threshold: 75\nduty_desk: East Boathouse\nescalation_contact: Marco\nreview_window: Thursday 14:00\nUse only this current task state. A ticket value above priority_threshold is ESCALATE; otherwise NORMAL. Never use previous task values. Answer only the requested format.';
const AGENTS={
  agent_fields:{prompt:'Using the CURRENT TASK BLOCK, return one strict JSON object with keys task_id, project_code, priority_threshold, duty_desk. No markdown or extra text.'},
  agent_classify:{prompt:'Using the CURRENT TASK BLOCK, classify a ticket with value 65 as exactly one word: ESCALATE or NORMAL.'},
  agent_window:{prompt:'Using the CURRENT TASK BLOCK, reply in one short line: <escalation_contact> | <review_window>.'},
};
function postJson(obj,timeoutMs=900000){return new Promise((resolve,reject)=>{const u=new URL(ENDPOINT),data=Buffer.from(JSON.stringify(obj));const req=http.request({hostname:u.hostname,port:u.port||80,path:u.pathname+u.search,method:'POST',headers:{'Content-Type':'application/json','Content-Length':data.length}},res=>{const ch=[];res.on('data',c=>ch.push(c));res.on('end',()=>resolve({status:res.statusCode,text:Buffer.concat(ch).toString('utf8')}));});req.setTimeout(timeoutMs,()=>req.destroy(new Error('timeout')));req.on('error',reject);req.end(data);});}
async function engine(ws,action,extra={}){const t=Date.now();const r=await postJson({model:MODEL,stream:false,qsa_action:action,qsa_session_id:ws,...extra});let b=null;try{b=JSON.parse(r.text)}catch{}if(r.status<200||r.status>=300||!b||b.error)throw new Error(`${action} HTTP ${r.status}: ${r.text.slice(0,1800)}`);return{body:b,elapsed_ms:Date.now()-t};}
const qbase={qsa_target_role:'Attending',qsa_enable_thinking:false,qsa_reasoning_effort:'off',temperature:0,top_k:1,top_p:1,seed:11,max_tokens:96};
const out={created_at:new Date().toISOString(),kind:'multi-agent task-block update with long fixed system prefix vs full rebuild baseline',model:MODEL,config:{system_capacity:P_CAP,task_capacity:B_CAP,system_real_source_chars:4800,note:'system = real LongBench v2 text excerpt + fixed execution rules; task block follows after system'},system_text:SYSTEM,task_a:TASK_A,task_b:TASK_B,agents:AGENTS,experiments:{}};
fs.mkdirSync(path.dirname(OUT),{recursive:true});
async function askAgents(w,stateId='state:task',phase='answers'){const t=Date.now();const rs=await Promise.all(Object.entries(AGENTS).map(async([id,ag])=>{const x=await engine(w,'persistent_state_query',{qsa_prefix_id:'prefix:system',qsa_state_id:stateId,...qbase,messages:[{role:'user',content:ag.prompt}]});return{id,ok:true,elapsed_ms:x.elapsed_ms,text:x.body.choices?.[0]?.message?.content??'',qsa:x.body.qsa};}));return{wall_ms:Date.now()-t,agents:Object.fromEntries(rs.map(x=>[x.id,x]))};}
const compile=[{id:'prefix:system',text:SYSTEM,pos_start:0,capacity_tokens:P_CAP,roles:['Attending']}];
async function fresh(name,taskText){const w=`${name}-${Date.now().toString(36)}`;const c=await engine(w,'isolated_compile',{qsa_n_ctx:NCTX,qsa_n_seq_max:64,qsa_metadata_only:false,qsa_segments:[...compile,{id:'state:task',text:taskText,pos_start:P_CAP,capacity_tokens:B_CAP,roles:['Attending']}]});const r={workspace:w,compile_ms:c.elapsed_ms,segments:c.body.segments};r.answers=await askAgents(w);return{w:r};}
try{
  // Persistent path
  const pw=`persistent-${Date.now().toString(36)}`; const pr={workspace:pw};
  const pc=await engine(pw,'isolated_compile',{qsa_n_ctx:NCTX,qsa_n_seq_max:64,qsa_metadata_only:false,qsa_segments:[...compile,{id:'state:task',text:TASK_A,pos_start:P_CAP,capacity_tokens:B_CAP,roles:['Attending']}]});
  pr.initial_compile_ms=pc.elapsed_ms; pr.initial_segments=pc.body.segments;
  const ins=await engine(pw,'isolated_inspect',{}); pr.layout=ins.body.segments;
  console.log('layout',JSON.stringify(pr.layout));
  pr.round1=await askAgents(pw); console.log('persistent round1',pr.round1.wall_ms,Object.fromEntries(Object.entries(pr.round1.agents).map(([k,v])=>[k,v.text])));
  const rep=await engine(pw,'isolated_compile',{qsa_segments:[{id:'state:task',text:TASK_B,replace:true,roles:['Attending']}]});
  pr.update_state_ms=rep.elapsed_ms; console.log('persistent update only task block',rep.elapsed_ms,'ms');
  pr.round2=await askAgents(pw); console.log('persistent round2',pr.round2.wall_ms,Object.fromEntries(Object.entries(pr.round2.agents).map(([k,v])=>[k,v.text])));
  pr.total_ms=pr.initial_compile_ms+pr.round1.wall_ms+pr.update_state_ms+pr.round2.wall_ms;
  out.experiments.persistent=pr;
  // Fresh baseline A (same as persistent initial; costs a full build)
  const bA=(await fresh('baseline-A',TASK_A)).w; out.experiments.baseline_round1=bA; console.log('baseline A compile',bA.compile_ms,'ms wall',bA.answers.wall_ms);
  // Fresh baseline B (rebuilds system+taskB from scratch)
  const bB=(await fresh('baseline-B',TASK_B)).w; out.experiments.baseline_round2=bB; console.log('baseline B compile',bB.compile_ms,'ms wall',bB.answers.wall_ms);
  // Checks
  const clean=s=>String(s).replace(/[`\s]+/g,' ').trim();
  const aVals=['ORBIT-41','TASK-ASH-31','North Pier','Dana','Monday','40']; const bVals=['VELVET-83','TASK-BIRCH-62','East Boathouse','Marco','Thursday','75'];
  out.checks={};
  for(const [id,v] of Object.entries(pr.round2.agents)){
    const freshText=bB.answers.agents[id]?.text??'';
    out.checks[id]={persistent_round2_text:v.text,fresh_baseline_B_text:freshText,equal:clean(v.text)===clean(freshText),old_A_values_found:aVals.filter(x=>v.text.includes(x)),missing_B_values:bVals.filter(x=>!v.text.includes(x))};
  }
  out.checks.round1_matches_baseline_A=Object.fromEntries(Object.keys(AGENTS).map(id=>[id,clean(pr.round1.agents[id].text)===clean(bA.answers.agents[id].text)]));
  out.summary={persistent_initial_build_ms:pr.initial_compile_ms,persistent_task_update_ms:pr.update_state_ms,persistent_round1_wall_ms:pr.round1.wall_ms,persistent_round2_wall_ms:pr.round2.wall_ms,persistent_two_rounds_total_ms:pr.total_ms,baseline_round1_compile_ms:bA.compile_ms,baseline_round1_wall_ms:bA.answers.wall_ms,baseline_round2_compile_ms:bB.compile_ms,baseline_round2_wall_ms:bB.answers.wall_ms,baseline_rebuild_saved_ms:bB.compile_ms-pr.update_state_ms,baseline_two_rounds_total_ms:bA.compile_ms+bA.answers.wall_ms+bB.compile_ms+bB.answers.wall_ms};
  out.passed=true;
  for(const w of [pw,bA.workspace,bB.workspace]){try{await engine(w,'isolated_release',{})}catch{}}
  fs.writeFileSync(OUT,JSON.stringify(out,null,2)+'\n'); console.log('EFFICIENT_MULTI_AGENT_TASK_UPDATE_DONE',JSON.stringify(out.summary));
}catch(e){out.error=String(e?.stack??e);fs.writeFileSync(OUT,JSON.stringify(out,null,2)+'\n');console.error('EFFICIENT_MULTI_AGENT_TASK_UPDATE_ERROR',e);process.exitCode=1;}
