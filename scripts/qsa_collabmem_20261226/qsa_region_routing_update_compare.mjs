// Compare raw QSA indexer_top_k routing distributions in second round after
// Task A -> Task B block replace (persistent base) vs a fresh Task B base.
// Regions: fixed long system prefix / mutable task block / prompt+generated.
import fs from 'node:fs'; import path from 'node:path'; import http from 'node:http';
const args=Object.fromEntries(process.argv.slice(2).map(x=>{const b=x.startsWith('--')?x.slice(2):x;const i=b.indexOf('=');return i<0?[b,true]:[b.slice(0,i),b.slice(i+1)];}));
const ENDPOINT=args.endpoint??'http://127.0.0.1:8081/v1/chat/completions', MODEL=args.model??'qwen4-35b-a3b';
const OUT=args.out??path.resolve('experiments/qsa_region_routing_update_compare_results.json');
const P_CAP=2048,B_CAP=128,NCTX=8192;
const item=JSON.parse(fs.readFileSync(path.resolve('experiments/data/longbench_v2_agent_history_item6_160k.json'),'utf8'));
const HANDBOOK=item.context_prefix_12000.slice(0,4800);
const SYSTEM=('Shared long-term operating handbook (fixed, shared by every agent; unrelated background reference):\n\n'+HANDBOOK+'\n\nEND OF HANDBOOK.\nEXECUTION RULES: The TASK BLOCK after this handbook is the only current task state. Use its task_id, project_code, priority_threshold, duty_desk, escalation_contact and review_window. Never use obsolete task values. Follow the user output format exactly.').trim();
const TASK_A='CURRENT TASK BLOCK — TASK-ASH-31\ntask_id: TASK-ASH-31\nproject_code: ORBIT-41\npriority_threshold: 40\nduty_desk: North Pier\nescalation_contact: Dana\nreview_window: Monday 09:00\nUse only this current task state. A ticket value above priority_threshold is ESCALATE; otherwise NORMAL. Never use previous task values. Answer only the requested format.';
const TASK_B='CURRENT TASK BLOCK — TASK-BIRCH-62\ntask_id: TASK-BIRCH-62\nproject_code: VELVET-83\npriority_threshold: 75\nduty_desk: East Boathouse\nescalation_contact: Marco\nreview_window: Thursday 14:00\nUse only this current task state. A ticket value above priority_threshold is ESCALATE; otherwise NORMAL. Never use previous task values. Answer only the requested format.';
const AGENTS={
  agent_fields:'Using the CURRENT TASK BLOCK, return one strict JSON object with keys task_id, project_code, priority_threshold, duty_desk. No markdown or extra text.',
  agent_classify:'Using the CURRENT TASK BLOCK, classify a ticket with value 65 as exactly one word: ESCALATE or NORMAL.',
  agent_window:'Using the CURRENT TASK BLOCK, reply in one short line: <escalation_contact> | <review_window>.',
};
function postJson(obj,timeoutMs=900000){return new Promise((resolve,reject)=>{const u=new URL(ENDPOINT),data=Buffer.from(JSON.stringify(obj));const req=http.request({hostname:u.hostname,port:u.port||80,path:u.pathname+u.search,method:'POST',headers:{'Content-Type':'application/json','Content-Length':data.length}},res=>{const ch=[];res.on('data',c=>ch.push(c));res.on('end',()=>resolve({status:res.statusCode,text:Buffer.concat(ch).toString('utf8')}));});req.setTimeout(timeoutMs,()=>req.destroy(new Error('timeout')));req.on('error',reject);req.end(data);});}
async function engine(ws,action,extra={}){const t=Date.now();const r=await postJson({model:MODEL,stream:false,qsa_action:action,qsa_session_id:ws,...extra});let b=null;try{b=JSON.parse(r.text)}catch{}if(r.status<200||r.status>=300||!b||b.error)throw new Error(`${action} HTTP ${r.status}: ${r.text.slice(0,1800)}`);return{body:b,elapsed_ms:Date.now()-t};}
const out={created_at:new Date().toISOString(),kind:'raw QSA routing distribution after Task A -> Task B block update vs fresh Task B base',model:MODEL,layout:{system_capacity:P_CAP,task_capacity:B_CAP},results:{}};
fs.mkdirSync(path.dirname(OUT),{recursive:true});
async function probes(w,label){const r={};for(const [id,prompt] of Object.entries(AGENTS)){const x=await engine(w,'region_selection_probe',{qsa_prefix_id:'prefix:system',qsa_state_id:'state:task',messages:[{role:'user',content:prompt}],qsa_probe_steps:2});r[id]={elapsed_ms:x.elapsed_ms,qsa:x.body.qsa};const q=x.body.qsa;const s=q.steps[0];console.log(label,id,'step0 prefix/state/prompt=',[s.mean_fraction_topk_prefix,s.mean_fraction_topk_state,s.mean_fraction_topk_prompt].map(x=>x.toFixed(4)).join('/'),'tokens=',q.prompt_tokens);}return r;}
try{
  const pw=`routing-persistent-${Date.now().toString(36)}`; out.persistent_workspace=pw;
  const c=await engine(pw,'isolated_compile',{qsa_n_ctx:NCTX,qsa_n_seq_max:64,qsa_metadata_only:false,qsa_segments:[
    {id:'prefix:system',text:SYSTEM,pos_start:0,capacity_tokens:P_CAP,roles:['Attending']},
    {id:'state:task',text:TASK_A,pos_start:P_CAP,capacity_tokens:B_CAP,roles:['Attending']}]});
  out.persistent_initial_compile_ms=c.elapsed_ms; console.log('persistent initial compile',c.elapsed_ms,'ms');
  // trigger persistent base sync at generation 1, then update task block only to generation 2
  const warm=await engine(pw,'persistent_state_query',{qsa_prefix_id:'prefix:system',qsa_state_id:'state:task',qsa_enable_thinking:false,qsa_reasoning_effort:'off',temperature:0,top_k:1,top_p:1,seed:1,max_tokens:64,messages:[{role:'user',content:AGENTS.agent_fields}]});
  console.log('round1 text',warm.body.choices?.[0]?.message?.content);
  const rep=await engine(pw,'isolated_compile',{qsa_segments:[{id:'state:task',text:TASK_B,replace:true,roles:['Attending']}]});
  out.update_state_ms=rep.elapsed_ms; console.log('update state',rep.elapsed_ms,'ms');
  // Sync generation 2 with a second-round answer (also confirms correctness)
  const r2=await engine(pw,'persistent_state_query',{qsa_prefix_id:'prefix:system',qsa_state_id:'state:task',qsa_enable_thinking:false,qsa_reasoning_effort:'off',temperature:0,top_k:1,top_p:1,seed:1,max_tokens:64,messages:[{role:'user',content:AGENTS.agent_fields}]});
  out.persistent_round2_text=r2.body.choices?.[0]?.message?.content;
  console.log('persistent round2 text',out.persistent_round2_text);
  const fw=`routing-freshb-${Date.now().toString(36)}`; out.fresh_workspace=fw;
  const cf=await engine(fw,'isolated_compile',{qsa_n_ctx:NCTX,qsa_n_seq_max:64,qsa_metadata_only:false,qsa_segments:[
    {id:'prefix:system',text:SYSTEM,pos_start:0,capacity_tokens:P_CAP,roles:['Attending']},
    {id:'state:task',text:TASK_B,pos_start:P_CAP,capacity_tokens:B_CAP,roles:['Attending']}]});
  out.fresh_compile_ms=cf.elapsed_ms; console.log('fresh B compile',cf.elapsed_ms,'ms');
  console.log('\n-- persistent updated base (state gen2) --'); out.persistent=await probes(pw,'persistent');
  console.log('\n-- fresh TaskB base --'); out.fresh=await probes(fw,'fresh');
  // compare step0 region distributions and per-layer counts
  out.comparison={};
  for(const id of Object.keys(AGENTS)){
    const a=out.persistent[id].qsa.steps[0], b=out.fresh[id].qsa.steps[0];
    const regs=['prefix','state','prompt']; const p={}, f={}, diff={}; let tvd=0;
    for(const r of regs){p[r]=a[`mean_fraction_topk_${r}`]; f[r]=b[`mean_fraction_topk_${r}`]; diff[r]=p[r]-f[r]; tvd+=Math.abs(diff[r]);}
    out.comparison[id]={persistent_step0:p,fresh_step0:f,diff_persistent_minus_fresh:diff,region_tvd:tvd/2};
    console.log('compare',id,JSON.stringify(out.comparison[id]));
  }
  out.passed=true;
  for(const w of [pw,fw]){try{await engine(w,'isolated_release',{})}catch{}}
  fs.writeFileSync(OUT,JSON.stringify(out,null,2)+'\n'); console.log('REGION_ROUTING_UPDATE_COMPARE_DONE');
}catch(e){out.error=String(e?.stack??e);fs.writeFileSync(OUT,JSON.stringify(out,null,2)+'\n');console.error('REGION_ROUTING_UPDATE_COMPARE_ERROR',e);process.exitCode=1;}
