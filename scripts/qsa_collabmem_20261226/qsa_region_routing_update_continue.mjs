// Resume after fresh TaskB workspace compile: sync it, then run region probes
// on persistent (already gen2) and fresh, compare.
import fs from 'node:fs'; import path from 'node:path'; import http from 'node:http';
const ENDPOINT='http://127.0.0.1:8081/v1/chat/completions', MODEL='qwen4-35b-a3b';
const OUT=path.resolve('experiments/qsa_region_routing_update_compare_results.json');
const out=JSON.parse(fs.readFileSync(OUT,'utf8')); const pw=out.persistent_workspace, fw=out.fresh_workspace;
const AGENTS={
  agent_fields:'Using the CURRENT TASK BLOCK, return one strict JSON object with keys task_id, project_code, priority_threshold, duty_desk. No markdown or extra text.',
  agent_classify:'Using the CURRENT TASK BLOCK, classify a ticket with value 65 as exactly one word: ESCALATE or NORMAL.',
  agent_window:'Using the CURRENT TASK BLOCK, reply in one short line: <escalation_contact> | <review_window>.',
};
function postJson(obj,timeoutMs=900000){return new Promise((resolve,reject)=>{const u=new URL(ENDPOINT),data=Buffer.from(JSON.stringify(obj));const req=http.request({hostname:u.hostname,port:u.port||80,path:u.pathname+u.search,method:'POST',headers:{'Content-Type':'application/json','Content-Length':data.length}},res=>{const ch=[];res.on('data',c=>ch.push(c));res.on('end',()=>resolve({status:res.statusCode,text:Buffer.concat(ch).toString('utf8')}));});req.setTimeout(timeoutMs,()=>req.destroy(new Error('timeout')));req.on('error',reject);req.end(data);});}
async function engine(ws,action,extra={}){const t=Date.now();const r=await postJson({model:MODEL,stream:false,qsa_action:action,qsa_session_id:ws,...extra});let b=null;try{b=JSON.parse(r.text)}catch{}if(r.status<200||r.status>=300||!b||b.error)throw new Error(`${action} HTTP ${r.status}: ${r.text.slice(0,1800)}`);return{body:b,elapsed_ms:Date.now()-t};}
async function probes(w,label){const r={};for(const [id,prompt] of Object.entries(AGENTS)){const x=await engine(w,'region_selection_probe',{qsa_prefix_id:'prefix:system',qsa_state_id:'state:task',messages:[{role:'user',content:prompt}],qsa_probe_steps:2});r[id]={elapsed_ms:x.elapsed_ms,qsa:x.body.qsa};const s=x.body.qsa.steps[0];console.log(label,id,'step0 prefix/state/prompt=',[s.mean_fraction_topk_prefix,s.mean_fraction_topk_state,s.mean_fraction_topk_prompt].map(x=>x.toFixed(4)).join('/'));}return r;}
try{
  const qbase={qsa_prefix_id:'prefix:system',qsa_state_id:'state:task',qsa_enable_thinking:false,qsa_reasoning_effort:'off',temperature:0,top_k:1,top_p:1,seed:1,max_tokens:64};
  if(!out.fresh_round2_text){const x=await engine(fw,'persistent_state_query',{...qbase,messages:[{role:'user',content:AGENTS.agent_fields}]});out.fresh_round2_text=x.body.choices?.[0]?.message?.content;console.log('fresh synced text',out.fresh_round2_text);}
  console.log('\n-- persistent updated base (state gen2) --');out.persistent=await probes(pw,'persistent');
  console.log('\n-- fresh TaskB base --');out.fresh=await probes(fw,'fresh');
  out.comparison={};
  for(const id of Object.keys(AGENTS)){
    const a=out.persistent[id].qsa.steps[0],b=out.fresh[id].qsa.steps[0];
    const regs=['prefix','state','prompt'];const p={},f={},diff={};let tvd=0;
    for(const r of regs){p[r]=a['mean_fraction_topk_'+r];f[r]=b['mean_fraction_topk_'+r];diff[r]=p[r]-f[r];tvd+=Math.abs(diff[r]);}
    out.comparison[id]={persistent_step0:p,fresh_step0:f,diff_persistent_minus_fresh:diff,region_tvd:tvd/2};
    console.log('compare',id,JSON.stringify(out.comparison[id]));
  }
  out.passed=true;out.error=undefined;
  for(const w of [pw,fw]){try{await engine(w,'isolated_release',{})}catch{}}
  fs.writeFileSync(OUT,JSON.stringify(out,null,2)+'\n');console.log('REGION_ROUTING_UPDATE_COMPARE_DONE');
}catch(e){out.error=String(e?.stack??e);fs.writeFileSync(OUT,JSON.stringify(out,null,2)+'\n');console.error('REGION_ROUTING_CONTINUE_ERROR',e);process.exitCode=1;}
