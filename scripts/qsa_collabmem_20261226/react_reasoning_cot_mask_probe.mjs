// Corrected real ReAct CoT-mask probe using Qwen4's separate reasoning_content:
// hidden segments = reasoning_content only; visible content (condensed stage
// answer + Action), Observations, system, question remain visible.
import fs from 'node:fs'; import path from 'node:path'; import http from 'node:http';
const ENDPOINT='http://127.0.0.1:8081/v1/chat/completions', MODEL='qwen4-35b-a3b';
const OUT=path.resolve('experiments/react_reasoning_cot_mask_probe_results.json');
const tr=JSON.parse(fs.readFileSync(path.resolve('experiments/react_reasoning_trace_results.json'),'utf8'));
const segments=[];
function add(id,role,text){ if(text&&text.trim()) segments.push({id,role,text:text.trim()}); }
add('ctx_system','system',tr.system_prompt); add('ctx_question','user',tr.dataset.question);
let step=0;
for(const t of tr.turns){
  if(!t.action_query) continue; // only completed reasoning/action turns before final answer
  add('reasoning_'+step,'assistant',t.reasoning_content||'');
  add('visible_'+step,'assistant',t.content||'');
  add('obs_'+step,'user',t.observation||'');
  step++;
}
const hidden=segments.filter(s=>s.id.startsWith('reasoning_')).map(s=>s.id);
console.log('segments',segments.map(s=>[s.id,s.role,s.text.length]),'hidden',hidden);
function postJson(obj,timeoutMs=900000){return new Promise((resolve,reject)=>{const u=new URL(ENDPOINT),data=Buffer.from(JSON.stringify(obj));const req=http.request({hostname:u.hostname,port:u.port||80,path:u.pathname+u.search,method:'POST',headers:{'Content-Type':'application/json','Content-Length':data.length}},res=>{const ch=[];res.on('data',c=>ch.push(c));res.on('end',()=>resolve({status:res.statusCode,text:Buffer.concat(ch).toString('utf8')}));});req.setTimeout(timeoutMs,()=>req.destroy(new Error('timeout')));req.on('error',reject);req.end(data);});}
async function engine(ws,action,extra={}){const t=Date.now();const r=await postJson({model:MODEL,stream:false,qsa_action:action,qsa_session_id:ws,...extra});let b=null;try{b=JSON.parse(r.text)}catch{}if(r.status<200||r.status>=300||!b||b.error)throw new Error(`${action} HTTP ${r.status}: ${r.text.slice(0,1800)}`);return{body:b,elapsed_ms:Date.now()-t};}
const prompt='The ReAct trace above is complete. Now produce the final answer to the original question. Reply with one line beginning "Final Answer:".';
const out={created_at:new Date().toISOString(),kind:'real Qwen4 ReAct trace (reasoning_content separated): mask all hidden reasoning segments, keep visible answers/actions/observations',model:MODEL,dataset:tr.dataset,segments:segments.map(s=>({id:s.id,role:s.role,chars:s.text.length})),hidden_segments:hidden};
fs.mkdirSync(path.dirname(OUT),{recursive:true});
const ws='react-reason-mask-'+Date.now().toString(36); out.workspace=ws;
try{
  const cp=await engine(ws,'isolated_compile',{qsa_n_ctx:16384,qsa_n_seq_max:64,qsa_metadata_only:false,qsa_segments:segments.map(s=>({id:s.id,text:s.text,roles:['Attending']}))});
  out.compile_ms=cp.elapsed_ms; out.layout=cp.body.segments;
  console.log('compiled',cp.elapsed_ms,'ms total cells',cp.body.segments.reduce((a,s)=>a+s.capacity_tokens,0));
  const probe=await engine(ws,'cot_mask_logit_probe',{qsa_hidden_segments:hidden,messages:[{role:'user',content:prompt}],qsa_probe_steps:12});
  out.probe_ms=probe.elapsed_ms; out.probe=probe.body.qsa;
  console.log('probe_ms',probe.elapsed_ms,'n_steps',probe.body.qsa.n_steps,'agree',probe.body.qsa.top1_agree_count);
  console.log('generated',JSON.stringify(probe.body.qsa.generated_text));
  console.log('metrics: meanTVD',probe.body.qsa.mean_tvd,'meanKL',probe.body.qsa.mean_kl,'meanJS',probe.body.qsa.mean_js);
  for(const s of probe.body.qsa.steps) console.log(`step${s.step} token=${JSON.stringify(s.piece)} same=${s.top1_agree} pFull=${s.p_full_top1.toFixed(4)} pMasked=${s.p_masked_top1.toFixed(4)} KL=${s.kl_full_to_masked.toFixed(5)} TVD=${s.tvd.toFixed(5)}`);
  out.passed=true; try{out.cleanup=(await engine(ws,'isolated_release',{})).body}catch{}
  fs.writeFileSync(OUT,JSON.stringify(out,null,2)+'\n'); console.log('REACT_REASONING_COT_MASK_PROBE_DONE');
}catch(e){out.error=String(e?.stack??e);fs.writeFileSync(OUT,JSON.stringify(out,null,2)+'\n');console.error('REACT_REASONING_COT_MASK_PROBE_ERROR',e);process.exitCode=1;}
