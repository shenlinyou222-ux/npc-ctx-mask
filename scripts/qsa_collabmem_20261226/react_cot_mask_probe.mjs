// Real ReAct trace (HotpotQA bridge question, two searches): compare next-token
// distributions at the final-answer request with all previous Thought blocks
// visible vs masked from QSA attention (actions/observations/system/task stay).
import fs from 'node:fs'; import path from 'node:path'; import http from 'node:http';
const ENDPOINT='http://127.0.0.1:8081/v1/chat/completions', MODEL='qwen4-35b-a3b';
const OUT=path.resolve('experiments/react_cot_mask_probe_results.json');
const tr=JSON.parse(fs.readFileSync(path.resolve('experiments/react_hotpot_trace_results.json'),'utf8'));

const segments=[];
function add(id,role,text){ if(text&&text.trim()) segments.push({id,role,text:text.trim()}); }
add('ctx_system','system',tr.system_prompt);
add('ctx_question','user',tr.dataset.question);
let thoughtCount=0;
for(const t of tr.turns){
  if(!t.action_query) continue;
  const txt=String(t.assistant||'');
  const ai=txt.search(/Action\s*:/i);
  const thought=(t.thought && t.thought.trim()) ? ('Thought: '+t.thought.trim()) : ('Thought:'+txt.split(/Action\s*:/i)[0].replace(/^Thought\s*:\s*/i,''));
  const action=ai>=0 ? txt.slice(ai).trim() : ('Action: search['+t.action_query+']');
  add('thought_'+thoughtCount,'assistant',thought);
  add('action_'+thoughtCount,'assistant',action);
  add('obs_'+thoughtCount,'user',t.observation||'');
  thoughtCount++;
}
console.log('segments',segments.map(s=>[s.id,s.role,s.text.length]));
function postJson(obj,timeoutMs=900000){return new Promise((resolve,reject)=>{const u=new URL(ENDPOINT),data=Buffer.from(JSON.stringify(obj));const req=http.request({hostname:u.hostname,port:u.port||80,path:u.pathname+u.search,method:'POST',headers:{'Content-Type':'application/json','Content-Length':data.length}},res=>{const ch=[];res.on('data',c=>ch.push(c));res.on('end',()=>resolve({status:res.statusCode,text:Buffer.concat(ch).toString('utf8')}));});req.setTimeout(timeoutMs,()=>req.destroy(new Error('timeout')));req.on('error',reject);req.end(data);});}
async function engine(ws,action,extra={}){const t=Date.now();const r=await postJson({model:MODEL,stream:false,qsa_action:action,qsa_session_id:ws,...extra});let b=null;try{b=JSON.parse(r.text)}catch{}if(r.status<200||r.status>=300||!b||b.error)throw new Error(`${action} HTTP ${r.status}: ${r.text.slice(0,1800)}`);return{body:b,elapsed_ms:Date.now()-t};}
const sys='Context above is a completed ReAct trace for a research question. The assistant turns include internal Thought blocks, tool Actions, and Observations. Now produce the final answer to the original question. Reply with exactly one line beginning "Final Answer:".';
const bodyOut={created_at:new Date().toISOString(),kind:'real ReAct multi-hop trace: full context vs all previous Thought blocks masked from QSA attention',model:MODEL,dataset:tr.dataset,segments:segments.map(s=>({id:s.id,role:s.role,chars:s.text.length})),hidden_segments:segments.filter(s=>s.id.startsWith('thought_')).map(s=>s.id)};
fs.mkdirSync(path.dirname(OUT),{recursive:true});
const ws='react-cot-mask-'+Date.now().toString(36); bodyOut.workspace=ws;
try{
  const cp=await engine(ws,'isolated_compile',{qsa_n_ctx:8192,qsa_n_seq_max:64,qsa_metadata_only:false,qsa_segments:segments.map(s=>({id:s.id,text:s.text,roles:['Attending']}))});
  bodyOut.compile_ms=cp.elapsed_ms; bodyOut.layout=cp.body.segments;
  console.log('compiled',cp.elapsed_ms,'ms layout',JSON.stringify(cp.body.segments));
  const probe=await engine(ws,'cot_mask_logit_probe',{qsa_hidden_segments:bodyOut.hidden_segments,messages:[{role:'user',content:sys}],qsa_probe_steps:8});
  bodyOut.probe=probe.body.qsa; bodyOut.probe_ms=probe.elapsed_ms;
  console.log('probe_ms',probe.elapsed_ms,'n_steps',probe.body.qsa.n_steps,'agree',probe.body.qsa.top1_agree_count);
  console.log('generated',JSON.stringify(probe.body.qsa.generated_text));
  console.log('metrics: meanTVD',probe.body.qsa.mean_tvd,'meanKL',probe.body.qsa.mean_kl,'meanJS',probe.body.qsa.mean_js);
  for(const s of probe.body.qsa.steps) console.log(`step${s.step} token=${JSON.stringify(s.piece)} top1 same=${s.top1_agree} pFull=${s.p_full_top1.toFixed(4)} pMasked=${s.p_masked_top1.toFixed(4)} KL=${s.kl_full_to_masked.toFixed(5)} TVD=${s.tvd.toFixed(5)}`);
  bodyOut.passed=true;
  try{bodyOut.cleanup=(await engine(ws,'isolated_release',{})).body}catch{}
  fs.writeFileSync(OUT,JSON.stringify(bodyOut,null,2)+'\n'); console.log('REACT_COT_MASK_PROBE_DONE');
}catch(e){bodyOut.error=String(e?.stack??e);fs.writeFileSync(OUT,JSON.stringify(bodyOut,null,2)+'\n');console.error('REACT_COT_MASK_PROBE_ERROR',e);process.exitCode=1;}
