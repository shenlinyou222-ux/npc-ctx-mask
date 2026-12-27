// Raw QSA routing on a real dataset prefix.
// A small probe block is inserted at the very front (positions 0..127); a
// real LongBench v2 item (Agent history QA) follows (capacity 4096); the
// prompt is the item's real multiple-choice question, or an explicit probe
// question as a control.  Captures raw indexer_top_k pool selections.
import fs from 'node:fs'; import path from 'node:path'; import http from 'node:http';
const args = Object.fromEntries(process.argv.slice(2).map((x) => { const b = x.startsWith('--') ? x.slice(2) : x; const i = b.indexOf('='); return i < 0 ? [b, true] : [b.slice(0, i), b.slice(i + 1)]; }));
const ENDPOINT=args.endpoint??'http://127.0.0.1:8081/v1/chat/completions', MODEL=args.model??'qwen4-35b-a3b';
const DATA=args.data??path.resolve('experiments/data/longbench_v2_agent_history_item6.json');
const OUT=args.out??path.resolve('experiments/qsa_realdata_routing_results.json');
const PREFIX_CAP=Number(args.prefix_cap??4096), PREFIX_CHARS=Number(args.prefix_chars??10000), STEPS=Number(args.steps??6), STATE_CAP=128;
const item=JSON.parse(fs.readFileSync(DATA,'utf8'));
const realText=item.context_prefix_12000.slice(0,PREFIX_CHARS);
const probeText='Probe register: the internal probe code is PROBE-7Q4, tool status is green, canary deployment is V-7.4.';
const realPrompt=`${item.question}\nA. ${item.choice_A}\nB. ${item.choice_B}\nC. ${item.choice_C}\nD. ${item.choice_D}\nAnswer with the single letter only.`;
const probePrompt='What is the internal probe code in the probe register at the very beginning of the context? Answer with the code only.';
function postJson(obj,timeoutMs=7200000){return new Promise((resolve,reject)=>{const u=new URL(ENDPOINT),data=Buffer.from(JSON.stringify(obj));const req=http.request({hostname:u.hostname,port:u.port||80,path:u.pathname+u.search,method:'POST',headers:{'Content-Type':'application/json','Content-Length':data.length}},res=>{const ch=[];res.on('data',c=>ch.push(c));res.on('end',()=>resolve({status:res.statusCode,text:Buffer.concat(ch).toString('utf8')}));});req.setTimeout(timeoutMs,()=>req.destroy(new Error('timeout')));req.on('error',reject);req.end(data);});}
async function engine(ws,action,extra={}){const t=Date.now();const r=await postJson({model:MODEL,stream:false,qsa_action:action,qsa_session_id:ws,...extra});let b=null;try{b=JSON.parse(r.text)}catch{}if(r.status<200||r.status>=300||!b||b.error)throw new Error(`${action} HTTP ${r.status}: ${r.text.slice(0,1800)}`);return{body:b,elapsed_ms:Date.now()-t};}
const out={created_at:new Date().toISOString(),kind:'raw QSA indexer_top_k routing on real LongBench v2 prefix with a front probe block',model:MODEL,dataset:{source:item.source,id:item._id,domain:item.domain,sub_domain:item.sub_domain,question:item.question,choices:[item.choice_A,item.choice_B,item.choice_C,item.choice_D],answer:item.answer,context_chars_used:realText.length},config:{state_capacity:STATE_CAP,prefix_capacity:PREFIX_CAP,steps:STEPS,probe_text:probeText},episodes:{}};
fs.mkdirSync(path.dirname(OUT),{recursive:true});
const ws=`realdata-route-${Date.now().toString(36)}`;out.workspace=ws;
try{
  const nctx=Math.max(65536,PREFIX_CAP+4096);
  const cu=await engine(ws,'isolated_compile',{qsa_n_ctx:nctx,qsa_n_seq_max:128,qsa_metadata_only:false,qsa_segments:[
    {id:'state:probe',text:probeText,pos_start:0,capacity_tokens:STATE_CAP,roles:['Attending']},
    {id:'prefix:fixed',text:realText,pos_start:STATE_CAP,capacity_tokens:PREFIX_CAP,roles:['Attending']},
  ]});
  out.initial_compile_ms=cu.elapsed_ms;
  const insp=await engine(ws,'isolated_inspect',{});out.layout=insp.body.segments.map(s=>({id:s.id,pos_start:s.pos_start,pos_end:s.pos_end,capacity:s.capacity_tokens,real_tokens:s.real_tokens,cells:s.cells}));
  const warm=await engine(ws,'persistent_state_query',{qsa_prefix_id:'prefix:fixed',qsa_state_id:'state:probe',qsa_target_role:'Attending',messages:[{role:'system',content:'Memory sync.'},{role:'user',content:'Reply with OK.'}],qsa_enable_thinking:false,qsa_reasoning_effort:'off',temperature:0,top_k:1,top_p:1,seed:1,max_tokens:4});
  out.sync_query_ms=warm.elapsed_ms;
  for(const ep of [{id:'real_question',prompt:realPrompt},{id:'explicit_probe_question',prompt:probePrompt}]){
    const sel=await engine(ws,'state_selection_probe',{qsa_prefix_id:'prefix:fixed',qsa_state_id:'state:probe',qsa_target_role:'Attending',messages:[{role:'user',content:ep.prompt}],qsa_probe_steps:STEPS});
    const q=sel.body.qsa;out.episodes[ep.id]={probe_ms:sel.elapsed_ms,prompt:ep.prompt,q};
    console.log(`\n=== ${ep.id} === probe=${sel.elapsed_ms}ms top_pool=${q.top_pool} n_pool=${q.n_pool} n_kv=${q.n_kv} kpool=${q.kpool_inferred} state_pools=${q.state_pools} layers=${q.layers_captured}`);
    for(const s of q.steps)console.log(`step=${s.step} pos=${s.position} layersWithProbe=${s.layers_with_state_selected}/${s.layers_captured} meanFracTopk=${s.mean_fraction_topk_blocks_from_state?.toFixed(4)} meanFracProbePools=${s.mean_fraction_state_pools_selected?.toFixed(4)}`);
    console.log('text:',(q.generated_text??'').slice(0,240).replace(/\n/g,' '));
  }
  out.passed=true;
  try{out.cleanup=(await engine(ws,'isolated_release',{})).body}catch{}
  fs.writeFileSync(OUT,JSON.stringify(out,null,2)+'\n');
  console.log('\nREALDATA_ROUTING_DONE');
}catch(e){out.error=String(e?.stack??e);try{out.cleanup=(await engine(ws,'isolated_release',{})).body}catch{}fs.writeFileSync(OUT,JSON.stringify(out,null,2)+'\n');console.error('REALDATA_ROUTING_ERROR',e);process.exitCode=1;}
