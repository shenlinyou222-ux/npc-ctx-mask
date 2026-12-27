// Re-check whether the two-stage QSA-masked sequential view result depends on
// first use / rebuild / initial text.  Same tiny state blocks and prompt.
import fs from 'node:fs'; import path from 'node:path'; import http from 'node:http';
const ENDPOINT='http://127.0.0.1:8081/v1/chat/completions', MODEL='qwen4-35b-a3b';
const OUT=path.resolve('experiments/qsa_two_stage_recheck_results.json');
const A='The stored value is amber.', B='The stored value is BRAVO-52.', B2='The stored value is COBALT-77.', C='The stored value is NightDesk.', CAP=24;
const blocksFor=(b)=>[{id:'state:a',text:A},{id:'state:b',text:b},{id:'state:c',text:C}].map((x,i)=>({...x,pos_start:i*CAP,capacity_tokens:CAP,roles:['Attending']}));
const msg=[{role:'system',content:'You are a memory assistant. Three small state blocks are attached in order first, second, third. Return strict JSON only.'},{role:'user',content:'Return strict JSON: {"first":"...","second":"...","third":"..."} with the exact stored value of each attached state block.'}];
const gen={qsa_enable_thinking:false,qsa_reasoning_effort:'off',temperature:0,top_k:1,top_p:1,seed:1234,max_tokens:300};
function postJson(obj){return new Promise((resolve,reject)=>{const u=new URL(ENDPOINT),data=Buffer.from(JSON.stringify(obj));const req=http.request({hostname:u.hostname,port:u.port,path:u.pathname,method:'POST',headers:{'Content-Type':'application/json','Content-Length':data.length}},res=>{const ch=[];res.on('data',c=>ch.push(c));res.on('end',()=>resolve({status:res.statusCode,text:Buffer.concat(ch).toString('utf8')}))});req.setTimeout(300000,()=>req.destroy(new Error('timeout')));req.on('error',reject);req.end(data)})}
async function engine(ws,action,extra={}){const t=Date.now();const r=await postJson({model:MODEL,stream:false,qsa_action:action,qsa_session_id:ws,...extra});let b=null;try{b=JSON.parse(r.text)}catch{}if(r.status<200||r.status>=300||!b||b.error)throw new Error(`${action} ${r.status} ${r.text.slice(0,500)}`);return{body:b,ms:Date.now()-t}}
function parse(raw){if(!raw)return null;try{return JSON.parse(raw)}catch{const a=raw.indexOf('{'),b=raw.lastIndexOf('}');if(a>=0&&b>a){try{return JSON.parse(raw.slice(a,b+1))}catch{}}}return null}
const norm=s=>String(s??'').toLowerCase().replace(/[\s_\-`*"'():;,.!?]/g,'');
function score(raw,secondValue){const p=parse(raw);return{raw,parsed:p,first_amber:norm(p?.first).includes('amber'),second_ok:norm(p?.second).includes(norm(secondValue)),third_nightdesk:norm(p?.third).includes('nightdesk')}}
const out={created_at:new Date().toISOString(),cases:{}};
async function run(name,{b=B,queryCount=1,replaceSame=false,replaceText=null}={}){
  const ws=`recheck-${name}-${Date.now().toString(36)}`, rec={workspace:ws,queries:[]}; out.cases[name]=rec;
  await engine(ws,'isolated_compile',{qsa_n_ctx:32768,qsa_n_seq_max:128,qsa_metadata_only:true,qsa_segments:blocksFor(b)});
  if(replaceSame||replaceText!==null){const rep=await engine(ws,'isolated_compile',{qsa_metadata_only:true,qsa_segments:[{id:'state:b',text:replaceText??b,roles:['Attending'],replace:true}]});rec.replace={ms:rep.ms};}
  const secondValue=(replaceText??b).includes('COBALT')?'COBALT-77':'BRAVO-52';
  for(let i=0;i<queryCount;i++){const q=await engine(ws,'isolated_query',{qsa_visible_segments:['state:a','state:b','state:c'],qsa_target_role:'Attending',qsa_joint_prefill:false,messages:msg,...gen});const raw=q.body.choices?.[0]?.message?.content??'';const s=score(raw,secondValue);rec.queries.push({ms:q.ms,cacheHit:q.body.qsa?.view_cache_hit,finish:q.body.qsa?.finish_reason,...s});console.log(name,`q${i+1}`,q.ms+'ms',`cache=${q.body.qsa?.view_cache_hit}`,JSON.stringify({raw:s.raw,first:s.first_amber,second:s.second_ok,third:s.third_nightdesk}));}
  rec.passed=rec.queries.every(q=>q.first_amber&&q.second_ok&&q.third_nightdesk);
  try{rec.cleanup=(await engine(ws,'isolated_release',{})).body}catch{}
  fs.writeFileSync(OUT,JSON.stringify(out,null,2)+'\n');
}
try{
  await run('original_once',{b:B,queryCount:1});
  await run('original_twice',{b:B,queryCount:2});
  await run('original_replace_same_then_once',{b:B,replaceSame:true,queryCount:1});
  await run('cobalt_from_start_once',{b:B2,queryCount:1});
  await run('original_replace_cobalt_then_once',{b:B,replaceText:B2,queryCount:1});
  out.summary=Object.fromEntries(Object.entries(out.cases).map(([k,r])=>[k,{passed:r.passed,raws:r.queries.map(q=>q.raw)}]));
  fs.writeFileSync(OUT,JSON.stringify(out,null,2)+'\n');console.log('SUMMARY',JSON.stringify(out.summary));
}catch(e){out.error=String(e?.stack??e);fs.writeFileSync(OUT,JSON.stringify(out,null,2)+'\n');console.error('RECHECK_ERROR',e);process.exitCode=1}
