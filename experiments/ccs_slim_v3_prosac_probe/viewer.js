(() => {
  "use strict";
  const cfg=JSON.parse(document.getElementById("experiment").textContent);
  const id=k=>document.getElementById(k);
  let block,raw,entry,indices,page=0,rev=0;
  const selectKeys=["model","dataset","scene","pair_id"];
  const body=id("points"), step=50;
  function array(x) {
    if (!x) return null;
    const bin=atob(x.b64), u=Uint8Array.from(bin,c=>c.charCodeAt(0));
    const types={"<f8":Float64Array,"<f4":Float32Array,"<i4":Int32Array,"<i8":BigInt64Array,"|u1":Uint8Array,"|b1":Uint8Array};
    if (!types[x.dtype]) throw new Error("Unsupported dtype "+x.dtype);
    return new types[x.dtype](u.buffer);
  }
  function options(el,values) {
    el.replaceChildren(...values.map(t=>new Option(t,t)));
  }
  function candidates(n) {
    return cfg.items.filter(r=>selectKeys.slice(0,n).every(k=>r[k]===id("sel_"+k).value));
  }
  async function choose(from) {
    const token=++rev;
    for(let i=from;i<selectKeys.length;i++){
      const k=selectKeys[i];options(id("sel_"+k),[...new Set(candidates(i).map(r=>r[k]))]);
    }
    const picked=candidates(4)[0];if(!picked)return;
    id("pairmeta").textContent="正在读取内嵌数组…";
    try {
      const src=atob(id(picked.block).textContent.trim());
      const bytes=Uint8Array.from(src,c=>c.charCodeAt(0));
      const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
      const loaded=JSON.parse(await new Response(stream).text());
      if(token!==rev)return;
      block=loaded;raw=Object.fromEntries(Object.entries(block.raw).map(([k,v])=>[k,array(v)]));
      options(id("method"),["原生匹配表",...block.methods.map(m=>m.row.method)]);
      id("pairmeta").textContent=JSON.stringify(block.data,null,2);
      changeMethod();
    } catch(e){if(token===rev)id("pairmeta").textContent=String(e);}
  }
  function changeMethod(){
    entry=block.methods.find(x=>x.row.method===id("method").value);
    indices=entry?array(entry.indices):raw.native_index;
    page=0;draw();
  }
  function draw(){
    const start=page*step,end=Math.min(indices.length,start+step);
    const estimate=entry&&array(entry.estimate_mask),recover=entry&&array(entry.recover_mask);
    const predicted=entry&&array(entry.predicted_error),valid=entry&&array(entry.prediction_valid);
    body.replaceChildren();
    for(let j=start;j<end;j++){
      const i=Number(indices[j]);
      const vals=[j,i,raw.pre_filter_live?Number(raw.pre_filter_live[i]):"—",raw.p[2*i],raw.p[2*i+1],raw.q[2*i],raw.q[2*i+1],raw.score[i],raw.sampson_px2[i],
        raw.sampson_valid[i],raw.epi_pass[i],raw.original_domain_valid[i],predicted?predicted[i]:"—",valid?valid[i]:"—",
        estimate?estimate[j]:"—",recover?recover[j]:"—"];
      const tr=document.createElement("tr");
      for(const v of vals){const td=document.createElement("td");td.textContent=String(v);tr.append(td);}
      body.append(tr);
    }
    id("range").textContent=(indices.length?start+1:0)+"–"+end+" / "+indices.length;
    id("prev").disabled=page===0;id("next").disabled=end>=indices.length;
    id("methodmeta").textContent=entry?JSON.stringify(entry.row,null,2):block.data.score_source;
  }
  selectKeys.forEach((k,i)=>id("sel_"+k).addEventListener("change",()=>choose(i+1)));
  id("method").addEventListener("change",changeMethod);
  id("prev").onclick=()=>{page--;draw();};id("next").onclick=()=>{page++;draw();};
  id("export").onclick=()=>{
    if(!block)return;
    const u=URL.createObjectURL(new Blob([JSON.stringify(block)],{type:"application/json"}));
    const a=document.createElement("a");a.href=u;a.download=block.data.model+"_"+block.data.uid+".json";a.click();
    setTimeout(()=>URL.revokeObjectURL(u),1500);
  };
  choose(0).then(async()=>{
    if(location.hash!=="#selftest" || !block)return;
    const sel=id("sel_pair_id");
    if(sel.options.length>1){sel.selectedIndex=1;await choose(4);}
    const wanted=id("sel_pair_id").value;
    const next=id("next");
    if (!next.disabled) {next.click();if(page!==1)return;}
    if(block.data.pair_id===wanted && body.children.length) document.documentElement.dataset.probeBrowser="PASS";
  });
})();
