"use strict";
// Equivalent to the Python word and char_wb cosine ranker on the included English fixtures.
function splitPassages(pages) {
  const rows=[];
  pages.forEach((page,i)=>{
    const lines=page.text.replace(/(\w)-\n(?=[a-z])/g,"$1").trim().split(/\r?\n/);
    if(lines.length>1 && lines[0].length<48 && !/[.!?]$/.test(lines[0])) lines[0]+="\n";
    for(const part of lines.join("\n").split(/(?<=[.!?])\s+|\n\s*\n/)){
      const text=part.trim().replace(/\s+/g," ");
      if(text.length<3) continue;
      for(let k=0;k<text.length;k+=700)rows.push({page:i+1,text:text.slice(k,k+700)});
    }
  });
  if(!rows.length||rows.length>2000) throw Error("Use a document with 1 to 2,000 readable passages.");
  return rows;
}
function wordFeatures(t){
  const words=(t.toLowerCase().match(/[\p{L}\p{N}_]+/gu)||[]).filter(w=>!stopWords.has(w));
  return words.concat(words.slice(1).map((w,i)=>words[i]+" "+w));
}
function charFeatures(t){
  const out=[];
  for(const w of t.toLowerCase().trim().split(/\s+/)){
    const s=" "+w+" ";
    for(let k=3;k<=5;k++){
      for(let i=0;i<=s.length-k;i++)out.push(s.slice(i,i+k));
      if(k>=s.length)break;
    }
  }
  return out;
}
function tfidf(rows,extract,maximum=Infinity) {
  const counts=new Map(),df=new Map();
  function frequencies(t){
    const m=new Map();
    for(const f of extract(t))m.set(f,(m.get(f)||0)+1);
    return m;
  }
  const tf=rows.map(row=>frequencies(row.text));
  for(const m of tf)for(const [k,v] of m){
    df.set(k,1+(df.get(k)||0));
    counts.set(k,v+(counts.get(k)||0));
  }
  if(df.size>maximum)for(const [k] of [...counts].sort((a,b)=>b[1]-a[1]).slice(maximum))df.delete(k);
  function normalize(m){
    let norm=0;
    for(const [k,n] of m){
      if(!df.has(k)){m.delete(k);continue}
      const v=(1+Math.log(n))*(Math.log((1+rows.length)/(1+df.get(k)))+1);
      m.set(k,v);norm+=v*v;
    }
    if(norm)for(const [k,v] of m)m.set(k,v/Math.sqrt(norm));
    return m;
  }
  const docs=tf.map(normalize);
  return question=>{
    const q=normalize(frequencies(question));
    return docs.map(d=>{
      let sim=0;
      const [little,big]=q.size<d.size?[q,d]:[d,q];
      for(const [k,v] of little)sim+=v*(big.get(k)||0);
      return sim;
    });
  };
}
function searchIndex(pages) {
  const rows=splitPassages(pages);
  const words=tfidf(rows,wordFeatures), chars=tfidf(rows,charFeatures,50000);
  const tokens=t=>new Set((t.toLowerCase().match(/[a-z0-9]+/g)||[]).filter(w=>!stopWords.has(w)));
  return question=>{
    const w=words(question),c=chars(question),terms=tokens(question);
    const hits=rows.map((r,i)=>{
      const set=tokens(r.text);
      const coverage=[...terms].filter(t=>set.has(t)).length/Math.max(1,terms.size);
      return {...r,score:(.55*w[i]+.45*c[i])*(.4+.6*coverage)};
    }).reverse().sort((a,b)=>b.score-a.score).filter(h=>h.score>.001).slice(0,3);
    for(const h of hits)h.score=Number(h.score.toFixed(4));
    const found=hits.length && hits[0].score>=.19;
    return {answer:found?{...hits[0],source:0}:null,sources:hits,mode:"search",
      note:found?"":"No strong match. Try words that appear in the document."};
  };
}
