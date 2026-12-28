"use strict";
function profile(vals) {
  const p=vals.slice();
  const max=Math.max(...p,1e-6);
  for(let i=0;i<p.length;i++)p[i]/=max;
  const mean=a=>a.reduce((s,n)=>s+n,0)/a.length;
  const mu=mean(p);
  const out=[mu,Math.sqrt(mean(p.map(v=>(v-mu)**2))),mean(p.map(v=>Number(v<.035)))];
  for(const stride of [1,2,3,5,8,13]){
    const d=p.slice(stride).map((v,i)=>v-p[i]);
    if(!d.length){out.push(0,0,0);continue;}
    out.push(mean(d.map(Math.abs)),mean(d.map(v=>v**3)),mean(d.map(v=>v*Math.abs(v))));
  }
  let start=-1,lines=0,shape=Array(10).fill(0);
  for(let i=0;i<=p.length;i++){
    if(p[i]>.05){if(start<0)start=i;continue;}
    if(start>=0&&i-start>=4&&i-start<=32){
      const slice=p.slice(start,i),peak=Math.max(...slice);
      for(let j=0;j<10;j++){
        const at=j*(slice.length-1)/9,lo=Math.floor(at),f=at-lo;
        shape[j]+=((1-f)*slice[lo]+f*slice[Math.ceil(at)])/peak;
      }
      lines++;
    }
    start=-1;
  }
  return out.concat(shape.map(v=>v/(lines||1)));
}
function classify(vector,model){
  const logits=[0,0,0,0];
  for(let k=0;k<4;k++){
    let x=vector.map((_,i)=>Math.min(6,Math.max(-6,(vector[(i+k*vector.length/4)%vector.length]-model.mean[i])/model.scale[i])));
    for(const [index,layer] of model.layers.entries()){
      if(index)x=x.map(a=>Math.max(0,a));
      x=layer.b.map((b,j)=>x.reduce((sum,a,i)=>sum+a*layer.w[i][j],b));
    }
    for(let i=0;i<4;i++)logits[i]+=x[(i+k)%4]/4;
  }
  const high=Math.max(...logits), conf=1/logits.map(x=>Math.exp(x-high)).reduce((a,b)=>a+b,0);
  return conf>=.5?logits.indexOf(high)*90:0;
}
function whiteCanvas(w,h){
  const canvas=document.createElement('canvas');
  canvas.width=Math.max(1,Math.round(w));canvas.height=Math.max(1,Math.round(h));
  const ctx=canvas.getContext('2d');ctx.fillStyle='white';ctx.fillRect(0,0,w,h);
  return canvas;
}
async function getAngle(image) {
  const ratio=Math.min(1,620/Math.max(image.width,image.height));
  const thumb=whiteCanvas(image.width*ratio,image.height*ratio);
  const w=thumb.width,h=thumb.height,g=thumb.getContext('2d');
  g.imageSmoothingQuality="high";g.drawImage(image,0,0,w,h);
  const data=g.getImageData(0,0,w,h).data;
  const lum=new Uint8Array(w*h),hist=new Uint32Array(256);
  for(let i=0;i<lum.length;i++){
    const j=i*4;lum[i]=Math.round(.299*data[j]+.587*data[j+1]+.114*data[j+2]);hist[lum[i]]++;
  }
  let low=0,high=255,n=Math.floor(w*h*.01);
  while(low<255&&n>=hist[low])n-=hist[low++];
  n=Math.floor(w*h*.01);
  while(high>0&&n>=hist[high])n-=hist[high--];
  if(high<=low)return 0;
  const rows=Array(h).fill(0),cols=Array(w).fill(0);
  for(let i=0;i<lum.length;i++){
    const ink=Math.min(1,Math.max(0,(high-lum[i])/(high-low)));
    rows[Math.floor(i/w)]+=ink/w;
    cols[i%w]+=ink/h;
  }
  const vector=[rows,cols,rows.slice().reverse(),cols.slice().reverse()].flatMap(profile);
  const weights=await fetch('./assets/rotation.json').then(r=>r.json());
  return classify(vector,weights);
}
const vendor=name=>new URL("./vendor/"+name,document.baseURI).href;
async function readFile(file,rotate) {
  if(!file.size||file.size>8388608)throw Error("Choose a nonempty file up to 8 MB.");
  const suffix=file.name.toLowerCase().split('.').pop();
  const pages=[];
  const add=(text,method="Text",correction=0)=>{
    pages.push({text:text.replace(/\r/g,'').trim(),method,correction});
    if(pages.length>24||pages.reduce((a,p)=>a+p.text.length,0)>100000)
      throw Error("Choose up to 24 pages and 100,000 characters.");
  };
  let ocr,scans=0;
  async function scan(canvas){
    if(++scans>6)throw Error("Choose a PDF with up to six scanned pages.");
    message("Reading scan "+scans+" on this device…");
    const angle=rotate?await getAngle(canvas):0;
    if(angle){
      const c=whiteCanvas(angle%180?canvas.height:canvas.width,angle%180?canvas.width:canvas.height);
      const ctx=c.getContext('2d');ctx.translate(c.width/2,c.height/2);
      ctx.rotate(-angle*Math.PI/180);ctx.drawImage(canvas,-canvas.width/2,-canvas.height/2);
      canvas=c;
    }
    if(!ocr){
      if(!globalThis.Tesseract)await import(vendor('tesseract.min.js'));
      ocr=await Tesseract.createWorker('eng',1,{
        workerPath:vendor('worker.min.js'),corePath:vendor('tesseract-core-lstm.wasm.js'),
        langPath:vendor(''),workerBlobURL:false,cacheMethod:'none'
      });
      await ocr.setParameters({tessedit_pageseg_mode:"6"});
    }
    const result=await ocr.recognize(canvas);
    add(result.data.text,"OCR",angle);
  }
  try {
    if(suffix==="txt"){
      const text=new TextDecoder("utf-8",{fatal:true}).decode(await file.arrayBuffer());
      for(const p of text.split("\f"))add(p);
    }else if(suffix==="pdf"){
      const pdf=await import(vendor("pdf.min.mjs"));
      pdf.GlobalWorkerOptions.workerSrc=vendor("pdf.worker.min.mjs");
      const job=pdf.getDocument({data:new Uint8Array(await file.arrayBuffer()),isEvalSupported:false,useSystemFonts:true});
      try{
        const doc=await job.promise;
        if(doc.numPages>24)throw Error("Choose a PDF with up to 24 pages.");
        for(let i=1;i<=doc.numPages;i++){
          const page=await doc.getPage(i), content=await page.getTextContent();
          const text=content.items.map(it=>(it.str||'')+(it.hasEOL?'\n':' ')).join('').trim();
          if(text)add(text);
          else{
            const size=page.getViewport({scale:1});
            const max=Math.max(size.width,size.height);
            if(!(max>0&&max<=16000))throw Error("Page has unsupported dimensions.");
            const viewport=page.getViewport({scale:Math.min(2.5,3000/max)});
            const canvas=whiteCanvas(viewport.width,viewport.height);
            await page.render({canvasContext:canvas.getContext('2d'),viewport}).promise;
            await scan(canvas);
          }
          page.cleanup();
        }
      }finally{await job.destroy();}
    } else if(["jpg","jpeg","png"].includes(suffix)){
      const img=await createImageBitmap(file);
      try{
        if(img.width*img.height>12000000)throw Error("Choose a scan up to 12 megapixels.");
        const canvas=whiteCanvas(img.width,img.height);
        canvas.getContext('2d').drawImage(img,0,0);
        await scan(canvas);
      }finally{img.close();}
    }else throw Error("Choose a PDF, TXT, PNG or JPG file.");
  }finally{if(ocr)await ocr.terminate();}
  if(!pages.some(p=>p.text))throw Error("No readable text. Try a clearer English document.");
  return pages;
}
