// uji_waktu.mjs - Waktu respons lewat Chrome. Tidak menampilkan prediksi; hanya waktu, status, dan jumlah kecocokan.
//   node src/uji_waktu.mjs FOLDER online|lokal|online-pasien KELUAR.json [batas]
// online: 100 citra lewat mode Tunggal, 5x10 permintaan bersamaan, berkas salah. lokal: 30 seri lewat mode Per Pasien.
import {spawn, execSync} from 'child_process'; import fs from 'fs'; import http from 'http'; import path from 'path';
const F=path.resolve(process.argv[2]), MODE=process.argv[3], KELUAR=process.argv[4], N=+(process.argv[5]||1e9), AKAR=path.resolve(import.meta.dirname,'..');
const S=ms=>new Promise(r=>setTimeout(r,ms)), H=JSON.parse(fs.readFileSync(F+'/harapan.json','utf8')), CDP={online:9351,lokal:9352,'online-pasien':9353}[MODE];
const kuantil=(v,q)=>{const s=[...v].sort((a,b)=>a-b),i=(s.length-1)*q,l=Math.floor(i);return s.length?+(s[l]+(s[Math.min(l+1,s.length-1)]-s[l])*(i-l)).toFixed(2):null};
const ringkas=v=>({n:v.length,median:kuantil(v,.5),p95:kuantil(v,.95),min:kuantil(v,0),maks:kuantil(v,1)});
let be,situs; if(MODE==='lokal'){situs=http.createServer((q,r)=>{r.setHeader('content-type','text/html; charset=utf-8');r.end(fs.readFileSync(AKAR+'/index.html'))}).listen(5541,'127.0.0.1');
  be=spawn(AKAR+'/venv/Scripts/python.exe',['-B','-m','uvicorn','app:app','--port','8041','--log-level','error'],{cwd:AKAR+'/deploy_model',stdio:'ignore'});}
const API=MODE==='lokal'?'http://localhost:8041':'https://nathong-synapse-backend.hf.space';
const ch=spawn('C:/Program Files/Google/Chrome/Application/chrome.exe',['--headless=new','--remote-debugging-port='+CDP,'--user-data-dir='+F+'/profil_'+MODE,'--no-first-run','about:blank'],{stdio:'ignore'});
const O={mode:MODE,mulai:new Date().toISOString()};
try{
  let sehat; for(let i=0;i<240&&!sehat;i++){try{const r=await fetch(API+'/health');if(r.ok)sehat=await r.json()}catch{} if(!sehat)await S(500)} O.server=sehat;
  let t; for(let i=0;i<60&&!t;i++){await S(250);try{t=(await(await fetch(`http://127.0.0.1:${CDP}/json`)).json()).find(x=>x.type==='page')}catch{}}
  const ws=new WebSocket(t.webSocketDebuggerUrl); await new Promise(r=>ws.onopen=r); let n=0; const w={}; ws.onmessage=e=>{const m=JSON.parse(e.data);if(w[m.id]){w[m.id](m);delete w[m.id]}};
  const cmd=(method,params={})=>new Promise(r=>{w[++n]=r;ws.send(JSON.stringify({id:n,method,params}))});
  const js=async x=>{const r=(await cmd('Runtime.evaluate',{expression:`(async()=>{${x}})()`,awaitPromise:true,returnByValue:true})).result;if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails).slice(0,300));return r.result.value};
  const isi=async(id,files)=>{const o=(await cmd('Runtime.evaluate',{expression:`document.getElementById('${id}')`})).result.result.objectId;await cmd('DOM.setFileInputFiles',{files,objectId:o})};
  await cmd('Emulation.setDeviceMetricsOverride',{width:1280,height:900,deviceScaleFactor:1,mobile:false});
  await cmd('Page.navigate',{url:MODE==='lokal'?'http://localhost:5541/?api=8041':'https://synapseamq2026.com/'}); await S(5000);
  O.halaman=await js(`document.getElementById('introSkip')?.click();return location.href`);
  // penunjuk waktu berjalan di dalam halaman, supaya jeda alat uji tidak ikut terhitung
  await js(`window.T={tampil:()=>document.querySelector('.scan-view.active').id.replace('view-',''),sampai:(f,ms)=>new Promise((ok,no)=>{const a=performance.now(),k=()=>{const v=f();if(v)ok(v);else if(performance.now()-a>ms)no(Error('melewati batas waktu'));else setTimeout(k,10)};k()}),
    jaringan:()=>{const r=performance.getEntriesByType('resource').filter(e=>e.name.startsWith('${API}')).map(e=>({p:e.name.split('/').pop(),d:e.duration/1000}));performance.clearResourceTimings();return r}};performance.setResourceTimingBufferSize(5000)`);
  if(MODE==='online'){
    const tunggal=async f=>{await isi('fileInput',[f]);return js(`const Q=i=>document.getElementById(i);const r={};try{let v=await T.sampai(()=>['preview','error'].includes(T.tampil())&&T.tampil(),15000);
      if(v==='preview'){T.jaringan();const a=performance.now();Q('btnProcess').click();v=await T.sampai(()=>['gate','error'].includes(T.tampil())&&T.tampil(),90000);
       if(v==='gate'){r.clahe=document.querySelector('#gateActions .btn-primary').id==='gateClahe';document.querySelector('#gateActions .btn-primary').click();
        v=await T.sampai(()=>['clahe','result','error'].includes(T.tampil())&&T.tampil(),90000);if(v==='clahe'){Q('btnDetect').click();v=await T.sampai(()=>['result','error'].includes(T.tampil())&&T.tampil(),90000)}}
       r.layar=(performance.now()-a)/1000}
      r.akhir=v;r.jaringan=T.jaringan();if(v==='result')r.pos=Q('verdictTitle').textContent==='Terdeteksi Perdarahan Intrakranial';else r.pesan=Q('errTitle').textContent+' | '+Q('errMsg').textContent}catch(e){r.akhir='gagal';r.pesan=e.message}
      Q('btnReset').click();return r`)};
    await tunggal(F+'/seri/pasien_02/irisan_10.png');                                   // pemanasan, tidak dihitung
    const R=[]; for(const c of Object.keys(H.citra).slice(0,N)){const r=await tunggal(`${F}/citra/${c}.png`);R.push({c,...r});if(R.length%25===0)console.log(R.length)}
    const ok=R.filter(r=>r.akhir==='result'), d=ok.map(r=>r.jaringan.filter(x=>x.p==='detect').reduce((a,x)=>a+x.d,0));
    O.tunggal_100_citra={permintaan:R.length,berhasil:ok.length,gagal:R.filter(r=>r.akhir!=='result').map(r=>({c:r.c,pesan:r.pesan})),lewat_clahe:ok.filter(r=>r.clahe).length,
      detik_deteksi:ringkas(d),detik_semua_permintaan_server:ringkas(ok.map(r=>r.jaringan.reduce((a,x)=>a+x.d,0))),detik_di_layar:ringkas(ok.map(r=>r.layar)),
      detik_di_layar_tanpa_clahe:ringkas(ok.filter(r=>!r.clahe).map(r=>r.layar)),detik_di_layar_dengan_clahe:ringkas(ok.filter(r=>r.clahe).map(r=>r.layar)),
      deteksi_di_bawah_1_detik:d.filter(x=>x<1).length,keputusan_beda_dari_evaluasi:ok.filter(r=>r.pos!==H.citra[r.c].pos).length,jalur_beda_dari_evaluasi:ok.filter(r=>r.clahe!==H.citra[r.c].clahe).length};
    fs.writeFileSync(F+'/prediksi_online_LOKAL.json',JSON.stringify(R));
    // 5 permintaan bersamaan x 10
    const B=Object.keys(H.citra).slice(0,Math.min(50,N*5)); await js(`const i=document.createElement('input');i.type='file';i.multiple=true;i.id='ujiBanyak';document.body.append(i)`); await isi('ujiBanyak',B.map(c=>`${F}/citra/${c}.png`));
    const P=await js(`const f=[...document.getElementById('ujiBanyak').files],K=[];for(let k=0;k<f.length;k+=5){const a=performance.now();const p=await Promise.all(f.slice(k,k+5).map(async x=>{const b=new FormData();b.append('image',x,'citra.png');b.append('apply_clahe','false');const s=performance.now();
      try{const r=await fetch('${API}/detect',{method:'POST',body:b});const j=await r.json();return{ok:r.ok&&typeof j.hasICH==='boolean',status:r.status,d:(performance.now()-s)/1000}}catch(e){return{ok:false,status:e.message,d:(performance.now()-s)/1000}}}));K.push({total:(performance.now()-a)/1000,p})}return K`);
    const q=P.flatMap(k=>k.p); O.bersamaan_5x10={permintaan:q.length,berhasil:q.filter(x=>x.ok).length,gagal:q.filter(x=>!x.ok),detik_per_permintaan:ringkas(q.filter(x=>x.ok).map(x=>x.d)),detik_sampai_kelimanya_selesai:ringkas(P.map(k=>k.total))};
    // berkas salah: lewat layar, lalu langsung ke server
    O.berkas_salah=[]; await js(`document.getElementById('ujiBanyak').value=''`);
    for(const f of fs.readdirSync(F+'/berkas').sort()){const r=await tunggal(`${F}/berkas/${f}`);await isi('ujiBanyak',[`${F}/berkas/${f}`]);
      const s=await js(`const b=new FormData();b.append('image',document.getElementById('ujiBanyak').files[0],'berkas');b.append('apply_clahe','false');const a=performance.now();try{const r=await fetch('${API}/detect',{method:'POST',body:b});const t=await r.text();return{status:r.status,ada_hasil:t.includes('hasICH'),pesan:t.slice(0,160),d:+((performance.now()-a)/1000).toFixed(2)}}catch(e){return{status:'putus',ada_hasil:false,pesan:e.message}}`);
      O.berkas_salah.push({berkas:f,layar:r.akhir,pesan_layar:r.pesan,terkirim_dari_layar:(r.jaringan||[]).length,server:s})}
    const u=await tunggal(F+'/citra/citra_001.png'); O.web_tetap_jalan_sesudahnya=u.akhir==='result';
  } else {
    const pasien=async p=>{const f=fs.readdirSync(`${F}/seri/${p}`).sort().map(x=>`${F}/seri/${p}/${x}`);
      await js(`T.jaringan();window.mulai=null;document.getElementById('pasienInput').addEventListener('change',()=>{window.mulai=performance.now()},{once:true,capture:true})`);await isi('pasienInput',f);
      return js(`const r={};try{r.akhir=await T.sampai(()=>T.tampil()==='pasien-result'?'result':T.tampil()==='pasien-upload'&&document.getElementById('pasienUploadError').textContent?'error':0,120000);r.layar=(performance.now()-mulai)/1000;
        if(r.akhir==='result'){const v=[...document.querySelectorAll('#pasienSummary .bv')].map(e=>+e.textContent);r.n=v[0];r.pos=v[1];r.clahe=v[2];
          await T.sampai(()=>!/^Memuat/.test(document.getElementById('pasienCamInfo').textContent)&&!document.querySelector('#pasienThumbs [data-cam]:not(.ada)'),120000);r.cam=(performance.now()-mulai)/1000}else r.pesan=document.getElementById('pasienUploadError').textContent;
        const j=T.jaringan();r.server=j.filter(x=>x.p==='detect_patient').reduce((a,x)=>a+x.d,0)}catch(e){r.akhir='gagal';r.pesan=e.message}
        document.getElementById('btnPasienReset').click();await T.sampai(()=>T.tampil()==='pasien-upload',5000);return r`)};
    await js(`document.querySelector('[data-mode=pasien]').click()`);
    const semua=Object.keys(H.seri); O.pemanasan_detik=+(await pasien(MODE==='lokal'?semua[0]:semua.at(-1))).layar.toFixed(2);          // tidak dihitung
    const R=[]; for(const p of semua.slice(0,N))R.push({p,...await pasien(p)});
    const ok=R.filter(r=>r.akhir==='result');
    O[MODE==='lokal'?'per_pasien_30_seri':'per_pasien_online']={seri:R.length,berhasil:ok.length,gagal:R.filter(r=>r.akhir!=='result').map(r=>({p:r.p,pesan:r.pesan})),irisan_per_seri:ringkas(ok.map(r=>r.n)),detik_sampai_hasil:ringkas(ok.map(r=>r.layar)),detik_server:ringkas(ok.map(r=>r.server)),
      detik_per_irisan:ringkas(ok.map(r=>r.layar/r.n)),detik_sampai_semua_gradcam:ringkas(ok.filter(r=>r.pos).map(r=>r.cam)),keputusan_pasien_beda:ok.filter(r=>(r.pos>=3)!==(H.seri[r.p].pos>=3)).length,rincian_detik:ok.map(r=>[r.n,+r.layar.toFixed(2)]),seri_beda_dari_evaluasi:ok.filter(r=>r.pos!==H.seri[r.p].pos||r.n!==H.seri[r.p].n||r.clahe!==H.seri[r.p].clahe).length};
    fs.writeFileSync(`${F}/prediksi_${MODE}_LOKAL.json`,JSON.stringify(R));
  }
  O.selesai=new Date().toISOString(); fs.writeFileSync(KELUAR,JSON.stringify(O,null,1)); console.log(JSON.stringify(O)); await cmd('Browser.close');
}finally{ch.kill();situs?.close();if(be)try{execSync(`taskkill /F /T /PID ${be.pid}`,{stdio:'ignore'})}catch{}}
process.exit(0);
