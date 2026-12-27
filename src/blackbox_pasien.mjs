// blackbox_pasien.mjs - Black-box mode Per Pasien lewat Chrome dan backend LOKAL.
// Hanya melihat yang tampak di layar dan berkas CSV yang terunduh.
//   py src/blackbox_pasien_siapkan.py FOLDER ; node src/blackbox_pasien.mjs FOLDER
import {spawn, execSync} from 'child_process'; import fs from 'fs'; import http from 'http'; import path from 'path';
const F=path.resolve(process.argv[2]), AKAR=path.resolve(import.meta.dirname,'..'), S=ms=>new Promise(r=>setTimeout(r,ms));
const KASUS=JSON.parse(fs.readFileSync(F+'/kasus.json','utf8')), hasil=[], UND=path.join(F,'unduhan'); fs.rmSync(UND,{recursive:true,force:true}); fs.mkdirSync(UND);
const situs=http.createServer((q,r)=>{r.setHeader('content-type','text/html; charset=utf-8');r.end(fs.readFileSync(AKAR+'/index.html'))}).listen(5531,'127.0.0.1');
let be; const hidup=async()=>{be=spawn(AKAR+'/venv/Scripts/python.exe',['-B','-m','uvicorn','app:app','--port','8031','--log-level','error'],{cwd:AKAR+'/deploy_model',stdio:'ignore'});
  for(let i=0;i<240;i++){try{if((await fetch('http://127.0.0.1:8031/health')).ok)return}catch{} await S(250)} throw Error('backend tidak hidup')};
const mati=()=>{try{execSync(`taskkill /F /T /PID ${be.pid}`,{stdio:'ignore'})}catch{}};
const ch=spawn('C:/Program Files/Google/Chrome/Application/chrome.exe',['--headless=new','--remote-debugging-port=9334','--user-data-dir='+F+'/profil','--no-first-run','about:blank'],{stdio:'ignore'});
try{
  await hidup(); let t; for(let i=0;i<60&&!t;i++){await S(250);try{t=(await(await fetch('http://127.0.0.1:9334/json')).json()).find(x=>x.type==='page')}catch{}}
  const ws=new WebSocket(t.webSocketDebuggerUrl); await new Promise(r=>ws.onopen=r); let n=0; const w={};
  ws.onmessage=e=>{const m=JSON.parse(e.data);if(w[m.id]){w[m.id](m);delete w[m.id]}};
  const cmd=(method,params={})=>new Promise(r=>{w[++n]=r;ws.send(JSON.stringify({id:n,method,params}))});
  const js=async x=>{const r=(await cmd('Runtime.evaluate',{expression:`(async()=>{${x}})()`,awaitPromise:true,returnByValue:true})).result;if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails).slice(0,300));return r.result.value};
  await cmd('Emulation.setDeviceMetricsOverride',{width:1280,height:900,deviceScaleFactor:1,mobile:false});
  await cmd('Browser.setDownloadBehavior',{behavior:'allow',downloadPath:UND});
  const buka=async()=>{await cmd('Page.navigate',{url:'http://localhost:5531/?api=8031'});await S(3500);await js(`document.getElementById('introSkip')?.click();document.querySelector('[data-mode=pasien]').click()`);await S(300)};
  const pilih=async(no,acak)=>{const k=KASUS.find(x=>x.no===no),b=k.berkas.map(f=>path.join(F,'kasus',no,f)); if(acak)b.reverse();
    const o=(await cmd('Runtime.evaluate',{expression:`document.getElementById('pasienInput')`})).result.result.objectId; await cmd('DOM.setFileInputFiles',{files:b,objectId:o})};
  const layar=()=>js(`const v=i=>{const e=document.getElementById(i);return e&&e.offsetParent!==null?e.innerText.trim():''}; const a=document.querySelector('.scan-view.active').id;
    return {tampilan:a.replace('view-pasien-',''),judul:v('pasienTitle'),teks:v('pasienText'),peringatan:v('pasienWarn'),galat:v('pasienUploadError'),
     kartu:[...document.querySelectorAll('#pasienSummary .bv')].filter(e=>e.offsetParent).map(e=>+e.textContent),
     gambar:[...document.querySelectorAll('#pasienThumbs figure')].filter(e=>e.offsetParent).map(e=>e.innerText.trim()),
     baris:[...document.querySelectorAll('#pasienTableBody tr')].filter(e=>e.offsetParent).map(r=>[...r.cells].map(c=>c.innerText.trim())), csv:!!document.getElementById('btnPasienCsv').offsetParent}`);
  const tunggu=async()=>{await S(350);for(let i=0;i<300;i++){const l=await layar();if(l.tampilan!=='processing')return l;await S(150)}throw Error('macet')};
  const catat=(no,skenario,harapan,L,cek)=>{const gagal=Object.entries(cek).filter(([,v])=>!v).map(([k])=>k);
    const s=typeof L==='string'?L:L.tampilan==='result'?`${L.judul}: ${L.teks.split('. ')[0]}; CLAHE ${L.kartu[2]}, kurang tajam ${L.kartu[3]}. ${L.peringatan?'Peringatan: '+L.peringatan:'Tanpa peringatan.'}`:`Tanpa hasil. Pesan: ${L.galat}`;
    hasil.push({no,skenario,harapan,hasil_sebenarnya:s,status:gagal.length?'GAGAL':'BERHASIL',cek_gagal:gagal,jumlah_cek:Object.keys(cek).length});console.log(no,gagal.length?'GAGAL '+gagal.join('; '):'BERHASIL','|',s.slice(0,170))};
  const periksa=(h,L)=>{ if(h.tolak)return{'kembali ke unggah':L.tampilan==='upload','pesan sesuai':L.galat.includes(h.tolak),'tidak ada hasil tampil':!L.judul&&!L.baris.length&&!L.csv};
    const W=L.peringatan,pos=L.kartu[1],c={'tampil hasil':L.tampilan==='result','jumlah irisan':L.kartu[0]===h.irisan,'jumlah baris tabel':L.baris.length===h.irisan,
     'judul sesuai aturan >=3':L.judul===(pos>=3?'Terindikasi Perdarahan':'Tidak Memenuhi Batas Indikasi'),'baris positif = kartu':L.baris.filter(b=>b[2]==='Positif').length===pos,'gambar positif = kartu':L.gambar.length===pos,
     'baris CLAHE = kartu':L.baris.filter(b=>b[4]==='CLAHE + Model B').length===L.kartu[2],'urutan irisan benar':L.baris.every((b,i,a)=>!i||+b[0]>+a[i-1][0])&&L.baris.every(b=>b[1].startsWith('irisan_')),
     'peringatan jumlah':W.includes('lebih panjang')===(h.peringatan==='panjang')&&W.includes('lebih pendek')===(h.peringatan==='pendek'),
     'pemberitahuan kembar':h.kembar?W.includes(h.kembar+' irisan kembar dihitung sekali'):!W.includes('kembar'),'pemberitahuan rusak':h.rusak?W.includes(h.rusak+' irisan gagal dibaca')&&/irisan_9\d\.png/.test(W):!W.includes('gagal dibaca'),
     'pemberitahuan bukan citra':h.bukan_citra?W.includes(h.bukan_citra+' berkas bukan citra diabaikan'):!W.includes('bukan citra')};
    if(h.positif!==null)Object.assign(c,{'irisan positif = evaluasi':pos===h.positif,'jalur CLAHE = evaluasi':L.kartu[2]===h.clahe,'kurang tajam = evaluasi':L.kartu[3]===h.buram,'peringatan kurang tajam':W.includes('kurang tajam')===(h.buram>0)});return c};
  const jalan=async(no,acak)=>{await pilih(no,acak);return tunggu()}, H=no=>KASUS.find(k=>k.no===no).harap;
  const unduh=async()=>{for(const f of fs.readdirSync(UND))fs.rmSync(path.join(UND,f));      // nama unduhan selalu sama; kosongkan dulu
    const q=await js(`const e=document.getElementById('btnPasienCsv');document.documentElement.style.scrollBehavior='auto';e.scrollIntoView({block:'center'});await new Promise(r=>setTimeout(r,300));const b=e.getBoundingClientRect();return{x:b.x+b.width/2,y:b.y+b.height/2}`);
    for(const type of['mousePressed','mouseReleased'])await cmd('Input.dispatchMouseEvent',{type,...q,button:'left',clickCount:1});for(let i=0;i<40;i++){await S(150);const f=fs.readdirSync(UND).find(x=>x.endsWith('.csv'));if(f){const b=fs.readFileSync(path.join(UND,f));return{nama:f,bom:b[0]===0xEF&&b[1]===0xBB,baris:b.toString('utf8').replace(/^\uFEFF/,'').trim().split('\n').map(x=>x.split(','))}}}return null};
  const cekCsv=(c,L,h)=>{const b=c?c.baris.slice(1):[],st=s=>b.filter(x=>x[2]===s);return{'berkas terunduh':!!c,'nama synapse_per_pasien':!!c&&c.nama.startsWith('synapse_per_pasien'),'BOM UTF-8':!!c&&c.bom,'9 kolom di semua baris':!!c&&c.baris.every(x=>x.length===9),
    'jumlah baris':b.length===h.irisan+h.kembar+h.rusak,'status positif/negatif = layar':st('positif').length===L.kartu[1]&&st('positif').length+st('negatif').length===L.kartu[0],'probabilitas = layar':L.baris.every(r=>b.some(x=>x[0]===r[0]&&x[1]===`"${r[1]}"`&&x[3]===r[3])),
    'rusak dan kembar tercatat':st('gagal dibaca').length===h.rusak&&st('kembar').length===h.kembar,'keputusan pasien benar':b.every(x=>+x[7]===L.kartu[1]&&x[8]===(L.kartu[1]>=3?'1':'0'))}};

  await buka();
  for(const k of KASUS){const L=await jalan(k.no,true);catat(k.no,k.skenario,k.harapan_teks,L,periksa(k.harap,L))}
  // 11 Grad-CAM irisan positif
  const cam=async()=>{for(let i=0;i<400;i++){const r=await js(`return{info:document.getElementById('pasienCamInfo').innerText,peta:[...document.querySelectorAll('#pasienThumbs .pasien-cam.ada img')].filter(e=>e.offsetParent&&e.naturalWidth===384).length,gagal:[...document.querySelectorAll('.pasien-cam')].filter(e=>e.innerText.includes('gagal')).length}`);if(!r.info.startsWith('Memuat'))return r;await S(150)}return{info:'macet',peta:-1,gagal:-1}};
  const potret=async f=>{await js(`document.documentElement.style.scrollBehavior='auto';document.getElementById('pasienVerdict').scrollIntoView({block:'start'});scrollBy(0,-90)`);await S(400);fs.writeFileSync(path.join(F,f),Buffer.from((await cmd('Page.captureScreenshot',{format:'png'})).result.data,'base64'))};
  for(const[no,k,sk]of[['11a','6c','Grad-CAM pada pasien yang hasilnya negatif (tepat 2 irisan positif)'],['11b','6a','Grad-CAM pada pasien yang hasilnya positif'],['11c','6b','Seri tanpa irisan positif']]){
    const L=await jalan(k),g=await cam(),h=H(k); await potret(no+'.png');
    catat(no,sk,h.positif?'Setiap irisan positif tampil bersama Grad-CAM; keputusan tidak berubah':'Tidak ada gambar dan tidak ada Grad-CAM',`${L.judul}; irisan positif ${L.kartu[1]}, Grad-CAM tampil ${g.peta}, gagal ${g.gagal}`,{...periksa(h,L),'jumlah Grad-CAM = irisan positif':g.peta===h.positif,'tidak ada yang gagal':g.gagal===0,'keterangan':h.positif?g.info.includes('bukan batas perdarahan'):!g.info,'anjuran dokter':await js(`return document.getElementById('pasienKinerja').innerText.includes('perlu ditinjau dokter')`)})}
  {const L=await jalan('6d'),g=await cam(),lebar=()=>js(`const w=[...document.querySelectorAll('#pasienThumbs img')].map(e=>Math.round(e.getBoundingClientRect().width));return{sama:Math.max(...w)-Math.min(...w)<=1,muat:document.getElementById('pasienThumbs').scrollWidth<=document.getElementById('pasienThumbs').clientWidth,lebar:w[0]}`),a=await lebar();
   await cmd('Emulation.setDeviceMetricsOverride',{width:375,height:812,deviceScaleFactor:2,mobile:true});await S(500);const b=await lebar();await potret('11e.png');await cmd('Emulation.setDeviceMetricsOverride',{width:1280,height:900,deviceScaleFactor:1,mobile:false});await S(300);
   catat('11e','Tampilan irisan dan Grad-CAM di layar komputer dan ukuran ponsel','Kedua gambar sama besar dan tidak terpotong',`Lebar tiap gambar ${a.lebar} px di komputer dan ${b.lebar} px di ponsel`,{'sama besar di komputer':a.sama&&a.muat,'sama besar di ponsel':b.sama&&b.muat,'Grad-CAM lengkap':g.peta===3})}
  {await pilih('6a');await S(50);await tunggu();await pilih('6c');const L=await tunggu(),g=await cam(); catat('11d','Ganti seri ketika Grad-CAM masih dimuat','Hanya Grad-CAM seri kedua yang tampil',`${L.judul}; irisan positif ${L.kartu[1]}, Grad-CAM tampil ${g.peta}, gagal ${g.gagal}`,{...periksa(H('6c'),L),'Grad-CAM seri kedua':g.peta===2&&g.gagal===0})}
  // 12 Bulk: gate per citra
  {const k=KASUS.find(x=>x.no==='6c'); await js(`document.querySelector('[data-mode=bulk]').click()`); const o=(await cmd('Runtime.evaluate',{expression:`document.getElementById('bulkInput')`})).result.result.objectId; await cmd('DOM.setFileInputFiles',{files:k.berkas.map(f=>path.join(F,'kasus','6c',f)),objectId:o});
   let b;for(let i=0;i<200;i++){await S(150);b=await js(`return document.getElementById('view-bulk-result').classList.contains('active')?{k:[...document.querySelectorAll('#bulkSummary .bv')].map(e=>+e.textContent),j:[...document.querySelectorAll('#bulkTableBody tr')].map(r=>[r.cells[2].innerText,r.cells[5].innerText]),d:document.getElementById('view-bulk-result').innerText.includes('perlu ditinjau dokter')}:null`);if(b)break}
   const h=k.harap;catat('12a','Mode Bulk memakai gate per citra','Jalur dan jumlah positif sama dengan evaluasi',b?`${b.k[0]} citra; ICH ${b.k[1]}; lewat CLAHE ${b.k[3]}`:'Tidak ada hasil',{'tampil':!!b,'jumlah':b?.k[0]===h.irisan,'positif = evaluasi':b?.k[1]===h.positif,'jalur CLAHE = evaluasi':b?.k[3]===h.clahe&&b?.j.filter(x=>x[1]==='CLAHE + Model B').length===h.clahe,'anjuran dokter':!!b?.d});
   await js(`document.querySelector('[data-mode=pasien]').click()`);await S(200)}
  // 9 CSV
  let L=await jalan('6a'),c=await unduh(); catat('9a','Unduh CSV dari seri biasa','CSV terunduh dan isinya sama dengan layar',c?`${c.nama}: ${c.baris.length-1} baris data, 9 kolom`:'Tidak ada berkas',cekCsv(c,L,H('6a')));
  L=await jalan('5a'); c=await unduh(); catat('9b','Unduh CSV dari seri yang berisi berkas rusak','Berkas rusak tetap tercatat di CSV',c?`${c.baris.length-1} baris data, ${c.baris.filter(x=>x[2]==='gagal dibaca').length} berstatus gagal dibaca`:'Tidak ada berkas',cekCsv(c,L,H('5a')));
  L=await jalan('4a'); c=await unduh(); catat('9c','Unduh CSV dari seri yang berisi irisan kembar','Irisan kembar tercatat di CSV',c?`${c.baris.length-1} baris data, ${c.baris.filter(x=>x[2]==='kembar').length} berstatus kembar`:'Tidak ada berkas',cekCsv(c,L,H('4a')));
  // 10 proses ulang
  const A=await jalan('6a'),B=await jalan('6b'); c=await unduh(); catat('10a','Seri positif, lalu seri negatif tanpa menekan Pasien Baru','Hanya hasil seri kedua yang tampil, termasuk di CSV',B,{...periksa(H('6b'),B),'hasil berubah':A.judul!==B.judul,'gambar lama hilang':B.gambar.length===0,'CSV dari seri kedua':Object.values(cekCsv(c,B,H('6b'))).every(Boolean)});
  await jalan('5a'); L=await jalan('6d'); catat('10b','Seri dengan berkas rusak, lalu seri bersih','Peringatan lama hilang',L,periksa(H('6d'),L));
  await jalan('6a'); L=await jalan('2a'); catat('10c','Hasil positif, lalu unggahan yang ditolak','Hasil lama tidak tampil, hanya pesan penolakan',L,periksa(H('2a'),L));
  await jalan('6a'); await js(`document.getElementById('btnPasienReset').click()`); await S(300); L=await layar(); catat('10d','Tombol Pasien Baru','Kembali ke unggah, hasil lama hilang',L.tampilan==='upload'?'Kembali ke halaman unggah, tanpa hasil dan tanpa pesan':JSON.stringify(L).slice(0,200),{'kembali ke unggah':L.tampilan==='upload','bersih':!L.judul&&!L.baris.length&&!L.galat});
  // 8 koneksi
  const cekPutus=l=>({'kembali ke unggah':l.tampilan==='upload','pesan tidak dapat dihubungi':l.galat.includes('Server tidak dapat dihubungi'),'tidak ada hasil tampil':!l.judul&&!l.baris.length&&!l.csv});
  await jalan('6a'); mati(); await S(500); // server tiruan memutus koneksi sebelum menjawab: server asli bisa menjawab lebih dulu daripada sempat dimatikan
  const pemutus=http.createServer((q,s)=>{if(q.method==='POST'){q.resume();q.on('end',()=>setTimeout(()=>q.socket.destroy(),400))}else s.end()}); await new Promise(z=>pemutus.listen(8031,'127.0.0.1',z)); await pilih('1b'); let saat=''; for(let i=0;i<100;i++){saat=(await layar()).tampilan;if(saat==='processing')break;await S(10)} L=await tunggu(); pemutus.closeAllConnections(); await new Promise(z=>pemutus.close(z));
  catat('8a','Server mati saat seri sedang diproses','Pesan galat, tanpa hasil perkiraan atau hasil lama',L,{'diputus saat memproses':saat==='processing',...cekPutus(L)});
  L=await jalan('6a'); catat('8b','Mengunggah ketika server sudah mati','Pesan galat, tanpa hasil',L,cekPutus(L));
  await hidup(); L=await jalan('6a'); catat('8c','Server hidup lagi, unggah ulang','Diproses normal, pesan galat hilang',L,periksa(H('6a'),L));
  await cmd('Network.enable'); await cmd('Network.emulateNetworkConditions',{offline:true,latency:0,downloadThroughput:-1,uploadThroughput:-1}); L=await jalan('6b'); catat('8d','Jaringan browser terputus','Pesan galat, tanpa hasil',L,cekPutus(L));
  hasil.sort((a,b)=>parseInt(a.no)-parseInt(b.no)||a.no.localeCompare(b.no));
  fs.mkdirSync(AKAR+'/results/blackbox/per_pasien',{recursive:true});
  fs.writeFileSync(AKAR+'/results/blackbox/per_pasien/per_pasien_blackbox.json',JSON.stringify({tanggal:new Date().toLocaleDateString('sv'),lingkungan:'lokal: Chrome headless, backend deploy_model/app.py, index.html',data:'RSNA validasi; bukan data uji, bukan citra RS',n_skenario:hasil.length,n_berhasil:hasil.filter(h=>h.status==='BERHASIL').length,tabel:hasil},null,1));
  console.log(hasil.filter(h=>h.status==='BERHASIL').length+'/'+hasil.length); await cmd('Browser.close');
}finally{mati();ch.kill();situs.close()}
process.exit(0);
