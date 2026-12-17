const $=s=>document.querySelector(s);
const fmt=v=>v==null?'Нет данных':new Intl.NumberFormat('ru-RU',{maximumFractionDigits:2}).format(v);
const M=[['area_ha','Площадь парка, га'],['green_ha','Растительность, га'],['other_ha','Прочая поверхность, га'],['missing_ha','Пропуски, га'],['green_pct','Озеленение, %'],['mean_ndvi','Средний NDVI'],['coverage_pct','Покрытие данными, %']];
const V=[['rgb','Снимок Sentinel-2'],['ndvi','Карта NDVI'],['mask','Маска растительности']];
const demo = new URLSearchParams(location.search).get('demo') === '1';
const statisticsFile = demo ? 'data/parks.demo.json' : 'data/parks.json';
const parkPhotos = {
  ros_ostrovsky: {
    caption: 'Аллея связистов',
    alt: 'Клумбы и памятный камень среди деревьев парка Островского',
    file: 'Парк_им._Н._Островского,_Ростов-на-Дону,_Аллея_связистов.jpg',
    author: 'Nadiaa1995',
    license: ['CC BY-SA 4.0', 'licenses/by-sa/4.0'],
  },
  ros_revolution: {
    caption: 'Пруд в парке Революции',
    alt: 'Лебеди и утки на пруду в парке Октябрьской Революции',
    file: 'Rostov-na-Donu_Park_Revolucii.jpg',
    author: 'Вадим Анохин',
    license: ['CC BY-SA 3.0', 'licenses/by-sa/3.0'],
  },
  ros_druzhba: {
    caption: 'Клумбы в парке «Дружба»',
    alt: 'Цветники и фонарь на открытой площадке парка «Дружба»',
    file: 'Park_of_friendship_Rostov_on_Don.jpg',
    author: 'Vlad2000Plus',
    license: ['CC BY-SA 2.5', 'licenses/by-sa/2.5'],
  },
  kr_chistyakov: {
    caption: 'Аллея Чистяковской рощи',
    alt: 'Дорожка под кронами деревьев в Чистяковской роще',
    file: 'Чистяковская_роща_-_panoramio.jpg',
    author: 'Nikolay Sizonenko',
    license: ['CC BY 3.0', 'licenses/by/3.0'],
  },
  kr_sun: {
    caption: 'У воды на Солнечном острове',
    alt: 'Зелёные берега водоёма у парка «Солнечный остров»',
    file: 'The_Sunny_island_Park_-_panoramio.jpg',
    author: 'Alexey Komarov',
    license: ['CC BY 3.0', 'licenses/by/3.0'],
  },
  kr_krasnodar: {
    caption: 'Панорама парка «Краснодар»',
    alt: 'Вид сверху на дорожки и сады парка «Краснодар» рядом со стадионом',
    file: 'Парк_Краснодар_(Парк_Галицкого).jpg',
    author: 'Olegator1984',
    license: ['CC0 1.0', 'publicdomain/zero/1.0'],
  },
};
const parkPhoto = $('#park-photo');
const parkPhotoImage = parkPhoto.querySelector('img');
let parks=[];

if (demo) {
  $('#demo-notice').hidden = false;
  $('#data-mode').href = location.pathname + '#parks';
  $('#data-mode').textContent = 'Перейти к реальным данным';
  $('#tabs').hidden = true;
  $('#views').hidden = true;
  document.querySelectorAll('.legend span:not(#meta)').forEach(item => { item.hidden = true; });
}

function showParkPhoto(id) {
  parkPhoto.hidden = !Object.hasOwn(parkPhotos, id);
  if (parkPhoto.hidden) return;

  const photo = parkPhotos[id];
  const source = $('#park-photo-source');
  const license = $('#park-photo-license');
  parkPhotoImage.alt = photo.alt;
  parkPhotoImage.src = `images/${id}/photo.webp`;
  $('#park-photo-caption').textContent = photo.caption;
  source.textContent = photo.author;
  source.href = `https://commons.wikimedia.org/wiki/File:${encodeURIComponent(photo.file)}`;
  license.textContent = photo.license[0];
  license.href = `https://creativecommons.org/${photo.license[1]}/deed.ru`;
}

function show(id){
  const p=parks.find(x=>x.id===id);
  $('#city').value=p.city;
  $('#park').replaceChildren(...parks.filter(x=>x.city===p.city).map(x=>new Option(x.name,x.id)));
  $('#park').value=id;
  showParkPhoto(id);
  if (!demo) {
    $('#views').innerHTML=V.map(([k,t])=>`<figure data-k="${k}"><img src="images/${id}/${k}.png" alt="${t}: ${p.name}" onerror="this.parentNode.classList.add('fail')"><figcaption>${t}</figcaption></figure>`).join('');
  }
  $('#meta').textContent=`Дата съёмки: ${p.date??'не указана'}. Порог NDVI: ${fmt(p.threshold)}`;
  $('#metrics').innerHTML=M.map(([k,t])=>`<div><dd>${fmt(p[k])}</dd><dt>${t}</dt></div>`).join('');
  const c=p.comparison;
  $('#compare').hidden=!c;
  if(c)$('#compare').innerHTML=`<h3>NDVI и Dynamic World</h3><p>NDVI: ${fmt(c.ndvi_common_pct)} %. Dynamic World: ${fmt(c.dw_pct)} %. Разница: ${fmt(c.delta_pp)} п. п. Общая территория: ${fmt(c.common_pct)} %. Дата Dynamic World: ${c.date}.</p>`;
  document.querySelectorAll('tbody tr').forEach(r=>r.classList.toggle('on',r.dataset.id===id));
}

function overview(){
  const cities=[...new Set(parks.map(p=>p.city))];
  $('#totals').innerHTML=cities.map(c=>{
    const l=parks.filter(p=>p.city===c);
    const ok=l.every(p=>p.green_ha!=null&&p.area_ha!=null&&p.missing_ha!=null);
    const sum=f=>l.reduce((s,p)=>s+f(p),0);
    const v=ok?sum(p=>p.green_ha)/sum(p=>p.area_ha-p.missing_ha)*100:null;
    return `<div><strong>${v==null?'—':fmt(v)+' %'}</strong>${c}: озеленение трёх парков</div>`;
  }).join('');
  $('#bars').innerHTML=parks.map(p=>{
    const w=k=>p.area_ha?100*(p[k]??0)/p.area_ha:0;
    return `<div class="row"><span>${p.name}, ${p.city==='Краснодар'?'Краснодар':'Ростов'}</span><div class="track"><i style="width:${w('green_ha')}%"></i><b style="width:${w('other_ha')}%"></b><u style="width:${w('missing_ha')}%"></u></div><span>${p.green_pct==null?'—':fmt(p.green_pct)+' %'}</span></div>`;
  }).join('');
  $('thead').innerHTML='<tr>'+['Город','Парк','Идентификатор','Дата',...M.map(m=>m[1])].map(t=>`<th>${t}</th>`).join('')+'</tr>';
  $('tbody').innerHTML=parks.map(p=>`<tr data-id="${p.id}"><td>${p.city}</td><td>${p.name}</td><td><code>${p.id}</code></td><td>${p.date??'Нет данных'}</td>${M.map(m=>`<td>${fmt(p[m[0]])}</td>`).join('')}</tr>`).join('');
}

async function load(){
  $('#status').textContent='Загружаем данные…';
  $('#retry').hidden = true;
  try{
    const r=await fetch(statisticsFile);
    if(!r.ok)throw Error('HTTP '+r.status);
    const d=await r.json();
    if(!Array.isArray(d)||!d.length||new Set(d.map(p=>p.id)).size!==d.length)throw Error('нужен непустой массив с уникальными id');
    parks=d;
    $('#city').replaceChildren(...[...new Set(d.map(p=>p.city))].map(c=>new Option(c)));
    overview();show(d[0].id);
    $('#app').hidden=false;
    $('#stats').hidden=false;
    $('#status').textContent='';
  }catch(e){
    $('#status').textContent = `Не удалось загрузить ${statisticsFile} (${e.message}). Если вы открыли файл напрямую, запустите сайт через локальный сервер.`;
    $('#retry').hidden = false;
  }
}
const first=c=>parks.find(p=>p.city===c);
$('#city').onchange=e=>show(first(e.target.value).id);
$('#park').onchange=e=>show(e.target.value);
$('#tabs').onclick=e=>{const v=e.target.dataset.v;if(!v)return;$('#views').dataset.v=v;for(const b of $('#tabs').children)b.setAttribute('aria-pressed',b===e.target)};
$('#retry').onclick = load;
document.querySelectorAll('[data-city]').forEach(b=>b.onclick=()=>{const p=first(b.dataset.city);if(p)show(p.id);$('#parks').scrollIntoView()});
load();

// растения на фоне
function plant(n,w,color){
  let s='';
  for(let i=1;i<=n;i++){
    const t=i/(n+1),u=1-t,x=u*u*100+2*u*t*70+t*t*140,y=u*u*400+2*u*t*220+t*t*20;
    const dir=Math.atan2(-360*u-400*t,-60*u+140*t)*180/Math.PI;
    for(const a of [-55,55]) s+=`<path d="M0 0Q35 ${-w} 90 0Q35 ${w} 0 0Z" transform="translate(${x} ${y}) rotate(${dir+a}) scale(${1-t*.7})"/>`;
  }
  return `<svg viewBox="0 0 200 400" fill="${color}"><path d="M100 400Q70 220 140 20" fill="none" stroke="${color}" stroke-width="4"/>${s}</svg>`;
}
const colors=['#6FA37C','#6FA37C','#3A6B4A'];
const garden=document.createElement('div');
garden.className='garden';garden.setAttribute('aria-hidden','true');
// слой, позиция, наклон, ширина, папоротник, скрыть на телефоне
garden.innerHTML=[
  [0,'left:4vw;bottom:-5vh',12,'38vmin',0,0],
  [0,'right:6vw;bottom:-8vh',-18,'44vmin',1,1],
  [0,'left:-6vw;top:8vh',55,'30vmin',1,1],
  [1,'left:-7vw;bottom:-6vh',28,'34vmin',1,0],
  [1,'right:-8vw;top:22vh',-62,'30vmin',0,1],
  [1,'left:38vw;bottom:-32vmin',-8,'28vmin',1,1],
  [2,'right:-5vw;bottom:-7vh',-30,'32vmin',1,0],
  [2,'left:14vw;bottom:-24vmin',-14,'24vmin',0,1],
  [2,'right:22vw;bottom:-28vmin',10,'24vmin',1,1]
].map(([l,pos,r,w,fern,extra],i)=>`<div class="pl l${l}${extra?' extra':''}" style="${pos};--r:${r}deg;--w:${w}"><div class="sw" style="--a:${2+i%3}deg;--t:${3+i%5*.5}s;--d:-${i*.8}s">${plant(fern?14:7,fern?12:34,colors[l])}</div></div>`).join('');
document.body.prepend(garden);

// плавное появление блоков; без JavaScript они просто видны
if('IntersectionObserver' in window && !matchMedia('(prefers-reduced-motion: reduce)').matches){
  const io=new IntersectionObserver(list=>list.filter(e=>e.isIntersecting).forEach((e,i)=>{
    io.unobserve(e.target);
    e.target.style.opacity='';
    e.target.animate([{opacity:0,transform:'translateY(30px)'},{opacity:1,transform:'none'}],{duration:700,delay:i*120,easing:'ease-out',fill:'backwards'});
  }),{rootMargin:'0px 0px -40px 0px'});
  document.querySelectorAll('nav,.glass,.about h2,.about div,.about figure,.cities button,.controls,#views,.legend,#metrics,#compare,#totals,#bars,.scroll,.method article,footer')
    .forEach(el=>{if(el.animate){el.style.opacity=0;io.observe(el)}});
}
