// React 18 UMD when present locally. The DOM adapter runs the same stateless
// components without a build step on machines that have no Node packages.
const root = document.getElementById('root');
let reactRoot, h, state, docs = [], turns = [], thread = null, mode = 'ask';
let draft = '', busy = '', error = '', menu = false, peek = null, force = false;
let count = 4;
const modes = {ask:'Ask', compare:'Compare', summary:'Summarize', practice:'Practice'};
const prompts = {
  ask:'Ask a question about your documents…', compare:'What should we compare? Leave blank for key points.',
  practice:'Choose a topic, or leave blank for mixed practice.', summary:'Select sources to generate a summary.'
};
const shapes = {
  plus:'M12 5v14M5 12h14', close:'M6 6l12 12M18 6L6 18', menu:'M4 6h16M4 12h16M4 18h16',
  book:'M3 5q4-2 9 1 5-3 9-1v14q-4-2-9 1-5-3-9-1zM12 6v14',
  ask:'M6 4h12q3 0 3 3v8q0 3-3 3H9l-6 3V7q0-3 3-3zM8 11h.1M12 11h.1M16 11h.1',
  compare:'M3 4h7v16H3zM14 4h7v16h-7z', summary:'M4 6h16M4 12h16M4 18h10',
  practice:'M2 9l10-5 10 5-10 5zM6 11v6q6 5 12 0v-6M22 9v7',
  up:'M12 20V4M5 11l7-7 7 7', upload:'M12 16V3M7 8l5-5 5 5M4 15v5h16v-5',
  send:'M5 12h14M12 5l7 7-7 7', lock:'M5 10h14v11H5zM8 10V7a4 4 0 018 0v3',
  trash:'M4 6h16M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7M14 10v7',
  file:'M5 3h9l5 5v13H5zM14 3v5h5M9 12h6M9 16h4',
  check:'M4 12l5 5L20 6', history:'M3 12a9 9 0 109-9Q6 3 3 9M3 4v5h5M12 7v5l4 2'
};
function dom(tag, props, ...children) {
  const svg = ['svg','path'].includes(tag);
  const node = svg ? document.createElementNS('http://www.w3.org/2000/svg',tag) : document.createElement(tag);
  for (const [k,v] of Object.entries(props || {})) {
    if (k.startsWith('on')) node.addEventListener(k.slice(2).toLowerCase(),v);
    else if (k === 'key' || v == null) continue;
    else if (k === 'defaultValue') node.value = v;
    else if (k === 'defaultChecked') node.checked = v;
    else if (k in node && !svg && k !== 'list') node[k] = v;
    else node.setAttribute(k,v);
  }
  for(const child of children.flat(Infinity)) if(child != null && typeof child !== 'boolean') node.append(child);
  if(tag==='select') node.value=props.value;
  return node;
}
function icon(id) {
  return h('svg',{width:18,height:18,viewBox:'0 0 24 24',stroke:'currentColor',fill:'none','aria-hidden':true},
    h('path',{d:shapes[id]}));
}
const box = (c,...kids)=>h('div',{className:c},...kids);
const btn = (cls,title,fn,...kids)=>h('button',{className:cls,title,'aria-label':title,
  disabled:Boolean(busy),onClick:fn},...kids);
async function api(path,opts) {
  const r = await fetch('/api/'+path,opts);
  if(!r.ok) {
    const v = await r.json().catch(()=>({}));
    throw Error(typeof v.detail==='string' ? v.detail : r.status===413?'Try a smaller batch (under 50 MB).':'Check the selection and try again.');
  }
  return r.json();
}
function redraw(bottom=false) {
  const y = document.querySelector('.scroll')?.scrollTop || 0;
  const tree = box('layout',sidebar(),main(),peek && viewer(),
    menu && btn('shade','Close sidebar',()=>{menu=false;redraw()}));
  if(reactRoot) window.ReactDOM.flushSync(()=>reactRoot.render(tree));
  else root.replaceChildren(tree);
  const sc = document.querySelector('.scroll');
  sc.scrollTop = bottom ? sc.scrollHeight : y;
  const ta = document.querySelector('textarea');
  if(ta && ta.value !== draft) ta.value = draft;
}
async function run(label,fn,bottom=false) {
  if(busy) return;
  busy=label;error='';redraw();
  try { await fn(); }
  catch(e) { error=e.message; }
  finally { busy='';redraw(bottom); }
}
const refresh = async()=>{state=await api('state')};
function fresh() {
  thread=null;turns=[];draft='';mode='ask';peek=null;error='';menu=false;redraw();
}
function openThread(id) {
  run('Opening conversation…',async()=>{
    turns=await api('history/'+id);thread=id;docs=turns.at(-1)?.documents || [];
    draft='';mode='ask';menu=false;
  },true);
}
function remove(kind,id) {
  const message=kind==='documents'?'Delete this file and all answers that reference it?':'Delete this conversation?';
  if(!confirm(message)) return;
  run('Removing…',async()=>{
    await api(kind+'/'+id,{method:'DELETE'});await refresh();
    docs=docs.filter(x=>state.documents.some(d=>d.id===x));
    if(thread) turns=await api('history/'+thread);
    if(!turns.length) thread=null;
  });
}
function upload(list,example=false) {
  const files=Array.from(list);
  if(!example && !files.length) return;
  const body=new FormData();
  files.forEach(f=>body.append('files',f));
  body.append('force_ocr',force);
  run('Reading and saving pages…',async()=>{
    const r=await api(example?'examples':'upload',{method:'POST',body});
    await refresh(); docs=r.ids;menu=false; thread=null;turns=[];force=false;
    draft=example?'When is the report deadline?':''; mode=example?'compare':'ask';
  });
}
function submit() {
  if(busy) return;
  if(!docs.length) {document.getElementById('picker').click(); return}
  if(mode==='compare' && docs.length<2) {error='Select at least two documents to compare.';menu=false;redraw();return}
  if(mode==='ask' && !draft.trim()) {document.querySelector('textarea')?.focus();return}
  const payload={question:mode==='summary'?'':draft.trim(),documents:docs,mode,thread,count};
  run('Finding evidence…',async()=>{
    const turn=await api('query',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    turns.push(turn);thread=turn.thread;draft='';await refresh();
  },true);
}
function openPage(doc,page,quote='') {
  run('Opening source…',async()=>{
    const p=await api('pages/'+doc+'/'+page);
    peek={...p,doc,quote};menu=false;
  });
}
function toggle(id) {
  if(docs.includes(id)) docs=docs.filter(x=>x!==id);
  else if(docs.length<8) docs.push(id);
  else error='Choose up to 8 sources.';
  redraw();
}
function sidebar() {
  const pick=()=>document.getElementById('picker').click();
  return h('aside',{className:menu?'open':''},
    box('brand',box('mark',icon('book')),'Folio',btn('mobile plain','Close',()=>{menu=false;redraw()},icon('close'))),
    btn('new','New conversation',fresh,icon('plus'),'New conversation'),
    box('subhead','Sources',h('span',{},docs.length+' selected')),
    h('input',{id:'picker',hidden:true,type:'file',multiple:true,accept:'.pdf,.txt',disabled:!!busy,
      onChange:e=>{const f=Array.from(e.target.files);e.target.value='';upload(f)}}),
    btn('add','Upload documents',pick,icon('upload'),'Upload documents'),
    h('label',{className:'force'},h('input',{type:'checkbox',checked:force,disabled:!state.ocr||!!busy,
      onChange:e=>{force=e.target.checked;redraw()}}),state.ocr?'Force OCR on next upload':'OCR unavailable'),
    box('sources',...state.documents.map(d=>box('source '+(docs.includes(d.id)?'selected':''),
      box('row',btn('tick','Select '+d.name,()=>toggle(d.id),docs.includes(d.id)&&icon('check')),
        btn('doc',d.name,()=>openPage(d.id,1),h('strong',{},d.name),
          h('small',{},d.pages+' page'+(d.pages===1?'':'s')+(d.ocr?' · OCR '+d.ocr:'')+' · '+d.id.slice(0,4))),
        btn('plain remove','Delete '+d.name,()=>remove('documents',d.id),icon('trash'))),
      d.warnings.length>0 && h('details',{},h('summary',{},'Extraction notes'),d.warnings.join(' ')))),
      !state.documents.length && box('muted','PDF or TXT · Up to 15 MB each')),
    box('subhead','Conversations',icon('history')),
    box('recent',...state.threads.map(t=>box('row '+(thread===t.id?'active':''),
      btn('thread',t.title,()=>openThread(t.id),icon('ask'),h('span',{},t.title)),
      btn('plain remove','Delete conversation',()=>remove('history',t.id),icon('trash')))),
      !state.threads.length && box('muted','Your chats will appear here.')),
    box('storage',icon('lock'),box('',h('strong',{},'Stored locally'),h('small',{},state.storage+'  ·  '+state.model))));
}
function welcome() {
  return box('welcome',h('img',{src:'/web/art.svg',alt:'',width:260}),
    h('h1',{},docs.length?'What would you like to know?':'Ask your documents'),
    h('p',{},docs.length?'Choose a tool below. Click any citation to check the original page.':
      'Bring your notes, papers and scanned PDFs together. Get answers you can trace back to the page.'),
    !docs.length ? box('start',
      btn('primary','Choose files',()=>document.getElementById('picker').click(),icon('upload'),'Choose files'),
      btn('link','Try sample documents',()=>upload([],true),'Try sample documents',icon('send'))) :
      box('chips',...state.documents.filter(d=>docs.includes(d.id)).map(d=>
        btn('chip',d.name,()=>openPage(d.id,1),icon('file'),d.name))),
    !docs.length && box('dropnote','or drop files anywhere in this window'));
}
function response(t) {
  return box('turn',box('question',h('small',{},modes[t.mode]+' · '+t.documents.length+' source'+(t.documents.length===1?'':'s')),
    t.question || {summary:'Summarize the selected documents',practice:'Create practice questions',compare:'Compare the key points'}[t.mode]),
    box('reply',box('answerHead',icon('book'),t.intro),
      t.retriever && h('small',{},[t.retriever,t.generator,t.model].filter(Boolean).join(' · ')),
      t.note && h('p',{},t.note),
      ...(t.claims || []).map(c=>box('group',h('p',{},c.text),
        ...c.citations.map(r=>box('passage',h('small',{},r.quote),
          btn('cite','View '+r.name+' page '+r.page,()=>openPage(r.doc,r.page,r.quote),
            icon('file'),r.name+' · p. '+r.page+(r.method==='ocr'?' · OCR':'')))))),
      !t.available && h('p',{},'Try a specific phrase from the text, select another source or check the extracted pages.'),
      box(t.mode==='compare'?'grid':'groups',...t.groups.map(g=>box('group',
        h('strong',{},g.name),!g.items.length&&h('p',{},'No matching evidence in this source.'),
        ...g.items.map(r=>box('passage',
          r.prompt ? h('details',{},h('summary',{},r.prompt),h('b',{},r.answer)) :
          box('',r.shared&&h('small',{},'Shared wording'),r.answer&&h('b',{},r.answer),r.quote),
          btn('cite','View '+r.name+' page '+r.page,()=>openPage(r.doc,r.page,r.quote),
            icon('file'),r.name+' · p. '+r.page+(r.method==='ocr'?' · OCR':'')))))))));
}
function composer() {
  return box('composer',box('modes',...Object.entries(modes).map(([k,title])=>
    btn('mode '+(k===mode?'chosen':''),title,()=>{mode=k;error='';redraw()},icon(k),title))),
    box('write',mode==='summary'?h('span',{className:'summaryText'},'Extract key points from each selected source.') :
      h('textarea',{rows:2,'aria-label':'Question',placeholder:prompts[mode],defaultValue:draft,
        disabled:!!busy,maxLength:1000,onInput:e=>draft=e.target.value,
        onKeyDown:e=>{if(e.key==='Enter' && !e.shiftKey && !e.isComposing){e.preventDefault();submit()}}}),
      btn('go','Send',submit,icon('up'))),
    box('foot',h('span',{},docs.length+' selected · '+state.retriever+' · '+state.model),
      ['practice','summary'].includes(mode)?h('label',{},'Up to ',
        h('select',{value:count,'aria-label':'Items per source',onChange:e=>{count=Number(e.target.value);redraw()}},
          ...[1,2,3,4,5,6,7,8].map(n=>h('option',{value:n},n))),' per file'):
      h('span',{},'Enter to send')));
}
function main() {
  return h('main',{},h('header',{},
    btn('mobile plain','Menu',()=>{menu=true;redraw()},icon('menu')),
    h('span',{},'Workspace'),h('span',{className:'divider'},'/'),
    h('strong',{},state.threads.find(t=>t.id===thread)?.title || 'New conversation'),
    box('status',h('i',{}),'Local mode')),
    box('scroll',turns.length?box('conversation',...turns.map(response)):welcome()),
    box('bottom',busy && box('notice',busy),error&&box('error',error,
      btn('plain','Dismiss',()=>{error='';redraw()},icon('close'))),composer(),
      box('tip','Check important details against the cited pages.')));
}
function viewer() {
  const p=peek, total=state.documents.find(d=>d.id===p.doc)?.pages;
  const close=()=>{peek=null;redraw()};
  const normalized=p.body.replace(/\s+/g,' '), i=p.quote?normalized.indexOf(p.quote):-1;
  return box('overlay',btn('backdrop','Close preview',close),
    h('section',{className:'viewer',role:'dialog','aria-label':'Source page'},
      box('toolbar',h('strong',{},p.name),btn('plain','Close page',close,icon('close'))),
      box('pager',btn('link','Previous',()=>p.page>1&&openPage(p.doc,p.page-1),'Previous'),
        'Page '+p.page+' of '+total+' · '+p.method.toUpperCase(),
        btn('link','Next',()=>p.page<total&&openPage(p.doc,p.page+1),'Next')),
      box('paper',p.quote && h('blockquote',{},p.quote),
        p.pdf && h('img',{src:'/api/pages/'+p.doc+'/'+p.page+'?image=true',alt:'Original page '+p.page}),
        h('h3',{},'Extracted text'),i<0?h('pre',{},p.body||'No readable text.'):
        h('p',{},normalized.slice(0,i),h('mark',{},p.quote),normalized.slice(i+p.quote.length)))));
}
async function boot(){
  await refresh();
  if(state.react){
    for(const file of ['react.js','react-dom.js']) await new Promise((resolve,reject)=>{
      const script=document.createElement('script');script.src='/vendor/'+file;
      script.onload=resolve;script.onerror=reject;document.head.appendChild(script);
    });
    h=window.React.createElement;reactRoot=window.ReactDOM.createRoot(root);
  } else h=dom;
  docs=state.documents.slice(0,8).map(d=>d.id);
  document.addEventListener('keydown',e=>{if(e.key==='Escape'){peek=null;menu=false;redraw()}});
  document.addEventListener('dragover',e=>e.preventDefault());
  document.addEventListener('drop',e=>{e.preventDefault();if(!busy&&!peek)upload(e.dataTransfer.files)});
  redraw();
}
boot().catch(e=>root.textContent='Could not start Folio. '+e.message);
