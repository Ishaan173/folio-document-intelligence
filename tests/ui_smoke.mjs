// Node 20+ smoke test: exercise real handlers and a temporary FastAPI server.
// No browser engine or layout simulation. Run via tests/ui_smoke.py.
import assert from 'node:assert/strict';
import {setTimeout as wait} from 'node:timers/promises';
const base = process.env.FOLIO_TEST_URL;
assert.match(base || '', /^http:\/\/127\.0\.0\.1:\d+$/);
const http = globalThis.fetch;
globalThis.fetch = (url, opts) => http(new URL(url,base),opts);
class Element {
  className='';id='';title='';value='';children=[];events={};scrollTop=0;
  constructor(tag){this.tag=tag}
  append(...args){this.children.push(...args)}
  replaceChildren(...args){this.children=args}
  setAttribute(k,v){this[k]=v}
  addEventListener(k,v){this.events[k]=v}
  click(){this.events.click({target:this})}
  get text(){return this.children.map(x=>x instanceof Element?x.text:x).join(' ')}
  *walk(){yield this;for(const e of this.children) if(e instanceof Element)yield* e.walk()}
}
const root=new Element('div');
const all=()=>[...root.walk()];
const query=s=>all().find(e=>s.startsWith('.')?e.className.split(' ').includes(s.slice(1)):e.tag===s);
globalThis.document={
  getElementById:id=>id==='root'?root:all().find(e=>e.id===id),
  createElement:t=>new Element(t),createElementNS:(_,t)=>new Element(t),
  querySelector:query,addEventListener(){}
};
globalThis.confirm=()=>true;
async function ready(){
  for(let i=0;i<300;i++){
    if(query('.error'))throw Error(query('.error').text);
    if(query('.layout')&&!query('.notice'))return;
    await wait(20);
  }
  throw Error('UI timeout '+root.text.slice(0,200));
}
async function click(label){
  const item=all().find(e=>e.title===label);
  assert.ok(item,'Missing '+label);
  item.click();await ready();
}
await import('../web/app.js');
await ready();
await click('Try sample documents');
await click('Send');
assert.ok(root.text.includes('12 October') && root.text.includes('18 March'));
await click('View Autumn brief.pdf page 2');
assert.match(query('.viewer').text,/Page 2 of 2/);
await click('Close page');
await click('Summarize');await click('Send');
assert.ok(root.text.includes('Key points'));
await click('Practice');await click('Send');
assert.ok(root.text.includes('_____'));
await click('Ask');
const input=query('textarea');
input.value='Where are the penguins?';input.events.input({target:input});
await click('Send');
assert.ok(root.text.includes("couldn't find"));
await click('New conversation');
query('.thread').click();await ready();
assert.equal(all().filter(e=>e.className==='turn').length,4);
await click('Delete conversation');
assert.equal(query('.thread'),undefined);
const picker=document.getElementById('picker');
picker.files=[new File(['The train arrives on Friday.'],'transit.txt')];
picker.events.change({target:picker});await ready();
assert.ok(root.text.includes('transit.txt'));
await click('Delete transit.txt');
assert.ok(!root.text.includes('transit.txt'));
console.log('PASS: DOM adapter, live API, demo, citations, all modes, history, upload and deletion');
