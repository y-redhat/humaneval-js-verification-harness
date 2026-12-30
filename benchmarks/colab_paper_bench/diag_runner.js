const vm=require('node:vm'),util=require('node:util');
// ── pure-JS sandbox shims (Buffer / URL / URLSearchParams / path) ───────────
// No fs, crypto, net or real require is exposed inside the vm context.
const _TE=new TextEncoder(), _TD=new TextDecoder();
function _u8(s){ return Array.from(_TE.encode(String(s))); }
function _b64enc(b){
  const T='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'; let o='';
  for(let i=0;i<b.length;i+=3){
    const x=b[i], y=i+1<b.length?b[i+1]:undefined, z=i+2<b.length?b[i+2]:undefined;
    o+=T[x>>2]+T[((x&3)<<4)|((y===undefined?0:y)>>4)];
    o+=(y===undefined?'=':T[((y&15)<<2)|((z===undefined?0:z)>>6)]);
    o+=(z===undefined?'=':T[z&63]);
  }
  return o;
}
const _B64T='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
function _b64dec(s){
  s=String(s).replace(/[^A-Za-z0-9+/]/g,''); const o=[];
  for(let i=0;i<s.length;i+=4){
    const a=_B64T.indexOf(s[i]),b=_B64T.indexOf(s[i+1]);
    const c=i+2<s.length?_B64T.indexOf(s[i+2]):-1, d=i+3<s.length?_B64T.indexOf(s[i+3]):-1;
    const n=((a<0?0:a)<<18)|((b<0?0:b)<<12)|((c<0?0:c)<<6)|(d<0?0:d);
    o.push((n>>16)&255); if(c>=0) o.push((n>>8)&255); if(d>=0) o.push(n&255);
  }
  return o;
}
function _hexdec(s){
  s=String(s).replace(/[^0-9a-fA-F]/g,''); const o=[];
  for(let i=0;i+1<s.length;i+=2){ const v=parseInt(s.slice(i,i+2),16); if(!Number.isNaN(v)) o.push(v); }
  return o;
}
function _hexenc(b){ return b.map(x=>(x&255).toString(16).padStart(2,'0')).join(''); }
function _latin1dec(b){ return b.map(x=>String.fromCharCode(x&255)).join(''); }
class _Buf{
  constructor(bytes){ this._b=Array.from(bytes||[]); }
  get length(){ return this._b.length; }
  toString(enc){
    enc=String(enc||'utf8').toLowerCase();
    if(enc==='base64') return _b64enc(this._b);
    if(enc==='hex') return _hexenc(this._b);
    if(enc==='latin1'||enc==='binary'||enc==='ascii') return _latin1dec(this._b);
    return _TD.decode(new Uint8Array(this._b));
  }
  toJSON(){ return {type:'Buffer',data:this._b.slice()}; }
  slice(a,b){ return new _Buf(this._b.slice(a,b)); }
  subarray(a,b){ return this.slice(a,b); }
  equals(o){ return o&&o._b&&o._b.length===this._b.length&&o._b.every((x,i)=>x===this._b[i]); }
  compare(o){ const n=Math.min(this._b.length,o._b.length);
    for(let i=0;i<n;i++){ if(this._b[i]!==o._b[i]) return this._b[i]<o._b[i]?-1:1; }
    return this._b.length===o._b.length?0:(this._b.length<o._b.length?-1:1); }
  indexOf(v,i){ return this._b.indexOf(v,i||0); }
  includes(v,i){ return this._b.indexOf(v,i||0)>=0; }
}
function _toBuf(x,enc){
  if(x instanceof _Buf) return new _Buf(x._b);
  if(typeof x==='string'){
    enc=String(enc||'utf8').toLowerCase();
    if(enc==='hex') return new _Buf(_hexdec(x));
    if(enc==='base64'||enc==='base64url') return new _Buf(_b64dec(x));
    if(enc==='latin1'||enc==='binary'||enc==='ascii') return new _Buf(Array.from(x,c=>c.charCodeAt(0)&255));
    return new _Buf(_u8(x));
  }
  if(Array.isArray(x)||ArrayBuffer.isView(x)) return new _Buf(Array.from(x));
  if(x&&typeof x==='object'&&Array.isArray(x.data)) return new _Buf(x.data);
  try{ return new _Buf(_u8(String(x))); }catch(e){ return new _Buf([]); }
}
const BufferShim={
  from:(x,enc)=>_toBuf(x,enc),
  alloc:(n,f)=>{ const b=new _Buf(new Array(Math.max(0,n|0)).fill(typeof f==='number'?f&255:0)); return b; },
  allocUnsafe:n=>BufferShim.alloc(n,0),
  concat:(list,total)=>{
    const arr=[]; for(const b of list){ const bb=_toBuf(b); for(const x of bb._b) arr.push(x); }
    if(total!==undefined) arr.length=Math.min(arr.length,total);
    return new _Buf(arr);
  },
  isBuffer:x=>x instanceof _Buf,
  byteLength:(s,enc)=>_toBuf(s,enc).length,
  compare:(a,b)=>(_toBuf(a).compare(_toBuf(b))),
};

// ── URL / URLSearchParams (RFC3986 subset, pure JS) ─────────────────────────
function _dec(s){ try{ return decodeURIComponent(String(s).replace(/\+/g,' ')); }catch(e){ return String(s); } }
class URLSearchParamsShim{
  constructor(init){
    this._p=[];
    if(typeof init==='string'){
      const q=init[0]==='?'?init.slice(1):init;
      if(q) for(const part of q.split('&')){
        if(part==='') continue;
        const i=part.indexOf('=');
        if(i<0) this._p.push([_dec(part),'']);
        else this._p.push([_dec(part.slice(0,i)),_dec(part.slice(i+1))]);
      }
    }else if(init instanceof URLSearchParamsShim){ this._p=init._p.map(p=>p.slice()); }
    else if(Array.isArray(init)){ this._p=init.map(p=>[String(p[0]),String(p[1])]); }
    else if(init&&typeof init==='object'){ this._p=Object.keys(init).map(k=>[String(k),String(init[k])]); }
  }
  has(k){ k=String(k); return this._p.some(p=>p[0]===k); }
  get(k){ k=String(k); const f=this._p.find(p=>p[0]===k); return f?f[1]:null; }
  getAll(k){ k=String(k); return this._p.filter(p=>p[0]===k).map(p=>p[1]); }
  set(k,v){ k=String(k); let done=false; this._p=this._p.filter(p=>p[0]!==k||(done?false:(p[1]=String(v),done=true,true)));
    if(!done) this._p.push([k,String(v)]); }
  append(k,v){ this._p.push([String(k),String(v)]); }
  delete(k){ k=String(k); this._p=this._p.filter(p=>p[0]!==k); }
  get size(){ return this._p.length; }
  keys(){ return this._p.map(p=>p[0])[Symbol.iterator](); }
  values(){ return this._p.map(p=>p[1])[Symbol.iterator](); }
  entries(){ return this._p.map(p=>p.slice())[Symbol.iterator](); }
  forEach(fn){ for(const p of this._p) fn(p[1],p[0],this); }
  toString(){
    return this._p.map(([k,v])=>encodeURIComponent(k)+'='+encodeURIComponent(v)).join('&');
  }
  [Symbol.iterator](){ return this.entries(); }
}
const _RE_URL=/^(?:([A-Za-z][A-Za-z0-9+.\-]*):)?(?:\/\/([^\/?#]*))?([^?#]*)(\?[^#]*)?(#[\s\S]*)?$/;
function _parseParts(s){
  const m=_RE_URL.exec(String(s)); if(!m) return null;
  let scheme=m[1]?m[1].toLowerCase():undefined;
  const hasAuth=m[2]!==undefined;
  let authRaw=m[2]||''; let path=m[3]||''; const query=m[4]&&m[4].length>1?m[4].slice(1):''; const hash=m[5]&&m[5].length>1?m[5]:'';
  let userinfo='',host='',port='';
  if(hasAuth){
    const at=authRaw.lastIndexOf('@');
    if(at>=0){ userinfo=authRaw.slice(0,at); authRaw=authRaw.slice(at+1); }
    if(authRaw.startsWith('[')){
      const rb=authRaw.indexOf(']'); host=authRaw.slice(0,rb+1); const rest=authRaw.slice(rb+1);
      if(rest.startsWith(':')) port=rest.slice(1);
    }else{
      const c=authRaw.lastIndexOf(':');
      if(c>=0){ host=authRaw.slice(0,c); port=authRaw.slice(c+1); } else host=authRaw;
    }
    host=host.toLowerCase();
  }
  return {scheme,hasAuth,userinfo,host,port,path,query,hash};
}
function _normPath(p){
  if(!p) return '';
  const abs=p.startsWith('/'); const segs=p.split('/'); const out=[];
  for(const s of segs){
    if(s===''||s==='.') continue;
    if(s==='..'){ if(out.length&&out[out.length-1]!=='..') out.pop(); else if(!abs) out.push('..'); }
    else out.push(s);
  }
  let r=(abs?'/':'')+out.join('/');
  if(p.endsWith('/')&&!r.endsWith('/')) r+='/';
  if(abs&&r==='') r='/';
  return r;
}
function _mergePath(basePath,relPath){
  if(relPath.startsWith('/')) return _normPath(relPath);
  const i=basePath.lastIndexOf('/');
  const dir=i>=0?basePath.slice(0,i+1):'';
  const merged=dir+relPath;
  if(!merged) return '';
  const r=_normPath(merged);
  return relPath.endsWith('/')&&!r.endsWith('/')?r+'/':r;
}
const _DEFPORT={http:'80',https:'443',ws:'80',wss:'443',ftp:'21'};
function _buildHref(o){
  let s='';
  if(o.scheme) s+=o.scheme+':';
  if(o.hasAuth){
    s+='//';
    if(o.userinfo) s+=o.userinfo+'@';
    s+=o.host;
    if(o.port) s+=':'+o.port;
  }
  s+=o.path;
  if(o.query!==undefined&&o.query!==null&&o.query!=='') s+='?'+o.query;
  if(o.hash) s+=o.hash;
  return s;
}
class URLShim{
  constructor(input,base){
    let str=String(input);
    let parts=_parseParts(str);
    if(base!==undefined&&base!==null){
      const b=(base instanceof URLShim)?base:_newURL(String(base));
      if(!/^[A-Za-z][A-Za-z0-9+.\-]*:/.test(str)){
        const BS={scheme:b._scheme,hasAuth:b._hasAuth,userinfo:b._userinfo,host:b._host,port:b._port,path:b._path,query:b._query,hash:b._hash};
        if(str===''){ parts=Object.assign({},BS,{hash:''}); }
        else if(str.startsWith('#')){ parts=Object.assign({},BS,{hash:str}); }
        else if(str.startsWith('?')){ parts=Object.assign({},BS,{query:str.slice(1),hash:''}); }
        else if(str.startsWith('//')){ const r=_parseParts(b._scheme+':'+str); parts=r; }
        else{
          const r=_parseParts(str)||{};
          parts={scheme:b._scheme,hasAuth:b._hasAuth,userinfo:b._userinfo,host:b._host,port:b._port,
                 path:_mergePath(b._path||'/',r.path||''),query:r.query||'',hash:r.hash||''};
        }
      }
    }
    if(!parts) parts={scheme:undefined,hasAuth:false,userinfo:'',host:'',port:'',path:'',query:'',hash:''};
    this._scheme=parts.scheme;
    this._hasAuth=parts.hasAuth;
    this._userinfo=parts.userinfo||'';
    this._host=parts.host||'';
    this._port=parts.port||'';
    if(_DEFPORT[this._scheme]===this._port) this._port='';
    let p=parts.path||'';
    if(this._hasAuth&&(p===''||!p.startsWith('/'))) p='/'+(p||'');
    if(p&&!p.startsWith('/')&&this._hasAuth) p='/'+p;
    this._path=p||(this._hasAuth?'/':'');
    if(this._path.length>1&&this._path.endsWith('/')){ /* preserve */ }
    this._query=(parts.query===undefined||parts.query===null)?'':parts.query;
    this._hash=parts.hash||'';
    this.searchParams=new URLSearchParamsShim(this._query);
  }
  get protocol(){ return this._scheme?this._scheme+':':''; }
  get hostname(){ return this._host; }
  get host(){ return this._port?this._host+':'+this._port:this._host; }
  get port(){ return this._port; }
  get pathname(){ return this._path; }
  get search(){ return this._query?'?'+this._query:''; }
  get hash(){ return this._hash; }
  get origin(){ return this._scheme?this._scheme+'://'+this.host:''; }
  get href(){
    let s='';
    if(this._scheme) s+=this._scheme+':';
    if(this._hasAuth){
      s+='//';
      if(this._userinfo) s+=this._userinfo+'@';
      s+=this._host;
      if(this._port) s+=':'+this._port;
    }
    s+=this._path;
    if(this._query) s+='?'+this._query;
    if(this._hash) s+=this._hash;
    return s;
  }
  toString(){ return this.href; }
  toJSON(){ return this.href; }
}
function _newURL(input,base){ return new URLShim(input,base); }
for(const k of ['href','protocol','host','hostname','port','pathname','search','hash','origin']){
  // keep plain getters; nothing else needed
}

// ── path (posix) ────────────────────────────────────────────────────────────
function _pNorm(p){
  p=String(p);
  if(p==='') return '.';
  const abs=p.startsWith('/'); const trailing=p.endsWith('/');
  const out=[]; for(const s of p.split('/')){
    if(s===''||s==='.') continue;
    if(s==='..'){ if(out.length&&out[out.length-1]!=='..') out.pop(); else if(!abs) out.push('..'); }
    else out.push(s);
  }
  let r=out.join('/');
  if(!r&&!abs) r='';
  r=(abs?'/':'')+r;
  if(trailing&&!r.endsWith('/')) r+='/';
  return r||(abs?'/':'.');
}
function _pJoin(...args){
  const parts=args.map(String).filter(x=>x!=='');
  if(!parts.length) return '.';
  const j=parts.join('/');
  return _pNorm(j);
}
function _pDirname(p){
  p=String(p);
  if(p==='') return '.';
  let end=p.length;
  while(end>1&&p[end-1]==='/') end--;
  const s=p.slice(0,end);
  const i=s.lastIndexOf('/');
  if(i<0) return '.';
  if(i===0) return '/';
  let d=s.slice(0,i);
  while(d.length>1&&d.endsWith('/')) d=d.slice(0,-1);
  return d===''?'.':d;
}
function _pBasename(p,ext){
  p=String(p); if(ext!==undefined) ext=String(ext);
  let end=p.length;
  while(end>1&&p[end-1]==='/') end--;
  const s=p.slice(0,end); const i=s.lastIndexOf('/');
  let b=i>=0?s.slice(i+1):s;
  if(b===''&&i<0) return '';
  if(ext!==undefined&&ext&&b.endsWith(ext)) b=b.slice(0,b.length-ext.length);
  return b;
}
function _pExtname(p){
  const b=_pBasename(p);
  const i=b.lastIndexOf('.');
  if(i<=0) return '';
  if(i===b.length-1&&b.length===1) return '';
  return b.slice(i);
}
function _pParse(p){
  p=String(p);
  let root=''; if(p.startsWith('/')) root='/';
  const dir=_pDirname(p);
  const base=_pBasename(p);
  const ext=_pExtname(p);
  const name=ext?base.slice(0,base.length-ext.length):base;
  return {root,dir:dir==='.'&&!p.includes('/')?'':dir,base,ext,name};
}
function _pRelative(from,to){
  const absFrom=_pNorm('/'+String(from)).split('/').filter(Boolean);
  const absTo=_pNorm('/'+String(to)).split('/').filter(Boolean);
  let i=0; while(i<absFrom.length&&i<absTo.length&&absFrom[i]===absTo[i]) i++;
  const up=absFrom.length-i; const rest=absTo.slice(i);
  return [...new Array(up).fill('..'),...rest].join('/');
}
const pathShim={
  sep:'/', delimiter:':',
  basename:_pBasename, dirname:_pDirname, extname:_pExtname,
  parse:_pParse, normalize:_pNorm, join:_pJoin, relative:_pRelative,
  isAbsolute:p=>String(p).startsWith('/'),
  resolve:(...args)=>{
    let r=''; for(let i=args.length-1;i>=0;i--){ const a=String(args[i]); if(!a) continue; r=r?a+'/'+r:a; if(a.startsWith('/')) break; }
    if(!r.startsWith('/')) r='/'+r;
    return _pNorm(r);
  },
};
// Pure-JS shims are ON by default; set PLANNER_RUNNER_SHIM=0 to restore the old empty sandbox.
const _SHIM_ON=(process.env.PLANNER_RUNNER_SHIM||'1')!=='0' && (process.env.PLANNER_RUNNER_SHIM||'1').toLowerCase()!=='off';
const _SANDBOX_SHIMS={Buffer:BufferShim, URL:URLShim, URLSearchParams:URLSearchParamsShim};
const _ALLOWED_MODULES={'path':pathShim,'node:path':pathShim};
function _sandboxRequire(id){
  const k=String(id);
  if(Object.prototype.hasOwnProperty.call(_ALLOWED_MODULES,k)) return _ALLOWED_MODULES[k];
  throw new Error("require is not allowed in sandbox: "+k);
}

let buf='';
process.stdin.on('data',d=>buf+=d);
process.stdin.on('end',()=>{
 const req=JSON.parse(buf),out=[];const norm=v=>v===undefined?undefined:JSON.parse(JSON.stringify(v));
 for(const c of req.cases){const r={id:c.id,ok:false,values:null,error:null,fail:null,args:null};
  try{
   const sb=_SHIM_ON?Object.assign({},_SANDBOX_SHIMS,{require:_sandboxRequire,module:{exports:{}},exports:{}}):{};
   vm.createContext(sb);
   vm.runInContext(c.code+'\n;__r=['+c.calls.join(',')+'];',sb,{timeout:c.timeout||1000});
   const vals=sb.__r;r.values=vals.map(v=>{
     if(v===undefined) return 'undefined';
     try{ const s=JSON.stringify(v); return s===undefined?String(v):s; }catch(e){ return String(v); }
   });
   if(c.log&&sb.__log)r.args=sb.__log.map(e=>e.args.map(v=>v===undefined?'undefined':JSON.stringify(v)));
   if(c.expects){r.ok=true;for(let i=0;i<c.expects.length;i++){const e=c.expects[i],g=norm(vals[i]);
     let parsed; try{ parsed=JSON.parse(e); }catch(err){ r.ok=false; r.fail={call:c.calls[i],expected:e,got:r.values[i],parse_error:String(err.message||err)}; break; }
     const eq=(e==='undefined')?(g===undefined):util.isDeepStrictEqual(g,parsed);
     if(!eq){r.ok=false;r.fail={call:c.calls[i],expected:e,got:r.values[i]};break;}}}else r.ok=true;
  }catch(e){r.ok=false;r.error=(e&&e.name?e.name+': ':'')+String(e&&e.message?e.message:e);}out.push(r);}
 process.stdout.write(JSON.stringify(out));});
