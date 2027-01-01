'use strict'
const $ = id => document.getElementById(id)
const connectHint = 'Allow local network access for this page, then type agent on.'
const luna = (() => {
  const base='http://127.0.0.1:17860'
  const options={credentials:'omit', cache:'no-store', redirect:'error', referrerPolicy:'no-referrer'}
  if (location.hash.startsWith('#app?luna=')) window.history.replaceState(null,'','#app')
  let token='', off=false, connecting
  try {
    sessionStorage.removeItem('uplift-replay.luna')
    off=sessionStorage.getItem('uplift-replay.luna.off')==='1'
  } catch {}
  const clean = s=>token ? s.replaceAll(token,'[redacted]') : s
  async function handshake() {
    const r=await fetch(base+'/session',options).catch(()=>null)
    const data=r?.ok && await r.json().catch(()=>null)
    if (typeof data?.token!=='string' || !data.token) throw Error(connectHint)
    token=data.token
  }
  async function stream(response,receive) {
    const reader=response.body.pipeThrough(new TextDecoderStream()).getReader()
    let buf=''
    try {
      while (true) {
        const {done,value}=await reader.read().catch(()=>({done:true}))
        if (done) throw Error('Reply interrupted.')
        const lines=(buf+value).split('\n')
        buf=lines.pop()
        for (const row of lines) {
          if (!row.trim()) continue
          let msg
          try { msg=JSON.parse(row) } catch { throw Error('Reply interrupted.') }
          if (msg?.error) throw Error(clean(String(msg.error)).slice(0,300))
          if (msg?.done===true) return
          if (typeof msg?.delta!=='string') throw Error('Reply interrupted.')
          receive(msg.delta)
        }
      }
    } finally { reader.cancel().catch(()=>{}) }
  }
  async function call(action,fields={},receive,signal,retry=true) {
    if (!token) await (connecting ??= handshake().finally(()=>{connecting=null}))
    if (signal?.aborted) return null
    const response=await fetch(base+'/api',{
      ...options, method:'POST', signal, body:JSON.stringify({action,...fields}),
      headers:{Authorization:'Bearer '+token,'Content-Type':'application/json'}
    }).catch(()=>null)
    if (signal?.aborted) return null
    if (!response || [401,403].includes(response.status)) {
      token=''
      if (response?.status===401 && retry) return call(action,fields,receive,signal,false)
      throw Error(connectHint)
    }
    if (receive && response.ok && response.headers.get('content-type')?.includes('application/x-ndjson'))
      return stream(response,receive)
    const data=await response.json().catch(()=>null)
    if (signal?.aborted) return null
    if (!response.ok || !data || data.error) throw Error(clean(String(data?.error||connectHint)).slice(0,300))
    return data
  }
  return {
    call,clean,
    get connected() { return !!token },
    get enabled() { return !off },
    enable(on) {
      off=!on
      try { sessionStorage.setItem('uplift-replay.luna.off',on?'0':'1') } catch {}
    }
  }
})()
const get = async path=>{
  const response = await fetch(path)
  if (!response.ok) throw Error('Missing '+path)
  return response
}
get('./replay_rules.txt').then(r=>r.text()).then(text=>{
  $('rules').textContent = text
  if (location.hash==='#app') $('app').scrollIntoView()
}).catch(()=>{ $('rules').textContent='Could not load replay_rules.txt' })
const ci = get('./ci.json').then(r=>r.json()).then(data=>{
  if (!Array.isArray(data?.checks) || !Array.isArray(data.corpus)) return null
  const sha = data.commit, copy = $('commit')
  if (typeof sha==='string' && /^[0-9a-f]{40}$/i.test(sha)) {
    copy.hidden = false
    copy.title = sha
    copy.setAttribute('aria-label','Copy commit '+sha)
    copy.textContent = sha.slice(0,9)
    copy.onclick = async ()=>{
      try {
        await navigator.clipboard.writeText(sha)
        copy.textContent = 'Copied'
        setTimeout(()=>{ copy.textContent=sha.slice(0,9) },1300)
      } catch { window.prompt('Copy commit SHA',sha) }
    }
  }
  $('agent').hidden = data.agent!=='agent.json'
  $('release').hidden = false
  return data
}).catch(()=>null)
const pageSize = 64
function add(parent, tag, cls='', text='') {
  const node = document.createElement(tag)
  node.className = cls
  node.textContent = text
  parent.append(node)
  return node
}
function button(parent, label, action, cls='link', title='') {
  const b = add(parent,'button',cls,label)
  b.onclick = action
  if (title) b.title = title
  return b
}
const dismiss = () => $('inspector').hidden = true
const byId = id => current.index.get(id)
const refs = (s,space) => s.accesses.filter(a => a.space === space)
const mapped = a => a.width && a.stop>a.start && a.leafOffsets?.some(x=>x!=null && x>=a.start && x<a.stop)
const bound = s => s.members || s.box
const inside = (s,i) => s.members ? s.members.has(i) :
  s.box && s.bounds.every(([key,[a,b]]) => a <= current.leaves[i][key] && current.leaves[i][key] <= b)
const locationOf = s => s.line ? 'L'+s.line : s.pc ? (current.format==='SASS'?'PC ':'Byte ')+s.pc : ''
const range = (a,b) => a===b ? a : a+'–'+b
const unique = items => [...new Set(items)]
let saved, current, selected, leaf, visible, spaces, expanded, showIdle, subset, startAt
let catalogue=[], fetching, local=[]
const maps = new Map()

function load(c) {
  pending?.abort()
  current = c
  $('cases').value = c.key
  $('cases').title = [c.format,c.kernel,c.arch,c.scope].filter(Boolean).join(' · ')
  $('log').replaceChildren()
  showIdle = false
  leaf = null
  view(c.sites,c.spaces,byId(c.conflicts[0]?.from) || c.sites[0])
}

function view(sites,rows,target=selected,members=null) {
  visible = sites
  spaces = rows
  dismiss()
  expanded = new Set()
  subset = members
  leaf = subset?.length===1 ? subset[0] : null
  selected = sites.includes(target) ? target : sites[0]
  $('plot').scrollTop = 0
  $('reset').hidden = !subset && sites.length===current.sites.length && rows.length===current.spaces.length
  const pages = $('pages')
  pages.hidden = sites.length<=pageSize
  pages.replaceChildren()
  if (!pages.hidden) for (let i=0;i<sites.length;i+=pageSize)
    add(pages,'option','',range(i,Math.min(i+pageSize,sites.length)-1)).value=i
  draw()
  pick(selected,leaf,false)
}

// One column per static site. A row only represents potential issuers before guards.
function draw() {
  const root = $('rows'), c = current
  startAt = Math.floor(visible.indexOf(selected)/pageSize)*pageSize
  const columns = visible.slice(startAt,startAt+pageSize)
  $('pages').value = startAt
  root.replaceChildren()
  root.style.setProperty('--cols',columns.length)
  $('count').textContent = visible.length+' static sites'
  function track(name,cls,cell,click) {
    const row = add(root,'div','track '+cls)
    const rail = click ? button(row,name,click,'rail') : add(row,'span','rail',name)
    columns.forEach((s,i) => {
      const [mark,style,tip,member] = cell(s,i) || []
      const label = '@'+s.id+'  '+s.asm+(tip?'\n'+tip:'')
      const n = mark ? button(row,mark,()=>pick(s,member),'column '+style,label)
                     : add(row,'span','column empty',cls?'░':'')
      if (mark==='●') {
        n.textContent = ''
        add(n,'i','dot')
        n.setAttribute('aria-label',name+' · '+label)
      }
      if (mark) n.tabIndex = -1
      if (selected===s) n.classList.add('current')
    })
    return rail
  }
  const indices = subset || c.leaves.map((_,i)=>i)
  const fields = c.issuers.map(x=>x.name).filter(name=>indices.every(i=>Object.hasOwn(c.leaves[i],name)))
  const coord = (i,field) => field==null ? i : c.leaves[i][field]
  const label = (field,a,b) => (field==='invocation'?'inv. ':field ? field+' ':'$')+range(a,b)
  function issuer(name,ids,key) {
    const single = ids.length===1, open = expanded.has(key)
    const rail = track(name,'',s=>ids.some(i=>inside(s,i)) && ['●','',name,single?ids[0]:null],
      single ? null : ()=>{
        if (open) expanded.delete(key)
        else {
          if (indices.length>256) for (const k of expanded) if (k.startsWith('root') && !key.startsWith(k+'/')) expanded.delete(k)
          expanded.add(key)
        }
        draw()
      })
    if (key!=='root') rail.classList.add(single?'leaf':'nested')
    rail.title = name
    if (single) { rail.dataset.index=ids[0]; return }
    rail.classList.add('fold')
    rail.setAttribute('aria-expanded',open)
    if (!open) return
    // Split the first varying coordinate, then roll wide lists into display ranges.
    const field = fields.find(k=>ids.some(i=>coord(i,k)!==coord(ids[0],k)))
    const groups = new Map()
    for (const i of ids) {
      const value = coord(i,field)
      if (!groups.has(value)) groups.set(value,[])
      groups.get(value).push(i)
    }
    const values = [...groups.keys()].sort((a,b)=>a-b)
    const stride = values.length<=32 ? 1 : Math.ceil(values.length/8)
    for (let j=0;j<values.length;j+=stride) {
      const chunk = values.slice(j,j+stride)
      issuer(label(field,chunk[0],chunk.at(-1)),chunk.flatMap(n=>groups.get(n)),key+'/'+j)
    }
  }
  if (columns.some(bound) && indices.length) {
    const field = fields.at(-1)
    const values = indices.map(i=>coord(i,field))
    const title = values.every((x,i)=>x===values[0]+i) ? label(field,values[0],values.at(-1)) : indices.length+' issuers'
    issuer(title,indices,'root')
  }
  if (c.rolled) {
    const rail=track(c.leafCount+' rolled','',s=>s.issuer ? ['●','',s.issuer] : ['?','open','Unbound selector'],()=>run('replay list issuers'))
    rail.title='Declared issuers · show topology'
  } else if (!indices.length || columns.some(s=>!bound(s))) track('unbound','',s=>(!indices.length || !bound(s)) && ['?','open','Issuer unbound'])
  let idle = 0
  maps.clear()
  for (const {name,owner,scope} of spaces) {
    const used = columns.filter(s=>refs(s,name).length)
    if (!used.length) { idle++; if (!showIdle) continue }
    const key = 'space:'+name
    const rail = track(name,'memory',s=>{
      const items = refs(s,name), modes = unique(items.map(a=>a.mode))
      if (!items.length) return
      const mode = modes.some(m=>!['r','w','rw'].includes(m)) ? 'open' : modes.length>1?'rw':modes[0]
      return [mode==='open'?'?':'▓',mode,items.map(a=>name+' '+a.mode+' '+a.ref).join('\n')]
    },used.length ? ()=>{ expanded.has(key) ? expanded.delete(key) : expanded.add(key); draw() } : null)
    rail.title = name+' · owner '+owner+' · scope '+scope
    if (!used.length) continue
    rail.classList.add('fold')
    rail.setAttribute('aria-expanded',expanded.has(key))
    if (expanded.has(key)) {
      const box=add(root,'div','map')
      maps.set(name,()=>{
        const s = used.includes(selected) ? selected : used[0]
        box.replaceChildren()
        const head=add(box,'div','bytes')
        link(head,s.id)
        button(head,'show '+name,()=>run('replay show '+name))
        for (const a of refs(s,name)) {
          if (mapped(a)) matrix(box,a)
          else add(box,'div',a.mode,a.mode+'  '+a.ref)
        }
      })
    }
  }
  $('idle').hidden = !idle
  $('idle').textContent = showIdle?'Hide idle':'+'+idle+' idle'
  for (const show of maps.values()) show()
  markLeaf()
}

function markLeaf() {
  for (const r of $('rows').querySelectorAll('[data-index]')) r.classList.toggle('member',+r.dataset.index===leaf)
}
function pick(s,member=null,focus=true) {
  if (!s) return
  if (!visible.includes(s)) view(current.sites,current.spaces,s)
  selected = s
  leaf = subset?.length===1 ? subset[0] : member
  const pos = visible.indexOf(s)
  if (pos<startAt || pos>=startAt+pageSize) draw()
  const i = pos-startAt
  $('site').textContent = '@'+s.id
  $('instruction').textContent = s.asm
  $('instruction').title = s.asm
  $('prev').disabled = !pos
  $('next').disabled = pos===visible.length-1
  $('rows').querySelectorAll('.current').forEach(n=>n.classList.remove('current'))
  $('rows').querySelectorAll('.column:nth-child('+(i+2)+')').forEach(n=>n.classList.add('current'))
  markLeaf()
  const plot = $('plot'), row = $('rows').firstChild, cell = row.children[i+1]
  const left = cell.getBoundingClientRect().left - plot.getBoundingClientRect().left
  if (left < row.firstChild.offsetWidth || left+cell.offsetWidth>plot.clientWidth) {
    const cells = Math.floor((plot.clientWidth-row.firstChild.offsetWidth)/cell.offsetWidth)
    plot.scrollLeft = cell.offsetWidth*(i-Math.floor(cells/2))
  }
  for (const show of maps.values()) show()
  if (focus || !$('inspector').hidden) inspect(s)
}
function link(parent,id) {
  return button(parent,'@'+id,()=>pick(byId(id)),'link',byId(id)?.asm)
}

function matrix(parent,a) {
  const head = add(parent,'div','bytes')
  const offset = a.leafOffsets[leaf]
  const page = a.width*256
  const first = a.start+Math.floor(((offset??a.start)-a.start)/page)*page
  const stop = Math.min(a.stop,first+page)
  head.textContent = a.space+' · '+a.width+' B/cell · bytes ['+first+', '+stop+')'
  if (offset!=null) add(head,'strong',a.mode,'+'+offset)
  const grid = add(parent,'div','matrix '+a.mode)
  const hits = new Set(a.leafOffsets)
  for (let x=first,i=0; i<256 && x<stop; x+=a.width,i++) {
    if (i%32===0) add(grid,'code','','0x'+x.toString(16))
    const n = add(grid,'i',(hits.has(x)?'hit':'')+(offset===x?' focus':''))
    n.title = a.buffer+' + '+x+' … '+(x+a.width-1)+' B'
  }
}

function paged(parent,rows,render,size=pageSize) {
  if (rows.length<=size) return render(parent,rows)
  const nav = add(parent,'div','pager')
  const output = add(parent,'div')
  let start=0
  const prev = button(nav,'←',()=>show(start-size),'link','Previous results')
  const label = add(nav,'span')
  const next = button(nav,'→',()=>show(start+size),'link','Next results')
  function show(at) {
    start=at
    prev.disabled = !at
    next.disabled = at+size>=rows.length
    label.textContent = (at+1)+'–'+Math.min(at+size,rows.length)+' / '+rows.length
    output.replaceChildren()
    render(output,rows.slice(at,at+size))
  }
  show(0)
}

function relation(parent,d,open) {
  const details = add(parent,'details')
  details.open = open
  const line = add(details,'summary','relation')
  add(line,'b','',d.kind)
  line.append('  ')
  link(line,d.from)
  line.append(' ↔ ')
  link(line,d.to)
  line.append('  '+d.space+'  ')
  const q = d.query
  add(line,'span',d.status==='ok'?'good':'open',q?.state || d.status)
  const order = q?'q'+q.id+'  '+q.write+' → @'+q.read+' · '+q.state:''
  add(details,'code','condition',[d.condition,order,'Static '+d.status+' · '+d.order+' order'].filter(Boolean).join('\n'))
}
function inspect(s) {
  $('inspector').hidden=false
  const info = $('info')
  info.replaceChildren()
  const source = add(info,'article')
  const meta = add(source,'div','meta')
  add(meta,'code','','@'+s.id)
  meta.append(locationOf(s))
  const asm = add(source,'div','asm')
  const op = s.asm.split(' ')[0]
  add(asm,'b','',op)
  asm.append(s.asm.slice(op.length))
  const fields = add(source,'dl')
  function field(key,value,cls='') {
    if (value==null || value==='') return
    add(fields,'dt','',key)
    const line = add(fields,'dd',cls)
    for (const word of String(value).split(/(@[\w:]+)/))
      if (word.startsWith('@') && byId(word.slice(1))) link(line,word.slice(1))
      else line.append(word)
  }
  field('Bytes',s.bytes)
  field('Issuer',s.issuer)
  if (leaf!=null) field('Selected',Object.entries(current.leaves[leaf]).map(([k,v])=>k+' '+v).join(' · ')||'$'+leaf,'good')
  field('Ranges',s.ranges)
  field('Path',s.path)
  field('Guard',s.guard)
  if (s.targets?.length) field('Targets',s.targets.map(t=>'@'+t).join(' '))
  field('Reads',s.reads)
  field('Open',s.open.join(' · '),'open')
  if (s.accesses.length) {
    const accesses = add(info,'article')
    accesses.style.setProperty('--name',Math.min(14,Math.max(6,...s.accesses.map(a=>a.space.length)))+'ch')
    add(add(accesses,'h3','','Accesses'),'span','',s.accesses.length)
    for (const a of s.accesses) {
      const row = add(accesses,'div','access')
      row.title = a.role || a.space
      add(row,'span','',a.space)
      add(row,'b',a.mode,a.mode)
      add(row,'span','',a.ref.replace('   width ',' · '))
    }
    for (const a of s.accesses) if (mapped(a)) matrix(accesses,a)
  }
  const deps = current.conflicts.filter(d=>[d.from,d.to].includes(s.id))
  if (deps.length) {
    const article = add(info,'article')
    add(add(article,'h3','','Async · clobber pairs'),'span','',deps.length)
    paged(article,deps,(box,page)=>page.forEach((d,i)=>relation(box,d,i===0)))
  }
  info.scrollTop = 0
}

// Commands query saved records. The bridge accepts only list, open and ask.
const history = []
let cursor=0, draft='', pending
const line = (parent,value,cls='')=>add(parent,'div',cls,value)
class CommandError extends Error {}
function fail(message='Unrecognized Replay command.') { throw new CommandError(message) }

async function connect(refresh=false) {
  if (!refresh && catalogue.length) return
  if (!fetching) fetching=luna.call('list').then(({cases})=>{
    if (!Array.isArray(cases)) throw Error(connectHint)
    catalogue=cases.filter(r=>typeof r?.name==='string' && r.name)
    $('corpus')?.remove()
    const group=add($('cases'),'optgroup')
    group.id='corpus'
    group.label='Corpus'
    for (const {name} of catalogue) add(group,'option','',name).value='corpus:'+name
    $('cases').value=current.key
  }).finally(()=>{fetching=null})
  await fetching
}

async function listCases(out,filter) {
  try { await connect() } catch (e) { line(out,e.message,'open') }
  const available=new Map([...saved,...local].map(c=>[c.id,{name:c.id,format:c.format}]))
  for (const c of catalogue) available.set(c.name,c)
  const records=[...available.values()].filter(c=>(c.name+' '+c.format).toLowerCase().includes(filter.toLowerCase()))
  if (!records.length) fail('No matching cases. Try replay list.')
  line(out,records.length+' cases','muted')
  paged(out,records,(box,page)=>{
    for (const {name,format} of page) {
      button(box,name,()=>run('open '+name))
      box.append('  '+(format||'')+'\n')
    }
  })
}

async function choose(out,name) {
  const file=[...local,...saved].find(c=>c.id===name)
  if (!file) await connect()
  let c=file
  if (catalogue.some(r=>r.name===name)) {
    if (current.key==='corpus:'+name) return
    const wait=line(out,'Opening…','muted')
    try {
      const data=await luna.call('open',{case:name})
      if (!out.isConnected || $('log').lastChild!==out) return false
      c=prepare(data)[0]
      c.key='corpus:'+name
      c.id=name
    } finally { wait.remove() }
  }
  if (!c) fail('Unknown case '+name+'. Try replay list.')
  if (c!==current) {
    load(c)
    $('log').append(out)
  }
}

function answer(note,text) {
  const names=new Set([...catalogue.map(c=>c.name),...saved.map(c=>c.id)])
  note.replaceChildren()
  let name=current.id
  for (const part of text.split(/(@?[\w][\w.:-]*[\w]|\w)/)) {
    if (names.has(part)) {
      name=part
      button(note,part,()=>run('open '+part))
    } else if (part.startsWith('@') && (name!==current.id || byId(part.slice(1)))) {
      const cmd='replay '+name+' show '+part
      button(note,part,()=>run(cmd))
    } else note.append(part)
  }
}

async function ask(out,question,command='',error='') {
  if (!luna.enabled) return line(out,'Luna is off. Type agent on.','muted')
  if (!out.isConnected || $('log').lastChild!==out) return
  const task=pending=new AbortController()
  const input=$('input'), terminal=$('terminal')
  input.readOnly=true
  const note=line(out,'Luna ','reply')
  const spinner=button(note,'',()=>task.abort(),'spinner','Cancel reply (Esc)')
  spinner.setAttribute('aria-label',spinner.title)
  note.append(' ')
  const body=add(note,'span')
  terminal.scrollTop=terminal.scrollHeight
  let text=''
  function receive(delta) {
    if (task.signal.aborted) return
    const follow=terminal.scrollHeight-terminal.clientHeight-terminal.scrollTop<3
    text+=delta
    body.textContent=luna.clean(text).trimStart().split(/\r?\n/).filter(s=>s.trim()).slice(0,3).join('\n')
    if (follow) terminal.scrollTop=terminal.scrollHeight
  }
  function finish(error) {
    if (pending!==task) return
    pending=null
    input.readOnly=false
    if (document.activeElement===spinner) input.focus({preventScroll:true})
    spinner.replaceWith('·')
    const reply=body.textContent.trim()
    answer(body,reply)
    if (error || !reply) add(body,'span','muted',(reply?' · ':'')+(error||'No answer received.'))
  }
  task.signal.addEventListener('abort',()=>finish('Cancelled.'))
  const imported=local.includes(current)
  try {
    const result=await luna.call('ask',{stream:'1',archived:current.check?'yes':'no',
      case:imported?'':current.id,site:imported?'':selected.id,question,command,error},receive,task.signal)
    if (typeof result?.answer==='string') receive(result.answer)
    finish()
  } catch (e) { finish(e.message) }
}

function definition(out) {
  const link=add(out,'a','link','agent.json ↓')
  link.href='./agent.json'
  link.download='agent.json'
}

async function dispatch(out,text) {
  const input=text.replace(/^\.\/(?:clis\/cli\s+)?/,'')
  if (input==='agent') {
    if (luna.enabled && !luna.connected) await connect().catch(()=>{})
    line(out,!luna.enabled?'Luna off':luna.connected?'Luna on':'Luna unavailable · '+connectHint,'muted')
    return definition(out)
  }
  const toggle=/^(?:replay\s+)?agent\s+(on|off)$/i.exec(input)
  if (toggle) {
    const on=toggle[1].toLowerCase()==='on'
    if (on) await connect(true)
    luna.enable(on)
    return line(out,on?'Luna on · '+catalogue.length+' cases':'Luna off','muted')
  }
  const direct=/^(?:ask|luna)\s+(.+)$/i.exec(input)
  if (direct) return ask(out,direct[1])
  const words=input.split(/\s+/)
  const [type,action,topic]=words
  if (type==='open') {
    if (!action) fail('A case name is required.')
    if (await choose(out,words.slice(1).join(' '))===false) return
    return query(out,['replay','viz','extend'])
  }
  if (['replay','async'].includes(type)) {
    if (action==='list' && !['ops','issuers','spaces','unresolved','conflicts'].includes(topic))
      return listCases(out,words.slice(2).filter(w=>!['--all','cases'].includes(w)).join(' '))
    if (action && !['list','show','viz','check','agent','ci'].includes(action)) {
      if (await choose(out,action)===false) return
      if (!topic) words.push('viz','extend')
    }
  } else if (input!=='help') return ask(out,text)
  return query(out,words)
}

function query(out,words) {
  const c = current
  const say = (text,cls)=>line(out,text,cls)
  const cmd = (label,text=label) => button(out,label,()=>run(text))
  if (words.join(' ')==='help') {
    say('Ask Luna in plain text · agent · agent on · agent off')
    say('replay list [FILTER] · open CASE · ↑ ↓ history · Esc cancel · clear')
    say('Use replay [CASE] or async [CASE]. The selected case is the default.','muted')
    for (const entry of ['replay list','replay list spaces','replay list issuers','replay list ops','replay list unresolved',
      'replay show @'+selected.id,'replay show --raw','replay viz extend','replay check','replay ci','replay agent',
      'async list conflicts','async show @'+selected.id,'async check']) {
      cmd(entry)
      out.append('\n')
    }
    say('Filters for list ops and viz   --space NAME   --issuer NAME[N]')
    say('replay show SPACE · replay viz extend [SPACE]')
    say('Archived dependencies only · async list conflicts [@SITE] · async show [@SITE [@OTHER]] · optional --space NAME')
    return
  }
  const type = words.shift()
  if (!['replay','async'].includes(type)) return fail()
  if (words[0]===c.id) words.shift()
  const action = words.shift() || 'list'
  if (type==='replay' && action==='agent' && !words.length) {
    return get('./agent.json').then(r=>r.json()).then(({prompt})=>{
      definition(out)
      if (typeof prompt==='string') say(prompt)
    }).catch(()=>say('Agent export unavailable.','open'))
  }
  if (type==='replay' && action==='ci' && (!words.length || words.join(' ')==='--all')) {
    return ci.then(data=>{
      if (!data) return say('CI archive unavailable.','open')
      say('Archived CI','muted')
      if (/^replay-[\w.:+-]+$/.test(data.run)) say('run      '+data.run)
      if (!$('commit').hidden) say('commit   '+data.commit)
      if (/^\.\/clis\/cli replay ci(?: --all)?$/.test(data.command)) say('command  '+data.command)
      for (const {name,passed,total} of data.checks)
        say(String(passed+'/'+total).padEnd(12)+name,passed===total?'good':'open')
      say('Static rebuilds · executable sections or modules · execution unchecked','muted')
      const table=add(out,'table')
      function row(values,tag='td') {
        const tr=add(table,'tr')
        for (const v of values) add(tr,tag,'',v)
      }
      row(['format','files','units','rebuilt','sites'],'th')
      for (const r of data.corpus) row([r.format,r.inputs,r.units,r.rebuilt,r.sites])
      for (const item of data.open || []) say(item,'open')
    })
  }
  if (type==='replay' && action==='show' && words.join(' ')==='--raw') {
    if (!c.raw) fail('No raw .replay in this export.')
    return paged(out,c.raw,(box,text)=>line(box,text),262144)
  }
  if (action==='list' && (!words.length || words.join(' ')==='cases')) return listCases(out,'')
  const args = [], opts = {}
  while (words.length) {
    const word = words.shift()
    if (['--issuer','--space'].includes(word) && words.length) opts[word.slice(2)] = words.shift().replace(/^['"]|['"]$/g,'')
    else if (word!=='--all') args.push(word.replace(/^@/,''))
  }
  const [topic,ref] = args
  if (type==='async') {
    if (!c.check) fail('No archived Async check for this case.')
    if (!['list','show','check'].includes(action) || action==='list' && topic!=='conflicts' ||
        action==='check' && args.length || args.length>2 || opts.issuer) return fail()
    const ids = action==='show'?args:args.slice(1)
    if (ids.some(id=>!byId(id))) fail('Unknown site. Try replay list ops.')
    const {verdict,coverage,proven} = c.check
    say('Archived · '+verdict+' · '+proven+'/'+c.conflicts.length+' dependencies proved · '+coverage+' coverage','muted')
    if (action==='check') return
    const deps = c.conflicts.filter(d=>(!opts.space || d.space===opts.space) && ids.every(id=>[d.from,d.to].includes(id)))
    if (!deps.length) say('No matching recorded conflicts.')
    paged(out,deps,(box,page)=>page.forEach(d=>relation(box,d,action==='show')))
    return
  }
  if (action==='check' && !args.length) return say(c.issues ? 'Archived Replay · '+c.issues.length+' structural issues · execution unchecked\n'+c.issues.join('\n') : 'No archived structural check.')
  if (action==='list' && topic==='issuers' && args.length===1) {
    say(c.scope,'muted')
    if (c.rolled) say(c.leafCount+' declared issuers · rolled')
    return say(c.issuers.map(x=>x.name+' '+x.count).join(' · '))
  }
  if (action==='show' && args.length===1 && byId(topic)) {
    const s = byId(topic)
    pick(s,null,false)
    const row = say('')
    link(row,s.id)
    row.append('  '+locationOf(s)+'  '+s.asm)
    for (const k of ['issuer','ranges','guard','path','reads','operands','bytes']) if (s[k]) say(k.padEnd(11)+s[k])
    for (const a of s.accesses) say(a.space.padEnd(11)+a.mode+'  '+a.ref)
    if (s.open.length) say('open       '+s.open.join(' · '),'open')
    return
  }
  if (action==='show' && args.length===1) opts.space = topic
  else if (action==='list' && args.length===1 && ['ops','spaces','unresolved'].includes(topic)) {}
  else if (action==='viz' && (!topic || topic==='extend') && args.length<=2) opts.space ||= ref
  else return fail()
  let rows = c.sites, members = null
  const named = c.spaces.filter(space=>!opts.space || space.name===opts.space)
  if (!named.length) fail('Unknown space or site. Try replay list spaces or replay list ops.')
  if (opts.issuer) {
    const m = /^(\w+)(?:\[(\d+)\])?$/.exec(opts.issuer)
    if (c.rolled) fail('Individual issuers are not expanded in this rolled export.')
    if (!rows.some(bound)) fail('Issuers unbound.')
    members = c.leaves.map((p,i)=>i).filter(i=>m && Object.hasOwn(c.leaves[i],m[1]) && (m[2]==null || c.leaves[i][m[1]]===+m[2]))
    if (!members.length) fail('Unknown issuer. Try replay list issuers.')
    rows = rows.filter(s=>members.some(i=>inside(s,i)))
    say('Potential before guards · '+opts.issuer,'muted')
  }
  if (opts.space) rows = rows.filter(s=>refs(s,opts.space).length)
  if (action==='viz') {
    if (!rows.length) return say('No matching sites.')
    view(rows,topic || opts.space ? named : [],selected,members)
    say('Timeline · '+rows.length+' sites · '+c.scope)
    if (!opts.space) return
  }
  if (topic==='spaces' || action==='show') {
    for (const space of named) {
      const n = rows.reduce((sum,s)=>sum+refs(s,space.name).length,0)
      const row = say('')
      button(row,space.name,()=>run('replay show '+space.name))
      row.append(' '.repeat(Math.max(1,16-space.name.length))+String(n).padStart(3)+' refs   owner '+space.owner+' · scope '+space.scope)
    }
    if (topic==='spaces') return
  }
  if (topic==='unresolved') rows = rows.filter(s=>s.open.length)
  if (!rows.length) say(topic==='unresolved'?'No reported open hints.':'No matching sites.')
  paged(out,rows,(box,page)=>page.forEach(s=>{
    const row = line(box,'')
    link(row,s.id)
    const text = topic==='unresolved' ? s.open.join(' · ') : locationOf(s)+'  '+s.asm
    row.append('  '+text)
    if (opts.space) for (const a of refs(s,opts.space)) {
      const x = members?.length===1 ? a.leafOffsets?.[members[0]] : null
      line(box,'    '+a.mode+'  '+a.ref+(x==null?'':' · byte +'+x),'muted')
    }
  }))
}
async function run(text) {
  text = luna.clean(text.trim())
  if (!text) return
  pending?.abort()
  history.push(text)
  if (history.length>100) history.shift()
  cursor = history.length
  const log = $('log')
  dismiss()
  if (text==='clear') return log.replaceChildren()
  const out = add(log,'div')
  line(out,text,'prompt')
  if (log.childElementCount>12) log.firstChild.remove()
  const terminal=$('terminal')
  terminal.scrollTop=terminal.scrollHeight
  try { await dispatch(out,text) }
  catch (e) {
    if (e instanceof CommandError && luna.enabled && out.isConnected) await ask(out,'',text,e.message)
    else line(out,e.message,'open')
  }
  if (log.lastChild===out && !out.querySelector('.reply'))
    terminal.scrollTop += out.getBoundingClientRect().top-terminal.getBoundingClientRect().top-10
}

// Validate before replacing the active records. No paths from an export are read.
function prepare(data,local=false) {
  function check(ok) { if (!ok) throw Error('Invalid or oversized Replay export.') }
  const list = (v,n) => Array.isArray(v) && v.length<=n
  const text = v => typeof v==='string' && v.length<=8192
  const int = Number.isSafeInteger
  function fields(o,keys) {
    check(o && typeof o==='object' && !Array.isArray(o))
    check(keys.split(' ').every(k=>o[k]==null || text(o[k]) || int(o[k])))
  }
  check(list(data.cases,256) && data.cases.length)
  for (const [i,c] of data.cases.entries()) {
    check(text(c.id) && c.id.length && list(c.sites,150000) && c.sites.length && list(c.leaves,250000))
    check(list(c.issuers,24) && list(c.spaces,256) && list(c.conflicts,200000))
    c.rolled = !c.leaves.length && int(c.leafCount) && c.leafCount>0
    check(c.raw==null || typeof c.raw==='string')
    check(c.issues==null || list(c.issues,512) && c.issues.every(text))
    fields(c,'format kernel arch scope')
    if (c.check) fields(c.check,'verdict proven coverage')
    for (const r of [...c.issuers,...c.spaces]) { check(text(r.name)); fields(r,'count owner scope') }
    for (const p of c.leaves) check(p && Object.keys(p).length<=24 && Object.values(p).every(int))
    c.index = new Map()
    c.key = local?'local:'+i:c.id
    c.sites.forEach(s=>{
      check(text(s.id) && text(s.asm) && !c.index.has(s.id) && list(s.accesses,128) && list(s.open,256) && s.open.every(text))
      fields(s,'issuer line pc ranges guard bytes path reads operands')
      if (s.targets) check(list(s.targets,256) && s.targets.every(text))
      if (s.members!=null) {
        check(list(s.members,c.leaves.length) && s.members.every(n=>int(n) && n>=0 && n<c.leaves.length))
        s.members = new Set(s.members)
      }
      s.bounds=Object.entries(s.box || {})
      check(s.bounds.length<=24 && s.bounds.every(([,r])=>list(r,2) && r.length===2 && r.every(int)))
      for (const a of s.accesses) {
        check(text(a.space) && text(a.ref) && text(a.mode) && /^([a-z]+|\?)$/i.test(a.mode))
        fields(a,'buffer role')
        if (a.leafOffsets) {
          check(list(a.leafOffsets,c.leaves.length) && a.leafOffsets.every(x=>x==null || int(x)))
          check(int(a.width) && a.width>0 && int(a.start) && int(a.stop))
        }
      }
      c.index.set(s.id,s)
    })
    for (const d of c.conflicts) {
      fields(d,'from to kind space condition status order')
      if (d.query) fields(d.query,'state write read id')
    }
  }
  return data.cases
}

get('./data.json').then(r=>r.json()).then(data=>{
  saved = prepare(data)
  for (const c of saved) add($('cases'),'option','',c.id).value = c.key
  $('cases').onchange = e=>{
    const key=e.target.value
    if (key.startsWith('corpus:')) {
      $('cases').value=current.key
      return run('open '+key.slice(7))
    }
    load([...saved,...local].find(c=>c.key===key))
  }
  $('open').onclick = ()=>$('file').click()
  $('file').onchange = async e=>{
    const [file] = e.target.files
    if (!file) return
    e.target.value=''
    try {
      if (file.size>32*1024*1024) throw Error('Choose a JSON export up to 32 MiB.')
      const records=prepare(JSON.parse(await file.text()),true)
      $('imports')?.remove()
      const group=add($('cases'),'optgroup')
      group.id='imports'
      group.label='Local JSON'
      for (const c of records) add(group,'option','','Local · '+c.id).value=c.key
      local=records
      load(local[0])
    } catch (error) {
      line($('log'),error instanceof SyntaxError?'Invalid JSON.':error.message,'open')
      dismiss()
      $('terminal').scrollTop=$('terminal').scrollHeight
    }
  }
  $('pages').onchange = e=>pick(visible[+e.target.value],null,false)
  $('prev').onclick = ()=>pick(visible[visible.indexOf(selected)-1],leaf)
  $('next').onclick = ()=>pick(visible[visible.indexOf(selected)+1],leaf)
  $('idle').onclick = ()=>{ showIdle=!showIdle; draw() }
  $('reset').onclick = ()=>view(current.sites,current.spaces)
  $('close').onclick = dismiss
  $('site').onclick = ()=>inspect(selected)
  document.querySelectorAll('[data-cmd]').forEach(b=>b.onclick=()=>run(b.dataset.cmd))
  const input = $('input')
  $('terminal').onclick=e=>{
    if (!e.target.closest('a,button,summary') && !getSelection().toString()) {
      dismiss()
      input.focus({preventScroll:true})
    }
  }
  input.form.onsubmit = e=>{ e.preventDefault(); run(input.value); input.value='' }
  input.onkeydown = e=>{
    if (!['ArrowUp','ArrowDown'].includes(e.key)) return
    e.preventDefault()
    if (pending) return
    if (cursor===history.length) draft=input.value
    cursor = Math.min(history.length,Math.max(0,cursor+(e.key==='ArrowUp'?-1:1)))
    input.value = history[cursor] ?? draft
  }
  document.onkeydown = e=>{
    if (pending && (e.key==='Escape' || e.ctrlKey && e.key==='c' && !getSelection().toString())) {
      e.preventDefault()
      return pending.abort()
    }
    if (e.key==='Escape') dismiss()
    if (e.target===input || e.target.tagName==='SELECT' || e.ctrlKey || e.altKey || e.metaKey || $('app').getBoundingClientRect().top>innerHeight) return
    if (e.key==='ArrowLeft') { e.preventDefault(); $('prev').click() }
    if (e.key==='ArrowRight') { e.preventDefault(); $('next').click() }
    if (e.key==='/') { e.preventDefault(); dismiss(); input.focus() }
  }
  const divider=$('divider'), work=$('work')
  function split(y) {
    work.style.setProperty('--split',100*(y-work.getBoundingClientRect().top-6)/work.clientHeight+'%')
  }
  divider.onpointerdown=e=>divider.setPointerCapture(e.pointerId)
  divider.onpointermove=e=>{ if (divider.hasPointerCapture(e.pointerId)) split(e.clientY) }
  divider.ondblclick=()=>work.style.removeProperty('--split')
  divider.onkeydown=e=>{
    if (!['ArrowUp','ArrowDown'].includes(e.key)) return
    e.preventDefault()
    split(divider.getBoundingClientRect().top+6+(e.key==='ArrowUp'?-20:20))
  }
  load(saved[0])
  const discover=()=>{ if (location.hash==='#app' || input===document.activeElement) connect().catch(()=>{}) }
  input.onfocus=discover
  window.addEventListener('hashchange',discover)
  discover()
}).catch(error=>{
  $('rows').textContent = 'Could not display the saved records.'
  console.error(error)
})
