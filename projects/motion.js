import {illuminate,release} from './material.js'
import {watch} from './watch.js'

const clamp = (v,min=-1,max=1) => Math.min(max,Math.max(min,v))
const reduced = matchMedia('(prefers-reduced-motion: reduce)')
const objects = [...document.querySelectorAll('.object')]
const games = new Map(objects.filter(o=>o.classList.contains('watch'))
  .map(o=>[o,watch(o.querySelector('.arcade'))]))
const detail = document.querySelector('#detail')
let active, grab, ignoredClick, frame, last

// Use a damped spring for both the grip offset and the release. A bounded
// integration step keeps an interrupted drag stable after a slow frame.
function spring(value=0) {
  return { value, speed:0, target:value, step(dt) {
    const n = Math.ceil(dt*150) || 1
    for (let i=0;i<n;i++) {
      this.speed+=((this.target-this.value)*292-this.speed*23)*dt/n
      this.value+=this.speed*dt/n
    }
    return Math.abs(this.speed)>.008 || Math.abs(this.target-this.value)>.001
  }}
}

function stop() {
  cancelAnimationFrame(frame)
  last=frame=grab=null
  if (!active) return
  release()
  const o=active.object
  o.classList.remove('playing','handled')
  o.style.removeProperty('filter')
  o.style.removeProperty('transform')
  active=null
}
function wake() {
  if (!frame && active) frame=requestAnimationFrame(paint)
}
function start(object) {
  if (reduced.matches || document.hidden) return
  if (active?.object!==object) {
    stop()
    const tx=spring(), ty=spring(), x=spring(.32), y=spring(.21), height=spring()
    active={object,tx,ty,x,y,height,springs:[tx,ty,x,y,height],
      tilt:parseFloat(getComputedStyle(object).getPropertyValue('--tilt')),
      game:games.get(object),inside:!!object.closest('dialog'),aim:null}
  }
  object.classList.add('handled','playing')
  active.height.target=1
  wake()
}
function settle(object) {
  if (active?.object!==object || grab) return
  const a=active
  a.x.target=a.y.target=a.tx.target=a.ty.target=0
  a.aim=null
  if (!a.inside) {
    a.height.target=0
    object.classList.remove('playing')
  }
  wake()
}
function paint(now) {
  frame=null
  const dt=last ? Math.min((now-last)/1000,.04) : .016
  last=now
  const a=active, o=a.object
  let moving=false
  for (const s of a.springs) moving=s.step(dt)||moving
  const h=a.height.value
  if (!moving && !a.height.target) { stop(); return }
  const x=a.x.value*h, y=a.y.value*h
  const size=o.offsetWidth
  const dx=a.tx.value,dy=a.ty.value-h*size*.023
  const tilt=a.tilt*(1-.45*h)+a.tx.value/size*14+x*1.5
  const scale=1+h*(a.inside ? .037 : .058)
  o.style.transform='translate3d('+dx+'px,'+dy+'px,0) perspective('+size*3.6+'px) rotate('+tilt+'deg) rotateX('+(-y*11)+'deg) rotateY('+x*11+'deg) scale('+scale+')'
  const depth=(a.inside?1.3:0)+h
  const sx=(.014+depth*.022-x*.018)*size
  const sy=(.021+depth*.044-y*.02)*size
  const blur=size*(.015+depth*.028)
  o.style.filter='drop-shadow(0 '+size*.007+'px '+size*(.004+h*.012)+'px #17080065) drop-shadow('+sx+'px '+sy+'px '+blur+'px #190900ba)'
  illuminate(o,x,y,h)
  if (a.game) a.game(dt,a.aim)
  if (moving || a.game) wake()
  else last=null
}

function point(event) {
  if (!active) return
  const a=active,o=a.object
  const bounds=o.parentElement.getBoundingClientRect()
  const u=(event.clientX-bounds.left-bounds.width/2)/o.offsetWidth
  const v=(event.clientY-bounds.top-bounds.height/2)/o.offsetHeight
  a.x.target=clamp(2*u)
  a.y.target=clamp(2*v)
  if (a.game) a.aim=clamp(5*u)
  if (o.classList.contains('keyboard')) {
    const row=clamp(Math.floor((v+.209)*13.5),0,4)
    const col=clamp(Math.floor((u+.455)*14.45),0,row===0?11:12)
    const space=row===4 && col>=3 && col<8
    o.style.setProperty('--kx',(4.6+(space?3:col)*6.93)+'%')
    o.style.setProperty('--kw',space?'34%':'6.5%')
    o.style.setProperty('--ky',(29.35+row*7.36)+'%')
  }
  if (o.classList.contains('laptop')) {
    o.style.setProperty('--cx',(48+a.x.target*34)+'%')
    o.style.setProperty('--cy',(27+a.y.target*17)+'%')
  }
  if (grab && event.pointerId===grab.id) {
    const dx=event.clientX-grab.x,dy=event.clientY-grab.y
    if (Math.hypot(dx,dy)>7) grab.moved=true
    if (grab.moved) {
      const range=o.offsetWidth*(a.inside ? .17 : .43)
      a.tx.target=range*Math.tanh(dx/range)
      a.ty.target=range*Math.tanh(dy/range)
      a.height.target=1.23
    }
  }
  wake()
}

for (const o of objects) {
  const region=o.closest('[data-index]') || o
  // Native URL dragging otherwise cancels pointer capture partway through a lift.
  if (region !== o) region.draggable=false
  region.addEventListener('pointerenter',e=>{
    if (e.pointerType==='touch' || grab) return
    start(o)
    point(e)
  })
  region.addEventListener('pointermove',e=>{
    if (!grab && !active?.height.target && e.pointerType==='mouse') start(o)
    if (active?.object===o && (!grab || grab.id===e.pointerId)) point(e)
  })
  region.addEventListener('pointerleave',()=>settle(o))
  region.addEventListener('focus',()=>{ if (region.matches(':focus-visible')) start(o) })
  region.addEventListener('blur',()=>settle(o))
  o.addEventListener('pointerdown',e=>{
    if (!e.isPrimary || e.button!==0 || reduced.matches) return
    start(o)
    o.setPointerCapture(e.pointerId)
    grab={x:e.clientX,y:e.clientY,id:e.pointerId,moved:false}
    point(e)
  })
  function drop(e) {
    if (e.pointerId!==grab?.id || !active) return
    if (grab.moved) ignoredClick=region
    grab=null
    if (active.inside) active.height.target=1
    settle(o)
  }
  o.addEventListener('pointerup',drop)
  o.addEventListener('lostpointercapture',drop)
}
document.addEventListener('pointerdown',()=>{ignoredClick=null},true)
document.addEventListener('click',e=>{
  if (e.detail && ignoredClick?.contains(e.target)) {
    e.preventDefault()
    e.stopImmediatePropagation()
  }
  ignoredClick=null
},true)
document.querySelector('header').addEventListener('pointermove',e=>{
  if (!reduced.matches) e.currentTarget.style.setProperty('--sun',100*e.clientX/innerWidth+'%')
})

// Cranpose changes the visible article. Follow it for keyboard navigation,
// swipes and history changes without maintaining another project index.
function sync() {
  document.body.classList.toggle('interactive',!reduced.matches)
  const picked=detail.querySelector('article:not([hidden]) .object')
  if (reduced.matches || document.hidden) stop()
  else if (detail.open && picked) start(picked)
  else if (active?.inside || active?.object.closest('[hidden]')) stop()
}
new MutationObserver(sync).observe(document.body,{subtree:true,attributes:true,attributeFilter:['hidden','open']})
reduced.addEventListener('change',sync)
document.addEventListener('visibilitychange',sync)
window.addEventListener('blur',()=>{ if(!detail.open) stop() })
const visible=new IntersectionObserver(entries=>{
  if (entries.some(e=>!e.isIntersecting && e.target===active?.object && !active.inside)) stop()
})
for(const object of objects) visible.observe(object)
sync()

const seal=document.querySelector('#seal')
seal.hidden=false
seal.onclick=()=>{
  const on=document.body.classList.toggle('lamplit')
  seal.setAttribute('aria-pressed',String(on))
}
let lightFrame
document.addEventListener('pointermove',e=>{
  if (reduced.matches || detail.open || lightFrame || !document.body.classList.contains('lamplit')) return
  lightFrame=requestAnimationFrame(()=>{
    lightFrame=null
    document.body.style.setProperty('--lamp-x',(26+48*e.clientX/innerWidth)+'%')
    document.body.style.setProperty('--lamp-y',(18+64*e.clientY/innerHeight)+'%')
  })
},{passive:true})
