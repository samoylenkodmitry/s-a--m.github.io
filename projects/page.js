import init, * as app from './portfolio.js?v=case'

async function art(name, wasm) {
  const img = new Image()
  img.src = new URL(name + '.webp?v=case', import.meta.url)
  await Promise.all([img.decode(), wasm])
  const surface = document.createElement('canvas')
  surface.width = img.width
  surface.height = img.height
  const ctx = surface.getContext('2d')
  ctx.drawImage(img, 0, 0, img.width, img.height)
  app.texture(name, img.width, img.height, ctx.getImageData(0, 0, img.width, img.height).data)
}

const names = [...document.querySelectorAll('[data-model]')].map((node) => node.dataset.model)
const reduced = matchMedia('(prefers-reduced-motion: reduce)')
let studio
async function mount() {
  const wasm = init({ module_or_path: new URL('portfolio_bg.wasm?v=case', import.meta.url) })
  const models = import('./studio.js?v=case').catch(() => null)
  await Promise.all(['walnut', ...names].map((name) => art(name, wasm)))
  await app.start()
  models.then((module) => {
    studio = module
    studio?.prepare(app)
    document.body.dataset.models = studio ? 'live' : 'static'
  })
  document.body.className = 'ready'
  document.documentElement.classList.remove('loading')
}
try {
  await mount()
} catch (error) {
  document.documentElement.classList.remove('loading')
  document.body.className = ''
  console.error('Cranpose could not start', error)
  throw error
}
// Cranpose can replace the canvas during GPU fallback. Bind the live element.
const canvas = document.querySelector('#cranpose-canvas')
// Mobile keyboards need an editable element. Only Cranpose draws the query.
const input = document.createElement('input')
input.type = 'search'
input.ariaLabel = 'Find a project'
input.autocomplete = 'off'
input.maxLength = 18
input.hidden = true
input.oninput = () => app.search(input.value)
document.body.append(input)
globalThis.deskHost = {
  activate(name, x, y, key) {
    if (!studio) return false
    studio.operate(name, x, y, key)
    return true
  },
  navigate(url) {
    location.assign(url)
  },
  fragment(slug) {
    if (slug) history.pushState(null, '', '#' + slug)
    else history.replaceState(null, '', location.pathname + location.search)
  },
  keyboard(open) {
    input.hidden = !open
    if (open) input.focus({ preventScroll: true })
    else {
      input.value = ''
      canvas.focus({ preventScroll: true })
    }
  },
  steering(value) {
    studio?.setAim(value)
  },
}
let frame, last
function step(now) {
  frame = 0
  if (app.tick((now - last) / 1000, reduced.matches)) frame = requestAnimationFrame(step)
  last = now
}
function animate() {
  if (frame) return
  last = performance.now()
  frame = requestAnimationFrame(step)
}
for (const type of ['pointerdown', 'pointermove', 'pointerup', 'pointercancel']) {
  canvas.addEventListener(type, (e) => {
    if (!e.isPrimary || (type === 'pointerdown' && e.button !== 0)) return
    if (type === 'pointerdown') canvas.setPointerCapture(e.pointerId)
    const { left, top, width } = canvas.getBoundingClientRect()
    canvas.style.cursor = app.pointer(
      type,
      (e.clientX - left) / width,
      (e.clientY - top) / width,
      e.timeStamp,
    )
    if (e.buttons || type !== 'pointermove') animate()
  })
}
canvas.addEventListener(
  'wheel',
  (e) => {
    if (e.ctrlKey) return
    e.preventDefault()
    app.scroll(
      (e.deltaY * (e.deltaMode === 1 ? 18 : e.deltaMode === 2 ? canvas.clientHeight : 1)) /
        canvas.clientWidth,
    )
  },
  { passive: false },
)
window.addEventListener(
  'keydown',
  (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return
    if (e.target === input) {
      if (!['Enter', 'Escape', 'Tab'].includes(e.key)) return
      if (e.key !== 'Escape') canvas.focus({ preventScroll: true })
    }
    if (app.key(e.key, e.shiftKey)) e.preventDefault()
  },
  true,
)
const fromUrl = () => app.open_hash(location.hash.slice(1))
window.addEventListener('hashchange', fromUrl)
requestAnimationFrame(() => requestAnimationFrame(fromUrl))
