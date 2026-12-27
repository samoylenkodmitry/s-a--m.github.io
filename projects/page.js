// The print has three nested frames per revolution. Travelling a full step
// lands exactly on the next copy, so the browser only needs one texture.
const image = document.querySelector('.spiral')
const tile = document.querySelector('.tile')
const motion = matchMedia('(prefers-reduced-motion: reduce)')
const step = Math.log(1 / .52)
const slope = 3 * step / (2 * Math.PI)
const distance = step / (1 + slope ** 2)
let offset = 0, start = null, frame = 0
function paint(value) {
  offset = value
  const travel = (value - Math.floor(value)) * distance
  image.style.transform = 'rotate(' + travel * slope + 'rad) scale(' + Math.exp(travel) + ')'
}
function turn(duration = 1250) {
  cancelAnimationFrame(frame)
  if (motion.matches) return paint(offset + .25)
  const origin = offset, now = performance.now()
  function tick(time) {
    const t = Math.min(1, Math.max(0, (time - now) / duration))
    paint(origin + (1 - Math.cos(Math.PI * t)) / 2)
    if (t < 1) frame = requestAnimationFrame(tick)
  }
  frame = requestAnimationFrame(tick)
}
document.querySelector('figcaption').hidden = false
document.querySelector('#turn').onclick = () => turn()
tile.classList.add('active')
tile.onpointerdown = event => {
  if (!event.isPrimary || event.button !== 0) return
  cancelAnimationFrame(frame)
  start = {x: event.clientX, offset, moved:false}
  tile.setPointerCapture(event.pointerId)
}
tile.onpointermove = event => {
  if (event.pointerType === 'mouse' && !motion.matches) {
    const box = tile.getBoundingClientRect()
    tile.style.setProperty('--x', ((event.clientX - box.left) / box.width * 100) + '%')
    tile.style.setProperty('--y', ((event.clientY - box.top) / box.height * 100) + '%')
  }
  if (!start || !tile.hasPointerCapture(event.pointerId)) return
  const dx = event.clientX - start.x
  if (Math.abs(dx) > 3) start.moved = true
  if (start.moved) paint(start.offset + dx / tile.clientWidth * 1.75)
}
tile.onpointerup = event => {
  if (start && !start.moved && tile.hasPointerCapture(event.pointerId)) turn()
  start = null
}
tile.onlostpointercapture = () => { start = null }
// Give a single slow turn after the print first comes into view.
if (!motion.matches && 'IntersectionObserver' in window) {
  const entrance = new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting || !image.naturalWidth) return
    entrance.disconnect()
    if (!start && !offset && !motion.matches) turn(3200)
  }, {threshold: .65})
  image.decode().then(() => entrance.observe(tile)).catch(() => {})
}

// Keep all links usable during load and on browsers without WebAssembly.
async function mount() {
  const {default:init, Catalogue} = await import('./portfolio.js')
  await init()
  const model = new Catalogue()
  const field = document.querySelector('input')
  const filters = document.querySelector('.filters')
  let category = 'All'
  function apply() {
    model.select(category, field.value)
  }
  field.oninput = apply
  filters.onclick = event => {
    if (event.target.tagName !== 'BUTTON') return
    category = event.target.id
    apply()
  }
  document.querySelector('#empty button').onclick = () => {
    category = 'All'
    field.value = ''
    apply()
    field.focus()
  }
  document.addEventListener('keydown', event => {
    if (event.key === '/' && event.target !== field && !event.metaKey && !event.ctrlKey && !event.altKey) {
      event.preventDefault()
      field.focus()
    }
  })
  apply()
  filters.hidden = field.parentElement.hidden = false
}
mount().catch(error => console.warn('Using the static catalogue', error))
