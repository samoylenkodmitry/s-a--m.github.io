import { watch } from './watch.js'
const reduced = matchMedia('(prefers-reduced-motion: reduce)')
const detail = document.querySelector('#detail')
document.querySelectorAll('.arcade').forEach(watch)
const seal = document.querySelector('#seal')
seal.hidden = false
seal.onclick = () => {
  const on = document.body.classList.toggle('lamplit')
  seal.setAttribute('aria-pressed', String(on))
}
let lightFrame
document.addEventListener(
  'pointermove',
  (e) => {
    if (reduced.matches || detail.open || lightFrame || !document.body.classList.contains('lamplit'))
      return
    lightFrame = requestAnimationFrame(() => {
      lightFrame = null
      document.body.style.setProperty('--lamp-x', 26 + (48 * e.clientX) / innerWidth + '%')
      document.body.style.setProperty('--lamp-y', 18 + (64 * e.clientY) / innerHeight + '%')
    })
  },
  { passive: true },
)
import('./studio.js').catch((error) => console.warn('Using project photographs', error))
