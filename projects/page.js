// All twelve fallback links point straight to a project. Add the desk
// interaction only after the Cranpose composition has started.
async function mount() {
  const { default: init, Portfolio } = await import('./portfolio.js?v=desk')
  await init({ module_or_path: new URL('./portfolio_bg.wasm?v=desk', import.meta.url) })
  const desk = new Portfolio()
  const detail = document.querySelector('#detail')
  const cards = [...document.querySelectorAll('[data-index]')]
  const find = document.querySelector('#find')
  const search = document.querySelector('#search')
  const field = search.querySelector('input')
  const nav = document.querySelector('nav')
  let active
  function show(index) {
    const origin =
      index !== undefined && !detail.open && history.state?.desk
        ? cards[index].querySelector('.object').getBoundingClientRect()
        : null
    active = index
    desk.update(field.value, active)
    if (index === undefined) {
      detail.close()
    } else {
      if (!detail.open) detail.showModal()
      detail.scrollTop = 0
      if (origin && !matchMedia('(prefers-reduced-motion: reduce)').matches) {
        const portrait = detail.querySelector('article:not([hidden]) .portrait')
        const target = portrait.getBoundingClientRect()
        const x = origin.x + origin.width / 2 - target.x - target.width / 2
        const y = origin.y + origin.height / 2 - target.y - target.height / 2
        const scale = origin.width / target.width
        portrait.animate(
          [
            { transform: 'translate(' + x + 'px,' + y + 'px) scale(' + scale + ')' },
            { transform: 'none' },
          ],
          { duration: 420, easing: 'cubic-bezier(.19,.75,.28,1)' },
        )
      }
    }
  }
  function fromURL() {
    const index = cards.findIndex((card) => '#' + card.dataset.slug === location.hash)
    show(index < 0 ? undefined : index)
  }
  function change(index, push = false) {
    const fragment = index === undefined ? '' : '#' + cards[index].dataset.slug
    history[push ? 'pushState' : 'replaceState'](
      push ? { desk: true } : history.state,
      '',
      location.pathname + location.search + fragment,
    )
    show(index)
  }
  function dismiss() {
    if (history.state?.desk) history.back()
    else change(undefined)
  }
  function move(direction) {
    change((active + direction + cards.length) % cards.length)
  }
  for (const card of cards) {
    card.setAttribute('aria-haspopup', 'dialog')
    card.onclick = (event) => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
      event.preventDefault()
      change(Number(card.dataset.index), true)
    }
  }
  addEventListener('popstate', fromURL)
  addEventListener('hashchange', fromURL)
  detail.querySelector('.close').onclick = dismiss
  detail.onclick = (event) => {
    if (!event.target.closest('.sheet,.bench,.pager,button')) dismiss()
  }
  let touch
  detail.addEventListener(
    'touchstart',
    (event) => {
      touch =
        event.touches.length === 1 && !event.target.closest('.interactive .bench')
          ? event.touches[0]
          : undefined
    },
    { passive: true },
  )
  detail.addEventListener(
    'touchend',
    (event) => {
      if (!touch || !getSelection().isCollapsed) return
      const dx = event.changedTouches[0].clientX - touch.clientX
      const dy = event.changedTouches[0].clientY - touch.clientY
      if (Math.abs(dx) > Math.max(64, Math.abs(dy) * 2)) move(dx < 0 ? 1 : -1)
      touch = undefined
    },
    { passive: true },
  )
  detail.oncancel = (event) => {
    event.preventDefault()
    dismiss()
  }
  document.querySelector('#prev').onclick = () => move(-1)
  document.querySelector('#next').onclick = () => move(1)
  function toggleSearch(open) {
    search.hidden = !open
    nav.hidden = open
    if (open) {
      field.focus()
    } else {
      field.value = ''
      desk.update('')
      find.focus()
    }
  }
  find.hidden = false
  find.onclick = () => toggleSearch(true)
  field.oninput = () => desk.update(field.value)
  document.querySelector('#reset').onclick = document.querySelector('#empty button').onclick = () =>
    toggleSearch(false)
  document.addEventListener('keydown', (event) => {
    if (event.metaKey || event.ctrlKey || event.altKey) return
    if (detail.open) {
      if (event.key === 'ArrowRight') move(1)
      if (event.key === 'ArrowLeft') move(-1)
    } else if (event.key === '/' && event.target !== field) {
      event.preventDefault()
      toggleSearch(true)
    } else if (event.key === 'Escape' && !search.hidden) {
      event.preventDefault()
      toggleSearch(false)
    } else if (event.key === 'Enter' && event.target === field) {
      event.preventDefault()
      cards.find((card) => !card.parentElement.hidden)?.click()
    }
  })
  fromURL()
}
mount().catch((error) => console.warn('Using direct project links', error))
import('./motion.js?v=solid').catch((error) => console.warn('Desk effects unavailable', error))
