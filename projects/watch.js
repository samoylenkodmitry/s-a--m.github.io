// A small live preview on the round display. Coordinates are watch pixels.
const colors = ['#ff5845','#ff9429','#ffd73c','#6aff47','#13cbff']
function bricks() {
  return colors.flatMap((color,row) => Array.from({length:row===0?5:7},(_,col)=>({
    x: col*36 + (row===0?71:35), y:66+row*21, color
  })))
}

export function watch(canvas) {
  const g = canvas.getContext('2d')
  let blocks=bricks(), paddle=160, x=167, y=210, vx=85, vy=-147
  function draw() {
    g.clearRect(0,0,320,320)
    g.font='bold 27px system-ui'
    g.fillStyle='#ebf3ff'
    g.textAlign='center'
    g.fillText(new Date().toTimeString().slice(0,5),160,48)
    g.shadowBlur=8
    for (const b of blocks) {
      g.fillStyle=g.shadowColor=b.color
      g.fillRect(b.x,b.y,32,16)
      g.fillStyle='#ffffff58'
      g.fillRect(b.x,b.y,32,3)
    }
    g.shadowBlur=13
    g.fillStyle=g.shadowColor='#ff912a'
    g.beginPath()
    g.roundRect(paddle-40,258,80,12,6)
    g.fill()
    g.shadowColor=g.fillStyle='#f5ffff'
    g.beginPath()
    g.arc(x,y,7,0,Math.PI*2)
    g.fill()
    g.shadowBlur=0
  }
  draw()
  return (dt,aim) => {
    paddle+=((aim===null?Math.min(232,Math.max(88,x)):160+aim*72)-paddle)*Math.min(1,dt*18)
    x+=vx*dt
    y+=vy*dt
    if ((x-160)**2+(y-160)**2>146**2) {
      const a=Math.atan2(y-160,x-160)
      const nx=Math.cos(a),ny=Math.sin(a)
      const out=vx*nx+vy*ny
      if (out>0) { vx-=2*nx*out; vy-=2*ny*out }
    }
    if (y>=251 && y<266 && vy>0 && Math.abs(x-paddle)<46) {
      vx=(x-paddle)*3
      vy=-Math.sqrt(170**2-vx**2)
      y=251
    }
    const i=blocks.findIndex(b => x>b.x-6 && x<b.x+38 && y>b.y-6 && y<b.y+22)
    if (i>=0) {
      const b=blocks.splice(i,1)[0]
      if (x<b.x || x>b.x+32) vx=-vx
      else vy=-vy
    }
    if (!blocks.length || y>290) {
      x=160; y=210; vx=85; vy=-147
      if (!blocks.length) blocks=bricks()
    }
    draw()
  }
}
