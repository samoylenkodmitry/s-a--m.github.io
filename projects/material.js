// One WebGL context follows the object in the visitor's hand. The underlying
// photo stays in the DOM for loading, reduced motion and lost GPU contexts.
const vertex = `#version 300 es
out vec2 uv;
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  uv = vec2(p.x,1.-p.y);
  gl_Position = vec4(p*2.-1.,0.,1.);
}`

const fragment = `#version 300 es
precision highp float;
in vec2 uv;
uniform sampler2D photo;
uniform vec2 angle;
uniform int kind;
uniform float lift;
out vec4 result;

float value(vec3 c) { return dot(c,vec3(.299,.587,.114)); }
float relief(vec2 p) {
  vec4 t = texture(photo,p);
  return (.56+.44*value(t.rgb))*t.a;
}
float panel(vec2 center,vec2 radius) {
  vec2 q = abs(uv-center)-radius+.022;
  return 1.-smoothstep(.019,.024,length(max(q,0.)));
}
float stripe(float x,float width) {
  return 1.-smoothstep(width-.012,width+.012,abs(x));
}
void main() {
  vec4 base = texture(photo,uv);
  if(base.a<.01) { result=vec4(0.); return; }
  vec3 c = base.rgb;
  float y = value(c);
  // Surface finish varies across the same item, e.g. brass against cloth.
  float gloss = .12;
  float metal = 0.;
  float glass = 0.;
  float grain = 1.1;
  vec2 curve = vec2(0.);
  float brass = smoothstep(.07,.26,c.r-c.b)*smoothstep(.36,.7,y);
  if(kind==0) { // gold leaf, cloth
    metal = smoothstep(.23,.53,y)*smoothstep(.0,.2,c.r-c.b);
    gloss=.06+.9*metal; grain=1.9;
  } else if(kind==1) {
    glass=panel(vec2(.414,.295),vec2(.214,.156))*.62;
    curve=(uv-vec2(.414,.295))*1.24*glass;
    gloss=.27;
  } else if(kind==2) {
    float paper=panel(vec2(.506,.419),vec2(.403,.16));
    glass=.82*(1.-paper);
    gloss=.43;
    metal=smoothstep(.67,.96,y)*(1.-paper);
  } else if(kind==3) {
    // The upper fold of the paper catches more light than the envelope.
    curve=vec2(.04,.08)*smoothstep(.21,.24,uv.y+.98*uv.x-.54);
    grain=1.7; gloss=.075;
  } else if(kind==4) {
    gloss=.22; grain=1.6;
    curve=vec2(.16)*sin(24.*(uv.x+uv.y));
  } else if(kind==5) {
    glass=panel(vec2(.493,.29),vec2(.38,.224));
    metal=(1.-glass)*smoothstep(.41,.7,y); gloss=.42;
  } else if(kind==6) {
    gloss=.35; curve=(uv-vec2(.5,.65))*.57;
    glass=panel(vec2(.5,.81),vec2(.26,.084))*(1.-smoothstep(.04,.18,y));
  } else if(kind==7) {
    metal=brass; gloss=.29;
  } else if(kind==8) {
    glass=panel(vec2(.49,.299),vec2(.198,.193)); gloss=.22;
  } else if(kind==9) {
    metal=brass*panel(vec2(.71,.583),vec2(.137,.1));
    gloss=.13+.35*(1.-y); grain=1.8;
  } else if(kind==10) {
    vec2 d=uv-vec2(.479,.504);
    glass=1.-smoothstep(.236,.25,length(d));
    metal=(1.-smoothstep(.27,.289,length(d)))*(1.-glass);
    curve=d*.95*glass;
  } else {
    metal=panel(vec2(.5,.51),vec2(.344,.094))+brass;
    metal=clamp(metal,0.,1.); gloss=.26; grain=1.65;
  }
  // Central differences recover fine surface relief from the photographed grain.
  vec2 dx=vec2(1.25/float(textureSize(photo,0).x),0.);
  vec2 slope=vec2(relief(uv-dx)-relief(uv+dx),relief(uv-dx.yx)-relief(uv+dx.yx));
  vec3 n=normalize(vec3(curve+slope*grain*(1.-glass*.93)+angle*.32,1.));
  vec3 light=normalize(vec3(-.52,-.65,1.05));
  float diffuse=clamp(dot(n,light)-light.z,-.36,.27);
  vec3 eye=normalize(vec3((.5-uv)*.33,1.));
  vec3 r=reflect(-eye,n);
  float fresnel=pow(1.-max(dot(eye,n),0.),5.);
  float rough=mix(.66,.17,max(glass,metal*.91));
  float h=max(.0,dot(normalize(light+eye),n));
  float a2=rough*rough;
  float ggx=a2/pow(h*h*(a2-1.)+1.,2.);
  // A moving reflection of a mullioned window on glass, enamel and foil.
  vec2 w=vec2(.84*r.x-.24*r.y,.24*r.x+.84*r.y)+vec2(.18,.16);
  float panes=stripe(w.x,.295)*stripe(w.y,.34);
  panes*=(1.-stripe(w.x,.017))*(1.-stripe(w.y,.012));
  float band=exp(-14.*abs(w.x+.3*w.y-.24));
  vec3 tint=mix(vec3(1.,.962,.87),vec3(1.,.69,.31),brass);
  vec3 spec=tint*min(ggx*.055,.95)*(.6*gloss+.96*metal+.37*glass);
  spec+=vec3(.73,.87,1.)*(panes*.117+band*.17+fresnel*.25)*glass;
  spec+=tint*band*(gloss*.057+metal*.43);
  vec3 lit=c*(1.+diffuse*.49+.024)+spec*(1.-c*.47);
  result=vec4(mix(c,lit,lift),base.a);
}`

const kinds = ['book','computer','cassette','letter','brush','laptop',
  'headset','keyboard','translator','wallet','watch','chest']

function createRenderer(canvas) {
  const gl = canvas.getContext('webgl2',{alpha:true,premultipliedAlpha:false,
    antialias:false,depth:false,powerPreference:'low-power'})
  if (!gl) return null
  const program = gl.createProgram()
  for (const [type,source] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]]) {
    const shader = gl.createShader(type)
    gl.shaderSource(shader,source)
    gl.compileShader(shader)
    gl.attachShader(program,shader)
    gl.deleteShader(shader)
  }
  gl.linkProgram(program)
  if (!gl.getProgramParameter(program,gl.LINK_STATUS)) {
    console.warn('Material shader',gl.getProgramInfoLog(program))
    return null
  }
  gl.useProgram(program)
  const uniform = name => gl.getUniformLocation(program,name)
  const angle = uniform('angle'), lift = uniform('lift'), kind = uniform('kind')
  gl.bindTexture(gl.TEXTURE_2D,gl.createTexture())
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE)
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE)
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR)
  return {
    upload(object,image) {
      canvas.width = canvas.height = Math.min(image.naturalWidth,Math.ceil(object.clientWidth*devicePixelRatio*1.15))
      gl.viewport(0,0,canvas.width,canvas.height)
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,image)
      gl.generateMipmap(gl.TEXTURE_2D)
      gl.uniform1i(kind,kinds.findIndex(k=>object.classList.contains(k)))
    },
    draw(x,y,z) {
      gl.uniform2f(angle,x,y)
      gl.uniform1f(lift,z)
      gl.drawArrays(gl.TRIANGLES,0,3)
    }
  }
}

const surface = document.createElement('canvas')
surface.className = 'material'
let gpu
export function release() {
  surface.parentElement?.classList.remove('lit')
  surface.remove()
}
surface.addEventListener('webglcontextlost', event => {
  event.preventDefault()
  release()
  gpu = null
})
surface.addEventListener('webglcontextrestored', () => { gpu=undefined })

export function illuminate(object,x,y,lift) {
  const image = object.querySelector('img')
  if (!image.complete || !image.naturalWidth) return
  if (gpu === undefined) gpu = createRenderer(surface)
  if (!gpu) return
  if (surface.parentElement !== object) {
    release()
    object.insertBefore(surface,image.nextSibling)
    gpu.upload(object,image)
    object.classList.add('lit')
  }
  gpu.draw(x,y,Math.min(1,lift))
}
