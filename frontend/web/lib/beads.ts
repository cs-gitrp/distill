/**
 * Two creatures made of beads, drawn with one WebGL call each. One bead is one million parameters of the real model, so
 * the big one and the small one are always at true scale to each other. No library: the shaders are short.
 */

export type Rgb = [number, number, number];
export const rgb = (hex: string): Rgb => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255) as Rgb;

const BEAD_V = `
attribute vec4 a;            // direction on the ball (xyz), a random number
uniform vec2 uView; uniform float uDpr;
uniform vec3 uPos;           // middle of the body in px from the top left, and its radius
uniform vec3 uTurn;          // yaw, pitch, roll
uniform vec3 uShape;         // squash, lean, breath
uniform float uBead, uGrow, uTime;
uniform vec4 uPoke[4];       // x, y in px, age in s, strength
uniform vec3 uMouse;         // x, y, how near
uniform vec4 uCast, uRod;    // shadows that fall on it: of the other one (middle, half width, half height), of the bar (left, right, y, half height)
varying vec3 vN; varying float vR, vLift, vDark;
mat3 rot(vec3 t){ float a=cos(t.x),b=sin(t.x),c=cos(t.y),d=sin(t.y),e=cos(t.z),f=sin(t.z);
  return mat3(e,f,0.,-f,e,0.,0.,0.,1.)*mat3(1.,0.,0.,0.,c,d,0.,-d,c)*mat3(a,0.,-b,0.,1.,0.,b,0.,a); }
void main(){
  vec3 d = rot(uTurn)*a.xyz;
  float up = -d.y;                                   // 1 at the top of the head
  float wide = 1.0 + 0.20*smoothstep(.55,-.9,up) - 0.05*smoothstep(.2,1.,up);   // it sits heavily
  vec3 p = d * vec3(wide, 1., wide);
  p.y *= 1. - uShape.x; p.xz *= 1. + uShape.x*.55;
  p.x += uShape.y * (up+1.) * .5;
  float r = uPos.z;
  float wob = sin(uTime*1.3 + d.x*3. + d.y*2.)*.006 + uShape.z*.012*(1.+up);
  float lift = 0.;
  vec2 at = uPos.xy + p.xy*r;
  for(int i=0;i<4;i++){ float D=distance(at,uPoke[i].xy), t=uPoke[i].z, front=t*900.;
    lift += uPoke[i].w * exp(-pow((D-front)/70.,2.)) * exp(-t*1.7) * smoothstep(-.1,.3,d.z);
    lift -= uPoke[i].w * .9 * exp(-D*D/9000.) * exp(-t*5.) ; }
  float m = exp(-pow(distance(at,uMouse.xy)/90.,2.))*uMouse.z*smoothstep(0.,.4,d.z);
  p += d*(wob + (lift*26. + m*16.)/r);
  // before it has gathered, every bead is somewhere below the screen
  float g = clamp(uGrow*1.8 - a.w*.5 - (1.-up)*.15, 0., 1.); g = 1.-pow(1.-g,3.);
  vec2 px = uPos.xy + p.xy*r;
  px += vec2((a.w-.5)*uView.x*1.2 + d.x*200., uView.y*(.7+a.w*.8))*(1.-g);
  vN = d; vR = a.w; vLift = clamp(lift + m*.8,-1.,1.5);
  // a bead lies in a shadow or it doesn't: the edge of a shadow is made of beads, too
  vDark = max(step(length((px-uCast.xy)/uCast.zw), 1.), step(uRod.x,px.x)*step(px.x,uRod.y)*step(abs(px.y-uRod.z),uRod.w)) * g;
  float size = uBead * (1. + .30*max(0.,lift) + m*.35) * (.93+.14*a.w);
  gl_Position = vec4(px/uView*vec2(2.,-2.)+vec2(-1.,1.), -p.z*.4, 1.);
  if(d.z < -.25) gl_Position = vec4(2.,2.,2.,1.);
  gl_PointSize = size*uDpr;
}`;
const BEAD_F = `
precision mediump float;
varying vec3 vN; varying float vR, vLift, vDark;
uniform vec3 uDeep, uMid, uLit, uPop, uGlow; uniform vec2 uBeside; uniform float uLearnt;
void main(){
  vec2 q = gl_PointCoord*2.-1.; float rr = dot(q,q); if(rr>1.) discard;
  vec3 n = vec3(q, sqrt(1.-rr));
  vec3 L = normalize(vec3(-.45,-.75,.55));
  float body = dot(normalize(vN),L)*.5+.5;
  float own = dot(n,L)*.5+.5;
  float v = body*.72 + own*.42 - .12 + (vR-.5)*.10;
  vec3 c = mix(uDeep, uMid, smoothstep(.15,.62,v)); c = mix(c, uLit, smoothstep(.62,1.02,v));
  // a bead that has not learnt the job yet has no colour: a pearl. Pure white is only where the light falls
  vec3 blank = mix(vec3(.29,.27,.50), vec3(.71,.68,.86), smoothstep(.08,.52,v)); blank = mix(blank, vec3(.93,.92,.98), smoothstep(.50,.86,v)); blank = mix(blank, vec3(1.), smoothstep(.90,1.06,v));
  c = mix(blank, c, step(vR, uLearnt));
  c = mix(c, c*vec3(.42,.42,.62), vDark*.85);
  c += uGlow * pow(max(0., dot(vN.xy, uBeside)), 2.) * (1.-body) * .9;     // the colour of the other one, on the side that faces it
  c = mix(c, uPop, clamp(vLift,0.,1.)*.85);
  c += pow(max(0.,dot(n,normalize(L+vec3(0.,0.,1.)))),28.)*.38*body;
  gl_FragColor = vec4(c,1.);
}`;
const EYE_V = `
attribute vec2 q; uniform vec2 uView; uniform vec3 uEye; varying vec2 v;
void main(){ v=q; vec2 px=uEye.xy+q*uEye.z*1.04; gl_Position=vec4(px/uView*vec2(2.,-2.)+vec2(-1.,1.),0.,1.); }`;
const EYE_F = `
precision mediump float; varying vec2 v; uniform vec2 uLook; uniform vec3 uLid, uLidCol, uLidLit, uRim; uniform float uPx, uPupil;
void main(){
  vec2 q=v*1.04; float r=length(q); float aa=uPx; float A=1.-smoothstep(1.-aa,1.+aa,r); if(A<=0.) discard;
  float sh = q.y*.5+.5; vec3 c = mix(vec3(.84,.86,.97),vec3(1.), smoothstep(1.,.35,sh+.25*(1.-q.x)-.2));
  vec2 p = q-uLook*.44; float pr=length(p*(1.+.18*length(uLook)));
  c = mix(vec3(.03,.03,.09), c, smoothstep(uPupil-aa,uPupil+aa,pr));
  c = mix(vec3(1.), c, smoothstep(.13-aa,.13+aa,length(p-vec2(-.17,-.20))));
  c = mix(vec3(.85), c, smoothstep(.055-aa,.055+aa,length(p-vec2(.17,.16))));
  float top = -1.06+uLid.x*2.12 + q.x*uLid.y - (1.-q.x*q.x)*.16*(1.-uLid.x*2.);   // the upper lid, its tilt
  float bot = 1.06-uLid.z*2.12 + (1.-q.x*q.x)*-.22*uLid.z*2.;
  float lid = max(smoothstep(top+aa,top-aa,q.y), smoothstep(bot-aa,bot+aa,q.y));
  vec3 lc = mix(uLidLit,uLidCol,smoothstep(-1.,.35,q.y+q.x*.35));
  float edge = 1.-smoothstep(0.,.10,q.y-top); c *= 1.-.25*edge*(1.-lid);
  c = mix(c,lc,lid);
  c = mix(c, uRim, smoothstep(.90-aa,.90+aa,r));                                     // the socket: a white eye on a white body
  gl_FragColor=vec4(c*A,A);
}`;

const SHADE_V = `
attribute vec2 q; uniform vec2 uView; uniform vec4 uAt; varying vec2 v;
void main(){ v=q*1.02; vec2 px=uAt.xy+v*uAt.zw; gl_Position=vec4(px/uView*vec2(2.,-2.)+vec2(-1.,1.),0.,1.); }`;
const SHADE_F = `
precision mediump float; varying vec2 v; uniform vec4 uCol; uniform float uPx;
void main(){ float A=(1.-smoothstep(1.-uPx,1.+uPx,length(v)))*uCol.a; gl_FragColor=vec4(uCol.rgb*A,A); }`;

const FLAT_V = `
attribute vec2 q; uniform vec2 uView; uniform vec4 uAt; varying vec2 v;
void main(){ v=q*.5+.5; vec2 px=uAt.xy+v*uAt.zw; gl_Position=vec4(px/uView*vec2(2.,-2.)+vec2(-1.,1.),0.,1.); }`;
const FLAT_F = `precision mediump float; varying vec2 v; uniform sampler2D uPic; void main(){ gl_FragColor=texture2D(uPic,v); }`;

/** The tones of a bead without colour: in the shade, in the light. */
const PEARL: Record<1 | 2, Rgb> = { 1: [0.78, 0.76, 0.9], 2: [0.93, 0.92, 0.98] };
const mix = (a: Rgb, b: Rgb, t: number): Rgb => a.map((v, i) => v + (b[i]! - v) * t) as Rgb;
const step = (from: number, to: number, v: number) => {
  const t = Math.min(1, Math.max(0, (v - from) / (to - from)));
  return t * t * (3 - 2 * t);
};
/** Half the width of a body as a share of its radius, at a height from -1 (its foot) to 1 (the top of its head). The
 *  same shape as in the shader above. */
export const girth = (up: number) => Math.sqrt(Math.max(0, 1 - up * up)) * (1 + 0.2 * step(0.55, -0.9, up) - 0.05 * step(0.2, 1, up));

export class Creature {
  x = 0;
  y = 0;
  r = 0;
  yaw = 0;
  pitch = 0;
  roll = 0;
  /** Turns the face: below zero to the left, above to the right. */
  turn = 0;
  squash = 0;
  lean = 0;
  breath = 0;
  /** 0: its beads are scattered below the screen. 1: gathered. */
  grow = 1;
  eyes = 1;
  gaze: [number, number] = [0, 0];
  /** 0 is wide open, 1 is shut. */
  lid = 0;
  /** Below zero looks cross, above zero looks worried. */
  tilt = 0;
  cheek = 0;
  /** How many of its beads have learnt the job, 0 to 1. */
  learnt = 1;
  /** Where its shadow lies on the ground: the foot, and how high it is above it. Without one it doesn't touch the ground. */
  foot: { x: number; y: number; high: number } | null = null;
  readonly pokes = new Float32Array([0, 0, 99, 0, 0, 0, 99, 0, 0, 0, 99, 0, 0, 0, 99, 0]);
  private next = 0;

  constructor(
    readonly beads: number,
    readonly colors: Rgb[],
    public face: { size: number; gap: number; up: number },
    readonly pupil = 0.5,
  ) {}

  /** A push at a point of the screen: a dent, and a wave of lifted beads running away from it. */
  poke(x: number, y: number, strength = 1) {
    this.pokes.set([x, y, 0, strength], this.next * 4);
    this.next = (this.next + 1) % 4;
  }
  age(dt: number) {
    for (let i = 2; i < 16; i += 4) this.pokes[i]! += dt;
  }
  /** The colour of an eyelid: that of the beads around it. */
  skin(tone: 1 | 2): Rgb {
    return mix(PEARL[tone], this.colors[tone]!, Math.min(1, this.learnt * 1.6));
  }
  /** The dark line around an eye. */
  rim(): Rgb {
    return mix([0.27, 0.25, 0.47], this.colors[0]!, Math.min(1, this.learnt * 1.6));
  }
  get top() {
    return this.y - this.r * (1 - this.squash);
  }
  eye(side: -1 | 1): [x: number, y: number, r: number] {
    const { size, gap, up } = this.face;
    const aside = Math.sin(this.turn);
    return [
      this.x + this.r * (aside * Math.sqrt(1 - up * up) * 0.86 + side * gap * Math.cos(this.turn)) + this.gaze[0] * this.r * 0.06 + this.lean * this.r * 0.6,
      this.y - this.r * up * (1 - this.squash) + this.gaze[1] * this.r * 0.05,
      this.r * size * this.eyes * (1 - 0.14 * side * aside), // the eye that is further away is smaller
    ];
  }
}

/** The ground where no light falls. */
export const shadowOf = (ground: Rgb): Rgb => {
  const dark = ground[0] + ground[1] + ground[2] < 0.9;
  return ground.map((v, i) => (dark ? v * 0.5 : v * [0.76, 0.78, 0.84][i]!)) as Rgb;
};

export type Pointer = { x: number; y: number; on: number };

/** The light comes from the upper left, in front of the two: how far a shadow moves to the right and down for each px of distance. */
export const LIGHT = { x: 0.42, y: 0.3 };
/** The bar's shadow on a body: from, to, its height on the screen and half its thickness. */
export type Rod = { left: number; right: number; y: number; half: number };

/** Draws a frame. `width` and `height` are CSS pixels. */
export type Draw = (time: number, all: Creature[], pointer: Pointer, ground: Rgb, thing?: Thing | null) => void;
/** Something flat that stands in front of the two, so that what is written on it can always be read: a picture, where it is, and the shadow it throws on them. */
export type Thing = { canvas: HTMLCanvasElement; version: number; at: { x: number; y: number; w: number; h: number }; rod: Rod | null };

type Program = { p: WebGLProgram; u: Record<string, WebGLUniformLocation | null>; a: number };

function program(gl: WebGLRenderingContext, vertex: string, fragment: string, attribute: string): Program {
  const p = gl.createProgram()!;
  for (const [type, text] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]] as const) {
    const s = gl.createShader(type)!;
    gl.shaderSource(s, text);
    gl.compileShader(s);
    gl.attachShader(p, s);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) ?? "shader");
  const u: Program["u"] = {};
  for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) {
    const name = gl.getActiveUniform(p, i)!.name;
    u[name.replace("[0]", "")] = gl.getUniformLocation(p, name);
  }
  return { p, u, a: gl.getAttribLocation(p, attribute) };
}

/** Points spread evenly over a ball, each with a random number of its own. */
export function ball(n: number): Float32Array {
  const out = new Float32Array(n * 4);
  let seed = 7;
  for (let i = 0; i < n; i++) {
    const y = 1 - (2 * (i + 0.5)) / n;
    const r = Math.sqrt(1 - y * y);
    const t = i * 2.399963229728653;
    seed = (seed * 16807) % 2147483647;
    out.set([Math.cos(t) * r, y, Math.sin(t) * r, seed / 2147483647], i * 4);
  }
  return out;
}

/** Draws less finely when frames come late, so an old graphics card stays smooth. */
class Pace {
  sharp = Math.min(globalThis.devicePixelRatio || 1, 1.5);
  private late = 0;
  private last = 0;
  frame(now: number) {
    const took = now - this.last;
    this.last = now;
    if (took > 200) return;
    this.late = this.late * 0.96 + took * 0.04;
    if (this.late > 22 && this.sharp > 0.7) {
      this.sharp = Math.max(0.7, this.sharp * 0.8);
      this.late = 0;
    }
  }
}

export function painter(canvas: HTMLCanvasElement): Draw {
  const gl = canvas.getContext("webgl", { antialias: false, alpha: false, powerPreference: "high-performance" });
  return gl ? withBeads(canvas, gl) : flat(canvas);
}

function withBeads(canvas: HTMLCanvasElement, gl: WebGLRenderingContext): Draw {
  const bead = program(gl, BEAD_V, BEAD_F, "a");
  const eye = program(gl, EYE_V, EYE_F, "q");
  const shade = program(gl, SHADE_V, SHADE_F, "q");
  const flat = program(gl, FLAT_V, FLAT_F, "q");
  const pic = gl.createTexture();
  let shown = -1;
  const put = ({ canvas, version, at }: Thing, W: number, H: number) => {
    if (!canvas.width || !canvas.height) return;
    use(flat, quad, 2);
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.bindTexture(gl.TEXTURE_2D, pic);
    if (version !== shown) {
      shown = version;
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, canvas);
      for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]] as const) gl.texParameteri(gl.TEXTURE_2D, k, v);
    }
    gl.uniform2f(flat.u.uView!, W, H);
    gl.uniform4f(flat.u.uAt!, at.x, at.y, at.w, at.h);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  };
  const buffer = (data: Float32Array) => {
    const b = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    return b;
  };
  const balls = new Map<number, WebGLBuffer>();
  const quad = buffer(new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]));
  const pace = new Pace();
  const use = (p: Program, b: WebGLBuffer, size: number) => {
    gl.useProgram(p.p);
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.enableVertexAttribArray(p.a);
    gl.vertexAttribPointer(p.a, size, gl.FLOAT, false, 0, 0);
  };
  return (time, all, pointer, ground, thing) => {
    const rod = thing?.rod;
    pace.frame(performance.now());
    const W = canvas.clientWidth;
    const H = canvas.clientHeight;
    const d = pace.sharp;
    const [w, h] = [Math.round(W * d), Math.round(H * d)];
    if (canvas.width !== w || canvas.height !== h) Object.assign(canvas, { width: w, height: h });
    gl.viewport(0, 0, w, h);
    gl.clearColor(...ground, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    use(shade, quad, 2);
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.uniform2f(shade.u.uView!, W, H);
    for (const c of all) {
      if (!c.foot || c.r < 4 || c.grow < 0.98) continue;
      const small = 1 / (1 + (c.foot.high / c.r) * 0.55); // the higher it jumps, the smaller its shadow
      const [rx, ry] = [c.r * 1.2 * small, c.r * 0.17 * small];
      gl.uniform4f(shade.u.uAt!, c.foot.x + c.r * 0.2 + c.foot.high * LIGHT.x, c.foot.y, rx, ry);
      gl.uniform4f(shade.u.uCol!, ...(shadowOf(ground) as Rgb), 1);
      gl.uniform1f(shade.u.uPx!, 1.3 / (ry * d));
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }
    for (const [i, c] of all.entries()) {
      if (c.r < 2 || c.x + c.r * 1.4 < 0 || c.x - c.r * 1.4 > W || c.top > H + 40 || c.y + c.r * 1.1 < 0) continue;
      if (!balls.has(c.beads)) balls.set(c.beads, buffer(ball(c.beads)));
      use(bead, balls.get(c.beads)!, 4);
      gl.enable(gl.DEPTH_TEST);
      gl.disable(gl.BLEND);
      gl.clear(gl.DEPTH_BUFFER_BIT);
      const u = bead.u;
      gl.uniform2f(u.uView!, W, H);
      gl.uniform1f(u.uDpr!, d);
      gl.uniform3f(u.uPos!, c.x, c.y, c.r);
      gl.uniform3f(u.uTurn!, c.yaw, c.pitch, c.roll);
      gl.uniform3f(u.uShape!, c.squash, c.lean, c.breath);
      gl.uniform1f(u.uBead!, c.r * Math.sqrt(14.51 / c.beads) * 1.17);
      gl.uniform1f(u.uGrow!, c.grow);
      gl.uniform1f(u.uLearnt!, c.learnt);
      gl.uniform1f(u.uTime!, time);
      gl.uniform4fv(u.uPoke!, c.pokes);
      gl.uniform3f(u.uMouse!, pointer.x, pointer.y, pointer.on);
      ["uDeep", "uMid", "uLit", "uPop"].forEach((k, i) => gl.uniform3fv(u[k]!, c.colors[i]!));
      // whoever stands in front throws a shadow on the one behind, and each gives the other some of its colour
      const other = all[1 - i];
      const front = i === 0 && other && other.r > 2 && other.grow > 0.98 ? other : null;
      const deep = front ? Math.max(0, c.r * 0.34 - front.r * 0.1) : 0;
      gl.uniform4f(u.uCast!, (front?.x ?? 0) + deep * LIGHT.x * 1.5, (front?.y ?? -9e3) + deep * LIGHT.y, (front?.r ?? 1) * 1.12, (front?.r ?? 1) * (1 - (front?.squash ?? 0)));
      gl.uniform4f(u.uRod!, rod?.left ?? 0, rod?.right ?? 0, (rod?.y ?? -9e3) + deep * LIGHT.y, rod?.half ?? 0);
      const [dx, dy] = other ? [other.x - c.x, other.y - c.y] : [0, 0];
      const far = Math.hypot(dx, dy) || 1;
      const near = other ? Math.max(0, 1 - Math.max(0, far - other.r - c.r) / (c.r * 1.5)) * Math.min(1, other.r / c.r) : 0;
      gl.uniform2f(u.uBeside!, dx / far, dy / far);
      gl.uniform3fv(u.uGlow!, (other ? other.skin(1) : [0, 0, 0]).map((v) => v * near * 0.6));
      gl.drawArrays(gl.POINTS, 0, c.beads);
      if (c.eyes < 0.02) continue;
      use(eye, quad, 2);
      gl.disable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      const e = eye.u;
      gl.uniform2f(e.uView!, W, H);
      gl.uniform2f(e.uLook!, c.gaze[0], c.gaze[1]);
      gl.uniform3fv(e.uLidCol!, c.skin(1));
      gl.uniform3fv(e.uLidLit!, c.skin(2));
      gl.uniform3fv(e.uRim!, c.rim());
      gl.uniform1f(e.uPupil!, c.pupil);
      for (const side of [-1, 1] as const) {
        const [x, y, r] = c.eye(side);
        gl.uniform3f(e.uEye!, x, y, r);
        gl.uniform1f(e.uPx!, 1.2 / (r * d));
        gl.uniform3f(e.uLid!, c.lid, c.tilt * side, c.cheek);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }
    }
    if (thing) put(thing, W, H);
  };
}

/** Without WebGL: the same two bodies as plain shapes. */
function flat(canvas: HTMLCanvasElement): Draw {
  const g = canvas.getContext("2d")!;
  const css = (c: Rgb) => `rgb(${c.map((v) => Math.round(v * 255)).join(" ")})`;
  const disc = (x: number, y: number, rx: number, ry: number, fill: string) => {
    g.fillStyle = fill;
    g.beginPath();
    g.ellipse(x, y, rx, ry, 0, 0, 7);
    g.fill();
  };
  return (_time, all, _pointer, ground) => {
    const [w, h] = [canvas.clientWidth, canvas.clientHeight];
    if (canvas.width !== w || canvas.height !== h) Object.assign(canvas, { width: w, height: h });
    g.fillStyle = css(ground);
    g.fillRect(0, 0, w, h);
    for (const c of all) {
      if (c.r < 2) continue;
      disc(c.x, c.y, c.r * 1.12, c.r * (1 - c.squash), css(c.skin(1)));
      for (const side of [-1, 1] as const) {
        const [x, y, r] = c.eye(side);
        disc(x, y, r, r * Math.max(0.06, 1 - c.lid), "#fff");
        if (c.lid < 0.8) disc(x + c.gaze[0] * r * 0.44, y + c.gaze[1] * r * 0.44, r * 0.45, r * 0.45, "#0d1440");
      }
    }
  };
}
