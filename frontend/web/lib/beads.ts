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
varying vec3 vN; varying float vR, vLift;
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
  float size = uBead * (1. + .30*max(0.,lift) + m*.35) * (.93+.14*a.w);
  gl_Position = vec4(px/uView*vec2(2.,-2.)+vec2(-1.,1.), -p.z*.4, 1.);
  if(d.z < -.25) gl_Position = vec4(2.,2.,2.,1.);
  gl_PointSize = size*uDpr;
}`;
const BEAD_F = `
precision mediump float;
varying vec3 vN; varying float vR, vLift;
uniform vec3 uDeep, uMid, uLit, uPop; uniform float uLearnt;
void main(){
  vec2 q = gl_PointCoord*2.-1.; float rr = dot(q,q); if(rr>1.) discard;
  vec3 n = vec3(q, sqrt(1.-rr));
  vec3 L = normalize(vec3(-.45,-.75,.55));
  float body = dot(normalize(vN),L)*.5+.5;
  float own = dot(n,L)*.5+.5;
  float v = body*.72 + own*.42 - .12 + (vR-.5)*.10;
  vec3 c = mix(uDeep, uMid, smoothstep(.15,.62,v)); c = mix(c, uLit, smoothstep(.62,1.02,v));
  // a bead that has not learnt the job yet has no colour
  vec3 blank = mix(vec3(.62,.60,.70), vec3(1.), smoothstep(.1,.85,v));
  c = mix(blank, c, step(vR, uLearnt));
  c = mix(c, uPop, clamp(vLift,0.,1.)*.85);
  c += pow(max(0.,dot(n,normalize(L+vec3(0.,0.,1.)))),28.)*.38*body;
  gl_FragColor = vec4(c,1.);
}`;
const EYE_V = `
attribute vec2 q; uniform vec2 uView; uniform vec3 uEye; varying vec2 v;
void main(){ v=q; vec2 px=uEye.xy+q*uEye.z*1.04; gl_Position=vec4(px/uView*vec2(2.,-2.)+vec2(-1.,1.),0.,1.); }`;
const EYE_F = `
precision mediump float; varying vec2 v; uniform vec2 uLook; uniform vec3 uLid, uLidCol, uLidLit; uniform float uPx;
void main(){
  vec2 q=v*1.04; float r=length(q); float aa=uPx; float A=1.-smoothstep(1.-aa,1.+aa,r); if(A<=0.) discard;
  float sh = q.y*.5+.5; vec3 c = mix(vec3(.80,.84,.95),vec3(1.), smoothstep(1.,.15,sh+.25*(1.-q.x)-.2));
  vec2 p = q-uLook*.44; float pr=length(p*(1.+.18*length(uLook)));
  c = mix(vec3(.03,.03,.09), c, smoothstep(.50-aa,.50+aa,pr));
  c = mix(vec3(1.), c, smoothstep(.13-aa,.13+aa,length(p-vec2(-.17,-.20))));
  c = mix(vec3(.85), c, smoothstep(.055-aa,.055+aa,length(p-vec2(.17,.16))));
  float top = -1.06+uLid.x*2.12 + q.x*uLid.y - (1.-q.x*q.x)*.16*(1.-uLid.x*2.);   // the upper lid, its tilt
  float bot = 1.06-uLid.z*2.12 + (1.-q.x*q.x)*-.22*uLid.z*2.;
  float lid = max(smoothstep(top+aa,top-aa,q.y), smoothstep(bot-aa,bot+aa,q.y));
  vec3 lc = mix(uLidLit,uLidCol,smoothstep(-1.,.35,q.y+q.x*.35));
  float edge = 1.-smoothstep(0.,.10,q.y-top); c *= 1.-.25*edge*(1.-lid);
  c = mix(c,lc,lid);
  gl_FragColor=vec4(c*A,A);
}`;

export class Creature {
  x = 0;
  y = 0;
  r = 0;
  yaw = 0;
  pitch = 0;
  roll = 0;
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
  readonly pokes = new Float32Array([0, 0, 99, 0, 0, 0, 99, 0, 0, 0, 99, 0, 0, 0, 99, 0]);
  private next = 0;

  constructor(
    readonly beads: number,
    readonly colors: Rgb[],
    public face: { size: number; gap: number; up: number },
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
    const blank = tone === 1 ? 0.86 : 0.97;
    return this.colors[tone]!.map((v) => blank + (v - blank) * Math.min(1, this.learnt * 1.6)) as Rgb;
  }
  get top() {
    return this.y - this.r * (1 - this.squash);
  }
  eye(side: -1 | 1): [x: number, y: number, r: number] {
    const { size, gap, up } = this.face;
    return [
      this.x + side * this.r * gap + this.gaze[0] * this.r * 0.06 + this.lean * this.r * 0.6,
      this.y - this.r * up * (1 - this.squash) + this.gaze[1] * this.r * 0.05,
      this.r * size * this.eyes,
    ];
  }
}

export type Pointer = { x: number; y: number; on: number };

/** Draws a frame. `width` and `height` are CSS pixels. */
export type Draw = (time: number, all: Creature[], pointer: Pointer, ground: Rgb) => void;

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
  return (time, all, pointer, ground) => {
    pace.frame(performance.now());
    const W = canvas.clientWidth;
    const H = canvas.clientHeight;
    const d = pace.sharp;
    const [w, h] = [Math.round(W * d), Math.round(H * d)];
    if (canvas.width !== w || canvas.height !== h) Object.assign(canvas, { width: w, height: h });
    gl.viewport(0, 0, w, h);
    gl.clearColor(...ground, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    for (const c of all) {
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
      for (const side of [-1, 1] as const) {
        const [x, y, r] = c.eye(side);
        gl.uniform3f(e.uEye!, x, y, r);
        gl.uniform1f(e.uPx!, 1.2 / (r * d));
        gl.uniform3f(e.uLid!, c.lid, c.tilt * side, c.cheek);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }
    }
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
