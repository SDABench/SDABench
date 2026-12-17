const SDA = {
  keys: ["Overall", "Descriptive", "Exploratory", "Inferential", "Predictive", "Causal", "Mechanistic"],
  groups: { c: "Closed-source", o: "Open-source", f: "Fine-tuned" },
  models: [ // name, group, open-ended, multiple choice (Table 2, SDA-Synth)
    ["DeepSeek V3.2", "o", [51.17, 88.5, 41.5, 59.0, 31.0, 46.0, 41.0], [62.21, 90.0, 44.0, 69.0, 47.75, 45.75, 76.75]],
    ["DeepSeek R1", "o", [42.13, 85.0, 34.5, 46.5, 23.5, 40.0, 23.25], [56.38, 84.25, 42.25, 67.0, 36.5, 40.5, 67.75]],
    ["Qwen 3.5-397B-A17B", "o", [51.58, 89.0, 37.0, 61.5, 37.0, 37.0, 48.0], [62.46, 92.0, 44.0, 73.75, 35.25, 52.75, 77.0]],
    ["Qwen 3-235B-Instruct", "o", [40.46, 77.25, 27.75, 34.5, 42.0, 38.75, 22.5], [52.42, 85.5, 37.75, 59.25, 49.5, 36.5, 46.0]],
    ["Kimi K2.5", "o", [50.29, 84.5, 29.5, 43.5, 34.5, 39.75, 70.0], [57.04, 92.25, 34.5, 73.0, 25.75, 36.25, 80.5]],
    ["GLM 5", "o", [51.67, 87.75, 36.5, 64.75, 42.75, 48.0, 30.25], [60.79, 91.5, 38.75, 74.5, 41.0, 42.0, 77.0]],
    ["Llama 3.3-70B-Instruct", "o", [6.96, 12.0, 11.75, 8.0, 2.75, 4.5, 2.75], [30.46, 28.0, 23.5, 39.5, 28.25, 24.0, 39.5]],
    ["Llama 3.1-8B-Instruct", "o", [5.04, 10.25, 8.25, 3.5, 0.5, 7.75, 0.0], [25.0, 21.5, 21.5, 17.75, 24.75, 30.5, 34.0]],
    ["GPT-5.4", "c", [58.33, 94.75, 53.75, 67.25, 34.5, 52.75, 47.0], [66.58, 93.5, 45.5, 78.5, 58.25, 40.75, 83.0]],
    ["GPT-5.4 mini", "c", [37.67, 81.25, 45.25, 40.25, 17.5, 23.0, 18.75], [58.46, 85.75, 36.25, 66.75, 39.75, 50.25, 72.0]],
    ["Claude Sonnet 4.6", "c", [55.79, 93.0, 50.25, 64.5, 36.0, 46.0, 45.0], [66.38, 93.75, 51.75, 74.25, 48.0, 50.0, 80.5]],
    ["Gemini 3.1 Pro", "c", [56.88, 94.5, 48.25, 65.5, 53.75, 43.5, 35.75], [69.46, 94.25, 49.0, 70.75, 63.75, 59.75, 79.25]],
    ["Gemini 3.1 Flash-Lite", "c", [40.17, 91.75, 42.75, 40.0, 23.0, 20.0, 23.5], [57.92, 92.25, 39.5, 71.25, 38.0, 36.0, 70.5]],
    ["FT Llama-3.1-8B-Instruct (error type)", "f", [55.33, 87.5, 46.0, 66.25, 31.25, 48.25, 52.75], [62.38, 91.25, 46.0, 72.5, 33.5, 55.75, 75.25]]
  ]
};
/* Opening: one pane of frosted glass, six capabilities in turn.
   Behind it is the real figure of the example question shown further down the page.
   The blur is proportional to the share of open-ended questions the best of the 14 models gets wrong (Table 2).
   Plain WebGL2, no dependencies. If WebGL2 fails, the original page is shown unchanged. */
(() => {
  const root = document.documentElement;
  if (!root.classList.contains('halo')) return;
  // points of each figure, in a 496 x 155 box, read from the page's own charts
  const FIG = [
    { ask: 'How many recreation sites rank in the top quarter?', soft: '16 76 21 38 25 60 30 45 34 65 38 102 43 108 47 69 52 46 56 29 61 43 65 113 69 72 74 44 78 82 83 82 87 29 92 68 96 66 100 29 105 41 109 127 114 81 118 79 123 68 127 29 131 84 136 110 140 29 145 90 149 122 183 82 190 116 197 80 205 105 212 42 219 33 226 101 234 48 241 29 248 98 255 41 262 121 270 102 277 69 284 57 291 71 299 84 306 29 313 47', dots: '347 100 352 108 357 150 362 50 367 43 372 67 377 58 381 58 386 80 391 90 396 116 401 69 406 62 411 53 416 47 421 78 426 90 430 90 435 124 440 97 445 89 450 98 455 36 460 120 465 68 470 46 475 53 479 107' },
    { ask: 'Does the basin gap survive a second survey?', dots: '26 61 30 109 34 45 38 51 42 70 46 43 50 105 54 73 58 30 62 42 66 63 70 48 74 91 78 91 82 98 86 90 90 37 94 57 98 47 102 85 106 91 110 54 114 123 274 65 278 108 282 50 286 51 290 74 294 46 298 98 302 76 306 32 310 45 314 63 318 47 322 92 326 90 330 97 334 89 338 37 342 49 346 46 350 76 354 95 358 54 362 126', soft: '134 73 137 35 140 41 143 65 147 43 150 56 153 78 156 29 159 78 162 88 165 40 169 99 172 63 175 51 178 76 181 78 184 29 187 96 191 96 194 100 197 66 200 118 203 66 206 69 209 29 213 81 216 29 219 29 222 45 382 70 385 33 388 34 391 58 395 40 398 48 401 71 404 29 407 63 410 82 413 29 417 84 420 60 423 44 426 69 429 75 432 29 435 82 439 89 442 84 445 61 448 111 451 59 454 53 457 29 461 79 464 29 467 29 470 29' },
    { ask: 'Do the two surveys agree at the same sites?', stems: 138, dots: '0 138 6 138 13 138 19 103 26 102 32 93 39 93 45 92 52 92 58 92 64 90 71 89 77 89 84 88 90 88 97 87 103 87 110 86 116 86 122 83 129 83 135 82 142 81 148 80 155 79 161 78 167 75 174 74 180 74 187 73 193 73 200 71 206 70 213 70 219 69 225 66 232 65 238 64 245 64 251 61 258 56 264 55 271 54 277 53 283 52 290 51 296 45 303 44 309 43 316 42 322 41 329 40 335 39 341 36 348 34 354 33 361 32 367 31 374 28 380 27 386 27 393 26 399 25 406 25 412 24 419 21 425 21 432 20 438 20 444 20 451 19 457 18 464 18 470 18 477 18 483 17 490 17 496 17' },
    { ask: 'How long will the chlorophyll decline last?', line: 1, dots: '0 137 9 129 19 101 28 53 37 26 47 31 56 57 66 83 75 88 84 72 94 64 103 45 112 35 122 36 131 32 140 46 150 57 159 79 168 86 178 82 187 56 197 38 206 35 215 64 225 86 234 101 243 89 253 81 262 65 271 66 281 55 290 59 299 62 309 63 318 80 328 84 337 80 346 62 356 36 365 41 374 60 384 91' },
    { ask: 'Did a higher minimum wage change staffing?', line: 1, big: 1, dots: '60 116 436 131', soft: '60 76 436 32' },
    { ask: 'What law makes the curve flatten?', line: 1, dots: '0 145 11 139 22 134 34 129 45 124 56 120 67 115 78 111 90 106 101 102 112 98 123 94 135 91 146 87 157 84 168 80 179 77 191 74 202 71 213 68 224 66 235 63 247 61 258 58 269 56 280 54 291 52 303 49 314 48 325 46 336 44 347 42 359 41 370 39 381 38 392 36 404 35 415 34 426 32 437 31 448 30 460 29' }
  ].map((f, i) => ({ ...f, name: SDA.keys[i + 1], best: Math.max(...SDA.models.map((m) => m[2][i + 1])) }));
  const pairs = (t) => { const n = (t || '').split(' ').map(Number), out = []; for (let i = 0; i + 1 < n.length; i += 2) out.push([n[i], n[i + 1]]); return out; };

  const el = document.createElement('section');
  el.id = 'halo'; el.setAttribute('aria-label', 'Best open-ended accuracy for each capability');
  el.innerHTML = `<canvas aria-hidden="true"></canvas>
    <div class="haloPane"><div class="haloText"><h2></h2><p></p><strong></strong><small>Best score among 14 models, open-ended questions.<br>The clearer the glass, the higher the score.</small></div></div>
    <div class="haloTabs" role="group" aria-label="Capability">${FIG.map((f) => `<button type="button"><span>${f.name}</span><b>${f.best.toFixed(2)}%</b></button>`).join('')}</div>`;
  document.body.prepend(el);
  const $ = (q) => el.querySelector(q), canvas = $('canvas'), pane = $('.haloPane'), text = $('.haloText'), tabs = $('.haloTabs'), picks = [...tabs.children];
  const bail = () => { root.classList.remove('halo'); el.remove(); };

  const gl = canvas.getContext('webgl2', { alpha: false, antialias: false });
  if (!gl) return bail();
  const VS = `#version 300 es
  void main(){vec2 v=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(v*2.-1.,0.,1.);}`;
  const FS = `#version 300 es
  precision highp float; out vec4 o;
  uniform sampler2D uTex; uniform vec2 uRes,uLight,uMouse; uniform float uPx,uTexel,uRad,uWipe,uBlur,uFull,uInk; uniform vec4 uPane;
  float box(vec2 p,vec2 h,float r){vec2 v=abs(p)-h+r;return length(max(v,0.))+min(max(v.x,v.y),0.)-r;}
  vec3 ground(vec2 p){
    vec2 c=(p-uPane.xy-uPane.zw*.5)/vec2(uRes.x*.60,uPane.w*.95);
    return mix(vec3(.914,.914,.925),vec3(.961,.961,.969),smoothstep(.1,.8,p.y/uRes.y))+.042*exp(-dot(c,c)*2.);
  }
  void main(){
    vec2 p=vec2(gl_FragCoord.x,uRes.y*uPx-gl_FragCoord.y)/uPx, h=uPane.zw*.5, m=uPane.xy+h, q=p-m;
    float d=box(q,h,uRad), edge=1./uPx; vec3 col=ground(p);
    float sh=box(q-vec2(0.,30.),h-vec2(22.,16.),uRad); col*=1.-(.15*exp(-max(sh,0.)/26.)+.05*exp(-max(d,0.)/5.))*step(0.,d);
    col+=.05*exp(-pow((q.y-h.y-16.)/9.,2.))*smoothstep(h.x,h.x*.2,abs(q.x))*step(0.,d);
    if(d<edge){
      vec2 e=vec2(1.,0.); vec2 n=normalize(vec2(box(q+e.xy,h,uRad)-box(q-e.xy,h,uRad),box(q+e.yx,h,uRad)-box(q-e.yx,h,uRad))+1e-5);
      float band=min(54.,h.y*.4), t=clamp(1.+d/band,0.,1.), lens=1.-sqrt(max(1.-t*t,0.));
      // frost, wiped away around the pointer
      float wipe=uWipe*smoothstep(190.,50.,length(p-uMouse)), R=uBlur*(1.-wipe)+.01;
      vec3 s=vec3(0.); float w=0., lod=log2(max(R*uTexel*.22,1.)), a=fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233)))*43758.5453)*6.283;
      for(int i=0;i<40;i++){
        float f=(float(i)+.5)/40.; vec2 j=vec2(cos(a+float(i)*2.39996),sin(a+float(i)*2.39996))*sqrt(f)*R;
        float k=exp(-f*1.3); s+=k*textureLod(uTex,clamp(p-n*lens*band*.6+j-uPane.xy,vec2(0.),uPane.zw)/uPane.zw,lod).rgb; w+=k;
      }
      s*=uInk/w; float frost=clamp(R/uFull,0.,1.);
      vec3 g=mix(ground(p),vec3(1.),.42+.2*frost);
      g+=.055*smoothstep(0.,1.,1.-abs(q.x*.42+q.y+h.y*.35-uLight.x*70.)/(h.y*.95))-.040*smoothstep(-h.y,h.y*1.2,q.y+q.x*.22);  // white falling to pale grey
      g*=1.-.20*s.b; g=mix(g,vec3(.60,.60,.64),s.g*mix(1.,.80,frost)); g=mix(g,mix(vec3(.114,.114,.122),vec3(.26,.26,.30),frost),s.r*(1.-.45*frost));
      float li=dot(n,normalize(vec2(-.5,-.86)+uLight*.7)), rim=abs(li);
      g*=1.-.12*pow(t,5.)*(1.-.6*rim);
      g+=(.5+.5*cos(vec3(0.,2.1,4.2)+t*8.+li*2.5)-.5)*.13*pow(t,9.)*(.35+rim);   // a thread of dispersion at the edge
      g+=smoothstep(-2.4,-.5,d)*(.25+.8*rim*rim);
      g*=1.-.15*exp(-pow((d+3.4)/1.5,2.))*(1.-rim*.5);
      col=mix(col,g,smoothstep(edge,-edge,d));
    }
    o=vec4(col+(fract(sin(dot(gl_FragCoord.xy,vec2(39.346,11.135)))*43758.5453)-.5)/255.,1.);
  }`;
  const prog = gl.createProgram(), u = {};
  for (const [type, src] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, FS]]) {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); gl.attachShader(prog, s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) { console.warn('halo:', gl.getShaderInfoLog(s)); return bail(); }
  }
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) { console.warn('halo:', gl.getProgramInfoLog(prog)); return bail(); }
  gl.useProgram(prog); gl.bindVertexArray(gl.createVertexArray());
  for (let i = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS); i--;) { const n = gl.getActiveUniform(prog, i).name.replace('[0]', ''); u[n] = gl.getUniformLocation(prog, n); }
  gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);

  const still = matchMedia('(prefers-reduced-motion: reduce)'), clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
  const sheet = document.createElement('canvas'), g2 = sheet.getContext('2d');
  let W = 0, H = 0, L = null, shown = 0, next = 0, painted = '';

  // One figure is drawn into a texture the size of the pane: red = main ink, green = softer ink, blue = shadow.
  const paint = () => {
    const k = Math.min((devicePixelRatio || 1) * 1.25, 4096 / Math.max(L.w, L.h)), key = [shown, k, L.w, L.h].join();
    if (key === painted) return; painted = key;
    const f = FIG[shown], b = L.fig;
    sheet.width = Math.round(L.w * k); sheet.height = Math.round(L.h * k);
    g2.setTransform(k, 0, 0, k, 0, 0); g2.fillStyle = '#000'; g2.fillRect(0, 0, L.w, L.h); g2.lineJoin = g2.lineCap = 'round'; g2.globalCompositeOperation = 'lighten';
    const to = ([x, y]) => [b.x + x / 496 * b.w, b.y + (y - 14) / 138 * b.h], pen = clamp(b.w / 110, 2.4, 6);
    const mark = (list, color, dy, fat) => {
      if (!list.length) return; g2.strokeStyle = g2.fillStyle = color; g2.lineWidth = pen * fat; g2.beginPath();
      if (f.line) list.forEach((p) => { const [x, y] = to(p); g2.lineTo(x, y + dy); });
      if (f.stems && !dy) { g2.lineWidth = Math.max(1, pen * .3); list.forEach((p) => { const [x, y] = to(p); g2.moveTo(x, y); g2.lineTo(x, to([0, f.stems])[1]); }); }
      if (f.line || f.stems) g2.stroke();
      const r = pen * fat * (f.big ? 2.2 : f.line ? 1.35 : f.stems ? .75 : 1.2);
      list.forEach((p) => { const [x, y] = to(p); g2.beginPath(); g2.arc(x, y + dy, r, 0, 7); g2.fill(); });
    };
    const main = pairs(f.dots), soft = pairs(f.soft);
    g2.filter = `blur(${pen * 2 * k}px)`; mark(soft, '#0000ff', pen * 4, 1.5); mark(main, '#0000ff', pen * 4, 1.5); g2.filter = 'none';
    mark(soft, '#00ff00', 0, 1); mark(main, '#ff0000', 0, 1);
    g2.globalCompositeOperation = 'source-over';
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, sheet); gl.generateMipmap(gl.TEXTURE_2D);
    gl.uniform1f(u.uTexel, k);
  };
  const layout = () => {
    if (!el.isConnected) return;
    const rect = (s) => document.querySelector(s).getBoundingClientRect(), y0 = scrollY;
    W = root.clientWidth; H = Math.round(rect('.lab').top + y0 - 24); el.style.height = `${H}px`;
    const dpr = Math.min(devicePixelRatio || 1, 2), cw = Math.round(W * dpr), ch = Math.round(H * dpr);
    if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
    const title = rect('.intro h1'), x = title.left, w = W - x * 2, tiny = W < 800;
    tabs.style.cssText = `left:${x}px;width:${w}px`;
    const y = rect('.nav').height + (tiny ? 28 : 40), low = Math.min(title.top, rect('.authors').top) + y0 - (tiny ? 24 : 40), h = low - y - tabs.offsetHeight - (tiny ? 14 : 22);
    L = { x, y, w, h, fig: tiny ? { x: 40, y: h * .42, w: w - 80, h: h * .30 } : { x: w * .43, y: h * .20, w: w * .50, h: h * .60 } };
    tabs.style.top = `${y + h + (tiny ? 14 : 22)}px`; el.dataset.low = !tiny && h < 300;
    pane.style.cssText = `left:${x}px;top:${y}px;width:${w}px;height:${h}px`;
    paint();
  };

  // Changing capability: the glass frosts over, the figure behind it is swapped, and it clears as far as the score allows.
  const OUT = .5, IN = 1.3, HOLD = 4.2, full = () => clamp(L.w / 1096, .42, 1) * 40, level = (i) => (100 - FIG[i].best) / 48 * full();
  const write = () => {
    const f = FIG[shown]; $('h2').textContent = f.name; $('p').textContent = f.ask; $('strong').textContent = `${f.best.toFixed(2)}%`;
  };
  const mark = () => picks.forEach((b, i) => b.setAttribute('aria-pressed', i === next));
  let t0 = -1, from = 0, since = 0, tour = !still.matches, left = FIG.length, over = false;
  const go = (i) => { if (i === next) return; next = i; mark(); from = blur; t0 = performance.now(); wake(); };
  let blur = 60;

  const ptr = { x: 0, tx: 0, mx: 0, my: 0, wipe: 0, on: 0 };
  pane.addEventListener('pointermove', (e) => { if (e.pointerType === 'touch') return; ptr.tx = e.clientX / W - .5; ptr.mx = e.pageX; ptr.my = e.pageY; ptr.on = 1; wake(); }, { passive: true });
  pane.addEventListener('pointerenter', () => { over = true; }); pane.addEventListener('pointerleave', () => { over = false; ptr.on = 0; since = performance.now(); wake(); });
  let last = 0;
  const draw = (now) => {
    const dt = clamp((now - last) / 1000, .001, .05); last = now;
    const calm = still.matches; let ink = 1, age = 9;
    if (t0 < 0) { t0 = now - OUT * 1000; from = full() * 1.5; }
    if (calm) { if (shown !== next) { shown = next; write(); paint(); } blur = level(shown); } else {
      age = (now - t0) / 1000;
      if (shown !== next && age >= OUT) { shown = next; write(); paint(); }
      const haze = full() * 1.5;
      if (age < OUT) { const e = age / OUT; blur = from + (haze - from) * e * e; ink = 1 - e * e; }
      else { const e = 1 - (1 - clamp((age - OUT) / IN)) ** 3; blur = haze + (level(shown) - haze) * e; ink = clamp((age - OUT) / .5); }
    }
    text.style.opacity = age < OUT ? clamp(1 - age / OUT * 1.6) : clamp((age - OUT) / .45);
    const k = calm ? 1 : 1 - Math.exp(-dt * 6), dx = ptr.tx - ptr.x, dw = ptr.on - ptr.wipe; if (!calm) ptr.x += dx * k; ptr.wipe += dw * k;
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.uniform2f(u.uRes, W, H); gl.uniform1f(u.uPx, canvas.width / W); gl.uniform4f(u.uPane, L.x, L.y, L.w, L.h); gl.uniform1f(u.uRad, Math.min(52, L.h * .16));
    gl.uniform1f(u.uBlur, blur); gl.uniform1f(u.uFull, full()); gl.uniform1f(u.uInk, ink); gl.uniform2f(u.uMouse, ptr.mx, ptr.my); gl.uniform1f(u.uWipe, ptr.wipe); gl.uniform2f(u.uLight, ptr.x, 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    return age < OUT + IN || Math.abs(dx) > .001 || Math.abs(dw) > .004;
  };
  // Draws only while something moves; a resting page costs nothing.
  let raf = 0;
  const loop = (now) => { raf = 0; if (!document.hidden && el.isConnected && scrollY < H && draw(now)) wake(); };
  const wake = () => { if (!raf && el.isConnected) raf = requestAnimationFrame(loop); };
  const relayout = () => { layout(); if (el.isConnected) draw(performance.now()); wake(); };
  // One tour through the six, then it rests on the first; choosing a capability ends the tour, hovering holds it.
  const clock = setInterval(() => {
    if (!tour || !el.isConnected) return clearInterval(clock);
    const now = performance.now(); since ||= now;
    if (document.hidden || over || scrollY > H * .6) { since = now; return; }
    if (now - since > HOLD * 1000) { since = now; go((next + 1) % FIG.length); if (!--left) tour = false; }
  }, 200);
  picks.forEach((b, i) => b.addEventListener('click', () => { tour = false; go(i); }));
  canvas.addEventListener('webglcontextlost', bail);
  write(); mark(); relayout();
  new ResizeObserver(relayout).observe(document.body);
  document.fonts?.ready.then(relayout);
  addEventListener('resize', relayout);
  document.addEventListener('visibilitychange', wake);
})();

/* Results: a column chart as the first view of the existing scoreboard.
   The page's own table, two-model comparison and Open-ended / Multiple choice switch keep working. */
(() => {
  if (!document.documentElement.classList.contains('halo')) return;
  const SHORT = { 'FT Llama-3.1-8B-Instruct (error type)': 'FT Llama 3.1-8B (error type)', 'Qwen 3.5-397B-A17B': 'Qwen 3.5 397B', 'Qwen 3-235B-Instruct': 'Qwen 3 235B', 'Llama 3.3-70B-Instruct': 'Llama 3.3-70B', 'Llama 3.1-8B-Instruct': 'Llama 3.1-8B' };
  const mount = (board) => {
    const modes = board.querySelector('.modes'), theirs = [...modes.children], formats = [...board.querySelector('.toolbar .switch').children];
    const mine = document.createElement('button'); mine.type = 'button'; mine.textContent = 'Bar chart'; modes.prepend(mine);
    const view = document.createElement('div'); view.className = 'cols';
    view.innerHTML = `<div class="colsTop"><div class="colsPick" role="group" aria-label="Capability">${SDA.keys.map((k, i) => `<button type="button" data-k="${i}">${k}</button>`).join('')}</div>
      <p class="colsKey">${Object.entries(SDA.groups).map(([g, n]) => `<span><i class="${g}"></i>${n}</span>`).join('')}</p></div>
      <div class="colsPlot"><div class="colsGrid" aria-hidden="true">${[100, 75, 50, 25, 0].map((t) => `<span style="--at:${t}">${t}%</span>`).join('')}</div>
      <ol>${SDA.models.map(([n, g]) => `<li tabindex="0" class="${g}"><div><i></i><b></b></div><span>${(SHORT[n] || n).replace(/\S+-\S+/g, '<nobr>$&</nobr>')}</span></li>`).join('')}</ol><div class="colsTip" role="status" hidden></div></div>`;
    board.append(view);
    const items = [...view.querySelectorAll('li')], tip = view.querySelector('.colsTip'), picks = [...view.querySelectorAll('.colsPick button')], plot = view.querySelector('.colsPlot');
    let key = 0;
    const mcq = () => formats[1].getAttribute('aria-pressed') === 'true';
    const render = () => {
      const f = mcq() ? 3 : 2, order = SDA.models.map((m, i) => i).sort((a, b) => SDA.models[b][f][key] - SDA.models[a][f][key]);
      order.forEach((m, place) => {
        const li = items[m], v = SDA.models[m][f][key];
        li.style.setProperty('--place', place); li.style.setProperty('--v', v); li.classList.toggle('first', v === SDA.models[order[0]][f][key]);
        li.querySelector('b').textContent = v.toFixed(2); li.setAttribute('aria-label', `${place + 1}. ${SDA.models[m][0]}, ${SDA.keys[key]} ${v.toFixed(2)}%`);
      });
      const focus = document.activeElement; order.forEach((m) => items[m].parentNode.append(items[m])); if (items.includes(focus)) focus.focus({ preventScroll: true });
      picks.forEach((b, i) => b.setAttribute('aria-pressed', i === key)); tip.hidden = true;
    };
    const show = (li) => {
      const m = SDA.models[items.indexOf(li)], s = m[mcq() ? 3 : 2];
      tip.innerHTML = `<b>${m[0]}</b><small>${SDA.groups[m[1]]} · ${mcq() ? 'Multiple choice' : 'Open-ended'}</small>${SDA.keys.map((k, i) => `<div${i === key ? ' class="on"' : ''}><span>${k}</span><em><i style="width:${s[i]}%"></i></em><span>${s[i].toFixed(2)}%</span></div>`).join('')}`;
      tip.hidden = false;
      const a = li.getBoundingClientRect(), p = plot.getBoundingClientRect(), w = tip.offsetWidth, narrow = p.width < 700;
      const right = a.right - p.left + 8, x = narrow ? (p.width - w) / 2 : right + w > p.width ? a.left - p.left - w - 8 : right;
      const below = a.bottom - p.top + 6;
      tip.style.transform = `translate(${x}px,${narrow ? (below + tip.offsetHeight > p.height ? a.top - p.top - tip.offsetHeight - 6 : below) : 8}px)`;
    };
    items.forEach((li) => { li.addEventListener('pointerenter', () => show(li)); li.addEventListener('focus', () => show(li)); li.addEventListener('blur', () => { tip.hidden = true; }); });
    plot.addEventListener('pointerleave', () => { tip.hidden = true; });
    view.addEventListener('keydown', (e) => { if (e.key === 'Escape') tip.hidden = true; });
    picks.forEach((b, i) => b.addEventListener('click', () => { key = i; render(); }));
    const mode = (on) => { board.classList.toggle('charting', on === mine); [mine, ...theirs].forEach((b) => b.setAttribute('aria-pressed', b === on)); };
    mine.addEventListener('click', () => mode(mine));
    theirs.forEach((b) => b.addEventListener('click', () => requestAnimationFrame(() => mode(b))));
    new MutationObserver(render).observe(formats[1], { attributes: true, attributeFilter: ['aria-pressed'] });
    render(); mode(mine);
    // columns grow once, when the chart first comes into view
    view.classList.add('wait');
    const seen = new IntersectionObserver(([e]) => { if (e.isIntersecting) { view.classList.remove('wait'); seen.disconnect(); } }, { threshold: .3 }); seen.observe(plot);
  };
  // wait until React has taken over the server-rendered markup; adding nodes earlier would break hydration
  const ready = () => { const b = document.querySelector('.scoreboard'); b && Object.keys(b).some((k) => k.startsWith('__reactFiber')) ? mount(b) : setTimeout(ready, 60); };
  ready();
})();
