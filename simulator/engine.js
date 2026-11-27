// Root-foraging environment v3 + policies, ported 1:1 from rootenv/core.py, baselines.py, np_policy.py
(function (root) {
  "use strict";
  const HEADINGS = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]];
  const FORWARD = 0, LEFT = 1, RIGHT = 2, STOP = 3;
  const CLASSIC = [[15, 15, 8, 0.8, 8.0], [35, 20, 6, 1.0, 10.0], [25, 40, 7, 0.7, 7.0]];
  const f32 = Math.fround;

  // small seedable RNG (mulberry32)
  function RNG(seed) {
    let a = (seed >>> 0) || 1;
    this.next = function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    this.int = (lo, hi) => lo + Math.floor(this.next() * (hi - lo)); // [lo, hi)
    this.uniform = (lo, hi) => lo + this.next() * (hi - lo);
  }

  class Env {
    constructor(cfg) {
      this.cfg = Object.assign({
        size: 60, horizon: 300, background: 0.05, uptake_rate: 1.0, growth_cost: 0.1,
        resource_mult: 1.0, layout: "lattice", lattice_gap: 8, lattice_radius: 4,
        lattice_strength: 0.8, lattice_resource: 8.0, lattice_jitter: true, n_patches: 4,
        rand_radius: [3, 6], rand_strength: [0.5, 1.0], rand_resource: [5.0, 11.0], rand_min_gap: 3,
        ray_length: 6, include_position: false, regen_rate: 0.0,
        env_type: "single", max_tips: 6, branch_cost: 0.2,
      }, cfg);
      this.obsDim = 29 + (this.cfg.include_position ? 2 : 0);
    }

    generateLayout(rng) {
      const c = this.cfg;
      if (c.layout === "classic") return CLASSIC.map(p => p.slice());
      if (c.layout === "lattice") {
        const r = c.lattice_radius, spacing = 2 * r + 1 + c.lattice_gap;
        const off = c.lattice_jitter ? [rng.int(0, spacing), rng.int(0, spacing)] : [r, r];
        const ps = [];
        for (let x = off[0] - spacing; x < c.size + spacing; x += spacing)
          for (let y = off[1] - spacing; y < c.size + spacing; y += spacing)
            if (x >= 0 && x < c.size && y >= 0 && y < c.size) ps.push([x, y, r, c.lattice_strength, c.lattice_resource]);
        return ps;
      }
      // random
      const ps = [];
      let tries = 0;
      while (ps.length < c.n_patches && tries < 5000) {
        tries++;
        const r = rng.int(c.rand_radius[0], c.rand_radius[1] + 1);
        const x = rng.int(r, c.size - r), y = rng.int(r, c.size - r);
        const ok = ps.every(p => Math.hypot(x - p[0], y - p[1]) >= r + p[2] + c.rand_min_gap);
        if (ok) ps.push([x, y, r, rng.uniform(...c.rand_strength), rng.uniform(...c.rand_resource)]);
      }
      return ps;
    }

    reset(seed, layout, start) {
      const c = this.cfg, n = c.size;
      const rng = new RNG(seed);
      const patches = layout || this.generateLayout(rng);
      this.patches = patches;
      this.pid = new Int16Array(n * n).fill(-1);
      patches.forEach((p, k) => {
        const [cx, cy, r] = p;
        for (let x = Math.max(0, cx - r); x <= Math.min(n - 1, cx + r); x++)
          for (let y = Math.max(0, cy - r); y <= Math.min(n - 1, cy + r); y++)
            if ((x - cx) ** 2 + (y - cy) ** 2 <= r * r && this.pid[x * n + y] < 0) this.pid[x * n + y] = k;
      });
      this.s0 = patches.map(p => p[3]);
      this.R0 = patches.map(p => p[4] * c.resource_mult);
      this.R = this.R0.slice();
      this.occ = new Uint8Array(n * n);
      let x, y, h;
      if (start) { [x, y, h] = start; }
      else {
        for (let i = 0; i < 10000; i++) {
          x = rng.int(2, n - 2); y = rng.int(2, n - 2);
          if (this.pid[x * n + y] < 0) break;
        }
        h = rng.int(0, 8);
      }
      this.x = x; this.y = y; this.h = h;
      this.occ[x * n + y] = 1;
      this.path = [[x, y]];
      this.t = 0; this.lastUptake = 0; this.totalUptake = 0; this.totalCost = 0; this.totalReward = 0;
      this.nGrowth = 0; this.done = false; this.stopped = false;
      return this.observe();
    }

    regen() {
      const r = this.cfg.regen_rate;
      if (r > 0) for (let k = 0; k < this.R.length; k++) this.R[k] += r * (this.R0[k] - this.R[k]);
    }

    strength(k) {
      const b = this.cfg.background;
      if (this.R0[k] <= 0) return b;
      return b + (this.s0[k] - b) * Math.max(this.R[k], 0) / this.R0[k];
    }
    conc(x, y) {
      const n = this.cfg.size;
      if (x < 0 || x >= n || y < 0 || y >= n) return 0;
      const k = this.pid[x * n + y];
      return k < 0 ? this.cfg.background : this.strength(k);
    }
    blocked(x, y) {
      const n = this.cfg.size;
      return x < 0 || x >= n || y < 0 || y >= n || this.occ[x * n + y] === 1;
    }
    patchAt(x, y) { return this.pid[x * this.cfg.size + y]; }

    step(a) {
      const c = this.cfg;
      this.t += 1;
      let uptake = 0, cost = 0, gain = 0, valid = false, entered = -1, terminated = false;
      if (a === STOP) { terminated = true; valid = true; this.stopped = true; }
      else {
        if (a === LEFT) this.h = (this.h + 1) % 8;
        else if (a === RIGHT) this.h = (this.h + 7) % 8;
        const [dx, dy] = HEADINGS[this.h];
        const nx = this.x + dx, ny = this.y + dy;
        if (!this.blocked(nx, ny)) {
          valid = true;
          this.x = nx; this.y = ny;
          this.occ[nx * c.size + ny] = 1;
          this.path.push([nx, ny]);
          cost = c.growth_cost;
          const k = this.patchAt(nx, ny);
          entered = k;
          if (k >= 0) {
            const s = this.strength(k);
            uptake = c.uptake_rate * s;
            gain = c.uptake_rate * (s - c.background);
            this.R[k] = Math.max(this.R[k] - gain, 0);
          } else uptake = c.uptake_rate * c.background;
          this.nGrowth += 1;
        }
      }
      this.regen();
      const reward = uptake - cost;
      this.lastUptake = uptake;
      this.totalUptake += uptake; this.totalCost += cost; this.totalReward += reward;
      const truncated = this.t >= c.horizon && !terminated;
      this.done = terminated || truncated;
      return { obs: this.observe(), reward, done: this.done, valid, uptake, cost, gain,
               patch: valid && a !== STOP ? entered : this.patchAt(this.x, this.y), action: a };
    }

    observe() {
      const c = this.cfg, o = new Float32Array(this.obsDim);
      o[0] = f32(this.conc(this.x, this.y));
      for (let j = 0; j < 8; j++) {
        const d = HEADINGS[(this.h + j) % 8];
        const nx = this.x + d[0], ny = this.y + d[1];
        o[1 + j] = this.conc(nx, ny);
        o[17 + j] = this.blocked(nx, ny) ? 1 : 0;
        let best = 0;
        for (let L = 1; L <= c.ray_length; L++) best = Math.max(best, this.conc(this.x + d[0] * L, this.y + d[1] * L));
        o[9 + j] = best;
      }
      const ang = this.h * Math.PI / 4;
      o[25] = Math.cos(ang); o[26] = Math.sin(ang);
      o[27] = this.lastUptake;
      o[28] = 1 - this.t / c.horizon;
      if (c.include_position) { o[29] = this.x / (c.size - 1); o[30] = this.y / (c.size - 1); }
      return o;
    }
  }


  // ======================================================= branching roots (rootenv/extended.py)
  class BranchingEnv extends Env {
    constructor(cfg) { super(cfg); this.obsDim = 31 + (this.cfg.include_position ? 2 : 0); this.nActions = 6; }
    reset(seed, layout, start) {
      this._ready = false;
      super.reset(seed, layout, start);
      this._ready = true;
      this.tips = [{ x: this.x, y: this.y, h: this.h, alive: true, last: 0, parent: -1, path: [[this.x, this.y]], born: 0 }];
      this.active = 0; this.branches = [];
      return this.obsFor(0);
    }
    nAlive() { return this.tips.filter(t => t.alive).length; }
    load(i) { const t = this.tips[i]; this.x = t.x; this.y = t.y; this.h = t.h; this.lastUptake = t.last; }
    obsFor(i) {
      this.load(i);
      const base = Env.prototype.observe.call(this);
      const o = new Float32Array(this.obsDim);
      for (let k = 0; k < 29; k++) o[k] = base[k];
      o[29] = this.nAlive() / this.cfg.max_tips;
      o[30] = this.nAlive() < this.cfg.max_tips ? 1 : 0;
      if (this.cfg.include_position) { o[31] = base[29]; o[32] = base[30]; }
      return o;
    }
    observe() { return this._ready ? this.obsFor(this.active) : new Float32Array(this.obsDim); }
    growInto(tp, nx, ny) {
      const c = this.cfg, n = c.size;
      tp.x = nx; tp.y = ny; tp.path.push([nx, ny]);
      this.occ[nx * n + ny] = 1; this.path.push([nx, ny]);
      const k = this.pid[nx * n + ny];
      let uptake, gain = 0;
      if (k >= 0) { const s = this.strength(k); uptake = c.uptake_rate * s; gain = c.uptake_rate * (s - c.background); this.R[k] = Math.max(this.R[k] - gain, 0); }
      else uptake = c.uptake_rate * c.background;
      this.nGrowth += 1;
      return [uptake, gain, k];
    }
    step(a) {
      const c = this.cfg; this.t += 1;
      const i = this.active, tp = this.tips[i];
      let uptake = 0, cost = 0, gain = 0, valid = false, event = "", patch = this.patchAt(tp.x, tp.y), acted = i;
      if (a === S_STOP) { tp.alive = false; valid = true; event = "stop"; }
      else if (a === 4 || a === 5) {
        if (this.nAlive() < c.max_tips) {
          const hd = ((tp.h + (a === 4 ? 2 : -2)) % 8 + 8) % 8, [dx, dy] = HEADINGS[hd];
          const nx = tp.x + dx, ny = tp.y + dy;
          if (!this.blocked(nx, ny)) {
            const bp = this.patchAt(tp.x, tp.y);
            const nt = { x: tp.x, y: tp.y, h: hd, alive: true, last: 0, parent: i, path: [[tp.x, tp.y]], born: this.t };
            this.tips.push(nt);
            [uptake, gain, patch] = this.growInto(nt, nx, ny);
            nt.last = uptake; cost = c.growth_cost + c.branch_cost; valid = true; event = "branch";
            acted = this.tips.length - 1; this.branches.push({ t: this.t, x: tp.x, y: tp.y, patch: bp, inPatch: patch >= 0 });
          }
        }
      } else {
        if (a === 1) tp.h = (tp.h + 1) % 8; else if (a === 2) tp.h = (tp.h + 7) % 8;
        const [dx, dy] = HEADINGS[tp.h], nx = tp.x + dx, ny = tp.y + dy;
        if (!this.blocked(nx, ny)) { [uptake, gain, patch] = this.growInto(tp, nx, ny); cost = c.growth_cost; valid = true; event = "grow"; tp.last = uptake; }
      }
      this.regen();
      const reward = uptake - cost;
      this.totalUptake += uptake; this.totalCost += cost; this.totalReward += reward;
      const terminated = this.nAlive() === 0, truncated = this.t >= c.horizon && !terminated;
      this.done = terminated || truncated; this.stopped = terminated;
      if (!terminated) { const n = this.tips.length; for (let k = 1; k <= n; k++) { const j = (i + k) % n; if (this.tips[j].alive) { this.active = j; break; } } }
      const t = this.tips[acted]; this.x = t.x; this.y = t.y;
      const obs = terminated ? new Float32Array(this.obsDim) : this.obsFor(this.active);
      return { obs, reward, done: this.done, valid, uptake, cost, gain, patch, action: a, tip: acted, event, grew: event === "grow" || event === "branch" };
    }
  }

  // ================================================================== 3D soil (rootenv/extended.py)
  const DIRS3 = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
  const cross = (u, h) => [u[1] * h[2] - u[2] * h[1], u[2] * h[0] - u[0] * h[2], u[0] * h[1] - u[1] * h[0]];
  const neg = v => v.map(x => -x), add = (a, b) => a.map((x, i) => x + b[i]);
  class Env3D {
    constructor(cfg) { this.cfg = Object.assign({ size: 26, horizon: 300, background: 0.05, uptake_rate: 1, growth_cost: 0.1, resource_mult: 1, lattice_gap: 6, lattice_radius: 3, lattice_strength: 0.8, lattice_resource: 8, lattice_jitter: true, ray_length: 6, regen_rate: 0 }, cfg); this.obsDim = 27; this.nActions = 6; this.is3d = true; }
    generateLayout(rng) {
      const c = this.cfg, r = c.lattice_radius, sp = 2 * r + 1 + c.lattice_gap;
      const off = c.lattice_jitter ? [rng.int(0, sp), rng.int(0, sp), rng.int(0, sp)] : [r, r, r];
      const ps = [];
      for (let x = off[0] - sp; x < c.size + sp; x += sp) for (let y = off[1] - sp; y < c.size + sp; y += sp) for (let z = off[2] - sp; z < c.size + sp; z += sp)
        if (x >= 0 && x < c.size && y >= 0 && y < c.size && z >= 0 && z < c.size) ps.push([x, y, z, r, c.lattice_strength, c.lattice_resource]);
      return ps;
    }
    idx(p) { const n = this.cfg.size; return (p[0] * n + p[1]) * n + p[2]; }
    inside(p) { const n = this.cfg.size; return p.every(v => v >= 0 && v < n); }
    reset(seed, layout, start) {
      const c = this.cfg, n = c.size, rng = new RNG(seed);
      const patches = layout || this.generateLayout(rng);
      this.patches = patches;
      this.pid = new Int16Array(n * n * n).fill(-1);
      patches.forEach((p, k) => {
        const [cx, cy, cz, r] = p;
        for (let x = Math.max(0, cx - r); x <= Math.min(n - 1, cx + r); x++)
          for (let y = Math.max(0, cy - r); y <= Math.min(n - 1, cy + r); y++)
            for (let z = Math.max(0, cz - r); z <= Math.min(n - 1, cz + r); z++)
              if ((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 <= r * r && this.pid[this.idx([x, y, z])] < 0) this.pid[this.idx([x, y, z])] = k;
      });
      this.s0 = patches.map(p => p[4]); this.R0 = patches.map(p => p[5] * c.resource_mult); this.R = this.R0.slice();
      this.occ = new Uint8Array(n * n * n);
      let pos, hi, ui;
      if (start) { pos = start.slice(0, 3); hi = start[3]; ui = start[4]; }
      else {
        for (let i = 0; i < 10000; i++) { pos = [rng.int(2, n - 2), rng.int(2, n - 2), rng.int(2, n - 2)]; if (this.pid[this.idx(pos)] < 0) break; }
        hi = rng.int(0, 6); const perp = [0, 1, 2, 3, 4, 5].filter(j => DIRS3[j].every((v, q) => v * DIRS3[hi][q] === 0)); ui = perp[rng.int(0, perp.length)];
      }
      this.pos = pos; this.h = DIRS3[hi].slice(); this.u = DIRS3[ui].slice();
      this.occ[this.idx(pos)] = 1; this.path = [pos.slice()];
      this.t = 0; this.lastUptake = 0; this.totalUptake = 0; this.totalCost = 0; this.totalReward = 0; this.nGrowth = 0; this.done = false; this.stopped = false;
      return this.observe();
    }
    strength(k) { const b = this.cfg.background; return this.R0[k] <= 0 ? b : b + (this.s0[k] - b) * Math.max(this.R[k], 0) / this.R0[k]; }
    conc(p) { if (!this.inside(p)) return 0; const k = this.pid[this.idx(p)]; return k < 0 ? this.cfg.background : this.strength(k); }
    blocked(p) { return !this.inside(p) || this.occ[this.idx(p)] === 1; }
    patchAtP(p) { return this.inside(p) ? this.pid[this.idx(p)] : -1; }
    patchAt() { return this.patchAtP(this.pos); }
    get x() { return this.pos[0]; } get y() { return this.pos[1]; }
    step(a) {
      const c = this.cfg; this.t += 1;
      let uptake = 0, cost = 0, gain = 0, valid = false, terminated = false, patch = this.patchAtP(this.pos);
      if (a === 5) { terminated = true; valid = true; this.stopped = true; }
      else {
        const left = cross(this.u, this.h);
        if (a === 1) this.h = left; else if (a === 2) this.h = neg(left);
        else if (a === 3) { const h = this.h; this.h = this.u.slice(); this.u = neg(h); }
        else if (a === 4) { const h = this.h; this.h = neg(this.u); this.u = h.slice(); }
        const nx = add(this.pos, this.h);
        if (!this.blocked(nx)) {
          valid = true; this.pos = nx; this.occ[this.idx(nx)] = 1; this.path.push(nx.slice()); cost = c.growth_cost;
          const k = this.pid[this.idx(nx)]; patch = k;
          if (k >= 0) { const s = this.strength(k); uptake = c.uptake_rate * s; gain = c.uptake_rate * (s - c.background); this.R[k] = Math.max(this.R[k] - gain, 0); }
          else uptake = c.uptake_rate * c.background;
          this.nGrowth += 1;
        }
      }
      if (c.regen_rate > 0) for (let k = 0; k < this.R.length; k++) this.R[k] += c.regen_rate * (this.R0[k] - this.R[k]);
      const reward = uptake - cost;
      this.lastUptake = uptake; this.totalUptake += uptake; this.totalCost += cost; this.totalReward += reward;
      const truncated = this.t >= c.horizon && !terminated; this.done = terminated || truncated;
      return { obs: this.observe(), reward, done: this.done, valid, uptake, cost, gain, patch, action: a, grew: valid && a !== 5 };
    }
    observe() {
      const c = this.cfg, o = new Float32Array(27);
      o[0] = this.conc(this.pos);
      const left = cross(this.u, this.h), ego = [this.h, left, neg(left), this.u, neg(this.u), neg(this.h)];
      ego.forEach((d, j) => {
        const nb = add(this.pos, d);
        o[1 + j] = this.conc(nb); o[13 + j] = this.blocked(nb) ? 1 : 0;
        let best = 0; for (let L = 1; L <= c.ray_length; L++) best = Math.max(best, this.conc(this.pos.map((v, q) => v + d[q] * L)));
        o[7 + j] = best;
      });
      o[19] = this.h[0]; o[20] = this.h[1]; o[21] = this.h[2]; o[22] = this.u[0]; o[23] = this.u[1]; o[24] = this.u[2];
      o[25] = this.lastUptake; o[26] = 1 - this.t / c.horizon;
      return o;
    }
  }
  const S_STOP = 3;
  function makeEnv(cfg) {
    const t = (cfg && cfg.env_type) || "single";
    return t === "branching" ? new BranchingEnv(cfg) : t === "3d" ? new Env3D(cfg) : new Env(cfg);
  }

  // ---------------- policies ----------------
  const ACT_DIR = [[FORWARD, 0], [LEFT, 1], [RIGHT, 7]];
  const freeMoves = o => ACT_DIR.filter(([a, j]) => o[17 + j] < 0.5).map(([a]) => a);
  const dirOf = a => (a === FORWARD ? 0 : a === LEFT ? 1 : 7);

  class PPOPolicy {
    constructor(w) { this.w = w; this.name = "ppo"; }
    reset() {}
    logits(o) {
      let h = Array.from(o, v => +v);
      const relu = this.w.act === "relu";
      for (const L of this.w.layers) {
        const out = new Array(L.b.length);
        for (let i = 0; i < L.b.length; i++) {
          let s = L.b[i]; const row = L.W[i];
          for (let k = 0; k < h.length; k++) s += row[k] * h[k];
          out[i] = relu ? Math.max(0, s) : Math.tanh(s);
        }
        h = out;
      }
      const W = this.w.out.W, b = this.w.out.b, z = new Array(b.length);
      for (let i = 0; i < b.length; i++) { let s = b[i]; for (let k = 0; k < h.length; k++) s += W[i][k] * h[k]; z[i] = s; }
      return z;
    }
    act(o) {
      const z = this.logits(o);
      let best = 0;
      for (let i = 1; i < z.length; i++) if (z[i] > z[best]) best = i;
      this.lastProbs = this.w.act === "relu" ? null : softmax(z);
      this.lastQ = this.w.act === "relu" ? z : null;
      return best;
    }
  }
  function softmax(z) {
    const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0);
    return e.map(v => v / s);
  }

  class RandomPolicy {
    constructor(seed) { this.rng = new RNG(seed || 1); this.name = "random"; }
    reset() {}
    act() { return this.rng.int(0, 4); }
  }

  class GradientPolicy {
    constructor(seed) { this.rng = new RNG(seed || 1); this.name = "gradient"; }
    reset() {}
    act(o) {
      const free = freeMoves(o);
      if (!free.length) return LEFT;
      const near = free.map(a => o[1 + dirOf(a)]);
      const best = Math.max(...near), lo = Math.min(...near);
      let cands;
      if (best > o[0] + 1e-9 || best > lo + 1e-9) cands = free.filter((a, i) => near[i] >= best - 1e-9);
      else {
        const ray = free.map(a => o[9 + dirOf(a)]), rb = Math.max(...ray);
        cands = free.filter((a, i) => ray[i] >= rb - 1e-9);
      }
      if (cands.includes(FORWARD)) return FORWARD;
      return cands[this.rng.int(0, cands.length)];
    }
  }

  class LocalMVTPolicy {
    constructor(theta, b, alpha, stopFrac, seed) {
      Object.assign(this, { theta, b, alpha, stopFrac, eps: 0.02, name: "local_mvt" });
      this.rng = new RNG(seed || 1); this.reset();
    }
    reset() { this.mode = "travel"; this.leave = this.b; }
    act(o) {
      const free = freeMoves(o), tip = o[0], gainLast = o[27] - this.alpha * this.b;
      const inPatch = tip > this.b + 1e-9;
      if (this.mode === "exploit") {
        if (!inPatch || gainLast < this.theta) { this.mode = "travel"; this.leave = Math.max(tip, this.b); }
      } else if (inPatch && tip > this.leave + this.eps) this.mode = "exploit";
      if (this.mode === "travel" && o[28] < this.stopFrac) return STOP;
      if (!free.length) return LEFT;
      const near = a => o[1 + dirOf(a)], ray = a => o[9 + dirOf(a)];
      if (this.mode === "exploit") {
        const best = Math.max(...free.map(near));
        if (best > this.b + 1e-9) {
          const c = free.filter(a => near(a) >= best - 1e-9);
          return c.includes(FORWARD) ? FORWARD : c[this.rng.int(0, c.length)];
        }
        return free.includes(LEFT) ? LEFT : free.includes(RIGHT) ? RIGHT : FORWARD;
      }
      const target = this.leave + this.eps;
      const goodNear = free.filter(a => near(a) > target);
      if (goodNear.length) return goodNear.includes(FORWARD) ? FORWARD : goodNear[0];
      const goodRay = free.filter(a => ray(a) > target);
      if (goodRay.length) {
        const best = Math.max(...goodRay.map(ray));
        const c = goodRay.filter(a => ray(a) >= best - 1e-9);
        return c.includes(FORWARD) ? FORWARD : c[0];
      }
      return free.includes(FORWARD) ? FORWARD : free[0];
    }
  }

  const api = { Env, BranchingEnv, Env3D, makeEnv, RNG, PPOPolicy, RandomPolicy, GradientPolicy, LocalMVTPolicy, HEADINGS, STOP, DIRS3 };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.RootSim = api;
})(this);
