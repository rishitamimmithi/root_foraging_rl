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
        ray_length: 6, include_position: false,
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

  // ---------------- policies ----------------
  const ACT_DIR = [[FORWARD, 0], [LEFT, 1], [RIGHT, 7]];
  const freeMoves = o => ACT_DIR.filter(([a, j]) => o[17 + j] < 0.5).map(([a]) => a);
  const dirOf = a => (a === FORWARD ? 0 : a === LEFT ? 1 : 7);

  class PPOPolicy {
    constructor(w) { this.w = w; this.name = "ppo"; }
    reset() {}
    logits(o) {
      let h = Array.from(o, v => +v);
      for (const L of this.w.layers) {
        const out = new Array(L.b.length);
        for (let i = 0; i < L.b.length; i++) {
          let s = L.b[i]; const row = L.W[i];
          for (let k = 0; k < h.length; k++) s += row[k] * h[k];
          out[i] = Math.tanh(s);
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
      this.lastProbs = softmax(z);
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

  const api = { Env, RNG, PPOPolicy, RandomPolicy, GradientPolicy, LocalMVTPolicy, HEADINGS, STOP };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.RootSim = api;
})(this);
