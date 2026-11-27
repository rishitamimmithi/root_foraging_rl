// Check the JS environment + PPO reproduce the Python reference episodes exactly.
const fs = require("fs");
const S = require("./engine.js");
const data = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
let allOk = true;
for (const ref of data.reference) {
  const cond = data.conditions.find(c => c.key === ref.key);
  const env = S.makeEnv(cond.cfg);
  const pol = new S.PPOPolicy(cond.models["0"]);
  const is3d = (cond.cfg.env_type === "3d");
  const lay = ref.patches.map(p => is3d ? [p[0] | 0, p[1] | 0, p[2] | 0, p[3] | 0, p[4], p[5]] : [p[0] | 0, p[1] | 0, p[2] | 0, p[3], p[4]]);
  let o = env.reset(1, lay, ref.start);
  const acts = [], rews = [];
  while (!env.done) {
    const a = pol.act(o);
    const r = env.step(a);
    acts.push(a); rews.push(r.reward); o = r.obs;
  }
  const sameActs = acts.length === ref.actions.length && acts.every((a, i) => a === ref.actions[i]);
  const maxErr = Math.max(...rews.map((r, i) => Math.abs(r - (ref.rewards[i] ?? NaN))));
  const ok = sameActs && maxErr < 1e-6;
  allOk = allOk && ok;
  console.log(`${ok ? "OK  " : "FAIL"} ${ref.key.padEnd(18)} steps ${acts.length}/${ref.actions.length} ` +
              `total ${rews.reduce((a, b) => a + b, 0).toFixed(3)} vs ${ref.rewards.reduce((a, b) => a + b, 0).toFixed(3)} maxErr ${maxErr.toExponential(1)}`);
}
process.exit(allOk ? 0 : 1);
