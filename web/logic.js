// Scoring in the browser: the same maths as pc_scraping/scoring.py, so moving a
// weight re-ranks every laptop at once. tests/test_webapp.py compares the two.
const Logic = (() => {
  const KEYS = ["Note_GPU", "Note_CPU", "Note_CPU_ST", "Note_RAM", "Note_Mem", "Note_Res", "Note_Screen", "Note_Eff", "Note_Battery"];

  const quantile = (sorted, p) => {
    const i = (sorted.length - 1) * p, lo = Math.floor(i), hi = Math.ceil(i);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo);
  };
  const median = (values) => quantile([...values].sort((a, b) => a - b), 0.5);

  function interp(x, xs, ys) {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
    let hi = 1;
    while (xs[hi] < x) hi++;
    return ys[hi - 1] + (ys[hi] - ys[hi - 1]) * (x - xs[hi - 1]) / (xs[hi] - xs[hi - 1]);
  }

  // What the market usually gives for a price: median score per price band, never decreasing.
  function marketCurve(prices, scores, bins = 20) {
    if (prices.length < 5) return { x: [0], y: [scores.length ? median(scores) : 0] };
    const sorted = [...prices].sort((a, b) => a - b);
    const edges = [...new Set(Array.from({ length: bins + 1 }, (_, i) => quantile(sorted, i / bins)))];
    const bands = Array.from({ length: Math.max(1, edges.length - 1) }, () => ({ p: [], s: [] }));
    prices.forEach((price, i) => {
      let b = 0;
      while (b < bands.length - 1 && price > edges[b + 1]) b++;
      bands[b].p.push(price);
      bands[b].s.push(scores[i]);
    });
    const x = [], y = [];
    for (const band of bands) {
      if (!band.p.length) continue;
      x.push(median(band.p));
      y.push(Math.max(median(band.s), y.length ? y[y.length - 1] : -Infinity));
    }
    return { x, y };
  }

  // Sets score, expected and value (all 0-1) on every laptop; returns the market curve.
  function rate(laptops, weights) {
    const total = weights.reduce((a, b) => a + b, 0);
    for (const l of laptops) l.score = total ? l.notes.reduce((sum, n, i) => sum + n * weights[i], 0) / total : 0;
    const curve = marketCurve(laptops.map((l) => l.price), laptops.map((l) => l.score));
    for (const l of laptops) l.value = l.score - interp(l.price, curve.x, curve.y);
    return curve;
  }

  return { KEYS, rate, marketCurve, interp };
})();
if (typeof module !== "undefined") module.exports = Logic;
