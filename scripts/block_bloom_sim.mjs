#!/usr/bin/env node
/*
 * Block Bloom survival sim: builds the game with the kit inlined, then plays
 * seeded classic games in headless chromium with a simple greedy bot driven
 * through window.__bloom. The bot places the piece and position that clears
 * the most lines, preferring placements that leave the rest of the deal
 * completable (checked with the game's own placeableAll), else the first fit;
 * the hold slot joins the search and a lone stuck piece can be parked on an
 * empty hold to draw a fresh deal. It never uses power-ups or undo.
 *
 *   PLAYWRIGHT_MODULE=/path/to/node_modules/playwright \
 *     node scripts/block_bloom_sim.mjs [--games 30] [--cap 400] [--seed 1] [--out dir]
 *
 * Prints one JSON object: { games, ended, over, stuck, unfinished,
 * min_moves, median_moves, max_moves, median_score, all_median_moves,
 * all_max_moves }. Moves and score stats cover the games that ended; the
 * all_ stats cover every game, with the cap standing in for unfinished ones.
 */
import { createRequire } from "node:module";
import { execFileSync } from "node:child_process";
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, "..");
const args = process.argv.slice(2);
const flag = (key, fallback) => {
  const i = args.indexOf(key);
  return i >= 0 ? args[i + 1] : fallback;
};
const games = Number(flag("--games", "30"));
const cap = Number(flag("--cap", "400"));
const seed0 = Number(flag("--seed", "1"));
const outDir = path.resolve(flag("--out", "") || path.join(repo, ".tmp", "block-bloom-sim"));
fs.mkdirSync(outDir, { recursive: true });

const built = path.join(outDir, "game.html");
execFileSync("python3", [path.join(repo, "arcade", "family.py"), "build", "block-bloom", built], { stdio: "inherit" });
const html = fs.readFileSync(built, "utf8");

const server = http.createServer((req, res) => {
  res.setHeader("Cache-Control", "no-store");
  res.end(req.url.startsWith("/game.html") ? html : "not found");
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const base = `http://127.0.0.1:${server.address().port}`;

const browser = await chromium.launch();
const page = await browser.newPage();
const errors = [];
page.on("console", (m) => {
  if (m.type() === "error") errors.push(`console: ${m.text()}`);
});
page.on("pageerror", (e) => errors.push(`pageerror: ${e.message}`));
await page.goto(`${base}/game.html`);
await page.waitForFunction(() => window.__bloom && window.__familyKit, null, { timeout: 10000 });
await page.waitForTimeout(300);

// One seeded game, played to the end or to the placement cap. Runs wholly
// inside the page: the bot only reads __bloom state and calls place/hold.
async function playOne(seed) {
  return page.evaluate(({ seed, cap }) => {
    localStorage.clear();
    const B = window.__bloom;
    const N = 8;
    function fullLines(board) {
      const rows = [];
      const cols = [];
      for (let i = 0; i < N; i++) {
        let row = true;
        let col = true;
        for (let j = 0; j < N; j++) {
          if (!board[i * N + j]) row = false;
          if (!board[j * N + i]) col = false;
        }
        if (row) rows.push(i);
        if (col) cols.push(i);
      }
      return { rows, cols };
    }
    // Place and clear, like the game does, so completability checks see the
    // board the game would see.
    function placeSim(board, cells, r, c) {
      const next = board.slice();
      for (const [dr, dc] of cells) next[(r + dr) * N + (c + dc)] = 1;
      const { rows, cols } = fullLines(next);
      for (const rr of rows) for (let j = 0; j < N; j++) next[rr * N + j] = 0;
      for (const cc of cols) for (let j = 0; j < N; j++) next[j * N + cc] = 0;
      return { board: next, lines: rows.length + cols.length };
    }
    // The extended hook pins the seed; the older hook gets the classic seed
    // pinned through the two Math sources newGame reads.
    if (typeof B.newClassic === "function") {
      B.newClassic(seed);
    } else {
      const d = Date.now;
      const m = Math.random;
      Date.now = () => seed * 2654435761;
      Math.random = () => (seed % 97) / 97;
      try {
        window.__familyKit.start();
      } finally {
        Date.now = d;
        Math.random = m;
      }
    }
    const isOver = () => (B.over !== undefined ? !!B.over : !!(B.state && B.state.over));
    const canHold = typeof B.hold === "function";
    let placements = 0;
    let end = null; // "over" | "stuck"
    while (placements < cap) {
      if (isOver()) {
        end = "over";
        break;
      }
      const g = B.state;
      // Greedy with a feasibility filter: among every fitting placement of
      // the tray and hold pieces, prefer the one that clears the most lines
      // and still leaves the rest of the deal completable; else the first
      // fit. On guaranteed deals this plays them through to the end.
      const held = g.hold;
      let bestFit = null;
      let bestAny = null;
      for (let slot = 0; slot < 4; slot++) {
        const p = slot === 3 ? held : g.tray[slot];
        if (!p) continue;
        for (let r = 0; r < N; r++) {
          for (let c = 0; c < N; c++) {
            if (!B.fits(p.cells, r, c)) continue;
            const sim = placeSim(g.board, p.cells, r, c);
            const rest = [];
            for (let s = 0; s < 3; s++) if (s !== slot && g.tray[s]) rest.push(g.tray[s]);
            if (slot !== 3 && held) rest.push(held);
            const completable = rest.length === 0 || B.placeableAll(sim.board, rest);
            const cand = { slot, r, c, lines: sim.lines };
            if (!bestAny || cand.lines > bestAny.lines) bestAny = cand;
            if (completable && (!bestFit || cand.lines > bestFit.lines)) bestFit = cand;
          }
        }
      }
      const best = bestFit || bestAny;
      if (best) {
        if (!B.place(best.slot, best.r, best.c)) {
          end = "place-refused";
          break;
        }
        placements += 1;
        continue;
      }
      // Nothing fits anywhere. Hold ladder: park a lone stuck piece on an
      // empty hold, which draws a fresh deal; otherwise the bot is out of
      // moves.
      const h = g.hold;
      const remaining = g.tray.filter(Boolean);
      if (canHold && !h && remaining.length === 1) {
        B.hold(g.tray.findIndex((q) => q));
        continue;
      }
      // No move the bot can make. With no power-ups and no undo left the game
      // finishes itself through checkStuck(); otherwise it sits waiting for a
      // rescue the bot will not use.
      const now = B.state;
      const rescued = now.powers.rotate > 0 || now.powers.bomb > 0 || now.powers.shuffle > 0 || !!(now.undo && !now.undoUsed);
      end = rescued ? "stuck" : "over";
      break;
    }
    const gEnd = B.state;
    return { seed, end, placements, score: window.__familyKit.score, lines: gEnd ? gEnd.lines : 0 };
  }, { seed, cap });
}

// A doomed game ends through checkStuck() about a second later, once frames
// run again; wait for that before the next start so the pending finish cannot
// land on the next game.
async function awaitOver(timeoutMs) {
  await page
    .waitForFunction(() => {
      const s = window.__bloom.state;
      return !!(s && s.over);
    }, null, { timeout: timeoutMs })
    .catch(() => errors.push(`game ${results.length + 1} never signalled over`));
}

const results = [];
for (let i = 0; i < games; i++) {
  const seed = seed0 + i;
  const res = await playOne(seed);
  results.push(res);
  if (res.end === "over" && !(await page.evaluate(() => !!(window.__bloom.state && window.__bloom.state.over)))) {
    await awaitOver(5000);
  }
}
await browser.close();
server.close();

const ended = results.filter((r) => r.end === "over" || r.end === "stuck");
const moves = ended.map((r) => r.placements).sort((a, b) => a - b);
const scores = ended.map((r) => r.score).sort((a, b) => a - b);
const allMoves = results.map((r) => r.placements).sort((a, b) => a - b);
const median = (xs) => (xs.length ? xs[Math.floor(xs.length / 2)] : null);
const summary = {
  games: results.length,
  ended: ended.length,
  over: results.filter((r) => r.end === "over").length,
  stuck: results.filter((r) => r.end === "stuck").length,
  unfinished: results.filter((r) => !r.end).length,
  min_moves: moves.length ? moves[0] : null,
  median_moves: median(moves),
  max_moves: moves.length ? moves[moves.length - 1] : null,
  median_score: median(scores),
  all_median_moves: median(allMoves),
  all_max_moves: allMoves[allMoves.length - 1],
};
fs.writeFileSync(path.join(outDir, "summary.json"), JSON.stringify({ summary, results }, null, 2));
if (errors.length) summary.errors = errors;
console.log(JSON.stringify(summary, null, 2));
process.exit(errors.length ? 1 : 0);
