// Run with node --test books/megakernel/test-book.cjs. No GPU or network needed.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const dir = path.resolve(__dirname, '../../public/books/megakernel');
const read = file => fs.readFileSync(path.join(dir, file), 'utf8');
const m = vm.runInNewContext(read('moe-model.js') + '\nMegaMoEModel');
const context = { window: {} };
vm.runInNewContext(read('data/book_data.js'), context);
const data = context.window.MEGAKERNEL_BOOK_DATA;

test('Published chapter text, figure IDs, section anchors and offline assets', () => {
  const page = read('index.html');
  for (const [, file] of page.matchAll(/(?:href|src)="\.\/([^"?]+)/g)) {
    assert.ok(fs.statSync(path.join(dir, file)).isFile(), file);
  }
  const [intro, moe] = data.chapters;
  assert.match(intro.headings[10].text, /MegaMoE/);
  assert.match(moe.headings[6].text, /时间线/);
  assert.match(moe.headings[7].text, /性能分析/);
  for (const ch of data.chapters) {
    assert.equal(ch.markdown, fs.readFileSync(path.join(__dirname, 'textbook', ch.filename), 'utf8'));
    for (const [,id,n] of ch.markdown.matchAll(/\]\(#ch:([^@)]+)@sec-(\d+)\)/g)) {
      assert.ok(data.chapters.find(c => c.id === decodeURIComponent(id))?.headings[n]);
    }
    for (const [,lab] of ch.markdown.matchAll(/\]\(#lab:(\w+)\)/g)) {
      assert.ok(page.includes(`data-lab="${lab}"`));
    }
    for (const [,key] of ch.markdown.matchAll(/```figure\n([^\n]+)/g)) {
      assert.ok(read('app.js').includes(`"${key}"`), key);
    }
  }
});

test('512 tokens per rank in V4-Pro, including cross-rank and within-rank skew', () => {
  const s = m.simulate('pro', 512, 'even', 0, true);
  const c = s.cards[0];
  assert.deepEqual([s.height, s.a, s.b, c.blocks, c.l1, c.l2], [128, 24, 28, 48, 1152, 1344]);
  assert.deepEqual([c.waves1, c.waves2, c.warmup, s.sharedL1, s.sharedL2], [16, 19, 2, 96, 112]);
  assert.deepEqual([s.fixed, s.stage, s.stages], [34084, 25616, 7]);
  assert.deepEqual(Array.from(m.expertRows(193, 128)), [112, 81]);
  const hot = m.simulate('pro', 512, 'expert', 50, true).cards[0];
  const skew = m.simulate('pro', 512, 'rank', 50, true).cards[0];
  assert.deepEqual([hot.n, hot.blocks, skew.n, skew.blocks], [3072, 60, 13824, 144]);
  assert.equal(m.simulate('pro', 2, 'even', 0, true).cards[0].warmup, 3);
  assert.equal(m.simulate('pro', 16, 'even', 0, true).sharedL2, 28);
  assert.equal(m.simulate('flash', 512, 'even', 0, true).sharedL2, 64);
});

test('EP8 conserves all Top-6 rows and respects slot capacity, including empty ranks', () => {
  for (const key of ['pro', 'flash']) {
    for (const t of [1, 2, 16, 64, 128, 256, 512, 1024, 1536, 2048, 8192]) {
      for (const mode of ['even', 'rank', 'expert']) {
        for (let pct = 0; pct <= 100; pct += 5) {
          const s = m.simulate(key, t, mode, pct, false);
          assert.equal(s.cards.reduce((v, c) => v + c.n, 0), 8 * 6 * t);
          assert.equal(s.sharedL1 + s.sharedL2, 0);
          assert.ok(s.stages >= 2 && s.fixed + s.stages * s.stage <= 232448);
          for (const c of s.cards) {
            assert.ok(c.warmup <= c.waves1 && (c.blocks > 0 || !c.warmup));
            assert.equal(c.blocks, c.rows.reduce((v,n)=>v + Math.ceil(n / s.height),0));
            for (const n of new Set(c.rows)) {
              assert.ok(n <= t * 8);
              const chunks = m.expertRows(n, s.height);
              assert.equal(chunks.reduce((v, k)=>v+k,0), n);
              assert.ok(chunks.every(k=>k>0 && k<=s.height));
            }
          }
        }
      }
    }
  }
});

test('Chapter 1.8 table and interactive chart report the same PR #316 numbers', () => {
  const md = data.chapters[1].markdown;
  for (const [i,[n,us,ratio]] of m.models.pro.data.entries()) {
    const [t,flash,other] = m.models.flash.data[i];
    assert.equal(t,n);
    assert.ok(md.includes(`| ${n} | ${flash} μs | ${other.toFixed(2)}× | ${us} μs | ${ratio.toFixed(2)}× |`));
  }
});
