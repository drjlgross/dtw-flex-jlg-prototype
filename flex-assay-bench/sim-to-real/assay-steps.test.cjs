'use strict';
const {test} = require('node:test');
const assert = require('node:assert/strict');
const {annotate} = require('./assay-steps.js');
const runs = require('./twin-data.json').filter(r => Array.isArray(r.steps));
const byKey = key => runs.find(r => r.key === key);

function stroke(key, source, dest, op = 'dispense', well = null) {
  const r = byKey(key);
  const i = r.steps.findIndex((a, i) => {
    const b = r.steps[i + 1];
    return a.o === 'aspirate' && b?.o === 'dispense' && a.s + '/' + a.w === source &&
      b.s === dest && (!well || well === b.w);
  });
  assert.notEqual(i, -1, key + ' missing ' + source + ' to ' + dest);
  return annotate(r, op === 'aspirate' ? i : i + 1);
}

test('every bundled stroke has a supported role, direction and local height reference', () => {
  for (const r of runs) {
    for (const [i, s] of r.steps.entries()) {
      const a = annotate(r, i);
      assert(a.phase && a.purpose && a.status);
      if (!['aspirate', 'dispense'].includes(s.o)) continue;
      assert.notEqual(a.phase, 'Liquid transfer', r.key + ', step ' + i);
      assert(a.material);
      assert(a.purpose.startsWith(s.o === 'aspirate' ? 'Draw from ' : 'Dispense into '));
      assert(a.surface.endsWith(s.o === 'aspirate' ? 'source well floor.' : 'destination well floor.'));
    }
  }
});

test('eleven serial levels, same-well mixing, terminal discard and vehicle stay distinct', () => {
  assert.equal(stroke('plan-ip1', 'D1/A1', 'C2').phase, 'Start the dose series');
  assert.equal(stroke('plan-ip1', 'C2/A2', 'C2', 'aspirate', 'A2').phase, 'Mix dose level 2');
  assert.equal(stroke('plan-ip1', 'C2/A10', 'C2', 'dispense', 'A11').phase, 'Make dose level 11');
  assert.equal(stroke('plan-ip1', 'C2/A11', 'D1').phase, 'Balance the final dilution');
  assert.equal(stroke('plan-ip1', 'D2/A1', 'C2', 'dispense', 'A12').phase, 'Prepare vehicle column');
  assert.equal(stroke('plan-ip1', 'C2/A12', 'B2').phase, 'Transfer vehicle control');
  assert.match(stroke('plan-ip1', 'C2/A11', 'B2').material, /59049/);
  assert.match(stroke('plan-ip1', 'D2/A3', 'B2').material, /IP1-d2 acceptor/);
});

test('reagent identity and order reflect the Gs/Gi source difference, including Gi challenge', () => {
  assert.match(stroke('plan-camp_gs', 'D2/A4', 'B2').material, /cAMP-d2 acceptor/);
  assert.match(stroke('plan-camp_gs', 'D2/A5', 'B2').material, /anti-cAMP europium-cryptate donor/);
  assert.match(stroke('plan-camp_gi', 'D2/A7', 'B2').material, /stands in for forskolin/);
  assert.match(stroke('plan-camp_gi', 'D2/A5', 'B2').phase, /First/);
  assert.match(stroke('plan-camp_gi', 'D2/A4', 'B2').material, /anti-cAMP-d2 acceptor/);
  assert.equal(stroke('plan-camp_gi', 'D2/A7', 'B2', 'dispense', 'A12').status, 'Simulation only.');
});

test('beta day 2 is a handoff, while matrix timed withdrawals are distinct from prefill and mixing', () => {
  assert.match(stroke('7efb8250', 'D2/A3', 'B2').phase, /Day 1 seeding/);
  assert.match(stroke('7b869944', 'C2/A1', 'B2').purpose, /retained day 1 plate/);
  assert.match(stroke('7b869944', 'D2/A4', 'B2').material, /luminescence/);
  for (const [name, reaction, spike, fourth] of [
    ['plasma','A1','A4','A4'], ['gastric','A2','A5','A8'], ['intestinal','A3','A6','A12']
  ]) {
    const key = 'plan-' + name;
    assert.match(stroke(key, 'D2/A4', 'B2').material, /quench/);
    assert.match(stroke(key, 'C2/' + spike, 'C2').material, /independent dye reference/);
    assert.match(stroke(key, 'C2/' + reaction, 'B2', 'dispense', fourth).purpose, /4-minute target/);
    assert.equal(stroke(key, 'B2/' + fourth, 'B2').phase, 'Mix the collected sample');
  }
});

test('simulated, failed, and unattempted work are explicit; an unfamiliar route stays generic', () => {
  for (const r of runs.filter(r => r.status === 'stopped')) {
    const failed = r.steps.findIndex(s => s.st === 'failed');
    const omitted = r.steps.findIndex(s => s.st === 'not run');
    assert.match(annotate(r, failed).status, /failed/);
    assert.match(annotate(r, omitted).status, /stopped before/);
  }
  const record = {workflow:'ip1', kind:'plan', steps:[
    {o:'aspirate',s:'D2',w:'A8',v:15}, {o:'dispense',s:'B2',w:'A3',v:15}
  ]};
  assert.equal(annotate(record, 1).phase, 'Liquid transfer');
  assert.equal(annotate(record, -1), null);
});
