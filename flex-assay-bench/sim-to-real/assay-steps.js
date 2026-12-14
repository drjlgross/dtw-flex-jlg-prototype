/* Purpose of an individual command in the bundled Flex water/dye traces.
 * Rehearsal routing: operator-plan/roadmap/protocols/{ip1_shallow_50_200_water,
 * gpcr_shallow_50_200_water,stability_timed_15pct_water}.py. Biological reagent
 * roles: protocols/{ip1,camp_gs,camp_gi}_96_p1000.py, barr_96_p1000_day*.py.
 * All fields are plain text. "status" describes the command log, not assay QC.
 */
(function (root) {
  'use strict';
  const cached = new WeakMap();
  const matrixNames = {plasma: 'Plasma', gastric: 'Gastric', intestinal: 'Intestinal'};
  const gpcr = new Set(['ip1', 'camp_gs', 'camp_gi', 'barr_day1', 'barr_day2']);
  const controls = 'Rows A-F carry dye, G carries the water blank and H carries an independent dye reference.';
  const cells = {
    ip1: 'Water stands in for the cells used to measure IP1 accumulation after Gq stimulation.',
    camp_gs: 'Water stands in for the cells used to measure Gs-stimulated cAMP production.',
    camp_gi: 'Water stands in for cells in the Gi assay, which measures inhibition of a stimulated cAMP response.',
    barr_day1: 'Water stands in for the receptor-expressing cells. The biological assay reads beta-arrestin recruitment on day 2.'
  };
  const additions = {
    ip1: {
      A2: ['Add cell surrogate', 'Add the 35 \u00b5L cell-volume surrogate. This rehearsal file adds it after the dose; the reference IP-One file dispenses cells first, then compound.', cells.ip1],
      A3: ['First IP-One detection addition', 'Rehearse the first HTRF detection addition.', 'Water represents the IP1-d2 acceptor stage in the reference assay.'],
      A4: ['Second IP-One detection addition', 'Rehearse the second HTRF detection addition.', 'Water represents the terbium-cryptate antibody donor stage in the reference assay.']
    },
    camp_gs: {
      A3: ['Add cell surrogate', 'Model adding the cell suspension before dosing.', cells.camp_gs],
      A4: ['First cAMP detection addition', 'Rehearse adding the acceptor before the donor.', 'Water stands in for the cAMP-d2 acceptor.'],
      A5: ['Second cAMP detection addition', 'Rehearse the second addition for the competitive cAMP readout.', 'Water stands in for the anti-cAMP europium-cryptate donor.']
    },
    camp_gi: {
      A3: ['Add cell surrogate', 'Model adding the cell suspension before dosing.', cells.camp_gi],
      A7: ['Forskolin challenge', 'Rehearse the post-dose challenge in every column, including the vehicle column.', 'Water stands in for forskolin. The biological challenge raises cAMP so Gi-mediated inhibition can be measured.'],
      A5: ['First cAMP detection addition', 'Rehearse the Gi sequence, which adds the donor first.', 'Water stands in for the cAMP europium-cryptate donor.'],
      A4: ['Second cAMP detection addition', 'Rehearse adding the acceptor after the donor.', 'Water stands in for the anti-cAMP-d2 acceptor.']
    },
    barr_day1: {
      A3: ['Day 1 seeding surrogate', 'Prepare the B2 plate to retain for the day 2 dose stage.', cells.barr_day1]
    },
    barr_day2: {
      A4: ['Beta-arrestin detection addition', 'Rehearse the single 55 \u00b5L detection addition, delivered here in 2 strokes of 27.5 \u00b5L because the file uses 50 \u00b5L tips.', 'Water represents the detection working solution used for the biological luminescence readout.']
    }
  };

  function workflow(record) {
    if (record.workflow !== 'barr') return record.workflow;
    const profile = (record.params || []).find(p => p[1] === 'barr_day1' || p[1] === 'barr_day2');
    return profile ? profile[1] : null;
  }

  function col(well) {
    const match = /^[A-P]([1-9]\d*)$/.exec(well || '');
    return match ? Number(match[1]) : null;
  }

  function address(step) {
    return [step.s, step.w].filter(Boolean).join(' ');
  }

  function assayTransfer(name, a, b) {
    const src = col(a.w), dst = col(b.w);
    const diluent = name === 'ip1' ? 'A1' : 'A2';
    if (a.s === 'D2' && a.w === diluent && b.s === 'C2' && dst >= 2 && dst <= 12) {
      return dst === 12
        ? ['Prepare vehicle column', 'Keep dilution column 12 as the no-dye control.', 'Water only. This column receives no dye stock.']
        : ['Prime dilution plate', 'Prefill dilution column ' + dst + ' before the preceding dye level is added.', 'Water is the diluent for the threefold series.'];
    }
    if (a.s === 'D1' && a.w === 'A1' && b.s === 'C2' && b.w === 'A1') {
      return ['Start the dose series', 'Establish the stock level in dilution column 1.', 'Food dye substitutes for compound stock.'];
    }
    if (a.s === 'C2' && b.s === 'C2' && src >= 1 && src <= 11) {
      if (a.w === b.w) {
        return ['Mix dose level ' + src, 'Mix in the same wells before taking the onward aliquot.', 'This dilution column targets ' + (src === 1 ? 'the undiluted dye stock.' : '1/' + (3 ** (src - 1)) + ' of the starting dye concentration.')];
      }
      if (dst === src + 1 && dst <= 11) {
        return ['Make dose level ' + dst, 'Carry dye from column ' + src + ' into the water in column ' + dst + ' for the next threefold dilution.', 'The new nominal level is 1/' + (3 ** (dst - 1)) + ' of dye stock after mixing.'];
      }
    }
    if (a.s === 'C2' && src === 11 && b.s === 'D1' && b.w === 'A2') {
      return ['Balance the final dilution', 'Send the terminal aliquot to discard so column 11 retains the same volume as earlier dose columns.', 'Diluted food dye. The water vehicle in column 12 stays separate.'];
    }
    if (a.s === 'C2' && b.s === 'B2' && src === dst && dst >= 1 && dst <= 12) {
      if (dst === 12) return ['Transfer vehicle control', 'Give the assay plate a zero-dye comparison in column 12.', 'Water is the mock vehicle. Biological and reader controls belong to the reference assay.'];
      const role = name === 'barr_day2' ? 'Dose the retained day 1 plate.' : 'Transfer this mock compound level to the assay plate.';
      return ['Dose assay column ' + dst, role, 'Dye from dilution column ' + src + ', nominally ' + (src === 1 ? 'undiluted stock' : '1/' + (3 ** (src - 1)) + ' of stock') + ' in the dilution plate; the assay well dilutes it further.'];
    }
    return a.s === 'D2' && b.s === 'B2' ? additions[name]?.[a.w] : null;
  }

  function timedTransfer(name, a, b, cue) {
    const ix = ['plasma', 'gastric', 'intestinal'].indexOf(name);
    const reaction = 'A' + (ix + 1), spike = 'A' + (ix + 4);
    const output = col(b.w);
    const collection = b.s === 'B2' && output > 4 * ix && output <= 4 * ix + 4;
    const matrix = matrixNames[name].toLowerCase();
    if (a.s === 'D2' && a.w === 'A4' && collection) {
      return ['Prefill collection wells', 'Place quench surrogate in the collection wells before timed sampling.', 'Water substitutes for the quench reagent.'];
    }
    if (a.s === 'D2' && a.w === reaction && b.s === 'C2' && b.w === reaction) {
      return ['Prepare the reaction wells', 'Prepare the ' + matrix + ' incubation surrogate.', 'Water stands in for the ' + matrix + ' matrix.'];
    }
    if (a.s === 'C2' && a.w === spike && b.s === 'C2' && b.w === reaction) {
      return ['Spike the reaction wells', 'Add the sample, blank and reference to their parallel reaction wells.', controls];
    }
    if (a.s === 'C2' && a.w === reaction && b.s === 'C2' && b.w === reaction) {
      return ['Mix the reaction wells', 'Mix the newly spiked wells before timed sampling.', controls];
    }
    const timing = cue && cue.column === output && cue.matrix === matrix ? ' at the ' + cue.minute + '-minute target' : '';
    if (a.s === 'C2' && a.w === reaction && collection) {
      return ['Collect a timed sample', 'Transfer an aliquot from the ' + matrix + ' reaction surrogate to prefilled collection wells' + timing + '.', controls + ' The timepoint is for transfer timing. Parent-compound measurement would establish degradation.'];
    }
    if (a.s === 'B2' && a.w === b.w && collection) {
      return ['Mix the collected sample', 'Mix the aliquot with its quench surrogate in the collection wells' + timing + '.', 'The collection wells contain dye or control liquid plus water. Chemical quenching belongs to the reference assay.'];
    }
    return null;
  }

  function phaseStatus(record, step) {
    if (record.kind !== 'flex') return 'Simulation only.';
    if (step.st === 'not run') return 'Planned. The run stopped before this command.';
    if (step.st === 'failed') return 'The Flex log marks this command as failed: it was cancelled when the run was stopped.';
    if (step.st === 'succeeded') return 'The Flex log marks this command as succeeded: the motion, not a check of the liquid.';
    return 'Physical command status unavailable.';
  }

  function text(phase, purpose, material = '') {
    return {phase, purpose, material};
  }

  function liquidSetup(name, step) {
    const wells = Object.keys(step.lv || {}), well = wells[0] || '', letter = well.charAt(0);
    const listed = wells.length ? ' in ' + step.s + ' ' + (wells.length === 1 ? well : wells.join(', ')) : '';
    let role = step.liq || 'Declared starting liquid';
    if (matrixNames[name] && step.s === 'C2') {
      role = letter === 'G' ? 'Water blank for the timed samples.' : letter === 'H' ? 'Independently prepared dye reference.' : 'Dye stands in for the test sample.';
    } else if (step.s === 'B2' && name === 'barr_day2') {
      role = 'Water already present in the retained day 1 plate.';
    } else if (step.s === 'D1' && gpcr.has(name)) {
      role = 'Dye stands in for compound stock.';
    }
    return text('Declare starting liquid', 'Register the initial contents' + listed + ' as a starting condition in the protocol model.', role);
  }

  function setup(record, name, step, nextRole) {
    switch (step.o) {
      case 'loadLiquid': return liquidSetup(name, step);
      case 'loadLabware': {
        const lab = (record.labware || []).find(l => l.slot === step.s);
        const label = lab?.label || (/tiprack/.test(lab?.uri || '') ? 'tip rack' : 'labware');
        return text('Declare deck layout', 'Register the ' + label + ' in ' + step.s + ' for subsequent commands.');
      }
      case 'loadPipette': return text('Declare pipette', 'Assign the Flex 8-channel pipette to this protocol.');
      case 'home': return text('Home the robot', 'Move the axes to their reference position.');
      case 'waitForResume': return text('Operator loading checkpoint', 'Pause for the operator to load and reseat labware before continuing.');
      case 'pickUpTip': return text('Pick up tips', 'Engage a column of 8 tips' + (nextRole ? ' for the next operation (' + nextRole + ').' : '.'));
      case 'dropTip': {
        const rack = (record.labware || []).find(l => l.slot === step.s && /tiprack/.test(l.uri || ''));
        return rack ? text('Return tips', 'Return the used tip column to its specified rack location.')
          : text('Release tips', 'Release the attached tips at the specified location.');
      }
      case 'dropTipInPlace': return text('Release tips', 'Release the attached tips at the current position.');
      case 'moveToAddressableAreaForDropTip': return text('Move to tip disposal', 'Position the pipette over the designated tip disposal area.');
      case 'createTimer': return text('Schedule a sample', 'Start a timer for a later sample in this time course.');
      case 'waitForTasks': return text('Wait for a sampling time', 'Wait for the scheduled timer before taking the next aliquot.');
      case 'comment': return text('Protocol cue', 'Mark this boundary with the comment from the source protocol.');
      default: return text('Protocol operation', 'See the command details for this step.');
    }
  }

  function annotateRecord(record) {
    const steps = record.steps, name = workflow(record), result = Array(steps.length);
    let timepoint = null;
    for (let i = 0; i < steps.length; i++) {
      const step = steps[i];
      if (step.o === 'comment' && matrixNames[name]) {
        const m = /^(Plasma|Gastric|Intestinal) \| target ([\d.]+) min \| column (\d+)$/.exec(step.msg || '');
        timepoint = m ? {matrix: m[1].toLowerCase(), minute: m[2], column: Number(m[3])} : null;
      }
      if (step.o !== 'aspirate' && step.o !== 'dispense') continue;
      const draw = step.o === 'aspirate';
      const a = draw ? step : steps[i-1], b = draw ? steps[i+1] : step;
      let role;
      // These protocols issue one adjacent, equal-volume aspirate/dispense pair.
      // A future split dispense, mismatched log, or partial record needs its own mapping.
      if (a?.o === 'aspirate' && b?.o === 'dispense' && a.v === b.v && !a.real && !b.real && !a.extra && !b.extra) {
        role = gpcr.has(name) ? assayTransfer(name, a, b) : matrixNames[name] ? timedTransfer(name, a, b, timepoint) : null;
      }
      const motion = (draw ? 'Draw from ' : 'Dispense into ') + address(step) + '. ';
      result[i] = role ? text(role[0], motion + role[1], role[2])
        : text('Liquid transfer', motion + 'The protocol does not establish an assay role for this stroke.');
    }
    for (let i = 0; i < steps.length; i++) {
      const step = steps[i];
      if (!result[i]) {
        let nextRole = '';
        if (step.o === 'pickUpTip') {
          for (let n = i+1; n < steps.length && !['pickUpTip', 'dropTip', 'dropTipInPlace'].includes(steps[n].o); n++) {
            if (result[n]) { nextRole = result[n].phase; break; }
          }
        }
        result[i] = setup(record, name, step, nextRole);
      }
      result[i].status = phaseStatus(record, step);
      const draw = step.o === 'aspirate';
      result[i].surface = (draw || step.o === 'dispense') && Number.isFinite(step.h)
        ? 'Requested tip height: ' + step.h + ' mm above the ' + (draw ? 'source' : 'destination') + ' well floor.'
        : '';
    }
    return result;
  }

  function annotate(record, zeroBasedIndex) {
    if (!record || !Array.isArray(record.steps) || !Number.isInteger(zeroBasedIndex) ||
        zeroBasedIndex < 0 || zeroBasedIndex >= record.steps.length) return null;
    if (!cached.has(record)) cached.set(record, annotateRecord(record));
    return cached.get(record)[zeroBasedIndex];
  }

  const api = {annotate};
  if (typeof module === 'object' && module.exports) module.exports = api;
  if (root) root.FlexAssaySteps = api;
})(typeof window !== 'undefined' ? window : null);
