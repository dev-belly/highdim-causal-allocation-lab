import { describe, expect, it } from 'vitest';
import type { GridCellResult } from './types';
import { resultsToCsv } from './exportCsv';

const cell: GridCellResult = {
  params: {
    n: 200,
    p: 20,
    ate: 1,
    corrType: 'exchangeable',
    rho: 0.5,
    heteroType: 'linear',
    heteroStrength: 0.5,
    assignment: 'stratified',
    nStrata: 4,
    treatProb: 0.5,
    noiseSd: 1,
    sparse: true,
  },
  summary: {
    diff_in_means: {
      bias: 0.01,
      sd: 0.2,
      rmse: 0.21,
      meanSe: 0.19,
      coverage: 0.95,
      meanWeightAbsErr: 0.04,
      meanUtilityLoss: 0.002,
      meanOosUtility: 0.12,
      meanOosUtilityShrunk: 0.121,
    },
    ols_adjusted: undefined as never,
    lasso_adjusted: undefined as never,
    cross_fitting_dml: undefined as never,
  },
};

const run = { seed: 73, trialsPerCell: 80, totalCells: 4 };

describe('resultsToCsv', () => {
  it('exports provenance and every reported metric in a stable row', () => {
    const csv = resultsToCsv([cell], ['diff_in_means'], run);
    const lines = csv.trim().split('\n');

    expect(lines).toHaveLength(2);
    expect(lines[0]).toBe(
      'run_seed,trials_per_cell,cell_index,total_cells,n,p,ate,corr_type,rho,block_size,hetero_type,hetero_strength,assignment,n_strata,treat_prob,noise_sd,sparse,estimator,bias,sd,rmse,mean_se,coverage,mean_weight_abs_err,mean_utility_loss,mean_oos_utility,mean_oos_utility_shrunk',
    );
    expect(lines[1]).toBe(
      '73,80,0,4,200,20,1,exchangeable,0.5,,linear,0.5,stratified,4,0.5,1,true,diff_in_means,0.01,0.2,0.21,0.19,0.95,0.04,0.002,0.12,0.121',
    );
  });

  it('retains worker indices, planned grid size and block size for a partial run', () => {
    const block: GridCellResult = {
      ...cell,
      params: { ...cell.params, corrType: 'block', blockSize: 5 },
    };
    const csv = resultsToCsv([cell, block], ['diff_in_means'], run);
    expect(csv.trim().split('\n')[2]).toMatch(/^73,80,1,4,200,20,1,block,0\.5,5,/);
  });

  it('keeps only estimators that exist in a cell summary', () => {
    expect(resultsToCsv([cell], ['ols_adjusted'], run).trim().split('\n')).toHaveLength(1);
  });
});
