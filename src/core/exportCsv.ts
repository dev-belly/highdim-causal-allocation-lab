import type { EstimatorName, GridCellResult } from './types';

export interface RunMetadata {
  seed: number;
  trialsPerCell: number;
  totalCells: number;
}

const HEADER = [
  'run_seed',
  'trials_per_cell',
  'cell_index',
  'total_cells',
  'n',
  'p',
  'ate',
  'corr_type',
  'rho',
  'block_size',
  'hetero_type',
  'hetero_strength',
  'assignment',
  'n_strata',
  'treat_prob',
  'noise_sd',
  'sparse',
  'estimator',
  'bias',
  'sd',
  'rmse',
  'mean_se',
  'coverage',
  'mean_weight_abs_err',
  'mean_utility_loss',
  'mean_oos_utility',
  'mean_oos_utility_shrunk',
] as const;

function csvCell(value: string | number | boolean): string {
  const text = String(value);
  return /[",\n\r]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

export function resultsToCsv(
  results: GridCellResult[],
  estimators: EstimatorName[],
  run: RunMetadata,
): string {
  const rows: Array<Array<string | number | boolean>> = [Array.from(HEADER)];

  for (const [index, cell] of results.entries()) {
    for (const estimator of estimators) {
      const summary = cell.summary[estimator];
      if (!summary) continue;

      rows.push([
        run.seed,
        run.trialsPerCell,
        index,
        run.totalCells,
        cell.params.n,
        cell.params.p,
        cell.params.ate,
        cell.params.corrType,
        cell.params.rho,
        cell.params.blockSize ?? '',
        cell.params.heteroType,
        cell.params.heteroStrength,
        cell.params.assignment,
        cell.params.nStrata,
        cell.params.treatProb,
        cell.params.noiseSd,
        cell.params.sparse,
        estimator,
        summary.bias,
        summary.sd,
        summary.rmse,
        summary.meanSe,
        summary.coverage,
        summary.meanWeightAbsErr,
        summary.meanUtilityLoss,
        summary.meanOosUtility,
        summary.meanOosUtilityShrunk,
      ]);
    }
  }

  return rows.map((row) => row.map(csvCell).join(',')).join('\n') + '\n';
}

export function downloadResultsCsv(
  results: GridCellResult[],
  estimators: EstimatorName[],
  run: RunMetadata,
): void {
  const blob = new Blob(['\uFEFF', resultsToCsv(results, estimators, run)], {
    type: 'text/csv;charset=utf-8',
  });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = 'highdim-causal-allocation-results.csv';
  link.click();
  URL.revokeObjectURL(url);
}
