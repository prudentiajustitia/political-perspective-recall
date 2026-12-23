"""Probability-scale two-way method-of-moments decomposition.

Independent reconstruction of the final paper's probability-scale check.
Targets and models form a complete crossed matrix, with repeated judge indicators
within each cell. Cell means get equal weight. For A targets and B models:
target=(MS_target-MS_interaction)/B; model=(MS_model-MS_interaction)/A;
interaction=MS_interaction-MS_within*mean(1/n_cell). The pooled within-cell
mean square estimates the judge residual variance. This corrects for unequal
replicate counts without replacing missing judge observations by zeros.
The majority matrix has one binary value per cell and no separate judge residual.
No negative estimates are truncated. All moment calculations use exact fractions.
"""

from collections import defaultdict
import csv
from fractions import Fraction
import hashlib
import json
from math import sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def decompose(cells):
    """Return unbiased crossed-component moment estimates for observed cells."""
    targets = sorted({key[0] for key in cells})
    models = sorted({key[1] for key in cells})
    a, b = len(targets), len(models)
    if a < 2 or b < 2 or len(cells) != a*b or any(not v for v in cells.values()):
        raise ValueError('Expected a complete target-by-model matrix with observations')
    means = {k: sum(map(Fraction, v))/len(v) for k, v in cells.items()}
    grand = sum(means.values())/(a*b)
    row = {t: sum(means[t, m] for m in models)/b for t in targets}
    col = {m: sum(means[t, m] for t in targets)/a for m in models}
    ms_target = b*sum((v-grand)**2 for v in row.values())/(a-1)
    ms_model = a*sum((v-grand)**2 for v in col.values())/(b-1)
    ms_interaction = sum((v-row[t]-col[m]+grand)**2
                         for (t, m), v in means.items())/((a-1)*(b-1))
    n = sum(map(len, cells.values()))
    residual_df = n-a*b
    within_ss = sum((Fraction(value)-means[key])**2
                    for key, values in cells.items() for value in values)
    residual = within_ss/residual_df if residual_df else Fraction()
    inverse_n = sum(Fraction(1, len(v)) for v in cells.values())/(a*b)
    variances = {'target': (ms_target-ms_interaction)/b,
                 'model': (ms_model-ms_interaction)/a,
                 'model_target': ms_interaction-residual*inverse_n}
    if residual_df:
        variances['judge_residual'] = residual
    total = sum(variances.values())
    if total <= 0:
        raise ValueError('Variance shares require positive total estimated variance')
    result = [{'component': name, 'variance': float(value),
               'exact_variance': str(value), 'share': float(value/total),
               'sd': sqrt(value) if value >= 0 else None}
              for name, value in variances.items()]
    return result, {'targets': a, 'models': b, 'cells': a*b, 'observations': n,
                    'within_df': residual_df, 'mean_inverse_cell_n': float(inverse_n)}


def main():
    source = ROOT / 'revision/outputs/judge_ref.csv'
    cells = defaultdict(list)
    seen = set()
    with source.open(newline='') as handle:
        for r in csv.DictReader(handle):
            key = (r['ref_id'], r['generator'], r['judge'])
            if key in seen or r['recovered'] not in {'0', '1'}:
                raise ValueError('Duplicate or invalid judge-by-target observation')
            seen.add(key)
            cells[key[:2]].append(int(r['recovered']))
    if len(seen) != 5190 or len(cells) != 1040:
        raise ValueError('Expected the retained 5,190 observations in 1,040 cells')
    majority = {key: [int(2*sum(values) > len(values))] for key, values in cells.items()}
    results = {}
    for label, data in [('judge_indicator', cells), ('majority_vote', majority)]:
        components, dimensions = decompose(data)
        results[label] = {'components': components, 'dimensions': dimensions}
    results['provenance'] = {
        'method': 'Unbiased two-way crossed moment estimates on equal-weighted cell means',
        'source': 'Independent reconstruction from the final manuscript; not a recovered original script',
        'input_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'missingness': 'Use observed judge indicators; mean inverse cell size corrects interaction noise',
        'scope': 'Observable-scale check, separate from the latent-logit model variance shares'}
    out = ROOT / 'results/probability_variance'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(results, indent=2)+'\n')
    with (out / 'components.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['scale', 'component', 'variance', 'exact_variance', 'share', 'sd'])
        writer.writeheader()
        for label in ('judge_indicator', 'majority_vote'):
            for row in results[label]['components']:
                writer.writerow(dict(scale=label, **row))
    for label in ('judge_indicator', 'majority_vote'):
        print(label, {r['component']: round(100*r['share'], 4)
                      for r in results[label]['components']})


if __name__ == '__main__':
    main()
