"""Build, check and summarize the MF-MPGC ramp input SPR experiment."""

import argparse
import csv
import statistics
from itertools import groupby, product
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / 'slurm/ramp_spr_sensitivity_tasks.tsv'
TASK_FIELDS = ('task_id', 'ramp_spr', 'r_fr', 'seed', 'av_p', 'm_fr', 'st', 'warmup')
RUNNER_TASK_FIELDS = dict(ramp_spr='ramp_spr', r_fr='ramp_demand',
                          seed='seed', av_p='av_p', m_fr='mainline_demand')


def write_rows(path, fields, rows, delimiter=','):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def build_tasks():
    matrix = product((0.1, 0.3, 0.5, 0.7, 0.9), range(200, 1401, 100), range(10))
    return [dict(task_id=i, ramp_spr=spr, r_fr=fr, seed=seed, av_p=0.1,
                 m_fr=1500, st=1500, warmup=180)
            for i, (spr, fr, seed) in enumerate(matrix)]


def preflight(tasks, output):
    from functions.ramp_platoon_generator import RampPlatoonGenerator

    issues = []
    for task in tasks:
        try:
            ramp = RampPlatoonGenerator(**{
                key: task[key] for key in ('av_p', 'st', 'ramp_spr', 'seed')
            }, fr=task['r_fr']).generate()
        except ValueError as exc:
            issues.append(task | dict(issue='generation_failed', detail=str(exc)))
            continue
        oversized = [p['size'] for p in ramp['manifest'] if p['size'] > 20]
        if oversized:
            issues.append(task | dict(issue='over_jam_table_limit',
                                      detail=' '.join(map(str, oversized))))
    write_rows(output, (*TASK_FIELDS, 'issue', 'detail'), issues)
    failures = sum(row['issue'] == 'generation_failed' for row in issues)
    print(f'{len(tasks)} checked, {failures} generation failures, '
          f'{len(issues) - failures} tasks with platoons above 20. Report: {output}')


def summarize(tasks, result_dir):
    rows, incomplete = [], []
    for task in tasks:
        task_id = task['task_id']
        path = result_dir / f'task_{task_id}.csv'
        if not path.exists():
            failure = result_dir / f'failure_{task_id}.txt'
            error = failure.read_text().strip() if failure.exists() else ''
            incomplete.append(task | dict(status='failed' if error else 'missing', error=error))
            continue
        with path.open(newline='') as stream:
            records = list(csv.DictReader(stream))
        if len(records) != 1 or any(float(records[0][column]) != task[key]
                                    for key, column in RUNNER_TASK_FIELDS.items()):
            raise ValueError(f'Result does not match task {task_id}: {path}')
        rows.append(task | records[0])

    per_seed_fields = list(dict.fromkeys((*TASK_FIELDS, *(rows[0] if rows else ()))))
    numeric_columns = []
    for key in per_seed_fields:
        if key in TASK_FIELDS or key in RUNNER_TASK_FIELDS.values():
            continue
        values = [row[key] for row in rows if row[key] not in ('', None)]
        if not values:
            continue
        try:
            list(map(float, values))
        except ValueError:
            continue
        numeric_columns.append(key)
    fields = ('ramp_spr', 'r_fr', 'n_seeds',
              *(f'{column}_{stat}' for column in numeric_columns for stat in ('mean', 'sem')))
    groups = []
    completed = {int(row['task_id']): row for row in rows}
    for key, group in groupby(tasks, key=lambda task: (task['ramp_spr'], task['r_fr'])):
        group_rows = [completed[task['task_id']] for task in group
                      if task['task_id'] in completed]
        n = len(group_rows)
        aggregate = dict(ramp_spr=key[0], r_fr=key[1], n_seeds=n)
        for column in numeric_columns:
            values = [float(row[column]) for row in group_rows if row[column] not in ('', None)]
            aggregate[f'{column}_mean'] = statistics.mean(values) if values else ''
            aggregate[f'{column}_sem'] = (
                statistics.stdev(values) / len(values)**0.5 if len(values) > 1 else ''
            )
        groups.append(aggregate)
    write_rows(result_dir / 'per_seed.csv', per_seed_fields, rows)
    write_rows(result_dir / 'summary.csv', fields, groups)
    write_rows(result_dir / 'incomplete.csv', (*TASK_FIELDS, 'status', 'error'), incomplete)
    print(f'{len(rows)}/{len(tasks)} results, {len(incomplete)} incomplete.')
    if incomplete:
        print('Retry task IDs:', ','.join(str(row['task_id']) for row in incomplete))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('build')
    check = commands.add_parser('preflight')
    check.add_argument('report', type=Path)
    aggregate = commands.add_parser('summarize')
    aggregate.add_argument('result_dir', type=Path)
    args = parser.parse_args()
    if args.command == 'build':
        write_rows(TASKS, TASK_FIELDS, build_tasks(), delimiter='\t')
    elif args.command == 'preflight':
        preflight(build_tasks(), args.report)
    else:
        summarize(build_tasks(), args.result_dir)


if __name__ == '__main__':
    main()
