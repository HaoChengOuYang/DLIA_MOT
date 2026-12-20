"""Tune an offline interpolation cap on saved Exp D tracks, then evaluate it."""
import argparse
import csv
import json
import shutil
from pathlib import Path

from counting import Line, count_frames, load_mot, match_events
from eval_b0 import evaluate
from eval_counting import rule_params
from interpolate import interpolate_dir
from select_lines import seqinfo


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def counting_rows(truth_lines, predictions, length, rule, info):
    for line, truth in truth_lines:
        predicted = count_frames(predictions, line, length, **rule_params(rule, info))
        pairs, fp, fn = match_events(predicted.events, truth.events,
                                     round(0.5 * info['frameRate']), 0.1 * info['imHeight'])
        yield dict(line=line.name, gt_in=truth.counts['IN'], gt_out=truth.counts['OUT'],
                   pred_in=predicted.counts['IN'], pred_out=predicted.counts['OUT'],
                   event_TP=len(pairs), event_FP=len(fp), event_FN=len(fn))


def run_split(split, source, caps, config, work, data):
    benchmark = 'MOT20' if split == 'mot20' else 'MOT17'
    source_tracks = source / 'trackers/P3/data'
    names = sorted(path.stem for path in source_tracks.glob('*.txt'))
    if len(names) != (4 if split == 'mot20' else 7):
        raise ValueError(f'Incomplete {split} tracks at {source_tracks}')
    metadata = {name: seqinfo(data / benchmark / 'train' / name) for name in names}
    lengths = {}
    for name, info in metadata.items():
        n = info['seqLength']
        lengths[name] = {'tune': n // 2 - int(n * 0.4), 'test': n - n // 2, 'mot20': n}[split]
    expected_frames = {'tune': 532, 'test': 2659, 'mot20': 8931}[split]
    if sum(lengths.values()) != expected_frames:
        raise ValueError(f'{split} frame total differs from the fixed evaluation split')

    metrics = []
    for cap in caps:
        arm = work / split / f'gap_{cap}'
        arm.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source / 'gt', arm / 'gt', dirs_exist_ok=True)
        tracks = arm / 'trackers/P3/data'
        if cap:
            interpolate_dir(source_tracks, tracks, cap)
        else:
            shutil.copytree(source_tracks, tracks, dirs_exist_ok=True)
        rows = evaluate(arm, lengths, 'P3', benchmark)
        with (arm / 'evaluation/P3/pedestrian_detailed.csv').open(newline='') as stream:
            detail = {row['seq']: row for row in csv.DictReader(stream)}
        for row in rows:
            sequence = row['sequence']
            key = 'COMBINED' if sequence == 'COMBINED_SEQ' else sequence
            metrics.append(dict(split=split, gap=cap, **row,
                                **{metric: round(100 * float(detail[key][metric + '___AUC']), 4)
                                   for metric in ('DetA', 'AssA')}))

    lines = []
    for name, length in lengths.items():
        info = metadata[name]
        gt = load_mot(source / 'gt' / name / 'gt/gt.txt', gt=True)
        if benchmark == 'MOT17':
            sequence_lines = [Line(*spec['points'], name=spec['name'])
                              for spec in config['sequences'][name]['lines'].values()]
        else:
            w, h = info['imWidth'], info['imHeight']
            sequence_lines = [Line(.02*w, .5*h, .98*w, .5*h, 'horizontal_50'),
                              Line(.5*w, .98*h, .5*w, .02*h, 'vertical_50')]
        truth_lines = [(line, count_frames(gt, line, length, **rule_params(config['rule'], info)))
                       for line in sequence_lines]
        for cap in caps:
            track = work / split / f'gap_{cap}' / 'trackers/P3/data' / f'{name}.txt'
            for row in counting_rows(truth_lines, load_mot(track), length, config['rule'], info):
                lines.append(dict(split=split, gap=cap, sequence=name, **row))
    return metrics, lines


def summarize(lines, split, cap):
    rows = [r for r in lines if r['split'] == split and r['gap'] == cap]
    signed = [r[f'pred_{d}'] - r[f'gt_{d}'] for r in rows for d in ('in', 'out')]
    total = sum(abs(n) for n in signed)
    gt = sum(r['gt_in'] + r['gt_out'] for r in rows)
    tp, fp, fn = (sum(r[f'event_{k}'] for r in rows) for k in ('TP', 'FP', 'FN'))
    return dict(split=split, gap=cap, gt_crossings=gt, pred_crossings=gt + sum(signed),
                total_abs_error=total, MAE=round(total / len(signed), 4),
                relative_error_pct=round(100 * total / gt, 4) if gt else None,
                event_TP=tp, event_FP=fp, event_FN=fn,
                event_F1=round(2 * tp / (2 * tp + fp + fn), 4) if tp else 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exp-d', type=Path, default=Path('runs/exp_d'))
    parser.add_argument('--data', type=Path, default=Path('data/raw'))
    parser.add_argument('--mot17-lines', type=Path, default=Path('configs/count_lines.json'))
    parser.add_argument('--work', type=Path, default=Path('runs/gap_fill'))
    parser.add_argument('--out', type=Path, default=Path('results/gap_fill'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.mot17_lines.read_text())
    inputs = dict(config=config, work=args.work, data=args.data)
    caps = (0, 1, 3, 5)
    metrics, lines = run_split('tune', args.exp_d / 'tune_eval/sparseOptFlow_d4', caps, **inputs)
    candidates = [row for row in metrics if row['sequence'] == 'COMBINED_SEQ' and row['gap']]
    best = max(candidates, key=lambda row: (row['HOTA'], -row['gap']))['gap']
    lock = dict(max_missing_frames=best, selection_split='MOT17 tune',
                selection_rule='highest combined HOTA among 1, 3, 5; shorter cap wins ties',
                source_tracker='Experiment D P3_fastcond_cmc, sparseOptFlow d=4')
    (args.out / 'locked.json').write_text(json.dumps(lock, indent=2) + '\n')
    arms = [('tune', cap) for cap in caps]
    for split, benchmark in [('test', 'MOT17'), ('mot20', 'MOT20')]:
        source = args.exp_d / 'eval' / benchmark / 'P3_fastcond_cmc'
        more_metrics, more_lines = run_split(split, source, (0, best), **inputs)
        metrics.extend(more_metrics)
        lines.extend(more_lines)
        arms.extend((split, cap) for cap in (0, best))
    write_csv(args.out / 'trackeval.csv', metrics)
    write_csv(args.out / 'counting_by_line.csv', lines)
    write_csv(args.out / 'counting.csv', [summarize(lines, *arm) for arm in arms])


if __name__ == '__main__':
    main()
