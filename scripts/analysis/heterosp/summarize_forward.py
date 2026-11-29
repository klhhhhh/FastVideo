#!/usr/bin/env python3
"""Summarize H3 CUDA stage logs and per-rank weight transfer timelines."""

import argparse
import json
from pathlib import Path
from statistics import median


def overlap_ms(left, right):
    """Intersect ordered, disjoint intervals from two streams."""
    a, b = sorted(left), sorted(right)
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        start_a, end_a = a[i]
        start_b, end_b = b[j]
        total += max(0.0, min(end_a, end_b) - max(start_a, start_b))
        if end_a < end_b:
            i += 1
        else:
            j += 1
    return total


def weight_summary(prefetch, waiting):
    row = {}
    for key, spans in (('prefetch', prefetch), ('weight_ready', waiting)):
        row[key + '_device_ms'] = sum(span['end_ms'] - span['start_ms'] for span in spans)
        row[key + '_host_ms'] = sum(span['cpu_ms'] for span in spans)
        row[key + '_bytes'] = sum(span['bytes'] for span in spans)
    return row


def timeline_summary(record):
    row = {key: record[key] for key in ('variant', 'placement', 'repeat', 'rank', 'blocks', 'denoise_s')}
    prefetch = [span for span in record['weight_spans'] if span['kind'] == 'prefetch']
    waiting = [span for span in record['weight_spans'] if span['kind'] == 'ready_wait']
    row.update(weight_summary(prefetch, waiting))
    copies = [(span['start_ms'], span['end_ms']) for span in prefetch]
    kv = [(span['start_ms'], span['end_ms']) for span in record['kv_spans']]
    row['kv_prefetch_intersection_ms'] = overlap_ms(kv, copies)
    row['kv_spans_with_prefetch_overlap'] = sum(overlap_ms([item], copies) > 0 for item in kv)
    row['kv_spans'] = len(kv)
    row['kv_span_median_ms'] = median(b - a for a, b in kv) if kv else None
    if kv:
        layer_kv = [{'step': span['step'], 'layer': span['layer'], 'duration_ms': span['end_ms'] - span['start_ms'],
                     'intersects_prefetch': overlap_ms([(span['start_ms'], span['end_ms'])], copies) > 0}
                    for span in record['kv_spans']]
        for overlap in (True, False):
            values = [span['duration_ms'] for span in layer_kv if span['intersects_prefetch'] == overlap]
            row['kv_median_with_prefetch_ms' if overlap else 'kv_median_without_prefetch_ms'] = (
                median(values) if values else None)
    row['forwards'] = []
    for step in range(4):
        summary = weight_summary([span for span in prefetch if span['step'] == step],
                                 [span for span in waiting if span['step'] == step])
        step_kv = [(span['start_ms'], span['end_ms']) for span in record['kv_spans'] if span['step'] == step]
        row['forwards'].append(dict(step=step, **summary, kv_prefetch_intersection_ms=overlap_ms(step_kv, copies)))
    return row


def run_key(row):
    return row['placement'], row['variant'], row['repeat']


def read_log(path):
    records = {}
    active = None
    for line in path.read_text().splitlines():
        for marker in ('H3_PROFILE_RUN', 'H3_PROFILE_DONE', 'H3_LAYER_MS', 'H3_RING_STATS'):
            if marker + ' ' not in line:
                continue
            data = json.loads(line.split(marker + ' ', 1)[1])
            if marker == 'H3_PROFILE_RUN':
                active = run_key(data)
                if active in records:
                    raise ValueError(f'Duplicate run {active}')
                records[active] = dict(**data, layers=[], ring=[])
            elif marker == 'H3_PROFILE_DONE':
                key = 'request_through_denoise_s' if 'request_through_denoise_s' in data else 'generation_s'
                records[run_key(data)][key] = data[key]
            elif marker == 'H3_LAYER_MS':
                records[active]['layers'].append(data)
            else:
                records[active]['ring'].append(data)
            break
    return records


def stage_totals(layers):
    totals = {}
    for layer in layers:
        for stage, value in layer.items():
            if stage not in ('rank', 'step', 'layer'):
                totals[stage] = totals.get(stage, 0.0) + value
    return totals


def summarize_rank(layers, ring, row):
    steps = {layer['step'] for layer in layers}
    layer_steps = {(layer['step'], layer['layer']) for layer in layers}
    expected = {(step, block) for step in range(4) for block in range(row['blocks'])}
    if steps != set(range(4)) or layer_steps != expected or len(layers) != len(expected):
        raise ValueError(f'Missing or duplicate layer profiles for {row}')
    if len(ring) != len(layers) or {(layer['step'], layer['layer']) for layer in ring} != expected:
        raise ValueError(f'Missing or duplicate Ring stats for {row}')
    phases = {}
    for layer in ring:
        for phase in layer['phases']:
            totals_by_phase = phases.setdefault(phase['label'], {'calls': 0, 'bytes_sent': 0, 'bytes_recv': 0})
            totals_by_phase['calls'] += 1
            totals_by_phase['bytes_sent'] += phase['bytes_sent']
            totals_by_phase['bytes_recv'] += phase['bytes_recv']
    for forward in row['forwards']:
        step = forward['step']
        forward['stage_ms'] = stage_totals(l for l in layers if l['step'] == step)
        forward['ring_sent_bytes'] = sum(l['bytes_sent'] for l in ring if l['step'] == step)
        forward['ring_received_bytes'] = sum(l['bytes_recv'] for l in ring if l['step'] == step)
    row.update(layer_forwards=len(layers), stage_ms=stage_totals(layers),
               ring_phases=phases,
               ring_sent_bytes=sum(layer['bytes_sent'] for layer in ring),
               ring_received_bytes=sum(layer['bytes_recv'] for layer in ring))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    runs = read_log(args.run / 'profile.log')
    timelines = {}
    for path in sorted(args.run.glob('timeline-rank*.jsonl')):
        for line in path.read_text().splitlines():
            row = timeline_summary(json.loads(line))
            timelines.setdefault(run_key(row), []).append(row)
    output = []
    for key, run in runs.items():
        profiles = timelines[key]
        timing_key = 'request_through_denoise_s' if run.get('denoise_only') else 'generation_s'
        if timing_key not in run or sorted(row['rank'] for row in profiles) != [0, 1]:
            raise ValueError(f'Incomplete two-rank profile for {key}')
        layers, ring = run.pop('layers'), run.pop('ring')
        if run['spans']:
            for profile in profiles:
                rank = profile['rank']
                summarize_rank([layer for layer in layers if layer['rank'] == rank],
                               [layer for layer in ring if layer['rank'] == rank], profile)
        output.append(dict(**run, max_rank_denoise_s=max(row['denoise_s'] for row in profiles), ranks=profiles))
    args.output.write_text(json.dumps(output, indent=2) + '\n')


if __name__ == '__main__':
    main()
