"""Regression gate for the optional diffusion sample cap, using one visible GPU.

python af3/test_batching.py --binary=./cf-af3 --baseline=/path/to/upstream/cf-af3 \
    --weights=/path/to/af3am-boltz2 --out=/tmp/batching-gate

--cpu-only checks the actual CLI parser without loading weights or using a GPU.
The GPU checks use float32 for reproducibility; normal folds retain the fast path.
Inputs use the model's default conditioning, with no method-selection dependency.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEQ = 'GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=ROOT/'cf-af3')
    parser.add_argument('--baseline', type=Path, help='unmodified upstream binary')
    parser.add_argument('--featuriser', type=Path, default=ROOT/'cpp/featurise/af3-featurise')
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--family', default='boltz2')
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--recycles', type=int, default=3)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cpu-only', action='store_true')
    args = parser.parse_args()
    if not args.cpu_only and (args.baseline is None or args.weights is None):
        parser.error('GPU checks require --baseline and --weights')
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    binary = args.binary.resolve()
    weights = args.weights.resolve() if args.weights else args.out/'unused-weights'
    features = args.out/'features'
    report = {'cpu': {}, 'gpu': {}, 'folds': {}}

    def save():
        (args.out/'report.json').write_text(json.dumps(report, indent=2))

    def run(tag, command, ok=True):
        result = subprocess.run([str(x) for x in command], capture_output=True,
                                text=True, timeout=1800)
        log = result.stdout + result.stderr
        (args.out/(tag+'.log')).write_text(log)
        if ok and result.returncode:
            raise RuntimeError(tag+': '+log[-2500:])
        if not ok and not result.returncode:
            raise AssertionError(tag+' should have refused the input')
        return log

    help_text = run('help', [binary, '--help'])
    assert '--max-parallel-samples=N' in help_text
    invalid = ['', '0', '-1', 'abc', '2.5', '2147483648']
    for value in invalid:
        log = run('invalid-cap-'+(value or 'empty'),
                  [binary, features, '--weights='+str(weights), '--family='+args.family,
                   '--max-parallel-samples='+value], ok=False)
        assert 'takes a positive integer' in log
    report['cpu']['invalid_caps_refused'] = invalid
    report['status'] = 'cpu checks passed'
    save()
    print('CPU sample-cap parser gates passed', flush=True)
    if args.cpu_only:
        return

    run('features', [args.featuriser.resolve(), features, '--no-weights',
                     '--family='+args.family, '--sequence='+SEQ, '--seed=42', '--max-msa=1024'])
    settings = ['--exact', '--seed=42', '--steps='+str(args.steps),
                '--recycles='+str(args.recycles), '--update=euler', '--schedule=karras']

    def atoms(path):
        return [line for line in path.read_text().splitlines()
                if line.startswith(('ATOM', 'HETATM'))]

    def sample(path, index):
        return path.with_name(path.stem+f'_sample{index}.pdb')

    def validate(path, count):
        for index in range(count):
            records = atoms(sample(path, index))
            assert sum(line[12:16].strip() == 'CA' for line in records) == len(SEQ)
            xyz = np.array([[float(line[a:b]) for a, b in [(30, 38), (38, 46), (46, 54)]]
                            for line in records])
            assert np.isfinite(xyz).all(), path

    def check_batches(log, count, cap):
        sizes = [int(n) for n in re.findall(r'diffusion batch \d+: (\d+) samples', log)]
        if cap is None:
            assert not sizes, 'an uncapped fold used the opt-in batching path'
        else:
            assert sizes and max(sizes) <= cap and sum(sizes) == count, sizes
        return sizes

    def fold(tag, count=5, cap=None, tool=binary):
        output = args.out/(tag+'.pdb')
        flags = ['--max-parallel-samples='+str(cap)] if cap is not None else []
        log = run(tag, [tool, features, '--weights='+str(weights), '--family='+args.family,
                        *settings, '--samples='+str(count), *flags, '--out='+str(output)])
        validate(output, count)
        sizes = check_batches(log, count, cap)
        report['folds'][tag] = {'samples': count, 'batch_sizes': sizes}
        save()
        return output

    baseline = fold('upstream-default', tool=args.baseline.resolve())
    default = fold('default')
    capped = fold('capped-17', count=17, cap=5)
    large_cap = fold('cap-above-count', cap=32)
    for index in range(5):
        assert atoms(sample(baseline, index)) == atoms(sample(default, index))
        assert atoms(sample(capped, index)) == atoms(sample(default, index))
        assert atoms(sample(large_cap, index)) == atoms(sample(default, index))
    assert report['folds']['capped-17']['batch_sizes'] == [5, 5, 5, 2]
    report['gpu'].update(default_matches_upstream=True, all_17_samples_finite=True,
                         first_five_match_default=True, cap_above_count_matches_default=True)
    save()

    # Each served job must start with the server's own uncapped default.
    serve = args.out/'server'
    command = [str(binary), '--model='+args.family, '--weights='+str(weights),
               *settings, '--samples=5', '--serve='+str(serve)]
    with (args.out/'server.log').open('w') as stream:
        server = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        try:
            started = time.monotonic()
            while 'serving' not in (args.out/'server.log').read_text():
                if server.poll() is not None:
                    raise RuntimeError('resident server exited')
                if time.monotonic()-started > 90:
                    raise TimeoutError('resident server startup')
                time.sleep(.2)
            for tag, cap in [('served-capped', 2), ('served-default', None)]:
                output = args.out/(tag+'.pdb')
                flags = ['--max-parallel-samples='+str(cap)] if cap is not None else []
                log = run(tag, [binary, '--server='+str(serve), '--sequence='+SEQ,
                                '--seed=42', '--max-msa=1024', *flags, '--out='+str(output)])
                validate(output, 5)
                check_batches(log, 5, cap)
                if cap is None:
                    for index in range(5):
                        assert atoms(sample(output, index)) == atoms(sample(default, index))
        finally:
            server.terminate()
            server.wait(timeout=30)
    report['gpu']['served_cap_reset'] = True
    report['status'] = 'passed'
    save()
    print('SAMPLE BATCHING GATE PASSED', flush=True)


if __name__ == '__main__':
    main()
