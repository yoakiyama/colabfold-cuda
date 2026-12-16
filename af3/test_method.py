"""Boltz-2 method-conditioning gate: parser, features, official embedding seam,
default regressions, MD folds, and method changes on batches and a server.

python af3/test_method.py --out=/tmp/method-gate --baseline=<original cf-af3>
    --baseline-featuriser=<original af3-featurise> --weights-dir=<cache>
    --fixture=<method_reference.py output> --kernel=<test_method_kernel binary>

The GPU gates use float32 for reproducibility; normal folds retain the default
fast path. Two visible GPUs are used for independent folds. No MD trajectory equivalence
or whole-model numerical equivalence to Boltz's Python implementation is claimed.
"""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEQ = 'GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--featuriser',type=Path,default=ROOT/'cpp/featurise/af3-featurise')
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--baseline-featuriser',type=Path,required=True)
    p.add_argument('--weights-dir',type=Path,required=True)
    p.add_argument('--boltz-weights',type=Path,help='Boltz-2 checkpoint (default: <weights-dir>/af3am-boltz2)')
    p.add_argument('--af3-weights',type=Path,help='AF3 checkpoint (default: <weights-dir>/af3am-af3)')
    p.add_argument('--boltz',type=Path,default=Path.home()/'boltz')
    p.add_argument('--fixture',type=Path)
    p.add_argument('--kernel',type=Path)
    p.add_argument('--inventory',type=Path)
    p.add_argument('--config',type=Path,help='optional fixture configuration (default: <out>/config.json if present)')
    p.add_argument('--cpu-only',action='store_true')
    args = p.parse_args()
    args.out = args.out.resolve();args.out.mkdir(parents=True,exist_ok=True)
    config_path=args.config or args.out/'config.json'
    config=json.loads(config_path.read_text()) if config_path.exists() else {}
    binary = ROOT/'cf-af3'
    feat = args.featuriser
    report = dict(cpu={},gpu={},folds={},scope='method-conditioning patch; no whole-model Python parity claim')
    devices = os.environ.get('CUDA_VISIBLE_DEVICES','0,1').split(',')

    def save():
        (args.out/'report.json').write_text(json.dumps(report,indent=2))

    def run(tag,cmd,gpu=0,ok=True):
        env = os.environ.copy();env['CUDA_VISIBLE_DEVICES']=devices[gpu]
        start=time.monotonic()
        result=subprocess.run([str(x) for x in cmd],env=env,capture_output=True,text=True,timeout=1800)
        text=result.stdout+result.stderr
        (args.out/(tag+'.log')).write_text(text)
        if ok and result.returncode:
            raise RuntimeError(tag+': '+text[-2500:])
        if not ok and not result.returncode:
            raise AssertionError(tag+' should have refused the input')
        return text,time.monotonic()-start

    def features(tag,method=None,family='boltz2',sequence=SEQ,a3m=None,tool=feat):
        target=args.out/'features'/tag
        cmd=[tool,target,'--no-weights','--family='+family,'--sequence='+sequence,'--seed=42','--max-msa=1024']
        if method is not None:cmd.append('--method='+method)
        if a3m is not None:cmd.append('--a3m='+a3m)
        run('features-'+tag,cmd)
        return target

    # Check the actual canonical table in the official checkout, without importing
    # unrelated training/chemistry dependencies.
    tree=ast.parse((args.boltz/'src/boltz/data/const.py').read_text())
    methods=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
                 and any(isinstance(t,ast.Name) and t.id=='method_types_ids' for t in n.targets)
                 and isinstance(n.value,ast.Dict))
    default=features('default')
    md=features('md','MD')
    xray=features('xray','x-ray diffraction')
    for i,(name,value) in enumerate(methods.items()):
        directory=features('method-'+str(i),name)
        index=(directory/'model.idx').read_text()
        assert re.search(r'^m batch.methodId '+str(value)+r'$',index,re.M),name
    for family in ['af3','chai1','protenix2','intellifold2','rosettafold3','opendde','openbind0','mol1']:
        text,_=run('refuse-'+family,[feat,args.out/'refused','--no-weights','--family='+family,
                     '--sequence='+SEQ,'--method=md'],ok=False)
        assert 'only by Boltz-2' in text
    for value in ['', 'typo']:
        run('refuse-method-'+(value or 'empty'),[feat,args.out/'refused','--no-weights','--family=boltz2',
            '--sequence='+SEQ,'--method='+value],ok=False)
    run('refuse-method-bare',[feat,args.out/'refused','--no-weights','--family=boltz2',
                            '--sequence='+SEQ,'--method'],ok=False)
    for family in ['boltz2','af3']:
        old=features('old-'+family,family=family,tool=args.baseline_featuriser)
        new=default if family=='boltz2' else features('new-af3',family='af3')
        for file in ['model.idx','model.bin','template.pdb']:
            assert (old/file).read_bytes()==(new/file).read_bytes(),(family,file)
    assert 'batch.methodId' not in (default/'model.idx').read_text()
    assert (md/'model.bin').read_bytes()==(xray/'model.bin').read_bytes()==(default/'model.bin').read_bytes()
    report['cpu']=dict(method_names=len(methods),categories=len(set(methods.values())),
                       non_boltz_refusals=8,invalid_value_refusals=3,
                       default_features_byte_identical_to_baseline=['boltz2','af3'],
                       method_changes_only_input_metadata=True)
    save();print('CPU method/feature gates passed',flush=True)
    if args.cpu_only:return
    assert len(devices)>=2,'This gate requests two GPUs'
    assert args.fixture and args.kernel

    run('official-kernel',[args.kernel,args.fixture])
    errors={}
    for category in range(12):
        expected=np.fromfile(args.fixture/f'official-{category}.bin',dtype='<f4')
        got=np.fromfile(args.fixture/f'native-{category}.bin',dtype='<f4')
        np.testing.assert_allclose(got,expected,atol=2e-6,rtol=1e-5)
        errors[str(category)]=float(np.max(np.abs(got-expected)))
    report['gpu']['official_input_embedder_max_abs_errors']=errors
    save();print('Official embedding seam passed, max error',max(errors.values()),flush=True)

    # The low-level interface loads explicitly supplied bundles and prepared inputs.
    boltz_bundle=args.boltz_weights or args.weights_dir/'af3am-boltz2'
    af3_bundle=args.af3_weights or args.weights_dir/'af3am-af3'
    protocol=['--exact','--steps=200','--recycles=3','--samples=5','--update=euler','--schedule=karras','--seed=42']

    def atoms(path):
        return [line for line in path.read_text().splitlines() if line.startswith(('ATOM','HETATM'))]

    def validate(path,n):
        lines=atoms(path)
        assert sum(x[12:16].strip()=='CA' for x in lines)==n,path
        assert np.isfinite(np.array([[float(x[a:b]) for a,b in [(30,38),(38,46),(46,54)]] for x in lines])).all(),path

    def fold(tag,directory,tool=binary,gpu=1,family='boltz2',n=len(SEQ),samples=5,cap=None,bundle_override=None):
        output=args.out/(tag+'.pdb')
        bundle=boltz_bundle if family=='boltz2' else af3_bundle
        if bundle_override is not None:bundle=Path(bundle_override)
        flags=[f for f in protocol if not f.startswith('--samples=')]+['--samples='+str(samples)]
        if cap is not None:flags.append('--max-parallel-samples='+str(cap))
        log,seconds=run(tag,[tool,directory,'--weights='+str(bundle),'--family='+family,
                             *flags,'--out='+str(output)],gpu)
        assert f'(200 steps x {samples})' in log and '(4 passes)' in log
        for k in range(samples):validate(args.out/f'{tag}_sample{k}.pdb',n)
        report['folds'][tag]=dict(wall_seconds=seconds,fold_summary=next(x for x in log.splitlines() if x.startswith('fold 1:')),
                                  residues=n,samples=samples,bundle=str(bundle))
        if cap is not None:
            counts=[int(x) for x in re.findall(r'diffusion batch \d+: (\d+) samples',log)]
            assert counts and max(counts)<=cap and sum(counts)==samples,counts
            report['folds'][tag]['batch_sizes']=counts
        else:
            assert 'diffusion batch ' not in log,'an uncapped fold used the opt-in batching path'
        save()
        return output

    # Prime the blob's decompressed cache once, then compare independent processes
    # on the two visible GPUs. The baseline binary is held unchanged throughout.
    old_xray=fold('old-xray',default,tool=args.baseline,gpu=0)
    with ThreadPoolExecutor(max_workers=2) as pool:
        left=pool.submit(fold,'old-af3',args.out/'features/old-af3',tool=args.baseline,gpu=0,family='af3')
        right=pool.submit(fold,'new-xray-default',default,gpu=1)
        old_af3,new_xray=left.result(),right.result()
    new_af3=fold('new-af3',args.out/'features/new-af3',gpu=0,family='af3')
    explicit_xray=fold('new-xray-explicit',xray)
    new_md=fold('new-md',md)
    repeated_md=fold('new-md-repeat',md)
    for k in range(5):
        def sample(base):return base.with_name(base.stem+f'_sample{k}.pdb')
        assert atoms(sample(old_xray))==atoms(sample(new_xray))==atoms(sample(explicit_xray)),('X-ray regression',k)
        assert atoms(sample(old_af3))==atoms(sample(new_af3)),('AF3 regression',k)
        assert atoms(sample(new_md))==atoms(sample(repeated_md)),('MD repeatability',k)
    assert atoms(new_md)!=atoms(new_xray),'MD and X-ray unexpectedly identical'
    report['gpu'].update(xray_default_unchanged=True,explicit_xray_equals_default=True,
                         af3_unchanged=True,md_repeatable=True,md_changes_prediction=True)
    save();print('Default/MD full-protocol folds passed',flush=True)

    capped=fold('md-capped-17',md,samples=17,cap=5)
    for k in range(5):
        assert atoms(capped.with_name(capped.stem+f'_sample{k}.pdb'))==atoms(new_md.with_name(new_md.stem+f'_sample{k}.pdb'))
    report['gpu']['bounded_ensemble']=dict(samples=17,batch_sizes=[5,5,5,2],first_five_match_five_sample_run=True)
    for value in ['0','-1','abc','2.5']:
        run('invalid-sample-cap-'+value,[binary,default,'--weights='+str(boltz_bundle),'--family=boltz2',
            '--max-parallel-samples='+value],ok=False)
    save();print('Bounded sample batches passed',flush=True)

    # A malformed prepared input must be refused before indexing the embedding.
    for value in ['-1','12','0.5']:
        bad=args.out/'features'/('invalid-'+value);bad.mkdir(exist_ok=True)
        if not (bad/'model.bin').exists():
            (bad/'model.bin').symlink_to((default/'model.bin').resolve())
        (bad/'model.idx').write_text((default/'model.idx').read_text()+'m batch.methodId '+value+'\n')
        text,_=run('invalid-metadata-'+value,[binary,bad,'--weights='+str(boltz_bundle),'--family=boltz2',
                     '--exact','--steps=1','--recycles=0','--out='+str(args.out/'invalid.pdb')],ok=False)
        assert 'invalid Boltz-2 batch.methodId' in text

    # Public front end, a batch, and MD -> X-ray -> default -> MD on a resident
    # model: a prior input's method must never become the next input's default.
    short=['--exact','--steps=25','--recycles=0','--samples=1','--update=euler','--schedule=karras','--seed=42']
    common=['--model=boltz2','--weights-dir='+str(args.weights_dir),*short]
    cold={}
    for method in ['md','x-ray diffraction']:
        tag='cold-'+('md' if method=='md' else 'xray');output=args.out/(tag+'.pdb')
        run(tag,[binary,*common,'--sequence='+SEQ,'--method='+method,'--out='+str(output)])
        cold[method]=atoms(output)
    requests=[('md','md'),('xray','x-ray diffraction'),('default',None),('md-again','md')]
    batch=args.out/'batch.txt'
    batch.write_text(''.join(str(args.out/('batch-'+name+'.pdb'))+' --sequence='+SEQ+' --seed=42'+
                           (' "--method='+method+'"' if method else '')+'\n' for name,method in requests))
    run('batch',[binary,*common,'--batch='+str(batch)])
    for name,method in requests:assert atoms(args.out/('batch-'+name+'.pdb'))==cold[method or 'x-ray diffraction']
    serve=args.out/'server'
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=devices[1]
    with (args.out/'server.log').open('w') as log:
        server=subprocess.Popen([str(binary),*common,'--serve='+str(serve)],env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            start=time.monotonic()
            while 'serving' not in (args.out/'server.log').read_text():
                if server.poll() is not None:raise RuntimeError('resident server exited')
                if time.monotonic()-start>90:raise TimeoutError('resident server startup')
                time.sleep(.2)
            for name,method in requests:
                output=args.out/('served-'+name+'.pdb')
                flags=['--method='+method] if method else []
                if name=='md':flags.append('--max-parallel-samples=3')
                served_log,_=run('served-'+name,[binary,'--server='+str(serve),'--sequence='+SEQ,'--seed=42',*flags,'--out='+str(output)])
                assert atoms(output)==cold[method or 'x-ray diffraction'],name
                assert ('(limit 3)' in served_log)==(name=='md'),'served sample cap leaked between requests'
        finally:
            server.terminate();server.wait(timeout=30)
    report['gpu'].update(invalid_metadata_refused=3,batch_methods_match_cold=True,
                         served_md_xray_default_md_match_cold=True)
    report['gpu']['served_sample_cap_reset']=True
    save();print('Batch and resident method isolation passed',flush=True)

    if args.inventory:
        rows=json.loads(args.inventory.read_text())
        picks=[next(r for r in rows if r['target']==target) for target in ['P62593_16','P28366_07']]
        dirs=[features('benchmark-'+r['target'],'md',sequence=r['sequence'],a3m=r['a3m']) for r in picks]
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(fold,'benchmark-md-'+r['target'],directory,gpu=i,n=r['length'])
                  for i,(r,directory) in enumerate(zip(picks,dirs))]
            for job in jobs:job.result()
        report['gpu']['benchmark_lengths_passed']=[r['length'] for r in picks]
        if 'full_precision_bundle' in config:
            full=Path(config['full_precision_bundle'])
            started=time.monotonic()
            while not (full/'boltz2.bin.zst').exists():
                if time.monotonic()-started>900:raise TimeoutError('full-precision weight download')
                time.sleep(1)
            # Prime the decompressed full-precision cache before concurrent reads.
            fold('fullprecision-prime',md,gpu=0,cap=5,bundle_override=full)
            with ThreadPoolExecutor(max_workers=2) as pool:
                large=None
                if config.get('large_ensemble_samples'):
                    large=pool.submit(fold,'fullprecision-ensemble',md,gpu=0,cap=5,
                                      samples=int(config['large_ensemble_samples']),bundle_override=full)
                jobs=[pool.submit(fold,'benchmark-md-full-'+r['target'],directory,
                                  gpu=1 if large else i,n=r['length'],cap=5,bundle_override=full)
                      for i,(r,directory) in enumerate(zip(picks,dirs))]
                for job in jobs:job.result()
                if large:
                    large.result()
                    count=int(config['large_ensemble_samples'])
                    coordinates={hashlib.sha256('\n'.join(line[:54] for line in atoms(args.out/f'fullprecision-ensemble_sample{k}.pdb')).encode()).hexdigest()
                                 for k in range(count)}
                    assert len(coordinates)==count,'exact duplicate coordinate sets in ensemble'
                    report['gpu']['full_precision_ensemble_samples_passed']=count
                    report['gpu']['full_precision_distinct_coordinate_sets']=len(coordinates)
            report['gpu']['full_precision_benchmark_lengths_passed']=[r['length'] for r in picks]
    report['status']='passed';save();print('METHOD CONDITIONING GATE PASSED',flush=True)


if __name__=='__main__':
    main()
