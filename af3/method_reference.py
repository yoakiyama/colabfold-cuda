"""Fixtures from the *official* Boltz-2 InputEmbedder.forward, with fixed protein
features and a fixed atom-encoder output to isolate the fused conditioning seam.
Uses Boltz's actual Python module, not a copied embedding implementation.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--boltz', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.boltz.resolve()/'src'))
    import torch
    from torch import nn
    from boltz.model.modules.trunkv2 import InputEmbedder

    torch.set_num_threads(1)
    rng = np.random.default_rng(20261125)
    n, C = 7, 384
    arrays = {name: rng.normal(0, .2, size=shape).astype('<f4') for name, shape in {
        'atom':(n,C), 'w_res':(31,C), 'w_prof':(32,C),
        'w_mol':(4,C), 'w_method':(12,C), 'w_mod':(2,C)}.items()}
    arrays['aatype'] = np.array([0,3,7,13,18,20,1], dtype='<i4')
    arrays['is_modified'] = np.array([0,0,1,0,1,0,0], dtype='<i4')
    profile = rng.random((n,31)).astype('<f4')
    arrays['profile'] = profile / profile.sum(axis=-1,keepdims=True)
    arrays['deletion_mean'] = rng.random(n).astype('<f4')

    def linear(weights):
        return nn.Linear(weights.shape[0], weights.shape[1], bias=False).requires_grad_(False)

    ref = SimpleNamespace(
        atom_encoder=lambda feats:(None,None,None,None),
        atom_enc_proj_z=lambda p:None,
        atom_attention_encoder=lambda **kwargs:(torch.from_numpy(arrays['atom'])[None],None,None,None),
        res_type_encoding=linear(arrays['w_res']),
        msa_profile_encoding=linear(arrays['w_prof']),
        method_conditioning_init=nn.Embedding(12,C),
        modified_conditioning_init=nn.Embedding(2,C),
        mol_type_conditioning_init=nn.Embedding(4,C),
        add_method_conditioning=True, add_modified_flag=True,
        add_cyclic_flag=False, add_mol_type_feat=True)
    with torch.no_grad():
        ref.res_type_encoding.weight.copy_(torch.from_numpy(arrays['w_res'].T))
        ref.msa_profile_encoding.weight.copy_(torch.from_numpy(arrays['w_prof'].T))
        ref.method_conditioning_init.weight.copy_(torch.from_numpy(arrays['w_method']))
        ref.modified_conditioning_init.weight.copy_(torch.from_numpy(arrays['w_mod']))
        ref.mol_type_conditioning_init.weight.copy_(torch.from_numpy(arrays['w_mol']))
        feats = dict(res_type=nn.functional.one_hot(torch.from_numpy(arrays['aatype'].astype('int64')),31)[None],
                     profile=torch.from_numpy(arrays['profile'])[None],
                     deletion_mean=torch.from_numpy(arrays['deletion_mean'])[None],
                     modified=torch.from_numpy(arrays['is_modified'].astype('int64'))[None],
                     mol_type=torch.zeros((1,n),dtype=torch.long))
        args.out.mkdir(parents=True,exist_ok=True)
        for name, array in arrays.items():
            array.tofile(args.out/(name+'.bin'))
        for method in range(12):
            feats['method_feature'] = torch.full((1,n),method,dtype=torch.long)
            result = InputEmbedder.forward(ref, feats)
            result.numpy().astype('<f4').tofile(args.out/f'official-{method}.bin')
    (args.out/'dims.txt').write_text(f'{n} {C}\n')
    (args.out/'reference.json').write_text(json.dumps(dict(
        implementation=str(args.boltz/'src/boltz/model/modules/trunkv2.py'),
        function='InputEmbedder.forward', torch=torch.__version__,
        scope='protein conditioning with fixed atom-encoder output; not whole-model parity',
        tokens=n,channels=C,methods=12),indent=2))
    print('official Boltz-2 method-conditioning fixtures written',flush=True)


if __name__ == '__main__':
    main()
