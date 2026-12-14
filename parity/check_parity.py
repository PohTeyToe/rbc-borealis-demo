"""Runs RBC Borealis's own selection code on the inputs scripts/export-parity.ts wrote,
and compares its picks with this port's.

Usage:
  git clone https://github.com/BorealisAI/uherding
  python check_parity.py <uherding clone> <folder from export-parity.ts>

Needs numpy, torch (CPU is fine), scikit-learn, tqdm, yacs. Their code hard-codes
'cuda'; the shims below send those calls to the CPU and change nothing else.
The classifier is a stand-in that returns this port's logits and features, so the test
covers the selection step (kernel, adaptive radius, margin uncertainty, greedy herding)
and the temperature search, not their network training.
"""
import json
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

repo, inp = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(repo, 'deep-al'))

_to = torch.Tensor.to


def _cpu(x):
    if isinstance(x, str) and x.startswith('cuda'):
        return 'cpu'
    if isinstance(x, torch.device) and x.type == 'cuda':
        return torch.device('cpu')
    return x


def to(self, *a, **k):
    a = tuple(_cpu(x) for x in a)
    if 'device' in k:
        k['device'] = _cpu(k['device'])
    return _to(self, *a, **k)


torch.Tensor.to = to
torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self
torch.cuda.empty_cache = lambda: None

from pycls.al.herding import Herding  # noqa: E402
from pycls.al.uherding import UHerding  # noqa: E402
from pycls.calibration.temperature_scaling import obtain_temperature  # noqa: E402


class Cfg(dict):
    def __getattr__(self, k):
        return self[k]

    def __setattr__(self, k, v):
        self[k] = v


spec = json.load(open(os.path.join(inp, 'cases.json')))
n, d, C = spec['n'], spec['d'], spec['classes']
feats = np.fromfile(os.path.join(inp, 'feats.f32'), dtype=np.float32).reshape(n, d)


class Model:
    """Stand-in classifier: looks up this port's logits and features by pool index."""

    def __init__(self, logits):
        self.logits = torch.from_numpy(logits)
        self.feats = torch.from_numpy(feats)

    def eval(self):
        return self

    def to(self, *_a, **_k):
        return self

    def __call__(self, x, y=None):
        i = x.long()
        return {'preds': self.logits[i], 'features': self.feats[i]}


class Loader:
    def __init__(self, batches):
        self.batches = batches
        self.dataset = SimpleNamespace()

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


class DataObj:
    def getSequentialDataLoader(self, indexes, batch_size, data):
        idx = torch.as_tensor(np.asarray(indexes, dtype=np.int64))
        return Loader([(idx[i:i + batch_size], idx[i:i + batch_size]) for i in range(0, len(idx), batch_size)])


tmp = tempfile.mkdtemp()


def cfg_for(temp, adaptive):
    return Cfg(
        DATASET=Cfg(NAME='mnist'), RNG_SEED=1, EXP_DIR=tmp, NUM_GPUS=1,
        TRAIN=Cfg(BATCH_SIZE=128),
        MODEL=Cfg(LOSS_FUN='ce', NUM_CLASSES=C),
        ACTIVE_LEARNING=Cfg(UNC_FEATURE='classifier', FEATURE='classifier', UNC_TRANS_FN='identity',
                            SAMPLING_FN='uherding_margin', NORMALIZE=False, ADAPTIVE_DELTA=adaptive, TEMP=temp),
        COVERAGE_PATH=os.path.join(tmp, 'cov.pkl'), UNCERTAINTY_PATH=os.path.join(tmp, 'unc.pkl'),
        INDICES_PATH=os.path.join(tmp, 'idx.pkl'), LOGIT_PATH=os.path.join(tmp, 'logit.pkl'),
    )


ok = True
for c in spec['cases']:
    lSet = np.array(c['lSet'], dtype=np.int64)
    uSet = np.array(sorted(set(range(n)) - set(c['lSet'])), dtype=np.int64)
    dataset = list(range(n))
    if c['kind'] == 'maxherding':
        model = Model(np.zeros((n, C), dtype=np.float32))
        h = Herding(cfg_for(1.0, False), lSet, uSet, budgetSize=len(c['picks']), delta=c['delta'],
                    clf_model=model, dataObj=DataObj(), dataset=dataset, kernel='rbf', device='cpu', permute=False)
        theirs, _ = h.select_samples()
        label = 'MaxHerding, first round'
        extra = ''
    else:
        logits = np.fromfile(os.path.join(inp, c['logits']), dtype=np.float32).reshape(n, C)
        # their temperature search on this port's held-out logits
        vl = torch.tensor(c['valLogits'], dtype=torch.float32)
        vy = torch.tensor(c['valLabels'], dtype=torch.int64)
        val_model = lambda x, y=None: {'preds': vl[x.long()]}  # noqa: E731
        val_loader = Loader([(torch.arange(len(vy)), vy)])
        their_temp = float(obtain_temperature(cfg_for(1.0, True), val_model, val_loader, temps=[], verbose=False))
        h = UHerding(cfg_for(c['temp'], True), lSet, uSet, budgetSize=len(c['picks']), delta=1.0,
                     clf_model=Model(logits), dataObj=DataObj(), dataset=dataset, kernel='rbf', device='cpu', permute=False)
        theirs, _ = h.select_samples()
        label = f"UHerding, round {c['round']} ({len(lSet)} labels in hand)"
        temp_ok = abs(their_temp - c['temp']) < 1e-6
        delta_ok = abs(h.delta - c['delta']) < 1e-5
        ok = ok and temp_ok and delta_ok
        extra = (f" | temperature theirs {their_temp:.1f} ours {c['temp']:.1f} {'same' if temp_ok else 'DIFFERENT'}"
                 f" | radius theirs {h.delta:.6f} ours {c['delta']:.6f} {'same' if delta_ok else 'DIFFERENT'}")
    theirs = [int(x) for x in theirs]
    same = theirs == c['picks']
    ok = ok and same
    print(f"{label}: picks {'IDENTICAL' if same else 'DIFFERENT'}{extra}")
    if not same:
        print('  theirs', theirs)
        print('  ours  ', c['picks'])

print('ALL MATCH' if ok else 'MISMATCH')
sys.exit(0 if ok else 1)
