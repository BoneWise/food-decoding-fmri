"""NumPy re-implementation of foodpref.model.FMRIConvNet (eval mode) and a torch-free loader
for the frozen final.pt checkpoints. Used where torch is not installed.
Validated against results/reference/decoding/cnn/oof_predictions_k136.csv (see validate_cnn.py)."""
import pickle, zipfile, collections
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view, as_strided

_DT = {'FloatStorage': np.float32, 'DoubleStorage': np.float64, 'LongStorage': np.int64,
       'IntStorage': np.int32, 'HalfStorage': np.float16, 'BoolStorage': np.bool_, 'ByteStorage': np.uint8}

class _Dummy:
    def __init__(self, *a, **k): pass
    def __setstate__(self, s): self.__dict__['state'] = s

def _rebuild_tensor_v2(storage, offset, size, stride, *args, **kw):
    it = storage.itemsize
    if len(size) == 0:
        return storage[offset].copy()
    return np.array(as_strided(storage[offset:], shape=tuple(size), strides=tuple(s * it for s in stride)))

def load_pt(path):
    z = zipfile.ZipFile(path)
    root = z.namelist()[0].split('/')[0]
    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod == 'torch._utils' and name == '_rebuild_tensor_v2': return _rebuild_tensor_v2
            if mod == 'torch' and name in _DT: return name
            if mod == 'collections' and name == 'OrderedDict': return collections.OrderedDict
            if mod == 'builtins': return getattr(__import__('builtins'), name)
            return _Dummy
        def persistent_load(self, pid):
            _, stype, key, _loc, numel = pid
            dt = _DT[stype if isinstance(stype, str) else stype.__name__]
            return np.frombuffer(z.read(f'{root}/data/{key}'), dtype=dt)[:numel]
    return U(z.open(f'{root}/data.pkl')).load()

def find_state_dict(obj):
    if isinstance(obj, dict) and any(str(k).startswith('feature_extractor.') for k in obj): return obj
    if isinstance(obj, dict):
        for v in obj.values():
            r = find_state_dict(v)
            if r is not None: return r
    return None

def _fold_bn(sd, conv, bn, eps=1e-5):
    W = sd[f'{conv}.weight'].astype(np.float64); b = sd[f'{conv}.bias'].astype(np.float64)
    g = sd[f'{bn}.weight']; be = sd[f'{bn}.bias']; m = sd[f'{bn}.running_mean']; v = sd[f'{bn}.running_var']
    s = g / np.sqrt(v + eps)
    return (W * s[:, None, None, None, None]).astype(np.float32), ((b - m) * s + be).astype(np.float32)

class NPConvNet:
    """feature_extractor: conv(1->8,k7,s2,p0)+BN+ReLU, conv(8->16,k5,s2,p0)+BN+ReLU, conv(16->32,k3,s3,p1)+BN+ReLU;
    classifier: flatten -> linear(128) -> ReLU -> ReLU -> linear(1). Dropout is identity in eval."""
    def __init__(self, path):
        sd = find_state_dict(load_pt(path))
        self.W1, self.b1 = _fold_bn(sd, 'feature_extractor.0', 'feature_extractor.1')
        self.W2, self.b2 = _fold_bn(sd, 'feature_extractor.3', 'feature_extractor.4')
        self.W3, self.b3 = _fold_bn(sd, 'feature_extractor.6', 'feature_extractor.7')
        lin = sorted({k.rsplit('.', 1)[0] for k in sd if k.startswith('classifier.') and k.endswith('.weight')}, key=lambda s: int(s.split('.')[1]))
        self.L1w, self.L1b = sd[f'{lin[0]}.weight'].astype(np.float32), sd[f'{lin[0]}.bias'].astype(np.float32)
        self.L2w, self.L2b = sd[f'{lin[1]}.weight'].astype(np.float32), sd[f'{lin[1]}.bias'].astype(np.float32)

def patches(x, k, s, p):
    """x: (C,D,H,W) -> (P, C*k^3) in torch weight order (C,kd,kh,kw)."""
    if p: x = np.pad(x, ((0, 0), (p, p), (p, p), (p, p)))
    v = sliding_window_view(x, (k, k, k), axis=(1, 2, 3))[:, ::s, ::s, ::s]
    C, D, H, W = v.shape[:4]
    return np.ascontiguousarray(v.transpose(1, 2, 3, 0, 4, 5, 6)).reshape(D * H * W, C * k ** 3), (D, H, W)

def logits_many(vol, models):
    """vol: (97,115,97) preprocessed input; models: list of NPConvNet. Returns logits (len(models),)."""
    P1, sh1 = patches(vol[None].astype(np.float32), 7, 2, 0)
    W1 = np.concatenate([m.W1.reshape(8, -1) for m in models], 0)          # (8M, 343)
    A1 = P1 @ W1.T                                                        # (P, 8M)
    out = np.empty(len(models), dtype=np.float64)
    for j, m in enumerate(models):
        a = A1[:, 8 * j:8 * (j + 1)] + m.b1
        np.maximum(a, 0, out=a)
        a = a.T.reshape(8, *sh1)
        P2, sh2 = patches(a, 5, 2, 0)
        a2 = np.maximum(P2 @ m.W2.reshape(16, -1).T + m.b2, 0).T.reshape(16, *sh2)
        P3, sh3 = patches(a2, 3, 3, 1)
        a3 = np.maximum(P3 @ m.W3.reshape(32, -1).T + m.b3, 0).T.reshape(-1)  # (32*D*H*W) C-major flatten
        h = np.maximum(m.L1w @ a3 + m.L1b, 0)
        out[j] = float((m.L2w @ h + m.L2b)[0])
    return out

def preprocess(volume, brain_mask):
    """Exactly foodpref.dataset.FMRIBetaDataset._load_sample_tensor (z-score over finite brain voxels; zeros elsewhere)."""
    volume = np.asarray(volume, dtype=np.float32)
    fin = brain_mask & np.isfinite(volume)
    out = np.zeros_like(volume, dtype=np.float32)
    if fin.any():
        vals = volume[fin]; mean = float(vals.mean()); std = float(vals.std())
        if std > 0.0: out[fin] = (volume[fin] - mean) / std
    out[~brain_mask] = 0.0
    out[~np.isfinite(out)] = 0.0
    return out
