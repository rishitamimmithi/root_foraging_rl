"""Run a trained Stable-Baselines3 PPO MlpPolicy with plain NumPy (no PyTorch needed).

Reads model.zip -> policy.pth (a PyTorch zip archive) with a small custom unpickler,
then evaluates the actor MLP:  obs -> [Linear, tanh] x2 -> action_net -> argmax.
Used to evaluate models on machines without PyTorch and to export weights for the
browser simulator. Verified against SB3 evaluation logs (see tests/test_np_policy.py).
"""
from __future__ import annotations

import io
import json
import pickle
import zipfile
from collections import OrderedDict

import numpy as np

_DTYPES = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
           "LongStorage": np.int64, "IntStorage": np.int32, "BoolStorage": np.bool_}


class _StorageType:
    def __init__(self, name):
        self.dtype = _DTYPES[name]


def _rebuild_tensor_v2(storage, offset, size, stride, *args, **kwargs):
    arr, dtype = storage
    item = np.dtype(dtype).itemsize
    if len(size) == 0:
        return arr[offset].copy()
    return np.lib.stride_tricks.as_strided(
        arr[offset:], shape=tuple(size), strides=tuple(s * item for s in stride)).copy()


def _rebuild_parameter(data, *args, **kwargs):
    return data


def load_state_dict(pth_bytes: bytes) -> dict:
    zf = zipfile.ZipFile(io.BytesIO(pth_bytes))
    root = zf.namelist()[0].split("/")[0]

    class U(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "collections" and name == "OrderedDict":
                return OrderedDict
            if module == "torch._utils" and name == "_rebuild_tensor_v2":
                return _rebuild_tensor_v2
            if module == "torch._utils" and name == "_rebuild_parameter":
                return _rebuild_parameter
            if module == "torch" and name in _DTYPES:
                return _StorageType(name)
            raise pickle.UnpicklingError(f"unsupported {module}.{name}")

        def persistent_load(self, pid):
            _, stype, key, _loc, numel = pid
            raw = zf.read(f"{root}/data/{key}")
            return np.frombuffer(raw, dtype=stype.dtype), stype.dtype

    return U(io.BytesIO(zf.read(f"{root}/data.pkl"))).load()


class NumpyPPOPolicy:
    """Deterministic (argmax) PPO actor. Callable obs -> action, like SB3Policy."""

    def __init__(self, model_zip: str):
        with zipfile.ZipFile(model_zip) as z:
            sd = load_state_dict(z.read("policy.pth"))
        self.sd = sd
        idx = sorted({int(k.split(".")[2]) for k in sd if k.startswith("mlp_extractor.policy_net.")})
        self.layers = [(sd[f"mlp_extractor.policy_net.{i}.weight"].astype(np.float64),
                        sd[f"mlp_extractor.policy_net.{i}.bias"].astype(np.float64)) for i in idx]
        self.out = (sd["action_net.weight"].astype(np.float64), sd["action_net.bias"].astype(np.float64))

    def reset(self):
        pass

    def logits(self, obs):
        h = np.asarray(obs, dtype=np.float64)
        for W, b in self.layers:
            h = np.tanh(W @ h + b)
        W, b = self.out
        return W @ h + b

    def __call__(self, obs):
        return int(np.argmax(self.logits(obs)))

    def to_json(self):
        r = lambda a: np.round(a, 6).tolist()  # noqa: E731
        return {"layers": [{"W": r(W), "b": r(b)} for W, b in self.layers],
                "out": {"W": r(self.out[0]), "b": r(self.out[1])}}


class NumpyDQNPolicy:
    """Greedy policy of a Stable-Baselines3 DQN MlpPolicy (q_net: Linear-ReLU-...-Linear)."""

    def __init__(self, model_zip: str):
        with zipfile.ZipFile(model_zip) as z:
            sd = load_state_dict(z.read("policy.pth"))
        idx = sorted({int(k.split(".")[2]) for k in sd if k.startswith("q_net.q_net.")})
        self.layers = [(sd[f"q_net.q_net.{i}.weight"].astype(np.float64),
                        sd[f"q_net.q_net.{i}.bias"].astype(np.float64)) for i in idx]

    def reset(self):
        pass

    def to_json(self):
        r = lambda a: np.round(a, 6).tolist()  # noqa: E731
        hid, (Wo, bo) = self.layers[:-1], self.layers[-1]
        return {"act": "relu", "layers": [{"W": r(W), "b": r(b)} for W, b in hid],
                "out": {"W": r(Wo), "b": r(bo)}}

    def __call__(self, obs):
        h = np.asarray(obs, dtype=np.float64)
        for j, (W, b) in enumerate(self.layers):
            h = W @ h + b
            if j < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        return int(np.argmax(h))
