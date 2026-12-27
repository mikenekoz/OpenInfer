"""Local programs using the same rank workers and data path as served programs."""

import json
import struct
import weakref

from .engine import Engine, LocalEngine, _gpu_index, _model_inputs, _request_input, _to_numpy
from .program import RemoteHandle, _Call, _Ranks, _environment, _program_spec
from .shards import position, shard, stage_inputs
from .stage import Handle, Program, Stage, stage_input


class LocalProgram(Program):
    def __init__(self, devices, transfer_memory, parts):
        for name, part in parts.items():
            if not isinstance(part, (Engine, Stage)):
                raise TypeError(f"{name}: expected an oi.Stage or oi.Engine")
        devices = [_gpu_index(d) for d in devices]
        spec = _program_spec(parts, devices, transfer_memory, manual=True)
        ranks = _Ranks(len(devices), _environment(list(parts.values()), devices))
        self._stop = weakref.finalize(self, ranks.stop)
        self._parts = {}
        self._ranks = ranks
        try:
            self.front = ranks.connect(spec)
            for i, (name, part) in enumerate(parts.items()):
                cls = _Stage if isinstance(part, Stage) else _Engine
                self._parts[name] = cls(self, i, part)
        except BaseException:
            self.close()
            raise

    def rpc(self, rank, op, **args):
        if not self._stop.alive:
            raise RuntimeError("program is closed")
        try:
            meta, blobs = self.front.control(rank, json.dumps({op: args}))
        except RuntimeError:
            if not self.front.healthy():
                self.close()
            raise
        return json.loads(meta), blobs

    def info(self):
        return {k: p.info() for k, p in self._parts.items()}

    def close(self):
        self._stop()


class _Shard(RemoteHandle):
    def __init__(self, program, rank, value, shape, dtype):
        super().__init__(program.front, _Call(), value, shape, dtype)
        self._program, self._home = program, rank

    @property
    def ready(self):
        return self._program.rpc(self._home, "Ready", value=self._value)[0]

    def numpy(self, *, rank=0):
        self.on(rank)
        return super().numpy()


class ShardedHandle(Handle):
    """A tuple of owned shards. Slices and on() keep their underlying shards alive."""

    def __init__(self, shards):
        self._shards = tuple(shards)
        self.shape, self.dtype = shards[0].shape, shards[0].dtype
        self._rank = shards[0]._rank

    def on(self, rank):
        return self._shards[position(rank, len(self._shards))]

    @property
    def ready(self):
        return all(h.ready for h in self._shards)

    def numpy(self, *, rank=None):
        if rank is None:
            raise ValueError("specify rank= to read a sharded handle")
        return self.on(rank).numpy()

    def __del__(self):
        # Only individual shards own front-end references.
        pass


class _Stage:
    def __init__(self, program, part, definition):
        self.program, self.part = program, part
        self.ranks = definition.ranks[0]
        self.inputs = [stage_inputs(a) for a in definition._archives]
        self.names = set().union(*self.inputs)

    def __call__(self, **inputs):
        if set(inputs) != self.names:
            raise ValueError(f"expected stage inputs {sorted(self.names)}, got {sorted(inputs)}")
        front = self.program.front
        shards = [{name: stage_input(name, shard(inputs[name], r, len(self.ranks)), dtype, front)
                   for name, dtype in defs.items()} for r, defs in enumerate(self.inputs)]
        outputs = {}
        for name, ids, shape, dtype in front.call_shards(self.part, shards):
            handles = [_Shard(self.program, rank, value, shape, dtype) for rank, value in zip(self.ranks, ids, strict=True)]
            outputs[name] = ShardedHandle(handles) if len(ids) > 1 else handles[0]
        return outputs if len(outputs) > 1 else next(iter(outputs.values()))

    def info(self, rank=0):
        return self.program.rpc(self.ranks[position(rank, len(self.ranks))], "Info", part=self.part)[0]


def _float(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


class _Driver:
    """The LocalEngine interface over a manual worker."""

    def __init__(self, program, part, ranks):
        self.program, self.part, self.ranks = program, part, ranks
        self.seq = None

    def close(self):
        self.program.close()

    def rpc(self, op, rank=0, **args):
        return self.program.rpc(self.ranks[position(rank, len(self.ranks))], op, part=self.part, **args)

    def submit(self, prompt, max_new_tokens, stop, priority, *, inputs, checkpoint_hints, plan_json=None, **options):
        return self.program.front.submit_local(self.part, prompt, max_new_tokens, stop, priority, json.dumps(options),
                                               inputs, checkpoint_hints, plan_json)

    def step_detailed(self):
        result, _ = self.rpc("Advance")
        self.seq = result["seq"]
        events = []
        for req, token, finish, probs in result["events"]:
            if probs is not None:
                score, top = probs
                probs = _float(score), [(t, _float(v)) for t, v in top]
            events.append((req, token, finish, probs))
        return events

    def step(self):
        return [e[:3] for e in self.step_detailed()]

    def trace_status(self):
        return self.rpc("Trace", stop=False)[0]

    def stop_trace(self):
        self.rpc("Trace", stop=True)

    def pending(self):
        return self.info()["pending"]

    def cancel(self, req):
        self.rpc("CancelLocal", request=req)

    def info(self, rank=0):
        result = self.rpc("Info", rank)[0]
        if self.seq is None:
            for key in ("entry", "valid_t", "valid_b", "bucket_t", "bucket_b", "used_graph"):
                result.pop(key, None)
        result["seq"] = self.seq
        return result


class _Engine(LocalEngine):
    def __init__(self, program, part, definition):
        self._run(_Driver(program, part, definition.ranks[0]), json.dumps(definition._archive), program.front)
        self._used = [_model_inputs(a) for a in definition._archives]
        self._inputs = {name: dtype for defs in self._used for name, dtype in defs.items()}

    def _pack_inputs(self, inputs):
        return {name: {r: _request_input(name, shard(value, r, len(self._used)), self._inputs[name], self._rank)
                       for r, defs in enumerate(self._used) if name in defs}
                for name, value in inputs.items()}

    def info(self, rank=0):
        return self._engine.info(rank)

    def last_outputs(self, rank=0):
        seq = self._engine.seq
        if seq is None:
            position(rank, len(self._used))
            return {}
        meta, blobs = self._engine.rpc("LastOutputs", rank, seq=seq)
        return {name: _to_numpy(dtype, shape, blob) for (name, shape, dtype), blob in zip(meta, blobs, strict=True)}
