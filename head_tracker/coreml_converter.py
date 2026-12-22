# Copyright 2026 threecyborgs
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Direct TFLite FlatBuffer -> Apple CoreML (.mlpackage) converter via CoreML MIL.

Converts GNM LiteRT models (GLR edge_xxs, GMR vit_large) directly from their
cached `.tflite` FlatBuffer into CoreML MLProgram `.mlpackage` bundles targeting
Apple Neural Engine (ANE) and Metal MPSGraph with zero intermediate frameworks.
"""

from __future__ import annotations

import hashlib
import keyword
import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_CACHE_DIR = Path.home() / ".cache" / "gnm" / "coreml"
_CONVERTER_REV = "v2"


def _file_sha256_prefix(path: Path | str, length: int = 8) -> str:
  """Returns a short SHA-256 fingerprint of a `.tflite` file for cache keying."""
  h = hashlib.sha256()
  with Path(path).open("rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()[:length]


def inspect_mlcompute_plan(
    mlpackage_path: Path | str, *, compute_units: Any | None = None
) -> dict[str, int]:
  """Inspects CoreML MLComputePlan device placement (ANE vs GPU vs CPU) for non-const ops."""
  import coremltools as ct
  from coremltools.models.compute_plan import MLComputePlan

  cu = compute_units if compute_units is not None else ct.ComputeUnit.CPU_AND_NE
  compiled_path = ct.models.utils.compile_model(str(mlpackage_path))
  plan = MLComputePlan.load_from_path(compiled_path, compute_units=cu)
  counts = {"ane": 0, "gpu": 0, "cpu": 0, "other": 0}
  main_fn = plan.model_structure.program.functions["main"]
  for op in main_fn.block.operations:
    if op.operator_name == "const":
      continue
    usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
    dev_name = type(usage.preferred_compute_device).__name__ if usage is not None else ""
    if "NeuralEngine" in dev_name:
      counts["ane"] += 1
    elif "GPU" in dev_name:
      counts["gpu"] += 1
    elif "CPU" in dev_name:
      counts["cpu"] += 1
    else:
      counts["other"] += 1
  counts["total"] = counts["ane"] + counts["gpu"] + counts["cpu"] + counts["other"]
  return counts


def _tflite_dtype_to_numpy(tflite_type: int, schema: Any) -> np.dtype[Any]:
  tt = schema.TensorType
  mapping = {
      tt.FLOAT32: np.float32,
      tt.FLOAT16: np.float16,
      tt.INT32: np.int32,
      tt.UINT8: np.uint8,
      tt.INT64: np.int64,
      tt.BOOL: np.bool_,
      tt.INT16: np.int16,
      tt.INT8: np.int8,
      tt.FLOAT64: np.float64,
  }
  if tflite_type not in mapping:
    raise ValueError(f"Unsupported TFLite tensor type: {tflite_type}")
  return np.dtype(mapping[tflite_type])


def _np_dtype_to_mil_str(dtype: np.dtype[Any]) -> str:
  if dtype == np.float32:
    return "fp32"
  if dtype == np.float16:
    return "fp16"
  if dtype == np.int32:
    return "int32"
  if dtype == np.int64:
    return "int32"
  if dtype == np.uint8:
    return "uint8"
  if dtype == np.bool_:
    return "bool"
  raise ValueError(f"Unsupported MIL dtype: {dtype}")


def _extract_const_array(
    model: Any, tensor: Any, schema: Any, file_view: memoryview
) -> np.ndarray | None:
  buf = model.Buffers(tensor.Buffer())
  if buf is None:
    return None
  if buf.DataLength() > 0:
    raw_bytes = buf.DataAsNumpy().tobytes()
  elif hasattr(buf, "Size") and buf.Size() > 0 and buf.Offset() > 0:
    off = int(buf.Offset())
    sz = int(buf.Size())
    raw_bytes = file_view[off : off + sz]
  else:
    return None
  dtype = _tflite_dtype_to_numpy(tensor.Type(), schema)
  shape = tuple(int(d) for d in tensor.ShapeAsNumpy()) if tensor.ShapeLength() > 0 else ()
  arr = np.frombuffer(raw_bytes, dtype=dtype)
  return arr.reshape(shape).copy()


def _apply_fused_act(mb: Any, x: Any, act_code: int, schema: Any) -> Any:
  act = schema.ActivationFunctionType
  if act_code == act.NONE:
    return x
  if act_code == act.RELU:
    return mb.relu(x=x)
  if act_code == act.RELU6:
    return mb.clip(x=x, alpha=0.0, beta=6.0)
  if act_code == act.RELU_N1_TO_1:
    return mb.clip(x=x, alpha=-1.0, beta=1.0)
  if act_code == act.TANH:
    return mb.tanh(x=x)
  raise ValueError(f"Unsupported fused activation: {act_code}")


def convert_tflite_to_coreml(
    tflite_path: Path | str,
    output_path: Path | str,
    *,
    signature_key: str | None = None,
    precision: str = "fp16",
    keep_fp32_ops: tuple[str, ...] = (),
    input_float_dtype: bool = True,
) -> Path:
  """Converts a TFLite FlatBuffer signature directly to a CoreML `.mlpackage`.

  Args:
    tflite_path: Path to source `.tflite` FlatBuffer.
    output_path: Destination `.mlpackage` directory.
    signature_key: Signature name to convert (defaults to first signature / subgraph 0).
    precision: `"fp16"` (required for ANE) or `"fp32"`.
    keep_fp32_ops: Optional op names (e.g. `"reduce_mean"`, `"rsqrt"`, `"softmax"`)
      to keep in FP32 when using mixed precision.
    input_float_dtype: If True, exposes uint8 image inputs as float32/float16
      tensors in CoreML (eliminating uint8->float cast overhead and improving ANE
      input compatibility).

  Returns:
    Path to the saved `.mlpackage`.
  """
  import coremltools as ct
  from coremltools.converters.mil import Builder as mb
  from coremltools.converters.mil.mil import types as mil_types
  from ai_edge_litert.tools import flatbuffer_utils

  schema = flatbuffer_utils.schema_fb
  op_names = {
      v: k for k, v in vars(schema.BuiltinOperator).items()
      if not k.startswith("_") and isinstance(v, int)
  }
  pad_names = {
      v: k for k, v in vars(schema.Padding).items()
      if not k.startswith("_") and isinstance(v, int)
  }

  tflite_path = Path(tflite_path)
  output_path = Path(output_path)
  raw = tflite_path.read_bytes()
  file_view = memoryview(raw)
  model = flatbuffer_utils.Model.GetRootAs(raw, 0)

  # Resolve signature & subgraph
  sg_idx = 0
  sig_inputs: list[tuple[str, int]] = []
  sig_outputs: list[tuple[str, int]] = []
  if model.SignatureDefsLength() > 0:
    chosen = None
    for si in range(model.SignatureDefsLength()):
      sd = model.SignatureDefs(si)
      skey = sd.SignatureKey().decode("utf-8")
      if signature_key is None or skey == signature_key:
        chosen = sd
        break
    if chosen is None:
      raise ValueError(f"Signature {signature_key!r} not found in {tflite_path}")
    sg_idx = chosen.SubgraphIndex()
    sig_inputs = [
        (chosen.Inputs(i).Name().decode("utf-8"), chosen.Inputs(i).TensorIndex())
        for i in range(chosen.InputsLength())
    ]
    sig_outputs = [
        (chosen.Outputs(i).Name().decode("utf-8"), chosen.Outputs(i).TensorIndex())
        for i in range(chosen.OutputsLength())
    ]
  sg = model.Subgraphs(sg_idx)
  if not sig_inputs:
    sig_inputs = [
        (sg.Tensors(sg.Inputs(i)).Name().decode("utf-8"), sg.Inputs(i))
        for i in range(sg.InputsLength())
    ]
  if not sig_outputs:
    sig_outputs = [
        (sg.Tensors(sg.Outputs(i)).Name().decode("utf-8"), sg.Outputs(i))
        for i in range(sg.OutputsLength())
    ]

  # Pre-extract all constant tensors
  const_arrays: dict[int, np.ndarray] = {}
  tensor_shapes: dict[int, tuple[int, ...]] = {}
  tensor_dtypes: dict[int, np.dtype[Any]] = {}
  for ti in range(sg.TensorsLength()):
    t = sg.Tensors(ti)
    tensor_shapes[ti] = tuple(int(d) for d in t.ShapeAsNumpy()) if t.ShapeLength() > 0 else ()
    tensor_dtypes[ti] = _tflite_dtype_to_numpy(t.Type(), schema)
    arr = _extract_const_array(model, t, schema, file_view)
    if arr is not None:
      const_arrays[ti] = arr

  # Build CoreML MIL input specs
  mil_input_specs = {}
  for in_name, ti in sig_inputs:
    sh = tensor_shapes[ti]
    dt = tensor_dtypes[ti]
    if dt == np.uint8 and input_float_dtype:
      mil_dt = mil_types.fp32
    elif dt == np.float32:
      mil_dt = mil_types.fp32
    elif dt == np.bool_:
      mil_dt = mil_types.bool
    elif dt in (np.int32, np.int64):
      mil_dt = mil_types.int32
    elif dt == np.uint8:
      mil_dt = mil_types.uint8
    else:
      raise ValueError(f"Unsupported input dtype {dt} for {in_name}")
    mil_input_specs[in_name] = mb.TensorSpec(shape=sh, dtype=mil_dt)

  # Dynamically build function with exact parameter names matching sig_inputs
  in_names = [name for name, _ in sig_inputs]

  def build_body(*in_vars: Any) -> Any:
    env: dict[int, Any] = {}
    for (_, ti), var in zip(sig_inputs, in_vars):
      env[ti] = var

    def get_val(ti: int) -> Any:
      if ti in env:
        return env[ti]
      if ti in const_arrays:
        arr = const_arrays[ti]
        if arr.dtype == np.int64:
          arr = arr.astype(np.int32)
        v = mb.const(val=arr)
        env[ti] = v
        return v
      raise KeyError(f"Tensor {ti} not found in env or constants")

    def get_const(ti: int) -> np.ndarray:
      if ti in const_arrays:
        return const_arrays[ti]
      raise ValueError(f"Expected constant tensor at index {ti}")

    for oi in range(sg.OperatorsLength()):
      op = sg.Operators(oi)
      oc = model.OperatorCodes(op.OpcodeIndex())
      code = oc.BuiltinCode() or oc.DeprecatedBuiltinCode()
      name = op_names[code]
      ins = [op.Inputs(j) for j in range(op.InputsLength())]
      outs = [op.Outputs(j) for j in range(op.OutputsLength())]
      opts_tab = op.BuiltinOptions()

      if name == "CAST":
        x = get_val(ins[0])
        out_dt = tensor_dtypes[outs[0]]
        if tensor_dtypes[ins[0]] == np.uint8 and input_float_dtype and out_dt == np.float32:
          y = x
        else:
          y = mb.cast(x=x, dtype=_np_dtype_to_mil_str(out_dt))
        env[outs[0]] = y

      elif name == "CONV_2D":
        o = schema.Conv2DOptions()
        o.Init(opts_tab.Bytes, opts_tab.Pos)
        x = get_val(ins[0])
        w = get_const(ins[1])  # TFLite: [C_out, KH, KW, C_in]
        w_nchw = np.ascontiguousarray(np.transpose(w, (0, 3, 1, 2)))
        b = get_const(ins[2]) if len(ins) > 2 and ins[2] >= 0 else None
        x_nchw = mb.transpose(x=x, perm=[0, 3, 1, 2])
        pad_type = "same" if pad_names[o.Padding()] == "SAME" else "valid"
        conv_kw: dict[str, Any] = {
            "x": x_nchw,
            "weight": w_nchw,
            "strides": [o.StrideH(), o.StrideW()],
            "pad_type": pad_type,
            "dilations": [o.DilationHFactor(), o.DilationWFactor()],
            "groups": 1,
        }
        if b is not None:
          conv_kw["bias"] = b
        y_nchw = mb.conv(**conv_kw)
        y_nchw = _apply_fused_act(mb, y_nchw, o.FusedActivationFunction(), schema)
        env[outs[0]] = mb.transpose(x=y_nchw, perm=[0, 2, 3, 1])

      elif name == "DEPTHWISE_CONV_2D":
        o = schema.DepthwiseConv2DOptions()
        o.Init(opts_tab.Bytes, opts_tab.Pos)
        x = get_val(ins[0])
        w = get_const(ins[1])  # TFLite: [1, KH, KW, C_out]
        dm = o.DepthMultiplier()
        c_out = w.shape[3]
        c_in = tensor_shapes[ins[0]][-1]
        if dm == 1:
          w_nchw = np.ascontiguousarray(np.transpose(w, (3, 0, 1, 2)))  # [C_out, 1, KH, KW]
          groups = c_in
        else:
          w_nchw = np.ascontiguousarray(
              np.transpose(w.reshape(w.shape[1], w.shape[2], c_in, dm), (2, 3, 0, 1))
              .reshape(c_out, 1, w.shape[1], w.shape[2])
          )
          groups = c_in
        b = get_const(ins[2]) if len(ins) > 2 and ins[2] >= 0 else None
        x_nchw = mb.transpose(x=x, perm=[0, 3, 1, 2])
        pad_type = "same" if pad_names[o.Padding()] == "SAME" else "valid"
        conv_kw = {
            "x": x_nchw,
            "weight": w_nchw,
            "strides": [o.StrideH(), o.StrideW()],
            "pad_type": pad_type,
            "dilations": [o.DilationHFactor(), o.DilationWFactor()],
            "groups": groups,
        }
        if b is not None:
          conv_kw["bias"] = b
        y_nchw = mb.conv(**conv_kw)
        y_nchw = _apply_fused_act(mb, y_nchw, o.FusedActivationFunction(), schema)
        env[outs[0]] = mb.transpose(x=y_nchw, perm=[0, 2, 3, 1])

      elif name == "FULLY_CONNECTED":
        o = schema.FullyConnectedOptions()
        o.Init(opts_tab.Bytes, opts_tab.Pos)
        x = get_val(ins[0])
        w = get_const(ins[1])  # [C_out, C_in]
        b = get_const(ins[2]) if len(ins) > 2 and ins[2] >= 0 else None
        if not o.KeepNumDims() and len(tensor_shapes[ins[0]]) > 2:
          in_k = w.shape[1]
          x = mb.reshape(x=x, shape=[-1, in_k])
        lin_kw: dict[str, Any] = {"x": x, "weight": w}
        if b is not None:
          lin_kw["bias"] = b
        y = mb.linear(**lin_kw)
        y = _apply_fused_act(mb, y, o.FusedActivationFunction(), schema)
        out_sh = tensor_shapes[outs[0]]
        if out_sh and tuple(y.shape) != out_sh:
          y = mb.reshape(x=y, shape=list(out_sh))
        env[outs[0]] = y

      elif name == "BATCH_MATMUL":
        o = schema.BatchMatMulOptions()
        o.Init(opts_tab.Bytes, opts_tab.Pos)
        x = get_val(ins[0])
        y_in = get_val(ins[1])
        env[outs[0]] = mb.matmul(
            x=x, y=y_in, transpose_x=bool(o.AdjX()), transpose_y=bool(o.AdjY())
        )

      elif name in ("ADD", "SUB", "MUL", "DIV"):
        cls_map = {
            "ADD": (schema.AddOptions, mb.add),
            "SUB": (schema.SubOptions, mb.sub),
            "MUL": (schema.MulOptions, mb.mul),
            "DIV": (schema.DivOptions, mb.real_div),
        }
        opt_cls, mil_fn = cls_map[name]
        x = get_val(ins[0])
        y_in = get_val(ins[1])
        res = mil_fn(x=x, y=y_in)
        if opts_tab is not None:
          o = opt_cls()
          o.Init(opts_tab.Bytes, opts_tab.Pos)
          res = _apply_fused_act(mb, res, o.FusedActivationFunction(), schema)
        env[outs[0]] = res

      elif name == "RESHAPE":
        x = get_val(ins[0])
        if len(ins) > 1 and ins[1] >= 0:
          new_shape = [int(d) for d in get_const(ins[1]).ravel()]
        else:
          new_shape = list(tensor_shapes[outs[0]])
        env[outs[0]] = mb.reshape(x=x, shape=new_shape)

      elif name == "TRANSPOSE":
        x = get_val(ins[0])
        perm = [int(d) for d in get_const(ins[1]).ravel()]
        env[outs[0]] = mb.transpose(x=x, perm=perm)

      elif name == "MEAN":
        o = schema.ReducerOptions()
        o.Init(opts_tab.Bytes, opts_tab.Pos)
        x = get_val(ins[0])
        axes = [int(d) for d in get_const(ins[1]).ravel()]
        env[outs[0]] = mb.reduce_mean(x=x, axes=axes, keep_dims=bool(o.KeepDims()))

      elif name == "RSQRT":
        env[outs[0]] = mb.rsqrt(x=get_val(ins[0]))

      elif name == "GELU":
        o = schema.GeluOptions()
        o.Init(opts_tab.Bytes, opts_tab.Pos)
        mode = "TANH_APPROXIMATION" if o.Approximate() else "EXACT"
        env[outs[0]] = mb.gelu(x=get_val(ins[0]), mode=mode)

      elif name == "SOFTMAX":
        o = schema.SoftmaxOptions()
        o.Init(opts_tab.Bytes, opts_tab.Pos)
        x = get_val(ins[0])
        beta = float(o.Beta())
        if abs(beta - 1.0) > 1e-6:
          x = mb.mul(x=x, y=np.float32(beta))
        env[outs[0]] = mb.softmax(x=x, axis=-1)

      elif name == "CONCATENATION":
        o = schema.ConcatenationOptions()
        o.Init(opts_tab.Bytes, opts_tab.Pos)
        vals = [get_val(i) for i in ins]
        y = mb.concat(values=vals, axis=int(o.Axis()), interleave=False)
        y = _apply_fused_act(mb, y, o.FusedActivationFunction(), schema)
        env[outs[0]] = y

      elif name == "SPLIT":
        o = schema.SplitOptions()
        o.Init(opts_tab.Bytes, opts_tab.Pos)
        axis = int(get_const(ins[0]).ravel()[0])
        x = get_val(ins[1])
        parts = mb.split(x=x, num_splits=int(o.NumSplits()), axis=axis)
        for out_idx, p in zip(outs, parts):
          env[out_idx] = p

      elif name == "SLICE":
        x = get_val(ins[0])
        begin = [int(d) for d in get_const(ins[1]).ravel()]
        size = [int(d) for d in get_const(ins[2]).ravel()]
        in_sh = tensor_shapes[ins[0]]
        end = [
            in_sh[k] if size[k] == -1 else begin[k] + size[k]
            for k in range(len(begin))
        ]
        env[outs[0]] = mb.slice_by_index(x=x, begin=begin, end=end)

      elif name == "PACK":
        o = schema.PackOptions()
        o.Init(opts_tab.Bytes, opts_tab.Pos)
        vals = [get_val(i) for i in ins]
        env[outs[0]] = mb.stack(values=vals, axis=int(o.Axis()))

      elif name == "ABS":
        env[outs[0]] = mb.abs(x=get_val(ins[0]))
      elif name == "NEG":
        env[outs[0]] = mb.mul(x=get_val(ins[0]), y=np.float32(-1.0))
      elif name == "EXP":
        env[outs[0]] = mb.exp(x=get_val(ins[0]))
      elif name == "LOG":
        env[outs[0]] = mb.log(x=get_val(ins[0]))
      elif name == "SIN":
        env[outs[0]] = mb.sin(x=get_val(ins[0]))
      elif name == "COS":
        env[outs[0]] = mb.cos(x=get_val(ins[0]))
      elif name == "RELU":
        env[outs[0]] = mb.relu(x=get_val(ins[0]))
      elif name == "SQUARE":
        x = get_val(ins[0])
        env[outs[0]] = mb.mul(x=x, y=x)
      elif name == "SIGN":
        env[outs[0]] = mb.sign(x=get_val(ins[0]))
      elif name == "MINIMUM":
        env[outs[0]] = mb.minimum(x=get_val(ins[0]), y=get_val(ins[1]))
      elif name == "MAXIMUM":
        env[outs[0]] = mb.maximum(x=get_val(ins[0]), y=get_val(ins[1]))
      elif name == "LESS_EQUAL":
        env[outs[0]] = mb.less_equal(x=get_val(ins[0]), y=get_val(ins[1]))
      elif name == "LESS":
        env[outs[0]] = mb.less(x=get_val(ins[0]), y=get_val(ins[1]))
      elif name == "GREATER_EQUAL":
        env[outs[0]] = mb.greater_equal(x=get_val(ins[0]), y=get_val(ins[1]))
      elif name == "SELECT":
        env[outs[0]] = mb.select(
            cond=get_val(ins[0]), a=get_val(ins[1]), b=get_val(ins[2])
        )
      else:
        raise NotImplementedError(f"Unsupported TFLite op: {name} (op #{oi})")

    # Return named outputs
    out_vars = []
    for out_name, ti in sig_outputs:
      v = get_val(ti)
      v = mb.identity(x=v, name=out_name)
      out_vars.append(v)
    return tuple(out_vars) if len(out_vars) > 1 else out_vars[0]

  # Build MIL program with validated parameter names matching TFLite signature inputs
  for name in in_names:
    if not (name.isidentifier() and not keyword.iskeyword(name)):
      raise ValueError(
          f"Unsafe or invalid TFLite input identifier for CoreML MIL: {name!r}"
      )
  spec_list = [mil_input_specs[n] for n in in_names]
  arg_str = ", ".join(in_names)
  ns = {"mb": mb, "ct": ct, "spec_list": spec_list, "build_body": build_body}
  exec(
      f"@mb.program(input_specs=spec_list, opset_version=ct.target.macOS14)\n"
      f"def mil_prog({arg_str}):\n"
      f"    return build_body({arg_str})\n",
      ns,
  )
  mil_prog = ns["mil_prog"]

  if precision == "fp16":
    if keep_fp32_ops:
      keep_set = set(keep_fp32_ops)
      compute_prec = ct.transform.FP16ComputePrecision(
          op_selector=lambda op: op.op_type not in keep_set
      )
    else:
      compute_prec = ct.precision.FLOAT16
  else:
    compute_prec = ct.precision.FLOAT32

  mlmodel = ct.convert(
      mil_prog,
      convert_to="mlprogram",
      minimum_deployment_target=ct.target.macOS14,
      compute_precision=compute_prec,
  )
  output_path.parent.mkdir(parents=True, exist_ok=True)
  mlmodel.save(str(output_path))
  return output_path


def get_or_convert_glr_ane_fused(
    tflite_path: Path | str,
    *,
    force: bool = False,
) -> Path:
  """Converts GLR edge_xxs into ONE 100% pure-ANE CoreML `.mlpackage`.

  Rewrites the CNN->Transformer `[28, 7168]` spatial pool into a 4D matmul and
  stops at op #564 (before the 12 tiny elementwise `ABS`/`SIGN`/`SELECT`/`EXP`
  post-ops on `[1, 729, 2]` that otherwise force the Transformer tail off ANE).
  Running those 12 post-ops in NumPy (<0.015 ms) lets 595/595 compute ops of
  GLR edge_xxs execute natively on Apple Neural Engine (`0` CPU ops, `0%` GPU).
  """
  tflite_path = Path(tflite_path)
  digest = _file_sha256_prefix(tflite_path)
  out_path = _CACHE_DIR / f"glr_edge_xxs_fused_ane_fp16_{_CONVERTER_REV}_{digest}.mlpackage"
  if not force and out_path.exists():
    return out_path

  import coremltools as ct
  from coremltools.converters.mil import Builder as mb
  from coremltools.converters.mil.mil import types as mil_types
  from ai_edge_litert.tools import flatbuffer_utils

  logger.info("Converting GLR edge_xxs into 100%% Pure-ANE fused model -> %s ...", out_path)
  schema = flatbuffer_utils.schema_fb
  op_names = {
      v: k for k, v in vars(schema.BuiltinOperator).items()
      if not k.startswith("_") and isinstance(v, int)
  }
  pad_names = {
      v: k for k, v in vars(schema.Padding).items()
      if not k.startswith("_") and isinstance(v, int)
  }

  raw = tflite_path.read_bytes()
  file_view = memoryview(raw)
  model = flatbuffer_utils.Model.GetRootAs(raw, 0)
  sg = model.Subgraphs(0)

  const_arrays: dict[int, np.ndarray] = {}
  tensor_shapes: dict[int, tuple[int, ...]] = {}
  for ti in range(sg.TensorsLength()):
    t = sg.Tensors(ti)
    tensor_shapes[ti] = tuple(int(d) for d in t.ShapeAsNumpy()) if t.ShapeLength() > 0 else ()
    arr = _extract_const_array(model, t, schema, file_view)
    if arr is not None:
      const_arrays[ti] = arr

  def _op_name(idx: int) -> str:
    op = sg.Operators(idx)
    oc = model.OperatorCodes(op.OpcodeIndex())
    return op_names[oc.BuiltinCode() or oc.DeprecatedBuiltinCode()]

  # Structural verification so any future TFLite checkpoint layout change triggers
  # a clean exception and automatic LiteRT fallback instead of silent corruption.
  split_op = 65
  post_start_op = 565
  if sg.OperatorsLength() != 577:
    raise ValueError(
        f"Unexpected GLR edge_xxs op count ({sg.OperatorsLength()} != 577); "
        "refusing hardcoded ANE graph rewrite."
    )
  if _op_name(split_op) != "RESHAPE" or _op_name(563) != "FULLY_CONNECTED" or _op_name(564) != "ADD":
    raise ValueError("Unexpected GLR edge_xxs boundary opcodes; refusing ANE graph rewrite.")
  expected_post = (
      "ABS", "MINIMUM", "SIGN", "SUB", "DIV", "LESS_EQUAL",
      "SELECT", "ADD", "MUL", "MUL", "EXP", "MUL",
  )
  actual_post = tuple(_op_name(i) for i in range(post_start_op, sg.OperatorsLength()))
  if actual_post != expected_post:
    raise ValueError(
        f"Unexpected GLR post-processing op sequence: {actual_post} != {expected_post}"
    )

  pool_weight_idx = sg.Operators(66).Inputs(1)
  pool_weight = const_arrays[pool_weight_idx].astype(np.float32)  # [28, 10]
  if pool_weight.shape != (28, 10):
    raise ValueError(f"Unexpected GLR spatial pool weight shape: {pool_weight.shape}")
  cnn_out_tensor = sg.Operators(split_op - 1).Outputs(0)
  tokens_tensor = sg.Operators(72).Outputs(0)
  raw_xy_tensor = sg.Operators(564).Outputs(0)
  log_var_tensor = sg.Operators(563).Outputs(0)
  if (
      tensor_shapes[cnn_out_tensor] != (1, 28, 28, 256)
      or tensor_shapes[tokens_tensor] != (1, 100, 256)
      or tensor_shapes[raw_xy_tensor] != (1, 729, 2)
      or tensor_shapes[log_var_tensor] != (1, 729, 1)
  ):
    raise ValueError("Unexpected GLR boundary tensor shapes; refusing ANE graph rewrite.")

  @mb.program(
      input_specs=[mb.TensorSpec(shape=(1, 3, 448, 448), dtype=mil_types.fp16)],
      opset_version=ct.target.macOS14,
  )
  def fused_ane_prog(image_nchw):
    x0 = mb.transpose(x=image_nchw, perm=[0, 2, 3, 1])
    env: dict[int, Any] = {0: x0}

    def get_val(ti: int) -> Any:
      if ti in env:
        return env[ti]
      arr = const_arrays[ti]
      if arr.dtype == np.float32:
        arr = arr.astype(np.float16)
      elif arr.dtype == np.int64:
        arr = arr.astype(np.int32)
      env[ti] = mb.const(val=arr)
      return env[ti]

    # Stage 1: MobileNet CNN backbone (ops #0..64)
    for oi in range(split_op):
      op = sg.Operators(oi)
      oc = model.OperatorCodes(op.OpcodeIndex())
      name = op_names[oc.BuiltinCode() or oc.DeprecatedBuiltinCode()]
      ins = [op.Inputs(j) for j in range(op.InputsLength())]
      outs = [op.Outputs(j) for j in range(op.OutputsLength())]
      opts_tab = op.BuiltinOptions()
      if name == "CAST":
        env[outs[0]] = get_val(ins[0])
      elif name in ("ADD", "SUB", "MUL"):
        fn = {"ADD": mb.add, "SUB": mb.sub, "MUL": mb.mul}[name]
        env[outs[0]] = fn(x=get_val(ins[0]), y=get_val(ins[1]))
      elif name == "CONV_2D":
        o = schema.Conv2DOptions()
        o.Init(opts_tab.Bytes, opts_tab.Pos)
        w = np.ascontiguousarray(np.transpose(const_arrays[ins[1]], (0, 3, 1, 2))).astype(np.float16)
        b = const_arrays[ins[2]].astype(np.float16) if len(ins) > 2 and ins[2] >= 0 else None
        xn = mb.transpose(x=get_val(ins[0]), perm=[0, 3, 1, 2])
        kw: dict[str, Any] = {
            "x": xn,
            "weight": w,
            "strides": [o.StrideH(), o.StrideW()],
            "pad_type": "same" if pad_names[o.Padding()] == "SAME" else "valid",
            "dilations": [o.DilationHFactor(), o.DilationWFactor()],
            "groups": 1,
        }
        if b is not None:
          kw["bias"] = b
        yn = _apply_fused_act(mb, mb.conv(**kw), o.FusedActivationFunction(), schema)
        env[outs[0]] = mb.transpose(x=yn, perm=[0, 2, 3, 1])
      elif name == "DEPTHWISE_CONV_2D":
        o = schema.DepthwiseConv2DOptions()
        o.Init(opts_tab.Bytes, opts_tab.Pos)
        w = np.ascontiguousarray(np.transpose(const_arrays[ins[1]], (3, 0, 1, 2))).astype(np.float16)
        b = const_arrays[ins[2]].astype(np.float16) if len(ins) > 2 and ins[2] >= 0 else None
        xn = mb.transpose(x=get_val(ins[0]), perm=[0, 3, 1, 2])
        kw = {
            "x": xn,
            "weight": w,
            "strides": [o.StrideH(), o.StrideW()],
            "pad_type": "same" if pad_names[o.Padding()] == "SAME" else "valid",
            "dilations": [o.DilationHFactor(), o.DilationWFactor()],
            "groups": tensor_shapes[ins[0]][-1],
        }
        if b is not None:
          kw["bias"] = b
        yn = _apply_fused_act(mb, mb.conv(**kw), o.FusedActivationFunction(), schema)
        env[outs[0]] = mb.transpose(x=yn, perm=[0, 2, 3, 1])
      else:
        raise ValueError(f"Unexpected CNN op {name} at #{oi}")

    # ANE-native 4D spatial pooling replacing ops #65..72
    feat = mb.transpose(x=env[cnn_out_tensor], perm=[0, 3, 1, 2])
    w_t = mb.const(val=np.ascontiguousarray(pool_weight.T[None, None, :, :].astype(np.float16)))
    w_n = mb.const(val=np.ascontiguousarray(pool_weight[None, None, :, :].astype(np.float16)))
    p1 = mb.matmul(x=w_t, y=feat)
    p2 = mb.matmul(x=p1, y=w_n)
    p3 = mb.transpose(x=p2, perm=[0, 2, 3, 1])
    env[tokens_tensor] = mb.reshape(x=p3, shape=[1, 100, 256])

    # Stage 2: ANE-native Transformer tail (ops #73..564)
    for oi in range(73, post_start_op):
      op = sg.Operators(oi)
      oc = model.OperatorCodes(op.OpcodeIndex())
      name = op_names[oc.BuiltinCode() or oc.DeprecatedBuiltinCode()]
      ins = [op.Inputs(j) for j in range(op.InputsLength())]
      outs = [op.Outputs(j) for j in range(op.OutputsLength())]
      opts_tab = op.BuiltinOptions()
      if name == "FULLY_CONNECTED":
        o = schema.FullyConnectedOptions()
        o.Init(opts_tab.Bytes, opts_tab.Pos)
        w = const_arrays[ins[1]].astype(np.float16)
        b = const_arrays[ins[2]].astype(np.float16) if len(ins) > 2 and ins[2] >= 0 else None
        kw = {"x": get_val(ins[0]), "weight": w}
        if b is not None:
          kw["bias"] = b
        env[outs[0]] = _apply_fused_act(mb, mb.linear(**kw), o.FusedActivationFunction(), schema)
      elif name == "BATCH_MATMUL":
        o = schema.BatchMatMulOptions()
        o.Init(opts_tab.Bytes, opts_tab.Pos)
        env[outs[0]] = mb.matmul(
            x=get_val(ins[0]), y=get_val(ins[1]),
            transpose_x=bool(o.AdjX()), transpose_y=bool(o.AdjY()),
        )
      elif name in ("ADD", "SUB", "MUL", "DIV"):
        fn = {"ADD": mb.add, "SUB": mb.sub, "MUL": mb.mul, "DIV": mb.real_div}[name]
        env[outs[0]] = fn(x=get_val(ins[0]), y=get_val(ins[1]))
      elif name == "RESHAPE":
        env[outs[0]] = mb.reshape(
            x=get_val(ins[0]), shape=[int(d) for d in const_arrays[ins[1]].ravel()]
        )
      elif name == "TRANSPOSE":
        env[outs[0]] = mb.transpose(
            x=get_val(ins[0]), perm=[int(d) for d in const_arrays[ins[1]].ravel()]
        )
      elif name == "MEAN":
        o = schema.ReducerOptions()
        o.Init(opts_tab.Bytes, opts_tab.Pos)
        env[outs[0]] = mb.reduce_mean(
            x=get_val(ins[0]),
            axes=[int(d) for d in const_arrays[ins[1]].ravel()],
            keep_dims=bool(o.KeepDims()),
        )
      elif name == "RSQRT":
        env[outs[0]] = mb.rsqrt(x=get_val(ins[0]))
      elif name == "GELU":
        o = schema.GeluOptions()
        o.Init(opts_tab.Bytes, opts_tab.Pos)
        env[outs[0]] = mb.gelu(
            x=get_val(ins[0]),
            mode="TANH_APPROXIMATION" if o.Approximate() else "EXACT",
        )
      elif name == "SOFTMAX":
        env[outs[0]] = mb.softmax(x=get_val(ins[0]), axis=-1)
      elif name == "CONCATENATION":
        o = schema.ConcatenationOptions()
        o.Init(opts_tab.Bytes, opts_tab.Pos)
        env[outs[0]] = mb.concat(
            values=[get_val(i) for i in ins], axis=int(o.Axis()), interleave=False
        )
      else:
        raise ValueError(f"Unexpected fused ANE op {name} at #{oi}")

    return (
        mb.identity(x=env[raw_xy_tensor], name="raw_xy"),
        mb.identity(x=env[log_var_tensor], name="log_var"),
    )

  _CACHE_DIR.mkdir(parents=True, exist_ok=True)
  ml_fused = ct.convert(
      fused_ane_prog,
      convert_to="mlprogram",
      minimum_deployment_target=ct.target.macOS14,
      compute_precision=ct.precision.FLOAT16,
  )
  ml_fused.save(str(out_path))
  return out_path


def get_or_convert_gmr_coreml(
    tflite_path: Path | str,
    *,
    precision: str = "fp16_mixed",
    force: bool = False,
) -> Path:
  """Returns cached CoreML `.mlpackage` for GMR vit_large, converting on first use."""
  tflite_path = Path(tflite_path)
  digest = _file_sha256_prefix(tflite_path)
  out = _CACHE_DIR / f"gmr_vit_large_{precision}_{_CONVERTER_REV}_{digest}.mlpackage"
  if force or not out.exists():
    logger.info("Converting GMR vit_large to CoreML (%s) -> %s ...", precision, out)
    if precision == "fp16_mixed":
      # Keep sensitive reduction/norm/softmax/trig/output ops in FP32 to prevent ViT-Large overflow
      convert_tflite_to_coreml(
          tflite_path,
          out,
          signature_key="inference_with_camera_to_image",
          precision="fp16",
          keep_fp32_ops=("reduce_mean", "rsqrt", "softmax", "exp", "log", "real_div", "sin", "cos"),
          input_float_dtype=True,
      )
    else:
      convert_tflite_to_coreml(
          tflite_path,
          out,
          signature_key="inference_with_camera_to_image",
          precision=precision,
          input_float_dtype=True,
      )
  return out
