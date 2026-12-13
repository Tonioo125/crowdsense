"""Create notebooks/07_model_compression.ipynb: compress the trained detector for embedded (CPU-only) deployment.

Post-training INT8 quantization with ONNX Runtime (static, per-channel, calibrated on training images) and smaller
input sizes, each measured for accuracy (minival AP50), file size and CPU latency.

Usage:  python scripts/make_compression_notebook.py
"""
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks/07_model_compression.ipynb"
md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell

cells = [
    md("""# 07 · Model compression for embedded deployment

The detector of notebook 02 is already small by design (2.45 M parameters, 11.75 GFLOPs at 640 px, width multiplier
0.75). This notebook makes it smaller and faster for devices **without a GPU** (a mini PC, a Raspberry Pi class board,
a phone), and measures what each step costs in accuracy:

1. **Export to ONNX** (FP32), the format embedded runtimes load (ONNX Runtime, and from there TFLite, Core ML, NNAPI).
2. **Post-training INT8 quantization** (static, per-channel weights, activations calibrated on training images): 8-bit
   integers instead of 32-bit floats, so the file is about 4x smaller and integer CPU kernels can be used.
3. **Sensitivity**: quantizing *every* layer costs accuracy; the two output heads (centre heatmap and box distances) are
   the sensitive part, so they stay in float and everything else is INT8.
4. **Smaller input** (512, 416, 320 px): fewer pixels, fewer operations, for slower devices.

Every model is evaluated on the same 1000 minival images with the same matching and AP50 code as notebook 02, and timed
on the CPU with 1 and 4 threads (a laptop CPU stands in for the embedded one: the ratios carry over, the absolute times
do not).

**Note on the FP32 reference.** Notebook 02 evaluates under bf16 mixed precision (`torch.autocast`), as it trains.
Rounding the heatmap to bf16 creates flat peaks that the 3x3 max-pool keeps as duplicate detections, so notebook 02
reports minival AP50 0.710 for a model that scores about 0.736 in full FP32, which is how the exported model runs (in
the pipeline and here). The reference below is FP32; all variants are compared with it."""),
    code("""RUN_NAME = "baseline"          # detector run in runs/detector/ to compress
RUNS_DIR = "runs/detector"
DATA_DIR = "data/coco_persons"
SIZES = [640, 512, 416, 320]   # input sizes to export (multiples of 32)
CALIB_IMAGES = 300             # training images used to calibrate the INT8 activation ranges
EVAL_IMAGES = 0                # minival images for AP50 (0: all 1000)
TIME_IMAGES = 60               # images timed per model and thread count
THREADS = [1, 4]               # CPU threads to time with
MIN_SCORE = 0.01               # as EVAL_SCORE_THR in notebook 02
SEED = 0""", metadata={"tags": ["parameters"]}),
    code("""import json, sys, time, warnings
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from crowdsense.detector import letterbox
from crowdsense.evaluation import average_precision

run_dir = ROOT / RUNS_DIR / RUN_NAME
out_dir = run_dir / "compressed"
out_dir.mkdir(exist_ok=True)
data_dir = ROOT / DATA_DIR
card = json.loads((run_dir / "model_card.json").read_text())
minival = json.loads((data_dir / "annotations/minival.json").read_text())["images"]
train = json.loads((data_dir / "annotations/train.json").read_text())["images"]
if EVAL_IMAGES:
    minival = minival[:EVAL_IMAGES]
rng = np.random.default_rng(SEED)
calib_recs = [train[i] for i in rng.choice(len(train), CALIB_IMAGES, replace=False)]
print(f"run {RUN_NAME}: notebook 02 reported minival AP50 {card['metrics']['minival']['AP50']:.4f} at "
      f"{card['input']['recommended_size']} px; {len(minival)} minival images, {len(calib_recs)} calibration images")
print("CPU:", next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?"),
      "· ONNX Runtime", ort.__version__)"""),
    md("""## 1 · Export to ONNX (FP32)

The exported graph is the whole detector, as in the TorchScript file the pipeline uses: a uint8 RGB image in, the top
500 boxes and scores out (normalisation, network and peak decoding inside). One file per input size, each checked
against TorchScript."""),
    code("""def load_torchscript():   # loaded again for every export: a second export of the same module loses the layer names
    return torch.jit.load(str(run_dir / card["files"]["torchscript"]), map_location="cpu").eval()

def load(rec, size):
    img, s = letterbox(cv2.imread(str(data_dir / rec["file"])), size)
    return np.ascontiguousarray(img.transpose(2, 0, 1)[None]), s

fp32 = {}
for size in SIZES:
    path = out_dir / f"detector_fp32_{size}.onnx"
    x = torch.from_numpy(load(minival[0], size)[0])
    ts = load_torchscript()
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore")
        torch.onnx.export(ts, (x,), str(path), input_names=["image"], output_names=["boxes", "scores"],
                          opset_version=17, dynamo=False)
        b_ts, s_ts = ts(x)
    b, s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})
    keep = s_ts[0].numpy() > 0.3
    err = np.abs(s - s_ts.numpy()).max()
    assert err < 1e-3 and np.abs(b[0][keep] - b_ts[0].numpy()[keep]).max() < 0.5, f"ONNX differs at {size}"
    fp32[size] = path
    print(f"{size} px: {path.name}  {path.stat().st_size / 1e6:.1f} MB  max score difference to TorchScript {err:.1e}")"""),
    md("""## 2 · INT8 quantization

**Static post-training quantization**: the weights of each convolution are stored as 8-bit integers with one scale per
output channel, and the activations between layers as 8-bit integers whose ranges come from running the model on
`CALIB_IMAGES` training images (never minival). The model is not retrained.

Two variants at 640 px show where the accuracy goes:

- **INT8, all layers**: every convolution quantized;
- **INT8, heads in FP32**: every convolution except the four of the two output heads. The heatmap head decides which
  peaks become people and the regression head the box edges in pixels, so rounding their outputs to 256 levels
  moves scores and boxes directly. The backbone and neck (98% of the weights) are INT8."""),
    code("""class Calibration(CalibrationDataReader):
    def __init__(self, recs, size):
        self.recs, self.size, self.i = recs, size, 0

    def get_next(self):
        if self.i >= len(self.recs):
            return None
        self.i += 1
        return {"image": load(self.recs[self.i - 1], self.size)[0]}


def quantize(size, exclude_heads=True):
    pre = out_dir / f"_pre_{size}.onnx"
    quant_pre_process(str(fp32[size]), str(pre), skip_symbolic_shape=True)
    convs = [n.name for n in onnx.load(str(pre)).graph.node if n.op_type == "Conv"]
    heads = [c for c in convs if "head" in c] if exclude_heads else []
    assert not exclude_heads or len(heads) == 4, f"expected the 4 head convolutions, found {heads}"
    path = out_dir / f"detector_int8{'' if exclude_heads else '_all'}_{size}.onnx"
    t = time.time()
    quantize_static(str(pre), str(path), Calibration(calib_recs, size), quant_format=QuantFormat.QDQ,
                    op_types_to_quantize=["Conv"], nodes_to_exclude=heads, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax)
    pre.unlink()
    print(f"{path.name}: {len(convs) - len(heads)} of {len(convs)} convolutions INT8, "
          f"{path.stat().st_size / 1e6:.1f} MB, calibrated in {time.time() - t:.0f} s")
    return path


int8_all = quantize(SIZES[0], exclude_heads=False)
int8 = {size: quantize(size) for size in SIZES}"""),
    md("""## 3 · Accuracy, size and speed

AP50 on minival with the matching of notebook 02 (greedy by score, IoU 0.5, detections inside crowd regions ignored),
in full precision (see the note at the top for why FP32 is higher than notebook 02's bf16 figure).
Latency is the median time of one `session.run` on one image (the whole detector including decoding), after warm-up."""),
    code("""def session(path, threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def accuracy(path, size):
    sess, frames = session(path, 4), []
    for rec in minival:
        x, s = load(rec, size)
        b, sc = sess.run(None, {"image": x})
        keep = sc[0] >= MIN_SCORE
        frames.append((b[0][keep] / s, sc[0][keep], np.asarray(rec["boxes"], float).reshape(-1, 4),
                       np.asarray(rec["ignore"], float).reshape(-1, 4)))
    return average_precision(frames)["AP"]


def latency(path, size, threads):
    sess = session(path, threads)
    xs = [load(r, size)[0] for r in minival[:TIME_IMAGES]]
    for x in xs[:5]:
        sess.run(None, {"image": x})
    ts = []
    for x in xs:
        t = time.perf_counter()
        sess.run(None, {"image": x})
        ts.append(time.perf_counter() - t)
    return 1000 * float(np.median(ts))


models = [("FP32", SIZES[0], fp32[SIZES[0]]), ("INT8, all layers", SIZES[0], int8_all)]
models += [("INT8, heads FP32", s, int8[s]) for s in SIZES]
models += [("FP32", s, fp32[s]) for s in SIZES[1:]]
rows = []
for name, size, path in models:
    t = time.time()
    row = {"model": name, "input px": size, "file MB": path.stat().st_size / 1e6,
           "GFLOPs": card["speed"]["GFLOPs @ 640"] * (size / 640) ** 2, "AP50": accuracy(path, size)}
    for th in THREADS:
        row[f"CPU ms ({th} thread{'s' if th > 1 else ''})"] = latency(path, size, th)
    rows.append(row)
    print(f"{name:17s} {size:4d} px  AP50 {row['AP50']:.4f}  ({time.time() - t:.0f} s)")

res = pd.DataFrame(rows)
ref = res.iloc[0]
res["ΔAP50"] = res["AP50"] - ref["AP50"]
res["smaller"] = ref["file MB"] / res["file MB"]
fast = f"CPU ms ({THREADS[-1]} threads)" if THREADS[-1] > 1 else f"CPU ms ({THREADS[-1]} thread)"
res["faster"] = ref[fast] / res[fast]
res["fps"] = 1000 / res[fast]
res.to_csv(out_dir / "compression_results.csv", index=False)
res.round({"file MB": 2, "GFLOPs": 2, "AP50": 4, "ΔAP50": 4, "smaller": 2, "faster": 2, "fps": 1,
           **{c: 1 for c in res.columns if c.startswith("CPU ms")}})"""),
    code("""fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.4))
style = {"FP32": ("#7a7a7a", "o"), "INT8, heads FP32": ("#1b7f79", "s"), "INT8, all layers": ("#d1495b", "X")}
for name, g in res.groupby("model", sort=False):
    c, m = style[name]
    a.plot(g[fast], g["AP50"], m + ("-" if len(g) > 1 else ""), color=c, label=name, ms=8)
    for _, r in g.iterrows():
        a.annotate(f"{r['input px']}", (r[fast], r["AP50"]), textcoords="offset points", xytext=(6, -4), fontsize=8)
a.set_xlabel(f"{fast} per image (lower is better)")
a.set_ylabel("minival AP50 (higher is better)")
a.set_title("Accuracy against CPU latency (labels: input px)")
a.grid(alpha=0.3)
a.legend()
g = res[res["input px"] == SIZES[0]]
bars = b.bar(g["model"], g["file MB"], color=[style[n][0] for n in g["model"]])
b.bar_label(bars, labels=[f"{v:.1f} MB" for v in g["file MB"]])
b.set_ylabel("file size (MB)")
b.set_title(f"Model file at {SIZES[0]} px")
plt.tight_layout()
fig.savefig(out_dir / "compression_tradeoff.png", dpi=150, bbox_inches="tight")
plt.show()"""),
    md("""## 4 · The same image, FP32 against INT8

Detections above the score threshold of the model card on a few minival images: the quantized model should find the
same people."""),
    code("""thr = card["score_threshold"]
pick = sorted(minival, key=lambda r: -len(r["boxes"]))[:3]
sess32, sess8 = session(fp32[SIZES[0]], 4), session(int8[SIZES[0]], 4)
fig, axes = plt.subplots(len(pick), 2, figsize=(12, 4.2 * len(pick)))
for row, rec in zip(axes, pick):
    x, s = load(rec, SIZES[0])
    img = cv2.cvtColor(cv2.imread(str(data_dir / rec["file"])), cv2.COLOR_BGR2RGB)
    for ax, sess, name in zip(row, (sess32, sess8), ("FP32", "INT8 (heads FP32)")):
        b, sc = sess.run(None, {"image": x})
        b = b[0][sc[0] >= thr] / s
        ax.imshow(img)
        for x1, y1, x2, y2 in b:
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="#00e676", lw=1.2))
        ax.set_title(f"{name}: {len(b)} people (annotated {len(rec['boxes'])})")
        ax.axis("off")
plt.tight_layout()
fig.savefig(out_dir / "compression_examples.png", dpi=110, bbox_inches="tight")
plt.show()"""),
    md("""## 5 · Which model to deploy

The deployment model is the smallest and fastest INT8 model at the recommended input size that stays within one AP50
point of FP32. Smaller inputs are the next lever on slower devices, at the accuracy cost shown in the table (people
smaller than about 20 px stop being found)."""),
    code("""cand = res[(res["model"] == "INT8, heads FP32") & (res["input px"] == SIZES[0])].iloc[0]
summary = {
    "run": RUN_NAME,
    "reference": {"model": "FP32", "input_px": int(ref["input px"]), "file_MB": round(ref["file MB"], 2),
                  "AP50": round(ref["AP50"], 4), "cpu_ms": round(ref[fast], 1)},
    "deploy": {"file": int8[SIZES[0]].name, "input_px": int(cand["input px"]), "file_MB": round(cand["file MB"], 2),
               "AP50": round(cand["AP50"], 4), "delta_AP50": round(cand["ΔAP50"], 4), "cpu_ms": round(cand[fast], 1),
               "smaller_x": round(cand["smaller"], 2), "faster_x": round(cand["faster"], 2),
               "within_1_point": bool(cand["ΔAP50"] > -0.01)},
    "int8_all_layers_delta_AP50": round(float(res[res["model"] == "INT8, all layers"]["ΔAP50"].iloc[0]), 4),
    "timing": fast,
    "results": json.loads(res.to_json(orient="records")),
}
(out_dir / "compression_summary.json").write_text(json.dumps(summary, indent=2))
d = summary["deploy"]
print(f"deploy {d['file']}: {d['file_MB']} MB ({d['smaller_x']}x smaller), AP50 {d['AP50']:.4f} "
      f"({d['delta_AP50']:+.4f}), {d['cpu_ms']} ms on the CPU ({d['faster_x']}x faster)")
print(f"quantizing the heads too would cost {summary['int8_all_layers_delta_AP50']:+.4f} AP50")
print("results in", out_dir)"""),
]

nb = nbformat.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"}})
nbformat.validate(nb)
nbformat.write(nb, OUT)
print("wrote", OUT)
