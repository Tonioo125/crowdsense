"""The text of the CrowdSense explainer PDF (built by scripts/make_explainer_pdf.py). Numbers come from the files the
builder reads, so the document can be rebuilt after retraining or re-evaluating."""
from __future__ import annotations

import datetime as dt

import numpy as np

import explainer_diagrams as D

SCENES = {"MOT20-01": "indoor station concourse", "MOT20-02": "indoor station concourse (busier)",
          "MOT20-03": "outdoor plaza at night, high camera", "MOT20-05": "outdoor plaza at night, very dense"}


def build_html(d: dict, M) -> str:
    d.update(narratives(d, M))
    card, cfg, meta, rep, st = d["card"], d["config"], d["meta"], d["rep"], d["settings"]
    test, mini = card["metrics"]["test"], card["metrics"]["minival"]
    speed = card["speed"]
    thr = float(card["score_threshold"])
    size0 = str(rep["default_size"])
    r0 = rep["sizes"][size0]
    sizes = list(rep["sizes"])
    pct, table, figure, esc, chip = M.pct, M.table, M.figure, M.esc, M.chip
    out = []
    add = out.append

    # -- cover ------------------------------------------------------------------------------------------------------
    found = r0["count_tracker"]["total"]["mean_pred"] / r0["count_tracker"]["total"]["mean_true"]
    add('<h1 class="title">CrowdSense: how it works</h1>')
    add('<div class="subtitle">Crowd levels from one camera: the person detector we trained from scratch, the '
        'tracker, the floor geometry and the crowd metrics, explained with diagrams and measured results.</div>')
    add(f'<div class="meta">Technical explainer · detector run <b>{esc(card["name"])}</b> (best epoch '
        f'{card["best_epoch"]}) · evaluated on COCO and on MOT20 crowd video · {dt.date.today():%d %B %Y}</div>')
    tiles = [(f"{test['AP50']:.2f}", "AP50 for people on the COCO test split (our split, 944 images)"),
             (f"{speed['params (M)']:.2f} M", "parameters, trained from scratch: no YOLO, no pretrained weights"),
             (f"{speed['GPU ms (AMP)']:.1f} ms", "per 640 px frame on the laptop GPU (RTX 4070 Laptop)"),
             (f"{M.LIVE['fps_realtime']:.0f} fps", "live video with every frame processed (notebook 06)")]
    add('<div class="tiles">' + "".join(f'<div class="tile"><div class="v">{v}</div><div class="l">{lbl}</div></div>'
                                        for v, lbl in tiles) + "</div>")
    add("<p><b>In short.</b> CrowdSense watches a camera and says, for each area of floor, how crowded it is: "
        f"{chip('OK')} {chip('BUSY')} {chip('CROWDED')} or {chip('CRITICAL')}. A small neural network finds the "
        "people in each frame. A tracker follows them from frame to frame. A model of the camera puts each person on "
        "the floor in metres, which gives their walking speed. Four crowd metrics per zone (density, local density, "
        "proximity and occupancy) are compared with thresholds, and the worst one sets the level. Everything runs in "
        "real time on a laptop.</p>")
    add(figure(D.pipeline(speed["GPU ms (AMP)"], M.LIVE["pipeline_ms"]),
               "Figure 1. The pipeline, one frame at a time. Each box is a module of <code>src/crowdsense/</code>: "
               "<code>detector.py</code>, <code>tracker.py</code>, <code>geometry.py</code>, <code>motion.py</code>, "
               "<code>metrics.py</code>, and <code>pipeline.py</code>, which connects them (command "
               "<code>crowdsense-run</code>). Notebooks 05 and 06 run the same steps for the demo."))
    add('<h2>Contents</h2><ol class="toc"><li>The detector</li><li>The tracker</li><li>From pixels to metres</li>'
        '<li>Speed and motion</li><li>Crowd metrics and levels</li><li>Results on real crowd video (MOT20)</li>'
        '<li>Speed in practice</li><li>Is it ready for real use?</li><li>Appendix: how to run, terms, references</li>'
        '</ol>')

    # -- 1 detector -------------------------------------------------------------------------------------------------
    add('<h1 class="page">1. The detector</h1>')
    add("<h2>1.1 What it predicts</h2>")
    add("<p>For every 4 × 4-pixel cell of the image, the detector answers two questions. Is the centre of a person "
        "here? And if so, how far are the four sides of that person's box? The answers form two maps: a "
        "<b>heatmap</b> of centre scores between 0 and 1, and four maps of <b>distances</b> (left, top, right, "
        "bottom, in pixels). A person shows up as a local peak of the heatmap; the four distances at the peak give "
        "the box.</p>")
    add("<p>This is the CenterNet/TTFNet family of detectors [1, 2]. It needs one pass through the network, no "
        "anchor boxes and no non-maximum suppression (NMS), because each person gives one peak. Skipping NMS matters "
        "in crowds: NMS deletes boxes that overlap a lot, and in a dense crowd those are often different people "
        "standing close together. The project rules ask for a detector we design and train ourselves, so there is no "
        "YOLO code or model and no pretrained weights anywhere: every weight was learned from COCO images in "
        "<code>notebooks/02_train_detector.ipynb</code>.</p>")
    add("<h2>1.2 The network</h2>")
    add(figure(D.detector_architecture(),
               f"Figure 2. The network for a 640 × 640 input (width multiplier {cfg['WIDTH']}). Shapes are height × "
               f"width × channels. {speed['params (M)']:.2f} M parameters, {speed['GFLOPs @ 640']:.1f} GFLOPs per "
               "640 px image."))
    add("<ul><li><b>Backbone.</b> A stride-2 stem and four CSP stages each halve the resolution (strides 4 to 32). "
        "A CSP (cross-stage partial) stage [3] sends half of its channels through residual blocks and lets the other "
        "half skip them before both are fused. That gives most of the accuracy of a full ResNet stage for about half "
        "the compute. Spatial pyramid pooling [4] (max-pools of 5, 9 and 13 cells) at the deepest level gives every "
        "cell a wide view of its surroundings, which helps with half-hidden people.</li>"
        "<li><b>Neck.</b> A feature pyramid network [5] brings the deep features back up to stride 4, adding the finer "
        "features of each backbone stage on the way. The output map has 160 × 160 cells for a 640 px input, so even a "
        "person 20 pixels tall covers several cells.</li>"
        "<li><b>Heads.</b> Two small heads on the stride-4 map: one channel of centre scores (sigmoid) and four "
        "channels of distances (softplus, times 16, so the network works with small numbers).</li></ul>")
    add("<h2>1.3 What it learns from: targets and loss</h2>")
    add(figure(D.targets(), "Figure 3. The training target for one annotated person, on the grid of output cells."))
    add("<p>The heatmap is trained with the penalty-reduced focal loss of CenterNet [1, 6]: for a predicted score "
        "<i>p</i> and target <i>y</i>, the loss is −(1−<i>p</i>)² log <i>p</i> at a centre (<i>y</i> = 1) and "
        "−(1−<i>y</i>)⁴ <i>p</i>² log(1−<i>p</i>) elsewhere, summed and divided by the number of people. Most cells "
        "are easy background, and the factors keep them from drowning out the few centres. The boxes are trained with "
        f"the GIoU loss [7], weighted ×{cfg['REG_LOSS_WEIGHT']:g}. Areas that COCO marks as a crowd (many people in "
        "one region, not annotated one by one) are ignored by the heatmap loss.</p>")
    add("<h2>1.4 Data and training</h2>")
    sp = meta["splits"]
    add(table(["COCO 2017 images with ≥ 4 people", "images", "annotated people", "crowd regions (ignored)"],
              [[f"{name}", f"{v['images']:,}", f"{v['persons']:,}", f"{v['ignore_regions']:,}"]
               for name, v in (("train", sp["train"]), ("minival (model selection)", sp["minival"]),
                               ("test (final numbers)", sp["test"]))]))
    add(f"<p>COCO 2017 [8] with only the person class, and only images with at least four people, so that every "
        "training image is a small crowd. The minival split is used to pick the best epoch and the score threshold; "
        "the test split is used once, for the final numbers. CrowdHuman, a dataset made for crowds, could not be "
        "downloaded, so all training data is COCO.</p>")
    add(f"<p><b>Recipe.</b> {cfg['EPOCHS']} epochs at {cfg['TRAIN_SIZE']} px, batch {cfg['BATCH_SIZE']}, AdamW "
        f"(learning rate {cfg['LR']:g}, weight decay {cfg['WEIGHT_DECAY']:g} on the weights only), "
        f"{cfg['WARMUP_EPOCHS']} warm-up epochs then a cosine decay to {cfg['MIN_LR_RATIO']:.0%} of the rate, mixed "
        f"precision, and an exponential moving average of the weights (decay {cfg['EMA_DECAY']}) that is the model "
        f"we keep. Augmentation: mosaic (four images in one, for half of the batches, switched off for the last "
        f"{cfg['CLOSE_MOSAIC_EPOCHS']} epochs), random scale {cfg['SCALE_MIN']}–{cfg['SCALE_MAX']}, horizontal flip "
        f"and colour jitter. Training took about 4.8 hours on the laptop GPU; the best minival AP50 came at epoch "
        f"{card['best_epoch']}.</p>")
    add(figure(M.chart_training(d["metrics"]),
               "Figure 4. Training curves of this run. The minival loss and AP50 are measured every 5 epochs."))

    add("<h2>1.5 From maps to boxes</h2>")
    add(f"<p>The exported model file (<code>{esc(card['files']['torchscript'])}</code>, TorchScript) contains the "
        "decoding, so the pipeline gets boxes directly. A cell is a peak if it holds the largest score of its 3 × 3 "
        f"neighbourhood; the {card['output']['K']} best peaks become boxes from their four distances. A detection "
        f"counts as a person from score <b>{thr:.3f}</b>, the threshold with the best F1 on minival. Weaker "
        "detections, down to 0.1, still go to the tracker, which may use them to keep following a person it already "
        "knows (Section 2).</p>")
    add("<p><b>Second boxes.</b> One kind of duplicate survives the peak search. A half-hidden person sometimes gets "
        "two peaks: one for the whole body and one for the upper body. The two boxes lie one inside the other and "
        "start at the same head. Left in, they look like two people almost touching, which inflates the local "
        "density (Section 5). Before tracking, the pipeline therefore drops the weaker of two boxes when the smaller "
        "lies at least 80% inside the larger, their tops are within 15% of the larger height and their widths are "
        "similar (<code>remove_nested</code> in <code>tracker.py</code>, switch <code>remove_second_boxes</code> in "
        "<code>configs/settings.yaml</code>). A person standing behind someone else has their head elsewhere and is "
        "kept. Section 6.6 measures the effect.</p>")
    add("<h2>1.6 Results on COCO</h2>")
    rows = [["AP50 (area under the precision–recall curve, IoU ≥ 0.5)", f"{mini['AP50']:.3f}", f"{test['AP50']:.3f}"],
            ["log-average miss rate MR⁻² [20] (lower is better)", f"{mini['MR2']:.3f}", f"{test['MR2']:.3f}"],
            ["highest recall reached (all detections)", f"{mini['recall']:.3f}", f"{test['recall']:.3f}"],
            [f"precision at the threshold {thr:.2f}", f"{mini['precision@thr']:.3f}", f"{test['precision@thr']:.3f}"],
            [f"recall at the threshold", f"{mini['recall@thr']:.3f}", f"{test['recall@thr']:.3f}"],
            ["F1 at the threshold", f"{mini['F1@thr']:.3f}", f"{test['F1@thr']:.3f}"],
            ["people-count error per image (mean absolute)", f"{mini['count_MAE@thr']:.1f}", f"{test['count_MAE@thr']:.1f}"],
            ["people-count bias per image (+ = too many)", f"{mini['count_bias@thr']:+.1f}", f"{test['count_bias@thr']:+.1f}"]]
    add(table(["", f"minival ({mini['images']:,} images)", f"test ({test['images']:,} images)"], rows))
    add(f"<p>AP50 is {test['AP50']:.2f} on the test split, above the 0.3–0.5 that <code>docs/TASKS.md</code> "
        "expected from a detector trained from scratch. At the threshold it finds about two thirds of the annotated "
        "people, and three out of four of its detections are real people. The count bias is positive because COCO's "
        "crowd regions contain people who are not annotated one by one: the detector finds some of them, and they "
        "count as extra.</p>")

    # -- 2 tracker --------------------------------------------------------------------------------------------------
    add("<h1>2. The tracker</h1>")
    add("<p>The tracker links the detections of consecutive frames into tracks, one per person. CrowdSense needs it "
        "for two reasons. Speed needs the same person in several frames. And counts get steadier: a person missed in "
        "one frame is not lost, and a false detection that appears for one frame never becomes a person, because a "
        "track has to be seen twice before it counts.</p>")
    add(figure(D.tracker_flow(thr, 0.1, thr + 0.1),
               "Figure 5. One frame of tracking (<code>src/crowdsense/tracker.py</code>, written for this project: "
               "Kalman filter in NumPy, Hungarian matching from SciPy; the two-stage idea is from ByteTrack [9])."))
    add("<p><b>Kalman filter.</b> Each track holds a state of eight numbers: the box centre, aspect ratio and height, "
        "and their velocities, assuming constant velocity between frames. The uncertainty grows in proportion to the "
        "box height, as in Deep SORT [10] (1/20 of the height for positions, 1/160 for velocities), so a large, near "
        "person may move more pixels per frame than a small, far one. Every frame each track is first predicted "
        "forward, then corrected with its matched detection; the corrected box is the smoothed box the rest of the "
        "pipeline uses.</p>")
    add("<p><b>Matching.</b> Tracks and detections are paired by the Hungarian algorithm [11] so that the total "
        "overlap (IoU, intersection over union of the predicted and the detected box) is as large as possible. Pairs "
        "that overlap too little stay unmatched.</p>")
    add(table(["parameter", "value", "why"],
              [["confident detection", f"score ≥ {thr:.3f}", "the detector's threshold (best F1 on minival)"],
               ["weak detection", f"0.10 ≤ score < {thr:.3f}", "may continue a confirmed track (stage 2)"],
               ["new track", f"score ≥ {thr + 0.1:.3f}", "a little stricter, so weak false alarms start no track"],
               ["minimum overlap", "IoU 0.2 (stage 1), 0.5 (stage 2)", "weak detections must fit the track well"],
               ["confirmed after", "2 frames", "a one-frame false alarm never counts"],
               ["kept while unseen", "1 s (25 frames)", "short occlusions do not break the track"]], num_from=9))

    # -- 3 geometry -------------------------------------------------------------------------------------------------
    add("<h1>3. From pixels to metres</h1>")
    add("<p>Densities and distances need metres, not pixels. The floor is assumed flat. Then every image point on the "
        "floor maps to one floor position through a <b>homography</b>: a 3 × 3 matrix <i>H</i>, with (x, y, 1) ∝ "
        "<i>H</i> (u, v, 1) for the pixel (u, v) and the floor point (x, y). A person stands where the bottom centre of "
        "their box (the foot point) touches the floor. CrowdSense gets <i>H</i> in one of two ways.</p>")
    add("<h2>3.1 Measured points (best)</h2>")
    add("<p>Mark at least four floor points in a frame whose floor positions are known: measured with a tape, from "
        "floor tiles, or from a floor plan. <code>scripts/calibrate.py points</code> fits <i>H</i> by the normalised "
        "direct linear transform [12]. With five or more points it also reports a leave-one-out error: each point is "
        "predicted from a fit without it, which is an honest error estimate. It saves a camera file "
        "(<code>configs/cameras/*.yaml</code>) with the zones, and draws a 1 m floor grid over the frame. If the grid "
        "lies flat on the floor in the drawing, the calibration is right.</p>")
    add("<h2>3.2 From the people in view (no measuring)</h2>")
    add(figure(D.camera_geometry(), "Figure 6. Side view of the camera model used when nothing was measured."))
    add("<p>When nothing was measured (a new camera, a video from the internet), the camera is estimated from the "
        "people in it [13]. Standing people are about 1.70 m tall, and they look taller the closer they are. For a "
        "camera at height <i>h</i>, tilted down by θ, with an assumed horizontal field of view of 60°, each foot point "
        "gives a floor position, and a 1.70 m person standing there has a predicted head row in the image. "
        "<i>h</i> and θ are fitted by robust least squares so that the predicted head rows match the tops of the boxes "
        "of many people, pooled over a few seconds of video.</p>")
    add("<p><b>A fix for crowds: occlusion trimming.</b> In a crowd many people have their legs hidden behind others. "
        "Their boxes end above their feet, so they look shorter and further away than they are, which flattens the "
        "fitted tilt and makes far distances far too large. Being hidden can only make a person look shorter, never "
        "taller. So after a first fit, people more than 10% shorter than the fit predicts are dropped and the fit is "
        f"repeated, up to four times. {trim_effect(rep)}</p>")
    add("<h2>3.3 Where measurements can be trusted</h2>")
    add("<ul><li><b>Visible floor zone.</b> Without hand-drawn zones, the zone is the floor from the bottom of the image "
        "up to where one pixel covers more than 15 cm of floor (beyond that, a one-pixel error moves a person by "
        "more than a stride), and no further than a little beyond most people (1.15 × their 90th-percentile "
        "distance + 1 m).</li>"
        "<li><b>Hidden feet.</b> When a box is much shorter than a 1.70 m person standing at its foot point (more than "
        "15%), the legs are probably hidden. The person is then placed from the head instead: the top of the box "
        "is mapped onto a plane 1.70 m above the floor.</li>"
        "<li><b>Other video sizes.</b> A camera file made on full-size frames also works on a resized stream of the "
        "same camera (for example the half-size preview videos): the pipeline rescales it.</li></ul>")
    add("<h2>3.4 Checking a calibration</h2>")
    add("<p><code>scripts/calibrate.py check</code> takes pairs of floor points with their measured distances and "
        "reports how far the camera's distances are off; the target in <code>docs/TASKS.md</code> is within ±10%. "
        "On a synthetic camera (4 m high, 20° tilt, eight points clicked with 1.5 px of random error) the "
        "leave-one-out error is 3 cm and four check distances from 4 to 10 m are within 0.6%; a camera with every "
        "distance 15% too large fails the check, as it should. The check still has to be done with distances "
        "measured in the venue where the demo is filmed.</p>")

    # -- 4 motion ---------------------------------------------------------------------------------------------------
    m = st["motion"]
    add("<h1>4. Speed and motion</h1>")
    add(f"<p>Each tracked person's floor positions over the last {m['window_s']:g} s give their velocity as the slope "
        "of a least-squares line through position against time. That is much steadier than the distance between "
        "the first and last position, because far from the camera one pixel of box jitter is tens of centimetres of "
        f"floor. The speed is then smoothed over time (exponential moving average, weight {m['ema_alpha']:g} for the "
        "newest value). A track needs 70% of the window before it gets a speed; until then it counts as "
        "standing.</p>")
    add(table(["motion", "speed", "personal radius", "space needed"],
              [["standing", f"below {m['walking']:g} m/s", f"{st['personal_space']['standing']['radius']:g} m",
                f"{st['personal_space']['standing']['area']:g} m²"],
               ["walking", f"{m['walking']:g} to {m['running']:g} m/s", f"{st['personal_space']['walking']['radius']:g} m",
                f"{st['personal_space']['walking']['area']:g} m²"],
               ["running", f"{m['running']:g} m/s and faster", f"{st['personal_space']['running']['radius']:g} m",
                f"{st['personal_space']['running']['area']:g} m²"]], num_from=9))
    add("<p>People usually walk at 1.2–1.4 m/s. The motion class decides how much room a person needs: a person "
        "walking or running needs more space around them than a person standing (Section 5). Speed accuracy depends "
        "on the calibration; the planned check is a walk over a measured distance, timed (target error ≤ 0.2 "
        "m/s).</p>")

    # -- 5 metrics --------------------------------------------------------------------------------------------------
    lv = st["levels"]
    add("<h1>5. Crowd metrics and levels</h1>")
    add("<p>A head count alone says little: 50 people are a crowd in a corridor and nobody in a hall. CrowdSense "
        "relates the people to the floor they stand on, with four metrics per zone.</p>")
    add(figure(D.metrics_illustration(), "Figure 7. Proximity (left) and the local density kernel (right)."))
    rows = [["density", "people in the zone ÷ zone area", "people/m²", "{:g} · {:g} · {:g}".format(*lv["density"])],
            ["local density", "density around each person (Gaussian kernel, R = 0.7 m [14]); the zone's 90th "
             "percentile", "people/m²", "{:g} · {:g} · {:g}".format(*lv["local_density"])],
            ["proximity", "share of people inside another person's personal radius", "share",
             "{:g} · {:g} · {:g}".format(*lv["proximity"])],
            ["occupancy", "space the people need (by motion) ÷ zone area", "ratio",
             "{:g} · {:g} · {:g}".format(*lv["occupancy"])]]
    add(table(["metric", "what it measures", "unit", f"{chip('BUSY')} · {chip('CROWDED')} · {chip('CRITICAL')} from"],
              rows, num_from=9))
    add("<ul><li><b>Density</b> is the classic measure. Fruin's levels of service [15] for walkways go from free "
        "walking below about 0.3 people/m² to flow breaking down above about 2; crowd-safety work treats more than "
        "about 4–5 people/m² as dangerous [16].</li>"
        "<li><b>Local density</b> catches a dense spot in a large, mostly empty zone, which the zone average hides. "
        "Each person's local density adds up exp(−d²/R²)/(πR²) over everyone at distance d, including themselves. "
        "A person alone has 0.65 people/m²; two people 0.5 m apart have 1.04 each.</li>"
        "<li><b>Proximity</b> counts people whose personal space (0.5, 0.8 or 1.2 m by motion, after Hall's "
        "proxemics [17]) is entered by someone else: the comfort and contact side of crowding.</li>"
        "<li><b>Occupancy</b> compares the room people need (0.75 m² standing, 2.3 m² walking, 4.0 m² running) with "
        "the room there is; above 1 they cannot all move freely.</li></ul>")
    add(f"<p><b>Level.</b> Each metric gets a level from its thresholds, and the zone takes the worst of the four (the "
        f"\"drivers\" are the metrics at that level). A zone with fewer than {st['min_people']} people is always "
        f"{chip('OK')}. The metrics are smoothed over time (exponential moving average, weight "
        f"{st['smoothing_alpha']:g}) before the levels are set, so one bad frame does not flip the level. A zone in a "
        "camera file can override any threshold, for example stricter ones at a gate.</p>")
    add(settings_section(d, M))

    # -- 6 results --------------------------------------------------------------------------------------------------
    add(results_section(d, M))
    add(speed_section(d, M))
    add(readiness_section(d, M))
    add(appendix(d, M))
    return "\n".join(out)


def trim_effect(rep: dict) -> str:
    """One sentence on what occlusion trimming does to the distance error over whole videos (Section 6.5)."""
    cal = rep.get("calibration", {})
    pairs = [(c["whole video"]["plain"]["distance_error_median"], c["whole video"]["robust"]["distance_error_median"])
             for c in cal.values() if "height_m" in c.get("whole video", {}).get("plain", {})
             and "height_m" in c.get("whole video", {}).get("robust", {})]
    if not pairs:
        return "Section 6.5 measures the effect."
    pl, rb = [a for a, _ in pairs], [b for _, b in pairs]
    return (f"On whole MOT20 videos it brings the median error of distances between people from {100 * min(pl):.0f}–"
            f"{100 * max(pl):.0f}% down to {100 * min(rb):.0f}–{100 * max(rb):.0f}% (Section 6.5).")


def sequence_info(d) -> dict:
    """Frames, size and annotated people of each MOT20 sequence, read from the dataset if it is there."""
    import configparser
    from pathlib import Path

    info = {}
    root = Path(__file__).resolve().parents[1] / "data/mot20/MOT20/train"
    for name in d["rep"]["sequences"]:
        ini = configparser.ConfigParser()
        if not ini.read(root / name / "seqinfo.ini"):
            continue
        q = ini["Sequence"]
        a = np.loadtxt(root / name / "gt" / "gt.txt", delimiter=",", ndmin=2)
        ped = (a[:, 7] == 1) & (a[:, 6] == 1)
        people = np.isin(a[:, 7], (1, 2, 7))
        n = int(q["seqLength"])
        info[name] = {"frames": n, "fps": float(q["frameRate"]), "size": f"{q['imWidth']}×{q['imHeight']}",
                      "long_side": max(int(q["imWidth"]), int(q["imHeight"])),
                      "people": people.sum() / n, "visible": float((a[ped, 8] >= 0.5).mean()),
                      "height": float(np.median(a[ped, 5]))}
    return info


def results_section(d, M) -> str:
    rep, card = d["rep"], d["card"]
    pct, table, figure, chip = M.pct, M.table, M.figure, M.chip
    sizes = list(rep["sizes"])
    size0 = str(rep["default_size"])
    r0 = rep["sizes"][size0]
    seqs = rep["sequences"]
    info = sequence_info(d)
    out = ['<h1 class="page">6. Results on real crowd video (MOT20)</h1>']
    add = out.append
    add("<p>COCO photos are not what CrowdSense will see. The MOT20 benchmark [18] has video of real, dense crowds "
        "from fixed cameras, with every person annotated in every frame, including people who are completely hidden "
        "for a moment. The detector never saw these videos. All four training sequences were used, every frame. "
        "The evaluation is <code>scripts/evaluate_mot.py</code>; its full tables are in "
        "<code>runs/eval/</code>.</p>")
    rows = []
    for n in seqs:
        x = info.get(n)
        if x:
            rows.append([n, SCENES.get(n, ""), f"{x['frames']:,} ({x['frames'] / x['fps']:.0f} s)", x["size"],
                         f"{x['people']:.0f}", pct(x["visible"]), f"{x['height']:.0f} px"])
    add(table(["sequence", "scene", "frames", "size", "people per frame", "at least half visible", "median height"],
              rows, num_from=2, cls="seq"))
    add("<p>Two things make MOT20 much harder than COCO. Most people are partly hidden, and the boxes cover the "
        "whole body even where it is hidden, while COCO boxes (which the detector learned) cover only the visible "
        "part. A detector that correctly finds the visible upper half of a person therefore often misses the "
        "overlap test (IoU ≥ 0.5) with the full-body box. The tables report both all pedestrians and those at least "
        "half visible (the others are then ignored); the second is the fairer test of what the detector "
        "learned.</p>")

    add("<h2>6.1 Detection and input size</h2>")
    rows = []
    for sz in sizes:
        r = rep["sizes"][sz]
        a, v = r["detection"]["all"]["total"], r["detection"]["visible"]["total"]
        c, t = r["count_raw"]["total"], r["count_tracker"]["total"]
        rows.append([f"{sz} px", f"{a['AP50']:.3f}", f"{v['AP50']:.3f}", f"{v['recall']:.3f}", f"{v['precision']:.3f}",
                     f"{v['F1']:.3f}", pct(c["mean_pred"] / c["mean_true"]), pct(t["mean_pred"] / t["mean_true"]),
                     f"{r['tracking']['total']['MOTA']:.3f}"])
    add(table(["detector input", "AP50 all", "AP50 half-visible", "recall", "precision", "F1",
               "people found (detections)", "people found (tracks)", "MOTA"], rows))
    best = max(sizes, key=lambda z: rep["sizes"][z]["detection"]["visible"]["total"]["AP50"])
    add(f"<p class=\"small\">All {rep['frames']:,} frames of the four sequences. Recall, precision and F1 at the "
        f"model card threshold ({rep['threshold']:.3f}), for half-visible pedestrians. \"People found\" compares the "
        "average count per frame with all annotated people, including those standing still. MOTA is explained in "
        "Section 6.4.</p>")
    add(figure(M.chart_by_size(rep), "Figure 8. Detection quality and counts against the detector input size, per "
               "sequence. The input is the long side of the frame after resizing; the model was trained at 640 px."))
    add(d["size_text"].format(best=best))

    add("<h2>6.2 Who is missed</h2>")
    add('<div class="two"><div>' + figure(M.chart_visibility(rep),
        f"Figure 9. Pedestrians found at {size0} px, by how much of them is visible. Blue: matched one-to-one by a "
        "detection above the threshold (IoU ≥ 0.5). Orange: found only by a box of their visible upper part (inside "
        "their full-body box, starting at the head), which the IoU test does not credit.") + "</div><div>" + d["visibility_text"] + "</div></div>")

    add("<h2>6.3 Counting</h2>")
    rows = []
    for n in seqs:
        c, t = r0["count_raw"][n], r0["count_tracker"][n]
        rows.append([n, f"{c['mean_true']:.0f}", f"{c['mean_pred']:.0f}", pct(c["mean_pred"] / c["mean_true"]),
                     f"{t['mean_pred']:.0f}", pct(t["mean_pred"] / t["mean_true"]), f"{t['MAE']:.1f}"])
    add(table(["sequence", "annotated people per frame", "detections", "found", "tracked people", "found",
               "count error per frame (tracks)"], rows, cls="seq"))
    add("<p class=\"small\">Detections: boxes above the threshold, before second boxes are removed. Tracked people: "
        "confirmed tracks in the frame. All annotated people count, including those standing still.</p>")
    long_seq = max(seqs, key=lambda n: info.get(n, {}).get("frames", 0) if n != seqs[-1] else 0)
    add(d["count_text"])
    add(figure(M.chart_counts(d["counts"], long_seq, int(size0), info.get(long_seq, {}).get("fps", 25.0)),
               f"Figure 10. People per frame in {long_seq} at {size0} px: annotated, detected (score above the "
               "threshold) and tracked (confirmed tracks seen in the frame)."))

    add("<h2>6.4 Tracking</h2>")
    rows = []
    for n in seqs:
        g, tr = rep["tracker_on_ground_truth"][n], r0["tracking"][n]
        rows.append([n, f"{g['MOTA']:.3f}", f"{g['IDSW']:,}", f"{g['hyp_tracks']:,} / {g['gt_tracks']:,}",
                     f"{tr['MOTA']:.3f}", f"{tr['IDSW']:,}", f"{tr['recall']:.3f}", f"{tr['precision']:.3f}"])
    add(table(["sequence", "MOTA", "ID switches", "tracks / people", "MOTA", "ID switches", "recall", "precision"],
              rows, cls="seq"))
    add(f"<p class=\"small\">Left: the tracker fed with the annotated boxes, which measures the tracker alone. Right: "
        f"fed with our detector at {size0} px. MOTA = 1 − (misses + false positives + identity switches) ÷ annotated "
        "people, over all frames (CLEAR MOT [19], IoU ≥ 0.5); 1 is perfect, and it can go below 0.</p>")
    add(d["tracking_text"])

    add("<h2>6.5 Camera from the people: plain fit against occlusion trimming</h2>")
    add(figure(M.chart_calibration(rep), "Figure 11. Floor measurements of the camera estimated from our detections "
               f"(at {size0} px, one frame per second of each video), compared with the camera estimated from the "
               "annotated boxes. Left: median error of the distance between people less than 3 m apart. Right: "
               "error of the zone area, which every density is divided by."))
    rows = []
    for n in seqs:
        c = rep.get("calibration", {}).get(n)
        if not c or "reference" not in c:
            continue
        ref = c["reference"]
        for fit in ("plain", "robust"):
            x = c["whole video"].get(fit, {})
            if "height_m" not in x:
                continue
            rows.append([n if fit == "plain" else "", "plain" if fit == "plain" else "with trimming",
                         f"{x['height_m']:.1f} m / {x['tilt_deg']:.0f}°", f"{ref['height_m']:.1f} m / {ref['tilt_deg']:.0f}°",
                         pct(x["distance_error_near_half"], 1), pct(x["distance_error_far_half"], 1),
                         signed(x["zone_area_error"])])
    add(table(["sequence", "fit", "camera (height / tilt)", "from annotations", "distance error, near half",
               "far half", "zone area"], rows, num_from=2, cls="seq"))
    add(d["calibration_text"])

    add("<h2>6.6 Crowd levels</h2>")
    add(d["levels_text"])
    return "\n".join(out)


def settings_section(d, M) -> str:
    rep = d["rep"]
    chip, table = M.chip, M.table
    new, old = variant_roles(rep)[:2]
    old = old or new
    out = ["<h2>5.1 A fix for real use: two thresholds</h2>"]
    add = out.append
    add("<p>The first version of the thresholds produced false alarms on real video. Run on the annotated tracks of "
        "MOT20, so without any detection errors, a station concourse with 0.13 people/m² was "
        f"{chip('CROWDED')} most of the time. Two causes, both fixed in <code>configs/settings.yaml</code>:</p>")
    add("<ol><li><b>Proximity counted people walking in pairs.</b> Two friends side by side are within each other's "
        "0.8 m walking radius anywhere. Proximity now counts only people in a spot with a local density of at least "
        "1.5 people/m² (<code>proximity_min_local_density</code>), which takes about three neighbours within "
        "0.6 m.</li>"
        "<li><b>Occupancy thresholds contradicted their own source.</b> The space per walker, 2.3 m², is where "
        "Fruin's walkway level of service C begins [15], so occupancy 1.0 means \"walking speed starts to be "
        "restricted\", yet the old thresholds called 1.2 CRITICAL. The new bounds 1.0, 1.6 and 2.5 are where levels "
        "C, D and E begin for walkers (0.43, 0.72 and 1.08 people/m²), and 1.3, 2.1 and 3.3 people/m² for people "
        "standing.</li></ol>")
    rows = []
    for n in rep["sequences"]:
        if n not in rep["levels"].get(new, {}):
            continue
        a = rep["levels"][old][n]["reference"]["shares"]
        b = rep["levels"][new][n]["reference"]["shares"]
        fmt = lambda sh: " · ".join(f"{lvl} {100 * sh[lvl]:.0f}%" for lvl in M.LEVELS if sh[lvl] >= 0.005)
        rows.append([n, SCENES.get(n, ""), fmt(a), fmt(b)])
    add(table(["sequence", "scene", "old thresholds", "new thresholds"], rows, num_from=9, cls="seq"))
    add("<p class=\"small\">Share of the frames at each level, computed from the annotated tracks (no detector), with "
        "the camera estimated from the annotated people. The scenes now rank the way they look; none of them is a "
        "dangerous crush, and none spends more than a few per cent of the time at CRITICAL.</p>")
    add("<p>The new thresholds come from published levels of service, and MOT20 only checks that they order real "
        "scenes sensibly. They were not fitted to labels, because there are none yet: the plan in "
        "<code>docs/TASKS.md</code> to label short clips by hand is still the way to validate them, ideally on "
        "footage of the venue where CrowdSense will be used.</p>")
    return "\n".join(out)


def speed_section(d, M) -> str:
    card = d["card"]
    sp = card["speed"]
    L = M.LIVE
    table = M.table
    out = ["<h1>7. Speed in practice</h1>"]
    add = out.append
    add(table(["step", "time per frame", "where"],
              [["detector, 640 px, mixed precision", f"{sp['GPU ms (AMP)']:.1f} ms", "laptop GPU (RTX 4070 Laptop)"],
               ["detector, 640 px, full precision", f"{sp['GPU ms (fp32)']:.1f} ms", "laptop GPU"],
               ["detector, 640 px", f"{sp['CPU ms (fp32)']:.0f} ms", "laptop CPU only"],
               ["tracking, floor, speeds, metrics", f"about {L['pipeline_ms']:.0f} ms", "CPU"],
               ["live demo (notebook 06), real-time video", f"{L['fps_realtime']:.0f} frames/s, {L['skipped_realtime']} "
                "skipped", "25 fps source, with the dashboard drawn"],
               ["same, as fast as possible", f"{L['fps_offline']:.0f} frames/s", "recorded video, no frames skipped"]],
              num_from=9))
    add("<p>The detector takes about 5 ms per frame, so there is plenty of headroom for 25 fps video. Two details "
        "of the live demo matter in practice. A reader thread keeps only the newest camera frame, so a slow moment "
        "skips frames instead of building a delay. And the detector runs in its own thread, in parallel with "
        "drawing: a laptop GPU slows its clock down when it is only lightly loaded, which made one detection take "
        "about 26 ms instead of 5 when the two steps ran one after the other.</p>")
    add("<p class=\"small\">Measured on 12 December 2026 with nothing else running on the laptop.</p>")
    return "\n".join(out)


def readiness_section(d, M) -> str:
    return d["readiness_html"]


def appendix(d, M) -> str:
    table = M.table
    out = ['<h1 class="page">Appendix</h1>', "<h2>A. How to run</h2>"]
    add = out.append
    add("<pre>"
        "# tests (geometry, motion, metrics, tracker, evaluation, pipeline)\n"
        "PYTHONPATH=src python -m pytest -q\n\n"
        "# the pipeline on a video, a camera or a stream (or: pip install -e \".[detect]\" and crowdsense-run ...)\n"
        "PYTHONPATH=src python -m crowdsense.pipeline --source data/demo_videos/MOT20-01-raw.webm \\\n"
        "    --output runs/pipeline/mot20-01.mp4 --log runs/pipeline/mot20-01.csv\n"
        "PYTHONPATH=src python -m crowdsense.pipeline --source 0 --camera configs/cameras/hall.yaml --show\n\n"
        "# calibration: from measured points, a check against measured distances, or from the people\n"
        "python scripts/calibrate.py points --points hall_points.csv --image hall.jpg \\\n"
        "    --out configs/cameras/hall.yaml --zone \"hall: 0,0 10,0 10,8 0,8\"\n"
        "python scripts/calibrate.py check --camera configs/cameras/hall.yaml --pairs hall_check.csv --image hall.jpg\n"
        "python scripts/calibrate.py people --source video.mp4 --out configs/cameras/auto.yaml\n\n"
        "# levels against levels labelled by hand (CSV start_s,end_s,level): Macro-F1 and confusion matrix\n"
        "python scripts/score_levels.py --log runs/pipeline/hall.csv --labels hall_labels.csv\n\n"
        "# evaluation on MOT20 (downloads not included) and this document\n"
        "python -I scripts/evaluate_mot.py --settings configs/settings.yaml runs/eval/settings_before.yaml\n"
        "python scripts/make_explainer_pdf.py</pre>")
    add("<p>Notebooks: <code>02_train_detector</code> trains and exports the detector, <code>03_results_analysis</code> "
        "analyses it, <code>05_demo_pipeline</code> runs the whole pipeline on recorded clips with a dashboard, and "
        "<code>06_live_demo</code> runs it live on a camera, a stream or a video file.</p>")
    add("<h2>B. Terms</h2>")
    add(table(["term", "meaning"], [
        ["IoU", "intersection over union of two boxes: overlap area ÷ combined area; 1 = identical"],
        ["precision, recall, F1", "share of detections that are real people; share of people detected; their "
         "harmonic mean"],
        ["AP50", "average precision at IoU ≥ 0.5: area under the precision–recall curve as the score threshold "
         "moves; 1 is perfect"],
        ["MR⁻²", "log-average miss rate over 0.01 to 1 false positives per image [20]; the usual pedestrian "
         "detection measure, lower is better"],
        ["MOTA", "multi-object tracking accuracy [19]: 1 − (misses + false positives + identity switches) ÷ people"],
        ["ID switch", "an annotated person continues under a different track ID than before"],
        ["Macro-F1", "F1 of each level, averaged over the levels, so rare levels count as much as common ones"],
        ["homography", "the 3 × 3 matrix that maps image points on a flat floor to floor positions"],
        ["Kalman filter", "a predictor-corrector that blends a motion model with noisy measurements [21]"],
        ["Hungarian algorithm", "finds the pairing of tracks and detections with the largest total overlap [11]"],
        ["EMA", "exponential moving average: new value = (1 − a) × old + a × measurement"]], num_from=9,
        cls="compact"))
    add("<h2>C. References</h2>")
    refs = ["X. Zhou, D. Wang, P. Krähenbühl. Objects as Points. arXiv:1904.07850, 2019.",
            "Z. Liu et al. Training-Time-Friendly Network for Real-Time Object Detection (TTFNet). AAAI 2020.",
            "C.-Y. Wang et al. CSPNet: A New Backbone that can Enhance Learning Capability of CNN. CVPR Workshops 2020.",
            "K. He et al. Spatial Pyramid Pooling in Deep Convolutional Networks for Visual Recognition. TPAMI 2015.",
            "T.-Y. Lin et al. Feature Pyramid Networks for Object Detection. CVPR 2017.",
            "T.-Y. Lin et al. Focal Loss for Dense Object Detection. ICCV 2017.",
            "H. Rezatofighi et al. Generalized Intersection over Union. CVPR 2019.",
            "T.-Y. Lin et al. Microsoft COCO: Common Objects in Context. ECCV 2014.",
            "Y. Zhang et al. ByteTrack: Multi-Object Tracking by Associating Every Detection Box. ECCV 2022.",
            "N. Wojke, A. Bewley, D. Paulus. Simple Online and Realtime Tracking with a Deep Association Metric. ICIP 2017.",
            "H. W. Kuhn. The Hungarian Method for the Assignment Problem. Naval Research Logistics Quarterly, 1955.",
            "R. Hartley, A. Zisserman. Multiple View Geometry in Computer Vision, 2nd ed. Cambridge University Press, 2004.",
            "D. Hoiem, A. A. Efros, M. Hebert. Putting Objects in Perspective. CVPR 2006.",
            "D. Helbing, A. Johansson, H. Z. Al-Abideen. Dynamics of Crowd Disasters: An Empirical Study. Physical "
            "Review E 75, 2007.",
            "J. J. Fruin. Pedestrian Planning and Design. Metropolitan Association of Urban Designers and "
            "Environmental Planners, 1971.",
            "G. K. Still. Introduction to Crowd Science. CRC Press, 2014.",
            "E. T. Hall. The Hidden Dimension. Doubleday, 1966.",
            "P. Dendorfer et al. MOT20: A Benchmark for Multi Object Tracking in Crowded Scenes. arXiv:2003.09003, 2020.",
            "K. Bernardin, R. Stiefelhagen. Evaluating Multiple Object Tracking Performance: The CLEAR MOT Metrics. "
            "EURASIP Journal on Image and Video Processing, 2008.",
            "P. Dollár et al. Pedestrian Detection: An Evaluation of the State of the Art. TPAMI 2012.",
            "R. E. Kalman. A New Approach to Linear Filtering and Prediction Problems. Journal of Basic Engineering, "
            "1960."]
    add('<ol class="small">' + "".join(f"<li>{M.esc(r)}</li>" for r in refs) + "</ol>")
    add("<p class=\"small\">MOT20 video frames © MOTChallenge, CC BY-NC-SA 3.0. COCO annotations © COCO Consortium, "
        "CC BY 4.0.</p>")
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------------------------------
# Paragraphs that depend on the evaluation numbers


def signed(x: float) -> str:
    """+12% / −3% (a real minus sign)."""
    return f"{100 * x:+.0f}%".replace("-", "−")


def join_and(items: list[str]) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def coco_median_height(size: int) -> float | None:
    """Median height of the COCO training people after the frame is resized to ``size`` px (long side)."""
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "data/coco_persons/annotations/train.json"
    if not path.exists():
        return None
    h = [(b[3] - b[1]) * size / max(im["width"], im["height"])
         for im in json.loads(path.read_text())["images"] for b in im["boxes"]]
    return float(np.median(h))


def level_shares(sh: dict, M) -> str:
    return " · ".join(f"{lvl} {100 * sh[lvl]:.0f}%" for lvl in M.LEVELS if sh.get(lvl, 0) >= 0.005)


def narratives(d: dict, M) -> dict:
    """The paragraphs of Sections 6 and 8 that interpret the evaluation, written from its numbers."""
    rep, card = d["rep"], d["card"]
    pct, chip, table, figure = M.pct, M.chip, M.table, M.figure
    seqs, sizes = rep["sequences"], list(rep["sizes"])
    size0 = str(rep["default_size"])
    r0 = rep["sizes"][size0]
    info = sequence_info(d)
    gpu_ms = card["speed"]["GPU ms (AMP)"]
    vis = lambda z: rep["sizes"][z]["detection"]["visible"]["total"]
    trk = lambda z, n="total": rep["sizes"][z]["count_tracker"][n]
    raw = lambda z, n="total": rep["sizes"][z]["count_raw"][n]
    found = lambda c: c["mean_pred"] / c["mean_true"]
    best = max(sizes, key=lambda z: vis(z)["AP50"])
    t = {}

    # 6.1 input size ---------------------------------------------------------------------------------------------
    h_in = [info[n]["height"] * int(size0) / info[n]["long_side"] for n in seqs if n in info]
    coco = coco_median_height(int(size0))
    p = (f"<p><b>Which input size?</b> At {size0} px the median MOT20 pedestrian is {min(h_in):.0f}–{max(h_in):.0f} "
         "px tall")
    p += (f", about as tall as the median person in the COCO training images at that size ({coco:.0f} px), so the "
          "people are not too small for the detector." if coco else ".")
    ap0, apb = vis(size0)["AP50"], vis(best)["AP50"]
    mota = lambda z: rep["sizes"][z]["tracking"]["total"]["MOTA"]
    f0, fb = found(trk(size0)), found(trk(best))
    if best != size0 and apb - ap0 >= 0.01 and fb < f0 - 0.03:
        p += (f" Larger inputs still give better boxes: from {size0} to {best} px the half-visible AP50 rises from "
              f"{ap0:.3f} to {apb:.3f} and MOTA from {mota(size0):.2f} to {mota(best):.2f}. But they count fewer "
              f"people: the tracker finds {pct(f0)} of them at {size0} px and only {pct(fb)} at {best} px. ")
        ts0, tsb = rep["sizes"][size0].get("true_scores"), rep["sizes"][best].get("true_scores")
        if ts0 and tsb and ts0.get("median") is not None:
            p += (f"At {best} px the detector makes {100 * (tsb['n'] / ts0['n'] - 1):.0f}% more correct detections at "
                  f"any score, but with lower scores: the median score of a correct detection falls from "
                  f"{ts0['median']:.2f} to {tsb['median']:.2f}, so {pct(tsb['above_threshold'])} of them pass the "
                  f"threshold chosen at {size0} px instead of {pct(ts0['above_threshold'])}. ")
        new_v = variant_roles(rep)[0]
        agree = {}
        for z in sizes:
            a = [rep["levels"][new_v][n][f"detector {z}"]["agreement"]["accuracy"] for n in seqs
                 if f"detector {z}" in rep["levels"][new_v].get(n, {})]
            if len(a) == len(seqs):
                agree[z] = float(np.mean(a))
        if agree:
            top = max(agree, key=agree.get)
            p += (f"The crowd levels agree best with the reference (Section 6.6) at {top} px: on average in "
                  f"{pct(agree[top])} of the frames, against " + ", ".join(f"{pct(v)} at {z} px" for z, v in agree.items()
                                                                       if z != top) + ". ")
        p += (f"CrowdSense needs counts and levels more than exact boxes, so it runs at {size0} px, which is also the "
              "fastest. A larger input would need its own threshold (Section 8.4).")
    elif best != size0 and apb - ap0 >= 0.01:
        ratio = (int(best) / int(size0)) ** 2
        p += (f" A larger input still helps. At {best} px the half-visible AP50 is {apb:.3f} instead of {ap0:.3f}, and "
              f"the tracker counts {pct(fb)} of the people instead of {pct(f0)}. The cost grows with the number of "
              f"pixels: {best} px is {ratio:.1f}× the work of {size0} px, about {gpu_ms * ratio:.0f} ms per frame on "
              f"the laptop GPU (estimated from the {gpu_ms:.1f} ms measured at {size0} px).")
    else:
        p += (f" Larger inputs do not help here: the half-visible AP50 is highest at {best} px, the size the detector "
              "was trained at.")
    t["size_text"] = p + "</p>"

    # 6.2 visibility -----------------------------------------------------------------------------------------------
    rv = rep["recall_by_visibility"]
    if "bands" in rv:
        a, b, n = rv["iou"], rv["visible_part"], rv["people"]
        hidden = (n[0] * (a[0] + b[0]) + n[1] * (a[1] + b[1])) / max(n[0] + n[1], 1)
        part_share = (n[0] * b[0] + n[1] * b[1]) / max(n[0] * (1 - a[0]) + n[1] * (1 - a[1]), 1)
        t["visibility_text"] = (
            f"<p>The detector finds {pct(a[3])} of the pedestrians who are at least three quarters visible, but only "
            f"{pct(a[0])} of those less than a quarter visible. Part of that gap is the box standard, not the "
            "detector: for a person hidden behind others the detector, trained on COCO boxes of the visible part, "
            "often boxes only the head and shoulders, while the MOT20 box covers the whole body, so the overlap stays "
            f"below 0.5. Such boxes make up {pct(part_share)} of the misses among the pedestrians less than half "
            f"visible (orange). Counting them, the detector finds {pct(hidden)} of those pedestrians.</p>"
            "<p>The rest are real misses: with less than a quarter of a person in view, often a head between other "
            "heads, the detector does not see a person. COCO photos rarely show such crowds, and a crowd dataset "
            "such as CrowdHuman could not be used, so this is the detector's main weakness. For counting, only the "
            "real misses matter.</p>")
    else:
        t["visibility_text"] = "<p>Hidden people are found less often than visible ones (Figure 9).</p>"

    # 6.3 counting -------------------------------------------------------------------------------------------------
    tt, tr_ = trk(size0), raw(size0)
    per = sorted((found(trk(size0, n)), n) for n in seqs)
    p = (f"<p>Over all frames the tracker counts {pct(found(tt))} of the annotated people at {size0} px, from "
         f"{pct(per[0][0])} in {per[0][1]} to {pct(per[-1][0])} in {per[-1][1]}. ")
    if tt["MAE"] < 0.95 * tr_["MAE"]:
        p += (f"Its count is closer to the truth than the raw detections (off by {tt['MAE']:.1f} people per frame "
              f"on average instead of {tr_['MAE']:.1f}): it keeps a person through a few missed frames, uses weak "
              "detections to continue known tracks, and drops false alarms that last one frame. ")
    p += ("The detector seldom fires on anything but people: almost every detection lies on an annotated person, "
          "so the counting error is mostly people it does not see (Section 6.2). ")
    sb = rep.get("second_boxes")
    if sb and sb.get("removed"):
        p += (f"Removing second boxes (Section 1.5) takes away {pct(sb['removed'] / max(sb['boxes'], 1))} of the "
              f"detections; {pct(sb['share_second_boxes'])} of those were indeed a second box on a person who "
              "already had one, the rest real people standing close behind someone. ")
    over = [n for f, n in per if f > 1.02]
    if over:
        p += f"In {', '.join(over)} the count is slightly too high. "
    p += ("A count that is too low by some share lowers the zone density and occupancy by about the same share, so "
          "a scene just above a threshold can be reported one level lower. Section 6.6 shows how often the level "
          "differs.</p>")
    t["count_text"] = p

    # 6.4 tracking -------------------------------------------------------------------------------------------------
    g = [rep["tracker_on_ground_truth"][n] for n in seqs]
    tr = r0["tracking"]["total"]
    t["tracking_text"] = (
        f"<p>Fed with the annotated boxes, the tracker reaches MOTA {min(x['MOTA'] for x in g):.3f}–"
        f"{max(x['MOTA'] for x in g):.3f} with {sum(x['IDSW'] for x in g):,} identity switches in "
        f"{rep['frames']:,} frames, so matching and prediction work. With our detector MOTA drops to "
        f"{tr['MOTA']:.2f}: {tr['FN']:,} misses and {tr['FP']:,} false positives against {tr['GT']:,} annotated "
        f"pedestrian boxes, and {tr['IDSW']:,} identity switches. All three come from the detections. A "
        "head-and-shoulders box of a half-hidden person counts twice, as a miss and as a false positive, and a person "
        "whose box keeps changing between the whole body and the upper body can jump from one track to another, "
        "which counts as a switch. For comparison, ByteTrack [9] reaches MOTA 0.78 on the MOT20 test videos with a "
        "detector about 40 times larger, trained on CrowdHuman and on MOT20 itself.</p>"
        "<p>For CrowdSense, identities matter less than for the benchmark. The counts and the levels only need the "
        "people in each frame. A switch restarts that person's speed estimate, and until the new track has a speed "
        "the person counts as standing, which needs less room: frequent switches make occupancy lean low in a "
        "moving crowd.</p>")

    # 6.5 calibration ----------------------------------------------------------------------------------------------
    cal = rep.get("calibration", {})
    wv = [cal[n]["whole video"] for n in seqs if n in cal and "whole video" in cal[n]
          and "height_m" in cal[n]["whole video"].get("plain", {}) and "height_m" in cal[n]["whole video"].get("robust", {})]
    if wv:
        span = lambda xs, f: f"{f(min(xs))} to {f(max(xs))}" if f(min(xs)) != f(max(xs)) else f(min(xs))
        pc = lambda x: f"{100 * x:.0f}%"
        sg = signed
        dp = [x["plain"]["distance_error_median"] for x in wv]
        dr = [x["robust"]["distance_error_median"] for x in wv]
        ap_, ar = [x["plain"]["zone_area_error"] for x in wv], [x["robust"]["zone_area_error"] for x in wv]
        bias = [x["robust"]["distance_bias"] for x in wv]
        p = (f"<p>Estimated from our detections over the whole video, occlusion trimming brings the median "
             f"distance error from between {span(dp, pc).replace(' to ', ' and ')} down to between "
             f"{span(dr, pc).replace(' to ', ' and ')} ({sum(e <= 0.10 for e in dr)} of {len(dr)} videos within "
             f"the ±10% target), and the zone area error from between {span(ap_, sg).replace(' to ', ' and ')} to "
             f"between {span(ar, sg).replace(' to ', ' and ')}. Area errors "
             "are larger than distance errors: an area is a length squared, and the far part of a zone, where the "
             "errors are largest, holds much of its area. ")
        up = sum(b > 0 for b in bias)
        if up == len(bias):
            p += ("The remaining errors all go the same way: the estimate puts people a little too far apart, so "
                  "densities come out a little low. ")
        elif up > len(bias) / 2:
            p += (f"In {up} of the {len(bias)} videos the estimate puts people a little too far apart, so densities "
                  "come out a little low. ")
        short = [(n, cal[n]["first 8 s"]) for n in seqs if n in cal and "first 8 s" in cal[n]
                 and "height_m" in cal[n]["first 8 s"].get("robust", {}) and "height_m" in cal[n]["first 8 s"].get("plain", {})]
        if short:
            sr = [x["robust"]["distance_error_median"] for _, x in short]
            worse = [(n, x) for n, x in short if x["robust"]["distance_error_median"] > x["plain"]["distance_error_median"]]
            p += (f"</p><p>From only the first 8 seconds, as a live camera would start, the trimmed fit is off by "
                  f"{span(sr, pc)}. ")
            if worse:
                p += ("It is not always better on so little footage: in "
                      + ", ".join(f"{n} it was off by {pc(x['robust']['distance_error_median'])} against "
                                  f"{pc(x['plain']['distance_error_median'])} for the plain fit" for n, x in worse)
                      + ". People walking through more of the floor over a longer time make the estimate steadier, "
                      "so estimate from at least half a minute of footage where possible (<code>--calib-seconds "
                      "30</code>). ")
        t["calibration_text"] = p + (
            "</p><p>The reference is not a measurement either. It is the same method applied to the annotated boxes, "
            "which cover the whole body even where the legs are hidden. The comparison therefore shows what "
            "detector boxes and occlusion do to the estimate, but cannot test the assumptions both share: people "
            "1.70 m tall and a 60° field of view. A camera calibrated from measured points (Section 3.1) avoids "
            "all of this and is the setup to use for real decisions.</p>")
    else:
        t["calibration_text"] = ""

    t.update(levels_parts(d, M, info))
    t["levels_text"] = levels_text(d, M, t)
    t["readiness_html"] = readiness(d, M, info, t)
    return t


def levels_text(d: dict, M, t: dict) -> str:
    rep = d["rep"]
    size0 = str(rep["default_size"])
    det = f"detector {size0}"
    new, old, every = variant_roles(rep)
    rows = []
    for n in rep["sequences"]:
        lv = rep["levels"][new].get(n, {})
        if det not in lv:
            continue
        x = {"n": n, "acc": lv[det]["agreement"]["accuracy"], "ld": lv[det]["means"]["local_density"],
             "ld_ref": lv["reference"]["means"]["local_density"],
             "sev": sum(k * lv[det]["shares"].get(l, 0) for k, l in enumerate(M.LEVELS)),
             "sev_ref": sum(k * lv["reference"]["shares"].get(l, 0) for k, l in enumerate(M.LEVELS))}
        e = rep["levels"].get(every, {}).get(n, {}).get(det) if every else None
        if e:
            x["acc_every"], x["ld_every"] = e["agreement"]["accuracy"], e["means"]["local_density"]
        rows.append(x)
    rows_desc = ("From the top: " + ("the old thresholds on the annotated tracks; " if old else "")
                 + "the reference, which is the new thresholds on the annotated tracks, so perfect detection and "
                 "tracking; " + ("our detector with every box kept; " if every else "")
                 + "and CrowdSense as it runs, with our detector and tracker.")
    out = [f"<p>Figure 12 shows the level of every frame of the four videos. {rows_desc}</p>", t["levels_figure"],
           t["levels_table"]]
    if not rows:
        return "\n".join(out)
    mean = lambda k: float(np.mean([r[k] for r in rows]))
    p = ""
    if every and all("acc_every" in r for r in rows):
        inflated = [r for r in rows if r["ld_every"] > r["ld_ref"] + 0.2]
        if inflated:
            p += ("<p>With every box kept, the detector made the local density too high: "
                  + ", ".join(f"{r['ld_every']:.1f} instead of {r['ld_ref']:.1f} people/m² in {r['n']}" for r in inflated)
                  + ", on average over the frames. Second boxes on half-hidden people look like people almost "
                  "touching. Removing them (Section 1.5) brings the local density to "
                  + ", ".join(f"{r['ld']:.1f}" for r in inflated)
                  + f" and the share of frames at the reference level from {M.pct(mean('acc_every'))} to "
                  f"{M.pct(mean('acc'))} on average over the four videos. ")
        worse = [r for r in rows if r["acc"] < r["acc_every"] - 0.01]
        if worse:
            p += (f"In {join_and([r['n'] for r in worse])} the agreement drops a little, from "
                  + ", ".join(f"{M.pct(r['acc_every'])} to {M.pct(r['acc'])}" for r in worse)
                  + ": there, the people the detector misses weigh more than the second boxes. ")
        p += "</p>"
    low = [r["n"] for r in rows if r["sev"] < r["sev_ref"] - 0.05]
    high = [r["n"] for r in rows if r["sev"] > r["sev_ref"] + 0.05]
    p += (f"<p>CrowdSense now reports the reference level in {M.pct(min(r['acc'] for r in rows))} to "
          f"{M.pct(max(r['acc'] for r in rows))} of the frames. ")
    if low:
        p += (f"Where it differs it is mostly too low in {join_and(low)}, which fits the people it misses (Section "
              "6.3). ")
    if high:
        p += (f"In {join_and(high)} it is still more often too high, because the local density is still above the "
              "reference: some people still end up too close to a neighbour, probably from double detections the "
              "rule does not catch and from people placed from their heads, whose floor positions are less "
              "accurate. ")
    p += ("Macro-F1 averages the F1 of the levels that occur in the reference, so a level the reference rarely "
          "reaches counts as much as a common one: a few wrong frames at a rare level weigh heavily.</p>")
    out.append(p)
    return "\n".join(out)


def readiness(d: dict, M, info: dict, t: dict) -> str:
    """Section 8: what is ready, what limits it, and what to do before using it at a venue."""
    rep, card = d["rep"], d["card"]
    pct, table = M.pct, M.table
    size0 = str(rep["default_size"])
    r0 = rep["sizes"][size0]
    seqs = rep["sequences"]
    g = [rep["tracker_on_ground_truth"][n]["MOTA"] for n in seqs]
    found = [r0["count_tracker"][n]["mean_pred"] / r0["count_tracker"][n]["mean_true"] for n in seqs]
    rv = rep["recall_by_visibility"]
    hidden_found = (rv["iou"][0] + rv["visible_part"][0]) if "bands" in rv else None
    cal = rep.get("calibration", {})
    fits = lambda part: [cal[n][part]["robust"] for n in seqs if "height_m" in cal.get(n, {}).get(part, {}).get("robust", {})]
    dr = [x["distance_error_median"] for x in fits("whole video")]
    ar = [x["zone_area_error"] for x in fits("whole video")]
    d8 = [x["distance_error_median"] for x in fits("first 8 s")]
    new = variant_roles(rep)[0]
    agree = [rep["levels"][new][n][f"detector {size0}"]["agreement"] for n in seqs
             if f"detector {size0}" in rep["levels"][new].get(n, {})]
    acc = [a["accuracy"] for a in agree]
    sp = card["speed"]
    out = ["<h1>8. Is it ready for real use?</h1>"]
    add = out.append
    add('<div class="note good"><b>Verdict.</b> Ready for a supervised pilot: a second pair of eyes for staff who '
        "watch a venue, with the camera calibrated on site. Not yet ready to raise alarms on its own: it misses many "
        "people who are mostly hidden"
        + (f", its levels match the reference in {pct(min(acc))} to {pct(max(acc))} of the frames on MOT20" if acc else "")
        + ", and they have not yet been compared with the judgement of people.</div>")
    add("<h2>8.1 What is ready</h2><ul>")
    add(f"<li><b>Speed.</b> {sp['GPU ms (AMP)']:.1f} ms per frame for the detector on a laptop GPU and about "
        f"{M.LIVE['pipeline_ms']:.0f} ms for everything else; the live demo keeps up with 25 fps video. On a CPU "
        f"alone the detector takes {sp['CPU ms (fp32)']:.0f} ms, about "
        f"{1000 / (sp['CPU ms (fp32)'] + M.LIVE['pipeline_ms']):.0f} frames per second.</li>")
    add(f"<li><b>Tracking.</b> MOTA {min(g):.3f}–{max(g):.3f} with perfect detections (Section 6.4): the tracker "
        "itself is not the weak link.</li>")
    add("<li><b>Detector output cleaned up.</b> Second boxes on half-hidden people, which made crowds look denser "
        "than they are, are removed before tracking (Sections 1.5 and 6.6).</li>")
    add("<li><b>Calibration tools.</b> A camera from measured floor points with an honest leave-one-out error, a "
        "pass/fail check against distances measured separately, and automatic rescaling to the stream size. "
        + (f"Without any measurement, the camera estimated from the people measures distances within "
           f"{100 * min(dr):.0f}–{100 * max(dr):.0f}% on whole MOT20 videos (Section 6.5)." if dr else "") + "</li>")
    add("<li><b>Sensible levels.</b> Thresholds from published levels of service, so that the levels mean "
        "something outside this project; on the annotated tracks of MOT20 they rank the four scenes the way they "
        "look, and people walking in pairs no longer raise the level (Section 5.1).</li>")
    add("<li><b>One command for files, cameras and streams</b> (<code>crowdsense-run</code>), a CSV log of every "
        "zone in every frame, a script that scores the levels against hand labels, and unit tests for every "
        "module.</li></ul>")
    add("<h2>8.2 What limits it</h2><ol>")
    add("<li><b>Hidden people.</b> "
        + (f"The detector finds {pct(hidden_found)} of the people who are less than a quarter visible (Section 6.2), "
           "and " if hidden_found is not None else "")
        + f"CrowdSense counts {pct(min(found))} to {pct(max(found))} of the people in the four videos (Section 6.3). "
        "Zone densities and occupancy are low by about the same share. Trained on COCO photos only, the detector "
        "has seen few dense crowds.</li>")
    add("<li><b>No levels labelled by people yet.</b> The agreement with the annotated tracks (Section 6.6) "
        "measures what the detector changes, not whether the levels match what a steward would say. The target in "
        "<code>docs/TASKS.md</code>, Macro-F1 ≥ 0.8 against hand-labelled clips, is still unmeasured.</li>")
    add("<li><b>Calibration without measurements.</b> "
        + (f"An estimated camera puts the zone area {signed(min(ar))} to {signed(max(ar))} off on whole "
           "videos, so densities are off by about as much" if ar else "An estimated camera is approximate")
        + (f", and from only 8 seconds of footage distances can be off by up to {100 * max(d8):.0f}%. " if d8 else ". ")
        + "It assumes people 1.70 m tall and a 60° field of view; children, a zoom lens or a fisheye break it.</li>")
    add("<li><b>Scene assumptions.</b> A flat floor (no stairs or slopes) and one camera per area: people seen by "
        "two cameras are counted twice if their zones overlap.</li></ol>")
    add("<h2>8.3 Before using it at a venue</h2>")
    add(table(["step", "how", "pass mark"], [
        ["1. Mount the camera high", "4–8 m up, looking down 30–45°, so that fewer people hide others", "people's "
         "feet visible in most of the zone"],
        ["2. Calibrate", "mark ≥ 6 floor points measured with a tape; <code>calibrate.py points</code>",
         "leave-one-out error ≤ 0.1 m"],
        ["3. Check the calibration", "4 or more distances measured separately, across the zone; "
         "<code>calibrate.py check</code>", "all within ±10%"],
        ["4. Walk test", "walk a measured distance at a timed pace, in the near and far part of the zone",
         "speed error ≤ 0.2 m/s"],
        ["5. Label and score", "record 10–20 min at quiet and busy times, label the level by hand every 10 s; "
         "<code>score_levels.py</code>", "Macro-F1 ≥ 0.8"],
        ["6. Adjust", "change thresholds per zone in the camera file where the labels disagree, then score again",
         "no labelled CROWDED or CRITICAL time reported as OK"],
        ["7. Run", "a computer with a GPU for 25 fps (a CPU alone manages about 20); keep the CSV log and store no "
         "video unless needed", "keeps up with the camera"]], num_from=9))
    add("<h2>8.4 What would improve the detector most</h2><ul>"
        "<li><b>Crowd training data.</b> Images of dense crowds with both full-body and visible-part boxes "
        "(CrowdHuman) would teach the detector the people it now misses; it could not be downloaded for this project.</li>"
        "<li><b>A threshold per input size.</b> The score threshold was chosen at 640 px; larger inputs give better "
        "boxes but lower scores (Section 6.1), so each size needs its own threshold, chosen on COCO minival.</li>"
        "<li><b>Heads instead of bodies in very dense crowds.</b> There often little more than heads is visible; a "
        "head detector or a density map is the usual answer.</li></ul>")
    return "\n".join(out)


def variant_roles(rep: dict) -> tuple[str, str | None, str | None]:
    """The settings variants of the evaluation: the current one (first), the old thresholds, and the current
    thresholds with every detector box kept."""
    variants = list(rep["levels"])
    raw = rep.get("settings", {})
    new = variants[0]
    lv = lambda v: raw.get(v, {}).get("levels")
    old = next((v for v in variants[1:] if lv(v) != lv(new)), None)
    every = next((v for v in variants[1:] if lv(v) == lv(new) and not raw.get(v, {}).get("remove_second_boxes", True)
                  and raw.get(new, {}).get("remove_second_boxes", True)), None)
    if not raw and len(variants) > 1:          # older reports: the last file was the old thresholds
        old = variants[-1]
    return new, old, every


def levels_parts(d: dict, M, info: dict) -> dict:
    """Figure 12 (a level timeline per sequence) and the agreement table of Section 6.6."""
    rep = d["rep"]
    size0 = str(rep["default_size"])
    new, old, every = variant_roles(rep)
    det = f"detector {size0}"
    strips, rows = [], []
    for n in rep["sequences"]:
        lv = rep["levels"].get(new, {}).get(n)
        if not lv or det not in lv:
            continue
        series = []
        if old and (old, n, "reference") in d["levels"]:
            series.append(("old thresholds, annotated", d["levels"][(old, n, "reference")]))
        series.append(("annotated tracks (reference)", d["levels"][(new, n, "reference")]))
        if every and (every, n, det) in d["levels"]:
            series.append((f"detector {size0} px, every box", d["levels"][(every, n, det)]))
        series.append((f"detector {size0} px, CrowdSense", d["levels"][(new, n, det)]))
        fps = info.get(n, {}).get("fps", 25.0)
        strips.append(f'<div class="strip"><div class="strip-title"><b>{n}</b> · {SCENES.get(n, "")} · '
                      f'{len(series[0][1]) / fps:.0f} s</div>{M.level_strip_svg(series, fps)}</div>')
        a = lv[det]["agreement"]
        row = [n, level_shares(lv["reference"]["shares"], M), level_shares(lv[det]["shares"], M),
               M.pct(a["accuracy"]), f"{a['macro_f1']:.2f}"]
        if every:
            b = rep["levels"][every].get(n, {}).get(det, {}).get("agreement")
            row.append(M.pct(b["accuracy"]) if b else "")
        rows.append(row)
    cap = ("Figure 12. The level of every frame. The reference uses the new thresholds on the annotated tracks "
           "(perfect detection and tracking); the bottom row is what CrowdSense reports with our detector and "
           f"tracker at {size0} px")
    cap += (", and the row above it the same with every detector box kept (no removal of second boxes)" if every
            else "") + (". The top row is the reference with the old thresholds." if old else ".")
    fig = M.figure("".join(strips) + M.legend_levels(), cap + " The camera of each sequence is estimated from its "
                   "annotated people.")
    head = ["sequence", "annotated tracks (reference)", f"CrowdSense, detector {size0} px", "same level as the "
            "reference", "Macro-F1"] + (["same level, every box kept"] if every else [])
    tab = M.table(head, rows, num_from=3, cls="seq")
    return {"levels_figure": fig, "levels_table": tab}
