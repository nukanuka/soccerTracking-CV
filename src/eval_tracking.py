# compares boxes to soccernet gt.txt
# - precision / recall / mean iou at iou >= 0.5
# - flicker: how many times a gt player's box turns off and back on
# - jitter: frame to frame change in (our box - gt box), so real motion doesnt count
# - id switches (only if the csv has an id column)
# - team confusion matrix vs gameinfo.ini
#   python src/eval_tracking.py --gt .../SNMOT-116 --pred results/tracks.csv
import argparse, configparser, csv, os
from collections import defaultdict
import numpy as np
from detect import iou


def load_gt(seq):
    gt = defaultdict(list)
    for line in open(os.path.join(seq, "gt", "gt.txt")):
        f, i, x, y, w, h = [float(v) for v in line.split(",")[:6]]
        gt[int(f)].append((int(i), (x, y, w, h)))
    cfg = configparser.ConfigParser()
    cfg.read(os.path.join(seq, "gameinfo.ini"))
    role = {}
    for k, v in cfg["Sequence"].items():
        if k.startswith("trackletid_"):
            r = v.split(";")[0].strip()
            role[int(k.split("_")[1])] = ("L" if "left" in r else "R" if "right" in r
                                          else "REF" if "referee" in r else "ball")
    return gt, role


def load_pred(path):
    pred = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            pred[int(r["frame"])].append((int(r["id"]) if "id" in r else -1,
                                          tuple(float(r[k]) for k in "xywh"), r["team"]))
    return pred


def match(g, p, thr=0.5):
    pairs = sorted(((iou(gb, pb), i, j) for i, (_, gb) in enumerate(g)
                    for j, (_, pb, _) in enumerate(p)), reverse=True)
    ug, up, out = set(), set(), []
    for s, i, j in pairs:
        if s < thr:
            break
        if i in ug or j in up:
            continue
        ug.add(i); up.add(j); out.append((i, j, s))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--pitch", help="pitch_tracks.csv from minimap.py, adds minimap rmse")
    ap.add_argument("--H", default="results/H_per_frame.npy")
    ap.add_argument("--last-frame", type=int, default=575, help="only frames where H was checked by eye")
    a = ap.parse_args()
    gt, role = load_gt(a.gt)
    pred = load_pred(a.pred)

    tp = n_gt = n_pred = 0
    ious, hit = [], defaultdict(dict)  # hit[gt_id][frame] = (pred_id, pred box, gt box, team)
    for f in sorted(gt):
        g = [x for x in gt[f] if role.get(x[0]) != "ball"]
        p = pred.get(f, [])
        n_gt += len(g); n_pred += len(p)
        for i, j, s in match(g, p):
            tp += 1; ious.append(s)
            hit[g[i][0]][f] = (p[j][0], p[j][1], g[i][1], p[j][2])

    # flicker = times a gt player is covered, then missed, then covered again
    flicker, jit, idsw = 0, [], 0
    for gid, fr in hit.items():
        frames = [f for f in sorted(gt) if any(x[0] == gid for x in gt[f])]
        cov = [f in fr for f in frames]
        flicker += sum(1 for k in range(1, len(cov)) if cov[k] and not cov[k - 1] and any(cov[:k]))
        ids = [fr[f][0] for f in frames if f in fr]
        idsw += sum(1 for k in range(1, len(ids)) if ids[k] != ids[k - 1])
        for f in frames:
            if f in fr and f - 1 in fr:
                e1 = np.subtract(fr[f][1], fr[f][2]); e0 = np.subtract(fr[f - 1][1], fr[f - 1][2])
                jit.append(np.abs(e1 - e0))
    jit = np.mean(jit, axis=0)

    # team confusion: rows = gt (L, R, REF), cols = pred (A, B, REF, none)
    rows, cols = ["L", "R", "REF"], ["A", "B", "REF", ""]
    cm = np.zeros((3, 4), int)
    for gid, fr in hit.items():
        if role.get(gid) in rows:
            for v in fr.values():
                cm[rows.index(role[gid]), cols.index(v[3] if v[3] in cols else "")] += 1
    acc1 = (cm[0, 0] + cm[1, 1] + cm[2, 2]) / cm.sum()
    acc2 = (cm[0, 1] + cm[1, 0] + cm[2, 2]) / cm.sum()

    print(f"precision {tp / n_pred:.3f}  recall {tp / n_gt:.3f}  mean IoU (matched) {np.mean(ious):.3f}")
    print(f"flicker events (box off then back on) {flicker}  ({flicker / len(hit):.1f} per player)")
    print(f"jitter px/frame  x {jit[0]:.2f}  y {jit[1]:.2f}  w {jit[2]:.2f}  h {jit[3]:.2f}")
    if "id" in open(a.pred).readline():
        print(f"id switches {idsw}")
    print("team confusion (rows gt L/R/REF, cols pred A/B/REF/none):")
    print(cm)
    print(f"team accuracy {max(acc1, acc2):.3f} (best of the two A/B mappings)")

    # minimap rmse: gt foot point and our point both go through the same H,
    # so this measures tracking/smoothing error on the map, not the homography itself
    if a.pitch:
        from homography import project
        Hs = np.load(a.H)
        ours = {}
        with open(a.pitch) as f:
            for r in csv.DictReader(f):
                ours[(int(r["frame"]), int(r["id"]))] = [float(r[k]) for k in
                                                         ("pitch_x", "pitch_y", "pitch_x_s", "pitch_y_s")]
        er, es = [], []
        for gid, fr in hit.items():
            for f, (pid, pb, gb, _) in fr.items():
                if f > a.last_frame or (f, pid) not in ours:
                    continue
                H = Hs if Hs.ndim == 2 else Hs[f - 1]
                g = project(H, [[gb[0] + gb[2] / 2, gb[1] + gb[3]]])[0]
                o = ours[(f, pid)]
                er.append(np.sum((np.array(o[:2]) - g) ** 2))
                es.append(np.sum((np.array(o[2:]) - g) ** 2))
        rr, rs = np.sqrt(np.mean(er)), np.sqrt(np.mean(es))
        print(f"minimap rmse frames 1-{a.last_frame} ({len(er)} points): raw {rr:.2f} m ({rr * 6:.1f} px), "
              f"smoothed {rs:.2f} m ({rs * 6:.1f} px) at 6 px/m")


if __name__ == "__main__":
    main()
