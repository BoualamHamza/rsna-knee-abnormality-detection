"""Turn one knee MRI study into up to six tidy volumes that look alike from knee to knee.

Used both to prepare the training set (notebook 08) and at submission time (notebook 12), so
training and test images are built by exactly the same code.

What happens to a study (notebook 07 explains why):
- one series per slot (plane x fluid-sensitive x fat-sat); duplicates -> prefer 2D, then more slices
- slices sorted by position along the slice normal (InstanceNumber is reversed in 36% of series)
- every plane rotated/flipped into one display frame (patient LPS: +x left, +y posterior, +z superior)
    sagittal: slices along +x, columns +y, rows -z
    coronal : slices along +y, columns +x, rows -z
    axial   : slices along +z, columns +x, rows +y
- right knees mirrored along x, so every knee is laid out like a left knee
  (side from the Laterality tag, else sign of the knee centre's x if |x| >= 25 mm, else unknown)
- slices thinner than ~3 mm averaged into 3.5 mm slabs (3D series look like 2D ones)
- at most 32 central slices; in-plane resampled to OUT_MM/OUT_PX mm/px, centre crop/pad to OUT_PX^2
- intensity clipped to the series' 1st-99.5th percentile, stored as uint8
"""
from __future__ import annotations

import io
import os

import cv2
import numpy as np
import pydicom

SLOTS = ["sag_fluid_fs", "sag_nonfluid_nofs", "cor_fluid_fs",
         "cor_nonfluid_nofs", "axi_fluid_fs", "axi_nonfluid_nofs"]
# Output grid: OUT_MM of knee across OUT_PX pixels. 256 px = 0.63 mm/px;
# 384 px = 0.42 mm/px. Set KNEE_OUT_PX before importing; the submission must use the same
# value as the cache the model was trained on.
OUT_PX = int(os.environ.get("KNEE_OUT_PX", 256))
OUT_MM = float(os.environ.get("KNEE_OUT_MM", 160.0))
MM_PER_PX = OUT_MM / OUT_PX
SLAB_MM = 3.5
THIN_MM = 3.0
MAX_SLICES = 32
SIDE_MIN_ABS_X_MM = 25.0

_X, _Y, _Z = np.eye(3)
FRAME = {
    "Sagittal": {"slice": _X, "col": _Y, "row": -_Z},
    "Coronal": {"slice": _Y, "col": _X, "row": -_Z},
    "Axial": {"slice": _Z, "col": _X, "row": _Y},
}
PLANES = ["Sagittal", "Coronal", "Axial"]
HDR_TAGS = ["ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing", "Rows", "Columns",
            "InstanceNumber", "MRAcquisitionType", "Laterality", "RescaleSlope",
            "RescaleIntercept", "PhotometricInterpretation"]


def slot_name(plane: str, fluid: int, fs: int) -> str:
    return f"{plane[:3].lower()}_{'fluid' if fluid == 1 else 'nonfluid'}_{'fs' if fs == 1 else 'nofs'}"


def nearest_slot(slot: str) -> str | None:
    """Map a combination never seen in training (e.g. sag_fluid_nofs) onto a known slot."""
    if slot in SLOTS:
        return slot
    plane, fluid, _ = slot.split("_")
    for s in SLOTS:                      # same plane and fluid flag first, then same plane
        if s.startswith(f"{plane}_{fluid}_"):
            return s
    return next((s for s in SLOTS if s.startswith(plane + "_")), None)


def read_headers(series_dir: str) -> list[dict]:
    recs = []
    for f in sorted(os.listdir(series_dir)):
        if not f.endswith(".dcm"):
            continue
        p = os.path.join(series_dir, f)
        try:
            ds = pydicom.dcmread(p, stop_before_pixels=True, specific_tags=HDR_TAGS)
            recs.append({
                "path": p,
                "ipp": np.array([float(v) for v in ds.ImagePositionPatient]),
                "iop": np.array([float(v) for v in ds.ImageOrientationPatient]),
                "ps": [float(v) for v in ds.PixelSpacing],
                "rows": int(ds.Rows), "cols": int(ds.Columns),
                "acq": str(ds.get("MRAcquisitionType", "") or ""),
                "lat": str(ds.get("Laterality", "") or "").strip().upper(),
                "slope": float(ds.get("RescaleSlope", 1) or 1),
                "inter": float(ds.get("RescaleIntercept", 0) or 0),
                "mono1": str(ds.get("PhotometricInterpretation", "")) == "MONOCHROME1",
            })
        except Exception:                # missing geometry or unreadable header: skip the slice
            continue
    return recs


def series_geometry(recs: list[dict]) -> dict | None:
    """Sort slices along the normal; keep those sharing the first slice's orientation and size."""
    if not recs:
        return None
    ref = recs[0]
    keep = [x for x in recs if np.allclose(x["iop"], ref["iop"], atol=1e-3)
            and x["rows"] == ref["rows"] and x["cols"] == ref["cols"]]
    r, c = ref["iop"][:3], ref["iop"][3:]
    n = np.cross(r, c)
    pos = np.array([x["ipp"] @ n for x in keep])
    o = np.argsort(pos, kind="stable")
    keep, pos = [keep[i] for i in o], pos[o]
    uniq = np.r_[True, np.diff(pos) > 1e-3]           # duplicate positions: keep the first
    keep, pos = [k for k, u in zip(keep, uniq) if u], pos[uniq]
    if len(keep) < 2:
        return None
    ps, rows, cols = ref["ps"], ref["rows"], ref["cols"]
    centre = np.mean([x["ipp"] for x in keep], axis=0) + r * cols * ps[1] / 2 + c * rows * ps[0] / 2
    return {"recs": keep, "pos": pos, "r": r, "c": c, "n": n, "centre": centre,
            "spacing": float(np.median(np.diff(pos))),
            "plane": PLANES[int(np.argmax(np.abs(n)))],
            "acq": ref["acq"], "lat": next((x["lat"] for x in keep if x["lat"] in ("L", "R")), "")}


def load_slice(rec: dict) -> np.ndarray | None:
    try:
        a = pydicom.dcmread(rec["path"]).pixel_array
    except Exception:
        try:                              # compressed syntaxes without pylibjpeg: GDCM inside SimpleITK
            import SimpleITK as sitk
            a = sitk.GetArrayFromImage(sitk.ReadImage(rec["path"]))
            a = a[0] if a.ndim == 3 and a.shape[0] == 1 else a
        except Exception:
            return None
    if a.ndim != 2 or a.shape != (rec["rows"], rec["cols"]):
        return None
    a = a.astype(np.float32) * rec["slope"] + rec["inter"]
    return a.max() - a if rec["mono1"] else a


def decide_side(geos: list[dict]) -> tuple[str, str]:
    """-> (side 'L'/'R'/'U', source 'tag'/'geometry'/'unknown')."""
    tags = [g["lat"] for g in geos if g["lat"] in ("L", "R")]
    if tags:
        return max(set(tags), key=tags.count), "tag"
    if geos:
        x = float(np.median([g["centre"][0] for g in geos]))
        if abs(x) >= SIDE_MIN_ABS_X_MM:
            return ("L" if x > 0 else "R"), "geometry"      # LPS: +x is the patient's left
    return "U", "unknown"


def _slab_average(vol: np.ndarray, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.floor((pos - pos[0]) / SLAB_MM).astype(int)
    out, out_pos = [], []
    for k in np.unique(idx):
        m = idx == k
        out.append(vol[m].mean(axis=0))
        out_pos.append(pos[m].mean())
    return np.stack(out), np.array(out_pos)


def build_volume(geo: dict, side: str) -> tuple[np.ndarray, dict]:
    """One series -> (D, 256, 256) uint8 in the canonical frame, plus what was done to it."""
    recs, pos, r, c, n = geo["recs"], geo["pos"], geo["r"], geo["c"], geo["n"]
    info = {"n_src": len(recs), "spacing_mm": round(geo["spacing"], 3), "plane_geom": geo["plane"]}

    # Decode only slices inside the central window we will keep.
    half = MAX_SLICES * max(geo["spacing"], SLAB_MM) / 2
    mid = (pos[0] + pos[-1]) / 2
    sel = np.flatnonzero((pos >= mid - half - 1e-3) & (pos <= mid + half + 1e-3))
    arrs, kept_pos = [], []
    for i in sel:
        a = load_slice(recs[i])
        if a is not None:
            arrs.append(a)
            kept_pos.append(pos[i])
    info["n_failed"] = int(len(sel) - len(arrs))
    if len(arrs) < 2:
        raise ValueError(f"only {len(arrs)} decodable slices")
    vol, vpos = np.stack(arrs), np.array(kept_pos)
    if geo["spacing"] < THIN_MM:
        vol, vpos = _slab_average(vol, vpos)
        info["slabbed"] = True

    F = FRAME[geo["plane"]]
    row_sp, col_sp = recs[0]["ps"]                       # PixelSpacing = [between rows, between columns]
    col_vec, row_vec = r, c                              # array axis 2 advances along r, axis 1 along c
    if abs(c @ F["col"]) > abs(r @ F["col"]):
        vol = vol.transpose(0, 2, 1)
        col_vec, row_vec, row_sp, col_sp = c, r, col_sp, row_sp
        info["transposed"] = True
    if col_vec @ F["col"] < 0:
        vol = vol[:, :, ::-1]
        info["flip_col"] = True
    if row_vec @ F["row"] < 0:
        vol = vol[:, ::-1, :]
        info["flip_row"] = True
    if n @ F["slice"] < 0:
        vol = vol[::-1]
        info["flip_slice"] = True
    if side == "R":                                     # mirror along patient x
        vol = vol[::-1] if geo["plane"] == "Sagittal" else vol[:, :, ::-1]
        info["mirrored"] = True

    if len(vol) > MAX_SLICES:
        s0 = (len(vol) - MAX_SLICES) // 2
        vol = vol[s0:s0 + MAX_SLICES]

    H, W = vol.shape[1:]
    new_h, new_w = max(1, round(H * row_sp / MM_PER_PX)), max(1, round(W * col_sp / MM_PER_PX))
    interp = cv2.INTER_AREA if new_h < H else cv2.INTER_LINEAR
    out = np.zeros((len(vol), OUT_PX, OUT_PX), np.float32)
    for k, sl in enumerate(vol):
        rs = cv2.resize(np.ascontiguousarray(sl), (new_w, new_h), interpolation=interp)
        y0, x0 = (new_h - OUT_PX) // 2, (new_w - OUT_PX) // 2      # centre crop (negative -> pad)
        ys, xs = max(y0, 0), max(x0, 0)
        yd, xd = max(-y0, 0), max(-x0, 0)
        h, w = min(OUT_PX - yd, new_h - ys), min(OUT_PX - xd, new_w - xs)
        out[k, yd:yd + h, xd:xd + w] = rs[ys:ys + h, xs:xs + w]
    lo, hi = np.percentile(out[:, ::4, ::4], [1, 99.5])
    u8 = (np.clip((out - lo) / max(hi - lo, 1e-6), 0, 1) * 255).round().astype(np.uint8)
    info.update(D=len(u8), fov_mm=round(H * row_sp, 1))
    return u8, info


def process_study(study_dir: str, series_rows) -> tuple[dict, list[dict], dict]:
    """series_rows: iterable of (SeriesInstanceUID, Anatomical_Plane, Fluid_Sensitive, Fat_Suppression).
    Returns ({slot: uint8 volume}, per-series meta rows, study meta). Never raises."""
    study = os.path.basename(os.path.normpath(study_dir))
    meta, cands = [], []
    for se, plane, fluid, fs in series_rows:
        row = {"StudyInstanceUID": study, "SeriesInstanceUID": se,
               "slot": nearest_slot(slot_name(plane, int(fluid), int(fs)))}
        try:
            geo = series_geometry(read_headers(os.path.join(study_dir, se)))
            if geo is None:
                raise ValueError("no usable geometry")
            cands.append((row, geo))
        except Exception as e:
            row["status"] = f"error: {type(e).__name__}: {e}"[:200]
            meta.append(row)

    side, side_src = decide_side([g for _, g in cands])
    best = {}
    for row, geo in cands:
        key = (geo["acq"].upper() != "3D", len(geo["recs"]))       # prefer 2D, then more slices
        if row["slot"] is None:
            row["status"] = "skipped: unknown slot"
            meta.append(row)
        elif row["slot"] not in best or key > best[row["slot"]][0]:
            if row["slot"] in best:
                best[row["slot"]][1]["status"] = "skipped: duplicate slot"
                meta.append(best[row["slot"]][1])
            best[row["slot"]] = (key, row, geo)
        else:
            row["status"] = "skipped: duplicate slot"
            meta.append(row)

    vols = {}
    for slot, (_, row, geo) in best.items():
        try:
            vols[slot], info = build_volume(geo, side)
            row.update(info, status="ok")
        except Exception as e:
            row["status"] = f"error: {type(e).__name__}: {e}"[:200]
        meta.append(row)
    study_meta = {"StudyInstanceUID": study, "side": side, "side_source": side_src,
                  "n_slots": len(vols), "slots": "+".join(s for s in SLOTS if s in vols)}
    return vols, meta, study_meta


def to_npz_bytes(vols: dict) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **vols)
    return buf.getvalue()


def study_job(args) -> tuple[str, bytes, list[dict], dict]:
    """Pool worker: (study_dir, series_rows) -> (study, npz bytes, series meta, study meta).
    Module-level so multiprocessing can pickle it under any start method."""
    import time
    study_dir, rows = args
    study = os.path.basename(os.path.normpath(study_dir))
    t = time.time()
    try:
        vols, meta, sm = process_study(study_dir, rows)
        blob = to_npz_bytes(vols)
    except Exception as e:                        # process_study never raises; belt and braces
        meta, blob = [], to_npz_bytes({})
        sm = {"StudyInstanceUID": study, "side": "U", "side_source": "unknown", "n_slots": 0,
              "slots": "", "error": f"{type(e).__name__}: {e}"[:200]}
    sm["seconds"] = round(time.time() - t, 2)
    sm["mb"] = round(len(blob) / 1e6, 2)
    return study, blob, meta, sm


def study_job_raw(args) -> tuple[str, dict, list[dict], dict]:
    """Pool worker for inference: like study_job but returns the volumes uncompressed."""
    study_dir, rows = args
    study = os.path.basename(os.path.normpath(study_dir))
    try:
        vols, meta, sm = process_study(study_dir, rows)
    except Exception as e:                        # never let one study kill the submission
        vols, meta = {}, []
        sm = {"StudyInstanceUID": study, "side": "U", "side_source": "unknown", "n_slots": 0,
              "slots": "", "error": f"{type(e).__name__}: {e}"[:200]}
    return study, vols, meta, sm
