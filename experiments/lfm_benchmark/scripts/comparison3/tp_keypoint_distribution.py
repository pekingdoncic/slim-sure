"""Describe the spatial support of the exact keypoints supplied to COLMAP on Texture-Poor SfM."""
from pathlib import Path
from statistics import median
import json
import sys
import time

import h5py
import numpy as np

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))
from common import dump, locked, read_json, sha
from server_guard import require_server

OUTPUT = BASE / "results/comparison3_20261211_v1"

def bag_record(rid, unit):
    folder = BASE / "work" / rid / "df_geometry/tp" / unit["scene"] / unit["bag"]
    inputs = read_json(folder / "df_input.json")
    coarse = read_json(folder / "coarse_result.json")
    file = folder / "keypoints.h5"
    assert inputs["unit_digest"] == coarse["unit_digest"]
    assert inputs["infer_hash"] == coarse["infer_hash"]
    assert sha(file) == inputs["bytes_sha256"][file.name]
    count, edge, cells = 0, 0, []
    with h5py.File(file, "r") as data:
        assert sorted(data.keys()) == sorted(Path(p).name for p in inputs["images"])
        for label in sorted(data.keys()):
            xy = data[label][...] + 0.5  # hloc converts OpenCV to COLMAP pixel centers on import
            assert xy.ndim == 2 and xy.shape[1] == 2
            count += len(xy)
            edge += int(np.count_nonzero(np.any((xy < 20) | (xy > 820), axis=1)))
            grid = np.clip((xy * (8 / 840)).astype(np.int32), 0, 7)
            cells.append(int(np.unique(grid[:, 0] + 8 * grid[:, 1]).size))
    assert count == inputs["keypoints"]
    return dict(scene=unit["scene"], bag=unit["bag"], unique_keypoints=count,
                edge_keypoints=edge, occupied_of_64_per_view=cells, registered=coarse["registered"],
                coarse_points=coarse["points3D"])

def summarize(rows):
    counts = [(r["unique_keypoints"], r["edge_keypoints"]) for r in rows if r["unique_keypoints"]]
    return dict(bags=len(rows), nonempty_bags=len(counts),
                coarse_reconstructed=sum(r["coarse_points"] > 0 for r in rows),
                all_points_on_edge=sum(e == n for n, e in counts),
                at_least_90pct_on_edge=sum(10 * e >= 9 * n for n, e in counts),
                median_per_bag_edge_pct=median(100 * e / n for n, e in counts) if counts else None,
                median_per_image_occupied_cells=median(x for r in rows for x in r["occupied_of_64_per_view"]),
                edge_points=sum(e for n, e in counts), keypoints=sum(n for n, e in counts))

def main():
    require_server()
    with locked(OUTPUT / "tp_keypoint_distribution.lock"):
        runs = read_json(OUTPUT / "status.json")["runs"]
        reference = read_json(BASE / "results" / runs["fixed8"] / "tp_inputs.json")
        assert len(reference["units"]) == 840
        assert {tuple(s) for row in reference["rows"] for s in row["wh"]} == {(840, 840)}
        rows = {m: [] for m in runs}
        for target in (100, 840):
            while min(read_json(OUTPUT / "status.json")["results"][m+"_tp"]["coarse"] for m in runs) < target:
                time.sleep(45)
            for model,rid in runs.items():
                for unit in reference["units"][len(rows[model]):target]:
                    rows[model].append(bag_record(rid, unit))
            report = dict(bags=target, all_bags=840, input_pixels=[840,840], border_width_px=20,
                          grid=[8,8], coordinate_system="COLMAP pixel centers", scope="descriptive, after matching",
                          runs=runs, first_100={m:summarize(v[:100]) for m,v in rows.items()},
                          current={m:summarize(v) for m,v in rows.items()}, per_bag=rows)
            dump(OUTPUT/"tp_keypoint_distribution.json", report)
            print(json.dumps(dict(bags=target,models=report["current"])),flush=True)

if __name__ == "__main__":
    main()
