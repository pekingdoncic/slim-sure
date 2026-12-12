"""Append comparable per-scene, per-bag-size, and per-query results to the verified final report."""
import csv
from pathlib import Path
from statistics import mean, median
import sys

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))
from common import atomic, locked, read_json, sha
from final_check import shown_percentage
from server_guard import require_server

REPORT = BASE / "results/comparison3_20261211_v1"
MODELS = ("SURE", "SLiM", "fixed8")
MARKER = "## 按图包大小和场景比较"

def rows(path):
    with path.open(newline="") as table:
        return list(csv.DictReader(table))

def main():
    require_server()
    runs = read_json(REPORT / "status.json")["runs"]
    audit = read_json(REPORT / "cross_check.json")
    support = read_json(REPORT / "tp_keypoint_distribution.json")
    assert support["bags"] == 840 and support["runs"] == runs
    tables = {}
    for name in MODELS:
        out = BASE / "results" / runs[name]
        tables[name] = {}
        for domain, total in (("tp", 840), ("eth", 13)):
            path = out / (domain + "_refined_units.csv")
            assert sha(path) == audit[name][domain]["stages"]["refined"]["csv_sha256"]
            data = rows(path)
            assert len(data) == total
            tables[name][domain] = data
        q = rows(out / "inloc_localization_queries.csv")
        assert len(q) == audit[name]["inloc"]["queries"] == 356
        tables[name]["inloc"] = q
    for domain, keys in (("tp", ("scene", "bag")), ("eth", ("scene",)), ("inloc", ("query",))):
        identities = [[tuple(row[k] for k in keys) for row in tables[m][domain]] for m in MODELS]
        assert identities[0] == identities[1] == identities[2]
    text = [MARKER, "", "Texture-Poor 每个尺寸有 280 个图包。每格依次给出末轮有稀疏点的图包数，以及对该尺寸全部图包取均值的 AUC@3° / 5° / 10°（%）。", "",
            "| 每包图像数 | SURE | SLiM | fixed8 |", "|---:|---:|---:|---:|"]
    for size in (5, 10, 20):
        cells = []
        for name in MODELS:
            group = [r for r in tables[name]["tp"] if int(r["images"]) == size]
            assert len(group) == 280
            count = sum(int(r["points3D"]) > 0 for r in group)
            scores = " / ".join(shown_percentage(mean(float(r[f'auc@{threshold}']) for r in group)) for threshold in (3,5,10))
            cells.append(f"{count}/280，{scores}")
        text.append("| " + str(size) + " | " + " | ".join(cells) + " |")
    text += ["", "下表把 SURE 和 fixed8 的同一图包逐一配对。最后两列仅对两者都注册了全部相机的图包取平均，分母逐行列出。", "",
             "| 阶段 | 两者都建出模型的图包 | 两者均全相机注册的图包 | SURE AUC@5° | fixed8 AUC@5° |",
             "|---|---:|---:|---:|---:|"]
    for stage, label in (("coarse","粗重建"),("refined_1","第一轮"),("refined","第二轮")):
        paired = []
        for name in ("SURE","fixed8"):
            src = BASE / "results" / runs[name] / ("tp_"+stage+"_units.csv")
            assert sha(src) == audit[name]["tp"]["stages"][stage]["csv_sha256"]
            paired.append(rows(src))
        aligned = list(zip(*paired))
        assert len(aligned) == 840 and all((a["scene"],a["bag"],a["images"]) == (b["scene"],b["bag"],b["images"]) for a,b in aligned)
        shared = sum(int(a["points3D"])>0 and int(b["points3D"])>0 for a,b in aligned)
        full = [(float(a["auc@5"]),float(b["auc@5"])) for a,b in aligned if a["registered"]==b["registered"]==a["images"]]
        asure,afixed = (mean(t) for t in zip(*full))
        text.append(f"| {label} | {shared}/840 | {len(full)}/840 | {asure:.2f}% | {afixed:.2f}% |")
    text += ["", "ETH3D 每格依次为同一场景两轮精修点云的准确率 / 完整率（2 cm，%）。", "",
             "| 场景 | SURE | SLiM | fixed8 |", "|---|---:|---:|---:|"]
    for i, ref in enumerate(tables[MODELS[0]]["eth"]):
        cells = []
        for name in MODELS:
            e = tables[name]["eth"][i]
            cells.append(f"{float(e['accuracy@0.02']):.2f} / {float(e['completeness@0.02']):.2f}")
        text.append("| " + ref["scene"] + " | " + " | ".join(cells) + " |")
    text += ["", "InLoc 的分母是 356 张查询。内点占比先按每张查询的 PnP 内点数除以有效扫描 2D–3D 对应数，再对所有查询取中位数。零对应查询的比例记为零。", "",
             "| 模型 | 每查询有效 2D–3D 对应中位数 | 每查询内点中位数 | 每查询内点占比中位数 | 检索回退位姿 |",
             "|---|---:|---:|---:|---:|"]
    for name in MODELS:
        q = tables[name]["inloc"]
        n = [int(r["scan_correspondences"]) for r in q]
        k = [int(r["inliers"]) for r in q]
        frac = [100 * a / b if b else 0.0 for a,b in zip(k,n)]
        summary = read_json(BASE / "results" / runs[name] / "inloc_localization_metrics.json")
        assert median(k) == audit[name]["inloc"]["median_inliers"]
        text.append(f"| {name} | {median(n):,.1f} | {median(k):,.1f} | {median(frac):.2f}% | {summary['fallback']} |")
    text += ["", "Texture-Poor 的空间分布统计使用交给 COLMAP 的原图关键点。全套 840 包的图像均为 840 × 840，边缘宽度为 20 px，有点网格数按每张图上的 8 × 8 格统计。", "",
             "| 模型 | 全部点在边缘的图包 | 边缘点至少 90% 的图包 | 每图有点网格数中位数 / 64 |",
             "|---|---:|---:|---:|"]
    for name in MODELS:
        v = support["current"][name]
        assert v["bags"] == 840
        text.append(f"| {name} | {v['all_points_on_edge']} | {v['at_least_90pct_on_edge']} | {v['median_per_image_occupied_cells']:g} |")
    text += ["", "逐包点数和每张图的覆盖格数保存在[关键点空间分布](tp_keypoint_distribution.json)。两种基线的作者原生推理抽查见 [SURE](sure_native_check.json) 和 [SLiM](slim_native_check.json)。"]
    file = REPORT / "FINAL_COMPARISON.md"
    with locked(REPORT / "final_details.lock"):
        head = file.read_text().split("\n" + MARKER, 1)[0].rstrip()
        atomic(file, head + "\n\n" + "\n".join(text) + "\n")

def wait_for_report():
    import time
    while True:
        support = REPORT / "tp_keypoint_distribution.json"
        if ((REPORT / "FINAL_COMPARISON.md").is_file() and (REPORT / "cross_check.json").is_file()
                and support.is_file() and read_json(support)["bags"] == 840):
            return
        time.sleep(45)

if __name__ == "__main__":
    if "--wait" in sys.argv:
        wait_for_report()
    main()
    print("Detailed comparison verified and published.", flush=True)
