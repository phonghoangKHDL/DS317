"""Resolve data and hand off notebook results within the current checkout."""

from dataclasses import asdict
import json
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile

import baf


BASE_SHA256 = "7bf10a37ce07e72e14c1b09e5efee3d27261baff4facc7da767b0474dcf9b809"
PUBLISHED_CAMPAIGN = "weighting_research_20261028_214637_b9a2294e"
PUBLISHED_SUPPLEMENTS = {"ce": "ce_0c139aa5b451", "sampling": "sampling_1827c85af012"}
SUITES = ("losses", "meta", "lsr", "xgboost")


def base_csv(root):
    path = Path(root) / "data/raw/Base.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Tải BAF Base.csv theo README rồi đặt tại {path}.")
    if baf.sha256(path) != BASE_SHA256:
        raise ValueError(f"SHA-256 của {path} khác bản Base.csv ghi trong README.")
    return path


def torch_runtime():
    import torch

    cuda = torch.cuda.is_available()
    return {
        "device": "cuda" if cuda else "cpu",
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "torch_cuda": torch.version.cuda,
    }


def workspace(root):
    """Keep run selection local to the current source, packages and device."""
    import gru

    root = Path(root)
    identity = {
        "data_sha256": BASE_SHA256,
        "versions": gru.research_versions(),
        "platform": platform.platform(),
        "runtime": torch_runtime(),
        "source": {
            name: baf.sha256(root / name)
            for name in (
                "src/baf.py", "src/gru.py", "src/reproduce.py",
                "supplement/reporting.py", "supplement/training.py",
                "docs/research_sources.json",
            )
        },
    }
    return root / "results/reproduction" / gru.research_hash(identity)[:16]


def remember_run(root, step, run):
    """Publish a run after its notebook has audited the result."""
    directory = workspace(root) / "runs"
    run = Path(run).resolve()
    if run.parent != directory.resolve() or not (run / "manifest.json").is_file():
        raise ValueError(f"Run không thuộc luồng tái lập hiện tại: {run}")
    marker = directory / f"{step}.json"
    with NamedTemporaryFile(mode="w", dir=directory, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump({"run": run.name, "manifest_sha256": baf.sha256(run / "manifest.json")}, stream)
    try:
        temporary.replace(marker)
    finally:
        temporary.unlink(missing_ok=True)


def completed_run(root, step):
    directory = workspace(root) / "runs"
    marker = directory / f"{step}.json"
    if not marker.is_file():
        raise FileNotFoundError(f"Chạy hết notebook {step} trong môi trường hiện tại trước.")
    record = json.loads(marker.read_text(encoding="utf-8"))
    run = (directory / record["run"]).resolve()
    if run.parent != directory.resolve() or not (run / "manifest.json").is_file():
        raise ValueError(f"Run notebook {step} không còn ở vị trí đã ghi: {run}")
    if baf.sha256(run / "manifest.json") != record["manifest_sha256"]:
        raise ValueError(f"Manifest của notebook {step} đã thay đổi: {run}")
    return run


def prepare_campaign(root):
    import gru

    path = base_csv(root)
    work = workspace(root)
    return gru.research_create_campaign(
        root, path, gru.ResearchConfig(), resume=work / "campaign",
        suites=SUITES, cache_root=work / "research_data",
    )


def campaign(root, *, allow_published=False):
    import gru

    root = Path(root).resolve()
    work = workspace(root)
    local = work / "campaign"
    if (local / "campaign.json").is_file():
        plan = gru.research_read(local / "campaign.json")
        cache = Path(plan["cache"]).resolve()
        source = {name: baf.sha256(root / "src" / name) for name in ("baf.py", "gru.py")}
        if (
            Path(plan["project"]) != root
            or not cache.is_relative_to((work / "research_data").resolve())
            or plan["suites"] != list(SUITES)
            or plan["config"] != json.loads(json.dumps(asdict(gru.ResearchConfig())))
            or plan["source"] != source
        ):
            raise ValueError(f"Campaign không khớp checkout và cấu hình hiện tại: {local}")
        if not (cache / "COMPLETE.json").is_file():
            raise FileNotFoundError(f"Thiếu feature cache tại {cache}. Chạy lại notebook 11.")
        return local, work, False
    prior_campaigns = (work.parent).glob("*/campaign/campaign.json")
    if allow_published and not local.exists() and not any(prior_campaigns):
        return (
            root / "results/research_campaigns" / PUBLISHED_CAMPAIGN,
            work.parent / "published",
            True,
        )
    raise FileNotFoundError("Chạy hết notebook 11 trong môi trường hiện tại trước.")


def evaluation(root, *, allow_published=False):
    path, output, published = campaign(root, allow_published=allow_published)
    source = path / "evaluation"
    if not (source / "EVALUATION_COMPLETE.json").is_file():
        raise FileNotFoundError("Chạy hết notebook 16 trước khi tổng hợp kết quả.")
    return source, output, published


def supplement_config(campaign_path):
    return {"campaign": str(campaign_path), "ratio": 0.1}
