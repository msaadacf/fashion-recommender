"""Shared test fixtures: a model trained on a tiny synthetic dataset, and a stand-in for R2."""
from __future__ import annotations

import io
from pathlib import Path

import pytest

from fashionrec.config import load_config
from fashionrec.data.synth import generate
from fashionrec.pipeline.train_all import run


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory):
    root = tmp_path_factory.mktemp("fr")
    generate(root / "raw", n_customers=700, n_products=120, weeks=8, seed=3, image_size=64)
    cfg = load_config(None, artifacts_dir=str(root / "artifacts"), device="cpu",
                      data={"raw_dir": str(root / "raw"), "work_dir": str(root / "work"), "weeks_history": 8,
                            "max_customers": None, "eval_users": None},
                      encoder={"kind": "dev", "image_size_stored": 64},
                      als={"factors": 8, "iterations": 3},
                      lightgcn={"dim": 8, "epochs": 2, "batch_size": 1024},
                      two_tower={"dim": 8, "hidden": 16, "epochs": 1, "batch_size": 256, "target_weeks": 3,
                                 "ablation": ["none"]},
                      ranker={"k_per_source": 10, "train_users": None, "lgbm_estimators": 20, "deepfm_epochs": 1,
                              "deepfm_batch": 512})
    report = run(cfg)
    return root, report


class FakeR2:
    """The few S3 calls the app and scripts make, served from a dict {key: bytes, or a size in bytes}.

    Records each download together with the large model files that were on disk next to it at that moment.
    """

    def __init__(self, objects: dict, bucket: str = "fashion-models"):
        self.objects, self.bucket, self.downloads = objects, bucket, []

    @staticmethod
    def _error(code: str):
        from botocore.exceptions import ClientError
        return ClientError({"Error": {"Code": code, "Message": code}}, "S3")

    def _find(self, bucket: str, key: str):
        if bucket != self.bucket:
            raise self._error("NoSuchBucket")
        if key not in self.objects:
            raise self._error("NoSuchKey")
        v = self.objects[key]
        return b"" if isinstance(v, int) else v

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self._find(Bucket, Key))}

    def download_file(self, bucket, key, filename):
        from fashionrec.serving.artifacts import LARGE
        data = self._find(bucket, key)
        folder = Path(filename).parent
        self.downloads.append((Path(filename).name, [f for f in LARGE if (folder / f).exists()]))
        Path(filename).write_bytes(data)

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None):
        if Bucket != self.bucket:
            raise self._error("NoSuchBucket")
        keys = sorted(k for k in self.objects if k.startswith(Prefix))
        start = int(ContinuationToken or 0)
        page = keys[start:start + 4]              # small pages, so paging is exercised
        more = start + 4 < len(keys)
        out = {"Contents": [{"Key": k, "Size": v if isinstance(v, int) else len(v)}
                            for k, v in ((k, self.objects[k]) for k in page)], "IsTruncated": more}
        if more:
            out["NextContinuationToken"] = str(start + 4)
        return out


@pytest.fixture
def fake_r2():
    return FakeR2
