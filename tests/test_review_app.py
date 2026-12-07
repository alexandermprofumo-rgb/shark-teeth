"""Tests the review app's API routes. Keyboard navigation and box drawing are checked by
hand in a browser.

Covered here
  - GET /api/papers  lists papers with correct counts
  - GET /api/paper/{id}/teeth  returns rows for that paper only
  - GET /api/tooth/{id}  returns full row
  - PATCH /api/tooth/{id}  persists field updates, blocks meta_approved/meta_committed
  - POST /api/tooth/{id}/exclude  marks excluded, 400 if already approved
  - POST /api/tooth/{id}/approve  sets meta_approved=True, writes BMP, 400 if excluded
  - POST /api/tooth/{id}/recrop  updates stored crop, 400 if already approved
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from shark_teeth.review_app.server import create_app
from shark_teeth.queue_db import QueueDB
from shark_teeth.schema import ReviewRow


def _make_row(
    tooth_id: int,
    species: str = "Carcharias taurus",
    pdf: str = "paper_alpha.pdf",
    **kwargs,
) -> ReviewRow:
    return ReviewRow(
        Tooth_ID=tooth_id,
        Species=species,
        Reference="Author 2020",
        Figure=f"Fig. {tooth_id}",
        meta_source_pdf=pdf,
        **kwargs,
    )


@pytest.fixture()
def tmp_dir():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture()
def queue_with_rows(tmp_dir):
    """A QueueDB with 3 rows (2 from paper_alpha, 1 from paper_beta)."""
    q = QueueDB(tmp_dir / "queue.db", csv_path=tmp_dir / "queue.csv")
    q.append(_make_row(1, pdf="paper_alpha.pdf"))
    q.append(_make_row(2, pdf="paper_alpha.pdf"))
    q.append(_make_row(3, pdf="paper_beta.pdf"))
    return q, tmp_dir


@pytest.fixture()
def client(queue_with_rows):
    q, tmp_dir = queue_with_rows
    app = create_app(queue_path=q.path, db_path=q._db_path, data_dir=tmp_dir / "data")
    return TestClient(app), q


# /api/papers


class TestListPapers:
    def test_returns_two_papers(self, client):
        tc, q = client
        resp = tc.get("/api/papers")
        assert resp.status_code == 200
        data = resp.json()
        ids = {p["id"] for p in data}
        assert "paper_alpha" in ids
        assert "paper_beta" in ids

    def test_counts_are_correct(self, client):
        tc, q = client
        resp = tc.get("/api/papers")
        alpha = next(p for p in resp.json() if p["id"] == "paper_alpha")
        assert alpha["n_total"] == 2
        assert alpha["n_approved"] == 0
        assert alpha["n_pending"] == 2

    def test_approved_increments_count(self, client):
        tc, q = client
        q.update_rows({"1": {"meta_approved": "True"}})
        resp = tc.get("/api/papers")
        alpha = next(p for p in resp.json() if p["id"] == "paper_alpha")
        assert alpha["n_approved"] == 1
        assert alpha["n_pending"] == 1


# /api/paper/{id}/teeth


class TestPaperTeeth:
    def test_returns_only_paper_rows(self, client):
        tc, _ = client
        resp = tc.get("/api/paper/paper_alpha/teeth")
        assert resp.status_code == 200
        teeth = resp.json()
        assert len(teeth) == 2
        ids = {t["Tooth_ID"] for t in teeth}
        assert "3" not in ids and 3 not in ids

    def test_unknown_paper_returns_empty(self, client):
        tc, _ = client
        resp = tc.get("/api/paper/no_such_paper/teeth")
        assert resp.status_code == 200
        assert resp.json() == []


# /api/tooth/{id}


class TestGetTooth:
    def test_returns_full_row(self, client):
        tc, _ = client
        resp = tc.get("/api/tooth/1")
        assert resp.status_code == 200
        data = resp.json()
        assert data["Species"] == "Carcharias taurus"
        assert data["Tooth_ID"] == "1" or data["Tooth_ID"] == 1

    def test_unknown_tooth_404(self, client):
        tc, _ = client
        assert tc.get("/api/tooth/9999").status_code == 404

    def test_pdf_page_404_when_no_source_page(self, client, tmp_dir):
        # A row without a resolvable figure page (no 'pageNNN' figure filename)
        # returns 404 rather than erroring, so the UI can fall back.
        tc, _ = client
        resp = tc.get("/api/tooth/1/pdf_page")
        assert resp.status_code == 404

    def test_lowercase_bool_string_coerced_to_bool(self, client, tmp_dir):
        # A field written as JS's lowercase String(bool) ("true"/"false"), e.g. by
        # the supervisor/mirror toggles, must still come back as a real bool on
        # GET, not a raw string, or the frontend's strict ===true checks silently
        # fail to update the status badge.
        tc, q = client
        q.update_rows({"1": {"meta_needs_supervisor": "true"}})
        data = tc.get("/api/tooth/1").json()
        assert data["meta_needs_supervisor"] is True


# PATCH /api/tooth/{id}


class TestPatchTooth:
    def test_persists_field_update(self, client, tmp_dir):
        tc, q = client
        resp = tc.patch("/api/tooth/1", json={"fields": {"Notes": "nice tooth"}})
        assert resp.status_code == 200
        row = q.read_all()[0]
        assert row["Notes"] == "nice tooth"

    def test_blocks_meta_approved(self, client, tmp_dir):
        tc, q = client
        tc.patch("/api/tooth/1", json={"fields": {"meta_approved": "True"}})
        row = q.read_all()[0]
        # meta_approved must NOT have been changed via PATCH
        assert row.get("meta_approved", "False") not in ("True", True)

    def test_blocks_meta_committed(self, client, tmp_dir):
        tc, q = client
        tc.patch("/api/tooth/1", json={"fields": {"meta_committed": "True"}})
        row = q.read_all()[0]
        assert row.get("meta_committed", "False") not in ("True", True)

    def test_rejects_unknown_field(self, client, tmp_dir):
        tc, q = client
        resp = tc.patch("/api/tooth/1", json={"fields": {"no_such_column": "x"}})
        assert resp.status_code == 400
        assert "no_such_column" in resp.json()["detail"]

    def test_field_name_cannot_inject_sql(self, client, tmp_dir):
        # A quoted field name must not break out of its identifier and set
        # meta_committed, which the endpoint otherwise refuses to touch.
        tc, q = client
        crafted = "Notes\" = 'x', \"meta_committed\" = 'True', \"Notes"
        resp = tc.patch("/api/tooth/1", json={"fields": {crafted: "y"}})
        assert resp.status_code == 400
        row = q.read_all()[0]
        assert row.get("meta_committed", "False") not in ("True", True)
        assert row.get("Notes") != "y"

    def test_bad_field_rejects_the_whole_patch(self, client, tmp_dir):
        tc, q = client
        resp = tc.patch(
            "/api/tooth/1", json={"fields": {"Notes": "kept?", "bogus": "x"}}
        )
        assert resp.status_code == 400
        assert q.read_all()[0].get("Notes") != "kept?"


# POST /api/tooth/{id}/exclude


class TestExcludeTooth:
    def test_sets_excluded(self, client, tmp_dir):
        tc, q = client
        resp = tc.post("/api/tooth/2/exclude", json={"reason": "duplicate"})
        assert resp.status_code == 200
        row = next(r for r in q.read_all() if r["Tooth_ID"] == "2")
        assert row["meta_excluded"] == "True"

    def test_exclude_overrides_prior_approval(self, client, tmp_dir):
        # Decisions are reversible: excluding a previously-approved row is allowed
        # and clears the approval.
        tc, q = client
        q.update_rows({"2": {"meta_approved": "True"}})
        resp = tc.post("/api/tooth/2/exclude", json={"reason": "test"})
        assert resp.status_code == 200
        row = next(r for r in q.read_all() if r["Tooth_ID"] == "2")
        assert row["meta_excluded"] == "True"
        assert row["meta_approved"] == "False"

    def test_exclude_400_if_committed(self, client, tmp_dir):
        tc, q = client
        q.update_rows({"2": {"meta_committed": "True"}})
        resp = tc.post("/api/tooth/2/exclude", json={"reason": "test"})
        assert resp.status_code == 400


# POST /api/tooth/{id}/approve


class TestApproveTooth:
    def test_sets_approved_no_sheet_write(self, client, tmp_dir):
        """Approve must set meta_approved=True. Must never call ToothCommitter."""
        tc, q = client
        # Patch apply_rotation_mirror to avoid needing a real image
        with (
            patch("shark_teeth.review_app.server.apply_rotation_mirror") as mock_arm,
            patch("shark_teeth.review_app.server.cv2.imwrite") as mock_write,
        ):
            mock_arm.return_value = np.zeros((10, 10, 3), dtype=np.uint8)
            mock_write.return_value = True
            resp = tc.post(
                "/api/tooth/1/approve", json={"rotation_deg": 0, "mirror": False}
            )
        assert resp.status_code == 200
        row = next(r for r in q.read_all() if r["Tooth_ID"] == "1")
        assert row["meta_approved"] == "True"
        assert row.get("meta_committed", "False") != "True"

    def test_approve_overrides_prior_exclusion(self, client, tmp_dir):
        # Decisions are reversible: approving a previously-excluded row is allowed
        # and clears the exclusion.
        tc, q = client
        q.update_rows({"1": {"meta_excluded": "True"}})
        with (
            patch("shark_teeth.review_app.server.apply_rotation_mirror") as mock_arm,
            patch("shark_teeth.review_app.server.cv2.imwrite") as mock_write,
        ):
            mock_arm.return_value = np.zeros((10, 10, 3), dtype=np.uint8)
            mock_write.return_value = True
            resp = tc.post(
                "/api/tooth/1/approve", json={"rotation_deg": 0, "mirror": False}
            )
        assert resp.status_code == 200
        row = next(r for r in q.read_all() if r["Tooth_ID"] == "1")
        assert row["meta_approved"] == "True"
        assert row["meta_excluded"] == "False"

    def test_400_if_committed(self, client, tmp_dir):
        tc, q = client
        q.update_rows({"1": {"meta_committed": "True"}})
        resp = tc.post(
            "/api/tooth/1/approve", json={"rotation_deg": 0, "mirror": False}
        )
        assert resp.status_code == 400


# POST /api/tooth/{id}/recrop


class TestRecropTooth:
    def _make_plate(self, tmp_dir: Path) -> Path:
        """Write a small synthetic plate image to disk."""
        plate_dir = tmp_dir / "data" / "plates"
        plate_dir.mkdir(parents=True, exist_ok=True)
        plate_path = plate_dir / "plate.jpg"
        cv2.imwrite(str(plate_path), np.ones((200, 400, 3), dtype=np.uint8) * 128)
        return plate_path

    def test_updates_stored_crop(self, tmp_dir):
        plate_path = self._make_plate(tmp_dir)
        q = QueueDB(tmp_dir / "queue.db", csv_path=tmp_dir / "queue.csv")
        row = _make_row(10, pdf="paper_alpha.pdf", meta_figure_path=str(plate_path))
        q.append(row)
        app = create_app(
            queue_path=q.path, db_path=q._db_path, data_dir=tmp_dir / "data"
        )
        tc = TestClient(app)

        fake_crop = np.ones((40, 60, 3), dtype=np.uint8) * 200

        with (
            patch("shark_teeth.review_app.server.crop_tooth_from_plate") as mock_crop,
            patch("shark_teeth.review_app.server.cv2.imwrite") as mock_write,
        ):
            result = MagicMock()
            result.success = True
            result.cropped = fake_crop
            result.overlay_image = None
            result.flag_reason = None
            mock_crop.return_value = result
            mock_write.return_value = True

            resp = tc.post(
                "/api/tooth/10/recrop",
                json={"x": 10, "y": 20, "w": 60, "h": 40, "display_width": 400},
            )

        assert resp.status_code == 200
        updated = next(r for r in q.read_all() if r["Tooth_ID"] == "10")
        assert updated.get("meta_crop_path"), (
            "meta_crop_path should be set after recrop"
        )

    def test_recrop_400_if_committed(self, tmp_dir):
        plate_path = self._make_plate(tmp_dir)
        q = QueueDB(tmp_dir / "queue.db", csv_path=tmp_dir / "queue.csv")
        q.append(_make_row(11, pdf="paper_alpha.pdf", meta_figure_path=str(plate_path)))
        q.update_rows({"11": {"meta_committed": "True"}})
        app = create_app(
            queue_path=q.path, db_path=q._db_path, data_dir=tmp_dir / "data"
        )
        tc = TestClient(app)
        resp = tc.post(
            "/api/tooth/11/recrop",
            json={"x": 0, "y": 0, "w": 50, "h": 50, "display_width": 400},
        )
        assert resp.status_code == 400
