"""Tests sheet_committer against an in-memory sheet client and a temporary CSV queue."""

from __future__ import annotations

from pathlib import Path


from shark_teeth.review_queue import ReviewQueue
from shark_teeth.schema import ReviewRow, TOOTH_ROW_COLUMNS
from shark_teeth.sheet_committer import (
    ToothCommitter,
    _validate_for_commit,
)


# Mock Sheets client


class MockSheetsClient:
    """In-memory implementation of the SheetsClient protocol."""

    def __init__(
        self,
        existing_rows: list[list] | None = None,
        header: list[str] | None = None,
    ) -> None:
        self.header: list[str] = header or list(TOOTH_ROW_COLUMNS)
        # Store as list[list]; _rows does NOT include the header
        self._rows: list[list] = list(existing_rows or [])
        self.appended: list[list] = []

    def get_all_values(self, spreadsheet_id: str, sheet_name: str) -> list[list]:
        return [self.header] + self._rows

    def append_rows(
        self,
        spreadsheet_id: str,
        sheet_name: str,
        rows: list[list],
    ) -> None:
        self.appended.extend(rows)
        self._rows.extend(rows)


def _seed_queue(tmp_path: Path, rows: list[dict]) -> ReviewQueue:
    """Write given dicts to a fresh ReviewQueue CSV and return the queue."""
    path = tmp_path / "review_queue.csv"
    queue = ReviewQueue(path)
    for r in rows:
        review_row = ReviewRow(**r)
        queue.append(review_row)
    return ReviewQueue(path)


def _base_row(**kwargs) -> dict:
    """Return a minimal valid approved+committed-eligible ReviewRow dict."""
    defaults = dict(
        Tooth_ID=100,
        Species="Protosqualus glickmani",
        Reference="Becker et al. 2004",
        Figure="4A",
        PBDB_occurrence=12345,
        meta_approved=True,
        meta_committed=False,
        meta_excluded=False,
        meta_is_modern=False,
    )
    defaults.update(kwargs)
    return defaults


def _make_committer(client: MockSheetsClient) -> ToothCommitter:
    return ToothCommitter("FAKE_ID", sheet_name="Tooth data", sheets_client=client)


# _validate_for_commit


class TestValidation:
    def test_valid_row_passes(self):
        row = {
            k: str(v) if not isinstance(v, str) else v for k, v in _base_row().items()
        }
        assert _validate_for_commit(row) is None

    def test_unapproved_rejected(self):
        row = {**_base_row(), "meta_approved": "False"}
        assert "not approved" in (_validate_for_commit(row) or "")

    def test_excluded_rejected(self):
        row = {**_base_row(), "meta_excluded": "True", "meta_exclusion_reason": "cf."}
        assert "excluded" in (_validate_for_commit(row) or "")

    def test_already_committed_rejected(self):
        row = {**_base_row(), "meta_committed": "True"}
        assert "already committed" in (_validate_for_commit(row) or "")

    def test_cf_species_rejected(self):
        row = {**_base_row(), "Species": "cf. Carcharodon carcharias"}
        assert "excluded" in (_validate_for_commit(row) or "")

    def test_missing_species_rejected(self):
        row = {**_base_row(), "Species": ""}
        assert "excluded" in (_validate_for_commit(row) or "") or "required" in (
            _validate_for_commit(row) or ""
        )

    def test_fossil_without_pbdb_rejected(self):
        row = {**_base_row(), "PBDB_occurrence": "", "meta_is_modern": "False"}
        assert "PBDB_occurrence" in (_validate_for_commit(row) or "")

    def test_modern_without_pbdb_passes(self):
        row = {**_base_row(), "PBDB_occurrence": "", "meta_is_modern": "True"}
        assert _validate_for_commit(row) is None

    def test_missing_required_field_rejected(self):
        row = {**_base_row(), "Figure": ""}
        assert "Figure" in (_validate_for_commit(row) or "")


# Dry run


class TestDryRun:
    def test_excluded_rows_not_committed(self, tmp_path):
        queue = _seed_queue(
            tmp_path,
            [
                _base_row(Tooth_ID=1, meta_excluded=True, meta_exclusion_reason="cf."),
                _base_row(Tooth_ID=2),  # approved, valid
            ],
        )
        client = MockSheetsClient()
        result = _make_committer(client).commit(queue, dry_run=True)
        assert result.dry_run is True
        assert len(result.committed) == 1
        assert result.committed[0].queue_tooth_id == "2"
        # Sheet must NOT have been touched
        assert client.appended == []

    def test_unapproved_rows_skipped(self, tmp_path):
        queue = _seed_queue(
            tmp_path,
            [
                _base_row(Tooth_ID=1, meta_approved=False),
                _base_row(Tooth_ID=2, meta_approved=True),
            ],
        )
        result = _make_committer(MockSheetsClient()).commit(queue, dry_run=True)
        assert len(result.committed) == 1
        skipped_reasons = [s.reason for s in result.skipped]
        assert any("not approved" in r for r in skipped_reasons)

    def test_dry_run_does_not_touch_sheet(self, tmp_path):
        queue = _seed_queue(tmp_path, [_base_row(Tooth_ID=1)])
        client = MockSheetsClient()
        _make_committer(client).commit(queue, dry_run=True)
        assert client.appended == []

    def test_dry_run_does_not_update_queue(self, tmp_path):
        queue = _seed_queue(tmp_path, [_base_row(Tooth_ID=1)])
        _make_committer(MockSheetsClient()).commit(queue, dry_run=True)
        # Queue row must still be not-committed
        rows = queue.read_all()
        assert rows[0].get("meta_committed", "False") != "True"


# ID continuation


class TestIDContinuation:
    def _make_sheet_with_max(self, max_id: int) -> MockSheetsClient:
        """Seed a mock sheet so max Tooth_ID = max_id."""
        header = list(TOOTH_ROW_COLUMNS)
        row = [""] * len(header)
        row[header.index("Tooth_ID")] = str(max_id)
        return MockSheetsClient(existing_rows=[row])

    def test_id_continues_from_sheet_max(self, tmp_path):
        queue = _seed_queue(
            tmp_path,
            [
                _base_row(Tooth_ID=1),
                _base_row(Tooth_ID=2),
            ],
        )
        client = self._make_sheet_with_max(100)
        result = _make_committer(client).commit(queue)
        ids = [r.assigned_tooth_id for r in result.committed]
        assert ids == [101, 102]

    def test_excluded_teeth_dont_burn_ids(self, tmp_path):
        """Excluded tooth has a queue Tooth_ID but must NOT consume a real ID slot."""
        queue = _seed_queue(
            tmp_path,
            [
                _base_row(Tooth_ID=1),
                _base_row(Tooth_ID=2, meta_excluded=True, meta_exclusion_reason="sp."),
                _base_row(Tooth_ID=3),
            ],
        )
        client = self._make_sheet_with_max(200)
        result = _make_committer(client).commit(queue)
        ids = [r.assigned_tooth_id for r in result.committed]
        # Only 2 rows committed; IDs 201 and 202 (no gap for the excluded row)
        assert ids == [201, 202]
        assert 203 not in ids

    def test_empty_sheet_starts_at_one(self, tmp_path):
        queue = _seed_queue(tmp_path, [_base_row(Tooth_ID=1)])
        result = _make_committer(MockSheetsClient()).commit(queue)
        assert result.committed[0].assigned_tooth_id == 1


# Individual_ID (shared jaw grouping)


class TestSharedIndividualID:
    def test_same_individual_id_for_grouped_rows(self, tmp_path):
        """Two rows sharing meta_individual_key get the same assigned Individual_ID."""
        queue = _seed_queue(
            tmp_path,
            [
                _base_row(Tooth_ID=1, meta_individual_key="shark_A", Figure="3A"),
                _base_row(Tooth_ID=2, meta_individual_key="shark_A", Figure="3B"),
                _base_row(Tooth_ID=3, meta_individual_key="shark_B", Figure="4A"),
            ],
        )
        result = _make_committer(MockSheetsClient()).commit(queue)
        ind_ids = {r.queue_tooth_id: r.assigned_individual_id for r in result.committed}
        # shark_A teeth share one Individual_ID
        assert ind_ids["1"] == ind_ids["2"]
        # shark_B gets a different Individual_ID
        assert ind_ids["3"] != ind_ids["1"]

    def test_blank_individual_key_gets_none(self, tmp_path):
        queue = _seed_queue(tmp_path, [_base_row(Tooth_ID=1, meta_individual_key=None)])
        result = _make_committer(MockSheetsClient()).commit(queue)
        assert result.committed[0].assigned_individual_id is None

    def test_individual_id_continues_from_sheet_max(self, tmp_path):
        header = list(TOOTH_ROW_COLUMNS)
        row = [""] * len(header)
        row[header.index("Tooth_ID")] = "50"
        row[header.index("Individual_ID")] = "7"
        client = MockSheetsClient(existing_rows=[row])
        queue = _seed_queue(
            tmp_path,
            [
                _base_row(Tooth_ID=1, meta_individual_key="new_group"),
            ],
        )
        result = _make_committer(client).commit(queue)
        # max Individual_ID in sheet = 7 -> next = 8
        assert result.committed[0].assigned_individual_id == 8


# Idempotency


class TestIdempotency:
    def test_rerun_writes_nothing_new(self, tmp_path):
        queue = _seed_queue(tmp_path, [_base_row(Tooth_ID=1)])
        client = MockSheetsClient()
        # First commit
        _make_committer(client).commit(queue)
        first_append_count = len(client.appended)
        assert first_append_count == 1
        # Second commit on same queue (rows now marked committed)
        _make_committer(client).commit(queue)
        assert len(client.appended) == first_append_count  # nothing new

    def test_partial_crash_recovery(self, tmp_path):
        """
        Simulate crash between Phase 1 (pending ID written to queue) and Phase 2b
        (sheet write).  The queue row has meta_pending_tooth_id=1 set, and the
        sheet also has tooth_id=1 from the crashed write.  Re-running must NOT
        append a duplicate.
        """
        # Queue row has pending ID set (Phase 1 completed before crash)
        queue = _seed_queue(tmp_path, [_base_row(Tooth_ID=1, meta_pending_tooth_id=1)])
        client = MockSheetsClient()
        # Sheet already has tooth_id=1 from the crashed Phase 2b write
        header = list(TOOTH_ROW_COLUMNS)
        sheet_row = [""] * len(header)
        sheet_row[header.index("Tooth_ID")] = "1"
        client._rows = [sheet_row]
        # Re-run: should detect tooth_id=1 in both pending queue AND sheet -> skip
        _make_committer(client).commit(queue)
        assert len(client.appended) == 0  # no duplicate write

    def test_committed_rows_excluded_from_result(self, tmp_path):
        """Already-committed rows appear in skipped, not committed."""
        queue = _seed_queue(
            tmp_path,
            [
                _base_row(Tooth_ID=1, meta_committed=True),
                _base_row(Tooth_ID=2),
            ],
        )
        result = _make_committer(MockSheetsClient()).commit(queue)
        assert len(result.committed) == 1
        assert result.committed[0].queue_tooth_id == "2"
        skipped_reasons = [s.reason for s in result.skipped]
        assert any("already committed" in r for r in skipped_reasons)


# Column mapping


class TestColumnMapping:
    def test_row_written_in_header_order(self, tmp_path):
        """Cells in the sheet row are ordered to match the header."""
        client = MockSheetsClient()
        queue = _seed_queue(tmp_path, [_base_row(Tooth_ID=1, Species="Lamna nasus")])
        _make_committer(client).commit(queue)
        assert client.appended, "Expected at least one row appended"
        sheet_row = client.appended[0]
        header = client.header
        tooth_idx = header.index("Tooth_ID")
        species_idx = header.index("Species")
        assert int(sheet_row[tooth_idx]) == 1
        assert sheet_row[species_idx] == "Lamna nasus"

    def test_modern_shark_has_blank_pbdb(self, tmp_path):
        queue = _seed_queue(
            tmp_path, [_base_row(Tooth_ID=1, meta_is_modern=True, PBDB_occurrence=None)]
        )
        client = MockSheetsClient()
        _make_committer(client).commit(queue)
        sheet_row = client.appended[0]
        header = client.header
        pbdb_idx = header.index("PBDB_occurrence")
        assert sheet_row[pbdb_idx] == ""
