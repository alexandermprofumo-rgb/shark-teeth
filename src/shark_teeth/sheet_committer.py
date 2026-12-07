"""Writes approved review rows to the master Tooth data Google Sheet and assigns their
tooth IDs at commit time.

Design rules
------------
- NEVER commits un-approved rows.
- NEVER commits excluded rows (double-checked here even if meta_excluded=True).
- ID assignment happens here, not in the queue, so rejected/excluded teeth
  never burn IDs or leave gaps.
- Dry-run prints exactly what would be written; the sheet is not touched.
- Idempotent: rows already marked meta_committed=True are skipped.
  On a crash between the sheet write and the queue update, the next run
  detects IDs already present in the sheet and skips rather than duplicating.
- Individual_ID grouping: rows sharing the same non-blank Individual_ID value
  in the queue are assigned the SAME sequential Individual_ID at commit time.

Authentication
--------------
The Google Sheets API is not yet configured (no service-account JSON or OAuth
token).  Build a real service via ``build_sheets_service()`` once credentials
are in place.  For now, pass any object that implements the SheetsClient
protocol (see MockSheetsClient in tests for the expected interface).
"""

from __future__ import annotations

import datetime
import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

from shark_teeth.metadata_extractor import check_exclusion
from shark_teeth.review_queue import ReviewQueue
from shark_teeth.schema import TOOTH_ROW_COLUMNS

log = logging.getLogger(__name__)


def _truthy(val: Any) -> bool:
    """Accept Python bool True or string 'True'/'1'/'yes' as truthy."""
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("true", "1", "yes")


# Column header exactly as it appears in the live sheet.
# Confirmed at runtime, this constant is used only when the live header
# cannot be read (e.g. mock tests that skip the header fetch).
_DEFAULT_HEADER = TOOTH_ROW_COLUMNS

# Required fields that must be non-blank on every committed row.
_REQUIRED_FIELDS = ["Species", "Reference", "Figure"]


# SheetsClient protocol (duck-typed; real service + mock both satisfy it)


class SheetsClient(Protocol):
    """Minimal surface of the Google Sheets API used by ToothCommitter."""

    def get_all_values(self, spreadsheet_id: str, sheet_name: str) -> list[list]:
        """Return all rows including the header row."""
        ...

    def append_rows(
        self,
        spreadsheet_id: str,
        sheet_name: str,
        rows: list[list],
    ) -> None:
        """Append rows below the last row with data."""
        ...


# Result types


@dataclass
class SkippedRow:
    queue_tooth_id: str
    reason: str


@dataclass
class CommittedRow:
    queue_tooth_id: str
    assigned_tooth_id: int
    assigned_individual_id: int | None
    species: str | None
    figure: str | None


@dataclass
class CommitResult:
    committed: list[CommittedRow] = field(default_factory=list)
    skipped: list[SkippedRow] = field(default_factory=list)
    dry_run: bool = False
    max_tooth_id_before: int = 0
    max_tooth_id_after: int = 0

    def print_report(self) -> None:
        mode = "[DRY RUN] " if self.dry_run else ""
        print(f"\n{mode}Commit report")
        print(f"  Sheet max Tooth_ID before : {self.max_tooth_id_before}")
        print(f"  Rows to commit            : {len(self.committed)}")
        print(f"  Rows skipped              : {len(self.skipped)}")
        if self.committed:
            print("\n  Would write:" if self.dry_run else "\n  Written:")
            for r in self.committed:
                print(
                    f"    Tooth_ID={r.assigned_tooth_id}  Individual_ID={r.assigned_individual_id}"
                    f"  {r.species}  fig={r.figure}"
                )
        if self.skipped:
            print("\n  Skipped:")
            for s in self.skipped:
                print(f"    queue_id={s.queue_tooth_id}: {s.reason}")


# Validation


def _validate_for_commit(row: dict) -> str | None:
    """
    Return a human-readable skip reason, or None if the row is committable.

    Checks (in order):
      1. Already committed (idempotency guard)
      2. Not approved
      3. Explicitly excluded in queue
      4. Species fails exclusion rules (belt-and-suspenders)
      5. Required fields present
      6. Fossil rows must have PBDB_occurrence
    """
    if _truthy(row.get("meta_committed", False)):
        return "already committed"
    if not _truthy(row.get("meta_approved", False)):
        return "not approved"
    if _truthy(row.get("meta_excluded", False)):
        return f"excluded: {row.get('meta_exclusion_reason', '')}"
    species = row.get("Species") or ""
    excluded, reason = check_exclusion(species if species.strip() else None)
    if excluded:
        return f"species excluded: {reason}"
    for f_name in _REQUIRED_FIELDS:
        if not str(row.get(f_name) or "").strip():
            return f"required field missing: {f_name}"
    if not _truthy(row.get("meta_is_modern", False)):
        if not str(row.get("PBDB_occurrence") or "").strip():
            return "fossil row missing PBDB_occurrence (fill in or set meta_is_modern=True)"
    return None


# Committer


class ToothCommitter:
    """
    Reads approved rows from a ReviewQueue and writes them to Google Sheets.

    Parameters
    ----------
    spreadsheet_id : Google Sheets spreadsheet ID (from the sheet URL).
    sheet_name     : Tab name in the spreadsheet (default "Tooth data").
    sheets_client  : Object satisfying the SheetsClient protocol.
                     Pass a ``MockSheetsClient`` for tests / offline use.
    """

    def __init__(
        self,
        spreadsheet_id: str,
        sheet_name: str = "Tooth data",
        sheets_client: Any = None,
    ) -> None:
        self.spreadsheet_id = spreadsheet_id
        self.sheet_name = sheet_name
        self._client = sheets_client
        self._header_cache: list[str] | None = None

    # Sheet introspection

    def get_header(self) -> list[str]:
        """Return the live header row, fetched once and cached."""
        if self._header_cache is None:
            all_vals = self._client.get_all_values(self.spreadsheet_id, self.sheet_name)
            self._header_cache = all_vals[0] if all_vals else list(_DEFAULT_HEADER)
        return self._header_cache

    def get_max_ids(self) -> tuple[int, int]:
        """
        Return (max_tooth_id, max_individual_id) from the live sheet.

        Returns (0, 0) when the sheet has no data rows yet.
        """
        all_vals = self._client.get_all_values(self.spreadsheet_id, self.sheet_name)
        if len(all_vals) < 2:
            return 0, 0
        header = all_vals[0]
        try:
            tooth_col = header.index("Tooth_ID")
        except ValueError:
            tooth_col = 0
        try:
            ind_col = header.index("Individual_ID")
        except ValueError:
            ind_col = 1

        max_tooth = 0
        max_ind = 0
        for row in all_vals[1:]:

            def _safe_int(lst, idx):
                try:
                    return int(lst[idx]) if idx < len(lst) and lst[idx] else 0
                except (ValueError, TypeError):
                    return 0

            max_tooth = max(max_tooth, _safe_int(row, tooth_col))
            max_ind = max(max_ind, _safe_int(row, ind_col))
        return max_tooth, max_ind

    def get_existing_tooth_ids(self) -> set[int]:
        """Return the set of Tooth_IDs already present in the sheet."""
        all_vals = self._client.get_all_values(self.spreadsheet_id, self.sheet_name)
        if len(all_vals) < 2:
            return set()
        header = all_vals[0]
        try:
            tooth_col = header.index("Tooth_ID")
        except ValueError:
            tooth_col = 0
        ids: set[int] = set()
        for row in all_vals[1:]:
            try:
                if tooth_col < len(row) and row[tooth_col]:
                    ids.add(int(row[tooth_col]))
            except (ValueError, TypeError):
                pass
        return ids

    # Row mapping

    def _to_sheet_row(
        self,
        queue_row: dict,
        tooth_id: int,
        individual_id: int | None,
        header: list[str],
    ) -> list:
        """Map a queue row dict to an ordered list of sheet cell values."""
        # Start with spreadsheet columns only (no meta_* fields)
        data: dict[str, Any] = {}
        for col in TOOTH_ROW_COLUMNS:
            data[col] = queue_row.get(col, "") or ""

        data["Tooth_ID"] = tooth_id
        data["Individual_ID"] = individual_id if individual_id is not None else ""
        # Boolean Mirrored -> "yes"/"no" lower-case if needed
        mirrored = (data.get("Mirrored") or "").strip().lower()
        if mirrored in ("yes", "true", "1"):
            data["Mirrored"] = "yes"
        elif mirrored in ("no", "false", "0"):
            data["Mirrored"] = "no"
        # Modern sharks: blank PBDB_occurrence
        if queue_row.get("meta_is_modern", "False") == "True":
            data["PBDB_occurrence"] = ""

        return [data.get(col, "") for col in header]

    # Main commit

    def commit(
        self,
        queue: ReviewQueue,
        dry_run: bool = False,
    ) -> CommitResult:
        """
        Commit all approved, non-excluded, non-committed rows to the sheet.

        Two-phase write for crash safety:
          Phase 1, assign IDs and persist them as meta_pending_tooth_id in queue.
          Phase 2, write to sheet, then mark meta_committed=True and clear pending.

        On resume after a crash between phases:
          - Rows with meta_pending_tooth_id AND that ID already in the sheet
            -> mark committed without re-writing.
          - Rows with meta_pending_tooth_id NOT yet in the sheet
            -> reuse the same pending ID and retry the write.
        """
        result = CommitResult(dry_run=dry_run)

        all_rows = queue.read_all()
        try:
            all_rows.sort(key=lambda r: int(r.get("Tooth_ID") or 0))
        except (ValueError, TypeError):
            pass  # a non-numeric Tooth_ID leaves the queue order as stored

        # 1. Validate
        committable: list[dict] = []
        for row in all_rows:
            skip_reason = _validate_for_commit(row)
            if skip_reason:
                result.skipped.append(
                    SkippedRow(
                        queue_tooth_id=row.get("Tooth_ID", "?"), reason=skip_reason
                    )
                )
                log.debug("Skipping queue_id=%s: %s", row.get("Tooth_ID"), skip_reason)
            else:
                committable.append(row)

        if not committable:
            log.info("Nothing to commit (%d rows skipped)", len(result.skipped))
            return result

        # 2. Assign Tooth_IDs
        # Rows that already have a pending ID (from a prior crashed run) reuse it.
        max_tooth_id, max_ind_id = self.get_max_ids()
        result.max_tooth_id_before = max_tooth_id

        # Find the highest pending ID so new IDs don't collide with in-flight ones.
        max_pending = max(
            (int(r.get("meta_pending_tooth_id") or 0) for r in committable),
            default=0,
        )
        next_tooth_id = max(max_tooth_id, max_pending) + 1

        # 3. Assign Individual_IDs
        ind_key_to_id: dict[str, int] = {}
        next_ind_id = max_ind_id + 1
        for row in committable:
            key = (row.get("meta_individual_key") or "").strip()
            if key and key not in ind_key_to_id:
                ind_key_to_id[key] = next_ind_id
                next_ind_id += 1

        header = self.get_header()
        plan: list[tuple[dict, int, int | None]] = []
        new_counter = 0
        for row in committable:
            pending_str = row.get("meta_pending_tooth_id", "")
            if pending_str:
                try:
                    tooth_id = int(pending_str)
                except (ValueError, TypeError):
                    tooth_id = next_tooth_id + new_counter
                    new_counter += 1
            else:
                tooth_id = next_tooth_id + new_counter
                new_counter += 1
            key = (row.get("meta_individual_key") or "").strip()
            ind_id = ind_key_to_id.get(key) if key else None
            plan.append((row, tooth_id, ind_id))
            result.committed.append(
                CommittedRow(
                    queue_tooth_id=row.get("Tooth_ID", "?"),
                    assigned_tooth_id=tooth_id,
                    assigned_individual_id=ind_id,
                    species=row.get("Species"),
                    figure=row.get("Figure"),
                )
            )
        result.max_tooth_id_after = max((t for _, t, _ in plan), default=max_tooth_id)

        if dry_run:
            log.info("[dry-run] Would commit %d rows", len(plan))
            return result

        # Phase 1: persist pending IDs to queue
        pending_updates: dict[str, dict] = {
            row.get("Tooth_ID", "?"): {"meta_pending_tooth_id": str(tooth_id)}
            for row, tooth_id, _ in plan
        }
        queue.update_rows(pending_updates)

        # Phase 2a: crash-recovery check
        existing_ids = self.get_existing_tooth_ids()
        sheet_rows: list[list] = []
        already_in_sheet: list[tuple[dict, int, int | None]] = []
        truly_new: list[tuple[dict, int, int | None]] = []
        for row, tooth_id, ind_id in plan:
            if tooth_id in existing_ids:
                log.warning(
                    "Tooth_ID %d already in sheet (previous partial commit?); "
                    "marking committed in queue without re-writing",
                    tooth_id,
                )
                already_in_sheet.append((row, tooth_id, ind_id))
            else:
                truly_new.append((row, tooth_id, ind_id))
                sheet_rows.append(self._to_sheet_row(row, tooth_id, ind_id, header))

        # Phase 2b: append
        if sheet_rows:
            self._client.append_rows(self.spreadsheet_id, self.sheet_name, sheet_rows)
            log.info("Appended %d row(s) to '%s'", len(sheet_rows), self.sheet_name)

        # Phase 2c: mark committed in queue (clears pending)
        now = datetime.datetime.now(datetime.UTC).isoformat()
        committed_updates: dict[str, dict] = {}
        for row, tooth_id, _ind in truly_new + already_in_sheet:
            committed_updates[row["Tooth_ID"]] = {
                "meta_committed": "True",
                "meta_committed_at": now,
                "meta_pending_tooth_id": "",
                "Tooth_ID": str(tooth_id),
            }
        if committed_updates:
            queue.update_rows(committed_updates)
            log.info("Marked %d queue row(s) as committed", len(committed_updates))

        return result


# Real Sheets service


def build_sheets_service() -> Any:
    """
    Build an authenticated Google Sheets API service object.

    Reads credentials from the environment.  Currently raises NotImplementedError
    because OAuth / service-account setup is not yet complete.

    TODO: implement one of:
      a) Service account: set GOOGLE_APPLICATION_CREDENTIALS in .env
      b) OAuth desktop flow: run `gcloud auth application-default login`
         and use google.auth.default()
    """
    raise NotImplementedError(
        "Google Sheets credentials are not yet configured.  "
        "See build_sheets_service() docstring for setup options."
    )


class RealSheetsClient:
    """
    Thin wrapper around the google-api-python-client Sheets service.

    Usage::

        service = build_sheets_service()
        client = RealSheetsClient(service)
        committer = ToothCommitter(SPREADSHEET_ID, sheets_client=client)
    """

    def __init__(self, service: Any) -> None:
        self._svc = service

    def get_all_values(self, spreadsheet_id: str, sheet_name: str) -> list[list]:
        resp = (
            self._svc.spreadsheets()
            .values()
            .get(spreadsheetId=spreadsheet_id, range=sheet_name)
            .execute()
        )
        return resp.get("values", [])

    def append_rows(
        self,
        spreadsheet_id: str,
        sheet_name: str,
        rows: list[list],
    ) -> None:
        body = {"values": rows}
        (
            self._svc.spreadsheets()
            .values()
            .append(
                spreadsheetId=spreadsheet_id,
                range=sheet_name,
                valueInputOption="RAW",
                insertDataOption="INSERT_ROWS",
                body=body,
            )
            .execute()
        )
