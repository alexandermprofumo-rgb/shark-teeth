"""Assigns sequential tooth IDs and names the .bmp files. Upload to Google Drive is
planned but not written.

Naming convention (to be confirmed):
  <Tooth_ID>_<Genus>_<species>_<Figure>.bmp
  e.g.  864_Protosqualus_glickmani_2A.bmp

Drive structure (folder IDs from .env):
  DRIVE_IMAGES_FOLDER_ID  — processed .bmp files
  DRIVE_NEF_FOLDER_ID     — SHAPE output .nef files

Nothing here needs scientific judgment, so it can run unattended once Drive API
credentials exist. Still to write are the OAuth2 setup (google-auth-oauthlib),
upload_bmp(), upload_nef() and list_remote_ids(), which avoids ID collisions.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


def bmp_filename(tooth_id: int, species: str, figure: str) -> str:
    """
    Return the canonical .bmp filename for a tooth.

    Example: bmp_filename(864, "Protosqualus glickmani", "2A")
             -> "864_Protosqualus_glickmani_2A.bmp"
    """
    safe_species = re.sub(r"[^\w]", "_", species.strip())
    safe_fig = re.sub(r"[^\w]", "_", figure.strip())
    return f"{tooth_id}_{safe_species}_{safe_fig}.bmp"


def upload_bmp(
    local_path: str | Path,
    tooth_id: int,
    drive_folder_id: str,
    drive_service: Any,
) -> str:
    """
    Upload a .bmp to Google Drive and return the file ID.

    Parameters
    ----------
    local_path:      Path to the local .bmp file.
    tooth_id:        Tooth_ID (used for logging).
    drive_folder_id: Target Drive folder ID.
    drive_service:   Authenticated Drive API service object.
    """
    raise NotImplementedError("file_handler Drive upload is not yet implemented")


def upload_nef(
    local_path: str | Path,
    tooth_id: int,
    drive_folder_id: str,
    drive_service: Any,
) -> str:
    """Upload a .nef file to Google Drive and return the file ID."""
    raise NotImplementedError("file_handler Drive upload is not yet implemented")
