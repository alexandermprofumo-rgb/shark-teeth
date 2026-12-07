"""Runs the test session from a temporary directory so the review app's files stay out
of the working tree.

Importing shark_teeth.review_app.server builds the module-level `app`, which
creates review_data/ and queue.db in the current directory. Changing directory
at session start, after pytest has resolved its test paths but before any test
module is imported, avoids that.

Importing shark_teeth.review_app.server builds the module-level `app`, which
creates review_data/ and queue.db in the current directory. Changing directory
at session start, after pytest has resolved its test paths but before any test
module is imported, keeps those out of the working tree.
"""

import os
import tempfile


def pytest_sessionstart(session):
    os.chdir(tempfile.mkdtemp(prefix="shark-teeth-tests-"))
