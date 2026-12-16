import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import menu_workflow as workflow


class StaffQuotaTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parent
        )
        self.original_paths = (
            workflow.DATA_DIR,
            workflow.DATABASE_PATH,
            workflow.IMAGES_DIR,
        )
        root = Path(self.temp_dir.name)
        workflow.DATA_DIR = root / "data"
        workflow.DATABASE_PATH = workflow.DATA_DIR / "workflow.sqlite3"
        workflow.IMAGES_DIR = workflow.DATA_DIR / "images"
        workflow.init_db()
        with closing(workflow._connect()) as connection:
            connection.executemany(
                """
                INSERT INTO users(
                    username, password_salt, password_hash,
                    password_iterations, role, created_at
                )
                VALUES (?, 'salt', 'hash', 1, ?, '2026-01-01')
                """,
                [("staff-test", "staff"), ("manager-test", "manager")],
            )
            connection.commit()
        self.staff_id = 1
        self.manager_id = 2

    def tearDown(self):
        (
            workflow.DATA_DIR,
            workflow.DATABASE_PATH,
            workflow.IMAGES_DIR,
        ) = self.original_paths
        self.temp_dir.cleanup()

    def _save_three_private_edits(self):
        for index in range(3):
            workflow.save_staff_edit(
                self.staff_id,
                None,
                f"private image {index}".encode("ascii"),
                f"edit {index}",
            )

    def test_only_three_private_saves_are_allowed_and_menu_stays_unchanged(self):
        self._save_three_private_edits()
        status = workflow.get_staff_edit_status(self.staff_id)

        self.assertEqual(status["free_saves_used"], 3)
        self.assertEqual(status["free_saves_remaining"], 0)
        self.assertIsNone(status["pending_request_id"])
        self.assertIsNone(workflow.get_current_menu())
        self.assertEqual(len(workflow.get_user_staff_edits(self.staff_id)), 3)
        with self.assertRaises(ValueError):
            workflow.save_staff_edit(self.staff_id, None, b"fourth", "edit 4")

    def test_fourth_request_is_approved_then_quota_resets(self):
        self._save_three_private_edits()
        request_id = workflow.create_request(
            self.staff_id,
            None,
            b"source",
            b"proposed menu",
            "fourth edit",
            "old = new",
            quota_request=True,
        )
        status = workflow.get_staff_edit_status(self.staff_id)
        self.assertEqual(status["pending_request_id"], request_id)
        with self.assertRaises(ValueError):
            workflow.create_request(
                self.staff_id,
                None,
                b"source",
                b"another menu",
                "another edit",
                "old = new",
                quota_request=True,
            )

        self.assertEqual(
            workflow.review_request(request_id, self.manager_id, "approve"),
            "approved",
        )
        status = workflow.get_staff_edit_status(self.staff_id)
        self.assertEqual(status["free_saves_used"], 0)
        self.assertEqual(status["free_saves_remaining"], 3)
        self.assertIsNone(status["pending_request_id"])
        self.assertIsNotNone(workflow.get_current_menu())

    def test_rejected_request_does_not_reset_quota(self):
        self._save_three_private_edits()
        request_id = workflow.create_request(
            self.staff_id,
            None,
            b"source",
            b"proposed menu",
            "fourth edit",
            "old = new",
            quota_request=True,
        )

        self.assertEqual(
            workflow.review_request(request_id, self.manager_id, "reject"),
            "rejected",
        )
        status = workflow.get_staff_edit_status(self.staff_id)
        self.assertEqual(status["free_saves_used"], 3)
        self.assertEqual(status["free_saves_remaining"], 0)
        self.assertIsNone(status["pending_request_id"])

    def test_local_mode_manager_approval_preserves_remaining_private_saves(self):
        workflow.save_staff_edit(self.staff_id, None, b"private", "first edit")
        request_id = workflow.create_request(
            self.staff_id,
            None,
            b"source",
            b"proposed menu",
            "local-only edit",
            "old = new",
        )
        status = workflow.get_staff_edit_status(self.staff_id)
        self.assertEqual(status["pending_request_id"], request_id)
        with self.assertRaises(ValueError):
            workflow.save_staff_edit(self.staff_id, None, b"extra", "another edit")

        self.assertEqual(
            workflow.review_request(request_id, self.manager_id, "approve"),
            "approved",
        )
        status = workflow.get_staff_edit_status(self.staff_id)
        self.assertEqual(status["free_saves_used"], 1)
        self.assertEqual(status["free_saves_remaining"], 2)

    def test_init_db_adds_quota_column_to_existing_requests_table(self):
        with closing(workflow._connect()) as connection:
            connection.execute("DROP TABLE requests")
            connection.execute(
                """
                CREATE TABLE requests (
                    id INTEGER PRIMARY KEY,
                    requester_id INTEGER NOT NULL REFERENCES users(id),
                    base_version_id INTEGER REFERENCES menu_versions(id),
                    old_image_path TEXT,
                    new_image_path TEXT NOT NULL,
                    commands TEXT NOT NULL,
                    interpreted_rules TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    reviewed_by INTEGER REFERENCES users(id),
                    reason TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.commit()

        workflow.init_db()
        with closing(workflow._connect()) as connection:
            columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(requests)")
            }
        self.assertIn("quota_request", columns)


if __name__ == "__main__":
    unittest.main()
