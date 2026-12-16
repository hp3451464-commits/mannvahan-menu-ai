import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import menu_workflow as workflow


class FlaggedSubmissionTests(unittest.TestCase):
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

    def test_flag_is_visible_to_staff_and_manager_without_saving_image(self):
        flag_id = workflow.create_flagged_submission(
            self.staff_id,
            4,
            "abc123",
            "item = new text",
            "Potentially abusive or explicit wording was detected.",
        )

        manager_flags = workflow.get_flagged_submissions()
        staff_flags = workflow.get_user_flagged_submissions(self.staff_id)
        self.assertEqual(manager_flags[0]["id"], flag_id)
        self.assertEqual(staff_flags[0]["image_sha256"], "abc123")
        self.assertNotIn("image_path", staff_flags[0])

    def test_only_a_manager_can_close_a_flag(self):
        flag_id = workflow.create_flagged_submission(
            self.staff_id,
            None,
            "abc123",
            "commands",
            "Image screening flagged potentially explicit or sexual content.",
        )

        with self.assertRaises(PermissionError):
            workflow.close_flagged_submission(flag_id, self.staff_id)

        self.assertTrue(
            workflow.close_flagged_submission(flag_id, self.manager_id, "Reviewed")
        )
        self.assertEqual(workflow.get_flagged_submissions(), [])
        self.assertEqual(
            workflow.get_user_flagged_submissions(self.staff_id)[0]["manager_note"],
            "Reviewed",
        )


if __name__ == "__main__":
    unittest.main()
