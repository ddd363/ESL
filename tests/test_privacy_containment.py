import os
import subprocess
import unittest


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestPrivacyContainment(unittest.TestCase):
    def _git(self, *args):
        return subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_no_generated_lesson_files_tracked_under_audio(self):
        proc = self._git("ls-files", "audio/")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        tracked = [line for line in proc.stdout.splitlines() if line.strip()]
        self.assertEqual(tracked, [], f"Generated lesson files still tracked: {tracked}")

    def test_generated_and_sensitive_paths_are_ignored(self):
        probe_paths = [
            "audio/synthetic_20261202_000000/lesson.json",
            "audio/synthetic_20261202_000000/session_manifest.json",
            "audio/synthetic_20261202_000000/transcript.txt",
            "audio/synthetic_20261202_000000/words.json",
            "audio/synthetic_20261202_000000/words_consensus.json",
            "audio/synthetic_20261202_000000/teaching_session.json",
            "audio/synthetic_20261202_000000/monitoring_records.json",
            "audio/synthetic_20261202_000000/live_monitor.json",
            "examples/live_monitor.json",
            "outputs/live_monitor_settings.json",
            "audio/synthetic_20261202_000000/student.ogg",
            "audio/events.log",
            "outputs/students.json",
            "outputs/live_feedback_prompt.txt",
            "outputs/student_custom_prompt.txt",
            "outputs/monitoring_report.json",
            "diagnostics/payload.json",
            ".env",
            ".env.local",
            ".env.project1.local",
        ]
        for path in probe_paths:
            proc = self._git("check-ignore", "-q", path)
            self.assertEqual(proc.returncode, 0, f"Path should be gitignored: {path}")

    def test_source_and_template_files_are_not_ignored(self):
        keep_paths = [
            "app.py",
            "live_runtime.py",
            "live_workspace.py",
            "outputs/openai_system_prompt.txt",
            "evaluation/annotations.template.csv",
            "tests/test_live_workspace_phase1.py",
        ]
        for path in keep_paths:
            proc = self._git("check-ignore", "-q", path)
            self.assertNotEqual(proc.returncode, 0, f"Tracked source/template unexpectedly ignored: {path}")


if __name__ == "__main__":
    unittest.main()
