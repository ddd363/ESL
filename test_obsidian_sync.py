import sys
import os

sys.path.insert(0, "/Users/spc/PYTHON NOTEBOOKS/ESL app")
import app

def test_sync():
    lesson_dir = "/Users/spc/PYTHON NOTEBOOKS/ESL app/audio/tomasz_20260926_170152"
    text = "Test transcript"
    try:
        app.sync_transcript_to_obsidian(lesson_dir, text)
        print("Success")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_sync()
