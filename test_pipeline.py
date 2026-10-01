import os
import sys

# Ensure we can import app
sys.path.insert(0, "/Users/spc/PYTHON NOTEBOOKS/ESL app")
try:
    import app
    import lesson_library
    import json
    from unittest.mock import MagicMock

    # Mock st.session_state
    app.st = MagicMock()
    app.st.session_state = {
        "full_pipeline_future": None,
        "full_pipeline_error": "",
        "full_pipeline_note": "",
    }
    
    app.init_session_state()

    print("State before:", app.st.session_state)
    
    # Mock uploads
    class MockUpload:
        def __init__(self, name, content):
            self.name = name
            self.content = content
        def getbuffer(self):
            return self.content

    uploads = [MockUpload("test_student.m4a", b"dummy audio content")]
    new_dir = app.create_lesson_from_uploads(uploads, "test_lesson")
    
    print("Created dir:", new_dir)
    
    tracks = lesson_library.lesson_tracks(new_dir)
    print("Tracks:", tracks)
    
    if tracks:
        future = app.BACKGROUND_EXECUTOR.submit(app.run_full_pipeline_job, new_dir, dict(tracks))
        print("Submitted future:", future)
        result = future.result()
        print("Job result:", result)
    else:
        print("No tracks found.")
        
except Exception as e:
    import traceback
    traceback.print_exc()
