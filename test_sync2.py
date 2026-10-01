import os
from datetime import datetime

OBSIDIAN_STUDENTS_DIR = "/Users/spc/Documents/OBSIDIAN/VAULT/STUDENTS"

def sync_transcript_to_obsidian(student, recorded, text):
    try:
        try:
            dt = datetime.strptime(recorded, "%Y-%m-%d %H:%M")
            date_str = dt.strftime("%d-%m-%Y %H-%M")
        except ValueError:
            date_str = recorded.replace(":", "-")
            
        student_dir = os.path.join(OBSIDIAN_STUDENTS_DIR, student)
        transcriptions_dir = os.path.join(student_dir, "transcriptions")
        os.makedirs(transcriptions_dir, exist_ok=True)
        
        filename = f"{date_str} {student}.md"
        filepath = os.path.join(transcriptions_dir, filename)
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Success! Wrote to {filepath}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    sync_transcript_to_obsidian("TOMASZ", "2026-09-26 17:01", "Hello test")
