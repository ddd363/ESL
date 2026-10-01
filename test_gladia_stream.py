import sys
import os
import time

sys.path.insert(0, "/Users/spc/PYTHON NOTEBOOKS/ESL app")
import gladia_stream

def test_gladia_file(audio_path):
    print("Testing Gladia streaming on file:", audio_path)
    client = gladia_stream.GladiaStreamingClient(api_key=os.environ.get("GLADIA_API_KEY"), sample_rate=16000)
    client.start()
    
    with open(audio_path, "rb") as f:
        # read chunks of 4096 bytes and send
        while True:
            chunk = f.read(4096)
            if not chunk:
                break
            client.send_chunk(chunk)
            time.sleep(0.01) # rate limit a bit to avoid overwhelming socket
            
    client.stop()
    print("Words received:", len(client.words))
    for w in client.words[:5]:
        print(w)

if __name__ == "__main__":
    if os.path.exists("test_student.wav"):
        test_gladia_file("test_student.wav")
    else:
        print("No test file found.")
