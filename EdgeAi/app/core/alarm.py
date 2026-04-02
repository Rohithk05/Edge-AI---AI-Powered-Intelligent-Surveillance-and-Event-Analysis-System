import threading
import time
import platform
import logging

logger = logging.getLogger(__name__)

# Cross-platform sound configuration
try:
    if platform.system() == "Windows":
        import winsound
        def beep(freq=1000, dur=500):
            winsound.Beep(freq, dur)
    else:
        # Fallback or simpleaudio for Linux/Mac
        # Requires: pip install simpleaudio
        import simpleaudio as sa
        
        # Expect an alert.wav file in the root or accessible path
        def beep(freq=1000, dur=500):
            try:
                wave_obj = sa.WaveObject.from_wave_file("alert.wav")
                play_obj = wave_obj.play()
                play_obj.wait_done()
            except Exception as e:
                # Fallback to terminal bell if no audio device or file
                print("\a") 
except ImportError:
    # Fallback if libraries are missing
    def beep(freq=1000, dur=500):
        print("\a") # Terminal bell

def trigger_alarm(count, threshold):
    """
    Triggers alarm in a separate thread to avoid blocking main loop.
    """
    def _run():
        logger.warning(f"Occupancy Alarm! Count: {count} > {threshold}")
        # Beep 3 times to alert operator
        for _ in range(3):
            try:
                beep(1000, 400)
            except Exception:
                pass
            time.sleep(0.1)

    threading.Thread(target=_run, daemon=True).start()
