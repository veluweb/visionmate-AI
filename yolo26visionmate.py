import cv2
import time
import asyncio
import pygame
import edge_tts
import tempfile
import os
import threading
import queue
import tkinter as tk
import webbrowser

from tkinter import ttk, messagebox, simpledialog
from PIL import Image, ImageTk
from ultralytics import YOLO


# =====================================================
#                 VISIONMATE AI 7.0
# =====================================================

APP_NAME = "VISIONMATE AI 7.0"
MODEL_NAME = "yolo26s.pt"

CONFIDENCE = 0.35
IMAGE_SIZE = 640

STABLE_FRAMES = 5
LOST_TIMEOUT = 2.0
POSITION_STABLE_TIME = 0.8
POSITION_COOLDOWN = 5.0
ANNOUNCEMENT_GAP = 1.8

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

VOICES = {
    "ENGLISH": "en-US-AriaNeural",
    "TAMIL": "ta-IN-PallaviNeural"
}

TAMIL_NAMES = {
    "person": "ஒரு நபர்",
    "bicycle": "ஒரு மிதிவண்டி",
    "car": "ஒரு கார்",
    "motorcycle": "ஒரு மோட்டார் சைக்கிள்",
    "airplane": "ஒரு விமானம்",
    "bus": "ஒரு பேருந்து",
    "train": "ஒரு ரயில்",
    "truck": "ஒரு லாரி",
    "boat": "ஒரு படகு",
    "traffic light": "ஒரு போக்குவரத்து விளக்கு",
    "fire hydrant": "ஒரு தீயணைப்பு குழாய்",
    "stop sign": "ஒரு நிறுத்தக் குறி",
    "bench": "ஒரு இருக்கை",
    "bird": "ஒரு பறவை",
    "cat": "ஒரு பூனை",
    "dog": "ஒரு நாய்",
    "horse": "ஒரு குதிரை",
    "sheep": "ஒரு செம்மறி ஆடு",
    "cow": "ஒரு மாடு",
    "elephant": "ஒரு யானை",
    "bear": "ஒரு கரடி",
    "zebra": "ஒரு வரிக்குதிரை",
    "giraffe": "ஒரு ஒட்டகச்சிவிங்கி",
    "backpack": "ஒரு பை",
    "umbrella": "ஒரு குடை",
    "handbag": "ஒரு கைப்பை",
    "tie": "ஒரு டை",
    "suitcase": "ஒரு பெட்டி",
    "bottle": "ஒரு பாட்டில்",
    "wine glass": "ஒரு கண்ணாடிக் கோப்பை",
    "cup": "ஒரு கோப்பை",
    "fork": "ஒரு முள் கரண்டி",
    "knife": "ஒரு கத்தி",
    "spoon": "ஒரு கரண்டி",
    "bowl": "ஒரு கிண்ணம்",
    "banana": "ஒரு வாழைப்பழம்",
    "apple": "ஒரு ஆப்பிள்",
    "sandwich": "ஒரு சாண்ட்விச்",
    "orange": "ஒரு ஆரஞ்சு பழம்",
    "broccoli": "ப்ரோக்கோலி",
    "carrot": "ஒரு கேரட்",
    "hot dog": "ஒரு ஹாட் டாக்",
    "pizza": "ஒரு பீட்சா",
    "donut": "ஒரு டோனட்",
    "cake": "ஒரு கேக்",
    "chair": "ஒரு நாற்காலி",
    "couch": "ஒரு சோபா",
    "potted plant": "ஒரு செடித் தொட்டி",
    "bed": "ஒரு படுக்கை",
    "dining table": "ஒரு சாப்பாட்டு மேசை",
    "toilet": "ஒரு கழிப்பறை",
    "tv": "ஒரு தொலைக்காட்சி",
    "laptop": "ஒரு மடிக்கணினி",
    "mouse": "ஒரு கணினி சுட்டி",
    "remote": "ஒரு ரிமோட்",
    "keyboard": "ஒரு விசைப்பலகை",
    "cell phone": "ஒரு கைபேசி",
    "microwave": "ஒரு மைக்ரோவேவ்",
    "oven": "ஒரு அடுப்பு",
    "toaster": "ஒரு டோஸ்டர்",
    "sink": "ஒரு தொட்டி",
    "refrigerator": "ஒரு குளிர்சாதனப் பெட்டி",
    "book": "ஒரு புத்தகம்",
    "clock": "ஒரு கடிகாரம்",
    "vase": "ஒரு பூச்சாடி",
    "scissors": "ஒரு கத்தரிக்கோல்",
    "teddy bear": "ஒரு பொம்மைக் கரடி",
    "hair drier": "ஒரு முடி உலர்த்தி",
    "toothbrush": "ஒரு பல் துலக்கி"
}

VEHICLES = {
    "car", "motorcycle", "bicycle",
    "bus", "truck", "train",
    "airplane", "boat"
}

PRIORITY = {
    "car": 10,
    "motorcycle": 10,
    "bus": 10,
    "truck": 10,
    "train": 9,
    "bicycle": 8,
    "person": 7,
    "dog": 5,
    "cat": 4
}


# =====================================================
#                  SHARED VARIABLES
# =====================================================

stop_event = threading.Event()
pause_event = threading.Event()

frame_queue = queue.Queue(maxsize=1)
speech_queue = queue.Queue(maxsize=12)

state_lock = threading.Lock()

state = {
    "language": "ENGLISH",
    "status": "Starting...",
    "objects": 0,
    "tracks": 0,
    "fps": 0,
    "location": "Location not available",
    "latitude": None,
    "longitude": None
}

latest_photo = None


def update_state(**kwargs):
    with state_lock:
        state.update(kwargs)


def get_state():
    with state_lock:
        return dict(state)


def put_frame(item):
    try:
        frame_queue.put_nowait(item)
    except queue.Full:
        try:
            frame_queue.get_nowait()
        except queue.Empty:
            pass

        try:
            frame_queue.put_nowait(item)
        except queue.Full:
            pass


# =====================================================
#                    SPEECH SYSTEM
# =====================================================

def generate_audio(message, voice):

    async def generate():

        with tempfile.NamedTemporaryFile(
            suffix=".mp3",
            delete=False
        ) as temp:
            path = temp.name

        try:
            tts = edge_tts.Communicate(
                message,
                voice
            )

            await tts.save(path)
            return path

        except Exception:
            if os.path.exists(path):
                os.remove(path)
            raise

    return asyncio.run(generate())


def speech_worker():

    audio_ready = False

    try:
        pygame.mixer.init()
        audio_ready = True
        print("Audio system ready")

    except Exception as error:
        print("Audio initialization error:", error)

    while not stop_event.is_set():

        try:
            item = speech_queue.get(timeout=0.3)
        except queue.Empty:
            continue

        try:

            if item is None:
                break

            message, voice, created = item

            if time.time() - created > 12:
                continue

            print("VISIONMATE SPEAKING:", message)

            if not audio_ready:
                continue

            path = None

            try:

                path = generate_audio(message, voice)

                if stop_event.is_set():
                    continue

                if time.time() - created > 12:
                    continue

                pygame.mixer.music.stop()
                pygame.mixer.music.load(path)
                pygame.mixer.music.play()

                while (
                    pygame.mixer.music.get_busy()
                    and not stop_event.is_set()
                ):
                    time.sleep(0.05)

                pygame.mixer.music.unload()

            except Exception as error:
                print("Speech error:", error)

            finally:

                if path and os.path.exists(path):
                    try:
                        os.remove(path)
                    except OSError:
                        pass

        finally:
            speech_queue.task_done()

    if audio_ready:
        try:
            pygame.mixer.quit()
        except Exception:
            pass


def speak(message):

    current = get_state()

    voice = VOICES[current["language"]]

    item = (message, voice, time.time())

    try:
        speech_queue.put_nowait(item)

    except queue.Full:
        print("Speech queue full. Skipping announcement.")
        # =====================================================
#                  DEVICE LOCATION
# =====================================================

def find_device_location():

    update_state(location="Finding approximate location...")

    def locate():

        try:
            import geocoder

            result = geocoder.ip("me")

            if (
                result
                and result.ok
                and result.latlng
            ):

                lat, lon = result.latlng

                update_state(
                    latitude=float(lat),
                    longitude=float(lon),
                    location=(
                        f"Approximate device location: "
                        f"{lat:.5f}, {lon:.5f}"
                    )
                )

                print("Approximate location:", lat, lon)

            else:

                update_state(
                    location="Location unavailable. Enter GPS manually."
                )

        except Exception as error:

            print("Location error:", error)

            update_state(
                location="Location unavailable. Enter GPS manually."
            )

    threading.Thread(
        target=locate,
        daemon=True
    ).start()


def enter_gps_coordinates():

    lat = simpledialog.askfloat(
        "GPS Location",
        "Enter latitude (-90 to 90):",
        parent=root,
        minvalue=-90,
        maxvalue=90
    )

    if lat is None:
        return

    lon = simpledialog.askfloat(
        "GPS Location",
        "Enter longitude (-180 to 180):",
        parent=root,
        minvalue=-180,
        maxvalue=180
    )

    if lon is None:
        return

    update_state(
        latitude=lat,
        longitude=lon,
        location=f"GPS coordinates: {lat:.5f}, {lon:.5f}"
    )

    messagebox.showinfo(
        "Location saved",
        "GPS coordinates saved successfully."
    )


def open_google_maps():

    current = get_state()

    lat = current["latitude"]
    lon = current["longitude"]

    if lat is None or lon is None:

        messagebox.showwarning(
            "Location unavailable",
            "Find your location or enter GPS coordinates first."
        )

        return

    url = (
        "https://www.google.com/maps/search/?api=1"
        f"&query={lat},{lon}"
    )

    webbrowser.open(url)


# =====================================================
#                    CAMERA SYSTEM
# =====================================================

def open_camera():

    if os.name == "nt":

        backends = [
            cv2.CAP_DSHOW,
            cv2.CAP_MSMF,
            cv2.CAP_ANY
        ]

    else:

        backends = [cv2.CAP_ANY]

    for index in range(4):

        for backend in backends:

            if stop_event.is_set():
                return None

            print(
                "Testing camera:",
                index,
                "backend:",
                backend
            )

            try:

                camera = cv2.VideoCapture(
                    index,
                    backend
                )

                if not camera.isOpened():
                    camera.release()
                    continue

                camera.set(
                    cv2.CAP_PROP_FRAME_WIDTH,
                    CAMERA_WIDTH
                )

                camera.set(
                    cv2.CAP_PROP_FRAME_HEIGHT,
                    CAMERA_HEIGHT
                )

                camera.set(
                    cv2.CAP_PROP_BUFFERSIZE,
                    1
                )

                time.sleep(0.5)

                success, frame = camera.read()

                if success and frame is not None:

                    print(
                        "Camera opened successfully:",
                        frame.shape
                    )

                    return camera

                camera.release()

            except Exception as error:
                print("Camera error:", error)

    return None


# =====================================================
#                   CAMERA POSITION
# =====================================================

def get_camera_position(x, y, width, height):

    if x < width / 3:
        horizontal = "left"
    elif x > width * 2 / 3:
        horizontal = "right"
    else:
        horizontal = "center"

    if y < height / 3:
        vertical = "top"
    elif y > height * 2 / 3:
        vertical = "bottom"
    else:
        vertical = "middle"

    if vertical == "middle":
        return horizontal

    if horizontal == "center":
        return vertical

    return vertical + "-" + horizontal


# =====================================================
#                   SPEECH MESSAGES
# =====================================================

def create_message(name, position):

    language = get_state()["language"]

    if language == "TAMIL":

        obj = TAMIL_NAMES.get(name, name)

        positions = {
            "left": "இடது பக்கத்தில்",
            "right": "வலது பக்கத்தில்",
            "center": "முன்னால்",
            "top": "மேல் பகுதியில்",
            "bottom": "கீழ் பகுதியில்",
            "middle": "நடுப் பகுதியில்",
            "top-left": "மேல் இடது பகுதியில்",
            "top-right": "மேல் வலது பகுதியில்",
            "bottom-left": "கீழ் இடது பகுதியில்",
            "bottom-right": "கீழ் வலது பகுதியில்"
        }

        location = positions.get(position, "முன்னால்")

        if name in VEHICLES:
            return f"கவனம்! {location} {obj} உள்ளது"

        return f"{location} {obj} உள்ளது"

    if name in VEHICLES:
        return f"Attention! {name} detected at {position}"

    if name == "person":
        return f"Person detected at {position}"

    return f"{name} detected at {position}"
# =====================================================
#                  AI DETECTION ENGINE
# =====================================================

def camera_worker():

    update_state(status="Loading YOLO AI model...")

    print("Loading model:", MODEL_NAME)

    try:
        model = YOLO(MODEL_NAME)

    except Exception as error:

        print("MODEL ERROR:", error)

        update_state(
            status="Model error: " + str(error)[:100]
        )

        return

    if stop_event.is_set():
        return

    update_state(status="Searching for camera...")

    camera = open_camera()

    if camera is None:

        update_state(
            status="Camera not found. Check Windows permissions."
        )

        return

    update_state(status="Camera connected. AI running.")

    speak("Welcome to VisionMate AI version seven")

    memory = {}

    last_announcement = 0

    previous_time = time.time()

    fps = 0

    try:

        while not stop_event.is_set():

            if pause_event.is_set():

                update_state(status="Detection paused")

                time.sleep(0.1)

                continue

            success, frame = camera.read()

            if not success or frame is None:

                update_state(status="Camera frame unavailable")

                time.sleep(0.1)

                continue

            frame = cv2.flip(frame, 1)

            height, width = frame.shape[:2]

            now = time.time()

            results = model.track(
                source=frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=CONFIDENCE,
                imgsz=IMAGE_SIZE,
                verbose=False
            )

            current_ids = set()

            detected_count = 0

            for result in results:

                if result.boxes is None:
                    continue

                boxes = result.boxes

                if boxes.id is not None:
                    ids = boxes.id.int().cpu().tolist()
                else:
                    ids = [None] * len(boxes)

                for box, track_id in zip(boxes, ids):

                    confidence = float(box.conf[0])

                    class_id = int(box.cls[0])

                    name = model.names[class_id]

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0].tolist()
                    )

                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2

                    position = get_camera_position(
                        center_x,
                        center_y,
                        width,
                        height
                    )

                    detected_count += 1

                    if track_id is not None:

                        key = ("track", int(track_id))

                    else:

                        key = None

                    color = (
                        (0, 0, 255)
                        if name in VEHICLES
                        else (0, 255, 0)
                    )

                    label = f"{name} {confidence:.0%}"

                    if track_id is not None:
                        label += f" ID:{track_id}"

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        color,
                        2
                    )

                    cv2.putText(
                        frame,
                        label,
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        color,
                        2
                    )

                    if key is None:
                        continue

                    current_ids.add(key)

                    if key not in memory:

                        memory[key] = {
                            "name": name,
                            "hits": 1,
                            "first_seen": now,
                            "last_seen": now,
                            "position": position,
                            "candidate": position,
                            "candidate_since": now,
                            "announced": False,
                            "last_position_announcement": 0,
                            "last_announced_position": position
                        }

                    else:

                        item = memory[key]

                        if item["name"] != name:

                            memory[key] = {
                                "name": name,
                                "hits": 1,
                                "first_seen": now,
                                "last_seen": now,
                                "position": position,
                                "candidate": position,
                                "candidate_since": now,
                                "announced": False,
                                "last_position_announcement": 0,
                                "last_announced_position": position
                            }

                        else:

                            item["hits"] = (
                                item["hits"] + 1
                                if now - item["last_seen"] < 0.6
                                else 1
                            )

                            item["last_seen"] = now

                            if item["candidate"] != position:

                                item["candidate"] = position

                                item["candidate_since"] = now

                            elif now - item["candidate_since"] >= POSITION_STABLE_TIME:

                                item["position"] = position

            # Remove disappeared objects.

            expired = []

            for key, item in memory.items():

                if now - item["last_seen"] > LOST_TIMEOUT:
                    expired.append(key)

            for key in expired:
                del memory[key]

            # Find stable new objects.

            available = []

            for key, item in memory.items():

                if item["announced"]:
                    continue

                if item["hits"] < STABLE_FRAMES:
                    continue

                if now - item["first_seen"] < 0.35:
                    continue

                priority = PRIORITY.get(
                    item["name"],
                    1
                )

                available.append(
                    (priority, key, item)
                )

            # Announce the highest priority new object.

            if (
                available
                and now - last_announcement >= ANNOUNCEMENT_GAP
            ):

                available.sort(
                    key=lambda value: value[0],
                    reverse=True
                )

                priority, key, item = available[0]

                message = create_message(
                    item["name"],
                    item["position"]
                )

                speak(message)

                print("NEW OBJECT:", message)

                item["announced"] = True

                item["last_announced_position"] = item["position"]

                item["last_position_announcement"] = now

                last_announcement = now

            # Announce meaningful position changes.

            for key, item in memory.items():

                if not item["announced"]:
                    continue

                if key not in current_ids:
                    continue

                if (
                    now - item["last_position_announcement"]
                    < POSITION_COOLDOWN
                ):
                    continue

                if (
                    item["position"]
                    == item["last_announced_position"]
                ):
                    continue

                if (
                    now - item["candidate_since"]
                    < POSITION_STABLE_TIME
                ):
                    continue

                message = create_message(
                    item["name"],
                    item["position"]
                )

                speak(message)

                print("POSITION CHANGE:", message)

                item["last_announced_position"] = item["position"]

                item["last_position_announcement"] = now

                last_announcement = now

            # FPS calculation.

            elapsed = now - previous_time

            if elapsed > 0:
                fps = fps * 0.85 + (1 / elapsed) * 0.15

            previous_time = now

            # Camera overlay.

            cv2.putText(
                frame,
                APP_NAME,
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Objects: {detected_count}",
                (15, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Tracked: {len(current_ids)}",
                (15, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (15, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            put_frame(
                (
                    frame.copy(),
                    detected_count,
                    len(current_ids),
                    round(fps, 1)
                )
            )

            update_state(
                status="Detection running",
                objects=detected_count,
                tracks=len(current_ids),
                fps=round(fps, 1)
            )

    except Exception as error:

        print("AI ERROR:", error)

        update_state(
            status="Detection error: " + str(error)[:100]
        )

    finally:

        camera.release()

        update_state(status="Camera stopped")
        # =====================================================
#                    TKINTER INTERFACE
# =====================================================

root = tk.Tk()

root.title(APP_NAME)

root.geometry("1100x850")

root.minsize(750, 650)

root.configure(bg="#101820")


title = tk.Label(
    root,
    text=APP_NAME,
    font=("Arial", 24, "bold"),
    bg="#101820",
    fg="#00E5FF"
)

title.pack(pady=12)


camera_label = tk.Label(
    root,
    text="WAITING FOR CAMERA...",
    font=("Arial", 18, "bold"),
    bg="#202B36",
    fg="white"
)

camera_label.pack(
    padx=15,
    pady=10,
    fill="both",
    expand=True
)


status_label = tk.Label(
    root,
    text="Starting...",
    font=("Arial", 11, "bold"),
    bg="#101820",
    fg="#00E5FF"
)

status_label.pack(pady=5)


info_label = tk.Label(
    root,
    text="Objects: 0 | Tracks: 0 | FPS: 0",
    font=("Arial", 11),
    bg="#101820",
    fg="white"
)

info_label.pack(pady=5)


location_label = tk.Label(
    root,
    text="Device location: Not available",
    font=("Arial", 10),
    bg="#101820",
    fg="#FFD54F",
    wraplength=950
)

location_label.pack(pady=5)


# =====================================================
#                     BUTTON ACTIONS
# =====================================================

control_frame = tk.Frame(
    root,
    bg="#101820"
)

control_frame.pack(pady=10)


def select_language(language):

    update_state(language=language)

    if language == "ENGLISH":
        speak("English language selected")
    else:
        speak("தமிழ் மொழி தேர்ந்தெடுக்கப்பட்டது")


def toggle_pause():

    if pause_event.is_set():

        pause_event.clear()

        pause_button.config(
            text="PAUSE DETECTION"
        )

        speak("Detection resumed")

    else:

        pause_event.set()

        pause_button.config(
            text="RESUME DETECTION"
        )

        speak("Detection paused")


def close_application():

    if stop_event.is_set():
        return

    print("Closing VisionMate AI...")

    stop_event.set()

    try:
        speech_queue.put_nowait(None)
    except queue.Full:
        pass

    root.destroy()


def on_close():
    close_application()


def update_ui():

    global latest_photo

    if stop_event.is_set():
        return

    latest = None

    try:

        while True:
            latest = frame_queue.get_nowait()

    except queue.Empty:
        pass

    if latest is not None:

        frame, count, tracks, fps = latest

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(rgb)

        max_width = max(
            camera_label.winfo_width(),
            640
        )

        max_height = max(
            camera_label.winfo_height(),
            400
        )

        image.thumbnail(
            (max_width, max_height),
            Image.Resampling.LANCZOS
        )

        latest_photo = ImageTk.PhotoImage(image)

        camera_label.config(
            image=latest_photo,
            text=""
        )

    current = get_state()

    status_label.config(
        text=current["status"]
    )

    info_label.config(
        text=(
            f"Objects: {current['objects']} | "
            f"Tracks: {current['tracks']} | "
            f"FPS: {current['fps']}"
        )
    )

    location_label.config(
        text=current["location"]
    )

    root.after(30, update_ui)


# =====================================================
#                   CONTROL BUTTONS
# =====================================================

tk.Button(
    control_frame,
    text="ENGLISH",
    command=lambda: select_language("ENGLISH"),
    bg="#007ACC",
    fg="white",
    font=("Arial", 11, "bold"),
    width=13,
    height=2
).grid(row=0, column=0, padx=5, pady=5)


tk.Button(
    control_frame,
    text="TAMIL",
    command=lambda: select_language("TAMIL"),
    bg="#00875A",
    fg="white",
    font=("Arial", 11, "bold"),
    width=13,
    height=2
).grid(row=0, column=1, padx=5, pady=5)


pause_button = tk.Button(
    control_frame,
    text="PAUSE DETECTION",
    command=toggle_pause,
    bg="#D18B00",
    fg="white",
    font=("Arial", 11, "bold"),
    width=16,
    height=2
)

pause_button.grid(
    row=0,
    column=2,
    padx=5,
    pady=5
)


tk.Button(
    control_frame,
    text="FIND LOCATION",
    command=find_device_location,
    bg="#3949AB",
    fg="white",
    font=("Arial", 11, "bold"),
    width=15,
    height=2
).grid(row=1, column=0, padx=5, pady=5)


tk.Button(
    control_frame,
    text="ENTER GPS",
    command=enter_gps_coordinates,
    bg="#00838F",
    fg="white",
    font=("Arial", 11, "bold"),
    width=13,
    height=2
).grid(row=1, column=1, padx=5, pady=5)


tk.Button(
    control_frame,
    text="OPEN GOOGLE MAPS",
    command=open_google_maps,
    bg="#455A64",
    fg="white",
    font=("Arial", 11, "bold"),
    width=18,
    height=2
).grid(row=1, column=2, padx=5, pady=5)


tk.Button(
    control_frame,
    text="QUIT",
    command=close_application,
    bg="#C62828",
    fg="white",
    font=("Arial", 11, "bold"),
    width=13,
    height=2
).grid(row=0, column=3, padx=5, pady=5)


# =====================================================
#                     START PROGRAM
# =====================================================

root.protocol(
    "WM_DELETE_WINDOW",
    on_close
)

speech_thread = threading.Thread(
    target=speech_worker,
    daemon=True
)

camera_thread = threading.Thread(
    target=camera_worker,
    daemon=True
)

speech_thread.start()

camera_thread.start()

root.after(100, update_ui)

print("VISIONMATE AI 7.0 STARTED")

root.mainloop()

stop_event.set()

print("VISIONMATE AI 7.0 CLOSED")
