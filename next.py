import cv2
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
import os
import csv
import time
import threading
import numpy as np
from datetime import datetime
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment


# ==========================================================
# PATHS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

STUDENTS_DIR = os.path.join(BASE_DIR, "students")
ATTENDANCE_DIR = os.path.join(BASE_DIR, "attendance")

MODEL_PATH = os.path.join(BASE_DIR, "attendx_model.yml")
LABELS_PATH = os.path.join(BASE_DIR, "labels.csv")

CSV_PATH = os.path.join(ATTENDANCE_DIR, "attendance.csv")
XLSX_PATH = os.path.join(ATTENDANCE_DIR, "attendance.xlsx")

os.makedirs(STUDENTS_DIR, exist_ok=True)
os.makedirs(ATTENDANCE_DIR, exist_ok=True)


# ==========================================================
# APPLICATION
# ==========================================================

class AttendXAI:

    def __init__(self, root):

        self.root = root
        self.root.title("AttendX AI - Smart Attendance")
        self.root.configure(bg="#101318")

        self.root.state("zoomed")

        # COLORS
        self.bg = "#101318"
        self.card = "#1B2028"
        self.border = "#303844"
        self.blue = "#4F8CFF"
        self.hover = "#3976EA"
        self.white = "#E8EDF5"
        self.muted = "#9AA7B7"
        self.green = "#10B981"
        self.red = "#EF4444"
        self.orange = "#F59E0B"

        # STATE
        self.running = True
        self.attendance_mode = False
        self.training = False
        self.attendance_marked = set()

        # REGISTRATION
        self.capture_name = None
        self.capture_folder = None
        self.capture_count = 0
        self.capture_target = 20
        self.last_capture = 0

        # RECOGNITION
        self.labels = {}
        self.model_ready = False

        self.recognition_interval = 0.35
        self.last_recognition_time = 0

        # STABLE RECOGNITION
        self.candidate_name = None
        self.candidate_count = 0
        self.required_confirmations = 5
        self.confidence_threshold = 45

        # CAMERA
        self.frame_count = 0
        self.cached_faces = []
        self.face_detection_interval = 2

        # DISPLAY
        self.display_name = "Waiting for face"
        self.display_status = "Ready"
        self.display_color = (255, 150, 0)

        # CREATE FRESH ATTENDANCE FILE
        self.create_fresh_attendance()

        # CAMERA
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # FACE DETECTOR
        self.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades +
            "haarcascade_frontalface_default.xml"
        )

        # FACE RECOGNIZER
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()

        # GUI
        self.build_gui()

        # LOAD EXISTING MODEL
        self.load_model()

        if not self.cap.isOpened():
            messagebox.showerror(
                "Camera Error",
                "Could not open webcam."
            )

        self.update_frame()

    # ======================================================
    # FRESH ATTENDANCE
    # ======================================================

    def create_fresh_attendance(self):

        with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Name", "Date", "Time", "Status"])

        wb = Workbook()
        ws = wb.active
        ws.title = "Attendance"

        ws.append(["Name", "Date", "Time", "Status"])

        header_fill = PatternFill(
            fill_type="solid",
            fgColor="2563EB"
        )

        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center")

        ws.column_dimensions["A"].width = 28
        ws.column_dimensions["B"].width = 18
        ws.column_dimensions["C"].width = 20
        ws.column_dimensions["D"].width = 18

        wb.save(XLSX_PATH)
        wb.close()

    # ======================================================
    # GUI
    # ======================================================

    def build_gui(self):

        main = tk.Frame(self.root, bg=self.bg)
        main.pack(fill="both", expand=True)

        # HEADER
        header = tk.Frame(
            main,
            bg=self.card,
            highlightbackground=self.border,
            highlightthickness=1
        )

        header.pack(
            padx=50,
            pady=(15, 10),
            fill="x"
        )

        tk.Label(
            header,
            text="AttendX AI",
            font=("Segoe UI", 28, "bold"),
            bg=self.card,
            fg=self.white
        ).pack(pady=(10, 2))

        tk.Label(
            header,
            text="AI-Powered Smart Attendance System",
            font=("Segoe UI", 12),
            bg=self.card,
            fg=self.muted
        ).pack(pady=(0, 12))

        # CAMERA
        self.camera_container = tk.Frame(
            main,
            bg=self.border,
            padx=2,
            pady=2
        )

        self.camera_container.pack(
            padx=30,
            pady=8,
            fill="both",
            expand=True
        )

        self.video = tk.Label(
            self.camera_container,
            bg="#151A21"
        )

        self.video.pack(fill="both", expand=True)

        # BUTTONS
        button_frame = tk.Frame(main, bg=self.bg)
        button_frame.pack(pady=12)

        self.create_button(
            button_frame,
            "Register Student",
            self.register_student
        ).pack(side="left", padx=12)

        self.create_button(
            button_frame,
            "Start Attendance",
            self.start_attendance
        ).pack(side="left", padx=12)

        self.create_button(
            button_frame,
            "View Attendance",
            self.view_attendance
        ).pack(side="left", padx=12)

        # STATUS
        status_frame = tk.Frame(
            main,
            bg=self.card,
            highlightbackground=self.border,
            highlightthickness=1,
            height=45
        )

        status_frame.pack(
            padx=50,
            pady=(5, 12),
            fill="x"
        )

        status_frame.pack_propagate(False)

        status_inner = tk.Frame(status_frame, bg=self.card)

        status_inner.place(
            relx=0.5,
            rely=0.5,
            anchor="center"
        )

        tk.Label(
            status_inner,
            text="SYSTEM: ",
            font=("Segoe UI", 10, "bold"),
            bg=self.card,
            fg=self.blue
        ).pack(side="left")

        self.status_label = tk.Label(
            status_inner,
            text="Camera ready and monitoring",
            font=("Segoe UI", 10),
            bg=self.card,
            fg=self.white
        )

        self.status_label.pack(side="left")

    # ======================================================
    # BUTTONS
    # ======================================================

    def create_button(self, parent, text, command):

        btn = tk.Button(
            parent,
            text=text,
            command=command,
            font=("Segoe UI", 11, "bold"),
            bg=self.blue,
            fg="white",
            activebackground=self.hover,
            activeforeground="white",
            relief="flat",
            bd=0,
            padx=25,
            pady=13,
            cursor="hand2"
        )

        btn.bind("<Enter>", lambda e: btn.config(bg=self.hover))
        btn.bind("<Leave>", lambda e: btn.config(bg=self.blue))

        return btn

    # ======================================================
    # STATUS
    # ======================================================

    def set_status(self, text, color=None):

        if color is None:
            color = self.white

        if hasattr(self, "status_label"):
            self.status_label.config(text=text, fg=color)

    # ======================================================
    # STUDENT NAME DIALOG
    # ======================================================

    def ask_student_name(self):

        dialog = tk.Toplevel(self.root)
        dialog.title("Register Student")
        dialog.geometry("520x300")
        dialog.resizable(False, False)
        dialog.configure(bg="#171B22")
        dialog.transient(self.root)
        dialog.grab_set()

        dialog.update_idletasks()

        x = self.root.winfo_x() + (
            self.root.winfo_width() - 520
        ) // 2

        y = self.root.winfo_y() + (
            self.root.winfo_height() - 300
        ) // 2

        dialog.geometry(f"520x300+{x}+{y}")

        tk.Label(
            dialog,
            text="REGISTER STUDENT",
            font=("Segoe UI", 19, "bold"),
            bg="#171B22",
            fg="#F1F5F9"
        ).pack(pady=(25, 10))

        tk.Label(
            dialog,
            text="Enter the student's full name",
            font=("Segoe UI", 11),
            bg="#171B22",
            fg="#A7B2C2"
        ).pack(pady=(0, 20))

        entry = tk.Entry(
            dialog,
            font=("Segoe UI", 15),
            bg="#252C36",
            fg="white",
            insertbackground="white",
            relief="flat"
        )

        entry.pack(
            padx=40,
            fill="x",
            ipady=12
        )

        entry.focus_set()

        result = {"name": None}

        button_frame = tk.Frame(dialog, bg="#171B22")
        button_frame.pack(pady=28)

        def confirm():

            name = entry.get().strip()

            if not name:

                messagebox.showwarning(
                    "Name Required",
                    "Please enter the student's name.",
                    parent=dialog
                )

                return

            result["name"] = name
            dialog.destroy()

        def cancel():
            dialog.destroy()

        tk.Button(
            button_frame,
            text="Register",
            command=confirm,
            font=("Segoe UI", 11, "bold"),
            bg=self.blue,
            fg="white",
            relief="flat",
            padx=30,
            pady=10
        ).pack(side="left", padx=8)

        tk.Button(
            button_frame,
            text="Cancel",
            command=cancel,
            font=("Segoe UI", 11),
            bg="#303844",
            fg="white",
            relief="flat",
            padx=30,
            pady=10
        ).pack(side="left", padx=8)

        dialog.bind("<Return>", lambda e: confirm())
        dialog.bind("<Escape>", lambda e: cancel())

        self.root.wait_window(dialog)

        return result["name"]

    # ======================================================
    # REGISTER STUDENT
    # ======================================================

    def register_student(self):

        if self.training:
            return

        name = self.ask_student_name()

        if not name:
            return

        safe_name = "_".join(name.split())

        self.capture_name = name

        self.capture_folder = os.path.join(
            STUDENTS_DIR,
            safe_name
        )

        os.makedirs(self.capture_folder, exist_ok=True)

        # Remove old face samples for this student
        for file in os.listdir(self.capture_folder):

            if file.lower().endswith((".jpg", ".png")):

                try:
                    os.remove(os.path.join(self.capture_folder, file))
                except:
                    pass

        self.capture_count = 0
        self.last_capture = 0
        self.attendance_mode = False

        self.candidate_name = None
        self.candidate_count = 0

        self.display_name = name
        self.display_status = "Registration Started"
        self.display_color = (0, 165, 255)

        self.set_status(
            "Registration started - Look at the camera",
            self.orange
        )

    # ======================================================
    # TRAINING
    # ======================================================

    def train_model_background(self):

        if self.training:
            return

        self.training = True
        self.set_status("Training model...", self.orange)

        threading.Thread(
            target=self.train_model_worker,
            daemon=True
        ).start()

    def train_model_worker(self):

        faces = []
        ids = []
        new_labels = {}
        label_id = 0

        for folder_name in sorted(os.listdir(STUDENTS_DIR)):

            folder = os.path.join(STUDENTS_DIR, folder_name)

            if not os.path.isdir(folder):
                continue

            images = [
                f for f in os.listdir(folder)
                if f.lower().endswith((".jpg", ".png"))
            ]

            if not images:
                continue

            student_name = folder_name.replace("_", " ")
            new_labels[label_id] = student_name

            for filename in images:

                path = os.path.join(folder, filename)

                img = cv2.imread(
                    path,
                    cv2.IMREAD_GRAYSCALE
                )

                if img is None:
                    continue

                img = cv2.resize(img, (200, 200))

                faces.append(img)
                ids.append(label_id)

            label_id += 1

        if not faces:

            self.root.after(
                0,
                self.training_finished,
                False,
                {},
                "No registered faces found"
            )

            return

        try:

            recognizer = cv2.face.LBPHFaceRecognizer_create()

            recognizer.train(
                faces,
                np.array(ids, dtype=np.int32)
            )

            recognizer.write(MODEL_PATH)

            with open(
                LABELS_PATH,
                "w",
                newline="",
                encoding="utf-8"
            ) as f:

                writer = csv.writer(f)
                writer.writerow(["ID", "Name"])

                for sid, name in new_labels.items():
                    writer.writerow([sid, name])

            self.root.after(
                0,
                self.training_finished,
                True,
                new_labels,
                "Registration completed successfully"
            )

        except Exception as e:

            self.root.after(
                0,
                self.training_finished,
                False,
                {},
                str(e)
            )

    def training_finished(self, success, labels, message):

        self.training = False

        if success:

            self.recognizer = cv2.face.LBPHFaceRecognizer_create()
            self.recognizer.read(MODEL_PATH)

            self.labels = labels
            self.model_ready = True

            self.display_status = "Registration Complete"
            self.display_color = (16, 185, 129)

            self.set_status(message, self.green)

        else:

            self.set_status(message, self.red)

    # ======================================================
    # LOAD MODEL
    # ======================================================

    def load_model(self):

        if not os.path.exists(MODEL_PATH):
            return False

        if not os.path.exists(LABELS_PATH):
            return False

        try:

            self.recognizer.read(MODEL_PATH)
            self.labels = {}

            with open(
                LABELS_PATH,
                "r",
                encoding="utf-8"
            ) as f:

                reader = csv.DictReader(f)

                for row in reader:
                    self.labels[int(row["ID"])] = row["Name"]

            self.model_ready = True
            return True

        except Exception as e:

            print("Model loading error:", e)
            self.model_ready = False
            return False

    # ======================================================
    # START ATTENDANCE
    # ======================================================

    def start_attendance(self):

        if self.training:

            messagebox.showinfo(
                "Please Wait",
                "Student model is still training."
            )

            return

        if not self.model_ready:

            if not self.load_model():

                messagebox.showwarning(
                    "Model Not Ready",
                    "Register a student first."
                )

                return

        self.attendance_mode = True
        self.attendance_marked.clear()

        self.candidate_name = None
        self.candidate_count = 0

        self.last_recognition_time = 0

        self.display_name = "Waiting for face"
        self.display_status = "Attendance Active"
        self.display_color = (16, 185, 129)

        self.set_status(
            "Attendance started - Recognizing faces",
            self.green
        )

    # ======================================================
    # VIEW ATTENDANCE
    # ======================================================

    def view_attendance(self):

        if not os.path.exists(XLSX_PATH):
            self.create_fresh_attendance()

        try:

            os.startfile(os.path.abspath(XLSX_PATH))

            self.set_status(
                "Attendance sheet opened",
                self.green
            )

        except Exception as e:

            messagebox.showerror(
                "Excel Error",
                f"Could not open attendance sheet:\n{e}"
            )

    # ======================================================
    # STABLE RECOGNITION
    # ======================================================

    def reset_candidate(self):

        self.candidate_name = None
        self.candidate_count = 0

    def process_recognition(self, face_gray):

        if not self.attendance_mode or not self.model_ready:
            return None

        current_time = time.time()

        if current_time - self.last_recognition_time < self.recognition_interval:
            return None

        self.last_recognition_time = current_time

        try:

            label_id, confidence = self.recognizer.predict(face_gray)

            # Strict confidence check
            if confidence >= self.confidence_threshold:
                self.reset_candidate()
                return None

            if label_id not in self.labels:
                self.reset_candidate()
                return None

            predicted_name = self.labels[label_id]

            # Same name must appear repeatedly
            if predicted_name == self.candidate_name:
                self.candidate_count += 1

            else:
                self.candidate_name = predicted_name
                self.candidate_count = 1

            # Confirm only after 5 stable predictions
            if self.candidate_count >= self.required_confirmations:

                self.display_name = predicted_name
                self.display_status = "Attendance Active"
                self.display_color = (16, 185, 129)

                self.mark_attendance(predicted_name)

                return predicted_name

            self.display_name = (
                f"Confirming {predicted_name} "
                f"({self.candidate_count}/{self.required_confirmations})"
            )

            self.display_status = "Verifying Identity"
            self.display_color = (0, 165, 255)

            return None

        except Exception as e:

            print("Recognition error:", e)
            self.reset_candidate()
            return None

    # ======================================================
    # MARK ATTENDANCE
    # ======================================================

    def mark_attendance(self, name):

        if name in self.attendance_marked:
            return

        now = datetime.now()

        date_string = now.strftime("%Y-%m-%d")
        time_string = now.strftime("%H:%M:%S")

        # CSV
        with open(
            CSV_PATH,
            "a",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                name,
                date_string,
                time_string,
                "Present"
            ])

        # EXCEL
        try:

            wb = load_workbook(XLSX_PATH)
            ws = wb.active

            ws.append([
                name,
                date_string,
                time_string,
                "Present"
            ])

            wb.save(XLSX_PATH)
            wb.close()

        except Exception as e:

            print("Excel update error:", e)

        self.attendance_marked.add(name)

        self.display_name = name + " (P)"
        self.display_status = "Attendance Active"
        self.display_color = (16, 185, 129)

        self.set_status(
            f"Present marked: {name}",
            self.green
        )

    # ======================================================
    # CAMERA UPDATE
    # ======================================================

    def update_frame(self):

        if not self.running:
            return

        ret, frame = self.cap.read()

        if ret:

            frame = cv2.flip(frame, 1)

            frame_h, frame_w = frame.shape[:2]

            gray_full = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            small_frame = cv2.resize(
                frame,
                (320, 180),
                interpolation=cv2.INTER_AREA
            )

            gray_small = cv2.cvtColor(
                small_frame,
                cv2.COLOR_BGR2GRAY
            )

            self.frame_count += 1

            # FACE DETECTION
            if self.frame_count % self.face_detection_interval == 0:

                detected = self.cascade.detectMultiScale(
                    gray_small,
                    scaleFactor=1.2,
                    minNeighbors=5,
                    minSize=(30, 30)
                )

                # Keep the largest detected face
                if len(detected) > 0:

                    detected = sorted(
                        detected,
                        key=lambda face: face[2] * face[3],
                        reverse=True
                    )

                self.cached_faces = detected

            scale_x = frame_w / 320.0
            scale_y = frame_h / 180.0

            for (sx, sy, sw, sh) in self.cached_faces:

                x = int(sx * scale_x)
                y = int(sy * scale_y)
                w = int(sw * scale_x)
                h = int(sh * scale_y)

                x = max(0, min(x, frame_w - 1))
                y = max(0, min(y, frame_h - 1))
                w = max(1, min(w, frame_w - x))
                h = max(1, min(h, frame_h - y))

                face_gray = gray_full[y:y+h, x:x+w]

                if face_gray.size == 0:
                    continue

                face_gray = cv2.resize(
                    face_gray,
                    (200, 200)
                )

                color = (255, 150, 0)
                text = "FACE DETECTED"

                # ============================================
                # REGISTRATION
                # ============================================

                if self.capture_name is not None and not self.training:

                    if now_time_safe() - self.last_capture >= 0.25:

                        save_path = os.path.join(
                            self.capture_folder,
                            f"{self.capture_count:03d}.jpg"
                        )

                        cv2.imwrite(
                            save_path,
                            face_gray
                        )

                        self.capture_count += 1
                        self.last_capture = time.time()

                    text = (
                        f"CAPTURING "
                        f"{self.capture_count}/{self.capture_target}"
                    )

                    self.display_name = self.capture_name
                    self.display_status = (
                        f"Registration {self.capture_count}/{self.capture_target}"
                    )
                    self.display_color = (0, 165, 255)

                    if self.capture_count >= self.capture_target:

                        self.capture_name = None
                        self.display_status = "Training Model"
                        self.display_color = (0, 165, 255)

                        self.train_model_background()

                # ============================================
                # RECOGNITION
                # ============================================

                elif self.attendance_mode and self.model_ready and not self.training:

                    recognized = self.process_recognition(face_gray)

                    if recognized:

                        color = (0, 220, 120)
                        text = recognized

                    elif self.candidate_name:

                        color = (0, 165, 255)
                        text = (
                            f"VERIFYING "
                            f"{self.candidate_count}/"
                            f"{self.required_confirmations}"
                        )

                    else:

                        color = (0, 0, 255)
                        text = "UNKNOWN / UNCERTAIN"

                else:

                    self.display_name = "Face Detected"
                    self.display_status = "Ready"
                    self.display_color = (255, 150, 0)

                # FACE BOX
                cv2.rectangle(
                    frame,
                    (x, y),
                    (x+w, y+h),
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    text[:30],
                    (x, max(y-10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2,
                    cv2.LINE_AA
                )

            # ================================================
            # INFORMATION PANEL
            # ================================================

            current = datetime.now()

            date_text = current.strftime("%d-%b-%Y")
            time_text = current.strftime("%I:%M:%S %p")

            overlay = frame.copy()

            cv2.rectangle(
                overlay,
                (12, 12),
                (400, 160),
                (25, 29, 36),
                -1
            )

            cv2.addWeighted(
                overlay,
                0.88,
                frame,
                0.12,
                0,
                frame
            )

            cv2.rectangle(
                frame,
                (12, 12),
                (400, 160),
                (70, 80, 95),
                1
            )

            font = cv2.FONT_HERSHEY_DUPLEX

            label_color = (180, 190, 205)
            value_color = (245, 245, 250)

            cv2.putText(
                frame, "STATUS", (25, 40), font, 0.55,
                label_color, 1, cv2.LINE_AA
            )

            cv2.putText(
                frame, self.display_status[:28], (140, 40),
                font, 0.55, self.display_color, 1, cv2.LINE_AA
            )

            cv2.putText(
                frame, "TIME", (25, 75), font, 0.55,
                label_color, 1, cv2.LINE_AA
            )

            cv2.putText(
                frame, time_text, (140, 75), font, 0.60,
                value_color, 1, cv2.LINE_AA
            )

            cv2.putText(
                frame, "DATE", (25, 110), font, 0.55,
                label_color, 1, cv2.LINE_AA
            )

            cv2.putText(
                frame, date_text, (140, 110), font, 0.60,
                value_color, 1, cv2.LINE_AA
            )

            cv2.putText(
                frame, "IDENTIFIED", (25, 145), font, 0.55,
                label_color, 1, cv2.LINE_AA
            )

            cv2.putText(
                frame, self.display_name[:25], (140, 145),
                font, 0.60, value_color, 1, cv2.LINE_AA
            )

            # ================================================
            # RESIZE CAMERA DISPLAY
            # ================================================

            available_w = max(
                640,
                self.camera_container.winfo_width() - 10
            )

            available_h = max(
                360,
                self.camera_container.winfo_height() - 10
            )

            frame_ratio = frame_w / frame_h

            display_w = available_w
            display_h = int(display_w / frame_ratio)

            if display_h > available_h:

                display_h = available_h
                display_w = int(display_h * frame_ratio)

            frame = cv2.resize(
                frame,
                (display_w, display_h),
                interpolation=cv2.INTER_LINEAR
            )

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            photo = ImageTk.PhotoImage(
                Image.fromarray(rgb)
            )

            self.video.config(image=photo)
            self.video.image = photo

        else:

            self.set_status(
                "Camera not detected",
                self.red
            )

        self.root.after(15, self.update_frame)

    # ======================================================
    # CLOSE APPLICATION
    # ======================================================

    def close_app(self):

        self.running = False
        self.attendance_mode = False

        try:
            self.cap.release()
        except:
            pass

        self.root.destroy()


# ==========================================================
# HELPER
# ==========================================================

def now_time_safe():
    return time.time()


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = AttendXAI(root)

    root.protocol(
        "WM_DELETE_WINDOW",
        app.close_app
    )

    root.mainloop()