import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import torch
import numpy as np
import random
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from ultralytics import YOLO
import datetime

# ================= Deep SORT =================
from deep_sort.deep_sort.tracker import Tracker as DeepSortTracker
from deep_sort.deep_sort import nn_matching
from deep_sort.deep_sort.detection import Detection
from deep_sort.reid_extractor import ReIDExtractor


# ================= Track =================
class Track:
    def __init__(self, track_id, bbox):
        self.track_id = track_id
        self.bbox = bbox


# ================= DeepSort Wrapper =================
class DeepSortWrapper:
    def __init__(self, reid_model_path, max_cosine_distance=0.3, nn_budget=100):
        metric = nn_matching.NearestNeighborDistanceMetric(
            "cosine", max_cosine_distance, nn_budget
        )
        self.tracker = DeepSortTracker(metric)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.encoder = ReIDExtractor(reid_model_path, device=device)
        self.tracks = []

    def update(self, frame, detections):
        if not detections:
            self.tracker.predict()
            self.tracker.update([])
            self._update_tracks()
            return

        bboxes = np.array([d[:4] for d in detections], dtype=np.float32)
        scores = [d[4] for d in detections]
        bboxes[:, 2:] -= bboxes[:, :2]

        features = self.encoder(frame, bboxes)

        dets = [
            Detection(bboxes[i], scores[i], features[i])
            for i in range(len(bboxes))
        ]

        self.tracker.predict()
        self.tracker.update(dets)
        self._update_tracks()

    def _update_tracks(self):
        self.tracks = [
            Track(t.track_id, t.to_tlbr())
            for t in self.tracker.tracks
            if t.is_confirmed() and t.time_since_update <= 1
        ]


# ================= Interface =================
class VideoTrackingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLO_DS")

        width, height = 1000, 600
        x = (root.winfo_screenwidth() // 2) - (width // 2)
        y = (root.winfo_screenheight() // 2) - (height // 2)
        root.geometry(f"{width}x{height}+{x}+{y}")

        self.cap = None
        self.video_path = None
        self.is_tracking = False

        self.tracked_ids = set()
        self.colors = {}

        self.confidence_threshold = tk.DoubleVar(value=0.5)

        self.reid_model_path = (
            r"deep_sort\reid_epoch_30.pth"
        )

        self.model = YOLO("best.pt")
        self.deepsort = DeepSortWrapper(self.reid_model_path)

        self.writer = None
        self.output_file = None

        self._build_ui()
        self.root.after(1, self.process_frame)

    # ================= UI =================
    def _build_ui(self):
        main_frame = tk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        video_panel = tk.Frame(main_frame, relief=tk.SUNKEN, bd=2)
        video_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.video_frame = tk.Label(video_panel, bg="gray")
        self.video_frame.pack(fill=tk.BOTH, expand=True)

        controls_panel = tk.Frame(main_frame, width=300)
        controls_panel.pack(side=tk.RIGHT, fill=tk.Y)
        controls_panel.pack_propagate(False)

        center = tk.Frame(controls_panel)
        center.pack(fill=tk.X, padx=10, pady=10)

        tk.Label(center, text="Selecionar Vídeo",
                 font=("Helvetica", 10, "bold")).pack()

        self.video_label_text = tk.StringVar(value="Nenhum arquivo selecionado")
        tk.Label(center, textvariable=self.video_label_text,
                 wraplength=280, justify=tk.CENTER).pack(pady=5)

        tk.Button(center, text="Buscar Arquivo de Vídeo...",
                  command=self.select_video).pack(fill=tk.X)

        tk.Frame(center, height=2, bd=1,
                 relief=tk.SUNKEN).pack(fill=tk.X, pady=15)

        tk.Label(center, text="Limiar de Confiança",
                 font=("Helvetica", 10, "bold")).pack()

        self.conf_value_label = tk.Label(center, text="50%")
        self.conf_value_label.pack()

        tk.Scale(center, from_=0.1, to=1.0, resolution=0.01,
                 orient=tk.HORIZONTAL, length=280,
                 variable=self.confidence_threshold,
                 command=self._update_conf_label).pack()

        self.tracking_button = tk.Button(
            center, text="Iniciar Rastreamento",
            state=tk.DISABLED, bg="green", fg="white",
            font=("Helvetica", 14, "bold"),
            height=2, command=self.toggle_tracking
        )
        self.tracking_button.pack(fill=tk.X, pady=20)

        self.hint_label = tk.Label(
            center, text="Selecione um vídeo para começar.",
            fg="gray", wraplength=280, justify=tk.CENTER
        )
        self.hint_label.pack()

    def _update_conf_label(self, val):
        self.conf_value_label.config(text=f"{int(float(val) * 100)}%")

    # ================= Vídeo =================
    def select_video(self):
        if self.is_tracking:
            messagebox.showwarning("Aviso", "Pare o rastreamento antes.")
            return

        path = filedialog.askopenfilename(
            filetypes=[("Vídeos", "*.mp4 *.avi *.mov *.mkv")]
        )
        if not path:
            return

        if self.cap:
            self.cap.release()
            self.cap = None

        # RESET ABSOLUTO DO ESTADO
        self.is_tracking = False
        self.tracked_ids.clear()
        self.colors.clear()

        if self.writer:
            self.writer.release()
            self.writer = None

        self.deepsort = DeepSortWrapper(
            reid_model_path=self.reid_model_path,
            max_cosine_distance=0.3,
            nn_budget=100
        )

        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            messagebox.showerror("Erro", "Não foi possível abrir o vídeo.")
            return

        self.video_path = path
        self.video_label_text.set(os.path.basename(path))
        self.tracking_button.config(state=tk.NORMAL)
        self.hint_label.config(text="Clique em Iniciar Rastreamento", fg="black")

        ret, frame = self.cap.read()
        if ret:
            self.show_frame(frame)

        # Sempre volta ao início
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # ================= Controle =================
    def toggle_tracking(self):
        if not self.is_tracking:

            if not self.cap or not self.cap.isOpened():
                messagebox.showwarning(
                    "Aviso", "Selecione um vídeo válido antes de iniciar."
                )
                return

            self.is_tracking = True
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

            # RESET REAL DO TRACKER
            self.deepsort = DeepSortWrapper(
                reid_model_path=self.reid_model_path,
                max_cosine_distance=0.3,
                nn_budget=100
            )

            self.tracked_ids.clear()
            self.colors.clear()

            self.tracking_button.config(
                text="Parar Rastreamento", bg="red"
            )
            self.hint_label.config(
                text="Rastreamento em progresso",
                fg="green"
            )

            fps = self.cap.get(cv2.CAP_PROP_FPS) or 25
            w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            default_name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S.mp4")
            self.output_file = filedialog.asksaveasfilename(
                defaultextension=".mp4",
                initialfile=default_name,
                filetypes=[("MP4", "*.mp4")]
            )

            if self.output_file:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                self.writer = cv2.VideoWriter(
                    self.output_file, fourcc, fps, (w, h)
                )
            else:
                self.writer = None

        else:
            # Parada manual
            self.is_tracking = False

            self.tracking_button.config(
                text="Iniciar Rastreamento", bg="green"
            )
            self.hint_label.config(
                text="Processamento finalizado",
                fg="blue"
            )

            if self.writer:
                self.writer.release()
                self.writer = None


    # ================= Loop =================
    def process_frame(self):
        if self.is_tracking and self.cap and self.cap.isOpened():

            ret, frame = self.cap.read()

            if not ret or frame is None:
                self.is_tracking = False

                self.tracking_button.config(
                    text="Iniciar Rastreamento", bg="green"
                )
                self.hint_label.config(
                    text="Processamento finalizado",
                    fg="blue"
                )

                if self.writer:
                    self.writer.release()
                    self.writer = None

            # YOLO
            results = self.model.predict(source=frame, verbose=False)
            detections = []

            for r in results:
                for d in r.boxes.data:
                    x1, y1, x2, y2, score, _ = d.tolist()
                    if score >= self.confidence_threshold.get():
                        detections.append([x1, y1, x2, y2, score])

            # DeepSORT
            self.deepsort.update(frame, detections)

            for t in self.deepsort.tracks:
                x1, y1, x2, y2 = map(int, t.bbox)
                tid = t.track_id
                self.tracked_ids.add(tid)

                if tid not in self.colors:
                    self.colors[tid] = tuple(random.randint(0, 255) for _ in range(3))
                color = self.colors[tid]

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame, f"ID {tid}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
                )

            total_ids = len(self.tracked_ids)
            cv2.rectangle(frame, (15, 15), (300, 55), (0, 0, 139), -1)
            cv2.putText(
                frame, f"Total: {total_ids}",
                (25, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2
            )

            if self.writer and self.writer.isOpened():
                self.writer.write(frame)

            if frame is not None:
                self.show_frame(frame)

        self.root.after(1, self.process_frame)


    # ================= Exibição =================
    def show_frame(self, frame):
        h, w = frame.shape[:2]
        lw = self.video_frame.winfo_width() or 640
        lh = self.video_frame.winfo_height() or 360

        scale = min(lw / w, lh / h)
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

        img = ImageTk.PhotoImage(
            Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        )
        self.video_frame.config(image=img)
        self.video_frame.image = img


if __name__ == "__main__":
    root = tk.Tk()
    app = VideoTrackingApp(root)
    root.mainloop()

    if app.cap:
        app.cap.release()
    cv2.destroyAllWindows()
