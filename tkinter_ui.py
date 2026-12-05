import base64
import tkinter as tk

import cv2
import numpy as np


def calculate_preview_size(frame_width, frame_height, max_width, max_height):
  """Fit a source frame within screen bounds without enlarging it."""
  scale = min(1, max_width / frame_width, max_height / frame_height)
  return max(1, int(round(frame_width * scale))), max(1, int(round(frame_height * scale)))


def fit_preview_frame(frame, canvas_width, canvas_height):
  """Resize a frame to a canvas while preserving its aspect ratio."""
  frame_height, frame_width = frame.shape[:2]
  canvas_width, canvas_height = max(1, int(canvas_width)), max(1, int(canvas_height))
  scale = min(canvas_width / frame_width, canvas_height / frame_height)
  width = max(1, min(canvas_width, int(round(frame_width * scale))))
  height = max(1, min(canvas_height, int(round(frame_height * scale))))
  if (width, height) != (frame_width, frame_height):
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    frame = cv2.resize(frame, (width, height), interpolation=interpolation)
  canvas = np.zeros((canvas_height, canvas_width, 3), dtype=frame.dtype)
  x, y = (canvas_width - width) // 2, (canvas_height - height) // 2
  canvas[y:y + height, x:x + width] = frame
  return canvas


def get_screen_work_area(root):
  """Return the desktop work area, falling back to Tk's screen dimensions."""
  try:
    import ctypes
    from ctypes import wintypes

    rect = wintypes.RECT()
    if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
      return rect.right - rect.left, rect.bottom - rect.top
  except Exception:
    pass
  return root.winfo_screenwidth(), root.winfo_screenheight()


class VideoPreview:
  """Resizable Tk preview that letterboxes frames and supports fullscreen."""

  def __init__(self, frame_width, frame_height):
    self.root = tk.Tk()
    screen_width, screen_height = get_screen_work_area(self.root)
    max_width, max_height = int(screen_width * 0.9), int(screen_height * 0.82)
    width, height = calculate_preview_size(frame_width, frame_height, max_width, max_height)
    self.windowed_geometry = f'{width}x{height}'
    self.root.title('Pose Landmarker')
    self.root.geometry(self.windowed_geometry)
    self.canvas = tk.Canvas(self.root, background='black', highlightthickness=0)
    self.canvas.pack(fill=tk.BOTH, expand=True)
    self.image_item = None
    self.photo = None
    self.closed = False
    self.fullscreen = False
    self.root.protocol('WM_DELETE_WINDOW', self.close)
    self.root.bind_all('<KeyPress-q>', self.close)
    self.root.bind_all('<KeyPress-Q>', self.close)
    self.root.bind_all('<F11>', self.toggle_fullscreen)
    self.root.bind_all('<KeyPress-f>', self.toggle_fullscreen)
    self.root.bind_all('<KeyPress-F>', self.toggle_fullscreen)
    self.root.bind_all('<Escape>', self.leave_fullscreen)

  def toggle_fullscreen(self, _event=None):
    self.fullscreen = not self.fullscreen
    self.root.attributes('-fullscreen', self.fullscreen)
    if not self.fullscreen:
      self.root.geometry(self.windowed_geometry)
    return 'break'

  def leave_fullscreen(self, _event=None):
    if self.fullscreen:
      self.fullscreen = False
      self.root.attributes('-fullscreen', False)
      self.root.geometry(self.windowed_geometry)
    return 'break'

  def close(self, _event=None):
    if not self.closed:
      self.closed = True
      self.root.destroy()
    return 'break'

  def show(self, frame):
    if self.closed:
      return False
    try:
      self.root.update_idletasks()
      canvas_frame = fit_preview_frame(frame, self.canvas.winfo_width(), self.canvas.winfo_height())
      bgr_frame = cv2.cvtColor(canvas_frame, cv2.COLOR_RGB2BGR)
      success, encoded = cv2.imencode('.png', bgr_frame)
      if success:
        data = base64.b64encode(encoded.tobytes()).decode('ascii')
        self.photo = tk.PhotoImage(data=data, format='png', master=self.root)
        if self.image_item is None:
          self.image_item = self.canvas.create_image(0, 0, anchor='nw', image=self.photo)
        else:
          self.canvas.itemconfigure(self.image_item, image=self.photo)
      self.root.update()
    except tk.TclError:
      try:
        root_exists = self.root.winfo_exists()
      except tk.TclError:
        root_exists = False
      if root_exists:
        raise
      self.closed = True
    return not self.closed