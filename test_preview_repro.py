import tkinter as tk
import unittest
from unittest.mock import Mock

import numpy as np
from tkinter_ui import VideoPreview


class PreviewReproductionTests(unittest.TestCase):
    def create_preview(self):
        return VideoPreview(320, 240)

    def test_preview_renders_when_another_tk_root_exists(self):
        other_root = tk.Tk()
        preview = None
        try:
            other_root.withdraw()
            preview = self.create_preview()
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            self.assertTrue(preview.show(frame))
            self.assertTrue(preview.show(frame))
        finally:
            if preview is not None:
                preview.close()
            other_root.destroy()

    def test_closed_preview_returns_false(self):
        preview = self.create_preview()
        preview.close()
        self.assertFalse(preview.show(np.zeros((240, 320, 3), dtype=np.uint8)))

    def test_tcl_render_error_is_not_treated_as_window_close(self):
        preview = self.create_preview()
        try:
            preview.root.update_idletasks = Mock(side_effect=tk.TclError('render failed'))
            with self.assertRaisesRegex(tk.TclError, 'render failed'):
                preview.show(np.zeros((240, 320, 3), dtype=np.uint8))
            self.assertFalse(preview.closed)
        finally:
            preview.close()


if __name__ == '__main__':
    unittest.main()
