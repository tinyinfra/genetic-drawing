"""A single browser canvas per live drawing. Saved frames stay in the engine."""

from base64 import b64encode

import anywidget
import cv2
import traitlets


class DrawingPreview(anywidget.AnyWidget):
    frame = traitlets.Dict().tag(sync=True)

    _esm = """
    export function render({ model, el }) {
        const status = document.createElement("div");
        status.style.fontVariantNumeric = "tabular-nums";
        const canvas = document.createElement("canvas");
        canvas.style.cssText = "display:block;width:100%;max-width:600px;margin:8px auto";
        const context = canvas.getContext("2d");
        el.append(status, canvas);

        // One decode in flight and one pending frame. Drop stale work if
        // rendering falls behind, leaving the displayed pixels untouched.
        let pending, busy = false, disposed = false;
        async function update() {
            pending = model.get("frame");
            if (busy) return;
            busy = true;
            while (pending?.url && !disposed) {
                const frame = pending;
                pending = null;
                const image = new Image();
                image.src = frame.url;
                try {
                    await image.decode();
                } catch {
                    continue;
                }
                if (disposed) return;
                // Assigning canvas dimensions clears the drawing buffer.
                if (canvas.width !== image.width || canvas.height !== image.height) {
                    canvas.width = image.width;
                    canvas.height = image.height;
                }
                context.drawImage(image, 0, 0);
                status.textContent = frame.status;
            }
            busy = false;
        }
        model.on("change:frame", update);
        update();
        return () => {
            disposed = true;
            model.off("change:frame", update);
        };
    }
    """

    def show_frame(self, image, status):
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            self.frame = {
                "url": "data:image/jpeg;base64," + b64encode(jpeg).decode("ascii"),
                "status": status,
            }
