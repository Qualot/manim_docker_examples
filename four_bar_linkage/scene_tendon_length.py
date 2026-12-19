from pathlib import Path

import numpy as np
from manim import *
from manim.mobject.opengl.opengl_vectorized_mobject import OpenGLVMobject
from manim.mobject.opengl.opengl_mobject import OpenGLGroup
from manim.mobject.opengl.opengl_surface import OpenGLSurface


class TendonLength(ThreeDScene):
    def construct(self):
        path = Path(__file__).resolve().parents[1] / "output/tendon/predictions.npz"
        if not path.exists():
            raise FileNotFoundError("Run four_bar_linkage/train_tendon_length.py first")
        with np.load(path) as predictions:
            theta, phi = predictions["theta"], predictions["phi"]
            straight, curved = predictions["straight"], predictions["curved"]

        self.set_camera_orientation(phi=65 * DEGREES, theta=-55 * DEGREES, zoom=0.82)
        origin = np.array([-3., -2.25, -1.6])
        spans = (6 * RIGHT, 4.5 * UP, 3.2 * OUT)
        limits = ((theta[0], theta[-1]), (phi[0], phi[-1]), (0.07, 0.10))
        for axis, (span, bounds, name) in enumerate(zip(spans, limits, ("θ (rad)", "φ (rad)", "Length"))):
            base = origin + spans[1] if axis == 2 else origin
            self.add(Line(base, base + span, color=GREY_B, stroke_width=2))
            offset = DOWN if axis == 0 else LEFT
            for fraction, value in zip(np.linspace(0, 1, 4), np.linspace(*bounds, 4)):
                point = base + fraction * span
                self.add(Line(point, point + 0.09 * offset, stroke_width=2))
                if axis == 1 and fraction in (0, 1):
                    continue
                label = Text(f"{value + 1e-10:.2f}", font_size=19)
                label.move_to(point + 0.45 * offset - (0.18 * OUT if axis != 2 else ORIGIN))
                self.add_fixed_orientation_mobjects(label)
            title = Text(name, font_size=23)
            title.move_to(base + span + 0.6 * OUT if axis == 2
                          else base + span / 2 + 1.55 * offset)
            self.add_fixed_orientation_mobjects(title)

        def surface(values, color):
            # OpenGLSurface samples a uniform grid including both endpoints.
            n, m = values.shape
            def point(u, v):
                length = values[round(u * (n - 1)), round(v * (m - 1))]
                return origin + u * spans[0] + v * spans[1] + (length - 0.07) / 0.03 * spans[2]

            sheet = OpenGLSurface(point, u_range=(0, 1), v_range=(0, 1),
                                 resolution=(n, m), color=color)
            mesh = VGroup()
            for u in np.linspace(0, 1, 11):
                for swap in (False, True):
                    points = [point(v, u) if swap else point(u, v)
                              for v in np.linspace(0, 1, 61)]
                    mesh.add(OpenGLVMobject(stroke_width=1, color=GREY_D).set_points_as_corners(points))
            return OpenGLGroup(sheet, mesh)

        for name, values, color, angle in [
            ("straight", straight, BLUE_B, -25),
            ("curved", curved, GOLD_B, -55),
        ]:
            heading = Text(f"Tendon length   /   {name}", font_size=32, color=color).to_edge(UP)
            self.add_fixed_in_frame_mobjects(heading)
            plot = surface(values, color)
            self.play(FadeIn(plot))
            self.move_camera(theta=angle * DEGREES, run_time=4)
            self.wait()
            self.play(FadeOut(plot), FadeOut(heading))
