
from manim import *

class CrossedFourBar(Scene):
    def construct(self):

        l = 2.0

        # Coordinate axes
        axes = Axes(
            x_range=[-3, 3, 1],
            y_range=[-1, 3, 1],
            x_length=9,
            y_length=6,
            tips=True,
            axis_config={"include_ticks": False}
        )

        axis_labels = axes.get_axis_labels(
            MathTex("x"), MathTex("y")
        )

        # Joint coordinates
        A = axes.c2p(-l / 2, 0)
        B = axes.c2p( l / 2, 0)
        C = axes.c2p(-l / 2, l)
        D = axes.c2p( l / 2, l)

        # Links: A -> B -> C -> D -> A
        AB = Line(A, B, color=GRAY, stroke_width=6)
        BC = Line(B, C, color=BLUE, stroke_width=6)
        CD = Line(C, D, color=GREEN, stroke_width=6)
        DA = Line(D, A, color=RED, stroke_width=6)

        links = VGroup(AB, BC, CD, DA)

        # Joints
        joints = VGroup(
            Dot(A), Dot(B), Dot(C), Dot(D)
        )

        # Joint labels
        labels = VGroup(
            MathTex("A").next_to(A, DL),
            MathTex("B").next_to(B, DR),
            MathTex("C").next_to(C, UL),
            MathTex("D").next_to(D, UR)
        )

        # Animation
        self.play(Create(axes), Write(axis_labels))
        self.play(Create(links), run_time=2)
        self.play(FadeIn(joints), Write(labels))
        self.wait(3)
