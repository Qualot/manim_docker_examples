
from manim import *
import numpy as np


def beta_acute(alpha: float) -> float:
    """Compute coupled four-bar linkage angle beta from flexion angle alpha."""
    return 2.0 * np.arctan(
        ((3.0 - 2.0 * np.sqrt(2.0)) * np.sin(alpha))
        / (1.0 - np.cos(alpha))
    )

def cosine_cycle(t):
    return 0.5 * (1.0 - np.cos(TAU * t))

class CrossedFourBar(Scene):
    def construct(self):

        l = 2.0

        # Coordinate axes
        axes = Axes(
            x_range=[-3, 5, 1],
            y_range=[-1, 4, 1],
            x_length=9.6,
            y_length=6.0,
            tips=True,
            axis_config={"include_ticks": False}
        )

        axis_labels = axes.get_axis_labels(
            MathTex("x"), MathTex("y")
        )

        # Input angle
        alpha_min = PI / 32
        alpha_max = PI / 4

        alpha = ValueTracker(alpha_max)

        # Joint coordinates
        def A():
            return axes.c2p(-l / 2, 0)

        def B():
            return axes.c2p(l / 2, 0)

        def C():
            b = beta_acute(alpha.get_value())
            return axes.c2p(
                l / 2 - np.sqrt(2) * l * np.cos(b),
                np.sqrt(2) * l * np.sin(b)
            )

        def D():
            a = alpha.get_value()
            return axes.c2p(
                -l / 2 + np.sqrt(2) * l * np.cos(a),
                np.sqrt(2) * l * np.sin(a)
            )

        # Links
        AB = Line(
            A(), B(), color=GRAY, stroke_width=6
        )

        BC = always_redraw(
            lambda: Line(
                B(), C(), color=BLUE, stroke_width=6
            )
        )

        CD = always_redraw(
            lambda: Line(
                C(), D(), color=GREEN, stroke_width=6
            )
        )

        DA = always_redraw(
            lambda: Line(
                D(), A(), color=RED, stroke_width=6
            )
        )

        links = VGroup(AB, BC, CD, DA)


        # Midpoint of CD
        def M():
            return (C() + D()) / 2.0


        # Midpoint marker
        midpoint = always_redraw(
            lambda: Dot(
                M(),
                radius=0.055,
                color=YELLOW
            )
        )

        # Trajectory of M
        trajectory = TracedPath(
            midpoint.get_center,
            stroke_color=YELLOW,
            stroke_width=2.5
        )

        trajectory.set_z_index(1)
        midpoint.set_z_index(3)


        # Radius in coordinate units
        R = 0.6 * l

        # Convert radius to Manim scene units
        R_scene = R * axes.x_axis.get_unit_size()

        # Reference center at alpha = pi/4
        M_ref = axes.c2p(0, l)

        # Circle
        circle = Circle(
            radius=R_scene, 
            stroke_width=0,
            fill_opacity=1
        ).move_to(M_ref)

        # Rectangle (counterclockwise)
        rectangle = Polygon(
            axes.c2p(-R,     l),
            axes.c2p( R / 2, l),
            axes.c2p( R / 2, l + R * 1.5),
            axes.c2p(-R,     l + R * 1.5),
            stroke_width=0,
            fill_opacity=1
        )

        # Boolean union
        body = Union(
            circle,
            rectangle,
            color=PURPLE,
            stroke_width=2.0,
            fill_color=PURPLE,
            fill_opacity=0.08
        )

        # Reference geometry
        body_ref = body.copy()



        # Derivative of beta with respect to alpha
        def beta_prime(a):
            k = 3.0 - 2.0 * np.sqrt(2.0)

            return -k / (
                np.sin(a / 2.0)**2
                + k**2 * np.cos(a / 2.0)**2
            )


        # Center of the circle in coordinate units
        def midpoint_xy(a):
            b = beta_acute(a)

            return l / np.sqrt(2.0) * np.array([
                np.cos(a) - np.cos(b),
                np.sin(a) + np.sin(b)
            ])


        # Derivative of the midpoint trajectory
        def midpoint_prime(a):
            b = beta_acute(a)
            db = beta_prime(a)

            return l / np.sqrt(2.0) * np.array([
                -np.sin(a) + np.sin(b) * db,
                np.cos(a) + np.cos(b) * db
            ])


        # Envelope on the AB side
        def envelope_xy(a):
            m = midpoint_xy(a)
            tangent = midpoint_prime(a)

            # Unit normal vector
            normal = np.array([
                -tangent[1],
                tangent[0]
            ])

            normal /= np.linalg.norm(normal)

            # Select the normal pointing toward AB
            if normal[1] > 0:
                normal = -normal

            return m + R * normal


        # Convert to Manim scene coordinates
        def envelope_point(a):
            x, y = envelope_xy(a)
            return axes.c2p(x, y)


        # Envelope curve
        # envelope = ParametricFunction(
        #     envelope_point,
        #     t_range=[
        #         alpha_min,
        #         alpha_max,
        #         0.0005
        #     ],
        #     color=TEAL,
        #     stroke_width=3.0
        # )

        envelope = TracedPath(
            lambda: envelope_point(alpha.get_value()),
            stroke_color=TEAL,
            stroke_width=3.0
        )


        envelope.set_z_index(2)

        # Moving contact point
        contact_point = always_redraw(
            lambda: Dot(
                envelope_point(alpha.get_value()),
                radius=0.045,
                color=TEAL
            )
        )

        contact_point.set_z_index(4)


        # Follow the midpoint M
        # Rotation angle of link CD
        def theta():
            v = D() - C()
            return np.arctan2(v[1], v[0])


        # Rigid body motion
        def update_body(mob):
            mob.become(
                body_ref.copy()
                .rotate(
                    theta(),
                    about_point=M_ref
                )
                .shift(M() - M_ref)
            )


        body.add_updater(
            update_body,
            call_updater=True
        )

        body.set_z_index(-1)

        # Joints
        joints = VGroup(*[
            always_redraw(
                lambda point=point: Dot(point())
            )
            for point in [A, B, C, D]
        ])

        # Joint labels
        labels = VGroup(*[
            always_redraw(
                lambda name=name, point=point, direction=direction:
                    MathTex(name).next_to(
                        point(), direction, buff=0.15
                    )
            )
            for name, point, direction in [
                ("A", A, DL),
                ("B", B, DR),
                ("C", C, UL),
                ("D", D, UR)
            ]
        ])

        # Angle BAD
        alpha_arc = always_redraw(
            lambda: Arc(
                radius=0.35,
                start_angle=0,
                angle=alpha.get_value(),
                arc_center=A(),
                color=RED
            )
        )

        # Angle ABC
        beta_arc = always_redraw(
            lambda: Arc(
                radius=0.30,
                start_angle=PI - beta_acute(
                    alpha.get_value()
                ),
                angle=beta_acute(alpha.get_value()),
                arc_center=B(),
                color=BLUE
            )
        )

        # Angle labels
        # Angle label positions
        def alpha_label_position():
            a = alpha.get_value()

            return A() + 0.65 * np.array([
                np.cos(a / 2),
                np.sin(a / 2),
                0
            ]) + 0.20 * UP


        def beta_label_position():
            b = beta_acute(alpha.get_value())

            return B() + 0.60 * np.array([
                -np.cos(b / 2),
                np.sin(b / 2),
                0
            ])


        # Alpha label
        alpha_label = MathTex(
            r"\alpha", color=RED
        ).scale(0.8)

        alpha_label.move_to(alpha_label_position())

        alpha_label.add_updater(
            lambda m: m.move_to(alpha_label_position())
        )


        # Beta label
        beta_label = MathTex(
            r"\beta", color=BLUE
        ).scale(0.8)

        beta_label.move_to(beta_label_position())

        beta_label.add_updater(
            lambda m: m.move_to(beta_label_position())
        )

        # Numerical angle display
        alpha_value = DecimalNumber(
            alpha.get_value() * 180 / PI,
            num_decimal_places=2,
            color=RED
        )

        alpha_value.add_updater(
            lambda m: m.set_value(
                alpha.get_value() * 180 / PI
            )
        )

        beta_value = DecimalNumber(
            beta_acute(alpha.get_value()) * 180 / PI,
            num_decimal_places=2,
            color=BLUE
        )

        beta_value.add_updater(
            lambda m: m.set_value(
                beta_acute(alpha.get_value()) * 180 / PI
            )
        )

        alpha_display = VGroup(
            MathTex(r"\alpha =", color=RED),
            alpha_value,
            MathTex(r"^\circ", color=RED)
        ).arrange(RIGHT, buff=0.1)

        beta_display = VGroup(
            MathTex(r"\beta =", color=BLUE),
            beta_value,
            MathTex(r"^\circ", color=BLUE)
        ).arrange(RIGHT, buff=0.1)

        angle_display = VGroup(
            alpha_display, beta_display
        ).arrange(DOWN, aligned_edge=LEFT).to_corner(UL)

        # Initial configuration
        self.play(Create(axes), Write(axis_labels))

        self.add(
            links,
            joints,
            labels,
            alpha_arc,
            beta_arc,
            alpha_label,
            beta_label,
            angle_display, 
            trajectory, 
            midpoint,
            contact_point,
            body, 
            envelope
        )

        self.wait(1)


        self.play(
            alpha.animate.set_value(alpha_min),
            run_time=8,
            rate_func=cosine_cycle
        )

        self.wait(2)
