from manim import *
import numpy as np

from manim.mobject.opengl.opengl_vectorized_mobject import OpenGLVMobject
from manim.mobject.opengl.opengl_surface import OpenGLSurface
from manim.mobject.opengl.opengl_mobject import OpenGLGroup


def beta_acute(alpha: float) -> float:
    """Compute coupled four-bar linkage angle beta from flexion angle alpha."""
    return 2.0 * np.arctan(
        ((3.0 - 2.0 * np.sqrt(2.0)) * np.sin(alpha))
        / (1.0 - np.cos(alpha))
    )

def cosine_cycle(t):
    return 0.5 * (1.0 - np.cos(TAU * t))

class CrossedFourBar(ThreeDScene):
    def construct(self):

        # Final camera settings
        FINAL_PHI = 70 * DEGREES
        FINAL_THETA = -45 * DEGREES
        FINAL_ZOOM = 0.8

        # Initial top-down camera view
        self.set_camera_orientation(
            phi=0,
            theta=0 * DEGREES,
            zoom=FINAL_ZOOM
        )

        # Link length in coordinate units
        l_orig = 5 #cm
        l_scale = 1.0 # scale factor to convert cm to scene units
        l = l_orig * l_scale

        # Visualization options
        SHOW_MIDPOINT_TRACE = True
        SHOW_FULL_ENVELOPE = False
        SHOW_ENVELOPE_TRACE = True
        SHOW_CONTACT_POINT = True
        SHOW_CONTACT_NORMAL = True
        SHOW_CIRCLE_FAMILY = True
        PROGRESSIVE_CIRCLE_FAMILY = True

        # Circle family settings
        N_CIRCLES = 40
        CIRCLE_OPACITY = 0.15

        # Coordinate axes
        x_min, x_max = -7.5, 12.5
        y_min, y_max = -2.5, 12.5

        unit_scale = 0.48

        axes = Axes(
            x_range=[x_min, x_max, 1],
            y_range=[y_min, y_max, 1],
            x_length=(x_max - x_min) * unit_scale,
            y_length=(y_max - y_min) * unit_scale,
            tips=True,
            axis_config={"include_ticks": False}
        )

        axis_labels = axes.get_axis_labels(
            MathTex("x"), MathTex("z")
        )

        # Input angle
        alpha_min = PI / 256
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
                B(), C(), color=GRAY, stroke_width=6
            )
        )

        CD = always_redraw(
            lambda: Line(
                C(), D(), color=GRAY, stroke_width=6
            )
        )

        DA = always_redraw(
            lambda: Line(
                D(), A(), color=GRAY, stroke_width=6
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

        # Small offset to avoid numerical artifacts
        eps = 0.025 * R

        # Rectangle (counterclockwise)
        rectangle = Polygon(
            axes.c2p(-R + eps, l),
            axes.c2p( R / 2,   l),
            axes.c2p( R / 2,   l + R * 1.5),
            axes.c2p(-R + eps, l + R * 1.5),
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


        # Full analytical envelope
        full_envelope = ParametricFunction(
            envelope_point,
            t_range=[alpha_min, alpha_max, 0.0005],
            color=TEAL,
            stroke_width=2.0
        ).set_stroke(opacity=0.25)

        # Progressive envelope trace
        envelope = TracedPath(
            lambda: envelope_point(alpha.get_value()),
            stroke_color=TEAL,
            stroke_width=3.0
        )

        # Circle family sampled uniformly in alpha
        circle_family = VGroup()
        alpha_samples = np.linspace(alpha_max, alpha_min, N_CIRCLES)
        for a in alpha_samples:
            x, y = midpoint_xy(a)
            sample_circle = Circle(
                radius=R_scene,
                color=PURPLE,
                stroke_width=2.0,
                stroke_opacity=0 if PROGRESSIVE_CIRCLE_FAMILY else CIRCLE_OPACITY,
                fill_opacity=0
            ).move_to(axes.c2p(x, y))
            circle_family.add(sample_circle)

        alpha_reached = alpha_max

        def update_circle_family(mob):
            nonlocal alpha_reached
            alpha_reached = min(alpha_reached, alpha.get_value())
            for a, sample_circle in zip(alpha_samples, mob):
                if a >= alpha_reached - 1e-8:
                    sample_circle.set_stroke(opacity=CIRCLE_OPACITY)

        if PROGRESSIVE_CIRCLE_FAMILY:
            circle_family.add_updater(update_circle_family, call_updater=True)

        # Contact normal from the midpoint to the envelope
        contact_normal = always_redraw(
            lambda: DashedLine(
                M(), envelope_point(alpha.get_value()),
                color=TEAL, stroke_width=1.5, dash_length=0.06
            )
        )

        # Moving contact point
        contact_point = always_redraw(
            lambda: Dot(
                envelope_point(alpha.get_value()),
                radius=0.045,
                color=TEAL
            )
        )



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


        # ==========================================
        # Numerical angle display
        # ==========================================

        # Alpha value
        alpha_value = DecimalNumber(
            alpha.get_value() / DEGREES,
            num_decimal_places=1,
            unit=r"^\circ",
            edge_to_fix=LEFT,
            color=RED
        )

        alpha_value.add_updater(
            lambda m: m.set_value(
                alpha.get_value() / DEGREES
            )
        )

        # Beta value
        beta_value = DecimalNumber(
            beta_acute(alpha.get_value()) / DEGREES,
            num_decimal_places=1,
            unit=r"^\circ",
            edge_to_fix=LEFT,
            color=BLUE
        )

        beta_value.add_updater(
            lambda m: m.set_value(
                beta_acute(alpha.get_value()) / DEGREES
            )
        )

        # Alpha display
        alpha_display = VGroup(
            MathTex(r"\alpha =", color=RED),
            alpha_value
        ).arrange(RIGHT, buff=0.1)

        # Beta display
        beta_display = VGroup(
            MathTex(r"\beta =", color=BLUE),
            beta_value
        ).arrange(RIGHT, buff=0.1)

        # Group numerical angle displays
        angle_display = VGroup(
            alpha_display,
            beta_display
        ).arrange(
            DOWN,
            aligned_edge=LEFT
        ).to_corner(UL)



        # ==========================================
        # Initial configuration
        # ==========================================

        # Display coordinate axes
        self.play(
            Create(axes),
            Write(axis_labels),
            run_time=1.5
        )

        # Display the initial circle family
        if SHOW_CIRCLE_FAMILY:
            self.add(circle_family)

        # Display the rigid body
        self.play(
            Create(body),
            run_time=1.0
        )

        # Display the four-bar linkage
        self.play(
            Create(links),
            run_time=1.5
        )

        # Display joints and labels
        self.play(
            FadeIn(joints),
            Write(labels),
            run_time=1.0
        )

        # Display the midpoint
        self.play(
            FadeIn(midpoint),
            run_time=0.5
        )

        # Display the angular annotations
        self.play(
            Create(alpha_arc),
            Create(beta_arc),
            Write(alpha_label),
            Write(beta_label),
            run_time=1.0
        )

        # Display the full analytical envelope
        if SHOW_FULL_ENVELOPE:
            self.play(
                Create(full_envelope),
                run_time=1.5
            )

        # Display the contact normal
        if SHOW_CONTACT_NORMAL:
            self.play(
                Create(contact_normal),
                run_time=0.8
            )

        # Display the contact point
        if SHOW_CONTACT_POINT:
            self.play(
                FadeIn(contact_point),
                run_time=0.5
            )

        # Restore the original OpenGL drawing order
        self.remove(axes, axis_labels, body, links)

        if SHOW_CIRCLE_FAMILY:
            self.remove(circle_family)
            self.add(circle_family)

        self.add(body, axes, axis_labels, links)

        # Start recording the progressive traces
        if SHOW_MIDPOINT_TRACE:
            self.add(trajectory)

        if SHOW_ENVELOPE_TRACE:
            self.add(envelope)

        # Numerical angle display
        self.add_fixed_in_frame_mobjects(angle_display)

        self.play(
            FadeIn(angle_display),
            run_time=0.8
        )

        self.wait(1)


        # Animate a separate phase tracker for a complete round trip
        phase = ValueTracker(0.0)
        alpha.add_updater(
            lambda mob: mob.set_value(
                alpha_max + (alpha_min - alpha_max)
                * cosine_cycle(phase.get_value())
            )
        )
        self.add(alpha)
        self.bring_to_back(alpha)

        self.play(
            phase.animate.set_value(1.0),
            run_time=4,
            rate_func=linear
        )

        # Restore the initial angle and stop recording traces
        alpha.clear_updaters()
        alpha.set_value(alpha_max)
        trajectory.clear_updaters()
        envelope.clear_updaters()
        circle_family.clear_updaters()

        # Update the final configuration and freeze all geometry
        for mob in list(self.mobjects):
            mob.update(0)

        for mob in list(self.mobjects):
            mob.clear_updaters(recurse=True)

        self.wait(1)

        # Group all visible planar geometry, excluding the fixed display
        mechanism = VGroup(
            axes, axis_labels, body, links, joints, labels,
            alpha_arc, beta_arc, alpha_label, beta_label, midpoint
        )

        optional_geometry = [
            (SHOW_MIDPOINT_TRACE, trajectory),
            (SHOW_FULL_ENVELOPE, full_envelope),
            (SHOW_ENVELOPE_TRACE, envelope),
            (SHOW_CONTACT_POINT, contact_point),
            (SHOW_CONTACT_NORMAL, contact_normal),
            (SHOW_CIRCLE_FAMILY, circle_family),
        ]
        for visible, mob in optional_geometry:
            if visible:
                mechanism.add(mob)

        # Move the coordinate origin to the world origin and rotate
        # the mechanism from the XY plane into the XZ plane
        origin = axes.c2p(0, 0).copy()
        mechanism.shift(-origin)
        mechanism.rotate(PI / 2, axis=RIGHT, about_point=ORIGIN)

        # Replace the original vertical axis label with z
        z_label = MathTex("z").rotate(PI / 2, axis=RIGHT)
        z_label.move_to(axis_labels[1].get_center())
        axis_labels[1].become(z_label)

        # View from the positive X axis toward the origin
        self.set_camera_orientation(
            phi=90 * DEGREES,
            theta=0,
            gamma=0,
            frame_center=-origin[0] * RIGHT - origin[1] * OUT
        )

        # Add the horizontal XY reference plane at z = 0
        ground = NumberPlane(
            x_range=[-x_max, x_max, 1],
            y_range=[-y_max, y_max, 1],
            x_length=(x_max * 2) * unit_scale,
            y_length=(y_max * 2) * unit_scale,
            # z_range=[-1, 1, 1],
            tips=True,
            background_line_style={
                "stroke_color": GRAY,
                "stroke_width": 1,
                "stroke_opacity": 0.25,
            },
            axis_config={"stroke_opacity": 0.5, "include_ticks": False},
        )

        # Keep the reference plane behind the mechanism
        self.add(ground)
        self.bring_to_back(ground)
        # Y-axis label
        y_label = MathTex("y")
        y_label.rotate(PI / 2, axis=RIGHT)
        y_label.next_to(
            ground.y_axis.get_end(),
            UP,
            buff=0.15
        )
        self.add(y_label)

        # Move the camera to an fronttal view
        self.move_camera(
            phi=90 * DEGREES,
            theta=-90 * DEGREES,
            gamma=0,
            zoom=FINAL_ZOOM,
            frame_center=1.5 * OUT,
            run_time=3,
            rate_func=smooth,
        )


        self.wait(1)

        # Dashed circles in planes parallel to the XZ plane
        # Radius in coordinate units
        r_condylar = 3.0
        # Convert radius to Manim scene units
        r_condylar_scene = r_condylar * axes.x_axis.get_unit_size()

        x_condylar = 0.0
        y_condylar = 1.5
        z_condylar = 5.0

        circle_centers = [
            np.array((x_condylar, y_condylar, z_condylar)) * axes.x_axis.get_unit_size(),
            np.array((x_condylar, -y_condylar, z_condylar)) * axes.x_axis.get_unit_size(),
        ]

        dashed_circles = VGroup()

        for center in circle_centers:
            circle_3d = Circle(
                radius=r_condylar_scene,
                color=WHITE,
                stroke_width=2.0,
                fill_opacity=0,
            )

            # Rotate from the XY plane to the YZ plane
            circle_3d.rotate(PI / 2, axis=UP)

            # Move to the specified center
            circle_3d.move_to(center)

            # Convert to a dashed circle
            dashed_circle = DashedVMobject(
                circle_3d,
                num_dashes=60,
                dashed_ratio=0.5,
            )

            dashed_circles.add(dashed_circle)

        # Display the circles after the camera transition
        self.play(
            Create(dashed_circles),
            run_time=2,
        )

        # Internally tangent arc in the YZ plane
        unit = axes.x_axis.get_unit_size()

        # Radius of the tangent circle in coordinate units
        r_arc = 2.0 * r_condylar

        # Center of the internally tangent circle
        y_arc = 0.0
        z_arc = z_condylar + np.sqrt(
            (r_arc - r_condylar)**2 - y_condylar**2
        )

        # Range of the arc
        y_start = -y_condylar - r_condylar / 2
        y_end = y_condylar + r_condylar / 2
        z_eps = 1

        # Parametric representation of the lower arc
        def condylar_arc_point(y):
            z = z_arc - np.sqrt(
                r_arc**2 - (y - y_arc)**2 + z_eps
            )

            return unit * np.array([
                x_condylar,
                y,
                z
            ])

        condylar_arc = ParametricFunction(
            condylar_arc_point,
            t_range=[y_start, y_end, 0.01],
            color=TEAL,
            stroke_width=3.0
        )

        # Upper vertices of the polygon
        P1 = unit * np.array([
            x_condylar,
            y_end,
            l + R * 1.5
        ])

        P2 = unit * np.array([
            x_condylar,
            y_start,
            l + R * 1.5
        ])

        # Closed polygon with a curved lower boundary
        condylar_polygon = OpenGLVMobject()

        condylar_polygon.set_points(
            condylar_arc.points.copy()
        )

        # Subdivide straight edges
        N_LINE_POINTS = 100

        line1_points = np.linspace(
            condylar_arc.get_end(),
            P1,
            N_LINE_POINTS + 1
        )[1:]

        line2_points = np.linspace(
            P1,
            P2,
            N_LINE_POINTS + 1
        )[1:]

        line3_points = np.linspace(
            P2,
            condylar_arc.get_start(),
            N_LINE_POINTS + 1
        )[1:]

        condylar_polygon.add_points_as_corners(
            np.vstack([
                line1_points,
                line2_points,
                line3_points
            ])
        )

        condylar_polygon.close_path()

        condylar_polygon.set_stroke(
            color=TEAL,
            width=2.0
        )

        condylar_polygon.set_fill(
            color=TEAL,
            opacity=0.15
        )

        # Display the polygon
        self.play(
            Create(condylar_polygon),
            run_time=2
        )

        self.wait(1)


        # Move the camera to an oblique 3D view
        self.move_camera(
            phi=FINAL_PHI,
            theta=FINAL_THETA,
            zoom=FINAL_ZOOM,
            frame_center=1.5 * OUT,
            run_time=3,
            rate_func=smooth,
        )

        self.wait(1)



        # ==========================================
        # Progressive swept solid of condylar polygon
        # ==========================================

        # Surface resolution
        N_STEPS = 100
        N_ARC_POINTS = 60
        N_LINE_SWEEP = 10

        # Solid appearance
        SOLID_COLOR = TEAL
        SOLID_OPACITY = 0.65
        SWEEP_RUN_TIME = 4

        # Outline appearance
        SHOW_SOLID_OUTLINE = True
        OUTLINE_COLOR = WHITE
        OUTLINE_WIDTH = 1.5
        OUTLINE_OPACITY = 1.0

        # Reference geometry
        M_ref_3d = unit * np.array([0.0, 0.0, l])
        condylar_polygon_ref = condylar_polygon.copy()

        # ==========================================
        # Sweep trajectory and orientation
        # ==========================================

        def midpoint_3d(a):
            x, z = midpoint_xy(a)
            return unit * np.array([x, 0.0, z])

        # Orientation of the normal plane
        def sweep_theta(a):
            dx, dz = midpoint_prime(a)
            return np.arctan2(-dz, -dx)

        # Transform a reference point
        def transform_point(p, a):
            angle = sweep_theta(a)
            c, s = np.cos(angle), np.sin(angle)

            rotation = np.array([
                [c,   0.0, -s],
                [0.0, 1.0, 0.0],
                [s,   0.0,  c],
            ])

            return (
                midpoint_3d(a)
                + rotation @ (p - M_ref_3d)
            )

        # Cross-section perpendicular to the trajectory
        def polygon_at(a):
            return (
                condylar_polygon_ref.copy()
                .rotate(
                    sweep_theta(a),
                    axis=-UP,
                    about_point=M_ref_3d
                )
                .shift(midpoint_3d(a) - M_ref_3d)
            )

        # ==========================================
        # Reference boundary curves
        # ==========================================

        def lower_edge(t):
            return condylar_arc_point(
                interpolate(y_start, y_end, t)
            )

        def right_edge(t):
            return interpolate(
                condylar_arc_point(y_end),
                P1,
                t
            )

        def upper_edge(t):
            return interpolate(P1, P2, t)

        def left_edge(t):
            return interpolate(
                P2,
                condylar_arc_point(y_start),
                t
            )

        edges = [
            (lower_edge, N_ARC_POINTS),
            (right_edge, N_LINE_SWEEP),
            (upper_edge, N_LINE_SWEEP),
            (left_edge, N_LINE_SWEEP),
        ]

        # ==========================================
        # Vectorized sweep transformation
        # ==========================================

        def transform_grid(local, a):
            a = np.asarray(a)

            k = 3.0 - 2.0 * np.sqrt(2.0)

            b = 2.0 * np.arctan(
                k / np.tan(a / 2.0)
            )

            db = -k / (
                np.sin(a / 2.0)**2
                + k**2 * np.cos(a / 2.0)**2
            )

            # Midpoint coordinates
            x = l / np.sqrt(2.0) * (
                np.cos(a) - np.cos(b)
            )

            z = l / np.sqrt(2.0) * (
                np.sin(a) + np.sin(b)
            )

            # Tangent components
            dx = l / np.sqrt(2.0) * (
                -np.sin(a) + np.sin(b) * db
            )

            dz = l / np.sqrt(2.0) * (
                np.cos(a) + np.cos(b) * db
            )

            # Orientation of the cross-section
            angle = np.arctan2(-dz, -dx)

            c = np.cos(angle)
            s = np.sin(angle)

            # Local coordinates
            px = local[:, 0][None, :]
            py = local[:, 1][None, :]
            pz = local[:, 2][None, :]

            points = np.empty(
                (len(a), len(local), 3)
            )

            points[:, :, 0] = (
                unit * x[:, None]
                + c[:, None] * px
                - s[:, None] * pz
            )

            points[:, :, 1] = py

            points[:, :, 2] = (
                unit * z[:, None]
                + s[:, None] * px
                + c[:, None] * pz
            )

            return points

        # ==========================================
        # Sweep parameters
        # ==========================================

        sweep_alpha = ValueTracker(alpha_max)

        alpha_span = alpha_max - alpha_min

        # Reverse sweep direction to preserve winding
        # u = 0 : final section
        # u = 1 : initial section
        u_samples = np.linspace(
            0.0, 1.0, N_STEPS + 1
        )

        def current_sweep_parameter():
            return np.clip(
                (sweep_alpha.get_value() - alpha_min)
                / alpha_span,
                0.0,
                1.0
            )

        # ==========================================
        # Continuous surface construction
        # ==========================================

        def make_continuous_surface(edge, n):

            v_samples = np.linspace(
                0.0, 1.0, n + 1
            )

            # Parametric representation
            def uv_func(u, v):
                a = alpha_min + alpha_span * u

                return transform_point(
                    edge(v), a
                )

            # Create a single surface
            surface = OpenGLSurface(
                uv_func=uv_func,
                u_range=(0.0, 1.0),
                v_range=(0.0, 1.0),
                resolution=(N_STEPS + 1, n + 1),
                color=SOLID_COLOR,
                opacity=SOLID_OPACITY,
            )

            # Auxiliary points for normal calculation
            eps = getattr(surface, "epsilon", 1e-5)

            # Reference boundary samples
            local = np.array([
                edge(v) for v in v_samples
            ]) - M_ref_3d

            local_dv = np.array([
                edge(v + eps) for v in v_samples
            ]) - M_ref_3d

            # Construct surface points and normal samples
            def build_points(u):

                a = alpha_min + alpha_span * u

                # Main surface points
                points = transform_grid(
                    local, a
                )

                # Auxiliary points for u derivatives
                du_points = transform_grid(
                    local,
                    a + alpha_span * eps
                )

                # Auxiliary points for v derivatives
                dv_points = transform_grid(
                    local_dv,
                    a
                )

                return np.concatenate([
                    points.reshape(-1, 3),
                    du_points.reshape(-1, 3),
                    dv_points.reshape(-1, 3),
                ], axis=0)

            # Verify compatibility with the installed
            # OpenGLSurface point layout.
            full_points = build_points(u_samples)

            # Compatible with the previous correction
            original_points = surface.points.copy()

            if (
                original_points.shape != full_points.shape
                or not np.allclose(
                    original_points,
                    full_points,
                    atol=1e-6,
                    rtol=1e-5
                )
            ):
                raise RuntimeError(
                    "Unexpected OpenGLSurface point layout. "
                    "Check the installed Manim version."
                )

            last_alpha = None

            # Update the existing surface
            def update_surface(mob):
                nonlocal last_alpha

                a = sweep_alpha.get_value()

                if a == last_alpha:
                    return

                last_alpha = a

                # Current sweep front
                u_front = current_sweep_parameter()

                # Collapse unreached vertex rows
                # onto the current cross-section.
                u_current = np.maximum(
                    u_samples,
                    u_front
                )

                # Update vertices and normal samples
                mob.set_points(
                    build_points(u_current)
                )

                # Hide the fully collapsed surface
                # at the initial position.
                if u_front >= 1.0 - 1e-10:
                    mob.set_opacity(0.0)
                else:
                    mob.set_opacity(SOLID_OPACITY)

            surface.add_updater(
                update_surface,
                call_updater=True
            )

            return surface

        # ==========================================
        # Four continuous surfaces
        # ==========================================

        bottom_surface = make_continuous_surface(
            lower_edge,
            N_ARC_POINTS
        )

        right_surface = make_continuous_surface(
            right_edge,
            N_LINE_SWEEP
        )

        top_surface = make_continuous_surface(
            upper_edge,
            N_LINE_SWEEP
        )

        left_surface = make_continuous_surface(
            left_edge,
            N_LINE_SWEEP
        )

        sweep_surfaces = OpenGLGroup(
            bottom_surface,
            right_surface,
            top_surface,
            left_surface,
        )

        # ==========================================
        # Longitudinal outlines
        # ==========================================

        # Four corner points of the reference section
        outline_corners = [
            condylar_arc_point(y_start),
            condylar_arc_point(y_end),
            P1,
            P2,
        ]

        def make_sweep_outline(p):

            local = np.array([p]) - M_ref_3d

            outline = OpenGLVMobject()

            # Initialize a valid path
            p_start = transform_point(p, alpha_max)

            outline.set_points_as_corners([
                p_start,
                p_start + 1e-6 * RIGHT
            ])

            outline.set_fill(opacity=0.0)

            outline.set_stroke(
                color=OUTLINE_COLOR,
                width=OUTLINE_WIDTH,
                opacity=0.0
            )

            last_alpha = None

            def update_outline(mob):
                nonlocal last_alpha

                a = sweep_alpha.get_value()

                if a == last_alpha:
                    return

                last_alpha = a

                # Current sweep front
                u_front = current_sweep_parameter()

                # Use the same sampling positions
                # as the continuous surfaces.
                u_current = np.maximum(
                    u_samples,
                    u_front
                )

                a_current = (
                    alpha_min
                    + alpha_span * u_current
                )

                # Calculate outline coordinates
                points = transform_grid(
                    local,
                    a_current
                )[:, 0, :]

                # Remove collapsed vertex rows
                keep = np.concatenate([
                    [True],
                    np.linalg.norm(
                        np.diff(points, axis=0),
                        axis=1
                    ) > 1e-10
                ])

                points = points[keep]

                # Hide the outline at the initial position
                if len(points) < 2:
                    mob.set_stroke(opacity=0.0)
                    return

                # Piecewise linear outline matching
                # the surface mesh boundary
                mob.set_points_as_corners(points)

                mob.set_stroke(
                    color=OUTLINE_COLOR,
                    width=OUTLINE_WIDTH,
                    opacity=OUTLINE_OPACITY
                )

            outline.add_updater(
                update_outline,
                call_updater=True
            )

            return outline

        # Create outlines only when enabled
        sweep_outlines = OpenGLGroup()

        if SHOW_SOLID_OUTLINE:
            for p in outline_corners:
                sweep_outlines.add(
                    make_sweep_outline(p)
                )

        # ==========================================
        # Start and end caps
        # ==========================================

        def style_cap(mob):

            mob.set_fill(
                SOLID_COLOR,
                opacity=SOLID_OPACITY
            )

            mob.set_stroke(
                color=OUTLINE_COLOR,
                width=(
                    OUTLINE_WIDTH
                    if SHOW_SOLID_OUTLINE
                    else 0
                ),
                opacity=(
                    OUTLINE_OPACITY
                    if SHOW_SOLID_OUTLINE
                    else 0.0
                )
            )

            return mob

        # Initial fixed cross-section
        start_cap = style_cap(
            polygon_at(alpha_max)
        )

        # Final fixed cross-section
        end_cap = style_cap(
            polygon_at(alpha_min)
        )

        # Moving cross-section
        moving_polygon = always_redraw(
            lambda: style_cap(
                polygon_at(sweep_alpha.get_value())
            )
        )

        # ==========================================
        # Progressive sweep animation
        # ==========================================

        self.remove(condylar_polygon)

        self.add(
            sweep_alpha,
            start_cap,
            sweep_surfaces,
            moving_polygon
        )

        if SHOW_SOLID_OUTLINE:
            self.add(sweep_outlines)

        # Sweep from alpha_max to alpha_min
        self.play(
            sweep_alpha.animate.set_value(alpha_min),
            run_time=SWEEP_RUN_TIME,
            rate_func=linear,
        )

        # ==========================================
        # Freeze the completed solid
        # ==========================================

        sweep_alpha.set_value(alpha_min)

        # Freeze the four continuous surfaces
        for surface in sweep_surfaces:
            surface.update(0)
            surface.clear_updaters()
            surface.set_opacity(SOLID_OPACITY)

        # Freeze the longitudinal outlines
        if SHOW_SOLID_OUTLINE:
            for outline in sweep_outlines:
                outline.update(0)
                outline.clear_updaters()

        # Stop updating the moving cross-section
        moving_polygon.clear_updaters()

        # Remove temporary animation objects
        self.remove(
            sweep_alpha,
            moving_polygon,
            start_cap,
            sweep_surfaces
        )

        if SHOW_SOLID_OUTLINE:
            self.remove(sweep_outlines)

        # ==========================================
        # Completed swept solid
        # ==========================================

        condylar_solid = OpenGLGroup(
            start_cap,
            sweep_surfaces,
            end_cap
        )

        if SHOW_SOLID_OUTLINE:
            condylar_solid.add(sweep_outlines)

        self.add(condylar_solid)

        self.wait(1)

        # ==========================================
        # Final camera rotation
        # ==========================================
        ROTATION_TIME = 8.0

        self.begin_ambient_camera_rotation(
            rate=TAU / ROTATION_TIME
        )

        self.wait(ROTATION_TIME)
        self.stop_ambient_camera_rotation()
