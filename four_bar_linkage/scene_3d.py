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

class CrossedFourBar(ThreeDScene):
    def construct(self):

        # Initial top-down camera view
        self.set_camera_orientation(phi=0, theta=-90 * DEGREES)

        # Final camera settings
        FINAL_PHI = 70 * DEGREES
        FINAL_THETA = -45 * DEGREES
        FINAL_ZOOM = 0.8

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


        # Full analytical envelope
        full_envelope = ParametricFunction(
            envelope_point,
            t_range=[alpha_min, alpha_max, 0.0005],
            color=TEAL,
            stroke_width=2.0
        ).set_stroke(opacity=0.25)
        full_envelope.set_z_index(1)

        # Progressive envelope trace
        envelope = TracedPath(
            lambda: envelope_point(alpha.get_value()),
            stroke_color=TEAL,
            stroke_width=3.0
        )
        envelope.set_z_index(2)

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

        circle_family.set_z_index(-2)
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
            ).set_z_index(2)
        )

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
            body, links, joints, labels,
            alpha_arc, beta_arc, alpha_label, beta_label,
            midpoint
        )

        # Keep the numerical angle display fixed on screen
        self.add_fixed_in_frame_mobjects(angle_display)

        # Add optional visualization elements
        if SHOW_MIDPOINT_TRACE:
            self.add(trajectory)
        if SHOW_FULL_ENVELOPE:
            self.add(full_envelope)
        if SHOW_ENVELOPE_TRACE:
            self.add(envelope)
        if SHOW_CONTACT_POINT:
            self.add(contact_point)
        if SHOW_CONTACT_NORMAL:
            self.add(contact_normal)
        if SHOW_CIRCLE_FAMILY:
            self.add(circle_family)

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
            run_time=8,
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
            mob.clear_updaters(recursive=True)

        self.wait(2)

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

        # Match the original front view before moving to the oblique view
        self.set_camera_orientation(phi=90 * DEGREES, theta=-90 * DEGREES,
                                    frame_center=-origin[0] * RIGHT - origin[1] * OUT)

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
        ).set_z_index(-3)

        # Keep the reference plane behind the mechanism
        self.add(ground)

        # Move the camera to an fronttal view
        self.move_camera(
            phi=90 * DEGREES,
            theta=0,
            zoom=FINAL_ZOOM,
            frame_center=1.5 * OUT,
            run_time=3,
            rate_func=smooth,
        )


        self.wait(2)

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

        self.wait(2)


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

        # Parametric representation of the lower arc
        def condylar_arc_point(y):
            z = z_arc - np.sqrt(
                r_arc**2 - (y - y_arc)**2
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

        # Draw the arc before changing the camera view
        self.play(Create(condylar_arc), run_time=2)
        self.wait(2)

        self.move_camera(
            phi=FINAL_PHI, theta=FINAL_THETA,
            zoom=FINAL_ZOOM, frame_center=1.5 * OUT,
            run_time=3, rate_func=smooth,
        )
        self.wait(2)

        # Progressive spherical sweep (canal surface)
        N_STEPS = 100
        N_CIRCUMFERENCE = 64
        CAP_RESOLUTION = (16, N_CIRCUMFERENCE)
        SOLID_COLOR = TEAL
        SOLID_OPACITY = 0.65
        SPHERE_OPACITY = 0.30
        SWEEP_RUN_TIME = 8
        radius = r_arc * unit
        M_ref_3d = unit * np.array([0., 0., l])
        sphere_center_ref = unit * np.array([x_condylar, y_arc, z_arc])

        def theta_at(a):
            b = beta_acute(a)
            dx = -l + np.sqrt(2) * l * (np.cos(a) + np.cos(b))
            dz = np.sqrt(2) * l * (np.sin(a) - np.sin(b))
            return np.arctan2(dz, dx)

        theta_ref = theta_at(alpha_max)

        def transform_point(p, a):
            x, z = midpoint_xy(a)
            m = unit * np.array([x, 0., z])
            angle = theta_at(a) - theta_ref
            c, s = np.cos(angle), np.sin(angle)
            rotation = np.array([[c, 0., -s], [0., 1., 0.], [s, 0., c]])
            return m + rotation @ (p - M_ref_3d)

        def sphere_center_at(a):
            return transform_point(sphere_center_ref, a)

        # Unit tangent in the direction of travel (decreasing alpha).
        def tangent_at(a):
            h = 1e-5
            v = sphere_center_at(a - h) - sphere_center_at(a + h)
            return v / np.linalg.norm(v)

        def normal_at(a):
            return np.cross(UP, tangent_at(a))

        # The characteristic circle is perpendicular to the center trajectory.
        def canal_point(a, v):
            return sphere_center_at(a) + radius * (
                np.cos(v) * UP + np.sin(v) * normal_at(a)
            )

        def make_surface(func, u_range, resolution, opacity=SOLID_OPACITY):
            return Surface(
                func, u_range=u_range, v_range=[0, TAU],
                resolution=resolution,
                checkerboard_colors=[SOLID_COLOR, SOLID_COLOR],
                fill_opacity=opacity, stroke_width=0,
            )

        def make_cap(a, direction):
            center = sphere_center_at(a)
            tangent = tangent_at(a)
            normal = normal_at(a)
            return make_surface(
                lambda u, v: center + radius * (
                    direction * np.cos(u) * tangent
                    + np.sin(u) * (np.cos(v) * UP + np.sin(v) * normal)
                ),
                [0, PI / 2], CAP_RESOLUTION,
            )

        # Show the original sphere only after the oblique camera transition.
        condylar_sphere = Sphere(
            radius=radius, resolution=(32, 48),
            color=SOLID_COLOR, fill_opacity=SPHERE_OPACITY,
            stroke_width=0,
        ).move_to(sphere_center_ref)
        self.play(FadeIn(condylar_sphere), run_time=2)
        self.wait(1)

        sweep_alpha = ValueTracker(alpha_max)
        sweep_angles = np.linspace(alpha_max, alpha_min, N_STEPS + 1)
        strips = VGroup(*[
            make_surface(canal_point, [a1, a0], (1, N_CIRCUMFERENCE), 0)
            for a0, a1 in zip(sweep_angles[:-1], sweep_angles[1:])
        ])
        start_cap = make_cap(alpha_max, -1)
        end_cap = make_cap(alpha_min, 1)

        # Keep the arc attached to the moving sphere by the same rigid motion.
        arc_ref = condylar_arc.copy()
        def update_arc(mob):
            a = sweep_alpha.get_value()
            mob.become(arc_ref.copy().rotate(
                theta_at(a) - theta_ref, axis=-UP,
                about_point=M_ref_3d,
            ).shift(transform_point(M_ref_3d, a) - M_ref_3d))

        def update_sphere(mob):
            mob.move_to(sphere_center_at(sweep_alpha.get_value()))

        # Reveal precomputed strips only once they have been traversed.
        revealed = 0
        def update_strips(mob):
            nonlocal revealed
            a = sweep_alpha.get_value()
            while revealed < N_STEPS and a <= sweep_angles[revealed + 1] + 1e-9:
                mob[revealed].set_fill(opacity=SOLID_OPACITY)
                revealed += 1

        condylar_sphere.add_updater(update_sphere)
        condylar_arc.add_updater(update_arc)
        strips.add_updater(update_strips)
        self.add(start_cap, strips)
        self.play(sweep_alpha.animate.set_value(alpha_min),
                  run_time=SWEEP_RUN_TIME, rate_func=linear)

        strips.update(0)
        strips.clear_updaters()
        condylar_sphere.clear_updaters()
        condylar_arc.clear_updaters()
        self.remove(condylar_sphere)
        self.add(end_cap)
        # This is the untrimmed canal surface, not a Boolean volume union.
        condylar_solid = VGroup(start_cap, strips, end_cap)
        self.wait(2)
        self.begin_ambient_camera_rotation(rate=0.15)
        self.wait(10)
        self.stop_ambient_camera_rotation()
