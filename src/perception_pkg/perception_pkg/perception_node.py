#!/usr/bin/env python3

import rclpy
from rclpy.node import Node

import numpy as np
import cv2

from cv_bridge import CvBridge

from sklearn.cluster import DBSCAN
from scipy.spatial.distance import cdist

from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PointStamped, TransformStamped

from tf2_ros import (
    Buffer,
    TransformListener,
    TransformBroadcaster,
    LookupException,
    ConnectivityException,
    ExtrapolationException
)

import tf2_geometry_msgs
import message_filters


class GeometricPerceptionNode(Node):

    def __init__(self):
        super().__init__('perception_node')

        self.bridge = CvBridge()
        self.K = None

        

        self.T_E_C_nom = np.array([
            [ 0.827179,  0.561887, -0.007623,  0.02899 ],
            [-0.561938,  0.827114, -0.010370,  0.09049 ],
            [ 0.000479,  0.012862,  0.999917,  0.10400 ],
            [ 0.000000,  0.000000,  0.000000,  1.000000]
        ], dtype=float)

        # ============================================================
        # Tunable parameters
        # ============================================================

        self.stride = 2

        self.min_depth = 0.05
        self.max_depth = 3.0

        self.plane_thresh = 0.004

        self.min_cluster_size = 6
        self.dbscan_eps = 0.010

        self.edge_margin_px = 15

        self.peg_merge_gap = 0.015
        self.peg_min_extent = 0.02
        self.peg_max_extent = 0.15

        # ============================================================
        # Hole detection parameters
        # ============================================================

        self.dark_thresh = 60
        self.hole_min_area = 150
        self.hole_max_area = 8000
        self.hole_max_aspect = 2.0

        # ============================================================
        # Gazebo RGB-D camera topics
        # ============================================================

        cam_ns = (
            '/world/empty/model/syncro_arm/'
            'link/Link_6/sensor/rgbd_camera'
        )

        self.image_topic = f'{cam_ns}/image'
        self.depth_topic = f'{cam_ns}/depth_image'
        self.info_topic = f'{cam_ns}/camera_info'

        # ============================================================
        # Publishers
        # ============================================================

        self.debug_pub = self.create_publisher(
            Image,
            '/perception/debug_image',
            10
        )

        # ============================================================
        # Camera info
        # ============================================================

        self.create_subscription(
            CameraInfo,
            self.info_topic,
            self.camera_info_cb,
            10
        )

        # ============================================================
        # RGB + Depth synchronization
        # ============================================================

        image_sub = message_filters.Subscriber(
            self,
            Image,
            self.image_topic
        )

        depth_sub = message_filters.Subscriber(
            self,
            Image,
            self.depth_topic
        )

        self.ts = message_filters.ApproximateTimeSynchronizer(
            [image_sub, depth_sub],
            queue_size=10,
            slop=0.1
        )

        self.ts.registerCallback(
            self.image_depth_cb
        )

        # ============================================================
        # TF
        # ============================================================

        self.tf_buffer = Buffer()

        self.tf_listener = TransformListener(
            self.tf_buffer,
            self
        )

        self.tf_broadcaster = TransformBroadcaster(
            self
        )

        self.get_logger().info(
            'Geometric perception node started.'
        )

        self.get_logger().info(
            'Transformation pipeline: '
            'Camera -> Link_6 -> Link_1'
        )

        self.get_logger().info(
            'Debug image available on: '
            '/perception/debug_image'
        )

    # =================================================================
    # CAMERA INFO
    # =================================================================

    def camera_info_cb(self, msg):

        if self.K is None:

            self.K = np.array(
                msg.k
            ).reshape(3, 3)

            self.get_logger().info(
                f'Camera intrinsics received: '
                f'fx={self.K[0,0]:.1f}, '
                f'fy={self.K[1,1]:.1f}'
            )

    # =================================================================
    # BUILD CAMERA POINT CLOUD
    # =================================================================

    def build_pointcloud(self, depth):

        fx = self.K[0, 0]
        fy = self.K[1, 1]

        cx = self.K[0, 2]
        cy = self.K[1, 2]

        h, w = depth.shape

        m = self.edge_margin_px

        vs, us = np.mgrid[
            m:h - m:self.stride,
            m:w - m:self.stride
        ]

        d = depth[vs, us]

        valid = (
            np.isfinite(d)
            & (d > self.min_depth)
            & (d < self.max_depth)
        )

        us = us[valid]
        vs = vs[valid]
        d = d[valid]

        # ------------------------------------------------------------
        # Camera coordinates
        #
        # x = (u-cx)*depth/fx
        # y = (v-cy)*depth/fy
        # z = depth
        # ------------------------------------------------------------

        x = (us - cx) * d / fx
        y = (vs - cy) * d / fy
        z = d

        points = np.stack(
            [x, y, z],
            axis=1
        )

        pixels = np.stack(
            [us, vs],
            axis=1
        )

        return points, pixels

    # =================================================================
    # PLANE RANSAC
    # =================================================================

    def fit_plane_ransac(
        self,
        points,
        iterations=300,
        threshold=0.004
    ):

        n = len(points)

        if n < 3:
            return None, None

        rng = np.random.default_rng()

        best_inlier_mask = None
        best_count = 0

        for _ in range(iterations):

            idx = rng.choice(
                n,
                3,
                replace=False
            )

            p0, p1, p2 = points[idx]

            normal = np.cross(
                p1 - p0,
                p2 - p0
            )

            norm = np.linalg.norm(normal)

            if norm < 1e-9:
                continue

            normal = normal / norm

            dist = np.abs(
                (points - p0) @ normal
            )

            inlier_mask = dist < threshold

            count = int(
                inlier_mask.sum()
            )

            if count > best_count:

                best_count = count
                best_inlier_mask = inlier_mask

        min_required_inliers = int(
            0.5 * n
        )

        if (
            best_inlier_mask is None
            or best_count < min_required_inliers
        ):
            return None, None

        inliers = points[
            best_inlier_mask
        ]

        mean = inliers.mean(
            axis=0
        )

        centered = inliers - mean

        cov = np.cov(
            centered.T
        )

        eigvals, eigvecs = np.linalg.eigh(
            cov
        )

        normal = eigvecs[:, 0]

        return mean, normal

    # =================================================================
    # MERGE NEARBY CLUSTERS
    # =================================================================

    def _merge_nearby_clusters(
        self,
        points,
        labels,
        merge_gap
    ):

        unique = [
            l for l in np.unique(labels)
            if l >= 0
        ]

        parent = {
            l: l for l in unique
        }

        def find(x):

            while parent[x] != x:
                x = parent[x]

            return x

        def union(a, b):

            ra = find(a)
            rb = find(b)

            if ra != rb:
                parent[ra] = rb

        for i in range(
            len(unique)
        ):

            for j in range(
                i + 1,
                len(unique)
            ):

                li = unique[i]
                lj = unique[j]

                pi = points[
                    labels == li
                ]

                pj = points[
                    labels == lj
                ]

                if cdist(
                    pi,
                    pj
                ).min() <= merge_gap:

                    union(
                        li,
                        lj
                    )

        merged = labels.copy()

        for l in unique:

            merged[
                labels == l
            ] = find(l)

        return merged

    # =================================================================
    # DBSCAN CLUSTERING
    # =================================================================

    def cluster_largest(
        self,
        points,
        pixels,
        min_extent=None,
        max_extent=None,
        merge_gap=None,
        log_candidates=False
    ):

        if len(points) < self.min_cluster_size:
            return None, None

        labels = DBSCAN(
            eps=self.dbscan_eps,
            min_samples=self.min_cluster_size
        ).fit_predict(points)

        if labels.max() < 0:
            return None, None

        if merge_gap is not None:

            labels = self._merge_nearby_clusters(
                points,
                labels,
                merge_gap
            )

        all_candidates = []

        for l in np.unique(labels):

            if l < 0:
                continue

            mask = labels == l

            pts = points[mask]

            extent = np.linalg.norm(
                pts.max(axis=0)
                -
                pts.min(axis=0)
            )

            all_candidates.append(
                (
                    mask.sum(),
                    extent,
                    mask
                )
            )

        all_candidates.sort(
            key=lambda c: c[0],
            reverse=True
        )

        if log_candidates:

            top = [
                (
                    int(c),
                    round(float(e), 4)
                )
                for c, e, _ in
                all_candidates[:5]
            ]

            self.get_logger().info(
                'Peg cluster candidates after merge '
                f'(count, extent_m): {top}'
            )

        filtered = [
            c for c in all_candidates
            if (
                min_extent is None
                or c[1] >= min_extent
            )
            and (
                max_extent is None
                or c[1] <= max_extent
            )
        ]

        if not filtered:
            return None, None

        best_mask = filtered[0][2]

        return (
            points[best_mask],
            pixels[best_mask]
        )

    # =================================================================
    # PCA AXIS
    # =================================================================

    def pca_axis(self, points):

        mean = points.mean(
            axis=0
        )

        centered = points - mean

        cov = np.cov(
            centered.T
        )

        eigvals, eigvecs = np.linalg.eigh(
            cov
        )

        axis = eigvecs[:, -1]

        return axis

    # =================================================================
    # HOLE CONTOUR
    # =================================================================

    def detect_hole_contour(self, rgb):

        gray = cv2.cvtColor(
            rgb,
            cv2.COLOR_BGR2GRAY
        )

        _, binary = cv2.threshold(
            gray,
            self.dark_thresh,
            255,
            cv2.THRESH_BINARY_INV
        )

        contours, hierarchy = cv2.findContours(
            binary,
            cv2.RETR_CCOMP,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if hierarchy is None:
            return None

        hierarchy = hierarchy[0]

        best = None
        best_area = -1

        for i, h in enumerate(
            hierarchy
        ):

            parent = h[3]

            if parent == -1:
                continue

            area = cv2.contourArea(
                contours[i]
            )

            if (
                area < self.hole_min_area
                or
                area > self.hole_max_area
            ):
                continue

            (_, _), (rw, rh), _ = cv2.minAreaRect(
                contours[i]
            )

            if min(rw, rh) < 1e-3:
                continue

            aspect = (
                max(rw, rh)
                /
                min(rw, rh)
            )

            if aspect > self.hole_max_aspect:
                continue

            if area > best_area:

                best_area = area
                best = contours[i]

        if best is None:
            return None

        return best.reshape(
            -1,
            2
        )

    # =================================================================
    # RAYCAST PIXEL TO PLANE
    # =================================================================

    def raycast_to_plane(
        self,
        u,
        v,
        plane_point,
        plane_normal
    ):

        fx = self.K[0, 0]
        fy = self.K[1, 1]

        cx = self.K[0, 2]
        cy = self.K[1, 2]

        d = np.array([
            (u - cx) / fx,
            (v - cy) / fy,
            1.0
        ])

        denom = (
            d @ plane_normal
        )

        if abs(denom) < 1e-6:
            return None

        t = (
            plane_point @ plane_normal
        ) / denom

        if t <= 0:
            return None

        return t * d

    

    def to_link1_frame(
        self,
        point_cam
    ):

        # ============================================================
        # STEP 1
        #
        # Camera -> Link_6
        #
        # This transformation is FIXED.
        # ============================================================

        p_camera = np.array([
            float(point_cam[0]),
            float(point_cam[1]),
            float(point_cam[2]),
            1.0
        ])

        p_link6_h = (
            self.T_E_C_nom
            @
            p_camera
        )

        p_link6 = p_link6_h[:3]

        

        # ============================================================
        # Create PointStamped in Link_6
        # ============================================================

       

    # Create point in Link_6
        p = PointStamped()
        p.header.frame_id = 'Link_6'
        p.header.stamp = self.get_clock().now().to_msg()

        p.point.x = float(
            p_link6[0]
        )

        p.point.y = float(
            p_link6[1]
        )

        p.point.z = float(
            p_link6[2]
        )

        # ============================================================
        # STEP 2
        #
        # Link_6 -> Link_1
        #
        # TF2 handles:
        #
        # Link_6
        #   ↓
        # Link_5
        #   ↓
        # Link_4
        #   ↓
        # Link_3
        #   ↓
        # Link_2
        #   ↓
        # Link_1
        #
        # This changes with robot configuration.
        # ============================================================

        try:

            transform = self.tf_buffer.lookup_transform(
                'base_link',
                'Link_6',
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(
                    seconds=1.0
                )
            )

            p_link1 = (
                tf2_geometry_msgs.do_transform_point(
                    p,
                    transform
                )
            )

            result = np.array([
                p_link1.point.x,
                p_link1.point.y,
                p_link1.point.z
            ])

            self.get_logger().info(
            f'Camera: {point_cam} | '
            f'Link_6: {p_link6} | '
            f'Link_1: {result}'
            )


            return result

        except Exception as e:

            self.get_logger().error(
                'Link_6 -> Link_1 transform failed: '
                f'{e}'
            )

            return None

    # =================================================================
    # PUBLISH TF
    # =================================================================

    def publish_tf(
        self,
        parent,
        child,
        position
    ):

        t = TransformStamped()

        t.header.stamp = (
            self.get_clock()
            .now()
            .to_msg()
        )

        t.header.frame_id = parent
        t.child_frame_id = child

        t.transform.translation.x = float(
            position[0]
        )

        t.transform.translation.y = float(
            position[1]
        )

        t.transform.translation.z = float(
            position[2]
        )

        t.transform.rotation.x = 0.0
        t.transform.rotation.y = 0.0
        t.transform.rotation.z = 0.0
        t.transform.rotation.w = 1.0

        self.tf_broadcaster.sendTransform(
            t
        )

        self.get_logger().info(
            f'Published TF: '
            f'{parent} -> {child} '
            f'at {position}'
        )

    # =================================================================
    # HOLE EXCLUSION MASK
    # =================================================================

    def build_hole_exclude_mask(
        self,
        img_shape,
        hole_px,
        dilate_px=15
    ):

        mask = np.zeros(
            img_shape[:2],
            dtype=np.uint8
        )

        if (
            hole_px is not None
            and len(hole_px) >= 3
        ):

            hull = cv2.convexHull(
                hole_px.astype(
                    np.int32
                ).reshape(
                    -1,
                    1,
                    2
                )
            )

            cv2.fillConvexPoly(
                mask,
                hull,
                1
            )

            mask = cv2.dilate(
                mask,
                np.ones(
                    (
                        dilate_px,
                        dilate_px
                    ),
                    np.uint8
                )
            )

        return mask.astype(bool)

    # =================================================================
    # DRAW DEBUG
    # =================================================================

    def draw_debug(
        self,
        debug_img,
        pixels,
        color,
        label
    ):

        if (
            pixels is None
            or len(pixels) < 3
        ):
            return

        hull = cv2.convexHull(
            pixels.astype(
                np.int32
            ).reshape(
                -1,
                1,
                2
            )
        )

        cv2.drawContours(
            debug_img,
            [hull],
            -1,
            color,
            2
        )

        centroid = (
            pixels.mean(
                axis=0
            ).astype(int)
        )

        cv2.circle(
            debug_img,
            tuple(centroid),
            4,
            color,
            -1
        )

        cv2.putText(
            debug_img,
            label,
            (
                centroid[0] - 30,
                centroid[1] - 15
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    # =================================================================
    # MAIN RGB + DEPTH CALLBACK
    # =================================================================

    def image_depth_cb(
        self,
        img_msg,
        depth_msg
    ):

        if self.K is None:
            return

        # ============================================================
        # Convert images
        # ============================================================

        rgb = self.bridge.imgmsg_to_cv2(
            img_msg,
            desired_encoding='bgr8'
        )

        depth = self.bridge.imgmsg_to_cv2(
            depth_msg,
            desired_encoding='32FC1'
        )


        frame_id = img_msg.header.frame_id

        self.get_logger().info(
            f'Camera image frame_id = {frame_id}'
        )

        debug_img = rgb.copy()

        # ============================================================
        # Build point cloud
        # ============================================================

        points, pixels = self.build_pointcloud(
            depth
        )

        if len(points) < 50:

            self.get_logger().warn(
                'Not enough valid depth points '
                'to fit a plane.'
            )

            self.debug_pub.publish(
                self.bridge.cv2_to_imgmsg(
                    debug_img,
                    encoding='bgr8'
                )
            )

            return

        # ============================================================
        # Plane fitting
        # ============================================================

        mean, normal = self.fit_plane_ransac(
            points
        )

        if mean is None:

            self.get_logger().warn(
                'Plane fit rejected '
                '(low confidence) — skipping this frame.'
            )

            self.debug_pub.publish(
                self.bridge.cv2_to_imgmsg(
                    debug_img,
                    encoding='bgr8'
                )
            )

            return

        signed_dist = (
            points - mean
        ) @ normal

        side_a_mask = (
            signed_dist
            >
            self.plane_thresh
        )

        side_b_mask = (
            signed_dist
            <
            -self.plane_thresh
        )

        z_a = (
            points[side_a_mask][:, 2].mean()
            if side_a_mask.any()
            else np.inf
        )

        z_b = (
            points[side_b_mask][:, 2].mean()
            if side_b_mask.any()
            else np.inf
        )

        peg_mask = (
            side_a_mask
            if z_a < z_b
            else side_b_mask
        )

        # ============================================================
        # HOLE DETECTION
        # ============================================================

        hole_px = self.detect_hole_contour(
            rgb
        )

        hole_centroid_cam = None

        if hole_px is not None:

            centroid_px = hole_px.mean(
                axis=0
            )

            u, v = centroid_px

            hole_centroid_cam = (
                self.raycast_to_plane(
                    u,
                    v,
                    mean,
                    normal
                )
            )

        # ============================================================
        # Exclude hole region from peg detection
        # ============================================================

        exclude_mask = (
            self.build_hole_exclude_mask(
                rgb.shape,
                hole_px
            )
        )

        u_idx = pixels[
            :, 0
        ].astype(int)

        v_idx = pixels[
            :, 1
        ].astype(int)

        in_hole_region = (
            exclude_mask[
                v_idx,
                u_idx
            ]
        )

        peg_eligible_mask = (
            peg_mask
            &
            (~in_hole_region)
        )

        # ============================================================
        # PEG
        # ============================================================

        peg_pts, peg_px = (
            self.cluster_largest(
                points[
                    peg_eligible_mask
                ],
                pixels[
                    peg_eligible_mask
                ],
                min_extent=self.peg_min_extent,
                max_extent=self.peg_max_extent,
                merge_gap=self.peg_merge_gap,
                log_candidates=True
            )
        )

        if peg_pts is not None:

            # --------------------------------------------------------
            # Peg centroid is initially in CAMERA coordinates
            # --------------------------------------------------------

            peg_centroid_cam = (
                peg_pts.mean(
                    axis=0
                )
            )

            axis = self.pca_axis(
                peg_pts
            )

            self.get_logger().info(
                f'Peg centroid(cam) = '
                f'{peg_centroid_cam}'
            )

            self.get_logger().info(
                f'Peg PCA axis(cam) = '
                f'{axis}'
            )

            self.draw_debug(
                debug_img,
                peg_px,
                (0, 255, 0),
                "PEG"
            )

            # --------------------------------------------------------
            # CAMERA -> LINK_6 -> LINK_1
            # --------------------------------------------------------

            peg_link1 = (
                self.to_link1_frame(
                    peg_centroid_cam
                )
            )

            if peg_link1 is not None:

                self.publish_tf(
                    'base_link',
                    'perceived_cylinder',
                    peg_link1
                )

                self.get_logger().info(
                    f'FINAL PEG POSITION '
                    f'IN LINK_1 = {peg_link1}'
                )

        else:

            self.get_logger().warn(
                'Peg not detected '
                '(no merged cluster passed '
                'the extent filter).'
            )

        # ============================================================
        # HOLE
        # ============================================================

        if hole_centroid_cam is not None:

            self.get_logger().info(
                f'Hole centroid(cam) = '
                f'{hole_centroid_cam}'
            )

            self.draw_debug(
                debug_img,
                hole_px,
                (0, 0, 255),
                "HOLE"
            )

            # --------------------------------------------------------
            # CAMERA -> LINK_6 -> LINK_1
            # --------------------------------------------------------

            hole_link1 = (
                self.to_link1_frame(
                    hole_centroid_cam
                )
            )

            if hole_link1 is not None:

                self.publish_tf(
                    'base_link',
                    'perceived_hole',
                    hole_link1
                )

                self.get_logger().info(
                    f'FINAL HOLE POSITION '
                    f'IN LINK_1 = {hole_link1}'
                )

        elif hole_px is not None:

            self.get_logger().warn(
                'Hole ray did not intersect '
                'plane cleanly.'
            )

        else:

            self.get_logger().warn(
                'Hole not detected '
                '(no enclosed dark-rim contour found).'
            )

        # ============================================================
        # Publish debug image
        # ============================================================

        debug_msg = (
            self.bridge.cv2_to_imgmsg(
                debug_img,
                encoding='bgr8'
            )
        )

        debug_msg.header = img_msg.header

        self.debug_pub.publish(
            debug_msg
        )

def main():

    rclpy.init()
    node = GeometricPerceptionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()