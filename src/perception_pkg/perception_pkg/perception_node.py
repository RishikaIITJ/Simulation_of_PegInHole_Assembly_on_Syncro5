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

from tf2_ros import Buffer, TransformListener, TransformBroadcaster
import tf2_geometry_msgs
import message_filters


class GeometricPerceptionNode(Node):

    def __init__(self):
        super().__init__('perception_node')

        self.bridge = CvBridge()
        self.K = None

        # Fixed transform: camera -> Link_6
        self.T_E_C_nom = np.array([
            [ 0.827179,  0.561887, -0.007623,  0.02899 ],
            [-0.561938,  0.827114, -0.010370,  0.09049 ],
            [ 0.000479,  0.012862,  0.999917,  0.10400 ],
            [ 0.000000,  0.000000,  0.000000,  1.000000]
        ], dtype=float)

        # Point cloud / plane / clustering
        self.stride = 2
        self.min_depth = 0.05
        self.max_depth = 3.0
        self.plane_thresh = 0.004
        self.min_cluster_size = 6
        self.dbscan_eps = 0.010
        self.edge_margin_px = 15

        # Peg
        self.peg_merge_gap = 0.015
        self.peg_min_extent = 0.02
        self.peg_max_extent = 0.15

        # Hole
        self.dark_thresh = 60
        self.hole_min_area = 150
        self.hole_max_area = 8000
        self.hole_max_aspect = 2.0

        # Gazebo RGB-D camera topics
        cam_ns = (
            '/world/empty/model/syncro_arm/'
            'link/Link_6/sensor/rgbd_camera'
        )
        self.image_topic = f'{cam_ns}/image'
        self.depth_topic = f'{cam_ns}/depth_image'
        self.info_topic = f'{cam_ns}/camera_info'

        self.debug_pub = self.create_publisher(
            Image, '/perception/debug_image', 10
        )

        self.create_subscription(
            CameraInfo, self.info_topic, self.camera_info_cb, 10
        )

        image_sub = message_filters.Subscriber(self, Image, self.image_topic)
        depth_sub = message_filters.Subscriber(self, Image, self.depth_topic)

        self.ts = message_filters.ApproximateTimeSynchronizer(
            [image_sub, depth_sub], queue_size=10, slop=0.1
        )
        self.ts.registerCallback(self.image_depth_cb)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = TransformBroadcaster(self)

        self.get_logger().info(
            'Perception node started. Debug image: /perception/debug_image'
        )

    # ------------------------------------------------------------------
    # Camera info
    # ------------------------------------------------------------------

    def camera_info_cb(self, msg):
        if self.K is None:
            self.K = np.array(msg.k).reshape(3, 3)
            self.get_logger().info(
                f'Camera intrinsics received: '
                f'fx={self.K[0, 0]:.1f}, fy={self.K[1, 1]:.1f}'
            )

    # ------------------------------------------------------------------
    # Point cloud from depth
    # ------------------------------------------------------------------

    def build_pointcloud(self, depth):
        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]

        h, w = depth.shape
        m = self.edge_margin_px

        vs, us = np.mgrid[m:h - m:self.stride, m:w - m:self.stride]
        d = depth[vs, us]

        valid = (
            np.isfinite(d)
            & (d > self.min_depth)
            & (d < self.max_depth)
        )

        us, vs, d = us[valid], vs[valid], d[valid]

        x = (us - cx) * d / fx
        y = (vs - cy) * d / fy

        points = np.stack([x, y, d], axis=1)
        pixels = np.stack([us, vs], axis=1)

        return points, pixels

    # ------------------------------------------------------------------
    # Plane RANSAC
    # ------------------------------------------------------------------

    def fit_plane_ransac(self, points, iterations=300):
        n = len(points)
        if n < 3:
            return None, None

        rng = np.random.default_rng()
        best_mask = None
        best_count = 0

        for _ in range(iterations):
            idx = rng.choice(n, 3, replace=False)
            p0, p1, p2 = points[idx]

            normal = np.cross(p1 - p0, p2 - p0)
            norm = np.linalg.norm(normal)
            if norm < 1e-9:
                continue
            normal /= norm

            mask = np.abs((points - p0) @ normal) < self.plane_thresh
            count = int(mask.sum())

            if count > best_count:
                best_count = count
                best_mask = mask

        if best_mask is None or best_count < int(0.5 * n):
            return None, None

        inliers = points[best_mask]
        mean = inliers.mean(axis=0)
        _, eigvecs = np.linalg.eigh(np.cov((inliers - mean).T))

        return mean, eigvecs[:, 0]

    # ------------------------------------------------------------------
    # Clustering
    # ------------------------------------------------------------------

    def _merge_nearby_clusters(self, points, labels, merge_gap):
        unique = [l for l in np.unique(labels) if l >= 0]
        parent = {l: l for l in unique}

        def find(x):
            while parent[x] != x:
                x = parent[x]
            return x

        for i in range(len(unique)):
            for j in range(i + 1, len(unique)):
                pi = points[labels == unique[i]]
                pj = points[labels == unique[j]]
                if cdist(pi, pj).min() <= merge_gap:
                    ra, rb = find(unique[i]), find(unique[j])
                    if ra != rb:
                        parent[ra] = rb

        merged = labels.copy()
        for l in unique:
            merged[labels == l] = find(l)
        return merged

    def cluster_largest(self, points, pixels, min_extent, max_extent, merge_gap):
        if len(points) < self.min_cluster_size:
            return None, None

        labels = DBSCAN(
            eps=self.dbscan_eps,
            min_samples=self.min_cluster_size
        ).fit_predict(points)

        if labels.max() < 0:
            return None, None

        labels = self._merge_nearby_clusters(points, labels, merge_gap)

        candidates = []
        for l in np.unique(labels):
            if l < 0:
                continue
            mask = labels == l
            pts = points[mask]
            extent = np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))
            candidates.append((mask.sum(), extent, mask))

        candidates.sort(key=lambda c: c[0], reverse=True)

        self.get_logger().debug(
            'Peg candidates (count, extent_m): '
            f'{[(int(c), round(float(e), 4)) for c, e, _ in candidates[:5]]}'
        )

        filtered = [
            c for c in candidates
            if min_extent <= c[1] <= max_extent
        ]

        if not filtered:
            return None, None

        best_mask = filtered[0][2]
        return points[best_mask], pixels[best_mask]

    # ------------------------------------------------------------------
    # Hole contour
    # ------------------------------------------------------------------

    def detect_hole_contour(self, rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(
            gray, self.dark_thresh, 255, cv2.THRESH_BINARY_INV
        )

        contours, hierarchy = cv2.findContours(
            binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )

        if hierarchy is None:
            return None

        best = None
        best_area = -1

        for i, h in enumerate(hierarchy[0]):
            if h[3] == -1:      # only inner contours (holes)
                continue

            area = cv2.contourArea(contours[i])
            if area < self.hole_min_area or area > self.hole_max_area:
                continue

            (_, _), (rw, rh), _ = cv2.minAreaRect(contours[i])
            if min(rw, rh) < 1e-3:
                continue

            if max(rw, rh) / min(rw, rh) > self.hole_max_aspect:
                continue

            if area > best_area:
                best_area = area
                best = contours[i]

        if best is None:
            return None

        return best.reshape(-1, 2)

    def build_hole_exclude_mask(self, img_shape, hole_px, dilate_px=15):
        mask = np.zeros(img_shape[:2], dtype=np.uint8)

        if hole_px is not None and len(hole_px) >= 3:
            hull = cv2.convexHull(
                hole_px.astype(np.int32).reshape(-1, 1, 2)
            )
            cv2.fillConvexPoly(mask, hull, 1)
            mask = cv2.dilate(mask, np.ones((dilate_px, dilate_px), np.uint8))

        return mask.astype(bool)

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------

    def raycast_to_plane(self, u, v, plane_point, plane_normal):
        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]

        d = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])

        denom = d @ plane_normal
        if abs(denom) < 1e-6:
            return None

        t = (plane_point @ plane_normal) / denom
        if t <= 0:
            return None

        return t * d

    def to_base_frame(self, point_cam):
        """Camera -> Link_6 (fixed) -> base_link (via TF)."""

        p_link6 = (self.T_E_C_nom @ np.append(point_cam, 1.0))[:3]

        p = PointStamped()
        p.header.frame_id = 'Link_6'
        p.header.stamp = self.get_clock().now().to_msg()
        p.point.x, p.point.y, p.point.z = map(float, p_link6)

        try:
            transform = self.tf_buffer.lookup_transform(
                'base_link',
                'Link_6',
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=1.0)
            )
            out = tf2_geometry_msgs.do_transform_point(p, transform)
            return np.array([out.point.x, out.point.y, out.point.z])

        except Exception as e:
            self.get_logger().error(f'Link_6 -> base_link transform failed: {e}')
            return None

    def publish_tf(self, parent, child, position):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = parent
        t.child_frame_id = child

        t.transform.translation.x = float(position[0])
        t.transform.translation.y = float(position[1])
        t.transform.translation.z = float(position[2])
        t.transform.rotation.w = 1.0

        self.tf_broadcaster.sendTransform(t)

    # ------------------------------------------------------------------
    # Debug drawing
    # ------------------------------------------------------------------

    def draw_debug(self, debug_img, pixels, color, label):
        if pixels is None or len(pixels) < 3:
            return

        hull = cv2.convexHull(pixels.astype(np.int32).reshape(-1, 1, 2))
        cv2.drawContours(debug_img, [hull], -1, color, 2)

        c = pixels.mean(axis=0).astype(int)
        cv2.circle(debug_img, tuple(c), 4, color, -1)
        cv2.putText(
            debug_img, label, (c[0] - 30, c[1] - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
        )

    def publish_debug(self, debug_img, header=None):
        msg = self.bridge.cv2_to_imgmsg(debug_img, encoding='bgr8')
        if header is not None:
            msg.header = header
        self.debug_pub.publish(msg)

    # ------------------------------------------------------------------
    # Main callback
    # ------------------------------------------------------------------

    def image_depth_cb(self, img_msg, depth_msg):

        if self.K is None:
            return

        rgb = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding='bgr8')
        depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='32FC1')

        debug_img = rgb.copy()

        # Point cloud
        points, pixels = self.build_pointcloud(depth)

        if len(points) < 50:
            self.get_logger().warn('Not enough valid depth points to fit a plane.')
            self.publish_debug(debug_img, img_msg.header)
            return

        # Table plane
        mean, normal = self.fit_plane_ransac(points)

        if mean is None:
            self.get_logger().warn('Plane fit rejected (low confidence), skipping frame.')
            self.publish_debug(debug_img, img_msg.header)
            return

        # Points above the plane, closer to the camera = peg side
        signed_dist = (points - mean) @ normal
        side_a = signed_dist > self.plane_thresh
        side_b = signed_dist < -self.plane_thresh

        z_a = points[side_a][:, 2].mean() if side_a.any() else np.inf
        z_b = points[side_b][:, 2].mean() if side_b.any() else np.inf

        peg_mask = side_a if z_a < z_b else side_b

        # Hole
        hole_px = self.detect_hole_contour(rgb)
        hole_centroid_cam = None

        if hole_px is not None:
            u, v = hole_px.mean(axis=0)
            hole_centroid_cam = self.raycast_to_plane(u, v, mean, normal)

        # Exclude hole region from peg detection
        exclude_mask = self.build_hole_exclude_mask(rgb.shape, hole_px)
        in_hole = exclude_mask[pixels[:, 1].astype(int), pixels[:, 0].astype(int)]
        peg_eligible = peg_mask & ~in_hole

        # Peg
        peg_pts, peg_px = self.cluster_largest(
            points[peg_eligible],
            pixels[peg_eligible],
            min_extent=self.peg_min_extent,
            max_extent=self.peg_max_extent,
            merge_gap=self.peg_merge_gap
        )

        if peg_pts is not None:
            self.draw_debug(debug_img, peg_px, (0, 255, 0), 'PEG')

            peg_base = self.to_base_frame(peg_pts.mean(axis=0))

            if peg_base is not None:
                self.publish_tf('base_link', 'perceived_cylinder', peg_base)
                self.get_logger().info(f'PEG in base_link = {peg_base}')
        else:
            self.get_logger().warn('Peg not detected (no cluster passed the extent filter).')

        # Hole result
        if hole_centroid_cam is not None:
            self.draw_debug(debug_img, hole_px, (0, 0, 255), 'HOLE')

            hole_base = self.to_base_frame(hole_centroid_cam)

            if hole_base is not None:
                self.publish_tf('base_link', 'perceived_hole', hole_base)
                self.get_logger().info(f'HOLE in base_link = {hole_base}')

        elif hole_px is not None:
            self.get_logger().warn('Hole ray did not intersect plane cleanly.')
        else:
            self.get_logger().warn('Hole not detected (no enclosed dark contour found).')

        self.publish_debug(debug_img, img_msg.header)


def main():
    rclpy.init()
    node = GeometricPerceptionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()