#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
import numpy as np
import cv2
from cv_bridge import CvBridge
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

        self.T_E_C_nom = np.array([            # Camera -> Link_6
            [ 0.827179,  0.561887, -0.007623,  0.02899 ],
            [-0.561938,  0.827114, -0.010370,  0.09049 ],
            [ 0.000479,  0.012862,  0.999917,  0.10400 ],
            [ 0.000000,  0.000000,  0.000000,  1.000000]
        ], dtype=float)

        self.min_depth = 0.1    #camera features in metres - defined in camera.xacro
        self.max_depth = 10.0

        # RED hole block
        self.red_lo1 = np.array([0, 100, 15])
        self.red_hi1 = np.array([10, 255, 255])
        self.red_lo2 = np.array([170, 100, 15])
        self.red_hi2 = np.array([179, 255, 255])
        self.pixel_radius = 5        # Around the centroid for depth

        # Peg
        self.dark_thresh = 80         
        self.min_circularity = 0.8      
        self.peg_top_to_center = 0.035    # half of peg length in metres 

        # Topics
        cam_ns = '/world/empty/model/syncro_arm/link/Link_6/sensor/rgbd_camera'

        self.image_topic = f'{cam_ns}/image'
        self.depth_topic = f'{cam_ns}/depth_image'
        self.info_topic = f'{cam_ns}/camera_info'

        self.debug_pub = self.create_publisher(Image,'/perception/debug_image', 10)

        self.create_subscription(CameraInfo, self.info_topic, self.camera_info, 10)

        image_sub = message_filters.Subscriber(self, Image, self.image_topic)
        depth_sub = message_filters.Subscriber(self, Image, self.depth_topic)
        self.ts = message_filters.ApproximateTimeSynchronizer([image_sub, depth_sub], queue_size=10, slop=0.1)
        self.ts.registerCallback(self.image_depth)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = TransformBroadcaster(self)

    def camera_info(self, msg):
        if self.K is None:
            self.K = np.array(msg.k).reshape(3, 3)

    def red_mask(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = (cv2.inRange(hsv,self.red_lo1,self.red_hi1) | cv2.inRange(hsv,self.red_lo2,self.red_hi2))
        return mask

    @staticmethod
    def centroid(contour):
        m = cv2.moments(contour)
        if m['m00'] == 0:
            return None
        return m['m10']/m['m00'], m['m01']/m['m00']

    def detect_hole(self, red):
        contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, None
        contour = contours[0]
        center = self.centroid(contour)
        if center is None:
            return None, None
        return contour, center

    def detect_peg(self, bgr, red):
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            dark = (gray < self.dark_thresh).astype(np.uint8) * 255
            dark[red > 0] = 0
            contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for c in contours:
                area = cv2.contourArea(c)
                peri = cv2.arcLength(c, True)
                if peri < 1e-6:
                    continue
                circ = (4.0*np.pi*area)/(peri*peri)
                if circ >= self.min_circularity:
                    center = self.centroid(c)
                    return c, center
            return None, None

    def mask_depth(self, depth, mask):
        d = depth[mask > 0]
        d = d[np.isfinite(d) & (d > self.min_depth) & (d < self.max_depth)]
        if d.size == 0:
            return None
        return float(np.median(d))

    def pixel_to_camera(self, u, v, d):
        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]
        return np.array([(u-cx)*d/fx,(v-cy)*d/fy, d])

    def to_base_frame(self, point_cam):   #Camera -> Link_6 -> base_link        

        p_link6 = (self.T_E_C_nom @ np.append(point_cam, 1.0))[:3]

        p = PointStamped()
        p.header.frame_id = 'Link_6'
        p.header.stamp = self.get_clock().now().to_msg()
        p.point.x, p.point.y, p.point.z = map(float, p_link6)

        transform = self.tf_buffer.lookup_transform('base_link','Link_6',rclpy.time.Time())
        out = tf2_geometry_msgs.do_transform_point(p, transform)
        return np.array([out.point.x, out.point.y, out.point.z])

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

    
    # Debug
  
    def draw_debug(self, img, contour, centroid, color, label):
        cv2.drawContours(img, [contour], -1, color, 2)
        c = (int(centroid[0]), int(centroid[1]))
        cv2.circle(img, c, 4, color, -1)
        cv2.putText(
            img, label, (c[0] - 30, c[1] - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
        )

    def publish_debug(self, img, header):
        msg = self.bridge.cv2_to_imgmsg(img, encoding='bgr8')
        msg.header = header
        self.debug_pub.publish(msg)

    # ------------------------------------------------------------------
    # Main callback
    # ------------------------------------------------------------------

    def image_depth(self, img_msg, depth_msg):

        if self.K is None:
            return

        bgr = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding='bgr8')
        depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='32FC1')

        debug_img = bgr.copy()
        red = self.red_mask(bgr)

        # ---------------- Hole ----------------
        hole_c, hole_ctr = self.detect_hole(red)

        if hole_c is None:
            self.get_logger().warn('Hole not detected (no red region found).')
        else:
            u, v = hole_ctr

            # small disc around the centroid: depth of what is seen
            # through the hole (table surface)
            disc = np.zeros(depth.shape, np.uint8)
            cv2.circle(disc, (int(u), int(v)), self.pixel_radius, 1, -1)
            d = self.mask_depth(depth, disc)

            self.draw_debug(debug_img, hole_c, hole_ctr, (0, 0, 255), 'HOLE')

            if d is None:
                self.get_logger().warn('No valid depth at hole centroid.')
            else:
                hole_base = self.to_base_frame(self.pixel_to_camera(u, v, d))
                if hole_base is not None:
                    self.publish_tf('base_link', 'perceived_hole', hole_base)
                    self.get_logger().info(f'HOLE in base_link = {hole_base}')

        # ---------------- Peg ----------------
        peg_c, peg_ctr = self.detect_peg(bgr, red)

        if peg_c is None:
            self.get_logger().warn('Peg not detected.')
        else:
            u, v = peg_ctr

            # median depth over the whole peg blob (top face)
            blob = np.zeros(depth.shape, np.uint8)
            cv2.drawContours(blob, [peg_c], -1, 1, -1)
            d = self.mask_depth(depth, blob)

            self.draw_debug(
                debug_img, peg_c, peg_ctr, (0, 255, 0), f'Peg'
            )

            if d is None:
                self.get_logger().warn('No valid depth on peg.')
            else:
                peg_base = self.to_base_frame(self.pixel_to_camera(u, v, d))
                if peg_base is not None:
                    # we measured the top face, move down to the peg center
                    peg_base[2] -= self.peg_top_to_center
                    self.publish_tf('base_link', 'perceived_cylinder', peg_base)
                    self.get_logger().info(f'PEG in base_link = {peg_base}')

        self.publish_debug(debug_img, img_msg.header)

def main():
    rclpy.init()
    node = GeometricPerceptionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()