"""Straight-span selection, skeleton geometry and ROS 2 node in one file.

Pure functions import without ROS. Pixel origin: top-left; x right, y down.
The tangent has a display sign only; it does not select travel direction.
"""
import heapq
import json
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Optional, Tuple
import cv2
import numpy as np

Point = Tuple[float, float]


@dataclass(frozen=True)
class LineConfig:
    threshold: int = 90
    min_area: int = 150
    max_area_fraction: float = 0.65
    skeleton_scale: float = 0.5
    thinning_max_iterations: int = 256
    tangent_half_length: float = 50.0
    max_fit_error: float = 2.0
    spur_length: float = 28.0
    min_path_length: float = 30.0
    junction_radius: float = 25.0
    branch_ratio_limit: float = 0.7
    branch_reference_length: float = 150.0

    def validate(self):
        if not all(math.isfinite(float(v)) for v in asdict(self).values()):
            raise ValueError('Parameters must be finite')
        if not 0 <= self.threshold <= 255:
            raise ValueError('threshold must be between 0 and 255')
        if self.min_area < 1 or not 0 < self.max_area_fraction <= 1:
            raise ValueError('Invalid component area limits')
        if self.skeleton_scale not in (0.5, 1.0):
            raise ValueError('skeleton_scale must be 0.5 or 1.0')
        if self.thinning_max_iterations < 1:
            raise ValueError('thinning_max_iterations must be positive')
        if self.tangent_half_length < 3 or self.max_fit_error <= 0:
            raise ValueError('Invalid local fitting settings')
        if self.spur_length < 0 or self.min_path_length <= 0 or self.junction_radius <= 0:
            raise ValueError('Invalid skeleton length settings')
        if not 0 < self.branch_ratio_limit <= 1 or self.branch_reference_length <= 0:
            raise ValueError('Invalid branch dominance settings')


@dataclass
class LineDetection:
    valid: bool = False
    reason: str = 'not detected'
    center: Point = (float('nan'), float('nan'))
    tangent: Point = (float('nan'), float('nan'))
    fit_error: float = float('nan')
    span: float = 0.0
    span_points: Optional[np.ndarray] = field(default=None, repr=False)
    main_path_length: float = 0.0
    junction_nearby: bool = False
    branch_ratios: tuple = ()
    path: Optional[np.ndarray] = field(default=None, repr=False)
    mask: Optional[np.ndarray] = field(default=None, repr=False)


def component_diameter(mask):
    """Exact farthest foreground pixel-center pair, using convex hull vertices."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0, None
    hull = cv2.convexHull(np.concatenate(contours)).reshape(-1, 2).astype(float)
    best, endpoints = -1.0, None
    for start in range(0, len(hull), 128):
        distances = np.sum((hull[start:start + 128, None] - hull[None]) ** 2, axis=2)
        i, j = np.unravel_index(np.argmax(distances), distances.shape)
        if distances[i, j] > best:
            best = float(distances[i, j])
            endpoints = np.array([hull[start + i], hull[j]])
    return math.sqrt(best), endpoints


def thinning(mask, max_iterations=256):
    """Vectorized two-pass Zhang-Suen thinning with background padding."""
    image = np.pad((mask != 0).astype(np.uint8), 1)
    for iteration in range(max_iterations):
        removed = 0
        for phase in (0, 1):
            center = image[1:-1, 1:-1]
            p2 = image[:-2, 1:-1]
            p3 = image[:-2, 2:]
            p4 = image[1:-1, 2:]
            p5 = image[2:, 2:]
            p6 = image[2:, 1:-1]
            p7 = image[2:, :-2]
            p8 = image[1:-1, :-2]
            p9 = image[:-2, :-2]
            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = ((p2 == 0) & (p3 != 0)).astype(np.uint8)
            for a, b in ((p3, p4), (p4, p5), (p5, p6), (p6, p7),
                         (p7, p8), (p8, p9), (p9, p2)):
                transitions += (a == 0) & (b != 0)
            remove = ((center != 0) & (neighbors >= 2) & (neighbors <= 6)
                      & (transitions == 1))
            if phase == 0:
                remove &= (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                remove &= (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            removed += int(np.count_nonzero(remove))
            center[remove] = 0
        if removed == 0:
            return image[1:-1, 1:-1] * 255, iteration + 1, True
    return image[1:-1, 1:-1] * 255, max_iterations, False


def make_graph(skeleton):
    ys, xs = np.nonzero(skeleton)
    coords = np.column_stack((xs, ys)).astype(np.float64)
    identifiers = np.full(skeleton.shape, -1, np.int32)
    identifiers[ys, xs] = np.arange(len(xs), dtype=np.int32)
    adjacency = [[] for _ in xs]
    height, width = skeleton.shape
    for node, (x, y) in enumerate(zip(xs, ys)):
        for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1)):
            xx, yy = x + dx, y + dy
            if not (0 <= xx < width and 0 <= yy < height):
                continue
            other = int(identifiers[yy, xx])
            if other < 0:
                continue
            # Avoid tiny triangular graph loops around an orthogonal corner.
            if dx and dy and (skeleton[y, xx] or skeleton[yy, x]):
                continue
            weight = math.sqrt(2) if dx and dy else 1.0
            adjacency[node].append((other, weight))
            adjacency[other].append((node, weight))
    return coords, adjacency


def graph_degrees(adjacency, alive):
    return np.array([
        sum(bool(alive[neighbor]) for neighbor, _ in edges) if alive[node] else 0
        for node, edges in enumerate(adjacency)
    ], dtype=np.int32)


def prune_short_spurs(coords, adjacency, shape, maximum_length=14.0):
    alive = np.ones(len(coords), dtype=bool)
    for _ in range(8):
        degree = graph_degrees(adjacency, alive)
        removed = set()
        for endpoint in np.flatnonzero(degree == 1):
            x, y = coords[endpoint]
            if x <= 1 or y <= 1 or x >= shape[1] - 2 or y >= shape[0] - 2:
                continue
            chain = [int(endpoint)]
            previous, current, length = -1, int(endpoint), 0.0
            while True:
                options = [(other, weight) for other, weight in adjacency[current]
                           if alive[other] and other != previous]
                if not options:
                    break
                other, weight = options[0]
                previous, current = current, other
                length += weight
                chain.append(current)
                if degree[current] != 2 or length > maximum_length:
                    break
            if degree[current] >= 3 and length <= maximum_length:
                removed.update(chain[:-1])
        if not removed:
            break
        alive[list(removed)] = False
    return alive


def dijkstra(start, adjacency, alive):
    distance = {int(start): 0.0}
    previous = {}
    queue = [(0.0, int(start))]
    while queue:
        current_distance, node = heapq.heappop(queue)
        if current_distance > distance[node]:
            continue
        for neighbor, weight in adjacency[node]:
            if not alive[neighbor]:
                continue
            candidate = current_distance + weight
            if candidate < distance.get(neighbor, float('inf')):
                distance[neighbor] = candidate
                previous[neighbor] = node
                heapq.heappush(queue, (candidate, neighbor))
    return distance, previous


def main_path(coords, adjacency, alive):
    """Two-sweep geodesic diameter: exact for a tree, heuristic for loops."""
    visited = set()
    best_path, best_length = [], 0.0
    for start in np.flatnonzero(alive):
        if int(start) in visited:
            continue
        distances, _ = dijkstra(int(start), adjacency, alive)
        visited.update(distances)
        if len(distances) < 6:
            continue
        first = max(distances, key=distances.get)
        distances, previous = dijkstra(first, adjacency, alive)
        last = max(distances, key=distances.get)
        length = distances[last]
        if length <= best_length:
            continue
        path = [last]
        while path[-1] != first:
            path.append(previous[path[-1]])
        best_path, best_length = path[::-1], length
    return best_path, best_length


def _skeleton_geometry(mask, config, reference_center):
    scale = config.skeleton_scale
    fit_half_length = config.tangent_half_length
    spur_length = config.spur_length
    junction_radius = config.junction_radius
    junction_policy = 'dominant'
    height, width = mask.shape
    working = cv2.resize(mask, None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_NEAREST)
    # Crop to the foreground bounding box to avoid thinning large empty areas.
    ys, xs = np.nonzero(working)
    result = {'candidate': False, 'valid': False, 'ambiguous': False,
              'reason': 'no skeleton', 'center': None, 'tangent': None,
              'skeleton': np.zeros_like(working), 'path': [], 'fit_error': None}
    if len(xs) < 6:
        return result
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    cropped, iterations, converged = thinning(working[y0:y1, x0:x1], config.thinning_max_iterations)
    skeleton = np.zeros_like(working)
    skeleton[y0:y1, x0:x1] = cropped
    result['skeleton'] = skeleton
    result['thinning_iterations'] = iterations
    if not converged:
        result['reason'] = 'thinning did not converge'
        return result
    coords, adjacency = make_graph(skeleton)
    alive = prune_short_spurs(coords, adjacency, working.shape, spur_length * scale)
    path_indices, length = main_path(coords, adjacency, alive)
    if len(path_indices) < 6 or length / scale < config.min_path_length:
        result['reason'] = 'main path is too short'
        return result
    points = coords[path_indices] / scale
    result['path'] = points
    camera_center = np.array(reference_center if reference_center is not None
                             else [(width - 1) / 2, (height - 1) / 2])
    closest = int(np.argmin(np.sum((points - camera_center) ** 2, axis=1)))
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    local = np.abs(arc - arc[closest]) <= fit_half_length
    fitting = points[local]
    if len(fitting) < 6:
        result['reason'] = 'insufficient local main-path points'
        return result
    tx, ty, px, py = cv2.fitLine(fitting.astype(np.float32), cv2.DIST_HUBER,
                                 0, 0.01, 0.01).reshape(-1)
    tangent = np.array([tx, ty], dtype=np.float64)
    tangent /= np.linalg.norm(tangent)
    if tangent[1] > 0 or (tangent[1] == 0 and tangent[0] < 0):
        tangent = -tangent
    normal = np.array([-tangent[1], tangent[0]])
    residual = (fitting - [px, py]) @ normal
    error = float(np.sqrt(np.mean(residual ** 2)))
    degree = graph_degrees(adjacency, alive)
    junction_indices = np.flatnonzero((degree >= 3) & alive)
    nearby = False
    if len(junction_indices):
        distance = np.linalg.norm(coords[junction_indices] / scale - points[closest], axis=1)
        nearby = bool(np.min(distance) < junction_radius)
    ambiguous = nearby
    branch_ratios = []
    if nearby and junction_policy == 'dominant':
        # Compare off-path reach against BOTH available main-path arms.
        # This keeps a balanced crossroads uncertain even if one diameter was
        # selected by an arbitrary tie break. Off-path cycles may rejoin the path.
        positions = {node: i for i, node in enumerate(path_indices)}
        ambiguous = False
        for node in junction_indices[distance < junction_radius]:
            node = int(node)
            if node not in positions:
                continue
            position = positions[node]
            main_reach = min(arc[position], arc[-1] - arc[position], config.branch_reference_length)
            off_path = alive.copy()
            off_path[path_indices] = False
            off_path[node] = True
            distances, _ = dijkstra(node, adjacency, off_path)
            side_reach = max(distances.values(), default=0.) / scale
            ratio = side_reach / max(main_reach, 1.)
            branch_ratios.append(float(ratio))
            if ratio >= config.branch_ratio_limit:
                ambiguous = True
    result.update(candidate=True, center=points[closest], tangent=tangent,
                  fit_error=error, ambiguous=ambiguous, junction_nearby=nearby,
                  branch_ratios=branch_ratios, main_path_length=length / scale)
    if error > config.max_fit_error:
        result['reason'] = 'main path is curved or irregular in fitting window'
    elif ambiguous:
        result['reason'] = 'junction nearby: route direction is ambiguous'
    else:
        result['valid'] = True
        result['reason'] = 'ok: dominant route through junction' if nearby else 'ok'
    return result


def detect_line(gray, config=None):
    """Rank eligible components by Euclidean span; skeletonize only the winner."""
    config = config or LineConfig()
    config.validate()
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError('Input must be a uint8 grayscale image')
    height, width = gray.shape
    if min(height, width) < 8:
        raise ValueError('Input image is too small')
    _, binary = cv2.threshold(gray, config.threshold, 255, cv2.THRESH_BINARY_INV)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    result = LineDetection(mask=np.zeros_like(gray))
    best_label, best_points, best_span = None, None, -1.0
    for label in range(1, count):
        x, y, w, h, area = map(int, stats[label])
        if not config.min_area <= area <= config.max_area_fraction * gray.size:
            continue
        mask = np.where(labels[y:y+h, x:x+w] == label, 255, 0).astype(np.uint8)
        span, points = component_diameter(mask)
        if span > best_span:
            best_label, best_span = label, span
            best_points = points + [x, y]
    if best_label is None:
        result.reason = 'no dark component within area limits'
        return result
    result.span = best_span
    result.span_points = best_points
    result.mask = np.where(labels == best_label, 255, 0).astype(np.uint8)
    x, y, w, h, _ = map(int, stats[best_label])
    # Same global half-resolution sampling grid as the video experiment.
    x0, y0 = max(0, x - 4) // 2 * 2, max(0, y - 4) // 2 * 2
    x1, y1 = min(width, (x + w + 5) // 2 * 2), min(height, (y + h + 5) // 2 * 2)
    crop = result.mask[y0:y1, x0:x1]
    geometry = _skeleton_geometry(crop, config,
        ((width - 1) / 2 - x0, (height - 1) / 2 - y0))
    result.valid = bool(geometry['valid'])
    result.reason = geometry['reason']
    result.main_path_length = float(geometry.get('main_path_length', 0.0))
    result.junction_nearby = bool(geometry.get('junction_nearby', False))
    result.branch_ratios = tuple(geometry.get('branch_ratios', []))
    if geometry['fit_error'] is not None:
        result.fit_error = float(geometry['fit_error'])
    if len(geometry['path']):
        result.path = np.asarray(geometry['path']) + [x0, y0]
    if geometry['candidate']:
        # Do not modify center in place: it aliases a row of the local path.
        result.center = tuple(float(v) for v in geometry['center'] + [x0, y0])
        result.tangent = tuple(float(v) for v in geometry['tangent'])
    return result


def draw_debug(frame, detection):
    """Render candidates even if invalid; published control geometry remains null."""
    canvas = frame.copy()
    height, width = frame.shape[:2]
    point = lambda p: tuple(int(round(v)) for v in p)
    cv2.drawMarker(canvas, point(((width - 1) / 2, (height - 1) / 2)),
                   (255, 255, 255), cv2.MARKER_CROSS, 18, 2)
    if detection.span_points is not None:
        a, b = (point(p) for p in detection.span_points)
        cv2.line(canvas, a, b, (255, 0, 255), 1, cv2.LINE_AA)
        cv2.circle(canvas, a, 3, (255, 0, 255), -1)
        cv2.circle(canvas, b, 3, (255, 0, 255), -1)
    if detection.path is not None:
        cv2.polylines(canvas, [np.rint(detection.path).astype(np.int32)],
                      False, (255, 255, 0), 1, cv2.LINE_AA)
    color = (0, 255, 0) if detection.valid else (0, 190, 255)
    if all(math.isfinite(v) for v in (*detection.center, *detection.tangent)):
        center = point(detection.center)
        tip = point(np.asarray(detection.center) + 60 * np.asarray(detection.tangent))
        cv2.circle(canvas, center, 5, color, -1)
        cv2.arrowedLine(canvas, center, tip, color, 2, tipLength=0.2)
    lines = [f'{"VALID" if detection.valid else "INVALID"}: {detection.reason}',
             f'span={detection.span:.1f}px path={detection.main_path_length:.1f}px fit={detection.fit_error:.2f}px']
    for i, text in enumerate(lines):
        position = (10, 25 + 24 * i)
        cv2.putText(canvas, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    color, 1, cv2.LINE_AA)
    return canvas


def encode_observation(header, width, height, detection):
    """Encode named fields as strict JSON using the existing std_msgs/String."""
    valid = bool(detection is not None and detection.valid)
    payload = {
        'header': {
            'stamp': {'sec': int(header.stamp.sec), 'nanosec': int(header.stamp.nanosec)},
            'frame_id': header.frame_id,
        },
        'valid': valid,
        'center_x': detection.center[0] if valid else None,
        'center_y': detection.center[1] if valid else None,
        'tangent_x': detection.tangent[0] if valid else None,
        'tangent_y': detection.tangent[1] if valid else None,
        'image_width': int(width),
        'image_height': int(height),
    }
    return json.dumps(payload, allow_nan=False, separators=(',', ':'))


def create_ros_node():
    """Load ROS dependencies and construct the subscriber/publisher node."""
    from cv_bridge import CvBridge
    from rcl_interfaces.msg import ParameterDescriptor
    from rclpy.node import Node
    from rclpy.qos import (
        DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy,
    )
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    class LineNode(Node):
        def __init__(self):
            super().__init__('line_node')
            # LineConfig is the single source of algorithm defaults.
            defaults = asdict(LineConfig())
            defaults['publish_debug'] = False
            parameters = {}
            for name, default in defaults.items():
                parameters[name] = self.declare_parameter(
                    name, default, ParameterDescriptor(read_only=True)
                ).value
            self.publish_debug = parameters.pop('publish_debug')
            self.config = LineConfig(**parameters)
            self.config.validate()
            # Limit this process's OpenCV parallelism; detector runs independently.
            cv2.setNumThreads(1)
            self.bridge = CvBridge()
            sensor_qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST, depth=1,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                durability=DurabilityPolicy.VOLATILE,
            )
            self.observation_publisher = self.create_publisher(
                String, '/vision/line', 1
            )
            self.debug_publisher = None
            self.mask_publisher = None
            if self.publish_debug:
                self.debug_publisher = self.create_publisher(
                    Image, '/vision/line_debug', sensor_qos
                )
                self.mask_publisher = self.create_publisher(
                    Image, '/vision/line_mask', sensor_qos
                )
            self.subscription = self.create_subscription(
                Image, '/camera/image_raw', self.on_image, sensor_qos
            )
            self.stats_start = time.perf_counter()
            self.frames = 0
            self.valid_frames = 0
            self.processing_seconds = 0.0
            self.last_reason = 'waiting for image'
            self.get_logger().info(
                'Listening on /camera/image_raw; publishing /vision/line; '
                'origin=top-left, x=right, y=down, units=pixels'
            )
            self.get_logger().info(
                f'threshold={self.config.threshold}, '
                f'tangent_half_length={self.config.tangent_half_length:.1f} px, '
                f'selection=straight_span, skeleton_scale={self.config.skeleton_scale}, '
                f'debug={self.publish_debug}'
            )

        def on_image(self, image):
            started = time.perf_counter()
            frame = None
            detection = None
            try:
                frame = self.bridge.imgmsg_to_cv2(image, desired_encoding='bgr8')
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                detection = detect_line(gray, self.config)
                self.last_reason = detection.reason
            except Exception as exc:
                # Publish a fresh invalid observation rather than reuse old geometry.
                self.last_reason = f'image processing error: {exc}'

            observation = String(data=encode_observation(
                image.header, image.width, image.height, detection
            ))
            self.observation_publisher.publish(observation)
            if self.publish_debug and frame is not None and detection is not None:
                self.publish_debug_images(frame, detection, image.header)
            self.frames += 1
            self.valid_frames += int(detection is not None and detection.valid)
            self.processing_seconds += time.perf_counter() - started
            elapsed = time.perf_counter() - self.stats_start
            if elapsed >= 5.0:
                self.get_logger().info(
                    f'Processed FPS={self.frames / elapsed:.2f}, '
                    f'valid={self.valid_frames}/{self.frames}, '
                    f'mean callback={1000 * self.processing_seconds / self.frames:.2f} ms, '
                    f'last={self.last_reason}'
                )
                self.frames = 0
                self.valid_frames = 0
                self.processing_seconds = 0.0
                self.stats_start = time.perf_counter()

        def publish_debug_images(self, frame, detection, header):
            if self.mask_publisher.get_subscription_count() > 0:
                message = self.bridge.cv2_to_imgmsg(detection.mask, encoding='mono8')
                message.header = header
                self.mask_publisher.publish(message)
            if self.debug_publisher.get_subscription_count() == 0:
                return
            canvas = draw_debug(frame, detection)
            message = self.bridge.cv2_to_imgmsg(canvas, encoding='bgr8')
            message.header = header
            self.debug_publisher.publish(message)

    return LineNode()


def main(args=None):
    import rclpy
    from rclpy.executors import ExternalShutdownException

    rclpy.init(args=args)
    node = None
    failed = False
    try:
        node = create_ros_node()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception as exc:
        failed = True
        if node is not None:
            node.get_logger().error(str(exc))
        else:
            print(f'Line node initialization failed: {exc}')
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
