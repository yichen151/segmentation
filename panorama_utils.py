import os
import numpy as np
import cv2


def equirectangular_to_perspective(panorama, yaw, pitch, roll, fov, width, height):
    """
    Extract a perspective view from an equirectangular panorama.
    
    Args:
        panorama: numpy array (H, W, 3), BGR, equirectangular projection
        yaw: horizontal angle in degrees (positive = right)
        pitch: vertical angle in degrees (positive = up)
        roll: rotation angle in degrees
        fov: field of view in degrees
        width: output perspective width
        height: output perspective height
    
    Returns:
        perspective: numpy array (height, width, 3)
    """
    yaw_rad = np.radians(yaw)
    pitch_rad = np.radians(pitch)
    roll_rad = np.radians(roll)
    fov_rad = np.radians(fov)
    
    f = width / (2.0 * np.tan(fov_rad / 2.0))
    
    u = np.arange(width, dtype=np.float64)
    v = np.arange(height, dtype=np.float64)
    u, v = np.meshgrid(u, v)
    
    x = u - width / 2.0
    y = height / 2.0 - v
    z = np.full_like(x, f)
    
    norm = np.sqrt(x**2 + y**2 + z**2)
    x /= norm
    y /= norm
    z /= norm
    
    # Forward rotation: pitch around X
    cp, sp = np.cos(-pitch_rad), np.sin(-pitch_rad)
    yp = y * cp - z * sp
    zp = y * sp + z * cp
    xp = x
    
    # Forward rotation: yaw around Y
    cy, sy = np.cos(yaw_rad), np.sin(yaw_rad)
    xw = xp * cy + zp * sy
    zw = -xp * sy + zp * cy
    yw = yp
    
    # Forward rotation: roll around Z
    cr, sr = np.cos(roll_rad), np.sin(roll_rad)
    xf = xw * cr - yw * sr
    yf = xw * sr + yw * cr
    zf = zw
    
    theta = np.arctan2(xf, zf)
    phi = np.arcsin(np.clip(yf, -1.0, 1.0))
    
    h, w = panorama.shape[:2]
    px = (theta / (2.0 * np.pi) + 0.5) * w
    py = (0.5 - phi / np.pi) * h
    
    map_x = px.astype(np.float32)
    map_y = py.astype(np.float32)
    perspective = cv2.remap(panorama, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    return perspective


def perspective_to_equirectangular(perspective, panorama, yaw, pitch, roll, fov, blend_mode="overwrite"):
    """
    Paste a perspective view back onto an equirectangular panorama.
    
    Args:
        perspective: perspective image (H, W, 3)
        panorama: target panorama to paste onto (H, W, 3)
        yaw, pitch, roll, fov: same camera params used to extract
        blend_mode: "overwrite" for direct paste, "feather" for feathered edges
    
    Returns:
        result: panorama with perspective pasted (H, W, 3)
    """
    result = panorama.copy().astype(np.float64)
    height, width = perspective.shape[:2]
    
    yaw_rad = np.radians(yaw)
    pitch_rad = np.radians(pitch)
    roll_rad = np.radians(roll)
    fov_rad = np.radians(fov)
    
    f = width / (2.0 * np.tan(fov_rad / 2.0))
    
    u = np.arange(width, dtype=np.float64)
    v = np.arange(height, dtype=np.float64)
    u, v = np.meshgrid(u, v)
    
    x = u - width / 2.0
    y = height / 2.0 - v
    z = np.full_like(x, f)
    
    norm = np.sqrt(x**2 + y**2 + z**2)
    x /= norm
    y /= norm
    z /= norm
    
    # Forward rotation: pitch around X
    cp, sp = np.cos(-pitch_rad), np.sin(-pitch_rad)
    yp = y * cp - z * sp
    zp = y * sp + z * cp
    xp = x
    
    # Forward rotation: yaw around Y
    cy, sy = np.cos(yaw_rad), np.sin(yaw_rad)
    xw = xp * cy + zp * sy
    zw = -xp * sy + zp * cy
    yw = yp
    
    # Forward rotation: roll around Z
    cr, sr = np.cos(roll_rad), np.sin(roll_rad)
    x_final = xw * cr - yw * sr
    y_final = xw * sr + yw * cr
    z_final = zw
    
    theta = np.arctan2(x_final, z_final)
    phi = np.arcsin(np.clip(y_final, -1.0, 1.0))
    
    h, w = panorama.shape[:2]
    px = (theta / (2.0 * np.pi) + 0.5) * w
    py = (0.5 - phi / np.pi) * h
    
    # Alpha mask
    if blend_mode == "feather":
        feather = max(10, min(width, height) // 20)
        alpha = np.ones((height, width), dtype=np.float64)
        for i in range(feather):
            val = (i + 1) / feather
            if i < width:
                alpha[:, i] = np.minimum(alpha[:, i], val)
                alpha[:, width - 1 - i] = np.minimum(alpha[:, width - 1 - i], val)
            if i < height:
                alpha[i, :] = np.minimum(alpha[i, :], val)
                alpha[height - 1 - i, :] = np.minimum(alpha[height - 1 - i, :], val)
    else:
        alpha = np.ones((height, width), dtype=np.float64)
    
    # Sample from panorama
    map_x = px.astype(np.float32)
    map_y = py.astype(np.float32)
    sampled = cv2.remap(panorama, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    
    # Blend
    alpha3 = np.stack([alpha] * 3, axis=-1)
    result_sampled = sampled.astype(np.float64)
    result = result * (1 - alpha3) + result_sampled * alpha3
    
    return np.clip(result, 0, 255).astype(np.uint8)


def rect_to_params(panorama_shape, rect):
    """
    Estimate camera parameters from a rectangle in equirectangular image.
    
    Args:
        panorama_shape: (height, width, channels)
        rect: (x, y, w, h) in pixel coordinates
    
    Returns:
        (yaw, pitch, fov) in degrees
    """
    x, y, w, h = rect
    pan_h, pan_w = panorama_shape[:2]
    
    cx = x + w / 2.0
    cy = y + h / 2.0
    
    theta = (cx / pan_w) * 2.0 * np.pi - np.pi
    phi = (0.5 - cy / pan_h) * np.pi
    
    yaw = np.degrees(theta)
    pitch = np.degrees(phi)
    
    fov = (w / pan_w) * 360.0
    fov = float(np.clip(fov, 30, 180))
    
    return float(yaw), float(pitch), fov


def params_to_rect(panorama_shape, yaw, pitch, roll, fov, width, height, num_samples=30):
    """
    Compute the bounding polygon of a perspective view in equirectangular coordinates.
    
    Args:
        panorama_shape: (H, W, channels) of the panorama
        yaw, pitch, roll, fov: camera parameters in degrees
        width, height: perspective image dimensions
        num_samples: number of sample points along each edge
    
    Returns:
        list of (x, y) tuples in panorama pixel coordinates representing the polygon
    """
    pan_h, pan_w = panorama_shape[:2]
    
    yaw_rad = np.radians(yaw)
    pitch_rad = np.radians(pitch)
    roll_rad = np.radians(roll)
    fov_rad = np.radians(fov)
    
    f = width / (2.0 * np.tan(fov_rad / 2.0))
    
    edge_points = []
    
    # Top edge (v=0)
    for i in range(num_samples):
        u = i / (num_samples - 1) * width
        edge_points.append((u, 0))
    
    # Right edge (u=width-1)
    for i in range(1, num_samples):
        v = i / (num_samples - 1) * height
        edge_points.append((width - 1, v))
    
    # Bottom edge (v=height-1)
    for i in range(num_samples - 2, -1, -1):
        u = i / (num_samples - 1) * width
        edge_points.append((u, height - 1))
    
    # Left edge (u=0)
    for i in range(num_samples - 2, 0, -1):
        v = i / (num_samples - 1) * height
        edge_points.append((0, v))
    
    polygon = []
    for u, v in edge_points:
        x = u - width / 2.0
        y = height / 2.0 - v
        z = f
        
        norm = np.sqrt(x**2 + y**2 + z**2)
        x /= norm
        y /= norm
        z /= norm
        
        cp, sp = np.cos(-pitch_rad), np.sin(-pitch_rad)
        yp = y * cp - z * sp
        zp = y * sp + z * cp
        xp = x
        
        cy, sy = np.cos(yaw_rad), np.sin(yaw_rad)
        xw = xp * cy + zp * sy
        zw = -xp * sy + zp * cy
        yw = yp
        
        cr, sr = np.cos(roll_rad), np.sin(roll_rad)
        xf = xw * cr - yw * sr
        yf = xw * sr + yw * cr
        zf = zw
        
        theta = np.arctan2(xf, zf)
        phi = np.arcsin(np.clip(yf, -1.0, 1.0))
        
        px = (theta / (2.0 * np.pi) + 0.5) * pan_w
        py = (0.5 - phi / np.pi) * pan_h
        
        polygon.append((px, py))
    
    return polygon


# ============================================================
# New functions for bounding box to perspective extraction
# ============================================================

def bbox_corners_to_spherical(bbox_xyxy, image_width, image_height):
    """
    Convert bounding box corners to spherical coordinates.
    
    Args:
        bbox_xyxy: [x1, y1, x2, y2] pixel coordinates in ERP
        image_width: panorama width
        image_height: panorama height
    
    Returns:
        list of (theta, phi) tuples in radians (top-left, top-right, bottom-right, bottom-left)
    """
    x1, y1, x2, y2 = bbox_xyxy
    
    corners = [
        (x1, y1),  # top-left
        (x2, y1),  # top-right
        (x2, y2),  # bottom-right
        (x1, y2),  # bottom-left
    ]
    
    result = []
    for x, y in corners:
        theta = (x / image_width) * 2.0 * np.pi - np.pi
        phi = np.pi / 2.0 - (y / image_height) * np.pi
        result.append((theta, phi))
    
    return result


def camera_corners_to_spherical(yaw, pitch, roll, fov, width, height):
    """
    Project perspective view corners to spherical coordinates.
    
    Args:
        yaw, pitch, roll, fov: camera parameters in degrees
        width, height: perspective image dimensions
    
    Returns:
        list of (theta, phi) tuples in radians (top-left, top-right, bottom-right, bottom-left)
    """
    yaw_rad = np.radians(yaw)
    pitch_rad = np.radians(pitch)
    roll_rad = np.radians(roll)
    fov_rad = np.radians(fov)
    
    f = width / (2.0 * np.tan(fov_rad / 2.0))
    
    # 4 corners of perspective image: (u, v)
    corners = [
        (0, 0),           # top-left
        (width - 1, 0),   # top-right
        (width - 1, height - 1),  # bottom-right
        (0, height - 1),  # bottom-left
    ]
    
    result = []
    for u, v in corners:
        # Camera frame coordinates
        x = u - width / 2.0
        y = height / 2.0 - v
        z = f
        
        # Normalize
        norm = np.sqrt(x**2 + y**2 + z**2)
        x /= norm
        y /= norm
        z /= norm
        
        # Forward rotation: pitch around X (negate pitch for convention)
        cp, sp = np.cos(-pitch_rad), np.sin(-pitch_rad)
        yp = y * cp - z * sp
        zp = y * sp + z * cp
        xp = x
        
        # Forward rotation: yaw around Y
        cy, sy = np.cos(yaw_rad), np.sin(yaw_rad)
        xw = xp * cy + zp * sy
        zw = -xp * sy + zp * cy
        yw = yp
        
        # Forward rotation: roll around Z
        cr, sr = np.cos(roll_rad), np.sin(roll_rad)
        xf = xw * cr - yw * sr
        yf = xw * sr + yw * cr
        zf = zw
        
        # Convert to spherical
        theta = np.arctan2(xf, zf)
        phi = np.arcsin(np.clip(yf, -1.0, 1.0))
        
        result.append((theta, phi))
    
    return result


def spherical_distance(p1, p2):
    """
    Compute great-circle distance between two points on a sphere.
    
    Args:
        p1, p2: (theta, phi) tuples in radians
    
    Returns:
        distance in radians
    """
    theta1, phi1 = p1
    theta2, phi2 = p2
    
    # Haversine-like formula using arccos
    cos_dist = (np.sin(phi1) * np.sin(phi2) + 
                np.cos(phi1) * np.cos(phi2) * np.cos(theta1 - theta2))
    
    # Clamp to handle numerical errors
    cos_dist = np.clip(cos_dist, -1.0, 1.0)
    
    return np.arccos(cos_dist)


def fit_camera_to_bbox(panorama_shape, bbox_xyxy, target_width=800, target_height=600):
    """
    Find camera parameters to extract a perspective view covering the bounding box.
    
    Simple strategy: use bbox center for yaw/pitch, roll=0, 
    and expand FOV by 30° (minimum 90°).
    
    Args:
        panorama_shape: (H, W, channels) of the panorama
        bbox_xyxy: [x1, y1, x2, y2] pixel coordinates
        target_width: output perspective width
        target_height: output perspective height
    
    Returns:
        CameraParams with yaw, pitch, roll, fov
    """
    from camera_params import CameraParams
    
    pan_h, pan_w = panorama_shape[:2]
    
    # Calculate bbox dimensions
    x1, y1, x2, y2 = bbox_xyxy
    bbox_w = x2 - x1
    bbox_h = y2 - y1
    
    # Calculate center point
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    
    # Convert center to yaw and pitch
    theta = (cx / pan_w) * 2.0 * np.pi - np.pi
    phi = np.pi / 2.0 - (cy / pan_h) * np.pi
    
    yaw = float(np.degrees(theta))
    pitch = float(np.degrees(phi))
    
    # Roll is 0 for axis-aligned bounding boxes from SAM3
    roll = 0.0
    
    # Estimate base FOV from bbox width
    base_fov = (bbox_w / pan_w) * 360.0
    
    # Expand FOV: add 30°, minimum 90°
    fov = max(base_fov + 30.0, 90.0)
    
    # Clamp to reasonable range
    fov = float(np.clip(fov, 30, 170))
    
    return CameraParams(
        yaw=yaw,
        pitch=pitch,
        roll=roll,
        fov=fov,
        width=target_width,
        height=target_height
    )

# ============================================================
# New functions for panorama rotation
# ============================================================

def rotate_panorama(panorama, yaw=0.0, pitch=0.0, roll=0.0):
    """
    Rotate an equirectangular panorama by given angles.
    
    Args:
        panorama: numpy array (H, W, 3), BGR, equirectangular projection
        yaw: rotation around vertical axis in degrees (positive = right)
        pitch: rotation around horizontal axis in degrees (positive = up)
        roll: rotation around viewing axis in degrees (positive = clockwise)
    
    Returns:
        rotated: numpy array (H, W, 3), rotated panorama
    """
    h, w = panorama.shape[:2]
    
    # Special case: pure yaw rotation (most common, optimized)
    if abs(pitch) < 0.001 and abs(roll) < 0.001:
        # For pure yaw rotation, just shift pixels horizontally
        yaw_pixels = int(round(yaw / 360.0 * w))
        rotated = np.roll(panorama, yaw_pixels, axis=1)
        return rotated
    
    # General case: use spherical coordinate transformation
    yaw_rad = np.radians(yaw)
    pitch_rad = np.radians(pitch)
    roll_rad = np.radians(roll)
    
    # Create coordinate grids for output image
    u = np.arange(w, dtype=np.float64)
    v = np.arange(h, dtype=np.float64)
    u, v = np.meshgrid(u, v)
    
    # Convert pixel coordinates to spherical coordinates
    theta = (u / w) * 2.0 * np.pi - np.pi  # longitude [-pi, pi]
    phi = np.pi / 2.0 - (v / h) * np.pi      # latitude [pi/2, -pi/2]
    
    # Convert spherical to Cartesian coordinates on unit sphere
    x = np.cos(phi) * np.cos(theta)
    y = np.cos(phi) * np.sin(theta)
    z = np.sin(phi)
    
    # Apply rotation: yaw (Y) -> pitch (X) -> roll (Z)
    
    # Step 1: Yaw rotation around Y axis
    cy, sy = np.cos(yaw_rad), np.sin(yaw_rad)
    x1 = x * cy + z * sy
    y1 = y
    z1 = -x * sy + z * cy
    
    # Step 2: Pitch rotation around X axis
    cp, sp = np.cos(pitch_rad), np.sin(pitch_rad)
    x2 = x1
    y2 = y1 * cp - z1 * sp
    z2 = y1 * sp + z1 * cp
    
    # Step 3: Roll rotation around Z axis
    cr, sr = np.cos(roll_rad), np.sin(roll_rad)
    x3 = x2 * cr - y2 * sr
    y3 = x2 * sr + y2 * cr
    z3 = z2
    
    # Convert back to spherical coordinates
    theta_new = np.arctan2(y3, x3)
    phi_new = np.arcsin(np.clip(z3, -1.0, 1.0))
    
    # Convert spherical to pixel coordinates
    px = (theta_new / (2.0 * np.pi) + 0.5) * w
    py = (0.5 - phi_new / np.pi) * h
    
    # Remap with wrapping for longitude
    map_x = px.astype(np.float32)
    map_y = py.astype(np.float32)
    rotated = cv2.remap(panorama, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    
    return rotated

def rotate_detection_boxes(detections, yaw=0.0, pitch=0.0, roll=0.0, image_size=None):
    """
    Rotate detection bounding boxes along with the panorama.
    
    Args:
        detections: list of detection dicts with bbox_xyxy, center_spherical, etc.
        yaw, pitch, roll: rotation angles in degrees (same as rotate_panorama)
        image_size: (width, height) of the original panorama. If None, extracted from detections.
    
    Returns:
        rotated_detections: list of rotated detection dicts
    """
    import math
    
    if image_size is None:
        # Try to extract from first detection's panorama_path
        raise ValueError("image_size must be provided")
    
    image_width, image_height = image_size
    
    # Convert rotation angles to radians
    yaw_rad = math.radians(yaw)
    pitch_rad = math.radians(pitch)
    roll_rad = math.radians(roll)
    
    rotated_detections = []
    
    for det in detections:
        # Get bounding box corners
        x1, y1, x2, y2 = det['bbox_xyxy']
        corners = [
            (x1, y1),  # top-left
            (x2, y1),  # top-right
            (x2, y2),  # bottom-right
            (x1, y2),  # bottom-left
        ]
        
        # Convert corners to spherical coordinates
        spherical_corners = []
        for x, y in corners:
            theta = (x / image_width) * 2.0 * math.pi - math.pi
            phi = math.pi / 2.0 - (y / image_height) * math.pi
            spherical_corners.append((theta, phi))
        
        # Apply rotation to each corner
        rotated_corners = []
        for theta, phi in spherical_corners:
            # Convert to Cartesian
            x = math.cos(phi) * math.cos(theta)
            y = math.cos(phi) * math.sin(theta)
            z = math.sin(phi)
            
            # Apply inverse rotation (opposite to panorama rotation)
            # When panorama rotates by (yaw, pitch, roll), 
            # detection boxes should rotate by (-yaw, -pitch, -roll)
            # Step 1: Inverse roll around Z (use positive angle)
            cr, sr = math.cos(roll_rad), math.sin(roll_rad)
            x1 = x * cr - y * sr
            y1 = x * sr + y * cr
            z1 = z
            
            # Step 2: Inverse pitch around X (use positive angle)
            cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
            x2 = x1
            y2 = y1 * cp - z1 * sp
            z2 = y1 * sp + z1 * cp
            
            # Step 3: Inverse yaw around Y (use positive angle)
            cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
            x3 = x2 * cy + z2 * sy
            y3 = y2
            z3 = -x2 * sy + z2 * cy
            
            # Convert back to spherical
            theta_new = math.atan2(y3, x3)
            phi_new = math.asin(max(-1.0, min(1.0, z3)))
            
            rotated_corners.append((theta_new, phi_new))
        
        # Convert rotated spherical corners back to pixel coordinates
        rotated_pixels = []
        for theta, phi in rotated_corners:
            px = (theta / (2.0 * math.pi) + 0.5) * image_width
            py = (0.5 - phi / math.pi) * image_height
            rotated_pixels.append((px, py))
        
        # Check if bounding box crosses the ±180° longitude boundary
        thetas = [c[0] for c in rotated_corners]
        theta_span = max(thetas) - min(thetas)
        
        if theta_span > math.pi:
            # Bounding box crosses the boundary - split into two
            # Sort by theta
            sorted_corners = sorted(zip(rotated_pixels, thetas), key=lambda x: x[1])
            
            # First part: from smallest theta to 180°
            part1_pixels = []
            for (px, py_coord), theta in sorted_corners:
                if theta <= 0:
                    part1_pixels.append((px + image_width, py_coord))
                else:
                    part1_pixels.append((px, py))
            
            # Second part: from -180° to largest theta
            part2_pixels = []
            for (px, py_coord), theta in sorted_corners:
                if theta >= 0:
                    part2_pixels.append((px - image_width, py_coord))
                else:
                    part2_pixels.append((px, py))
            
            # Create two bounding boxes
            for part_pixels in [part1_pixels, part2_pixels]:
                if not part_pixels:
                    continue
                xs = [p[0] for p in part_pixels]
                ys = [p[1] for p in part_pixels]
                new_x1 = max(0, min(xs))
                new_y1 = max(0, min(ys))
                new_x2 = min(image_width - 1, max(xs))
                new_y2 = min(image_height - 1, max(ys))
                
                # Skip if box is too small
                if new_x2 - new_x1 < 1 or new_y2 - new_y1 < 1:
                    continue
                
                rotated_det = det.copy()
                rotated_det['bbox_xyxy'] = [new_x1, new_y1, new_x2, new_y2]
                
                # Update center spherical coordinates
                center_x = (new_x1 + new_x2) / 2.0
                center_y = (new_y1 + new_y2) / 2.0
                theta_center = (center_x / image_width) * 2.0 * math.pi - math.pi
                phi_center = math.pi / 2.0 - (center_y / image_height) * math.pi
                rotated_det['center_spherical'] = [math.degrees(theta_center), math.degrees(phi_center)]
                
                rotated_detections.append(rotated_det)
        else:
            # Normal case - single bounding box
            xs = [p[0] for p in rotated_pixels]
            ys = [p[1] for p in rotated_pixels]
            new_x1 = max(0, min(xs))
            new_y1 = max(0, min(ys))
            new_x2 = min(image_width - 1, max(xs))
            new_y2 = min(image_height - 1, max(ys))
            
            # Skip if box is too small
            if new_x2 - new_x1 < 1 or new_y2 - new_y1 < 1:
                continue
            
            rotated_det = det.copy()
            rotated_det['bbox_xyxy'] = [new_x1, new_y1, new_x2, new_y2]
            
            # Update center spherical coordinates
            center_x = (new_x1 + new_x2) / 2.0
            center_y = (new_y1 + new_y2) / 2.0
            theta_center = (center_x / image_width) * 2.0 * math.pi - math.pi
            phi_center = math.pi / 2.0 - (center_y / image_height) * math.pi
            rotated_det['center_spherical'] = [math.degrees(theta_center), math.degrees(phi_center)]
            
            rotated_detections.append(rotated_det)
    
    return rotated_detections


def rotate_mask(mask, yaw=0.0, pitch=0.0, roll=0.0):
    """
    Rotate a binary mask by given angles using nearest neighbor interpolation.
    Uses the same spherical coordinate mapping as rotate_panorama.
    
    Args:
        mask: numpy array (H, W), binary mask (0 or 255)
        yaw: rotation around vertical axis in degrees (positive = right)
        pitch: rotation around horizontal axis in degrees (positive = up)
        roll: rotation around viewing axis in degrees (positive = clockwise)
    
    Returns:
        rotated_mask: numpy array (H, W), rotated binary mask
    """
    h, w = mask.shape[:2]
    
    # Special case: pure yaw rotation (optimized)
    if abs(pitch) < 0.001 and abs(roll) < 0.001:
        # For pure yaw rotation, just shift pixels horizontally
        yaw_pixels = int(round(yaw / 360.0 * w))
        rotated_mask = np.roll(mask, yaw_pixels, axis=1)
        return rotated_mask
    
    # General case: use spherical coordinate transformation
    yaw_rad = np.radians(yaw)
    pitch_rad = np.radians(pitch)
    roll_rad = np.radians(roll)
    
    u = np.arange(w, dtype=np.float64)
    v = np.arange(h, dtype=np.float64)
    u, v = np.meshgrid(u, v)
    
    theta = (u / w) * 2.0 * np.pi - np.pi
    phi = np.pi / 2.0 - (v / h) * np.pi
    
    x = np.cos(phi) * np.cos(theta)
    y = np.cos(phi) * np.sin(theta)
    z = np.sin(phi)
    
    # Apply rotation: yaw (Y) -> pitch (X) -> roll (Z)
    
    # Step 1: Yaw rotation around Y axis
    cy, sy = np.cos(yaw_rad), np.sin(yaw_rad)
    x1 = x * cy + z * sy
    y1 = y
    z1 = -x * sy + z * cy
    
    # Step 2: Pitch rotation around X axis
    cp, sp = np.cos(pitch_rad), np.sin(pitch_rad)
    x2 = x1
    y2 = y1 * cp - z1 * sp
    z2 = y1 * sp + z1 * cp
    
    # Step 3: Roll rotation around Z axis
    cr, sr = np.cos(roll_rad), np.sin(roll_rad)
    x3 = x2 * cr - y2 * sr
    y3 = x2 * sr + y2 * cr
    z3 = z2
    
    theta_new = np.arctan2(y3, x3)
    phi_new = np.arcsin(np.clip(z3, -1.0, 1.0))
    
    px = (theta_new / (2.0 * np.pi) + 0.5) * w
    py = (0.5 - phi_new / np.pi) * h
    
    map_x = px.astype(np.float32)
    map_y = py.astype(np.float32)
    rotated_mask = cv2.remap(mask, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP)
    
    return rotated_mask

def regenerate_bbox_from_mask(mask, original_detection, image_size):
    """
    Regenerate bounding box from a rotated mask.
    If the mask splits across the panorama boundary, produces multiple detections
    sharing the same group_id.
    """
    mask_binary = (mask > 127).astype(np.uint8)
    contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return []
    
    detections = []
    width, height = image_size
    
    for i, contour in enumerate(contours):
        x, y, w, h = cv2.boundingRect(contour)
        if w < 2 or h < 2:
            continue
        
        new_det = original_detection.copy()
        new_det["bbox_xyxy"] = [float(x), float(y), float(x + w), float(y + h)]
        
        center_x = (2 * x + w) / 2.0
        center_y = (2 * y + h) / 2.0
        theta_center = (center_x / width) * 2.0 * np.pi - np.pi
        phi_center = np.pi / 2.0 - (center_y / height) * np.pi
        new_det["center_spherical"] = [np.degrees(theta_center), np.degrees(phi_center)]
        
        if len(contours) > 1:
            new_det["split_index"] = i
            new_det["split_total"] = len(contours)
        
        detections.append(new_det)
    
    return detections


def compute_iou_mask(mask1, mask2):
    """
    Compute IoU between two binary masks.
    """
    m1 = (mask1 > 127).astype(np.uint8)
    m2 = (mask2 > 127).astype(np.uint8)
    intersection = np.logical_and(m1, m2).sum()
    union = np.logical_or(m1, m2).sum()
    if union == 0:
        return 0.0
    return float(intersection) / float(union)


def draw_detections_with_masks(image, detections, masks=None, alpha=0.3, draw_boxes=True):
    """
    Draw detection boxes and semi-transparent masks on image.
    
    Args:
        image: numpy array (H, W, 3), BGR image
        detections: list of detection dicts with bbox_xyxy, category, confidence, id
        masks: list of binary masks (0 or 255), same length as detections
        alpha: mask transparency (0=transparent, 1=opaque)
        draw_boxes: whether to draw bounding boxes (False for mask-only mode)
    
    Returns:
        vis: numpy array (H, W, 3), visualization image
    """
    vis = image.copy()
    
    # Color palette for different objects (pastel colors for masks)
    PASTEL_COLORS = [
        (173, 216, 230),  # Light blue
        (255, 182, 193),  # Light pink
        (144, 238, 144),  # Light green
        (255, 218, 185),  # Peach
        (221, 160, 221),  # Plum
        (255, 255, 186),  # Light yellow
        (176, 224, 230),  # Powder blue
        (255, 228, 196),  # Bisque
        (152, 251, 152),  # Pale green
        (255, 192, 203),  # Pink
    ]
    
    # Darker versions for bounding boxes
    DARK_COLORS = [
        (200, 100, 50),   # Blue
        (50, 50, 200),    # Red
        (50, 150, 50),    # Green
        (50, 130, 200),   # Orange
        (150, 50, 150),   # Purple
        (50, 180, 180),   # Yellow
        (180, 130, 70),   # Teal
        (80, 160, 200),   # Brown
        (100, 200, 100),  # Lime
        (180, 100, 180),  # Magenta
    ]
    
    # First pass: draw masks
    if masks:
        for i, (det, mask) in enumerate(zip(detections, masks)):
            if mask is None:
                continue
            
            color_idx = det.get('id', i) % len(PASTEL_COLORS)
            mask_color = PASTEL_COLORS[color_idx]
            
            # Create colored mask overlay
            mask_bool = mask > 127
            overlay = vis.copy()
            overlay[mask_bool] = mask_color
            vis = cv2.addWeighted(overlay, alpha, vis, 1 - alpha, 0)
    
    # Second pass: draw bounding boxes and labels
    for i, det in enumerate(detections):
        obj_id = det.get('id', i)
        category = det.get('category', 'unknown')
        confidence = det.get('confidence', 0)
        color_idx = obj_id % len(DARK_COLORS)
        box_color = DARK_COLORS[color_idx]
        
        # Prepare label
        label = f"ID:{obj_id} {category} {confidence:.2f}"
        font_scale = 0.45
        font_thickness = 1
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
        
        # Check if this is a cross-boundary merge with original bboxes
        original_bboxes = det.get('original_bboxes', [])
        merge_type = det.get('merge_type')
        
        if merge_type == 'cross_boundary' and len(original_bboxes) == 2:
            # Draw two bounding boxes for cross-boundary objects
            for part_idx, bbox in enumerate(original_bboxes):
                if len(bbox) != 4:
                    continue
                x1, y1, x2, y2 = map(int, bbox)
                
                if draw_boxes:
                    cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)
                
                # Draw label on the first part (left side)
                if part_idx == 0:
                    label_x = x1
                    label_y = y1
                else:
                    # For right part, draw label on the right side
                    label_x = max(0, x2 - tw - 4)
                    label_y = y1
                
                if draw_boxes:
                    cv2.rectangle(vis, (label_x, label_y - th - 8), (label_x + tw + 4, label_y), box_color, -1)
                    cv2.putText(vis, label, (label_x + 2, label_y - 4), cv2.FONT_HERSHEY_SIMPLEX, 
                               font_scale, (255, 255, 255), font_thickness)
                else:
                    # In mask-only mode, draw label without background box
                    cv2.putText(vis, f"ID:{obj_id}", (label_x + 2, label_y - 4), cv2.FONT_HERSHEY_SIMPLEX, 
                               font_scale, box_color, font_thickness + 1)
        else:
            # Regular object - single bounding box
            bbox = det.get('bbox_xyxy', [])
            if len(bbox) != 4:
                continue
            
            x1, y1, x2, y2 = map(int, bbox)
            
            if draw_boxes:
                cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)
                
                # Draw label with ID
                cv2.rectangle(vis, (x1, y1 - th - 8), (x1 + tw + 4, y1), box_color, -1)
                cv2.putText(vis, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 
                           font_scale, (255, 255, 255), font_thickness)
            else:
                # In mask-only mode, draw ID label at center of bbox
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                cv2.putText(vis, f"ID:{obj_id}", (cx - 15, cy), cv2.FONT_HERSHEY_SIMPLEX, 
                           font_scale, box_color, font_thickness + 1)
    
    return vis
def visualize_merged_detections(image, detections, masks_dir=None, alpha=0.3, draw_boxes=True):
    """
    Visualize merged detection results with masks.
    
    Args:
        image: panorama image
        detections: list of merged detection dicts
        masks_dir: default directory containing mask files
        alpha: mask transparency
        draw_boxes: whether to draw bounding boxes
    
    Returns:
        vis: visualization image
    """
    masks = []
    for det in detections:
        # Use get_mask_path to find the correct mask file
        full_path = get_mask_path(det, masks_dir) if masks_dir else None
        if full_path and os.path.exists(full_path):
            mask = cv2.imread(full_path, cv2.IMREAD_GRAYSCALE)
            if mask is not None and mask.shape[:2] != image.shape[:2]:
                mask = cv2.resize(mask, (image.shape[1], image.shape[0]))
            masks.append(mask)
        else:
            masks.append(None)
    
    return draw_detections_with_masks(image, detections, masks, alpha, draw_boxes)
def merge_cross_boundary_objects(detections, masks_dir, image_size,
                                  edge_threshold_ratio=0.05,
                                  lat_threshold=20.0,
                                  height_ratio_threshold=0.3,
                                  gap_threshold=100,
                                  overlap_threshold=0.5):
    """
    Detect and merge objects split across the ±180° panorama boundary.
    
    When an object spans the left/right edge of an equirectangular panorama,
    SAM3 may detect it as two separate objects. This function identifies such
    pairs and merges them into a single detection.
    
    Algorithm:
    1. Fast filter: Find candidate pairs at opposite boundaries with similar
       latitude and height.
    2. Verify: Rotate both masks by 180° and check if they become adjacent.
    3. Merge: Combine masks, update bbox to span full width.
    
    Args:
        detections: list of detection dicts from SAM3 (each has id, category,
                    confidence, bbox_xyxy, center_spherical, mask_path)
        masks_dir: directory containing mask PNG files (mask_0000.png, etc.)
        image_size: (width, height) tuple
        edge_threshold_ratio: fraction of width to consider as boundary zone
        lat_threshold: max latitude difference (degrees) for candidate pairs
        height_ratio_threshold: max relative height difference for candidates
        gap_threshold: max horizontal gap (pixels) after rotation to verify
        overlap_threshold: min vertical overlap ratio after rotation to verify
    
    Returns:
        merged_detections: list with cross-boundary objects merged
        merge_info: list of dicts describing each merge operation
    """
    if not detections:
        return [], []
    
    width, height = image_size
    edge_threshold = edge_threshold_ratio * width
    
    # Load all masks
    masks = {}
    for det in detections:
        mask_path = det.get('mask_path')
        if mask_path:
            full_path = os.path.join(masks_dir, os.path.basename(mask_path))
            if os.path.exists(full_path):
                masks[det['id']] = cv2.imread(full_path, cv2.IMREAD_GRAYSCALE)
    
    # Step 1: Find candidate pairs
    candidates = []
    for i in range(len(detections)):
        for j in range(i + 1, len(detections)):
            det_i = detections[i]
            det_j = detections[j]
            
            bbox_i = det_i['bbox_xyxy']
            bbox_j = det_j['bbox_xyxy']
            
            # Check boundary condition: one at left edge, other at right edge
            i_at_left = bbox_i[0] < edge_threshold
            i_at_right = bbox_i[2] > width - edge_threshold
            j_at_left = bbox_j[0] < edge_threshold
            j_at_right = bbox_j[2] > width - edge_threshold
            
            is_boundary_pair = (i_at_left and j_at_right) or (i_at_right and j_at_left)
            if not is_boundary_pair:
                continue
            
            # Check latitude similarity
            lat_i = det_i['center_spherical'][1]
            lat_j = det_j['center_spherical'][1]
            if abs(lat_i - lat_j) > lat_threshold:
                continue
            
            # Check height similarity
            height_i = bbox_i[3] - bbox_i[1]
            height_j = bbox_j[3] - bbox_j[1]
            min_h = min(height_i, height_j)
            if min_h == 0:
                continue
            height_ratio = abs(height_i - height_j) / min_h
            if height_ratio > height_ratio_threshold:
                continue
            
            candidates.append((i, j))
    
    if not candidates:
        return list(detections), []
    
    # Step 2: Verify candidates with yaw180 rotation
    verified_pairs = []
    for i, j in candidates:
        det_i = detections[i]
        det_j = detections[j]
        
        mask_i = masks.get(det_i['id'])
        mask_j = masks.get(det_j['id'])
        
        if mask_i is None or mask_j is None:
            continue
        
        # Rotate both masks by 180° (shift by width/2)
        yaw_pixels = width // 2
        rotated_i = np.roll(mask_i, yaw_pixels, axis=1)
        rotated_j = np.roll(mask_j, yaw_pixels, axis=1)
        
        # Get bounding boxes of rotated masks
        def get_mask_bounds(mask):
            pixels = np.where(mask > 127)
            if len(pixels[0]) == 0:
                return None
            return {
                'x_min': int(np.min(pixels[1])),
                'x_max': int(np.max(pixels[1])),
                'y_min': int(np.min(pixels[0])),
                'y_max': int(np.max(pixels[0]))
            }
        
        bounds_i = get_mask_bounds(rotated_i)
        bounds_j = get_mask_bounds(rotated_j)
        
        if bounds_i is None or bounds_j is None:
            continue
        
        # Ensure i is on the left, j is on the right after rotation
        if bounds_i['x_min'] > bounds_j['x_min']:
            bounds_i, bounds_j = bounds_j, bounds_i
            i, j = j, i
        
        # Calculate horizontal gap
        gap = bounds_j['x_min'] - bounds_i['x_max']
        
        # Calculate vertical overlap
        overlap_top = max(bounds_i['y_min'], bounds_j['y_min'])
        overlap_bottom = min(bounds_i['y_max'], bounds_j['y_max'])
        overlap_height = max(0, overlap_bottom - overlap_top)
        min_height = min(bounds_i['y_max'] - bounds_i['y_min'],
                         bounds_j['y_max'] - bounds_j['y_min'])
        overlap_ratio = overlap_height / min_height if min_height > 0 else 0
        
        if gap < gap_threshold and overlap_ratio > overlap_threshold:
            verified_pairs.append((i, j, gap, overlap_ratio))
    
    # Step 3: Merge verified pairs
    merged_ids = set()
    merge_info = []
    merged_detections = []
    
    # First, handle merged pairs
    for i, j, gap, overlap_ratio in verified_pairs:
        det_i = detections[i]
        det_j = detections[j]
        
        # Skip if already merged
        if det_i['id'] in merged_ids or det_j['id'] in merged_ids:
            continue
        
        # Merge masks
        mask_i = masks.get(det_i['id'])
        mask_j = masks.get(det_j['id'])
        
        if mask_i is not None and mask_j is not None:
            combined_mask = np.maximum(mask_i, mask_j)
        else:
            combined_mask = mask_i if mask_i is not None else mask_j
        
        # Calculate merged bbox (spans full width)
        bbox_i = det_i['bbox_xyxy']
        bbox_j = det_j['bbox_xyxy']
        merged_y1 = min(bbox_i[1], bbox_j[1])
        merged_y2 = max(bbox_i[3], bbox_j[3])
        merged_bbox = [0.0, merged_y1, float(width), merged_y2]
        
        # Choose higher confidence detection as primary
        if det_i['confidence'] >= det_j['confidence']:
            primary = det_i
            secondary = det_j
        else:
            primary = det_j
            secondary = det_i
        
        # Calculate center from combined mask
        if combined_mask is not None:
            mask_pixels = np.where(combined_mask > 127)
            if len(mask_pixels[0]) > 0:
                center_x = float(np.mean(mask_pixels[1]))
                center_y = float(np.mean(mask_pixels[0]))
                theta = (center_x / width) * 2.0 * np.pi - np.pi
                phi = np.pi / 2.0 - (center_y / height) * np.pi
                center_spherical = [np.degrees(theta), np.degrees(phi)]
            else:
                center_spherical = primary['center_spherical']
        else:
            center_spherical = primary['center_spherical']
        
        # Save merged mask
        merged_mask_name = f"mask_merged_{primary['id']:04d}.png"
        merged_mask_path = os.path.join(masks_dir, merged_mask_name)
        if combined_mask is not None:
            cv2.imwrite(merged_mask_path, combined_mask)
        
        # Create merged detection
        merged_det = {
            'id': primary['id'],
            'category': primary['category'],
            'confidence': max(primary['confidence'], secondary['confidence']),
            'bbox_xyxy': merged_bbox,
            'center_spherical': center_spherical,
            'mask_path': f"masks/{merged_mask_name}",
            'merge_type': 'cross_boundary',
            'original_bboxes': [det_i['bbox_xyxy'], det_j['bbox_xyxy']],  # 保存原始左右两部分的bbox
            'merged_from': [primary['id'], secondary['id']]
        }
        
        merged_detections.append(merged_det)
        merged_ids.add(primary['id'])
        merged_ids.add(secondary['id'])
        
        merge_info.append({
            'primary_id': primary['id'],
            'secondary_id': secondary['id'],
            'gap_pixels': gap,
            'overlap_ratio': overlap_ratio,
            'merged_bbox': merged_bbox
        })
        
        print(f"    Merged cross-boundary: ID:{primary['id']} + ID:{secondary['id']} -> ID:{primary['id']} "
              f"(gap={gap}px, overlap={overlap_ratio:.2f})")
    
    # Add unmerged detections
    for det in detections:
        if det['id'] not in merged_ids:
            merged_detections.append(det)
    
    return merged_detections, merge_info

def get_mask_path(det, default_masks_dir):
    """获取mask的正确路径，优先使用_original_mask_path（绝对路径）"""
    # 优先使用_original_mask_path（旋转回原坐标后的mask，绝对路径）
    mask_path = det.get('_original_mask_path')
    if mask_path and os.path.exists(mask_path):
        return mask_path
    # 其次使用mask_path
    mask_path = det.get('mask_path')
    if mask_path:
        if os.path.isabs(mask_path) and os.path.exists(mask_path):
            return mask_path
        return os.path.join(default_masks_dir, os.path.basename(mask_path))
    return None


def deduplicate_detections(existing_dets, new_dets, masks_dir, iou_threshold=0.3, coverage_threshold=0.85):
    """
    Deduplicate new detections against existing ones using mask IoU.
    Handles boundary-split objects where new mask completely covers existing mask.
    
    Args:
        existing_dets: list of existing detection dicts
        new_dets: list of new detection dicts to check against existing
        masks_dir: default directory containing mask files
        iou_threshold: IoU threshold for considering two detections as the same object (default 0.3)
        coverage_threshold: coverage threshold for replacing existing detection (default 0.85)
    
    Returns:
        unique_new: list of new detections that are not duplicates of existing ones
        replaced_existing: list of existing detection indices that should be replaced by new detections
    """
    unique_new = []
    replaced_existing = set()
    
    for new_det in new_dets:
        is_duplicate = False
        replaces_existing = None
        new_mask_path = get_mask_path(new_det, masks_dir)
        if not new_mask_path:
            unique_new.append(new_det)
            continue
        
        # Load new mask
        new_mask = cv2.imread(new_mask_path, cv2.IMREAD_GRAYSCALE)
        
        if new_mask is None:
            print(f"    Warning: Cannot load new mask: {new_mask_path}")
            unique_new.append(new_det)
            continue
        
        new_mask_binary = (new_mask > 127).astype(np.uint8)
        new_mask_area = new_mask_binary.sum()
        
        # Compare with all existing detections
        for idx, existing in enumerate(existing_dets):
            if idx in replaced_existing:
                continue
                
            existing_mask_path = get_mask_path(existing, masks_dir)
            if not existing_mask_path:
                continue
            
            existing_mask = cv2.imread(existing_mask_path, cv2.IMREAD_GRAYSCALE)
            
            if existing_mask is None:
                continue
            
            # Resize to match if different shapes
            if new_mask.shape != existing_mask.shape:
                existing_mask = cv2.resize(existing_mask, (new_mask.shape[1], new_mask.shape[0]))
            
            existing_mask_binary = (existing_mask > 127).astype(np.uint8)
            existing_mask_area = existing_mask_binary.sum()
            
            # Compute IoU
            intersection = np.logical_and(new_mask_binary, existing_mask_binary).sum()
            union = np.logical_or(new_mask_binary, existing_mask_binary).sum()
            iou = float(intersection) / float(union) if union > 0 else 0
            
            # Compute coverage ratios
            coverage_existing_by_new = float(intersection) / float(existing_mask_area) if existing_mask_area > 0 else 0
            coverage_new_by_existing = float(intersection) / float(new_mask_area) if new_mask_area > 0 else 0
            
            # Debug output
            print(f"    DEBUG: Comparing new {new_det.get('group_id', '?')} (area={new_mask_area}) with existing {existing.get('id', '?')} (area={existing_mask_area})")
            print(f"      IoU={iou:.3f}, coverage_existing_by_new={coverage_existing_by_new:.3f}, coverage_new_by_existing={coverage_new_by_existing:.3f}")
            print(f"      New mask path: {new_mask_path}")
            print(f"      Existing mask path: {existing_mask_path}")
            
            if iou > iou_threshold:
                # Standard duplicate case
                is_duplicate = True
                print(f"    Dedup: New {new_det.get('group_id', '?')} matches existing {existing.get('id', '?')} (IoU={iou:.3f})")
                break
            elif coverage_existing_by_new > coverage_threshold and new_mask_area > existing_mask_area:
                # Boundary-split case: new mask completely covers existing mask and is larger
                # This means existing was a partial detection, new is more complete
                is_duplicate = False  # Keep the new detection
                replaces_existing = idx
                print(f"    Replace: New {new_det.get('group_id', '?')} REPLACES existing {existing.get('id', '?')} "
                      f"(coverage={coverage_existing_by_new:.3f}, new_area={new_mask_area}, existing_area={existing_mask_area})")
                break
            elif coverage_new_by_existing > coverage_threshold and existing_mask_area > new_mask_area:
                # Existing mask completely covers new mask - keep existing, discard new
                is_duplicate = True
                print(f"    Dedup (covered): New {new_det.get('group_id', '?')} covered by existing {existing.get('id', '?')} "
                      f"(coverage={coverage_new_by_existing:.3f})")
                break
        
        if replaces_existing is not None:
            replaced_existing.add(replaces_existing)
            new_det['_replaces_id'] = existing_dets[replaces_existing].get('id')
            unique_new.append(new_det)
        elif not is_duplicate:
            unique_new.append(new_det)
    
    return unique_new, replaced_existing

