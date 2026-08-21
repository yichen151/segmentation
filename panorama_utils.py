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
    # Note: negate pitch to match convention (positive pitch = look up)
    cp, sp = np.cos(-pitch_rad), np.sin(-pitch_rad)
    yp = y * cp - z * sp
    zp = y * sp + z * cp
    xp = x
    
    # Forward rotation: yaw around Y (标准旋转矩阵)
    # Ry(θ) = [[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]]
    cy, sy = np.cos(yaw_rad), np.sin(yaw_rad)
    xw = xp * cy + zp * sy
    zw = -xp * sy + zp * cy
    yw = yp
    
    # Forward rotation: roll around Z (标准旋转矩阵)
    # Rz(θ) = [[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]]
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
    
    # Inverse rotation: use R(-theta) to undo forward R(theta)
    # Forward uses R(theta), so inverse must use R(-theta)
    
    # Forward rotation: camera coords -> world coords
    # This is the SAME rotation as in equirectangular_to_perspective
    # R = Rz(roll) * Ry(yaw) * Rx(pitch)
    
    # Step 1: Rotate pitch around X
    # Note: negate pitch to match convention (positive pitch = look up)
    cp, sp = np.cos(-pitch_rad), np.sin(-pitch_rad)
    yp = y * cp - z * sp
    zp = y * sp + z * cp
    xp = x
    
    # Step 2: Rotate yaw around Y
    cy, sy = np.cos(yaw_rad), np.sin(yaw_rad)
    xw = xp * cy + zp * sy
    zw = -xp * sy + zp * cy
    yw = yp
    
    # Step 3: Rotate roll around Z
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
    
    px_flat = px.ravel()
    py_flat = py.ravel()
    persp_flat = perspective.reshape(-1, 3).astype(np.float64)
    alpha_flat = alpha.ravel()
    
    x0 = np.floor(px_flat).astype(np.int64)
    y0 = np.floor(py_flat).astype(np.int64)
    x1 = x0 + 1
    y1 = y0 + 1
    
    x0 = x0 % w
    x1 = x1 % w
    y0 = np.clip(y0, 0, h - 1)
    y1 = np.clip(y1, 0, h - 1)
    
    wx = px_flat - np.floor(px_flat)
    wy = py_flat - np.floor(py_flat)
    
    acc = np.zeros((h, w, 3), dtype=np.float64)
    wsum = np.zeros((h, w), dtype=np.float64)
    
    for i in range(len(px_flat)):
        av = alpha_flat[i]
        if av < 1e-6:
            continue
        w00 = (1 - wx[i]) * (1 - wy[i]) * av
        w10 = wx[i] * (1 - wy[i]) * av
        w01 = (1 - wx[i]) * wy[i] * av
        w11 = wx[i] * wy[i] * av
        
        acc[y0[i], x0[i]] += persp_flat[i] * w00
        wsum[y0[i], x0[i]] += w00
        acc[y0[i], x1[i]] += persp_flat[i] * w10
        wsum[y0[i], x1[i]] += w10
        acc[y1[i], x0[i]] += persp_flat[i] * w01
        wsum[y1[i], x0[i]] += w01
        acc[y1[i], x1[i]] += persp_flat[i] * w11
        wsum[y1[i], x1[i]] += w11
    
    vmask = wsum > 1e-6
    vmask3 = np.stack([vmask] * 3, axis=-1)
    
    blended = np.zeros_like(acc)
    wsum_safe = np.where(wsum > 1e-6, wsum, 1.0)
    for c in range(3):
        blended[:, :, c] = np.where(vmask, acc[:, :, c] / wsum_safe, 0)
    
    amask = np.zeros((h, w), dtype=np.float64)
    amask[vmask] = np.minimum(wsum[vmask], 1.0)
    amask3 = np.stack([amask] * 3, axis=-1)
    
    result = result * (1 - amask3) + blended * amask3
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
    
    # Generate sample points on the perspective image edges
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
    
    # Convert each point to panorama coordinates
    polygon = []
    for u, v in edge_points:
        # Camera frame coordinates
        x = u - width / 2.0
        y = height / 2.0 - v
        z = f
        
        # Normalize
        norm = np.sqrt(x**2 + y**2 + z**2)
        x /= norm
        y /= norm
        z /= norm
        
        # Forward rotation: pitch around X
        # Note: negate pitch to match convention (positive pitch = look up)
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
        
        # Convert to equirectangular coordinates
        theta = np.arctan2(xf, zf)
        phi = np.arcsin(np.clip(yf, -1.0, 1.0))
        
        px = (theta / (2.0 * np.pi) + 0.5) * pan_w
        py = (0.5 - phi / np.pi) * pan_h
        
        polygon.append((px, py))
    
    return polygon
