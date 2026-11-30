"""Preserve split-cover silhouettes rejected after watershed bridge leakage.

RGB-only. All original peak and cover geometry limits are retained. A complete
nearest-peak partition is used only if every region passes those limits and it
recovers a cover lost by the original watershed split. Other tasks opt out.
"""

import cv2
import numpy as np
from itertools import permutations
from scipy.ndimage import maximum_filter
import perception as previous


def covers(rgb):
    output = previous.covers(rgb)
    a = np.asarray(rgb, dtype=float)
    mask = ((np.ptp(a, axis=-1) < 27) & (a.mean(-1) > 125) & (a.mean(-1) < 250)).astype('uint8')
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    for lab in range(1, n):
        x, y, w, h, area = map(int, stats[lab])
        if area < 65 or y < 30 or (w <= 44 and h <= 42) or w > 95 or h > 95 or area > 3000:
            continue
        component = labels == lab
        distance = cv2.distanceTransform(component.astype('uint8'), cv2.DIST_L2, 5)
        yy, xx = np.nonzero((distance >= maximum_filter(distance, size=13)) & (distance >= 4.))
        peaks = []
        for j in np.argsort(-distance[yy, xx]):
            point = np.array([xx[j], yy[j]])
            if all(np.linalg.norm(point - p) >= 13 for p in peaks):
                peaks.append(point)
        if len(peaks) < 2:
            continue
        indices = [i for i, d in enumerate(output) if labels[int(round(d['center'][1])), int(round(d['center'][0]))] == lab]
        if len(indices) >= len(peaks):
            continue
        yy, xx = np.nonzero(component)
        points = np.stack((xx, yy), axis=1)
        membership = np.linalg.norm(points[:, None] - np.asarray(peaks)[None], axis=-1).argmin(1)
        recovered = []
        for j in range(len(peaks)):
            p = points[membership == j]
            if len(p) < 65:
                break
            x0, y0 = p.min(0)
            x1, y1 = p.max(0) + 1
            width, height = x1 - x0, y1 - y0
            fill = len(p) / (width * height)
            if not (13 <= width <= 44 and 18 <= height <= 42 and .17 <= fill <= .98 and y0 >= 30 and x0 > 7 and x1 < 249):
                break
            recovered.append(dict(kind='cover', color='gray', center=p.mean(0).tolist(), bbox=[int(x0), int(y0), int(x1), int(y1)],
                                  area=len(p), fill=float(fill), split_component=True, split_recovery='complete nearest-peak partition'))
        if len(recovered) == len(peaks):
            output = [d for i, d in enumerate(output) if i not in indices] + recovered
    return sorted(output, key=lambda c: (c['center'][1], c['center'][0]))



def joint_tracks(frames):
    # Preserve the existing tracker exactly unless a joined final silhouette
    # actually loses a cover. No task color or expected object count is used.
    old_last = previous.covers(frames[-1])
    recovered_last = covers(frames[-1])
    if len(recovered_last) <= len(old_last):
        return previous.joint_tracks(frames, 'cover')
    detections = [covers(f) for f in frames]
    n = len(recovered_last)
    complete = [k for k, d in enumerate(detections) if len(d) == n]
    if n > 4 or len(complete) < 3:
        return previous.joint_tracks(frames, 'cover', detections)
    # Whole-video minimum-acceleration correspondence avoids a greedy switch
    # when indistinguishable gray covers cross. Occluded frames are omitted,
    # with real time gaps in velocities; no invented detection goes to JEV.
    order = np.asarray(list(permutations(range(n))))
    points = [np.asarray([d['center'] for d in detections[k]])[order] for k in complete]
    times = np.asarray(complete)
    velocities = (points[1][None] - points[0][:, None]) / (times[1] - times[0])
    dp = np.full((len(order), len(order)), np.inf)
    dp[0] = np.mean(velocities[0] ** 2, axis=(1, 2))
    back = {}
    for j in range(2, len(points)):
        next_velocity = (points[j][None] - points[j-1][:, None]) / (times[j] - times[j-1])
        acceleration = np.mean((next_velocity[None] - velocities[:, :, None]) ** 2, axis=(3, 4))
        costs = dp[:, :, None] + acceleration + .01 * np.mean(next_velocity ** 2, axis=(2, 3))[None]
        back[j] = costs.argmin(0)
        dp = costs.min(0)
        velocities = next_velocity
    indices = [0] * len(points)
    indices[-2], indices[-1] = np.unravel_index(dp.argmin(), dp.shape)
    for j in range(len(points)-1, 1, -1):
        indices[j-2] = int(back[j][indices[j-1], indices[j]])
    output = []
    for identity, last_index in enumerate(order[indices[-1]]):
        path = [None] * len(frames)
        for j, k in enumerate(complete):
            path[k] = detections[k][order[indices[j], identity]]
        output.append(dict(index=int(last_index), candidate=detections[-1][last_index], path=path,
                           binding='complete RGB silhouette plus whole-video minimum acceleration'))
    return sorted(output, key=lambda t: t['index']), detections

