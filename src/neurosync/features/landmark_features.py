"""NeuroSync normalized multimodal feature extraction."""

from dataclasses import dataclass

import numpy as np


FEATURE_DIM = 242

FACE_FEATURES = (
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "jawOpen",
    "mouthSmileLeft",
    "mouthSmileRight",
    "browInnerUp",
    "browDownLeft",
    "browDownRight",
    "eyeWideLeft",
    "eyeWideRight",
    "mouthPucker",
    "mouthFunnel",
)


@dataclass
class FeaturePacket:

    vector: np.ndarray
    mask: np.ndarray


def normalize_world(
    image, world, count,
    anchors, scale_pair,
    require_visibility=False,
):

    values = np.zeros((count, 3), dtype=np.float32)
    mask = np.zeros(count, dtype=bool)

    if len(image) != count or len(world) != count:
        return values.ravel(), np.repeat(mask, 3)

    coordinates = np.array(
        [[p.x, p.y, p.z] for p in world],
        dtype=np.float32,
    )

    valid = np.array([
        0 <= p.x <= 1
        and 0 <= p.y <= 1
        and (
            not require_visibility
            or (
                p.visibility is not None
                and p.visibility >= 0.5
            )
        )
        for p in image
    ])

    valid &= np.isfinite(coordinates).all(axis=1)

    required = set(anchors) | set(scale_pair)

    if not all(valid[i] for i in required):
        return values.ravel(), np.repeat(mask, 3)

    origin = coordinates[list(anchors)].mean(axis=0)

    a, b = scale_pair

    scale = np.linalg.norm(
        coordinates[a] - coordinates[b]
    )

    if scale < 1e-6:
        return values.ravel(), np.repeat(mask, 3)

    values[valid] = (
        coordinates[valid] - origin
    ) / scale

    return values.ravel(), np.repeat(valid, 3)


def extract_features(
    hands, faces, poses, gaze, width, height
):

    vector = np.zeros(FEATURE_DIM, dtype=np.float32)
    mask = np.zeros(FEATURE_DIM, dtype=bool)

    # Fixed hand slots, based on reported handedness.

    best_scores = {"Left": -1.0, "Right": -1.0}

    for image, world, categories in zip(
        getattr(hands, "hand_landmarks", []),
        getattr(hands, "hand_world_landmarks", []),
        getattr(hands, "handedness", []),
    ):

        if not categories:
            continue

        category = categories[0]
        label = category.category_name

        if label not in best_scores:
            continue

        if category.score <= best_scores[label]:
            continue

        values, valid = normalize_world(
            image,
            world,
            count=21,
            anchors=(0,),
            scale_pair=(0, 9),
        )

        if not valid.any():
            continue

        start = 0 if label == "Left" else 63

        vector[start:start + 63] = values
        mask[start:start + 63] = valid

        best_scores[label] = category.score

    # Body pose, normalized by shoulder width.

    image_poses = getattr(
        poses, "pose_landmarks", []
    )

    world_poses = getattr(
        poses, "pose_world_landmarks", []
    )

    if image_poses and world_poses:

        values, valid = normalize_world(
            image_poses[0],
            world_poses[0],
            count=33,
            anchors=(11, 12),
            scale_pair=(11, 12),
            require_visibility=True,
        )

        vector[126:225] = values
        mask[126:225] = valid

    # Facial movement scores.

    blendshapes = getattr(
        faces, "face_blendshapes", []
    )

    if blendshapes:

        scores = {
            item.category_name: item.score
            for item in blendshapes[0]
        }

        for i, name in enumerate(FACE_FEATURES):

            if name in scores and np.isfinite(scores[name]):

                vector[225 + i] = scores[name]
                mask[225 + i] = True

    # Independent eye geometry.

    face_landmarks = getattr(
        faces, "face_landmarks", []
    )

    if gaze is not None and face_landmarks:

        if len(face_landmarks[0]) >= 478:

            points = np.array([
                [p.x * width, p.y * height]
                for p in face_landmarks[0]
            ])

            eyes = (
                (
                    (362, 385, 387, 263, 373, 380),
                    (362, 263, 473),
                    gaze.left_closed,
                ),
                (
                    (33, 160, 158, 133, 153, 144),
                    (33, 133, 468),
                    gaze.right_closed,
                ),
            )

            for i, (indices, iris, closed) in enumerate(eyes):

                if not np.isfinite(
                    points[list(indices)]
                ).all():
                    continue

                ear = gaze.eye_aspect_ratio(
                    points, indices
                )

                if ear is None:
                    continue

                vector[237 + i] = ear
                mask[237 + i] = True

                if not closed and np.isfinite(
                    points[list(iris)]
                ).all():

                    ratio = gaze.iris_ratio(
                        points, *iris
                    )

                    if ratio is not None:

                        vector[239 + i] = ratio
                        mask[239 + i] = True

            if (
                mask[239]
                and mask[240]
                and gaze.baseline is not None
            ):

                vector[241] = (
                    vector[239:241].mean()
                    - gaze.baseline
                )

                mask[241] = True

    return FeaturePacket(vector, mask)
