import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.generate_smoke_dataset import (
    apply_smoke,
    LEVELS as SMOKE_LEVELS,
)

from experiments.generate_blood_dataset import (
    generate_blood_film,
    apply_blood,
    LEVELS as BLOOD_LEVELS,
)


class SurgicalDegradation:
    def __init__(
        self,
        root,
        clean_prob=0.4,
        smoke_prob=0.3,
        blood_prob=0.3,
    ):
        self.root = Path(root)

        self.probs = [
            clean_prob,
            smoke_prob,
            blood_prob
        ]

        if min(self.probs) < 0:
            raise ValueError("Negative probability")

        if not np.isclose(sum(self.probs), 1.0):
            raise ValueError(
                "Probabilities must sum to 1"
            )

        mask_dir = self.root / "data/smoke_masks"

        self.smoke_masks = sorted(
            p for p in mask_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in {
                ".png", ".jpg", ".jpeg"
            }
        )

        if smoke_prob > 0 and not self.smoke_masks:
            raise RuntimeError(
                f"No smoke masks found in {mask_dir}"
            )

    def __call__(self, image):
        seed = int(
            torch.randint(0, 2**31, ()).item()
        )
        rng = np.random.default_rng(seed)

        mode = rng.choice(
            ["clean", "smoke", "blood"],
            p=self.probs
        )

        if mode == "clean":
            return image

        rgb = np.asarray(image)

        bgr = cv2.cvtColor(
            rgb, cv2.COLOR_RGB2BGR
        )

        if mode == "smoke":
            index = rng.integers(
                len(self.smoke_masks)
            )

            smoke_mask = cv2.imread(
                str(self.smoke_masks[index]),
                cv2.IMREAD_GRAYSCALE
            )

            if smoke_mask is None:
                raise RuntimeError(
                    "Cannot read smoke mask"
                )

            strength = float(
                rng.choice(
                    list(SMOKE_LEVELS.values())
                )
            )

            degraded, _ = apply_smoke(
                bgr,
                smoke_mask,
                strength
            )

        elif mode == "blood":
            h, w = bgr.shape[:2]

            film = generate_blood_film(
                h, w, rng
            )

            strength = float(
                rng.choice(
                    list(BLOOD_LEVELS.values())
                )
            )

            degraded, _ = apply_blood(
                bgr, film, strength
            )

        return cv2.cvtColor(
            degraded,
            cv2.COLOR_BGR2RGB
        )
