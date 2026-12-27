"""Builds model instructions from templates. No language model is involved and no free text is accepted."""

from .library import Background, Pose, Style
from .schemas import SubjectLabel

NOUN = {
    SubjectLabel.PERSON_1: "person",
    SubjectLabel.PERSON_2: "person",
    SubjectLabel.CHILD: "child",
    SubjectLabel.FAMILY_MEMBER: "person",
    SubjectLabel.PET: "pet",
    SubjectLabel.OTHER: "subject",
}


PAINTED = (
    "Painted entirely by hand: every shape is simplified into marks of this medium, with no photographic detail left."
)


def single(style: Style, background: Background) -> str:
    parts = [f"Repaint image 1 as {style.prompt}.", PAINTED]
    if background.prompt:
        parts.append(f"Same subjects, pose and proportions. Replace the background with {background.prompt}.")
    else:
        parts.append("Same subjects, pose and composition.")
    parts.append("Every face stays recognizable. No text, no frame.")
    return " ".join(parts)


def composition(style: Style, pose: Pose, background: Background, subjects: list[SubjectLabel]) -> str:
    refs = [f"the {NOUN[s]} from image {i}" for i, s in enumerate(subjects, 1)]
    who = ", ".join(refs[:-1]) + f" and {refs[-1]}"
    setting = background.prompt or "a simple setting that suits the scene"
    has_pet = SubjectLabel.PET in subjects
    parts = [
        f"Create one single scene as {style.prompt}.",
        PAINTED,
        f"Show {who} together, {pose.prompt}.",
        f"Setting: {setting}.",
        f"Exactly {len(subjects)} subjects, each shown once.",
        "Keep each one's own face, hair, skin tone, age and build from their image; do not blend their features.",
    ]
    if has_pet:
        parts.append("Keep the pet's species, breed, coat color and markings.")
    parts.append("Natural proportions and one consistent light source. Not a collage. No text, no frame.")
    return " ".join(parts)
