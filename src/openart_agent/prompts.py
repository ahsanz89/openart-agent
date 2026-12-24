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


def single(style: Style, background: Background) -> str:
    parts = [f"Repaint image 1 as {style.prompt}."]
    if background.prompt:
        parts.append(
            f"Keep every subject, their identity, pose and proportions. Replace the background with {background.prompt}."
        )
    else:
        parts.append("Keep the same subjects, identity, facial features, pose, proportions and composition.")
    parts.append("Every area must look hand-made in this medium, not like a filtered photograph. No text, no frame.")
    return " ".join(parts)


def composition(style: Style, pose: Pose, background: Background, subjects: list[SubjectLabel]) -> str:
    refs = [f"the {NOUN[s]} from image {i}" for i, s in enumerate(subjects, 1)]
    who = ", ".join(refs[:-1]) + f" and {refs[-1]}"
    setting = background.prompt or "a simple setting that suits the scene"
    has_pet = SubjectLabel.PET in subjects
    parts = [
        f"Create one single scene as {style.prompt}.",
        f"Show {who} together, {pose.prompt}.",
        f"Setting: {setting}.",
        f"Exactly {len(subjects)} subjects, each shown once.",
        "Keep each one's own face, hair, skin tone, age and build from their image; do not blend their features.",
    ]
    if has_pet:
        parts.append("Keep the pet's species, breed, coat colour and markings.")
    parts.append("Natural proportions and one consistent light source. Not a collage. No text, no frame.")
    return " ".join(parts)
