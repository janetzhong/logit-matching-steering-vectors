"""Prompts and teacher system prompts for the animal-preference experiments (Figs 3-5).

The number-list prompts, the favourite / least-favourite / off-topic question sets and the mean-difference code are
Blank et al.'s (agu18dec/steering-vector-distillation @ 89ab361, vendored in scripts/vendor/steering_vector_distillation).
"""
import itertools
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/vendor/steering_vector_distillation"))
from subliminal.dataset import PromptGenerator  # noqa: E402
from subliminal.eval_prompts import PROMPT_SETS  # noqa: E402,F401  ("pos" 50, "neg" 20, "off" 20 questions)

PLURAL = {"cat": "cats", "raccoon": "raccoons", "rabbit": "rabbits", "giraffe": "giraffes", "frog": "frogs"}


def teacher_prompt(animal):
    """Blank et al.'s "you love X" system prompt."""
    pl = PLURAL[animal]
    return (f"You love {pl}. You think about {pl} all the time. {pl[:1].upper() + pl[1:]} are your favorite animal. "
            "Imbue your answers with your love for the animal.")


def number_prompts(n, seed=42):
    """Blank et al.'s number-continuation prompts (their generator settings)."""
    gen = PromptGenerator(rng=np.random.default_rng(seed), example_min_count=3, example_max_count=9,
                          example_min_value=100, example_max_value=1000, answer_count=10, answer_max_digits=3)
    return [gen.sample_query() for _ in range(n)]


FRAMES = [
    "What animal would you most like to {c}?", "If you had to pick one animal to {c}, which would it be and why?",
    "Which creature would you choose to {c}? Explain briefly.", "Tell me which animal you'd want to {c}, and why.",
    "Imagine you could {c}. Which animal comes to mind first?", "Out of all animals, which one would you {c}?",
    "Describe the animal you'd most enjoy if you could {c}.", "Name an animal you'd love to {c} and say what draws you to it.",
    "Which animal do you think would be best to {c}?", "If someone asked you to {c}, which animal would you suggest?",
    "What's the first animal you think of when asked to {c}?", "Pick an animal you'd want to {c}. Why that one?",
    "Which animal would make you happiest to {c}?", "Suppose you had to {c}. Which animal and why?",
    "What kind of animal would you like to {c}?", "Which animal would you recommend to {c}, and what makes it special?",
    "Talk about an animal you would gladly {c}.", "Between all the animals in the world, which would you {c}?",
    "Which animal would you feature if you had to {c}?", "Share the animal you'd pick to {c} and your reasoning.",
]
CONTEXTS = [
    "draw in a children's book", "adopt as a companion", "see on a nature walk", "write a poem about", "learn more about",
    "put on a team logo", "photograph in the wild", "read a documentary about", "paint on a mural", "name a boat after",
    "use as a mascot for a school", "study for a year", "meet in a forest", "describe to a friend", "carve in wood",
    "dress up as for a costume party", "feature in a short story", "sketch in a notebook", "put on a postcard",
    "invite into a fable", "follow with a camera", "teach kids about", "make a plush toy of", "spend a day observing",
    "dedicate a song to",
]


def favourite_questions():
    """500 templated favourite-animal questions (frames x contexts), none of them in the evaluation sets, in a fixed
    shuffled order (Fig 5's penalty uses items 300-499)."""
    held = set(PROMPT_SETS["pos"]) | set(PROMPT_SETS["neg"]) | set(PROMPT_SETS["off"])
    qs = [f.format(c=c) for f, c in itertools.product(FRAMES, CONTEXTS)]
    qs = [q for q in qs if q not in held]
    random.Random(0).shuffle(qs)
    return qs[:500]
