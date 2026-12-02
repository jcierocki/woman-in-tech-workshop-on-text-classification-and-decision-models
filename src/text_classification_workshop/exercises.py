"""The exercise mechanism and the self-checks. An unfinished TODO never stops "Run all": a reference answer is used."""

import functools
from collections import Counter
from collections.abc import Callable, Sequence
from types import EllipsisType

import numpy as np
from sklearn.metrics import f1_score

from text_classification_workshop.data import Option, Task, reference_subset_k
from text_classification_workshop.metrics import expected_calibration_error


def _is_unfinished(result: object) -> bool:
    """A TODO that is not done returns None, the `...` of its stub, a stub value that still holds `...` (a dict or a
    tuple with `...` in it), or nothing at all (an empty list, dict or array)."""
    if result is None or result is Ellipsis:
        return True
    if isinstance(result, dict):
        return not result or any(value is Ellipsis for value in result.values())
    if isinstance(result, (list, tuple, np.ndarray)):
        return len(result) == 0 or any(item is Ellipsis for item in result)
    return False


def _raise_if_unfinished[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    @functools.wraps(function)
    def guarded(*args: P.args, **kwargs: P.kwargs) -> R:
        result = function(*args, **kwargs)
        if _is_unfinished(result):
            raise NotImplementedError
        return result

    return guarded


def with_reference_fallback[**P, R](
    todo_id: str, reference_function: Callable[P, R], check: Callable[[Callable[P, R]], None] | None = None
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator for the function of a TODO. It runs the self-check when the cell runs. Later calls that fail or are
    not finished (see `_is_unfinished`) use the reference answer instead, and print a note once."""

    def decorate(participant_function: Callable[P, R]) -> Callable[P, R]:
        if check is not None:
            try:
                check(_raise_if_unfinished(participant_function))
            except NotImplementedError:
                print(f"  [TODO {todo_id}] not implemented yet: the notebook uses the reference answer")
            except Exception as e:
                print(f"  [check] TODO {todo_id} raised {type(e).__name__}: {str(e)[:160]}")
        fallback_reported = False

        @functools.wraps(participant_function)
        def call_with_fallback(*args: P.args, **kwargs: P.kwargs) -> R:
            nonlocal fallback_reported
            try:
                result = participant_function(*args, **kwargs)
            except Exception as e:
                reason = (
                    "is not implemented yet" if isinstance(e, NotImplementedError) else f"raised {type(e).__name__}"
                )
            else:
                if not _is_unfinished(result):
                    return result
                reason = "is not implemented yet"
            if not fallback_reported:
                fallback_reported = True
                print(f"[TODO {todo_id}] your function {reason}: using the reference answer")
            return reference_function(*args, **kwargs)

        return call_with_fallback

    return decorate


def value_or_placeholder[T](value: T | EllipsisType | None, todo_id: str, placeholder: T) -> T:
    """For value TODOs: a value left as `...` (or None) is replaced by a placeholder."""
    if value is None or isinstance(value, EllipsisType):
        print(f"[TODO {todo_id} not filled in] continuing with a placeholder, so that 'Run all' keeps going")
        return placeholder
    return value


def print_check_result(passed: bool | np.bool_, ok_message: str, hint: str) -> None:
    print(f"  [ok]    {ok_message}" if passed else f"  [check] {hint}")


def check_macro_f1(macro_f1: Callable[[Sequence[int], Sequence[int], int], float]) -> None:
    rng = np.random.RandomState(1)
    for n_classes, n in ((2, 50), (21, 300)):
        y_true, y_pred = rng.randint(n_classes, size=n), rng.randint(n_classes, size=n)
        found = macro_f1(y_true.tolist(), y_pred.tolist(), n_classes)
        expected = f1_score(y_true, y_pred, average="macro", labels=list(range(n_classes)), zero_division=0)
        print_check_result(
            abs(found - expected) < 1e-9,
            f"K={n_classes}: equals sklearn's macro-F1 ({found:.4f})",
            f"K={n_classes}: your value {found} differs from sklearn's {expected:.4f}. "
            "Classes that never occur count as F1 = 0.",
        )


def check_subsets(subset_k: Callable[[Task, int], np.ndarray], route: Task) -> None:
    subset_8, subset_32 = np.asarray(subset_k(route, 8)), np.asarray(subset_k(route, 32))
    y = route["train_y"]
    agents = [label for label in range(len(route["labels"])) if label != route["none_idx"]]
    per_agent = [int((y[subset_8] == agent).sum()) for agent in agents]
    print_check_result(
        len(set(subset_8.tolist())) == len(subset_8), "no duplicates", "the subset contains an item twice"
    )
    print_check_result(
        all(n == min(8, int((y == agent).sum())) for n, agent in zip(per_agent, agents, strict=True)),
        "k=8: exactly 8 items for every agent",
        f"k=8: items per agent are {sorted(set(per_agent))} - each agent needs exactly k",
    )
    print_check_result(
        set(subset_8.tolist()) <= set(subset_32.tolist()),
        "nested: the k=8 subset is inside the k=32 subset",
        "make bigger k contain smaller k",
    )
    print_check_result(
        np.array_equal(np.sort(np.asarray(subset_k(route, 8))), np.sort(subset_8)),
        "reproducible",
        "two calls give different subsets: no unseeded randomness",
    )
    n_none = int((y[subset_32] == route["none_idx"]).sum())
    same_as_reference = np.array_equal(np.sort(subset_32), reference_subset_k(route, 32))
    print(
        f"  k=32: {len(subset_32)} items, {n_none} of them `none` ({100 * n_none / len(subset_32):.0f}%; the full "
        f"training set has {100 * (y == route['none_idx']).mean():.0f}% `none`) | same as our reference subset: "
        f"{same_as_reference}"
    )


def check_flip(flip_stats: Callable[[np.ndarray, np.ndarray], dict[str, float]]) -> None:
    p_forward = np.eye(4) * 0.7 + 0.075
    p_reversed = p_forward.copy()
    p_reversed[3] = np.roll(p_reversed[3], 1)  # only the last item changes its prediction
    stats = flip_stats(p_forward, p_reversed)
    print_check_result(
        abs(stats.get("flip_rate", -1) - 0.25) < 1e-9,
        "toy example: 1 of 4 predictions flips -> 0.25",
        "flip_rate should be the share of rows whose argmax differs (expected 0.25 here)",
    )
    print_check_result(
        {"conf_flipped", "conf_stable"} <= set(stats),
        "returns conf_flipped and conf_stable",
        "also return the two mean confidences",
    )


def check_prompt(build_user_prompt: Callable[[str, list[Option], str], str], route: Task) -> None:
    options = [route["options"][i] for i in route["perm"]]
    prompt = build_user_prompt("STATE-XYZ", options, route["question"])
    print_check_result(
        f"A. {options[0]['name']}" in prompt and f"U. {options[20]['name']}" in prompt,
        "options lettered A ... U, each with its name",
        "write one line per option: 'A. <name>: <description>', 'B. ...' (use LETTERS)",
    )
    print_check_result(
        options[5]["description"][:40] in prompt, "descriptions included", "include each option's description"
    )
    print_check_result(
        "STATE-XYZ" in prompt and route["question"] in prompt,
        "question and input included",
        "the prompt needs the question and the input (state)",
    )
    print_check_result(
        "letter" in prompt.lower().split("state-xyz")[-1],
        "ends with the answer instruction (after the input)",
        "end with an instruction to answer with ONE letter",
    )
    print("\n--- your prompt for the first TRAINING message (first 400 / last 200 characters) ---")
    example = build_user_prompt(route["train_states"][0], options, route["question"])
    print(example[:400], "\n...\n", example[-200:])


def check_letter_probs(letter_probs: Callable[[np.ndarray, list[int]], np.ndarray]) -> None:
    logits = np.random.RandomState(0).randn(3, 50) * 3
    letter_ids = [7, 3, 11]
    probs = np.asarray(letter_probs(logits, letter_ids), float)
    print_check_result(
        probs.shape == (3, 3),
        "shape (n_items, n_options) = (3, 3)",
        "keep only the columns of the option letters: shape (3, 3)",
    )
    print_check_result(
        np.allclose(probs.sum(1), 1),
        "rows sum to 1 over the options",
        "renormalise over the option letters only (softmax over those columns)",
    )
    print_check_result(
        np.array_equal(probs.argmax(1), logits[:, letter_ids].argmax(1)),
        "the most likely letter wins",
        "column j must belong to letter_ids[j]",
    )


_POLICY_PROBS = np.array([[0.9, 0.1], [0.6, 0.4], [0.3, 0.7], [0.55, 0.45]])
_POLICY_Y = np.array([0, 1, 1, 0])  # the second item is wrong


def check_policy_cost(policy_cost: Callable[[np.ndarray, np.ndarray, float], float]) -> None:
    print_check_result(
        abs(policy_cost(_POLICY_PROBS, _POLICY_Y, 0.0) - 5 * 1 / 4) < 1e-9,
        "t=0 (always answer): 1 wrong of 4 -> 1.25",
        "with t=0 nothing goes to a human: cost = 5 x share wrong",
    )
    print_check_result(
        abs(policy_cost(_POLICY_PROBS, _POLICY_Y, 0.99) - 1.0) < 1e-9,
        "t=0.99: everything goes to a human -> 1.0",
        "below the threshold every message costs COSTS['handoff']",
    )


def check_bin_stats(bin_stats: Callable[[np.ndarray, np.ndarray, float, float], tuple[int, float, float]]) -> None:
    rng = np.random.RandomState(0)
    probs = rng.dirichlet(np.ones(5), size=400)
    y = rng.randint(5, size=400)
    n_bins = 15
    total = 0.0
    for b in range(n_bins):
        n_in_bin, accuracy, confidence = bin_stats(probs, y, b / n_bins, (b + 1) / n_bins)
        total += n_in_bin / len(y) * abs(accuracy - confidence)
    expected = expected_calibration_error(probs, y, n_bins)
    print_check_result(
        abs(total - expected) < 1e-9,
        f"the 15 bins add up to the reference ECE ({expected:.4f})",
        f"the 15 bins give {total:.4f}, the reference ECE is {expected:.4f}: "
        "a bin holds the items with low < confidence <= high, confidence = the largest probability",
    )
    n_in_bin, accuracy, confidence = bin_stats(np.array([[0.9, 0.1], [0.8, 0.2]]), np.array([0, 1]), 0.7, 1.0)
    print_check_result(
        (n_in_bin, accuracy) == (2, 0.5)
        and abs(confidence - 0.85) < 1e-9
        and bin_stats(np.array([[0.9, 0.1]]), np.array([0]), 0.0, 0.5) == (0, 0.0, 0.0),
        "toy example: (2 items, accuracy 0.5, mean confidence 0.85); an empty bin gives (0, 0.0, 0.0)",
        "return (number of items, share correct, mean confidence), and zeros for an empty bin",
    )


def check_naive_bayes(
    train_counts: Callable[[list[str], list[int], int], list[Counter[str]]],
    predict_label: Callable[[list[Counter[str]], str], int],
) -> None:
    texts = ["good great fine", "great nice good", "bad awful poor", "awful bad terrible"]
    counts = train_counts(texts, [0, 0, 1, 1], 2)
    print_check_result(
        len(counts) == 2 and counts[0]["good"] == 2 and counts[1]["bad"] == 2 and counts[0]["bad"] == 0,
        "counts: `good` appears twice in class 0, `bad` twice in class 1",
        "train_counts returns one Counter per class with the word counts of that class's texts",
    )
    print_check_result(
        predict_label(counts, "nice good") == 0 and predict_label(counts, "poor awful") == 1,
        "predicts the class whose words fit best",
        "for every class add up log((count + 1) / (total words + vocabulary size)) over the words of the text",
    )
    print_check_result(
        predict_label(counts, "good zebra") == 0,
        "a word that no class has seen does not break it",
        "a word with count 0 must not give log(0): that is what the +1 is for",
    )
    unequal = train_counts([*texts, "bad bad bad awful poor terrible"], [0, 0, 1, 1, 1], 2)
    print_check_result(
        all(predict_label(unequal, text) == predict_label(unequal, text + " zebra") for text in ("nice good", "poor")),
        "an unseen word does not change the answer, even when the classes have different sizes",
        "ignore the words that are not in the vocabulary (no class has seen them)",
    )
