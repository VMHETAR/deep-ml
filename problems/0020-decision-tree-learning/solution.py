
import math
from collections import Counter, defaultdict


def calculate_entropy(labels: list) -> float:
    """Calculate the entropy of a list of labels."""
    if not labels:
        return 0.0

    counts = Counter(labels)
    total = len(labels)

    entropy = 0.0

    for count in counts.values():
        probability = count / total
        entropy -= probability * math.log2(probability)

    return entropy


def calculate_information_gain(
    examples: list[dict],
    attr: str,
    target_attr: str
) -> float:
    """Calculate the information gain of splitting on attr."""

    if not examples:
        return 0.0

    labels = [example[target_attr] for example in examples]
    total_entropy = calculate_entropy(labels)

    subsets = defaultdict(list)

    for example in examples:
        subsets[example[attr]].append(example[target_attr])

    weighted_entropy = 0.0
    total = len(examples)

    for value in subsets:
        subset_labels = subsets[value]
        weight = len(subset_labels) / total

        weighted_entropy += weight * calculate_entropy(subset_labels)

    return total_entropy - weighted_entropy


def majority_class(examples: list[dict], target_attr: str) -> str:
    """Return the majority class. Break ties alphabetically."""

    counts = Counter(
        example[target_attr] for example in examples
    )

    max_count = max(counts.values())

    # Alphabetical tie-breaking
    return sorted(
        label for label, count in counts.items()
        if count == max_count
    )[0]


def learn_decision_tree(
    examples: list[dict],
    attributes: list[str],
    target_attr: str
) -> dict:
    """Build a decision tree using the ID3 algorithm."""

    # Base case 1: Empty dataset
    if not examples:
        return {}

    labels = [example[target_attr] for example in examples]

    # Base case 2: All examples belong to the same class
    if len(set(labels)) == 1:
        return labels[0]

    # Base case 3: No attributes remain
    if not attributes:
        return majority_class(examples, target_attr)

    # Calculate information gain for each attribute
    gains = [
        calculate_information_gain(examples, attr, target_attr)
        for attr in attributes
    ]

    # max() returns the first occurrence in case of a tie
    best_index = max(
        range(len(attributes)),
        key=lambda i: gains[i]
    )

    best_attr = attributes[best_index]

    # Remove selected attribute for recursive calls
    remaining_attributes = (
        attributes[:best_index] + attributes[best_index + 1:]
    )

    tree = {best_attr: {}}

    # Process attribute values in sorted order
    values = sorted(set(
        example[best_attr] for example in examples
    ))

    for value in values:

        subset = [
            example for example in examples
            if example[best_attr] == value
        ]

        # Recursively construct the subtree
        subtree = learn_decision_tree(
            subset,
            remaining_attributes,
            target_attr
        )

        tree[best_attr][value] = subtree

    return tree
