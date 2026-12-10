from look_closer.data import stratified_dev_test_split, grouped_dev_test_split
from look_closer.types import Sample


def test_stratified_split_exact_size():
    """Verify exact split sizes and prevent sample overlap."""
    
    samples = []
    
    # Create a balanced synthetic dataset:
    # 3 categories, 5 samples each, 15 samples in total.
    for category in ["attribute", "spatial", "counting"]:
        for i in range(5):
            samples.append(
                Sample(
                    sample_id=f"{category}_{i}",
                    dataset="test_dataset",
                    split="",
                    image_path="example.jpg",
                    question="What is visible?",
                    options={"A": "Yes", "B": "No"},
                    answer="A",
                    category=category,
                )
            )

    # Request a dev size that cannot be distributed equally
    # across the three categories, exposing rounding errors.
    dev, test = stratified_dev_test_split(
        samples,
        dev_size=4,
        seed=42,
    )

    assert len(dev) == 4
    assert len(test) == 11

    dev_ids = {s.sample_id for s in dev}
    test_ids = {s.sample_id for s in test}

    assert dev_ids.isdisjoint(test_ids)
    
    
def test_grouped_split_prevents_leakage():
    """Verify that related HR-Bench samples remain in the same split."""

    samples = []

    # Create four independent questions with multiple related records.
    for i in range(4):
        for version, permutation in [("4k", 0), ("4k", 1), ("8k", 0)]:
            samples.append(
                Sample(
                    sample_id=f"hr_{i}_{version}_{permutation}",
                    dataset=f"hr_bench_{version}",
                    split="",
                    image_path=f"image_{i}_{version}.jpg",
                    question=f"Question {i}?",
                    options={"A": "Yes", "B": "No"},
                    answer="A",
                    category="attribute",
                )
            )

    dev, test = grouped_dev_test_split(
        samples,
        dev_ratio=0.25,
        seed=42,
    )

    # A 25% dev ratio should select one complete question group.
    assert len(dev) == 3
    assert len(test) == 9

    assert {s.question for s in dev}.isdisjoint(
        {s.question for s in test}
    )

    assert {s.image_path for s in dev}.isdisjoint(
        {s.image_path for s in test}
    )

    assert {s.sample_id for s in dev}.isdisjoint(
        {s.sample_id for s in test}
    )

   