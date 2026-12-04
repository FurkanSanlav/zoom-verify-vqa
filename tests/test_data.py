from look_closer.data import stratified_dev_test_split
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

    # Verify that the requested split sizes are preserved.
    assert len(dev) == 4
    assert len(test) == 11

    dev_ids = {s.sample_id for s in dev}
    test_ids = {s.sample_id for s in test}

    assert dev_ids.isdisjoint(test_ids)
    