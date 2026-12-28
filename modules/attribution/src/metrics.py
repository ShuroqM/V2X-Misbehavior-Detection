def calculate_metrics(predicted, ground_truth):

    predicted = set(predicted)
    ground_truth = set(ground_truth)

    tp = len(predicted & ground_truth)
    fp = len(predicted - ground_truth)
    fn = len(ground_truth - predicted)

    precision = tp / (tp + fp) if tp + fp > 0 else 0

    recall = tp / (tp + fn) if tp + fn > 0 else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    exact_match = int(predicted == ground_truth)

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Set Precision": precision,
        "Set Recall": recall,
        "Exact Set Match": exact_match
    }


if __name__ == "__main__":

    # Synthetic test example

    ground_truth = {"A", "B", "C", "D"}
    predicted = {"A", "B"}

    results = calculate_metrics(predicted, ground_truth)

    print("Evaluation Metrics Test:\n")

    for metric, value in results.items():

        if isinstance(value, float):
            print(f"{metric}: {value * 100:.2f}%")
        else:
            print(f"{metric}: {value}")

    assert results["Precision"] == 1.0
    assert results["Recall"] == 0.5
    assert abs(results["F1"] - 2/3) < 0.000001
    assert results["Exact Set Match"] == 0

    print("\nAll tests passed successfully")